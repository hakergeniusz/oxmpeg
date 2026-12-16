//! Raw video demuxer, translated from FFmpeg's libavformat/rawvideodec.c.
//!
//! A raw video stream has no header: the pixel format, frame size and frame
//! rate are all supplied by the caller (FFmpeg's `pixel_format`,
//! `video_size` and `framerate` AVOptions, set by `-pix_fmt`, `-s` and
//! `-framerate` before `-i`). Each packet is exactly one frame.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_EXTENSION,
    ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

use crate::layout::{PlaneLayout, plane_layouts};

/// Default frame rate, matching the `framerate` AVOption default in
/// FFmpeg's rawvideo demuxer.
pub const DEFAULT_FRAMERATE: Rational = Rational::new(25, 1);

/// Default pixel format, matching FFmpeg's rawvideo demuxer default.
pub const DEFAULT_PIXEL_FORMAT: PixelFormat = PixelFormat::Yuv420p;

/// Parse a `WxH` video size (`av_parse_video_size()`). Zero dimensions are
/// rejected, as FFmpeg's `av_image_check_size()` does.
pub fn parse_video_size(value: &str) -> Option<(u32, u32)> {
    let (w, h) = value.split_once(['x', 'X'])?;
    let width: u32 = w.trim().parse().ok()?;
    let height: u32 = h.trim().parse().ok()?;
    (width > 0 && height > 0).then_some((width, height))
}

/// Parse a frame rate: an integer (`25`), a fraction (`30000/1001`) or a
/// decimal (`29.97`), like FFmpeg's `av_parse_video_rate()`.
pub fn parse_framerate(value: &str) -> Option<Rational> {
    let value = value.trim();
    let rate = if let Some((num, den)) = value.split_once('/') {
        Rational::new(num.trim().parse().ok()?, den.trim().parse().ok()?)
    } else if let Some((int, frac)) = value.split_once('.') {
        if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let den = 10i32.checked_pow(frac.len() as u32)?;
        let num = int
            .parse::<i32>()
            .ok()?
            .checked_mul(den)?
            .checked_add(frac.parse::<i32>().ok()?)?;
        Rational::new(num, den)
    } else {
        Rational::new(value.parse().ok()?, 1)
    };
    if rate.num <= 0 || rate.den <= 0 {
        return None;
    }
    // av_parse_video_rate() reduces the ratio to lowest terms.
    let mut rate = rate;
    rate.reduce(i32::MAX as i64);
    Some(rate)
}

/// Raw video demuxer state.
pub struct RawVideoDemuxer {
    pixel_format: PixelFormat,
    width: u32,
    height: u32,
    framerate: Rational,
    planes: Vec<PlaneLayout>,
    frame_size: usize,
    packet_pos: i64,
    header_read: bool,
}

impl RawVideoDemuxer {
    pub fn new() -> Self {
        Self {
            pixel_format: DEFAULT_PIXEL_FORMAT,
            width: 0,
            height: 0,
            framerate: DEFAULT_FRAMERATE,
            planes: Vec::new(),
            frame_size: 0,
            packet_pos: 0,
            header_read: false,
        }
    }

    /// Plane layout of the configured frame, available after
    /// [`Demuxer::read_header`].
    pub fn plane_layouts(&self) -> &[PlaneLayout] {
        &self.planes
    }

    /// Size in bytes of one frame, available after [`Demuxer::read_header`].
    pub fn frame_size(&self) -> usize {
        self.frame_size
    }
}

impl Default for RawVideoDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Demuxer for RawVideoDemuxer {
    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            // FFmpeg's AVOption is named pixel_format; pix_fmt is the CLI
            // spelling (-pix_fmt) and is accepted as an alias.
            "pixel_format" | "pix_fmt" => {
                self.pixel_format = PixelFormat::from_name(value).ok_or(Error::InvalidArgument)?;
            }
            "video_size" | "s" => {
                let (width, height) = parse_video_size(value).ok_or(Error::InvalidArgument)?;
                self.width = width;
                self.height = height;
            }
            "framerate" | "r" => {
                self.framerate = parse_framerate(value).ok_or(Error::InvalidArgument)?;
            }
            _ => return Err(Error::InvalidArgument),
        }
        Ok(())
    }

    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        if self.width == 0 || self.height == 0 {
            return Err(Error::InvalidArgument);
        }
        let planes = plane_layouts(self.pixel_format, self.width, self.height)
            .ok_or(Error::InvalidArgument)?;
        let frame_size: usize = planes.iter().map(PlaneLayout::size).sum();
        if frame_size == 0 {
            return Err(Error::InvalidArgument);
        }
        self.planes = planes;
        self.frame_size = frame_size;

        let mut params = CodecParameters::new(CodecId::Rawvideo, MediaType::Video);
        params.width = self.width;
        params.height = self.height;
        params.pixel_format = self.pixel_format;
        // FFmpeg rawvideodec.c: bit_rate = packet_size * 8 / time_base.
        params.bit_rate = (frame_size as i64)
            .saturating_mul(8)
            .saturating_mul(self.framerate.num as i64)
            / self.framerate.den as i64;

        let mut stream = Stream::new(0, params);
        // avpriv_set_pts_info(st, 64, framerate.den, framerate.num).
        stream.time_base = Rational::new(self.framerate.den, self.framerate.num);

        // The rawvideo demuxer in FFmpeg declares no duration; derive it from
        // the file size when the input is seekable so probe output and
        // players do not have to estimate it from the bitrate.
        let mut duration = 0i64;
        if let Ok(file_size) = io.size() {
            let nb_frames = (file_size / frame_size as u64) as i64;
            stream.nb_frames = nb_frames;
            stream.duration = nb_frames;
            duration = i64::try_from(
                (nb_frames as i128)
                    .saturating_mul(1_000_000)
                    .saturating_mul(self.framerate.den as i128)
                    / self.framerate.num as i128,
            )
            .unwrap_or(i64::MAX);
        }

        self.header_read = true;

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: Metadata::new(),
            duration,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        let pos = self.packet_pos;
        // av_get_packet(): a short read at EOF is still returned, like
        // FFmpeg's rawvideo demuxer; only zero bytes means EOF.
        let data = io.read_up_to(self.frame_size)?;
        if data.is_empty() {
            return Err(Error::Eof);
        }

        let mut pkt = Packet::from_slice(&data);
        pkt.pts = pos / self.frame_size as i64;
        pkt.dts = pkt.pts;
        pkt.duration = 1;
        pkt.stream_index = 0;
        pkt.pos = pos;

        self.packet_pos += data.len() as i64;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        _stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        // Every raw frame is a keyframe: a frame-index seek is just a byte
        // seek to frame * frame_size, and SeekFlags::BYTE already passes a
        // byte offset.
        let byte = if flags.contains(SeekFlags::BYTE) {
            timestamp.max(0) as u64
        } else {
            (timestamp.max(0) as u64)
                .checked_mul(self.frame_size as u64)
                .ok_or(Error::InvalidArgument)?
        };
        io.seek(byte)?;
        self.packet_pos = byte as i64;
        Ok(())
    }

    fn supports_byte_seek(&self) -> bool {
        true
    }
}

/// DemuxerFactory registration for `rawvideo`.
pub struct RawVideoDemuxerFactory;

impl DemuxerFactory for RawVideoDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "rawvideo",
            long_name: "raw video",
            extensions: "yuv,cif,qcif,rgb",
            mime_types: "",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // FFmpeg's rawvideo demuxer has no read_probe(): it is selected by
        // extension with AVPROBE_SCORE_EXTENSION (format.c). The actual
        // stream parameters must still come from options.
        let filename = data.filename.to_ascii_lowercase();
        match filename.rsplit('.').next() {
            Some("yuv" | "cif" | "qcif" | "rgb") => PROBE_SCORE_EXTENSION,
            _ => 0,
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(RawVideoDemuxer::new()))
    }
}

inventory::submit!(&RawVideoDemuxerFactory as &dyn DemuxerFactory);
