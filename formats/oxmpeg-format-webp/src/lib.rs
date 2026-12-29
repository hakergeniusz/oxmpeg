#![forbid(unsafe_code)]
pub mod muxer;
// WebP container demuxer for oxmpeg.
//
// A still WebP file is a single image, so this demuxer emits the whole
// file as one packet tagged with `CodecId::Webp`; the WebP decoder
// (oxmpeg-codec-webp) parses the RIFF chunks, mirroring FFmpeg's
// webp_pipe demuxer feeding the native WebP decoder. An animated file
// (VP8X animation flag with ANIM/ANMF chunks) instead follows FFmpeg's
// webp_anim demuxer: the stream is tagged `CodecId::WebpAnim` with the
// VP8X canvas size, an ARGB pixel format and a 1/1000 time base, and
// each ANMF payload is emitted as one packet (first packet key, pts
// accumulated from the clamped frame durations). The ANIM background
// colour is passed to the decoder in extradata (BGRA file order), which
// is what FFmpeg's webp_anim demuxer does with `usebgcolor=1`; we always
// enable it so the canvas and dispose-to-background rects use the colour
// the file declares (FFmpeg defaults to 0 and ignores it). The loop
// count is not repeated, matching `ignore_loop=1`. ICCP, EXIF and XMP
// chunks are exposed as packet side data on the first packet
// (`IccProfile`, `Exif`), mirroring FFmpeg's coded side data; the XMP
// text is additionally put into the animated stream metadata.
// LGPL-2.1-or-later, same as FFmpeg.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

/// VP8X flag: animation bitstream present.
const VP8X_FLAG_ANIMATION: u8 = 0x02;
/// VP8X flag: ICC profile present (ICCP chunk).
const VP8X_FLAG_ICC: u8 = 0x20;

/// One ANMF frame payload inside the buffered file.
#[derive(Debug, Clone, Copy)]
struct AnimFrameInfo {
    /// Byte offset of the payload (after the 8-byte chunk header).
    start: usize,
    /// Payload length in bytes (not counting the even padding byte).
    len: usize,
    /// Clamped duration in milliseconds (see `clamped_duration_ms`).
    duration: i64,
    /// Byte offset of the ANMF chunk header in the file.
    pos: i64,
}

/// FFmpeg's webp_anim demuxer duration clamp: stored durations at or
/// below the 10 ms minimum are invalid and replaced by the 100 ms
/// default; larger values pass through (the 24-bit stored maximum is
/// also the demuxer's maximum delay, so no upper clamp applies).
fn clamped_duration_ms(raw: u32) -> i64 {
    if raw <= 10 { 100 } else { i64::from(raw) }
}

struct WebpDemuxer {
    data: Vec<u8>,
    emitted: bool,
    animated: bool,
    anim_frames: Vec<AnimFrameInfo>,
    anim_index: usize,
    anim_pts: i64,
    first_side_data: Vec<PacketSideData>,
}

impl WebpDemuxer {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            emitted: false,
            animated: false,
            anim_frames: Vec::new(),
            anim_index: 0,
            anim_pts: 0,
            first_side_data: Vec::new(),
        }
    }
}

fn le24(data: &[u8]) -> u32 {
    u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16)
}

/// LSB-first field reader used only for the two VP8L dimension fields.
fn vp8l_dimensions(payload: &[u8]) -> Option<(u32, u32)> {
    if payload.len() < 5 || payload[0] != 0x2F {
        return None;
    }
    let mut bits: u64 = 0;
    for (i, byte) in payload[1..5].iter().enumerate() {
        bits |= u64::from(*byte) << (i * 8);
    }
    let width = (bits & 0x3FFF) as u32 + 1;
    let height = ((bits >> 14) & 0x3FFF) as u32 + 1;
    Some((width, height))
}

/// Dimensions from a VP8 keyframe chunk payload (frame tag, magic,
/// then 14-bit width/height with scale bits).
fn vp8_dimensions(payload: &[u8]) -> Option<(u32, u32)> {
    if payload.len() < 10 || payload[0] & 1 != 0 {
        return None;
    }
    if payload[3..6] != [0x9D, 0x01, 0x2A] {
        return None;
    }
    let width = u32::from(u16::from_le_bytes([payload[6], payload[7]]) & 0x3FFF);
    let height = u32::from(u16::from_le_bytes([payload[8], payload[9]]) & 0x3FFF);
    Some((width, height))
}

struct HeaderInfo {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    animated: bool,
    frames: Vec<AnimFrameInfo>,
    /// ANIM background colour, BGRA file order.
    background: Option<[u8; 4]>,
    iccp: Option<Vec<u8>>,
    exif: Option<Vec<u8>>,
    xmp: Option<Vec<u8>>,
}

fn scan_header(data: &[u8]) -> Result<HeaderInfo> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return Err(Error::InvalidData.with_context("webp: missing RIFF/WEBP header"));
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let limit = riff_size.saturating_add(8).min(data.len());

    let mut canvas: Option<(u32, u32)> = None;
    let mut image_dims: Option<(u32, u32)> = None;
    let mut lossless = false;
    let mut alpha_supported = false;
    let mut vp8x_flags: u8 = 0;
    let mut frames: Vec<AnimFrameInfo> = Vec::new();
    let mut background: Option<[u8; 4]> = None;
    let mut iccp: Option<Vec<u8>> = None;
    let mut exif: Option<Vec<u8>> = None;
    let mut xmp: Option<Vec<u8>> = None;

    let mut offset = 12usize;
    while offset + 8 <= limit {
        let chunk_type = &data[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]) as usize;
        let start = offset + 8;
        let end = start.saturating_add(chunk_size).min(limit);
        let payload = &data[start..end];
        match chunk_type {
            b"VP8X" if payload.len() >= 10 => {
                vp8x_flags = payload[0];
                canvas = Some((le24(&payload[4..7]) + 1, le24(&payload[7..10]) + 1));
            }
            b"VP8 " if image_dims.is_none() => {
                image_dims = vp8_dimensions(payload);
            }
            b"VP8L" if image_dims.is_none() => {
                lossless = true;
                image_dims = vp8l_dimensions(payload);
            }
            b"VP8L" => {
                lossless = true;
            }
            b"ALPH" if !payload.is_empty() => {
                alpha_supported = payload[0] & 0x03 <= 1;
            }
            b"ANMF" if payload.len() >= 16 => {
                // Stored duration is the 24-bit little-endian field at
                // offset 12 of the ANMF header.
                let raw_duration = le24(&payload[12..15]);
                frames.push(AnimFrameInfo {
                    start,
                    len: payload.len(),
                    duration: clamped_duration_ms(raw_duration),
                    pos: offset as i64,
                });
            }
            b"ANIM" if background.is_none() && payload.len() >= 6 => {
                background = Some([payload[0], payload[1], payload[2], payload[3]]);
            }
            b"ICCP" if iccp.is_none() => {
                iccp = Some(payload.to_vec());
            }
            b"EXIF" if exif.is_none() => {
                exif = Some(payload.to_vec());
            }
            b"XMP " if xmp.is_none() => {
                xmp = Some(payload.to_vec());
            }
            _ => {}
        }
        offset = end + (chunk_size & 1);
        if end < start + chunk_size {
            break;
        }
    }

    let animated = vp8x_flags & VP8X_FLAG_ANIMATION != 0 || !frames.is_empty();
    if animated && frames.is_empty() {
        return Err(Error::InvalidData.with_context("webp: animated file has no ANMF frames"));
    }
    let (width, height) = if animated {
        // The animated demuxer takes its canvas size from VP8X.
        canvas.ok_or(Error::InvalidData)?
    } else {
        canvas.or(image_dims).ok_or(Error::InvalidData)?
    };
    let pixel_format = if animated {
        // FFmpeg's webp_anim demuxer reports ARGB for the stream.
        PixelFormat::Argb
    } else if lossless {
        PixelFormat::Argb
    } else if alpha_supported {
        PixelFormat::Yuva420p
    } else {
        PixelFormat::Yuv420p
    };
    Ok(HeaderInfo {
        width,
        height,
        pixel_format,
        animated,
        frames,
        background,
        iccp,
        exif,
        xmp,
    })
}

impl Demuxer for WebpDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // A still image is one packet: read the whole input up front.
        loop {
            let chunk = io.read_up_to(64 * 1024)?;
            if chunk.is_empty() {
                break;
            }
            self.data.extend_from_slice(&chunk);
        }
        let info = scan_header(&self.data)?;
        self.animated = info.animated;
        self.anim_frames = info.frames;
        self.anim_index = 0;
        self.anim_pts = 0;
        self.first_side_data.clear();
        if let Some(iccp) = &info.iccp {
            self.first_side_data.push(PacketSideData {
                data_type: PacketSideDataType::IccProfile,
                data: iccp.clone(),
            });
        }
        if let Some(exif) = &info.exif {
            self.first_side_data.push(PacketSideData {
                data_type: PacketSideDataType::Exif,
                data: exif.clone(),
            });
        }

        let codec_id = if info.animated {
            CodecId::WebpAnim
        } else {
            CodecId::Webp
        };
        let mut params = CodecParameters::new(codec_id, MediaType::Video);
        params.width = info.width;
        params.height = info.height;
        params.pixel_format = info.pixel_format;
        if info.animated
            && let Some(background) = info.background
        {
            // Same 4-byte BGRA extradata FFmpeg's webp_anim demuxer writes
            // when usebgcolor is enabled: the decoder fills the canvas and
            // dispose-to-background rects with this colour.
            params.extradata = background.to_vec();
        }

        let mut stream = Stream::new(0, params);
        stream.time_base = if info.animated {
            Rational::new(1, 1000)
        } else {
            Rational::new(1, 25)
        };
        if info.animated {
            stream.nb_frames = self.anim_frames.len() as i64;
        }

        let mut metadata = Metadata::new();
        if info.animated
            && let Some(xmp) = &info.xmp
        {
            metadata.set("xmp", String::from_utf8_lossy(xmp).into_owned());
        }

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata,
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        if self.animated {
            let Some(frame) = self.anim_frames.get(self.anim_index).copied() else {
                return Err(Error::Eof);
            };
            self.anim_index += 1;
            let payload = self
                .data
                .get(frame.start..frame.start + frame.len)
                .ok_or(Error::InvalidData)?;
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(payload);
            pkt.pts = self.anim_pts;
            pkt.dts = self.anim_pts;
            self.anim_pts += frame.duration;
            pkt.duration = frame.duration;
            pkt.stream_index = 0;
            pkt.pos = frame.pos;
            if self.anim_index == 1 {
                pkt.flags = PacketFlags::KEY;
                pkt.side_data = self.first_side_data.clone();
            }
            return Ok(pkt);
        }
        if self.emitted || self.data.is_empty() {
            return Err(Error::Eof);
        }
        self.emitted = true;
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&self.data);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.stream_index = 0;
        pkt.flags = PacketFlags::KEY;
        pkt.side_data = self.first_side_data.clone();
        Ok(pkt)
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        _stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if flags.contains(SeekFlags::BYTE) {
            io.seek(timestamp as u64)?;
            self.emitted = false;
            self.anim_index = 0;
            return Ok(());
        }
        Err(Error::PatchwelcomeNotImplemented)
    }
}

struct WebpDemuxerFactory;

impl DemuxerFactory for WebpDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "webp",
            long_name: "WebP image",
            extensions: "webp",
            mime_types: "image/webp",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        if buf.len() >= 12 && &buf[0..4] == b"RIFF" && &buf[8..12] == b"WEBP" {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(WebpDemuxer::new()))
    }
}

inventory::submit!(&WebpDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;

    fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        for (kind, payload) in chunks {
            body.extend_from_slice(*kind);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn vp8_dims_from_keyframe_header() {
        // tag(3) magic(3) width=64 height=48, scale bits zero.
        let payload = [0x10, 0, 0, 0x9D, 0x01, 0x2A, 64, 0, 48, 0];
        assert_eq!(vp8_dimensions(&payload), Some((64, 48)));
        // Interframe tag bit set: no dimensions.
        let mut inter = payload;
        inter[0] |= 1;
        assert_eq!(vp8_dimensions(&inter), None);
    }

    fn anmf_payload(duration: u32) -> Vec<u8> {
        let mut payload = Vec::new();
        for v in [0u32, 0, 3, 3, duration] {
            payload.extend_from_slice(&v.to_le_bytes()[..3]);
        }
        payload.push(2);
        payload
    }

    #[test]
    fn scan_header_finds_animated_frames() {
        let mut vp8x = vec![VP8X_FLAG_ANIMATION, 0, 0, 0];
        vp8x.extend_from_slice(&30u32.to_le_bytes()[..3]);
        vp8x.extend_from_slice(&20u32.to_le_bytes()[..3]);
        let anim = [0x30u8, 0x20, 0x10, 0xFF, 3, 0];
        let data = riff(&[
            (b"VP8X", &vp8x),
            (b"ANIM", &anim),
            (b"ANMF", &anmf_payload(5)),
            (b"ANMF", &anmf_payload(150)),
        ]);
        let info = scan_header(&data).unwrap();
        assert!(info.animated);
        assert_eq!((info.width, info.height), (31, 21));
        assert_eq!(info.pixel_format, PixelFormat::Argb);
        assert_eq!(info.frames.len(), 2);
        // Stored 5 ms is at/below the demuxer minimum: clamped to 100.
        assert_eq!(info.frames[0].duration, 100);
        assert_eq!(info.frames[1].duration, 150);
        assert_eq!(info.frames[0].len, 16);
        assert!(info.frames[1].pos > info.frames[0].pos);
        // ANIM background is kept in BGRA file order for extradata.
        assert_eq!(info.background, Some([0x30, 0x20, 0x10, 0xFF]));
    }

    /// Seekable in-memory I/O so the demuxer runs without a file.
    struct MemIo {
        buf: Vec<u8>,
        pos: usize,
    }

    impl oxmpeg_format::io::IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let n = (self.buf.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::InvalidArgument.with_context("read-only test IO"))
        }

        fn seek(&mut self, pos: std::io::SeekFrom) -> Result<u64> {
            self.pos = match pos {
                std::io::SeekFrom::Start(p) => p as usize,
                std::io::SeekFrom::Current(d) => (self.pos as i64 + d) as usize,
                std::io::SeekFrom::End(d) => (self.buf.len() as i64 + d) as usize,
            };
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.buf.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    #[test]
    fn read_header_exposes_anim_background_as_extradata() {
        let mut vp8x = vec![VP8X_FLAG_ANIMATION, 0, 0, 0];
        vp8x.extend_from_slice(&30u32.to_le_bytes()[..3]);
        vp8x.extend_from_slice(&20u32.to_le_bytes()[..3]);
        // ANIM background BGRA 30 20 10 FF, loop count 0.
        let anim = [0x30u8, 0x20, 0x10, 0xFF, 0, 0];
        let data = riff(&[
            (b"VP8X", &vp8x),
            (b"ANIM", &anim),
            (b"ANMF", &anmf_payload(100)),
        ]);
        let mut io = BufferedIo::new(Box::new(MemIo { buf: data, pos: 0 }));
        let header = WebpDemuxer::new().read_header(&mut io).unwrap();
        let params = &header.streams[0].codec_params;
        assert_eq!(params.codec_id, CodecId::WebpAnim);
        // The decoder reads extradata as BGRA and converts it to ARGB.
        assert_eq!(params.extradata, vec![0x30, 0x20, 0x10, 0xFF]);
    }

    #[test]
    fn clamped_duration_matches_ffmpeg_demuxer() {
        assert_eq!(clamped_duration_ms(0), 100);
        assert_eq!(clamped_duration_ms(10), 100);
        assert_eq!(clamped_duration_ms(11), 11);
        assert_eq!(clamped_duration_ms(0xFF_FFFF), 0xFF_FFFF);
    }

    #[test]
    fn scan_header_uses_vp8x_canvas() {
        let mut vp8x = vec![0x10u8, 0, 0, 0];
        vp8x.extend_from_slice(&639u32.to_le_bytes()[..3]);
        vp8x.extend_from_slice(&479u32.to_le_bytes()[..3]);
        let data = riff(&[(b"VP8X", &vp8x), (b"ALPH", &[0x01, 1, 2])]);
        let info = scan_header(&data).unwrap();
        assert_eq!((info.width, info.height), (640, 480));
        assert_eq!(info.pixel_format, PixelFormat::Yuva420p);
    }

    #[test]
    fn scan_header_reads_iccp_chunk() {
        let mut vp8x = vec![VP8X_FLAG_ICC, 0, 0, 0];
        vp8x.extend_from_slice(&1u32.to_le_bytes()[..3]);
        vp8x.extend_from_slice(&1u32.to_le_bytes()[..3]);
        let profile = [0u8, 1, 2, 3, 4];
        let vp8l = [0x2F, 0x01, 0x40, 0, 0];
        let data = riff(&[(b"VP8X", &vp8x), (b"ICCP", &profile), (b"VP8L", &vp8l)]);
        let info = scan_header(&data).unwrap();
        assert_eq!(info.iccp.as_deref(), Some(&profile[..]));
        assert_eq!((info.width, info.height), (2, 2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_format::demuxer::SeekFlags;
    use oxmpeg_format::io::IoContext;

    struct TestIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl IoContext for TestIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let n = (self.data.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let end = self.pos + buf.len();
            if end > self.data.len() {
                self.data.resize(end, 0);
            }
            self.data[self.pos..end].copy_from_slice(buf);
            self.pos = end;
            Ok(buf.len())
        }

        fn seek(&mut self, pos: std::io::SeekFrom) -> Result<u64> {
            self.pos = match pos {
                std::io::SeekFrom::Start(p) => p as usize,
                std::io::SeekFrom::Current(d) => (self.pos as i64 + d) as usize,
                std::io::SeekFrom::End(d) => (self.data.len() as i64 + d) as usize,
            };
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    // Simple test to verify byte seek works
    #[test]
    fn seek_by_byte_offset() {
        // Create test data
        let mut test_io = TestIo {
            data: Vec::new(),
            pos: 0,
        };

        // Fill with test data
        for i in 0..1000u8 {
            test_io.write(&[i]).unwrap();
        }
        test_io.seek(std::io::SeekFrom::Start(0)).unwrap();
        test_io.seek(std::io::SeekFrom::Start(500), 0).unwrap();

        // Verify position
        assert_eq!(test_io.pos, 500);
    }
}
