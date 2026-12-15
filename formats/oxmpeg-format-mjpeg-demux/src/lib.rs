#![forbid(unsafe_code)]
//! Raw MJPEG / JPEG demuxer.
//!
//! One packet per JPEG image, delimited by SOI..EOI markers. This
//! mirrors FFmpeg's raw MJPEG demuxer (`libavformat/rawdec.c`,
//! `FF_DEF_RAWVIDEO_DEMUXER2(mjpeg, ...)` with `mjpeg_probe`) combined
//! with the image2 single-image behaviour for `.jpg` files: FFmpeg's
//! `mjpeg_parser.c` splits the raw stream at frame boundaries.
//!
//! Reference: FFmpeg `libavformat/rawdec.c:mjpeg_probe` and
//! `libavcodec/mjpeg_parser.c`.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec_mjpeg::probe_frame_params;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_EXTENSION,
    ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

const READ_CHUNK_SIZE: usize = 32 * 1024;
/// FFmpeg's raw video demuxers default to a 25 fps frame rate
/// (`avpriv_set_pts_info(st, 64, 1, 1200000)` with `avg_frame_rate`
/// derived from the `framerate` option, default 25). The JPEG pipe
/// demuxer used for `.mjpg` reports 1/25 similarly.
const TIME_BASE: Rational = Rational::new(1, 25);

pub struct MjpegDemuxer {
    buffer: Vec<u8>,
    eof: bool,
    /// Index of the next packet to emit; used as its PTS in TIME_BASE units.
    packet_index: i64,
}

impl MjpegDemuxer {
    pub fn new() -> Self {
        Self {
            buffer: Vec::new(),
            eof: false,
            packet_index: 0,
        }
    }

    fn fill(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.eof {
            return Ok(());
        }
        let chunk = io.read_up_to(READ_CHUNK_SIZE)?;
        if chunk.is_empty() {
            self.eof = true;
        } else {
            self.buffer.extend_from_slice(&chunk);
        }
        Ok(())
    }

    /// Drop garbage before the first SOI marker, keeping a trailing
    /// lone 0xFF that may be half of a split marker.
    fn align_to_soi(&mut self) {
        if let Some(pos) = find_marker(&self.buffer, 0, 0xD8) {
            if pos > 0 {
                self.buffer.drain(..pos);
            }
        } else if self.buffer.len() > 1 {
            let keep = if self.buffer.last() == Some(&0xFF) {
                1
            } else {
                0
            };
            let drop = self.buffer.len() - keep;
            self.buffer.drain(..drop);
        }
    }

    /// Packet length if a complete frame is buffered, else None.
    /// A frame ends at its EOI when another SOI follows, or at EOF.
    fn packet_len(&mut self) -> Option<usize> {
        self.align_to_soi();
        if self.buffer.len() < 4 {
            return None;
        }
        match find_marker(&self.buffer, 2, 0xD8) {
            Some(next_soi) => {
                // Packet runs to just after the EOI preceding the next
                // SOI when present, otherwise right up to the next SOI.
                let before = &self.buffer[..next_soi];
                match rfind_marker(before, 0xD9) {
                    Some(eoi) => Some(eoi + 2),
                    None => Some(next_soi),
                }
            }
            None if self.eof => Some(self.buffer.len()),
            None => None,
        }
    }
}

impl Default for MjpegDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// Find `FF code` at or after `from`, skipping `FF` fill bytes. Returns
/// the index of the 0xFF byte.
fn find_marker(data: &[u8], from: usize, code: u8) -> Option<usize> {
    let mut i = from;
    while i + 1 < data.len() {
        if data[i] == 0xFF && data[i + 1] == code {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn rfind_marker(data: &[u8], code: u8) -> Option<usize> {
    if data.len() < 2 {
        return None;
    }
    (0..=data.len() - 2)
        .rev()
        .find(|&i| data[i] == 0xFF && data[i + 1] == code)
}

impl Demuxer for MjpegDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // Probe the first frame for dimensions and pixel format, like
        // FFmpeg's find_stream_info does for raw streams. The buffered
        // bytes are kept for read_packet.
        for _ in 0..16 {
            if probe_frame_params(&self.buffer).is_some() || self.eof {
                break;
            }
            self.fill(io)?;
        }
        let (width, height, pixel_format) =
            probe_frame_params(&self.buffer).unwrap_or((0, 0, PixelFormat::None));
        let mut params = CodecParameters::new(CodecId::Mjpeg, MediaType::Video);
        params.width = width;
        params.height = height;
        params.pixel_format = pixel_format;
        params.bits_per_raw_sample = 8;
        params.time_base = TIME_BASE;
        let mut stream = Stream::new(0, params);
        stream.time_base = TIME_BASE;
        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: Default::default(),
            duration: NOPTS_VALUE,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        loop {
            if let Some(len) = self.packet_len() {
                if len == 0 {
                    if self.eof {
                        return Err(Error::Eof);
                    }
                    self.fill(io)?;
                    continue;
                }
                let bytes: Vec<u8> = self.buffer.drain(..len).collect();
                let mut pkt = Packet::from_slice(&bytes);
                pkt.stream_index = 0;
                pkt.pts = self.packet_index;
                pkt.dts = self.packet_index;
                pkt.duration = 1;
                pkt.flags |= PacketFlags::KEY;
                self.packet_index += 1;
                return Ok(pkt);
            }
            if self.eof {
                return Err(Error::Eof);
            }
            self.fill(io)?;
        }
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        _stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        self.buffer.clear();
        self.eof = false;
        if flags.contains(SeekFlags::BYTE) {
            io.seek(timestamp.max(0) as u64)?;
            self.packet_index = 0;
        } else {
            io.seek(0)?;
            self.packet_index = 0;
        }
        Ok(())
    }

    fn supports_byte_seek(&self) -> bool {
        true
    }
}

struct MjpegDemuxerFactory;

impl DemuxerFactory for MjpegDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "mjpeg",
            long_name: "raw MJPEG video",
            extensions: "mjpg,mjpeg,mpo,jpg,jpeg",
            mime_types: "image/jpeg,video/mjpeg",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // FFmpeg libavformat/rawdec.c mjpeg_probe: walk the marker
        // state machine SOI -> SOF -> SOS -> EOI and score by frame
        // count and invalid markers.
        let buf = data.buf;
        let filename = data.filename.to_lowercase();
        let by_extension = filename.ends_with(".mjpg")
            || filename.ends_with(".mjpeg")
            || filename.ends_with(".mpo")
            || filename.ends_with(".jpg")
            || filename.ends_with(".jpeg");
        let mut state: u16 = 0;
        let mut nb_invalid = 0u32;
        let mut nb_frames = 0u32;
        let mut i = 0usize;
        while i + 1 < buf.len() {
            if buf[i] != 0xFF {
                i += 1;
                continue;
            }
            let c = buf[i + 1];
            i += 2;
            match c {
                0xFF | 0x00 => continue,
                0xD8 => state = 0xD8,
                0xC0 | 0xC1 | 0xC2 | 0xC3 | 0xC5 | 0xC6 | 0xC7 | 0xF7 => {
                    if state == 0xD8 {
                        state = 0xC0;
                    } else {
                        nb_invalid += 1;
                    }
                }
                0xDA => {
                    if state == 0xC0 {
                        state = 0xDA;
                    } else {
                        nb_invalid += 1;
                    }
                }
                0xD9 => {
                    if state == 0xDA {
                        state = 0xD9;
                        nb_frames += 1;
                    } else {
                        nb_invalid += 1;
                    }
                }
                0x01 | 0xD0..=0xD7 => {}
                _ => {
                    if (0x02..=0xBF).contains(&c) || c == 0xC8 {
                        // Segment markers (APPn, DQT, DHT, ...) carry a
                        // length; the probe state machine in FFmpeg
                        // does not skip their payloads either, but data
                        // bytes are overwhelmingly not valid markers
                        // for the counter purposes here. Count only
                        // sequence-breaking markers as invalid when a
                        // frame is in progress past SOS.
                        if state == 0xDA {
                            nb_invalid += 1;
                        }
                    }
                }
            }
        }
        let mut best = if by_extension {
            PROBE_SCORE_EXTENSION
        } else {
            0
        };
        if nb_frames > 0 && nb_invalid * 4 + 1 < nb_frames {
            best = best.max(25);
            if nb_invalid == 0 && nb_frames > 2 {
                best = best.max(25);
            }
        } else if nb_invalid == 0 && nb_frames > 0 {
            best = best.max(25);
        }
        if by_extension && (buf.starts_with(&[0xFF, 0xD8]) || nb_frames > 0) {
            best = best.max(PROBE_SCORE_EXTENSION);
        }
        best
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(MjpegDemuxer::new()))
    }
}

inventory::submit!(&MjpegDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_scores_jpeg_start() {
        let data = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x08, 0x08, 0x00, 0x08, 0x00, 0x08,
        ];
        let probe = ProbeData {
            filename: "still.jpg",
            buf: &data,
        };
        assert_eq!(MjpegDemuxerFactory.probe(&probe), PROBE_SCORE_EXTENSION);
    }

    #[test]
    fn probe_rejects_avi() {
        let probe = ProbeData {
            filename: "clip.avi",
            buf: b"RIFFxxxxAVI ",
        };
        assert_eq!(MjpegDemuxerFactory.probe(&probe), 0);
    }

    #[test]
    fn find_and_rfind_marker() {
        let data = [0x00, 0xFF, 0xD8, 0x01, 0xFF, 0xD9];
        assert_eq!(find_marker(&data, 0, 0xD8), Some(1));
        assert_eq!(rfind_marker(&data, 0xD9), Some(4));
    }
}
