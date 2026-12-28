#![forbid(unsafe_code)]
// IVF container demuxer for oxmpeg.
//
// IVF is a simple raw video container used by the VP8, VP9, and AV1 codecs.
// Format reference: https://wiki.multimedia.cx/index.php/IVF
//
// File structure:
//   [32-byte file header]
//   [12-byte frame header] [frame_size bytes of frame data]
//   [12-byte frame header] [frame_size bytes of frame data]
//   ...
//
// File header layout (all little-endian):
//   bytes  0-3 : magic "DKIF"
//   bytes  4-5 : version (u16le) — must be 0
//   bytes  6-7 : header_len (u16le) — must be 32
//   bytes  8-11: fourcc (4 ASCII bytes, e.g. "VP80", "VP90", "AV01")
//   bytes 12-13: width (u16le)
//   bytes 14-15: height (u16le)
//   bytes 16-19: fps_num (u32le)
//   bytes 20-23: fps_den (u32le)
//   bytes 24-27: num_frames (u32le)
//   bytes 28-31: unused (u32le)
//
// Frame header layout (all little-endian):
//   bytes  0-3 : frame_size (u32le)
//   bytes  4-11: pts (u64le)

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{debug, trace};

// ---------------------------------------------------------------------------
// IVF file header constants
// ---------------------------------------------------------------------------

const IVF_MAGIC: &[u8; 4] = b"DKIF";
const IVF_FILE_HEADER_LEN: usize = 32;
const IVF_FRAME_HEADER_LEN: usize = 12;

// ---------------------------------------------------------------------------
// IVF demuxer state
// ---------------------------------------------------------------------------

struct IvfDemuxer {
    /// Frame counter (used for DTS when PTS is unavailable).
    frame_count: i64,
    /// Whether the file header has been read.
    header_read: bool,
    /// Byte offset where the first frame begins (end of file header).
    data_offset: usize,
}

impl IvfDemuxer {
    fn new() -> Self {
        Self {
            frame_count: 0,
            header_read: false,
            data_offset: IVF_FILE_HEADER_LEN,
        }
    }
}

/// Map a 4-byte IVF fourcc to a `CodecId`.
///
/// Known mappings (case-insensitive in the spec; we match exact bytes):
///   "VP80" → Vp8
///   "VP90" → Vp9
///   "AV01" → Av1
fn fourcc_to_codec_id(fourcc: &[u8; 4]) -> Option<CodecId> {
    match fourcc {
        b"VP80" => Some(CodecId::Vp8),
        b"VP90" => Some(CodecId::Vp9),
        b"AV01" => Some(CodecId::Av1),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Demuxer trait implementation
// ---------------------------------------------------------------------------

impl Demuxer for IvfDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // Read the 32-byte file header.
        let mut hdr = [0u8; IVF_FILE_HEADER_LEN];
        io.read_exact(&mut hdr)?;

        // Validate magic.
        if &hdr[0..4] != IVF_MAGIC {
            return Err(Error::InvalidData);
        }

        // Parse fields.
        let version = u16::from_le_bytes([hdr[4], hdr[5]]);
        let header_len = u16::from_le_bytes([hdr[6], hdr[7]]) as usize;
        let header_len = if header_len < IVF_FILE_HEADER_LEN {
            IVF_FILE_HEADER_LEN
        } else {
            header_len
        };
        let fourcc: [u8; 4] = [hdr[8], hdr[9], hdr[10], hdr[11]];
        let width = u16::from_le_bytes([hdr[12], hdr[13]]) as u32;
        let height = u16::from_le_bytes([hdr[14], hdr[15]]) as u32;
        let fps_num = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
        let fps_den = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
        let num_frames = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
        // bytes 28-31: unused, intentionally skipped

        debug!(
            version,
            header_len,
            ?fourcc,
            width,
            height,
            fps_num,
            fps_den,
            num_frames,
            "IVF file header"
        );

        // Skip extra header bytes if header_len > 32.
        if header_len > IVF_FILE_HEADER_LEN {
            let extra = header_len - IVF_FILE_HEADER_LEN;
            let _ = io.read_up_to(extra)?;
        }

        // Validate version.
        if version != 0 {
            return Err(Error::InvalidData);
        }

        // Map fourcc → CodecId.
        let codec_id = fourcc_to_codec_id(&fourcc).unwrap_or(CodecId::None);

        // Build codec parameters.
        let mut params = CodecParameters::new(codec_id, MediaType::Video);
        params.width = width;
        params.height = height;
        params.pixel_format = PixelFormat::Yuv420p; // default; decoder will refine

        // Compute time base from fps.
        let time_base = if fps_num > 0 && fps_den > 0 {
            Rational::new(fps_den as i32, fps_num as i32)
        } else {
            Rational::new(1, 30)
        };

        let mut stream = Stream::new(0, params);
        stream.time_base = time_base;
        // FFmpeg's ivf_read_header (libavformat/ivfdec.c):
        //   st->nb_frames = avio_rl32(s->pb);  // bytes 24-27
        //   st->duration  = st->nb_frames;
        stream.nb_frames = num_frames as i64;
        stream.duration = num_frames as i64;

        self.header_read = true;
        self.data_offset = header_len;

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }

        // Read the 12-byte frame header.
        let mut fhdr = [0u8; IVF_FRAME_HEADER_LEN];
        match io.read_exact(&mut fhdr) {
            Ok(()) => {}
            Err(Error::Eof) => return Err(Error::Eof),
            Err(e) => return Err(e),
        }

        let frame_size = u32::from_le_bytes([fhdr[0], fhdr[1], fhdr[2], fhdr[3]]) as usize;
        let pts = i64::from_le_bytes([
            fhdr[4], fhdr[5], fhdr[6], fhdr[7], fhdr[8], fhdr[9], fhdr[10], fhdr[11],
        ]);

        trace!(
            frame = self.frame_count,
            frame_size, pts, "IVF frame header"
        );

        if frame_size == 0 {
            return Err(Error::InvalidData);
        }

        // Read the frame payload.
        let frame_data = io.read_up_to(frame_size)?;
        if frame_data.is_empty() {
            return Err(Error::Eof);
        }
        if frame_data.len() < frame_size {
            // Truncated frame — return what we have.
        }

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&frame_data);
        pkt.pts = pts;
        pkt.dts = pts;
        pkt.duration = 1;
        pkt.stream_index = 0;

        // IVF doesn't have a keyframe flag; mark frame 0 as keyframe,
        // and for VP9 the decoder will refine this from the frame header.
        if self.frame_count == 0 {
            pkt.flags = PacketFlags::KEY;
        }

        self.frame_count += 1;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        _stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        let backward = flags.contains(SeekFlags::BACKWARD);
        io.seek(self.data_offset as u64)?;
        let mut frame_idx: i64 = 0;
        let mut cand_pos: Option<u64> = None;
        let mut cand_idx: i64 = 0;
        loop {
            let pos = io.tell()? as usize;
            let mut fhdr = [0u8; IVF_FRAME_HEADER_LEN];
            match io.read_exact(&mut fhdr) {
                Ok(()) => {}
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
            let frame_size = u32::from_le_bytes([fhdr[0], fhdr[1], fhdr[2], fhdr[3]]) as usize;
            let pts = i64::from_le_bytes([
                fhdr[4], fhdr[5], fhdr[6], fhdr[7], fhdr[8], fhdr[9], fhdr[10], fhdr[11],
            ]);
            if backward {
                if pts <= timestamp {
                    cand_pos = Some(pos as u64);
                    cand_idx = frame_idx;
                } else {
                    if cand_pos.is_none() {
                        cand_pos = Some(pos as u64);
                        cand_idx = frame_idx;
                    }
                    break;
                }
            } else if pts >= timestamp {
                cand_pos = Some(pos as u64);
                cand_idx = frame_idx;
                break;
            } else {
                cand_pos = Some(pos as u64);
                cand_idx = frame_idx;
            }
            let next = pos + IVF_FRAME_HEADER_LEN + frame_size;
            if frame_size == 0 {
                break;
            }
            io.seek(next as u64)?;
            frame_idx += 1;
        }
        let target_pos = cand_pos.unwrap_or(self.data_offset as u64);
        io.seek(target_pos)?;
        self.frame_count = cand_idx;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// DemuxerFactory
// ---------------------------------------------------------------------------

struct IvfDemuxerFactory;

impl DemuxerFactory for IvfDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "ivf",
            long_name: "IVF (On2/Google VP8/VP9 Container)",
            extensions: "ivf",
            mime_types: "video/x-ivf",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        if buf.len() >= 4 && &buf[0..4] == IVF_MAGIC {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(IvfDemuxer::new()))
    }
}

inventory::submit!(&IvfDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;

    use oxmpeg_format::io::{BufferedIo, IoContext};

    use super::*;

    /// In-memory I/O, mirroring the test helper in `oxmpeg-format-wv`.
    struct MemIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let n = buf.len().min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::InvalidArgument)
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let p = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => self.data.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = p.max(0) as usize;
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

    /// Build a minimal 32-byte IVF file header ("DKIF", VP90, 640x360,
    /// 30/1 fps, `num_frames` total frames, unused trailing field = 0).
    fn ivf_header(num_frames: u32) -> Vec<u8> {
        let mut h = [0u8; IVF_FILE_HEADER_LEN];
        h[0..4].copy_from_slice(IVF_MAGIC);
        h[6..8].copy_from_slice(&(IVF_FILE_HEADER_LEN as u16).to_le_bytes());
        h[8..12].copy_from_slice(b"VP90");
        h[12..14].copy_from_slice(&640u16.to_le_bytes());
        h[14..16].copy_from_slice(&360u16.to_le_bytes());
        h[16..20].copy_from_slice(&30u32.to_le_bytes());
        h[20..24].copy_from_slice(&1u32.to_le_bytes());
        h[24..28].copy_from_slice(&num_frames.to_le_bytes());
        h[28..32].copy_from_slice(&0u32.to_le_bytes());
        h.to_vec()
    }

    #[test]
    fn header_sets_stream_nb_frames_and_duration() {
        // FFmpeg's ivf_read_header assigns st->nb_frames and st->duration
        // from the total frame count stored at file-header bytes 24-27.
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: ivf_header(100),
            pos: 0,
        }));
        let mut demuxer = IvfDemuxer::new();
        let header = demuxer.read_header(&mut io).expect("IVF header must parse");

        assert_eq!(header.streams.len(), 1);
        let stream = &header.streams[0];
        assert_eq!(
            stream.nb_frames, 100,
            "stream nb_frames must come from the IVF header"
        );
        assert_eq!(stream.duration, 100, "stream duration must equal nb_frames");
    }

    #[test]
    fn header_with_zero_frames_leaves_fields_zero() {
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: ivf_header(0),
            pos: 0,
        }));
        let mut demuxer = IvfDemuxer::new();
        let header = demuxer.read_header(&mut io).expect("IVF header must parse");

        assert_eq!(header.streams[0].nb_frames, 0);
        assert_eq!(header.streams[0].duration, 0);
    }

    /// Build an IVF file from explicit per-frame PTS values. Each frame carries
    /// a small payload so the frame headers are real.
    fn ivf_from_pts(fps_num: u32, fps_den: u32, pts: &[u64]) -> Vec<u8> {
        let mut out = ivf_header(pts.len() as u32);
        out[16..20].copy_from_slice(&fps_num.to_le_bytes());
        out[20..24].copy_from_slice(&fps_den.to_le_bytes());
        for &p in pts {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&p.to_le_bytes());
            out.extend_from_slice(&[1, 2, 3, 4]);
        }
        out
    }

    fn seek_and_next(
        data: Vec<u8>,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<Packet> {
        let mut io = BufferedIo::new(Box::new(MemIo { data, pos: 0 }));
        let mut dmx = IvfDemuxer::new();
        dmx.read_header(&mut io).expect("IVF header must parse");
        dmx.seek(&mut io, 0, timestamp, flags).expect("seek must succeed");
        dmx.read_packet(&mut io)
    }

    #[test]
    fn seek_forward_lands_on_first_frame_at_or_after_target() {
        let pts: Vec<u64> = (0..100).map(|i| i as u64).collect();
        let data = ivf_from_pts(30, 1, &pts);
        let pkt = seek_and_next(data, 50, SeekFlags::ANY).expect("seek");
        assert_eq!(
            pkt.pts, 50,
            "forward seek to 50 should land on frame 50"
        );
    }

    #[test]
    fn seek_to_zero_returns_first_packet() {
        let pts: Vec<u64> = (0..100).map(|i| i as u64).collect();
        let data = ivf_from_pts(30, 1, &pts);
        let pkt = seek_and_next(data, 0, SeekFlags::ANY).expect("seek");
        assert_eq!(pkt.pts, 0);
    }

    #[test]
    fn seek_backward_lands_on_last_frame_at_or_before_target() {
        let pts: Vec<u64> = (0..100).map(|i| i as u64).collect();
        let data = ivf_from_pts(30, 1, &pts);
        let pkt = seek_and_next(data, 50, SeekFlags::BACKWARD).expect("seek");
        assert_eq!(
            pkt.pts, 50,
            "backward seek to 50 should land on frame 50"
        );
    }

    #[test]
    fn seek_past_end_returns_last_frame() {
        let pts: Vec<u64> = (0..100).map(|i| i as u64).collect();
        let data = ivf_from_pts(30, 1, &pts);
        let pkt = seek_and_next(data, 1000, SeekFlags::ANY).expect("seek");
        assert_eq!(
            pkt.pts, 99,
            "seek past the end should land on the last frame"
        );
    }

    #[test]
    fn seek_then_continuous_stream_matches_sequential() {
        let pts: Vec<u64> = (0..200).map(|i| i as u64).collect();
        let data = ivf_from_pts(30, 1, &pts);
        // Baseline: a fresh demuxer that skips the first 100 frames.
        let mut dmx2 = IvfDemuxer::new();
        let mut io2 = BufferedIo::new(Box::new(MemIo { data: data.clone(), pos: 0 }));
        dmx2.read_header(&mut io2).unwrap();
        for _ in 0..100 {
            dmx2.read_packet(&mut io2).unwrap();
        }
        // Seek to 100 and compare the next 5 packets.
        let mut dmx = IvfDemuxer::new();
        let mut io = BufferedIo::new(Box::new(MemIo { data, pos: 0 }));
        dmx.read_header(&mut io).unwrap();
        dmx.seek(&mut io, 0, 100, SeekFlags::ANY).unwrap();
        for k in 0..5 {
            let a = dmx.read_packet(&mut io).unwrap();
            let b = dmx2.read_packet(&mut io2).unwrap();
            assert_eq!(a.pts, b.pts, "packet {} mismatch", k);
            assert_eq!(a.data.data().to_vec(), b.data.data().to_vec());
        }
    }
}

