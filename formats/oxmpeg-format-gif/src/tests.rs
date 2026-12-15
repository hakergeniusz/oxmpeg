use super::*;
use oxmpeg_format::io::{BufferedIo, IoContext};
use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct MemIo {
    data: Arc<Mutex<Vec<u8>>>,
    pos: Arc<Mutex<u64>>,
}

impl MemIo {
    fn new(data: Vec<u8>) -> Self {
        Self {
            data: Arc::new(Mutex::new(data)),
            pos: Arc::new(Mutex::new(0)),
        }
    }
}

impl IoContext for MemIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let data = self.data.lock().unwrap();
        let mut pos = self.pos.lock().unwrap();
        let start = *pos as usize;
        if start >= data.len() {
            return Ok(0);
        }
        let n = buf.len().min(data.len() - start);
        buf[..n].copy_from_slice(&data[start..start + n]);
        *pos += n as u64;
        Ok(n)
    }
    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        let mut data = self.data.lock().unwrap();
        let mut pos = self.pos.lock().unwrap();
        let start = *pos as usize;
        let end = start + buf.len();
        if end > data.len() {
            data.resize(end, 0);
        }
        data[start..end].copy_from_slice(buf);
        *pos = end as u64;
        Ok(buf.len())
    }
    fn seek(&mut self, p: SeekFrom) -> Result<u64> {
        let mut pos = self.pos.lock().unwrap();
        *pos = match p {
            SeekFrom::Start(x) => x,
            SeekFrom::Current(d) => (*pos as i64 + d).max(0) as u64,
            SeekFrom::End(_) => self.data.lock().unwrap().len() as u64,
        };
        Ok(*pos)
    }
    fn tell(&mut self) -> Result<u64> {
        Ok(*self.pos.lock().unwrap())
    }
    fn size(&mut self) -> Result<u64> {
        Ok(self.data.lock().unwrap().len() as u64)
    }
    fn is_seekable(&self) -> bool {
        true
    }
}

/// One 2x2 frame, red/green checker, GCE delay 25cs.
fn sample_gif() -> Vec<u8> {
    // Build by hand with literal LZW codes: min code size 2,
    // codes: clear(4) idx0 idx1 idx1 idx0 EOI(5), 3 bits each:
    // bits LSB-first: 4,0,1,1,0,5 -> bytes computed manually in
    // the literal encoder of the codec crate would be ideal, but
    // this format crate must not depend on it; use a tiny local
    // literal encoder instead.
    fn lzw_literals(indices: &[u8], min_code_size: u8) -> Vec<u8> {
        let codesize = min_code_size as u32;
        let clear = 1u32 << codesize;
        let mut out = vec![min_code_size];
        let mut buf: u32 = 0;
        let mut bits = 0u32;
        let mut block: Vec<u8> = Vec::new();
        let mut cursize = codesize + 1;
        let mut top = 1u32 << cursize;
        let mut slot = clear + 2;
        let mut have_prev = false;
        let emit = |code: u32,
                    cursize: u32,
                    out: &mut Vec<u8>,
                    block: &mut Vec<u8>,
                    buf: &mut u32,
                    bits: &mut u32| {
            *buf |= code << *bits;
            *bits += cursize;
            while *bits >= 8 {
                block.push((*buf & 0xff) as u8);
                *buf >>= 8;
                *bits -= 8;
                if block.len() == 255 {
                    out.push(255);
                    out.extend_from_slice(block);
                    block.clear();
                }
            }
        };
        emit(clear, cursize, &mut out, &mut block, &mut buf, &mut bits);
        for &idx in indices {
            emit(
                idx as u32, cursize, &mut out, &mut block, &mut buf, &mut bits,
            );
            if have_prev && slot < top {
                slot += 1;
            }
            have_prev = true;
            if slot >= top && cursize < 12 {
                top <<= 1;
                cursize += 1;
            }
        }
        emit(
            clear + 1,
            cursize,
            &mut out,
            &mut block,
            &mut buf,
            &mut bits,
        );
        if bits > 0 {
            block.push((buf & 0xff) as u8);
        }
        if !block.is_empty() {
            out.push(block.len() as u8);
            out.extend_from_slice(&block);
        }
        out.push(0);
        out
    }
    let mut v = Vec::new();
    v.extend_from_slice(b"GIF89a");
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.push(0x80); // global palette, 2 entries
    v.push(0); // bg index
    v.push(0); // aspect
    v.extend_from_slice(&[255, 0, 0, 0, 255, 0]); // red, green
    // Comment extension.
    v.extend_from_slice(&[0x21, 0xfe, 5]);
    v.extend_from_slice(b"hello");
    v.push(0);
    // GCE delay 25.
    v.extend_from_slice(&[0x21, 0xf9, 4, 0, 25, 0, 0, 0]);
    // Image.
    v.push(0x2c);
    v.extend_from_slice(&0u16.to_le_bytes());
    v.extend_from_slice(&0u16.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.push(0);
    v.extend_from_slice(&lzw_literals(&[0, 1, 1, 0], 2));
    // Second image, no GCE (default delay 10).
    v.push(0x2c);
    v.extend_from_slice(&0u16.to_le_bytes());
    v.extend_from_slice(&0u16.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.push(0);
    v.extend_from_slice(&lzw_literals(&[1, 1, 0, 0], 2));
    v.push(0x3b);
    v
}

#[test]
fn probe_matches_gif_signature() {
    let gif = sample_gif();
    let factory = GifDemuxerFactory;
    let pd = ProbeData {
        filename: "x.gif",
        buf: &gif,
    };
    assert_eq!(factory.probe(&pd), PROBE_SCORE_MAX);
    let pd = ProbeData {
        filename: "x.bin",
        buf: b"NOPE1234",
    };
    assert_eq!(factory.probe(&pd), 0);
}

#[test]
fn header_reports_dimensions_frames_and_duration() {
    let gif = sample_gif();
    let io_mem = MemIo::new(gif.clone());
    let mut io = BufferedIo::new(Box::new(io_mem.clone()));
    let mut demux = GifDemuxer::new();
    let header = demux.read_header(&mut io).expect("header");
    assert_eq!(header.streams.len(), 1);
    let st = &header.streams[0];
    assert_eq!(st.codec_params.codec_id, CodecId::Gif);
    assert_eq!(st.codec_params.width, 2);
    assert_eq!(st.codec_params.height, 2);
    assert_eq!(st.nb_frames, 2);
    // FFmpeg's demuxer sums Graphic Control Extension delays only:
    // the GCE-less second frame contributes nothing (25 + 0).
    assert_eq!(st.duration, 25);
    assert_eq!(header.duration, 25);
    assert_eq!(header.metadata.get("comment"), Some("hello"));
}

#[test]
fn packets_split_per_frame_with_pts_and_prefix() {
    let gif = sample_gif();
    let io_mem = MemIo::new(gif.clone());
    let mut io = BufferedIo::new(Box::new(io_mem));
    let mut demux = GifDemuxer::new();
    demux.read_header(&mut io).expect("header");

    let p0 = demux.read_packet(&mut io).expect("packet 0");
    assert!(
        p0.data.data().starts_with(b"GIF89a"),
        "first packet carries header"
    );
    assert_eq!(p0.pts, 0);
    assert_eq!(p0.duration, 25);
    assert!(p0.flags.contains(PacketFlags::KEY));

    let p1 = demux.read_packet(&mut io).expect("packet 1");
    assert!(!p1.data.data().starts_with(b"GIF89a"));
    assert_eq!(p1.pts, 25);
    assert_eq!(p1.duration, 10);

    // Reassembled packets (minus ... they are raw slices) should
    // concatenate to the original file minus nothing.
    let mut joined = p0.data.data().to_vec();
    joined.extend_from_slice(p1.data.data());
    joined.push(0x3b);
    // The demuxer drops the NETSCAPE-less trailer byte only; the
    // comment extension is inside packet 0, so joined == gif.
    assert_eq!(joined, gif);
}

#[test]
fn truncated_inputs_error_instead_of_panicking() {
    let gif = sample_gif();
    for len in 0..gif.len() {
        let io_mem = MemIo::new(gif[..len].to_vec());
        let mut io = BufferedIo::new(Box::new(io_mem));
        let mut demux = GifDemuxer::new();
        if demux.read_header(&mut io).is_ok() {
            while demux.read_packet(&mut io).is_ok() {}
        }
    }
}

#[test]
fn seek_is_not_implemented() {
    let io_mem = MemIo::new(sample_gif());
    let mut io = BufferedIo::new(Box::new(io_mem));
    let mut demux = GifDemuxer::new();
    assert_eq!(
        demux.seek(&mut io, 0, 0, SeekFlags::empty()),
        Err(Error::PatchwelcomeNotImplemented)
    );
}

#[test]
fn muxer_factory_registered() {
    let f = oxmpeg_format::registry::find_muxer_by_name("gif").expect("gif muxer");
    assert_eq!(f.descriptor().video_codec, CodecId::Gif);
}
