//! H.264 4:4:4 reconstruction regression test.
//!
//! `reinit-small_420_8-to-large_444_10.h264` switches mid-stream from a small
//! 4:2:0 8-bit stream to a 352x288 High 4:4:4 Predictive 10-bit CABAC stream.
//! The tail from the first 4:4:4 SPS is self-contained, so it is extracted and
//! decoded on its own. Expected values are the framecrc CRCs of FFmpeg's
//! decode of the same tail (`ffmpeg_g -bitexact -i tail -f framecrc -`).
//!
//! This covers the 4:4:4 paths: entropy syntax per plane (Cb/Cr coded like
//! luma), 16-block-per-plane macroblock storage, per-plane intra prediction /
//! IDCT / dequant QP, luma qpel motion compensation on all planes, and 4:4:4
//! deblocking.
//!
//! References: FFmpeg `h264_cavlc.c`/`h264_cabac.c` (decode_luma_residual for
//! p=0..2), `h264_mb.c` (hl_decode_mb_444), `h264_loopfilter.c`.

use std::path::PathBuf;

// Ensure codec and format registrations are linked.
use oxmpeg_codec_h264 as _;
use oxmpeg_format_h264 as _;

use oxmpeg_codec::registry;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::FrameData;
use oxmpeg_format::context::InputContext;

fn reinit_sample() -> Option<PathBuf> {
    let dir = std::env::var("FATE_SUITE").ok()?;
    let path = PathBuf::from(dir)
        .join("h264")
        .join("reinit-small_420_8-to-large_444_10.h264");
    path.exists().then_some(path)
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bit(&mut self) -> Option<u32> {
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - (self.pos % 8))) & 1;
        self.pos += 1;
        Some(u32::from(bit))
    }

    fn bits(&mut self, n: usize) -> Option<u32> {
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bit()?;
        }
        Some(v)
    }

    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        let suffix = self.bits(zeros as usize)?;
        Some((1u32 << zeros) - 1 + suffix)
    }
}

/// Remove emulation prevention bytes (00 00 03 -> 00 00).
fn unescape(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut zeros = 0;
    for &b in data {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    out
}

/// Parse chroma_format_idc from an SPS RBSP payload (after the NAL header byte).
fn sps_chroma_format(payload: &[u8]) -> Option<u32> {
    let rbsp = unescape(payload);
    let mut r = BitReader::new(&rbsp);
    let profile_idc = r.bits(8)?;
    r.bits(8)?; // constraint flags + reserved
    r.bits(8)?; // level_idc
    r.ue()?; // seq_parameter_set_id
    match profile_idc {
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135 => r.ue(),
        _ => Some(1),
    }
}

/// Offset of the start code of the first 4:4:4 SPS in an Annex B stream.
fn find_444_sps(data: &[u8]) -> Option<usize> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i);
            i += 3;
        } else {
            i += 1;
        }
    }
    for (k, &s) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(data.len());
        let nal = &data[s + 3..end];
        if !nal.is_empty() && nal[0] & 0x1F == 7 && sps_chroma_format(&nal[1..]) == Some(3) {
            return Some(s);
        }
    }
    None
}

/// FFmpeg's non-standard Adler-32: `av_adler32_update(0, ...)` starts with
/// s1 = s2 = 0 rather than the RFC 1950 s1 = 1.
fn ffmpeg_adler32(data: &[u8]) -> u32 {
    let mut hasher = adler2::Adler32::from_checksum(0);
    hasher.write_slice(data);
    hasher.checksum()
}

/// Decode the 4:4:4 tail of the reinit sample into framecrc CRCs.
fn decode_444_tail_crcs() -> Vec<u32> {
    let Some(sample) = reinit_sample() else {
        return Vec::new();
    };
    let data = std::fs::read(&sample).unwrap();
    let offset = find_444_sps(&data).expect("444 SPS in reinit sample");
    let tail = &data[offset..];

    let tmp = std::env::temp_dir().join(format!("oxmpeg-444-tail-{}.h264", std::process::id()));
    std::fs::write(&tmp, tail).unwrap();

    let mut input = InputContext::open(tmp.to_str().unwrap()).unwrap();
    let params = input.streams[0].codec_params.clone();
    let factory = registry::find_decoder(params.codec_id).unwrap();
    let mut decoder = factory.create(params).unwrap();
    let mut crcs = Vec::new();

    let drain = |decoder: &mut Box<dyn oxmpeg_codec::decoder::Decoder>, crcs: &mut Vec<u32>| {
        loop {
            match decoder.receive_frame() {
                Ok(frame) => {
                    if let FrameData::Video(v) = frame.data {
                        let mut packed = Vec::new();
                        for plane in &v.planes {
                            let bytes_per_sample = 2usize;
                            let width = match v.format.name() {
                                n if n.contains("444") => v.width as usize,
                                _ => unreachable!("expected 4:4:4 output"),
                            };
                            let height = match v.format.name() {
                                n if n.contains("444") => v.height as usize,
                                _ => unreachable!(),
                            };
                            let data = plane.buffer.data();
                            for row in 0..height {
                                let start = plane.offset + row * plane.linesize;
                                packed.extend_from_slice(
                                    &data[start..start + width * bytes_per_sample],
                                );
                            }
                        }
                        crcs.push(ffmpeg_adler32(&packed));
                    }
                }
                Err(Error::Again) | Err(Error::Eof) => break,
                Err(e) => panic!("receive_frame: {e:?}"),
            }
        }
    };

    loop {
        match input.read_packet() {
            Ok(pkt) => {
                decoder.send_packet(Some(&pkt)).unwrap();
                drain(&mut decoder, &mut crcs);
            }
            Err(Error::Eof) => {
                let _ = decoder.send_packet(None);
                drain(&mut decoder, &mut crcs);
                break;
            }
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    let _ = std::fs::remove_file(&tmp);
    crcs
}

#[test]
fn fate_h264_444_reinit_tail_bitexact() {
    let crcs = decode_444_tail_crcs();
    if crcs.is_empty() {
        return; // sample not present
    }
    // FFmpeg framecrc CRCs for the extracted High 4:4:4 Predictive 10-bit
    // CABAC tail (352x288, 50 frames, one IDR every 17 frames).
    let expected: [u32; 50] = [
        0xfaba3fe4, 0x0369a227, 0xe62cb2b1, 0x851d9e78, 0x6847b938, 0x48eb702e, 0x3eb52eec,
        0xf880edf8, 0xf7ac1860, 0x3ead29f3, 0x6db1860a, 0x72ee9271, 0xa8b643e4, 0x22a95a3e,
        0x4e8aa877, 0x9545cfcf, 0x42d820e0, 0xe701ea6f, 0x05f61a49, 0xc1de9f65, 0x2b121933,
        0x4de4e185, 0x01c6fb05, 0x1fbf8603, 0x9d8f2fd4, 0xb7d6f14e, 0x503c33a9, 0x051e8b02,
        0xeff7c286, 0xeb80088a, 0xffbc6cec, 0x42d55e9d, 0x4898c507, 0x2c2411b5, 0xd70a34a4,
        0xce5e64f5, 0x7790d293, 0xac5b44fb, 0xae4c2921, 0x373a26bb, 0x3aa3fed4, 0x4f4b1496,
        0x4760fe2b, 0x9e38af43, 0xd7c66f6e, 0xf6cb1649, 0xb0591bf1, 0xb507b282, 0xfb53c6e5,
        0x5410f10f,
    ];
    assert_eq!(crcs.len(), expected.len(), "frame count");
    for (i, (got, want)) in crcs.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got, want, "frame {i} CRC");
    }
}
