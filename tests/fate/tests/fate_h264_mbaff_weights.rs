//! H.264 MBAFF B-frame implicit weighted prediction regression test.
//!
//! `interlaced_crop.mp4` is an MBAFF stream with B slices that use
//! weighted_bipred_idc=2 (implicit bi-prediction). Field-coded B macroblocks
//! must index the implicit weight table in FFmpeg's field-view domain
//! (`implicit_weight[(16 + ref) ^ (mb_y & 1)][...][mb_y & 1]`, with the
//! per-field tables built from field POCs) and the single-ref shortcut must be
//! skipped for MBAFF (h264_slice.c implicit_weight_table, h264_mb_template.c,
//! h264_mb.c).
//!
//! Expected values are Adler-32 checksums of FFmpeg's decoded frames
//! (`ffmpeg_g -i interlaced_crop.mp4 -f rawvideo -pix_fmt yuv420p -`), one per
//! output frame, using FFmpeg's non-standard Adler init of zero.

use std::path::{Path, PathBuf};

// Ensure codec and format registrations are linked.
use oxmpeg_codec_h264 as _;
use oxmpeg_format_h264 as _;
use oxmpeg_format_mp4 as _;

use oxmpeg_codec::registry;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::FrameData;
use oxmpeg_format::context::InputContext;

fn sample(name: &str) -> Option<PathBuf> {
    let dir = std::env::var("FATE_SUITE").ok()?;
    let path = PathBuf::from(dir).join("h264").join(name);
    path.exists().then_some(path)
}

/// FFmpeg's non-standard Adler-32: `av_adler32_update(0, ...)` starts with
/// s1 = s2 = 0 rather than the RFC 1950 s1 = 1.
fn ffmpeg_adler32(data: &[u8]) -> u32 {
    let mut hasher = adler2::Adler32::from_checksum(0);
    hasher.write_slice(data);
    hasher.checksum()
}

/// Decode every frame and return one Adler-32 per frame over the tightly
/// packed Y+U+V planes (FFmpeg rawvideo layout).
fn decode_crcs(path: &Path) -> Vec<u32> {
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let params = input.streams[0].codec_params.clone();
    let factory = registry::find_decoder(params.codec_id).unwrap();
    let mut decoder = factory.create(params).unwrap();
    let mut crcs = Vec::new();

    let drain = |decoder: &mut Box<dyn oxmpeg_codec::decoder::Decoder>, crcs: &mut Vec<u32>| {
        loop {
            match decoder.receive_frame() {
                Ok(frame) => {
                    let FrameData::Video(v) = frame.data else {
                        panic!("expected video frame");
                    };
                    assert_eq!(v.format.name(), "yuv420p", "sample is 4:2:0 8-bit");
                    let mut packed = Vec::new();
                    for (p, plane) in v.planes.iter().enumerate() {
                        let (w, h) = if p == 0 {
                            (v.width as usize, v.height as usize)
                        } else {
                            (v.width as usize / 2, v.height as usize / 2)
                        };
                        let data = plane.buffer.data();
                        for row in 0..h {
                            let start = plane.offset + row * plane.linesize;
                            packed.extend_from_slice(&data[start..start + w]);
                        }
                    }
                    crcs.push(ffmpeg_adler32(&packed));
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
    crcs
}

#[test]
fn fate_h264_mbaff_implicit_weights_bitexact() {
    let Some(sample) = sample("interlaced_crop.mp4") else {
        return; // sample not present
    };
    let crcs = decode_crcs(&sample);
    let expected: [u32; 126] = [
        0xa9cb7e5a, 0x73e47555, 0x87aac593, 0x5362a9dd, 0x46a50284, 0x79e440a1, 0xabd7564d,
        0xc68836af, 0x559f8a80, 0xce7dcaa5, 0x1378b1f4, 0xad94979c, 0x1e71255a, 0x65ac7ab1,
        0x0a0c8486, 0xc326864e, 0xb76e775d, 0x8dbb5e66, 0x21b2e208, 0x4c3cc396, 0x10e5a27c,
        0x3435afdb, 0xb87b814e, 0x8e600597, 0xb3e88b8c, 0xaf6ff85d, 0x8c9f8b0a, 0xc6d38731,
        0xe1c1d49e, 0xa52d82a7, 0xab3718bc, 0xb2f1fa8c, 0x906b103d, 0x02e78ba2, 0xf3210219,
        0xbdc8814a, 0xfecbcc2e, 0x64952883, 0xe51657a4, 0x67731891, 0x5e1fef0a, 0x5821d236,
        0x662734e8, 0xc5dbd34a, 0x5377f5cc, 0xe2106227, 0x0c0c2442, 0xafc77103, 0xe7ccee22,
        0x1b7c4d58, 0x1ccbd381, 0xc004bac9, 0x9704cc11, 0x4df2d481, 0x2a6112fc, 0x52d4c65a,
        0x322b7dcc, 0x94c5b934, 0xb8a212c3, 0x860bfc12, 0x9909e676, 0xdfaf82e4, 0x0e679c43,
        0x04625c6f, 0xdee6716a, 0xfab06d18, 0xd7581b39, 0xe9b4444f, 0x012c0672, 0x076b65e3,
        0xf3ffd53b, 0x7ff8fcd0, 0xd4c98ac8, 0xb538a830, 0xd0ecfaba, 0x179e6045, 0xfcec3e22,
        0xec2cea65, 0x8e48c180, 0x9acca8cb, 0x1826294b, 0xf62a3625, 0x0e69dbf5, 0xe960fa73,
        0x4db69150, 0x5b80984a, 0x51a384c4, 0x1691474d, 0xb7dd0e58, 0xa4315f74, 0x06c35e25,
        0xb7718ce5, 0x5c5f3314, 0x08a1b6b5, 0x35dd94dd, 0x0890db4c, 0x55fb9f8c, 0xb03ed6d6,
        0x59828bbe, 0xe36c32ca, 0x3a83eb0c, 0xa4e77478, 0x4adbb35e, 0x8267d16a, 0x5b6b2d0b,
        0x8a0617a3, 0x77134bcc, 0x9e88067f, 0xf7baa29a, 0xb2d00624, 0x911c42f4, 0x7a1a4f51,
        0x69c14300, 0x73e6f115, 0x44bfcab6, 0x354d97f0, 0x287f75f5, 0xbf9cfb15, 0x8f30ad56,
        0x22640194, 0xdcdd3ec8, 0xb19c41f6, 0x50603d90, 0xcc0d35d2, 0x273b33a9, 0x5d593766,
    ];
    assert_eq!(crcs.len(), expected.len(), "frame count");
    for (i, (got, want)) in crcs.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got, want, "frame {i} CRC");
    }
}
