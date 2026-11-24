//! Temporary debug utility: dump decoded VP8 frames as raw YUV420p.
//! Parses IVF directly so no extra crate dependencies are needed.
use std::io::Write;

use wedeo_codec::decoder::CodecParameters;
use wedeo_codec::registry;
use wedeo_core::codec_id::CodecId;
use wedeo_core::error::Error;
use wedeo_core::media_type::MediaType;
use wedeo_core::packet::Packet;

use wedeo_codec_vp8 as _;

fn read_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn dump_frame<W: Write>(out: &mut W, f: &wedeo_core::frame::Frame) {
    let v = f.video().unwrap();
    let w = v.width as usize;
    let h = v.height as usize;
    for (p, pw, ph) in [
        (&v.planes[0], w, h),
        (&v.planes[1], w / 2, h / 2),
        (&v.planes[2], w / 2, h / 2),
    ] {
        let data = p.buffer.data();
        for row in 0..ph {
            let start = p.offset + row * p.linesize;
            out.write_all(&data[start..start + pw]).unwrap();
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).unwrap();
    assert_eq!(&data[0..4], b"DKIF");
    let mut pos = 32usize;
    let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    let mut decoder = registry::find_decoder(CodecId::Vp8)
        .unwrap()
        .create(params)
        .unwrap();
    let mut out = std::fs::File::create(&args[2]).unwrap();
    let mut n = 0;
    while pos + 12 <= data.len() {
        let len = read_u32(&data[pos..]) as usize;
        let pts = u64::from_le_bytes(data[pos + 4..pos + 12].try_into().unwrap());
        pos += 12;
        let frame = &data[pos..pos + len];
        pos += len;
        let mut pkt = Packet::from_slice(frame);
        pkt.pts = pts as i64;
        if decoder.send_packet(Some(&pkt)).is_ok() {
            loop {
                match decoder.receive_frame() {
                    Ok(f) => {
                        dump_frame(&mut out, &f);
                        n += 1;
                    }
                    Err(Error::Again) => break,
                    Err(e) => panic!("recv {e:?}"),
                }
            }
        }
    }
    decoder.send_packet(None).unwrap();
    while let Ok(f) = decoder.receive_frame() {
        dump_frame(&mut out, &f);
        n += 1;
    }
    eprintln!("dumped {n} frames to {}", args[2]);
}
