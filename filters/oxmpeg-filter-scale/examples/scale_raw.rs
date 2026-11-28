//! Validation helper: scale raw yuv420p frames and print FFmpeg-style Adler-32.
//! Usage: scale_raw <file> <src_w> <src_h> <dst_w> <dst_h> [frame_index]

use std::env;
use std::fs;

use oxmpeg_filter_scale::Scaler;

fn adler32(data: &[u8]) -> u32 {
    let mut s1 = 0u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: scale_raw <file> <src_w> <src_h> <dst_w> <dst_h> [frame_index]");
        std::process::exit(1);
    }
    let data = fs::read(&args[1]).expect("read raw yuv");
    let sw: usize = args[2].parse().expect("src width");
    let sh: usize = args[3].parse().expect("src height");
    let dw: u32 = args[4].parse().expect("dst width");
    let dh: u32 = args[5].parse().expect("dst height");
    let frame = if args.len() >= 7 {
        args[6].parse::<usize>().expect("frame index")
    } else {
        0
    };
    let cw = sw.div_ceil(2);
    let ch = sh.div_ceil(2);
    let frame_size = sw * sh + 2 * cw * ch;
    let start = frame * frame_size;
    let end = start + frame_size;
    assert!(end <= data.len(), "frame {frame} outside raw file");
    let raw = &data[start..end];
    let scaler = Scaler::new(sw as u32, sh as u32, dw, dh).expect("scaler");
    if std::env::var_os("W15_DEBUG_FILTERS").is_some() {
        scaler.debug_filters();
    }
    let (y, u, v) = scaler
        .scale(
            &raw[..sw * sh],
            &raw[sw * sh..sw * sh + cw * ch],
            &raw[sw * sh + cw * ch..],
        )
        .expect("scale");
    let mut packed = Vec::with_capacity(y.len() + u.len() + v.len());
    packed.extend_from_slice(&y);
    packed.extend_from_slice(&u);
    packed.extend_from_slice(&v);
    println!(
        "frame {frame} size {} crc 0x{:08x}",
        packed.len(),
        adler32(&packed)
    );
}
