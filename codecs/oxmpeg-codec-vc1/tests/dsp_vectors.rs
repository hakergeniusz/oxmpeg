//! Env-gated DSP vector dump for cross-checking against FFmpeg's C
//! VC1DSP/HpelDSP/H264Chroma (VC1_DSP_DUMP=1 cargo test -- --nocapture).

use oxmpeg_codec_vc1::dsp::*;

fn src() -> Vec<u8> {
    let mut s = vec![0u8; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            s[y * 64 + x] = ((x * 7 + y * 13 + ((x * y) >> 2)) & 0xff) as u8;
        }
    }
    s
}

#[test]
fn dump_vectors() {
    if std::env::var("VC1_DSP_DUMP").is_err() {
        return;
    }
    let s = src();
    for sz in 0..2usize {
        let w = if sz == 1 { 8 } else { 16 };
        for dxy in 0..16usize {
            for rnd in 0..2usize {
                let mut dst = vec![0u8; 16 * 16];
                put_vc1_mspel_at(
                    &mut dst,
                    16,
                    &s,
                    64,
                    8,
                    8,
                    w,
                    w,
                    dxy & 3,
                    dxy >> 2,
                    rnd == 1,
                );
                print!("mspel {} {} {}:", sz, dxy, rnd);
                for y in 0..w {
                    for x in 0..w {
                        print!(" {}", dst[y * 16 + x]);
                    }
                }
                println!();
            }
        }
    }
    for sz in 0..2usize {
        let w = if sz == 1 { 8 } else { 16 };
        for dxy in 0..4usize {
            for rnd in 0..2usize {
                let mut dst = vec![0u8; 16 * 16];
                put_pixels_at(&mut dst, 16, &s, 64, 8, 8, w, w, dxy, rnd == 1);
                print!("hpel {} {} {}:", sz, dxy, rnd);
                for y in 0..w {
                    for x in 0..w {
                        print!(" {}", dst[y * 16 + x]);
                    }
                }
                println!();
            }
        }
    }
    for rnd in 0..2usize {
        for dy in 0..8usize {
            for dx in 0..8usize {
                let mut dst = vec![0u8; 8 * 8];
                put_chroma_at(&mut dst, 8, &s, 64, 8, 8, 8, 8, dx, dy, rnd == 1);
                print!("chroma {} {} {}:", rnd, dx, dy);
                for y in 0..8 {
                    for x in 0..8 {
                        print!(" {}", dst[y * 8 + x]);
                    }
                }
                println!();
            }
        }
    }
    for tt in 0..8usize {
        let mut blk = [0i32; 64];
        for (i, b) in blk.iter_mut().enumerate() {
            *b = ((i * 37 + tt * 11) % 61) as i32 - 30;
        }
        if tt & 1 == 1 {
            let d = blk[0];
            blk = [0; 64];
            blk[0] = d;
        }
        let mut dst = vec![128u8; 16 * 16];
        let (tw, th) = match tt >> 1 {
            0 => {
                inv_trans_8x4(&mut dst, 16, &mut blk);
                (8, 4)
            }
            1 => {
                inv_trans_4x8(&mut dst, 16, &mut blk);
                (4, 8)
            }
            2 => {
                inv_trans_4x4(&mut dst, 16, &mut blk);
                (4, 4)
            }
            _ => {
                inv_trans_8x8(&mut blk);
                (8, 8)
            }
        };
        print!("trans {}:", tt);
        if tt >> 1 == 3 {
            for v in blk {
                print!(" {v}");
            }
        } else {
            for y in 0..th {
                for x in 0..tw {
                    print!(" {}", dst[y * 16 + x]);
                }
            }
        }
        println!();
    }
}
