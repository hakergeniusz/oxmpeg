//! Measure what GOLDEN/ALTREF reference search buys in the VP8 encoder.
//!
//! The same sequence is encoded twice over a quantiser sweep: once with
//! `multi_ref` (per-MB LAST/GOLDEN/ALTREF selection) and once LAST-only. Both
//! runs are decoded with the native decoder and compared against the source
//! (luma PSNR, total bytes). The last column is the multi-ref PSNR
//! interpolated at the baseline's byte count, so the two rates match.
//!
//! ```text
//! cargo run --release -p oxmpeg-encoder-vp8 --example ref_gain
//! cargo run --release -p oxmpeg-encoder-vp8 --example ref_gain -- clip.yuv 320 240 60
//! ```
//!
//! With a file argument the input is raw YUV420p; otherwise the built-in
//! synthetic sequences run.

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_vp8::decoder::Vp8Decoder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use vp8_native::Vp8Encoder;

/// One synthetic test sequence.
#[derive(Clone, Copy)]
enum Sequence {
    /// Texture pans by (2, 1) per frame: plain uniform motion.
    Pan,
    /// Texture pans right for six frames, then back: after the reversal the
    /// older references are the better match.
    Oscillate,
    /// A square moves over a static background, revealing it behind itself:
    /// the revealed pixels are old in LAST but fresh in GOLDEN.
    Occluder,
    /// The same five-frame pattern repeats: a reference from one period ago
    /// predicts the next period exactly.
    Pulse,
}

impl Sequence {
    fn name(self) -> &'static str {
        match self {
            Self::Pan => "pan",
            Self::Oscillate => "oscillate",
            Self::Occluder => "occluder",
            Self::Pulse => "pulse",
        }
    }

    /// Texture sample at integer coordinates (wraps, so motion is cyclic).
    fn texture(self, x: i32, y: i32, seed: i32) -> i32 {
        let x = x.rem_euclid(256);
        let y = y.rem_euclid(256);
        (x * 5 + y * 3 + seed * 37 + (x * y) / 13) % 200 + 20
    }

    /// Luma value of frame `t` at pixel (`x`, `y`).
    fn luma(self, t: usize, x: usize, y: usize) -> u8 {
        let (x, y) = (x as i32, y as i32);
        let t = t as i32;
        match self {
            Self::Pan => self.texture(x + 2 * t, y + t, 0) as u8,
            Self::Oscillate => {
                let phase = t.rem_euclid(12);
                let dx = if phase < 6 {
                    3 * phase
                } else {
                    3 * (12 - phase)
                };
                self.texture(x + dx, y, 0) as u8
            }
            Self::Occluder => {
                // The square sweeps right and wraps; the background is static.
                let sq = (8 + 4 * t).rem_euclid(96);
                if (x - sq).abs() < 12 && (y - 40).abs() < 12 {
                    220
                } else {
                    self.texture(x, y, 1) as u8
                }
            }
            Self::Pulse => {
                let phase = t.rem_euclid(5);
                self.texture(x + 7 * phase, y + 2 * phase, 2) as u8
            }
        }
    }

    /// Full YUV420p frame `t` at `w` x `h`.
    fn frame(self, t: usize, w: usize, h: usize) -> Frame {
        let mut frame = Frame::new_video(w as u32, h as u32, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        for (pw, ph, chroma) in [
            (w, h, false),
            (w.div_ceil(2), h.div_ceil(2), true),
            (w.div_ceil(2), h.div_ceil(2), true),
        ] {
            let mut data = Vec::with_capacity(pw * ph);
            for y in 0..ph {
                for x in 0..pw {
                    let v = if chroma {
                        // Chroma follows the luma texture at half resolution.
                        self.luma(t, 2 * x, 2 * y) / 2 + 64
                    } else {
                        self.luma(t, x, y)
                    };
                    data.push(v);
                }
            }
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: pw,
            });
        }
        frame
    }
}

/// Read a raw YUV420p file into frames.
fn read_yuv(path: &str, w: usize, h: usize, count: usize) -> Vec<Frame> {
    let data = std::fs::read(path).expect("read yuv input");
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let per = w * h + 2 * cw * ch;
    let mut frames = Vec::new();
    for t in 0..count.min(data.len() / per) {
        let base = t * per;
        let mut frame = Frame::new_video(w as u32, h as u32, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        for (i, (pw, ph)) in [(w, h), (cw, ch), (cw, ch)].into_iter().enumerate() {
            let start = base + if i == 0 { 0 } else { w * h + (i - 1) * cw * ch };
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&data[start..start + pw * ph]),
                offset: 0,
                linesize: pw,
            });
        }
        frames.push(frame);
    }
    frames
}

fn encoder(w: u32, h: u32, qp: u8, multi_ref: bool) -> Vp8Encoder {
    let mut builder = EncoderBuilder::new(CodecId::Vp8, MediaType::Video);
    builder.width = w;
    builder.height = h;
    builder.pixel_format = PixelFormat::Yuv420p;
    builder.options.set("qp", qp.to_string());
    builder
        .options
        .set("multi_ref", u8::from(multi_ref).to_string());
    Vp8Encoder::new(&builder).unwrap()
}

/// Encode a whole sequence and return (total bytes, average luma PSNR).
fn run(frames: &[Frame], w: u32, h: u32, qp: u8, multi_ref: bool) -> (usize, f64) {
    let mut enc = encoder(w, h, qp, multi_ref);
    let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
    let mut dec = Vp8Decoder::new(params).unwrap();
    let mut bytes = 0usize;
    let mut psnr_sum = 0f64;
    for (t, frame) in frames.iter().enumerate() {
        let video = frame.video().unwrap();
        enc.send_frame(Some(frame)).unwrap_or_else(|e| {
            panic!(
                "send qp{qp} multi{multi_ref} frame {t}: {e:?} ({}x{} fmt {:?} planes {})",
                video.width,
                video.height,
                video.format,
                video.planes.len()
            )
        });
        let packet = enc
            .receive_packet()
            .unwrap_or_else(|e| panic!("recv qp{qp} multi{multi_ref} frame {t}: {e:?}"));
        bytes += packet.data.data().len();
        dec.send_packet(Some(&packet)).unwrap();
        let decoded = dec.receive_frame().unwrap();
        psnr_sum += psnr_y(frame, &decoded);
    }
    (bytes, psnr_sum / frames.len() as f64)
}

fn psnr_y(source: &Frame, decoded: &Frame) -> f64 {
    let (src, dec) = (source.video().unwrap(), decoded.video().unwrap());
    let (w, h) = (src.width as usize, src.height as usize);
    let mut sum = 0f64;
    for y in 0..h {
        for x in 0..w {
            let a =
                src.planes[0].buffer.data()[src.planes[0].offset + y * src.planes[0].linesize + x];
            let b =
                dec.planes[0].buffer.data()[dec.planes[0].offset + y * dec.planes[0].linesize + x];
            let d = f64::from(a) - f64::from(b);
            sum += d * d;
        }
    }
    let mse = sum / (w * h) as f64;
    if mse == 0.0 {
        99.0
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

/// Linear interpolation of `psnr` at `bytes` over points sorted by rate,
/// interpolating in log-rate.
fn psnr_at(points: &[(usize, f64)], bytes: f64) -> Option<f64> {
    let first = points.first()?;
    let last = points.last()?;
    if bytes < first.0 as f64 || bytes > last.0 as f64 {
        return None;
    }
    for pair in points.windows(2) {
        let (b0, p0) = (pair[0].0 as f64, pair[0].1);
        let (b1, p1) = (pair[1].0 as f64, pair[1].1);
        if bytes >= b0 && bytes <= b1 {
            let t = (bytes.ln() - b0.ln()) / (b1.ln() - b0.ln());
            return Some(p0 + t * (p1 - p0));
        }
    }
    Some(last.1)
}

fn measure(name: &str, frames: &[Frame], w: u32, h: u32) {
    const QPS: [u8; 6] = [16, 24, 32, 40, 48, 56];
    let mut base = Vec::new();
    let mut multi = Vec::new();
    println!("== {name} ({w}x{h}, {} frames) ==", frames.len());
    println!("| qp | LAST-only bytes | LAST-only PSNR | multi-ref bytes | multi-ref PSNR |");
    for qp in QPS {
        let (b0, p0) = run(frames, w, h, qp, false);
        let (b1, p1) = run(frames, w, h, qp, true);
        base.push((b0, p0));
        multi.push((b1, p1));
        println!("| {qp} | {b0} | {p0:.2} | {b1} | {p1:.2} |");
    }
    base.sort_by_key(|&(b, _)| b);
    multi.sort_by_key(|&(b, _)| b);
    let mut deltas = Vec::new();
    for &(bytes, _) in &base {
        if let Some(p_multi) = psnr_at(&multi, bytes as f64) {
            let p_base = psnr_at(&base, bytes as f64).unwrap();
            deltas.push(p_multi - p_base);
        }
    }
    let mean = deltas.iter().sum::<f64>() / deltas.len().max(1) as f64;
    println!(
        "matched-byte PSNR delta: {mean:+.3} dB over {} points",
        deltas.len()
    );
    println!();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let (Some(path), Some(w), Some(h), Some(n)) =
        (args.get(1), args.get(2), args.get(3), args.get(4))
    {
        let (w, h, n) = (
            w.parse().expect("width"),
            h.parse().expect("height"),
            n.parse().expect("frame count"),
        );
        let frames = read_yuv(path, w, h, n);
        measure("input", &frames, w as u32, h as u32);
        return;
    }
    for seq in [
        Sequence::Pan,
        Sequence::Oscillate,
        Sequence::Occluder,
        Sequence::Pulse,
    ] {
        let (w, h) = (160usize, 120usize);
        let frames: Vec<Frame> = (0..32).map(|t| seq.frame(t, w, h)).collect();
        measure(seq.name(), &frames, w as u32, h as u32);
    }
}
