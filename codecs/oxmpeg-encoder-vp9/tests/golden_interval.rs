//! GOLDEN reference gating: `golden_interval = 0` disables the long-term
//! GOLDEN reference (never populated, searched, signalled or refreshed),
//! while non-zero intervals keep it active and the default configuration's
//! bitstream unchanged.

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_vp9::decoder::Vp9Decoder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use vp9_native::Vp9Encoder;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;

/// A patterned 4:2:0 frame. `invert` produces content that does not match
/// the non-inverted frame, so the GOLDEN reference (the first frame) is a
/// much better predictor than LAST (the inverted frame) when it is enabled.
fn pattern_frame(invert: bool) -> Frame {
    let mut frame = Frame::new_video(WIDTH, HEIGHT, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    let cw = WIDTH.div_ceil(2);
    let ch = HEIGHT.div_ceil(2);
    for (w, h) in [(WIDTH, HEIGHT), (cw, ch), (cw, ch)] {
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let value = ((x * 3 + y * 5) & 0xff) as u8;
                data.push(if invert { 255 - value } else { value });
            }
        }
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: w as usize,
        });
    }
    frame
}

/// Encode a frame chain, decoding every packet as it is produced: the
/// stream must stay decodable and the decoder must accept every frame.
fn encode_frames(frames: &[Frame], options: &[(&str, &str)]) -> Vec<Vec<u8>> {
    let mut builder = EncoderBuilder::new(CodecId::Vp9, MediaType::Video);
    builder.width = WIDTH;
    builder.height = HEIGHT;
    builder.pixel_format = PixelFormat::Yuv420p;
    for (key, value) in options {
        builder.options.set(*key, *value);
    }
    let mut enc = Vp9Encoder::new(&builder).unwrap();

    let params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
    let mut dec = Vp9Decoder::new(params).unwrap();

    let mut packets = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        enc.send_frame(Some(frame)).unwrap();
        let packet = enc.receive_packet().unwrap();
        dec.send_packet(Some(&packet)).unwrap();
        dec.send_packet(None).unwrap();
        let decoded = dec.receive_frame().unwrap();
        let video = decoded.video().unwrap();
        assert_eq!(video.width, WIDTH, "frame {index} width");
        assert_eq!(video.height, HEIGHT, "frame {index} height");
        packets.push(packet.data.data().to_vec());
    }
    packets
}

/// Minimal MSB-first bit reader for the uncompressed frame header.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl BitReader<'_> {
    fn bit(&mut self) -> u32 {
        let bit = u32::from((self.data[self.pos / 8] >> (7 - self.pos % 8)) & 1);
        self.pos += 1;
        bit
    }

    fn bits(&mut self, count: usize) -> u32 {
        (0..count).fold(0, |acc, _| (acc << 1) | self.bit())
    }
}

/// The reference-selection fields of an uncompressed frame header:
/// `refresh_frame_flags` and `ref_frame_idx[3]`. `None` for a keyframe.
fn header_refs(data: &[u8]) -> Option<(u8, [u8; 3])> {
    let mut r = BitReader { data, pos: 0 };
    assert_eq!(r.bits(2), 2, "frame marker");
    r.bits(2); // profile
    assert_eq!(r.bit(), 0, "show_existing_frame");
    let keyframe = r.bit() == 0;
    r.bit(); // show_frame
    r.bit(); // error_resilient_mode
    if keyframe {
        return None;
    }
    r.bits(2); // reset_frame_context
    let refresh = r.bits(8) as u8;
    let mut ref_idx = [0u8; 3];
    for idx in &mut ref_idx {
        *idx = r.bits(3) as u8;
        r.bit(); // ref_frame_sign_bias
    }
    Some((refresh, ref_idx))
}

/// FFmpeg's `av_adler32_update(0, ...)`: s1 = s2 = 0, not RFC 1950's s1 = 1.
fn adler32(data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (0u32, 0u32);
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

/// `golden_interval = 0` disables GOLDEN: every inter frame signals
/// `ref_frame_idx[1] = 0` and never sets the GOLDEN refresh bit, and the
/// stream still decodes (checked by `encode_frames`).
#[test]
fn golden_interval_zero_disables_golden() {
    let frames = [
        pattern_frame(false),
        pattern_frame(true),
        pattern_frame(false),
        pattern_frame(true),
    ];
    let packets = encode_frames(&frames, &[("golden_interval", "0")]);
    for (index, data) in packets.iter().enumerate().skip(1) {
        let (refresh, ref_idx) = header_refs(data).expect("inter frame");
        assert_eq!(ref_idx[1], 0, "frame {index} referenced GOLDEN");
        assert_eq!(ref_idx[2], 0, "frame {index} referenced ALTREF");
        assert_eq!(refresh & 0x02, 0, "frame {index} refreshed GOLDEN");
    }
}

/// A non-zero interval keeps GOLDEN active: after the content changes, the
/// encoder predicts from GOLDEN, and the refresh flag follows the interval.
#[test]
fn golden_interval_nonzero_uses_golden() {
    let frames = [
        pattern_frame(false),
        pattern_frame(true),
        pattern_frame(false),
    ];
    let packets = encode_frames(&frames, &[("golden_interval", "2")]);
    let (refresh, ref_idx) = header_refs(&packets[2]).expect("inter frame");
    assert_eq!(ref_idx[1], 1, "third frame should predict from GOLDEN");
    assert_eq!(refresh & 0x02, 0x02, "second inter frame refreshes GOLDEN");
    let (refresh, _) = header_refs(&packets[1]).expect("inter frame");
    assert_eq!(refresh & 0x02, 0, "first inter frame keeps GOLDEN");
}

/// Default configuration bitstream pins.
///
/// The default RD lambda is the libvpx qindex model, which intentionally
/// changes the default output compared to the legacy `0.85 * ac_quant(qp)^2`
/// weight, so the default pin tracks the new stream. `rd_lambda = 0` selects
/// the legacy weight.
///
/// The default `sb_size` is 32 (the 64x64 root is forced to split), chosen on
/// measured BD-rate gains of 3.6-6.2% over an unconstrained 64x64 root on two
/// FATE clips at two QPs. Both pins below were re-recorded for that change.
#[test]
fn default_config_bitstream_unchanged() {
    let frames = [
        pattern_frame(false),
        pattern_frame(true),
        pattern_frame(false),
    ];
    let packets = encode_frames(&frames, &[]);
    let stream: Vec<u8> = packets.concat();
    assert_eq!(
        adler32(&stream),
        0x0df7_bb52,
        "default-config bitstream changed (adler32 {:#010x}, {} bytes)",
        adler32(&stream),
        stream.len()
    );

    let legacy: Vec<u8> = encode_frames(&frames, &[("rd_lambda", "0")]).concat();
    assert_eq!(
        adler32(&legacy),
        0x319b_e7ee,
        "legacy (rd_lambda=0) bitstream changed (adler32 {:#010x}, {} bytes)",
        adler32(&legacy),
        legacy.len()
    );
}
