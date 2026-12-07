//! Round-trip tests: encode with this crate, decode with oxmpeg's own H.264
//! decoder and compare the reconstructed samples with the input.

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_h264::decoder::H264Decoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_encoder_h264::H264Encoder;

fn builder(width: u32, height: u32) -> EncoderBuilder {
    let mut b = EncoderBuilder::new(CodecId::H264, MediaType::Video);
    b.width = width;
    b.height = height;
    b.pixel_format = PixelFormat::Yuv420p;
    b
}

/// Append one plane filled by `f(x, y)`, tightly packed.
fn push_plane(
    video: &mut oxmpeg_core::frame::VideoFrameData,
    width: u32,
    height: u32,
    f: &dyn Fn(u32, u32) -> u8,
) {
    let mut data = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            data.push(f(x, y));
        }
    }
    video.planes.push(FramePlane {
        buffer: oxmpeg_core::buffer::Buffer::from_slice(&data),
        offset: 0,
        linesize: width as usize,
    });
}

/// Build a YUV 4:2:0 frame from per-plane sample functions.
fn yuv420_frame(
    width: u32,
    height: u32,
    luma: impl Fn(u32, u32) -> u8,
    cb: impl Fn(u32, u32) -> u8,
    cr: impl Fn(u32, u32) -> u8,
) -> Frame {
    let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    let chroma_w = width.div_ceil(2);
    let chroma_h = height.div_ceil(2);
    push_plane(video, width, height, &luma);
    push_plane(video, chroma_w, chroma_h, &cb);
    push_plane(video, chroma_w, chroma_h, &cr);
    frame
}

fn encode(enc: &mut H264Encoder, frame: &Frame) -> Vec<u8> {
    enc.send_frame(Some(frame)).unwrap();
    enc.send_frame(None).unwrap();
    let packet = enc.receive_packet().unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);
    packet.data.data().to_vec()
}

fn decode(annexb: &[u8]) -> Vec<Frame> {
    let params = CodecParameters::new(CodecId::H264, MediaType::Video);
    let mut dec = H264Decoder::new(params).unwrap();
    let mut pkt = oxmpeg_core::packet::Packet::from_slice(annexb);
    pkt.pts = 0;
    dec.send_packet(Some(&pkt)).unwrap();
    dec.send_packet(None).unwrap();
    let mut frames = Vec::new();
    loop {
        match dec.receive_frame() {
            Ok(frame) => frames.push(frame),
            Err(Error::Eof) | Err(Error::Again) => break,
            Err(e) => panic!("decode failed: {e:?}"),
        }
    }
    frames
}

/// Compare the visible area of a decoded frame with the input frame.
fn assert_planes_equal(input: &Frame, decoded: &Frame) {
    let a = input.video().unwrap();
    let b = decoded.video().unwrap();
    assert_eq!((a.width, a.height), (b.width, b.height));
    assert_eq!(a.format, b.format);
    for (plane_idx, (pa, pb)) in a.planes.iter().zip(b.planes.iter()).enumerate() {
        let (w, h) = match plane_idx {
            0 => (a.width as usize, a.height as usize),
            _ => (a.width.div_ceil(2) as usize, a.height.div_ceil(2) as usize),
        };
        let sa = pa.buffer.data();
        let sb = pb.buffer.data();
        for y in 0..h {
            for x in 0..w {
                let va = sa[pa.offset + y * pa.linesize + x];
                let vb = sb[pb.offset + y * pb.linesize + x];
                assert_eq!(va, vb, "plane {plane_idx} sample ({x},{y})");
            }
        }
    }
}

#[test]
fn idr_pcm_single_macroblock_roundtrips_losslessly() {
    // 16x16: exactly one macroblock.
    let frame = yuv420_frame(
        16,
        16,
        |x, y| (x * 7 + y * 13) as u8,
        |x, y| (x + y) as u8,
        |x, y| (x * 3 + y) as u8,
    );
    let mut enc = H264Encoder::new(&builder(16, 16)).unwrap();
    let data = encode(&mut enc, &frame);

    // Annex B: SPS, PPS, IDR.
    let nalus = oxmpeg_codec_h264::nal::split_annex_b(&data);
    assert_eq!(nalus.len(), 3);
    assert_eq!(nalus[0].nal_type, oxmpeg_codec_h264::nal::NalUnitType::Sps);
    assert_eq!(nalus[1].nal_type, oxmpeg_codec_h264::nal::NalUnitType::Pps);
    assert_eq!(nalus[2].nal_type, oxmpeg_codec_h264::nal::NalUnitType::Idr);

    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn idr_pcm_multi_macroblock_roundtrips_losslessly() {
    // 64x48 = 4x3 macroblocks, with structured content in every plane.
    let frame = yuv420_frame(
        64,
        48,
        |x, y| ((x * 5 + y * 11) % 256) as u8,
        |x, y| (128 + x as i32 - y as i32).clamp(0, 255) as u8,
        |x, y| ((x * y) % 256) as u8,
    );
    let mut enc = H264Encoder::new(&builder(64, 48)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn non_macroblock_aligned_size_roundtrips_losslessly() {
    // 34x18 -> 3x2 macroblocks, cropped back to 34x18 by the SPS.
    let frame = yuv420_frame(
        34,
        18,
        |x, y| (x * 9 + y * 3) as u8,
        |x, y| (64 + x + y) as u8,
        |x, y| (192 - x - y) as u8,
    );
    let mut enc = H264Encoder::new(&builder(34, 18)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_eq!(
        (
            frames[0].video().unwrap().width,
            frames[0].video().unwrap().height
        ),
        (34, 18)
    );
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn consecutive_idr_pictures_have_distinct_idr_pic_id() {
    let frame = yuv420_frame(16, 16, |_, _| 1, |_, _| 2, |_, _| 3);
    let mut enc = H264Encoder::new(&builder(16, 16)).unwrap();
    let first = encode(&mut enc, &frame);
    let second = encode(&mut enc, &frame);
    assert_ne!(first, second);
    // Both decode.
    assert_eq!(decode(&first).len(), 1);
    assert_eq!(decode(&second).len(), 1);
}

#[test]
fn unsupported_pixel_format_is_rejected() {
    let mut b = builder(16, 16);
    b.pixel_format = PixelFormat::Yuv444p;
    assert!(H264Encoder::new(&b).is_err());

    // The frame's own format is checked too.
    let frame = Frame::new_video(16, 16, PixelFormat::Yuv422p);
    let mut enc = H264Encoder::new(&builder(16, 16)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::InvalidArgument);
}

#[test]
fn frame_size_mismatch_is_rejected() {
    let frame = yuv420_frame(32, 32, |_, _| 0, |_, _| 0, |_, _| 0);
    let mut enc = H264Encoder::new(&builder(16, 16)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::InvalidArgument);
}

#[test]
fn extradata_is_avcc() {
    let enc = H264Encoder::new(&builder(64, 48)).unwrap();
    let ed = enc.extradata().unwrap();
    assert_eq!(ed[0], 1); // configurationVersion
    assert_eq!(ed[1], 66); // Baseline
    assert_eq!(ed[4], 0xFF);
    assert_eq!(ed[5], 0xE1);
    // SPS and PPS follow length-prefixed.
    let sps_len = u16::from_be_bytes([ed[6], ed[7]]) as usize;
    assert_eq!(ed[8], 0x67);
    let pps_len = u16::from_be_bytes([ed[8 + sps_len], ed[9 + sps_len]]) as usize;
    assert_eq!(ed[11 + sps_len], 0x68);
    assert!(pps_len > 0);
}
