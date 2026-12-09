//! Round-trip tests: encode with this crate, decode with oxmpeg's own HEVC
//! decoder and compare the reconstructed samples with the input.

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder};
use oxmpeg_codec_hevc::HevcDecoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_encoder_hevc::HevcEncoder;

fn builder(width: u32, height: u32) -> EncoderBuilder {
    let mut b = EncoderBuilder::new(CodecId::Hevc, MediaType::Video);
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

fn encode(enc: &mut HevcEncoder, frame: &Frame) -> Vec<u8> {
    enc.send_frame(Some(frame)).unwrap();
    enc.send_frame(None).unwrap();
    let packet = enc.receive_packet().unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);
    packet.data.data().to_vec()
}

fn decode(annexb: &[u8]) -> Vec<Frame> {
    let params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
    let mut dec = HevcDecoder::new(params).unwrap();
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
fn idr_pcm_single_ctb_roundtrips_losslessly() {
    // 16x16: exactly one CTB.
    let frame = yuv420_frame(
        16,
        16,
        |x, y| (x * 7 + y * 13) as u8,
        |x, y| (x + y) as u8,
        |x, y| (x * 3 + y) as u8,
    );
    let mut enc = HevcEncoder::new(&builder(16, 16)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn idr_pcm_multi_ctb_roundtrips_losslessly() {
    // 64x48 = 4x3 CTBs, with structured content in every plane.
    let frame = yuv420_frame(
        64,
        48,
        |x, y| ((x * 5 + y * 11) % 256) as u8,
        |x, y| (128 + x as i32 - y as i32).clamp(0, 255) as u8,
        |x, y| ((x * y) % 256) as u8,
    );
    let mut enc = HevcEncoder::new(&builder(64, 48)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn idr_pcm_wide_picture_roundtrips_losslessly() {
    // 176x144 (QCIF): 11x9 CTBs.
    let frame = yuv420_frame(
        176,
        144,
        |x, y| (x.wrapping_mul(3).wrapping_add(y.wrapping_mul(17))) as u8,
        |x, y| (200 - x - y) as u8,
        |x, y| (x ^ y) as u8,
    );
    let mut enc = HevcEncoder::new(&builder(176, 144)).unwrap();
    let data = encode(&mut enc, &frame);
    let frames = decode(&data);
    assert_eq!(frames.len(), 1);
    assert_planes_equal(&frame, &frames[0]);
}

#[test]
fn consecutive_idr_pictures_decode() {
    let frame = yuv420_frame(32, 16, |x, y| (x + y) as u8, |_, _| 2, |_, _| 3);
    let mut enc = HevcEncoder::new(&builder(32, 16)).unwrap();
    let first = encode(&mut enc, &frame);
    let second = encode(&mut enc, &frame);
    assert_eq!(decode(&first).len(), 1);
    assert_eq!(decode(&second).len(), 1);
}

#[test]
fn annexb_contains_vps_sps_pps_idr() {
    use oxmpeg_codec_hevc_ps::{NalUnitType, annex_b_split, parse_nal_header};
    let frame = yuv420_frame(16, 16, |_, _| 0, |_, _| 0, |_, _| 0);
    let mut enc = HevcEncoder::new(&builder(16, 16)).unwrap();
    let data = encode(&mut enc, &frame);
    let types: Vec<NalUnitType> = annex_b_split(&data)
        .into_iter()
        .map(|nal| parse_nal_header(nal).unwrap().0.nal_unit_type)
        .collect();
    assert_eq!(
        types,
        vec![
            NalUnitType::Vps,
            NalUnitType::Sps,
            NalUnitType::Pps,
            NalUnitType::IdrWRadl,
        ]
    );
}

#[test]
fn unsupported_pixel_format_is_rejected() {
    let mut b = builder(16, 16);
    b.pixel_format = PixelFormat::Yuv444p;
    assert!(HevcEncoder::new(&b).is_err());

    // The frame's own format is checked too.
    let frame = Frame::new_video(16, 16, PixelFormat::Yuv422p);
    let mut enc = HevcEncoder::new(&builder(16, 16)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::InvalidArgument);
}

#[test]
fn frame_size_mismatch_is_rejected() {
    let frame = yuv420_frame(32, 32, |_, _| 0, |_, _| 0, |_, _| 0);
    let mut enc = HevcEncoder::new(&builder(16, 16)).unwrap();
    enc.send_frame(Some(&frame)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), Error::InvalidArgument);
}

#[test]
fn non_ctb_multiple_dimensions_are_rejected() {
    assert!(HevcEncoder::new(&builder(24, 16)).is_err());
    assert!(HevcEncoder::new(&builder(16, 24)).is_err());
}
