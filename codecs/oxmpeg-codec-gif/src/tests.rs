use super::lzw::encode_gif_lzw;
use super::*;
use oxmpeg_core::media_type::MediaType;

/// Minimal GIF builder for tests.
struct GifBuilder {
    out: Vec<u8>,
}

impl GifBuilder {
    fn header(w: u16, h: u16, global: &[(u8, u8, u8)], bg_index: u8) -> Self {
        let mut out = Vec::new();
        out.extend_from_slice(b"GIF89a");
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        let (flag, bits) = if global.is_empty() {
            (0u8, 0u8)
        } else {
            // global.len() must be a power of two.
            let bits = global.len().trailing_zeros() as u8;
            (0x80 | (bits - 1), bits)
        };
        out.push(flag);
        out.push(bg_index);
        out.push(0); // aspect
        for (r, g, b) in global {
            out.extend_from_slice(&[*r, *g, *b]);
        }
        let _ = bits;
        Self { out }
    }

    fn gce(&mut self, delay_cs: u16, disposal: u8, transparent: Option<u8>) -> &mut Self {
        self.out.extend_from_slice(&[0x21, 0xf9, 4]);
        let flags = (disposal << 2) | u8::from(transparent.is_some());
        self.out.push(flags);
        self.out.extend_from_slice(&delay_cs.to_le_bytes());
        self.out.push(transparent.unwrap_or(0));
        self.out.push(0);
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn image(
        &mut self,
        left: u16,
        top: u16,
        w: u16,
        h: u16,
        local: &[(u8, u8, u8)],
        interlaced: bool,
        indices_encoded_order: &[u8],
        min_code_size: u8,
    ) -> &mut Self {
        self.out.push(0x2c);
        self.out.extend_from_slice(&left.to_le_bytes());
        self.out.extend_from_slice(&top.to_le_bytes());
        self.out.extend_from_slice(&w.to_le_bytes());
        self.out.extend_from_slice(&h.to_le_bytes());
        let bits = if local.is_empty() {
            0
        } else {
            local.len().trailing_zeros() as u8
        };
        let flags = (if local.is_empty() {
            0
        } else {
            0x80 | (bits - 1)
        }) | if interlaced { 0x40 } else { 0 };
        self.out.push(flags);
        for (r, g, b) in local {
            self.out.extend_from_slice(&[*r, *g, *b]);
        }
        self.out
            .extend_from_slice(&encode_gif_lzw(indices_encoded_order, min_code_size));
        self
    }

    fn finish(mut self) -> Vec<u8> {
        self.out.push(0x3b);
        self.out
    }
}

fn decode_frames(data: &[u8]) -> Vec<Frame> {
    let params = CodecParameters::new(CodecId::Gif, MediaType::Video);
    let mut dec = GifDecoder::new(&params);
    let pkt = Packet::from_slice(data);
    dec.send_packet(Some(&pkt)).expect("send_packet");
    dec.send_packet(None).expect("flush signal");
    let mut frames = Vec::new();
    while let Ok(f) = dec.receive_frame() {
        frames.push(f);
    }
    frames
}

fn frame_bytes(frame: &Frame) -> Vec<u8> {
    let v = frame.video().expect("video frame");
    v.planes[0].buffer.data().to_vec()
}

fn px(frame: &Frame, x: u32, y: u32) -> [u8; 4] {
    let b = frame_bytes(frame);
    let w = frame.video().unwrap().width as usize;
    let i = (y as usize * w + x as usize) * 4;
    [b[i], b[i + 1], b[i + 2], b[i + 3]]
}

const RED: [u8; 4] = [0, 0, 255, 0xff]; // BGRA
const GREEN: [u8; 4] = [0, 255, 0, 0xff];
const BLUE: [u8; 4] = [255, 0, 0, 0xff];
const TRANS_WHITE: [u8; 4] = [255, 255, 255, 0x00];

#[test]
fn decodes_single_frame_bgra() {
    let mut b = GifBuilder::header(2, 2, &[(255, 0, 0), (0, 255, 0)], 0);
    b.image(0, 0, 2, 2, &[], false, &[0, 1, 1, 0], 2);
    let frames = decode_frames(&b.finish());
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].video().unwrap().format, PixelFormat::Bgra);
    assert_eq!(px(&frames[0], 0, 0), RED);
    assert_eq!(px(&frames[0], 1, 0), GREEN);
    assert_eq!(px(&frames[0], 0, 1), GREEN);
    assert_eq!(px(&frames[0], 1, 1), RED);
}

#[test]
fn transparent_pixels_keep_transparent_white_on_first_frame() {
    let mut b = GifBuilder::header(2, 1, &[(0, 0, 0), (255, 0, 0)], 0);
    b.gce(10, 0, Some(0));
    b.image(0, 0, 2, 1, &[], false, &[0, 1], 2);
    let frames = decode_frames(&b.finish());
    assert_eq!(px(&frames[0], 0, 0), TRANS_WHITE);
    assert_eq!(px(&frames[0], 1, 0), RED);
}

#[test]
fn subrect_frame_leaves_background_color_elsewhere() {
    // No transparency and a global palette: canvas starts filled
    // with background color index 1 (green).
    let mut b = GifBuilder::header(3, 2, &[(255, 0, 0), (0, 255, 0)], 1);
    b.image(1, 0, 1, 1, &[], false, &[0], 2);
    let frames = decode_frames(&b.finish());
    assert_eq!(px(&frames[0], 0, 0), GREEN);
    assert_eq!(px(&frames[0], 1, 0), RED);
    assert_eq!(px(&frames[0], 2, 1), GREEN);
}

#[test]
fn interlaced_rows_are_reordered() {
    // 1x8 image, logical rows alternate red/green by row parity.
    // Encoded order for interlace: rows 0,4,2,6,1,3,5,7 for h=8
    // passes (0,+8), (4,+8), (2,+4), (1,+2).
    let logical: Vec<u8> = (0..8).map(|y| (y % 2) as u8).collect();
    let order = [0usize, 4, 2, 6, 1, 3, 5, 7];
    let encoded: Vec<u8> = order.iter().map(|&y| logical[y]).collect();
    let mut b = GifBuilder::header(1, 8, &[(255, 0, 0), (0, 255, 0)], 0);
    b.image(0, 0, 1, 8, &[], true, &encoded, 2);
    let frames = decode_frames(&b.finish());
    for (y, &v) in logical.iter().enumerate() {
        let expect = if v == 0 { RED } else { GREEN };
        assert_eq!(px(&frames[0], 0, y as u32), expect, "row {y}");
    }
}

#[test]
fn local_palette_is_used() {
    let mut b = GifBuilder::header(2, 1, &[], 0);
    // No global palette: header flag byte is 0, local table follows.
    b.image(0, 0, 2, 1, &[(0, 0, 255), (255, 255, 0)], false, &[0, 1], 2);
    let frames = decode_frames(&b.finish());
    assert_eq!(px(&frames[0], 0, 0), BLUE);
    assert_eq!(px(&frames[0], 1, 0), [0, 255, 255, 0xff]);
}

#[test]
fn disposal_background_restores_background_color() {
    // Frame 1: full red, disposal = background (2).
    let mut b = GifBuilder::header(2, 2, &[(255, 0, 0), (0, 0, 255), (0, 255, 0), (0, 0, 0)], 2);
    b.gce(10, 2, None);
    b.image(0, 0, 2, 2, &[], false, &[0, 0, 0, 0], 2);
    b.gce(10, 0, None);
    b.image(0, 0, 1, 1, &[], false, &[1], 2);
    let frames = decode_frames(&b.finish());
    assert_eq!(frames.len(), 2);
    assert_eq!(px(&frames[0], 1, 1), RED);
    // Previous rect filled with background color (green, index 2),
    // then the new blue pixel drawn at (0,0).
    assert_eq!(px(&frames[1], 0, 0), BLUE);
    assert_eq!(px(&frames[1], 1, 0), GREEN);
    assert_eq!(px(&frames[1], 0, 1), GREEN);
}

#[test]
fn disposal_restore_returns_to_previous_canvas() {
    let mut b = GifBuilder::header(2, 1, &[(255, 0, 0), (0, 0, 255), (0, 255, 0), (0, 0, 0)], 0);
    b.gce(10, 0, None);
    b.image(0, 0, 2, 1, &[], false, &[0, 0], 2); // red red
    b.gce(10, 3, None);
    b.image(0, 0, 1, 1, &[], false, &[1], 2); // blue at (0,0), restore after
    b.gce(10, 0, None);
    b.image(1, 0, 1, 1, &[], false, &[2], 2); // green at (1,0)
    let frames = decode_frames(&b.finish());
    assert_eq!(frames.len(), 3);
    assert_eq!(px(&frames[1], 0, 0), BLUE);
    // (0,0) restored to red before frame 3 draws green at (1,0).
    assert_eq!(px(&frames[2], 0, 0), RED);
    assert_eq!(px(&frames[2], 1, 0), GREEN);
}

#[test]
fn delay_and_pts_advance_in_centiseconds() {
    let mut b = GifBuilder::header(1, 1, &[(255, 0, 0), (0, 255, 0)], 0);
    b.gce(30, 0, None);
    b.image(0, 0, 1, 1, &[], false, &[0], 2);
    b.gce(0, 0, None); // delay 0 -> default 10
    b.image(0, 0, 1, 1, &[], false, &[1], 2);
    let frames = decode_frames(&b.finish());
    assert_eq!(frames[0].pts, 0);
    assert_eq!(frames[0].duration, 30);
    assert_eq!(frames[1].pts, 30);
    assert_eq!(frames[1].duration, 10);
    assert_eq!(frames[0].time_base, Rational::new(1, 100));
}

#[test]
fn bad_signature_is_invalid_data() {
    let mut dec = GifDecoder::new(&CodecParameters::new(CodecId::Gif, MediaType::Video));
    let pkt = Packet::from_slice(b"NOTGIF1234567");
    assert!(dec.send_packet(Some(&pkt)).is_err());
}

#[test]
fn truncated_and_mutated_inputs_do_not_panic() {
    let mut b = GifBuilder::header(8, 8, &[(255, 0, 0), (0, 255, 0), (0, 0, 255), (9, 9, 9)], 0);
    b.gce(10, 2, Some(3));
    b.image(
        0,
        0,
        8,
        8,
        &[],
        false,
        &(0..64).map(|i| (i % 4) as u8).collect::<Vec<_>>(),
        2,
    );
    let gif = b.finish();
    // Every truncation point.
    for len in 0..gif.len() {
        let params = CodecParameters::new(CodecId::Gif, MediaType::Video);
        let mut dec = GifDecoder::new(&params);
        let pkt = Packet::from_slice(&gif[..len]);
        let _ = dec.send_packet(Some(&pkt));
        let _ = dec.receive_frame();
    }
    // Deterministic mutations.
    let mut seed: u32 = 0x2545_f491;
    for _ in 0..300 {
        let mut mutated = gif.clone();
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let pos = (seed as usize) % mutated.len();
        mutated[pos] ^= (seed >> 13) as u8;
        let params = CodecParameters::new(CodecId::Gif, MediaType::Video);
        let mut dec = GifDecoder::new(&params);
        let pkt = Packet::from_slice(&mutated);
        let _ = dec.send_packet(Some(&pkt));
        while dec.receive_frame().is_ok() {}
    }
}

#[test]
fn failed_replacement_header_rejects_continuation() {
    // A replacement header that fails mid-parse (dimensions already
    // read, global palette truncated) must leave the decoder unable
    // to continue: FFmpeg clears `keyframe_ok` before parsing
    // (gif_decode_frame), so the next headerless image is rejected
    // instead of being composited onto the old canvas with the
    // rejected header's dimensions (CodeRabbit #4936863387).
    let mut b = GifBuilder::header(1, 1, &[(255, 0, 0), (0, 0, 255)], 0);
    b.image(0, 0, 1, 1, &[], false, &[0], 2);
    let params = CodecParameters::new(CodecId::Gif, MediaType::Video);
    let mut dec = GifDecoder::new(&params);
    dec.send_packet(Some(&Packet::from_slice(&b.finish())))
        .unwrap();
    assert!(dec.receive_frame().is_ok());

    let mut bad = Vec::new();
    bad.extend_from_slice(b"GIF89a");
    bad.extend_from_slice(&2u16.to_le_bytes());
    bad.extend_from_slice(&1u16.to_le_bytes());
    bad.push(0x80 | 7); // global palette, 256 entries (768 bytes)
    bad.push(0);
    bad.push(0);
    bad.extend_from_slice(&[1, 2, 3]); // 3 of 768 palette bytes
    assert!(dec.send_packet(Some(&Packet::from_slice(&bad))).is_err());

    // Headerless image with a local palette: rejected, and the stale
    // 1x1 canvas must not surface as a 2x1 frame.
    let mut cont = Vec::new();
    cont.push(0x2c);
    cont.extend_from_slice(&0u16.to_le_bytes());
    cont.extend_from_slice(&0u16.to_le_bytes());
    cont.extend_from_slice(&2u16.to_le_bytes());
    cont.extend_from_slice(&1u16.to_le_bytes());
    cont.push(0x80); // local palette, 2 entries
    cont.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
    cont.extend_from_slice(&encode_gif_lzw(&[0, 1], 2));
    assert!(dec.send_packet(Some(&Packet::from_slice(&cont))).is_err());
    assert!(dec.receive_frame().is_err());
}

#[test]
fn valid_replacement_header_installs_new_canvas() {
    let params = CodecParameters::new(CodecId::Gif, MediaType::Video);
    let mut dec = GifDecoder::new(&params);
    let mut b1 = GifBuilder::header(1, 1, &[(255, 0, 0), (0, 0, 255)], 0);
    b1.image(0, 0, 1, 1, &[], false, &[0], 2);
    dec.send_packet(Some(&Packet::from_slice(&b1.finish())))
        .unwrap();

    // A valid 2x1 replacement header must still be accepted.
    let mut b2 = GifBuilder::header(2, 1, &[(255, 0, 0), (0, 255, 0)], 0);
    b2.image(0, 0, 2, 1, &[], false, &[0, 1], 2);
    dec.send_packet(Some(&Packet::from_slice(&b2.finish())))
        .unwrap();

    // Subsequent headerless images are admitted again.
    let mut cont = Vec::new();
    cont.push(0x2c);
    cont.extend_from_slice(&0u16.to_le_bytes());
    cont.extend_from_slice(&0u16.to_le_bytes());
    cont.extend_from_slice(&2u16.to_le_bytes());
    cont.extend_from_slice(&1u16.to_le_bytes());
    cont.push(0x80); // local palette, 2 entries
    cont.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
    cont.extend_from_slice(&encode_gif_lzw(&[1, 0], 2));
    dec.send_packet(Some(&Packet::from_slice(&cont))).unwrap();

    dec.send_packet(None).unwrap();
    let mut frames = Vec::new();
    while let Ok(f) = dec.receive_frame() {
        frames.push(f);
    }
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[2].video().unwrap().width, 2);
    // LZW indices [1, 0]: local palette entry 1 = RGB(40, 50, 60) as BGRA.
    assert_eq!(px(&frames[2], 0, 0), [60, 50, 40, 0xff]);
}

#[test]
fn huge_dimensions_are_rejected_without_allocation() {
    let mut b = GifBuilder::header(0xffff, 0xffff, &[(0, 0, 0), (255, 255, 255)], 0);
    b.image(0, 0, 1, 1, &[], false, &[0], 2);
    let data = b.finish();
    let params = CodecParameters::new(CodecId::Gif, MediaType::Video);
    let mut dec = GifDecoder::new(&params);
    let pkt = Packet::from_slice(&data);
    assert!(dec.send_packet(Some(&pkt)).is_err());
}

#[test]
fn registered_in_decoder_registry() {
    let f = oxmpeg_codec::registry::find_decoder(CodecId::Gif).expect("gif decoder registered");
    assert_eq!(f.descriptor().name, "gif");
}

fn push_netscape_ext(out: &mut Vec<u8>, identifier: &[u8; 11], loop_count: u16) {
    out.push(0x21); // extension introducer
    out.push(0xff); // application extension
    out.push(11); // identifier block size
    out.extend_from_slice(identifier);
    out.push(3); // sub-block size
    out.push(1); // loop count sub-block id
    out.extend_from_slice(&loop_count.to_le_bytes());
    out.push(0); // block terminator
}

fn decode_with_decoder(data: &[u8]) -> (GifDecoder, Vec<Frame>) {
    let params = CodecParameters::new(CodecId::Gif, MediaType::Video);
    let mut dec = GifDecoder::new(&params);
    let pkt = Packet::from_slice(data);
    dec.send_packet(Some(&pkt)).expect("send_packet");
    dec.send_packet(None).expect("flush signal");
    let mut frames = Vec::new();
    while let Ok(f) = dec.receive_frame() {
        frames.push(f);
    }
    (dec, frames)
}

#[test]
fn netscape_loop_count_is_parsed() {
    let mut b = GifBuilder::header(2, 2, &[(255, 0, 0), (0, 255, 0)], 0);
    // Inject NETSCAPE2.0 loop count before the image.
    push_netscape_ext(&mut b.out, b"NETSCAPE2.0", 0); // 0 = infinite
    b.image(0, 0, 2, 2, &[], false, &[0, 1, 1, 0], 2);
    let (dec, frames) = decode_with_decoder(&b.finish());
    assert_eq!(frames.len(), 1);
    assert_eq!(dec.loop_count(), Some(0));
}

#[test]
fn netscape_loop_count_nonzero_is_parsed() {
    let mut b = GifBuilder::header(2, 2, &[(255, 0, 0), (0, 255, 0)], 0);
    push_netscape_ext(&mut b.out, b"NETSCAPE2.0", 7);
    b.image(0, 0, 2, 2, &[], false, &[0, 1, 1, 0], 2);
    let (dec, frames) = decode_with_decoder(&b.finish());
    assert_eq!(frames.len(), 1);
    assert_eq!(dec.loop_count(), Some(7));
}

#[test]
fn animexts_loop_count_is_parsed() {
    let mut b = GifBuilder::header(2, 2, &[(255, 0, 0), (0, 255, 0)], 0);
    push_netscape_ext(&mut b.out, b"ANIMEXTS1.0", 3);
    b.image(0, 0, 2, 2, &[], false, &[0, 1, 1, 0], 2);
    let (dec, frames) = decode_with_decoder(&b.finish());
    assert_eq!(frames.len(), 1);
    assert_eq!(dec.loop_count(), Some(3));
}

#[test]
fn unknown_application_extension_is_skipped() {
    let mut b = GifBuilder::header(2, 2, &[(255, 0, 0), (0, 255, 0)], 0);
    // Unknown app extension with arbitrary payload must not break decode.
    b.out.extend_from_slice(&[0x21, 0xff, 11]);
    b.out.extend_from_slice(b"XMP DataXMP");
    b.out.extend_from_slice(&[5, 1, 2, 3, 4, 5]); // one sub-block
    b.out.push(0); // terminator
    b.image(0, 0, 2, 2, &[], false, &[0, 1, 1, 0], 2);
    let (dec, frames) = decode_with_decoder(&b.finish());
    assert_eq!(frames.len(), 1);
    assert_eq!(dec.loop_count(), None);
    assert_eq!(px(&frames[0], 0, 0), RED);
}

#[test]
fn malformed_app_extension_length_errors() {
    // Truncated app extension identifier (claims 11 bytes, provides 3).
    let mut out = Vec::new();
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.push(0x80 | 0x01); // global palette, 4 colors
    out.push(0); // bg
    out.push(0); // aspect
    for c in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)] {
        out.extend_from_slice(&[c.0, c.1, c.2]);
    }
    out.extend_from_slice(&[0x21, 0xff, 11]); // app ext, claims 11
    out.extend_from_slice(b"NET"); // truncated
    let params = CodecParameters::new(CodecId::Gif, MediaType::Video);
    let mut dec = GifDecoder::new(&params);
    let pkt = Packet::from_slice(&out);
    let err = dec.send_packet(Some(&pkt)).unwrap_err();
    assert!(
        matches!(err, Error::InvalidData),
        "expected InvalidData, got {err:?}"
    );
}

#[test]
fn malformed_app_extension_subblock_length_errors() {
    // NETSCAPE identifier present but sub-block claims length beyond buffer.
    let mut out = Vec::new();
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.push(0x80 | 0x01);
    out.push(0);
    out.push(0);
    for c in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)] {
        out.extend_from_slice(&[c.0, c.1, c.2]);
    }
    out.extend_from_slice(&[0x21, 0xff, 11]);
    out.extend_from_slice(b"NETSCAPE2.0");
    out.push(9); // claims 9 bytes but none follow
    let params = CodecParameters::new(CodecId::Gif, MediaType::Video);
    let mut dec = GifDecoder::new(&params);
    let pkt = Packet::from_slice(&out);
    let err = dec.send_packet(Some(&pkt)).unwrap_err();
    assert!(
        matches!(err, Error::InvalidData),
        "expected InvalidData, got {err:?}"
    );
}

#[test]
fn netscape_loop_count_after_image_is_ignored_but_safe() {
    // Extension after image is still parsed safely (no crash / no corruption).
    let mut b = GifBuilder::header(2, 2, &[(255, 0, 0), (0, 255, 0)], 0);
    b.image(0, 0, 2, 2, &[], false, &[0, 1, 1, 0], 2);
    push_netscape_ext(&mut b.out, b"NETSCAPE2.0", 5);
    b.out.push(0x3b);
    let (dec, frames) = decode_with_decoder(&b.out);
    assert_eq!(frames.len(), 1);
    // Parsed whenever encountered.
    assert_eq!(dec.loop_count(), Some(5));
}
