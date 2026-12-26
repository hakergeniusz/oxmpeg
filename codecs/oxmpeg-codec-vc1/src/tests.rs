//! Tests against real FATE sample bytes (prefixes embedded; full samples
//! are fetched separately, see VC1_M0.md). Expected values are the ones
//! system FFmpeg prints for the same files (`-v debug`):
//! SA00040 Advanced level 0, 176x144; SA00050 level 0 320x240;
//! SA10091 level 1 720x480; SA10143 level 1 interlaced 720x480;
//! SA20021 level 2 704x480; SMM0005 WMV3 Main profile 720x480.

use oxmpeg_core::frame::PictureType;

use crate::bitreader::BitReader;
use crate::headers::*;
use crate::startcode::*;

const SA00040_SEQHDR: &[u8] = &[
    0xC2, 0xC0, 0x05, 0x70, 0x47, 0x8A, 0x05, 0x78, 0x11, 0xE3, 0x13, 0xE0, 0x00, 0x40, 0x02, 0x20,
    0x00, 0x80, 0x02, 0x00, 0x00, 0xC0, 0x01, 0xE0, 0x01, 0x00, 0x01, 0xC0, 0x01, 0x40, 0x01, 0xA0,
];
const SA00040_ENTRY0: &[u8] = &[
    0x18, 0x63, 0x43, 0x4B, 0x53, 0x6B, 0x83, 0x8B, 0x9B, 0xAB, 0xBB, 0xD3, 0xDB, 0xEB, 0xF3, 0xFC,
    0x14, 0x2C, 0x44, 0x15, 0xC1, 0x1C, 0x80,
];
const SA00040_FRAME0: &[u8] = &[
    0xC0, 0x8B, 0xFC, 0xFD, 0x9A, 0x6E, 0xBF, 0x9D, 0xE5, 0xD9, 0x1E, 0x6B, 0xFF, 0xE8, 0x7F, 0x4F,
    0xEE, 0x1D, 0x76, 0x1C, 0x71, 0xC7, 0x1C, 0x5C, 0x11, 0xE3, 0x04, 0xE6, 0x2E, 0xE0, 0x3D, 0xA6,
];
const SA00050_SEQHDR: &[u8] = &[
    0xC3, 0xD4, 0x09, 0xF0, 0x77, 0x8A, 0x09, 0xF8, 0x1D, 0xE3, 0x13, 0xE0, 0x00, 0x40, 0x02, 0x20,
    0x00, 0x80, 0x02, 0x00, 0x00, 0xC0, 0x01, 0xE0, 0x01, 0x00, 0x01, 0xC0, 0x01, 0x40, 0x01, 0xA0,
];
const SA10091_SEQHDR: &[u8] = &[
    0xCB, 0xFE, 0x16, 0x70, 0xEF, 0x8A, 0x16, 0x78, 0x3B, 0xE3, 0x13, 0xE0, 0x00, 0x40, 0x02, 0x20,
    0x00, 0x80, 0x02, 0x00, 0x00, 0xC0, 0x01, 0xE0, 0x01, 0x00, 0x01, 0xC0, 0x01, 0x40, 0x01, 0xA0,
];
const SA10143_SEQHDR: &[u8] = &[
    0xCB, 0xFE, 0x16, 0x70, 0xEF, 0xCA, 0x16, 0x78, 0x3B, 0xE3, 0x13, 0xE0, 0x00, 0x40, 0x02, 0x20,
    0x00, 0x80, 0x02, 0x00, 0x00, 0xC0, 0x01, 0xE0, 0x01, 0x00, 0x01, 0xC0, 0x01, 0x40, 0x01, 0xA0,
];
const SA20021_SEQHDR: &[u8] = &[
    0xD3, 0xFE, 0x15, 0xF0, 0xEF, 0x8A, 0x15, 0xF8, 0x3B, 0xE3, 0x13, 0xE0, 0x00, 0x40, 0x02, 0x20,
    0x00, 0x80, 0x02, 0x00, 0x00, 0xC0, 0x01, 0xE0, 0x01, 0x00, 0x01, 0xC0, 0x01, 0x40, 0x01, 0xA0,
];
const ILACED_SEQHDR: &[u8] = &[
    0xDB, 0xFE, 0x3B, 0xF2, 0x1B, 0xCA, 0x3B, 0xF8, 0x86, 0xF1, 0x80, 0xC9, 0x0A, 0x2C, 0xA6, 0x27,
    0x27, 0x04,
];
const SMM0005_EXTRADATA: &[u8] = &[0x4D, 0xF1, 0x0A, 0x11];
const SMM0015_EXTRADATA: &[u8] = &[0x41, 0xF3, 0x80, 0x01];
const SMM0005_FRAME0: &[u8] = &[
    0x10, 0x01, 0x17, 0x27, 0x46, 0xEB, 0xF6, 0x9C, 0x3B, 0xB4, 0xB9, 0x22, 0x44, 0x3B, 0x8C, 0x9D,
    0x14, 0x32, 0xE7, 0xF1, 0xEA, 0x7F, 0xF5, 0x56, 0xF6, 0xD1, 0x36, 0x1E, 0xC1, 0x0C, 0xE4, 0x24,
];

fn parse_seq(data: &[u8]) -> SequenceHeader {
    let mut br = BitReader::new(data);
    parse_sequence_header(&mut br).unwrap()
}

#[test]
fn sa00040_sequence_header() {
    let s = parse_seq(SA00040_SEQHDR);
    assert_eq!(s.profile, Profile::Advanced);
    assert_eq!(s.level, Some(0));
    assert_eq!(s.chroma_format, 1);
    assert_eq!(s.display_width, Some(176));
    assert_eq!(s.display_height, Some(144));
    assert!(!s.interlace);
    assert!(s.broadcast);
}

#[test]
fn advanced_sequence_headers_match_ffmpeg_debug() {
    struct Case {
        data: &'static [u8],
        level: u8,
        interlace: bool,
        w: u32,
        h: u32,
    }
    // (level, interlace, display w, h) per system ffmpeg -v debug.
    let cases = [
        Case {
            data: SA00050_SEQHDR,
            level: 0,
            interlace: false,
            w: 320,
            h: 240,
        },
        Case {
            data: SA10091_SEQHDR,
            level: 1,
            interlace: false,
            w: 720,
            h: 480,
        },
        Case {
            data: SA10143_SEQHDR,
            level: 1,
            interlace: true,
            w: 720,
            h: 480,
        },
        Case {
            data: SA20021_SEQHDR,
            level: 2,
            interlace: false,
            w: 704,
            h: 480,
        },
    ];
    for case in &cases {
        let s = parse_seq(case.data);
        assert_eq!(s.profile, Profile::Advanced);
        assert_eq!(s.level, Some(case.level));
        assert_eq!(s.interlace, case.interlace);
        assert_eq!(s.display_width, Some(case.w));
        assert_eq!(s.display_height, Some(case.h));
        assert_eq!(s.max_b_frames, 7);
    }
}

#[test]
fn ilaced_twomv_sequence_header() {
    let s = parse_seq(ILACED_SEQHDR);
    assert_eq!(s.profile, Profile::Advanced);
    assert!(s.interlace);
}

#[test]
fn sa00040_entry_point_and_frame_header() {
    let seq = parse_seq(SA00040_SEQHDR);
    let mut br = BitReader::new(SA00040_ENTRY0);
    let ep = parse_entry_point(&mut br, &seq).unwrap();
    // ffmpeg debug: BrokenLink=0, ClosedEntry=0, PanscanFlag=0
    assert!(!ep.broken_link);
    assert!(!ep.closed_entry);
    assert!(!ep.panscanflag);
    // Entry dimensions: explicit or max_coded fallback must be coded size.
    assert!(ep.width == 176 || ep.width == seq.max_coded_width.unwrap_or(0));
    let mut ctx = FrameContext::from_headers(&seq, Some(&ep));
    ctx.mb_width = 11;
    ctx.mb_height = 9;
    let mut fbr = BitReader::new(SA00040_FRAME0);
    let fh = parse_frame_header_adv(
        &mut fbr,
        &ctx,
        false,
        false,
        0,
        FrameCodingMode::Progressive,
    )
    .unwrap();
    assert_eq!(fh.picture_type, PictureType::I);
    assert!(!fh.field_mode);
    assert_eq!(fh.fcm, FrameCodingMode::Progressive);
    assert_ne!(fh.pqindex, 0);
    assert!(fh.bits_consumed > 0);
}

#[test]
fn wmv3_main_sequence_header() {
    // ffmpeg debug for SMM0005.rcv: Profile 1 (Main), frmrtq=6,
    // bitrtq=31, LoopFilter=0, MultiRes=0, FastUVMC=0, ExtendedMV=0,
    // Rangered=0, VSTransform=1, Overlap=1, SyncMarker=0, DQuant=0,
    // Quantizer mode=0, Max B-frames=1.
    let s = parse_wmv3_extradata(SMM0005_EXTRADATA).unwrap();
    assert_eq!(s.profile, Profile::Main);
    assert_eq!(s.frmrtq_postproc, 6);
    assert_eq!(s.bitrtq_postproc, 31);
    assert_eq!(s.loop_filter, Some(false));
    assert!(!s.multires);
    assert_eq!(s.fastuvmc, Some(false));
    assert_eq!(s.extended_mv, Some(false));
    assert!(!s.rangered);
    assert_eq!(s.vstransform, Some(true));
    assert_eq!(s.overlap, Some(true));
    assert!(!s.resync_marker);
    assert_eq!(s.dquant, Some(0));
    assert_eq!(s.quantizer_mode, Some(QuantMode::FrameImplicit));
    assert_eq!(s.max_b_frames, 1);
    let s15 = parse_wmv3_extradata(SMM0015_EXTRADATA).unwrap();
    assert_eq!(s15.profile, Profile::Main);
}

#[test]
fn wmv3_frame_header() {
    let seq = parse_wmv3_extradata(SMM0005_EXTRADATA).unwrap();
    let ctx = FrameContext::from_headers(&seq, None);
    let mut br = BitReader::new(SMM0005_FRAME0);
    let fh = parse_frame_header_simple_main(&mut br, &ctx).unwrap();
    assert_ne!(fh.pqindex, 0);
    assert!(fh.pq > 0);
}

#[test]
fn extradata_roundtrip() {
    // WVC1-style: 00 00 01 0F <seq> 00 00 01 0E <entry>
    let mut data = vec![0x00, 0x00, 0x01, CODE_SEQHDR];
    data.extend_from_slice(SA00040_SEQHDR);
    data.extend_from_slice(&[0x00, 0x00, 0x01, CODE_ENTRYPOINT]);
    data.extend_from_slice(SA00040_ENTRY0);
    let (seq, ep) = parse_extradata(&data).unwrap();
    assert_eq!(seq.unwrap().profile, Profile::Advanced);
    assert!(ep.is_some());
}

#[test]
fn rejects_truncated_and_reserved() {
    assert!(parse_sequence_header(&mut BitReader::new(&[0xC2])).is_err());
    // Advanced chroma != 1: profile=3, level=0, chroma=0 -> bits 11 000 00
    assert!(parse_sequence_header(&mut BitReader::new(&[0xC0, 0x00, 0x00])).is_err());
}

#[test]
fn bfraction_invalid_index() {
    // 3 bits 111, then 4 bits 1110 (=14) -> idx 21 invalid.
    let mut br = BitReader::new(&[0b1111_1100]);
    assert!(read_bfraction(&mut br).is_err());
    // idx 0 -> 128
    let mut br = BitReader::new(&[0b0000_0000]);
    assert_eq!(read_bfraction(&mut br).unwrap(), (0, 128));
}

#[test]
fn decoder_registration() {
    use oxmpeg_codec::registry::find_decoder;
    use oxmpeg_core::codec_id::CodecId;
    assert!(find_decoder(CodecId::Vc1).is_some());
    assert!(find_decoder(CodecId::Wmv3).is_some());
    let f = find_decoder(CodecId::Vc1).unwrap();
    assert_eq!(f.descriptor().name, "vc1");
}

#[test]
fn decoder_parses_advanced_packet_headers() {
    use oxmpeg_codec::decoder::{CodecParameters, Decoder};
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::media_type::MediaType;
    let params = CodecParameters::new(CodecId::Vc1, MediaType::Video);
    let mut dec = crate::Vc1Decoder::new(&params).unwrap();
    let mut pkt_data = vec![0x00, 0x00, 0x01, CODE_SEQHDR];
    pkt_data.extend_from_slice(SA00040_SEQHDR);
    pkt_data.extend_from_slice(&[0x00, 0x00, 0x01, CODE_ENTRYPOINT]);
    pkt_data.extend_from_slice(SA00040_ENTRY0);
    pkt_data.extend_from_slice(&[0x00, 0x00, 0x01, CODE_FRAME]);
    pkt_data.extend_from_slice(SA00040_FRAME0);
    let packet = oxmpeg_core::packet::Packet::from_slice(&pkt_data);
    // The embedded FRAME0 is only a 32-byte header prefix of the real
    // SA00040 frame. Its entry point sets loop_filter=1, which is now
    // supported, so the decoder attempts pixel decoding and fails
    // cleanly on the truncated data instead of the old M2 Again gate.
    // Headers are still recorded before the MB layer runs.
    let send = dec.send_packet(Some(&packet));
    assert_eq!(dec.sequence_header().unwrap().profile, Profile::Advanced);
    assert_eq!(
        dec.last_frame_header().unwrap().picture_type,
        PictureType::I
    );
    assert!(matches!(send, Err(oxmpeg_core::error::Error::InvalidData)));
    assert!(matches!(
        dec.receive_frame(),
        Err(oxmpeg_core::error::Error::Again)
    ));
}

#[test]
fn truncated_and_mutated_frames_never_panic() {
    use oxmpeg_codec::decoder::{CodecParameters, Decoder};
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::error::Error;
    use oxmpeg_core::media_type::MediaType;

    fn check(dec: &mut crate::Vc1Decoder, packet: &[u8]) {
        let pkt = oxmpeg_core::packet::Packet::from_slice(packet);
        // Clean InvalidData, or Ok with a frame / Again, are all
        // acceptable; a panic or any other receive error is not.
        if dec.send_packet(Some(&pkt)).is_ok() {
            match dec.receive_frame() {
                Ok(_) | Err(Error::Again) => {}
                Err(e) => panic!("unexpected receive error: {e:?}"),
            }
        }
    }

    // Simple/Main (WMV3) path: every truncation of the embedded
    // first-frame prefix, and single-byte mutations of it.
    let mut params = CodecParameters::new(CodecId::Wmv3, MediaType::Video);
    params.extradata = SMM0005_EXTRADATA.to_vec();
    params.width = 720;
    params.height = 480;
    for len in 0..=SMM0005_FRAME0.len() {
        let mut dec = crate::Vc1Decoder::new(&params).unwrap();
        check(&mut dec, &SMM0005_FRAME0[..len]);
    }
    for i in 0..SMM0005_FRAME0.len() {
        for mask in [0xFFu8, 0x01] {
            let mut mutated = SMM0005_FRAME0.to_vec();
            mutated[i] ^= mask;
            let mut dec = crate::Vc1Decoder::new(&params).unwrap();
            check(&mut dec, &mutated);
        }
    }

    // Advanced path: SEQ + ENTRY + FRAME packet, truncations of the
    // FRAME payload and single-byte mutations of it.
    let params = CodecParameters::new(CodecId::Vc1, MediaType::Video);
    let adv_prefix: &[u8] = &[0x00, 0x00, 0x01, CODE_SEQHDR];
    let mut base = adv_prefix.to_vec();
    base.extend_from_slice(SA00040_SEQHDR);
    base.extend_from_slice(&[0x00, 0x00, 0x01, CODE_ENTRYPOINT]);
    base.extend_from_slice(SA00040_ENTRY0);
    base.extend_from_slice(&[0x00, 0x00, 0x01, CODE_FRAME]);
    for len in 0..=SA00040_FRAME0.len() {
        let mut pkt_data = base.clone();
        pkt_data.extend_from_slice(&SA00040_FRAME0[..len]);
        let mut dec = crate::Vc1Decoder::new(&params).unwrap();
        check(&mut dec, &pkt_data);
    }
    for i in 0..SA00040_FRAME0.len() {
        for mask in [0xFFu8, 0x01] {
            let mut pkt_data = base.clone();
            let mut frame = SA00040_FRAME0.to_vec();
            frame[i] ^= mask;
            pkt_data.extend_from_slice(&frame);
            let mut dec = crate::Vc1Decoder::new(&params).unwrap();
            check(&mut dec, &pkt_data);
        }
    }
}

#[test]
fn slice_row_ranges() {
    use crate::decoder::Vc1Decoder;
    // Slice starts 8, 27, 29 over a 30-row picture: [0,8) [8,27) [27,29) [29,30).
    let starts = [8, 27, 29];
    assert_eq!(Vc1Decoder::slice_range(&starts, 0, 30), (0, 8));
    assert_eq!(Vc1Decoder::slice_range(&starts, 1, 30), (8, 27));
    assert_eq!(Vc1Decoder::slice_range(&starts, 2, 30), (27, 29));
    assert_eq!(Vc1Decoder::slice_range(&starts, 3, 30), (29, 30));
    // No slices: the whole picture.
    assert_eq!(Vc1Decoder::slice_range(&[], 0, 30), (0, 30));
    // Out-of-range starts wrap modulo the picture height (vc1dec.c).
    assert_eq!(Vc1Decoder::slice_range(&[31], 0, 30), (0, 1));
    assert_eq!(Vc1Decoder::slice_range(&[31], 1, 30), (1, 30));
}
