//! Speex decoder regression test: decode the first packet of a real 8 kHz
//! narrowband Ogg Speex stream and compare against FFmpeg's native Speex
//! decoder output (reference PCM stored as f32 bit patterns).

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;

use oxmpeg_codec_speex::SpeexDecoder;

// First packet of an 8 kHz narrowband Ogg Speex stream, decoded by
// FFmpeg's native Speex decoder (reference PCM as f32 bit patterns).

const HEADER: [u8; 80] = [
    83, 112, 101, 101, 120, 32, 32, 32, 49, 46, 50, 46, 49, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, 0, 0, 0, 80, 0, 0, 0, 64, 31, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 1, 0, 0, 0, 255, 255, 255,
    255, 160, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

const PACKET: [u8; 38] = [
    40, 68, 136, 34, 212, 0, 0, 127, 255, 255, 255, 255, 255, 129, 125, 220, 206, 245, 231, 32,
    186, 192, 223, 218, 242, 40, 67, 100, 204, 132, 211, 210, 18, 234, 132, 47, 208, 119,
];

const REFERENCE: [u32; 160] = [
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x302cfa28, 0xb0ce63c1, 0x3151325f, 0xb290808e, 0xb2385ec2, 0x3246f0bd, 0x328232aa,
    0x31ba5312, 0xb295d7e8, 0xb23be054, 0x3244d657, 0x328118e9, 0x31b5c1b2, 0xb29704f9, 0xb23e485c,
    0x324263c5, 0x327fb7de, 0x31b0c4fa, 0xb29844f7, 0xb240c760, 0x323fe821, 0x327d41d6, 0x31abe83a,
    0xb8569011, 0xb88a2331, 0xb845d40c, 0xb7ffce60, 0xb7b9431a, 0xb821b5bb, 0xb740306c, 0x382ccd42,
    0x38975711, 0x38a7c238, 0x387af630, 0x38841e7c, 0x389955f8, 0x387798a0, 0x37f1e48e, 0xb7d58f3c,
    0xb842d253, 0xb837d6d8, 0xb83d15a8, 0xb84fb25b, 0xb888fbfe, 0xb82d4b0a, 0x37140397, 0x383b733b,
    0x388ede28, 0x3835f5c1, 0x38383732, 0x387324e2, 0x3836d5ee, 0x37571758, 0xb833fa30, 0xb889a4e8,
    0xb86a4d0e, 0xb86b99c4, 0xb8695d4a, 0xb8aa5c3b, 0xb85f2cf6, 0xb7004fe8, 0x37c979ae, 0x383e3c14,
    0x3c6f4f19, 0x3cfa9a8f, 0x3d430b63, 0x3d813bbd, 0x3d98bf58, 0x3d3a8928, 0x3cb47f22, 0xbb75d960,
    0xbd405bfe, 0xbda3de30, 0xbdd9cbf0, 0xbe017886, 0xbdf45808, 0xbde216ba, 0xbdaa5dc5, 0xbd8add26,
    0xbc2504e0, 0x3cb5b498, 0x3d7370d4, 0x3dc84a90, 0x3de7e0b0, 0x3e02c55d, 0x3e04f9f8, 0x3dd1edf0,
    0x3d9081f7, 0x3cb20eb4, 0xbc5f12aa, 0xbd838518, 0xbdb4f1e5, 0xbdf498a4, 0xbe0bdbe2, 0xbdf622d2,
    0xbdde256c, 0xbda1f7a8, 0xbd336670, 0x3c56194e, 0x3d4ccf7c, 0x3dd239ac, 0x3df9b87a, 0x3e148598,
    0x3e1f755d, 0x3e07065c, 0x3dc6d770, 0x3d6877a0, 0xb9b8c480, 0xbd3cf1c5, 0xbdbe7638, 0xbdede301,
    0xbe037928, 0xbe0475e8, 0xbdebcc26, 0xbdc1b013, 0xbd1ebcec, 0x3b360aa0, 0x3d5055f0, 0x3dd106a8,
    0x3e0ff530, 0x3e1da7db, 0x3e270fcf, 0x3e09e2b7, 0x3de47c02, 0x3d91df80, 0x3c70d824, 0xbd1506b8,
    0xbdace157, 0xbe018af0, 0xbe1f69ec, 0xbe1f7551, 0xbe0ab0e6, 0xbdd3aae0, 0xbd89fed9, 0xbc53ba92,
    0x3d125682, 0x3db3e36d, 0x3deea9d1, 0x3e0d297c, 0x3e10b67a, 0x3df767c8, 0x3dbd0307, 0x3d5aeba8,
];

#[test]
fn decodes_first_narrowband_packet() {
    let mut params = CodecParameters::new(CodecId::Speex, MediaType::Audio);
    params.extradata = HEADER.to_vec();
    params.sample_rate = 8000;
    params.channel_layout = ChannelLayout::unspec(1);

    let mut dec = SpeexDecoder::new(params).unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(&PACKET);
    pkt.pts = 0;
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();

    let oxmpeg_core::frame::FrameData::Audio(audio) = &frame.data else {
        panic!("expected an audio frame");
    };
    assert_eq!(audio.nb_samples, 160);
    assert_eq!(audio.format, SampleFormat::Flt);
    assert_eq!(audio.sample_rate, 8000);

    let plane = &audio.planes[0];
    let bytes = &plane.buffer.data()[plane.offset..plane.offset + 160 * 4];
    let got: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut sig = 0f64;
    let mut noise = 0f64;
    let mut max_diff = 0f32;
    for (g, r) in got.iter().zip(REFERENCE.iter()) {
        let r = f32::from_bits(*r);
        sig += f64::from(r) * f64::from(r);
        let d = g - r;
        noise += f64::from(d) * f64::from(d);
        max_diff = max_diff.max(d.abs());
    }
    let snr = if noise == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / noise).log10()
    };
    eprintln!("SNR {snr:.2} dB, max |diff| {max_diff:e}");
    assert!(
        snr > 60.0,
        "SNR too low: {snr:.2} dB (max diff {max_diff:e})"
    );
}
