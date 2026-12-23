//! Speex wideband decoder regression test: decode the first packet of a
//! real 16 kHz mono Ogg Speex stream and compare against FFmpeg's native
//! Speex decoder output (reference PCM stored as f32 bit patterns).

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;

use oxmpeg_codec_speex::SpeexDecoder;

// First packet of a 16 kHz wideband Ogg Speex stream, decoded by
// FFmpeg's native Speex decoder (reference PCM as f32 bit patterns).

const HEADER_WB: [u8; 80] = [
    83, 112, 101, 101, 120, 32, 32, 32, 49, 46, 50, 46, 49, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, 0, 0, 0, 80, 0, 0, 0, 128, 62, 0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 0, 0, 255, 255,
    255, 255, 64, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

const PACKET_WB: [u8; 70] = [
    49, 219, 3, 157, 179, 0, 0, 104, 232, 232, 232, 232, 232, 232, 232, 128, 125, 180, 116, 116,
    96, 103, 51, 35, 24, 132, 254, 219, 71, 41, 139, 86, 54, 17, 63, 233, 19, 228, 149, 39, 69, 39,
    69, 226, 132, 139, 56, 2, 171, 171, 171, 171, 171, 10, 186, 185, 55, 230, 2, 1, 27, 200, 4,
    212, 30, 116, 137, 190, 241, 55,
];

const REFERENCE_WB: [u32; 320] = [
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0xa93d64bf, 0x2a13eccc, 0x2a62db16, 0xab1b7059, 0xab125bf0, 0x2bbdbb5e,
    0x2bf9b722, 0xacb62923, 0xac125113, 0x2cb86dbd, 0xabdaa148, 0x2c07faba, 0x2cbc5cdd, 0x2aa18cf0,
    0xad211fb5, 0x2c346198, 0x2d583072, 0xad49ab44, 0xad43f717, 0x2d68f9e8, 0x2c731fee, 0xac9ad9f8,
    0x2d0bdd4c, 0xac8d9098, 0xadb3387f, 0x2e0554d2, 0x2df389b8, 0xaec32c72, 0xad5848d0, 0x2f57a786,
    0xaee6d82a, 0xb049df7e, 0xaff2a17e, 0x306583ce, 0x309e80b4, 0xaf65db4b, 0xaf636b90, 0x31c0494b,
    0x329e8d0d, 0x32cef060, 0x32934154, 0xb280d004, 0xb380cc08, 0xb3a0eb69, 0xb34d69af, 0xb0d66701,
    0x3297df69, 0x32d7c25e, 0x32dd490e, 0x32f0d2c0, 0x329a0539, 0xb1348d80, 0xb36f6b1e, 0xb399325c,
    0xb33c3f20, 0x32087a33, 0x328b731c, 0x331d75aa, 0x331bf70c, 0x328bde7d, 0x32528db9, 0x3347bdf2,
    0xb35ea310, 0xb42b52b7, 0xb1894fb4, 0x346746c8, 0xb43fe03c, 0xb51fa399, 0x35bf3cb8, 0x37081d0d,
    0x37978e5c, 0x37d1a3a0, 0x37ad040f, 0x36138ff4, 0xb7b68513, 0xb8197534, 0xb8187c51, 0xb7ff0d9d,
    0xb8012ce4, 0xb81b020e, 0xb8278d89, 0xb826af69, 0xb849bd54, 0xb895ff27, 0xb8cff978, 0xb8eee2a8,
    0xb8ea4e10, 0xb8daa464, 0xb8d76f2e, 0xb8dd4808, 0xb8db20bd, 0xb8d18bba, 0xb8d6122e, 0xb8f4b93d,
    0xb90cbd81, 0xb911dc36, 0xb905bcea, 0xb8e7f417, 0xb8cfce28, 0xb8bf8c8c, 0xb8a6cb36, 0xb8871c56,
    0xb86d69f2, 0xb881c6cc, 0xb8947cdd, 0xb88e3da1, 0xb84df5ae, 0xb7d83cc1, 0xb715adfc, 0x364af9d7,
    0x379708b1, 0x3814125c, 0x383921f8, 0x3821ed60, 0x37ed4a39, 0x37f1fa3f, 0x3839294d, 0x3884536e,
    0x389cef5c, 0x38a9370e, 0x38ba53df, 0x38cf0a24, 0x38cf5df6, 0x38b040f1, 0x38881969, 0x38723715,
    0x3884da71, 0x389692df, 0x389db947, 0x389d69aa, 0x3898cfcb, 0x389617e6, 0x388d2c86, 0x3857bd84,
    0x37b13325, 0x36004eae, 0x373f148b, 0x37dd1fbd, 0x3770fc39, 0x33ed5049, 0x378de62d, 0x3805ee11,
    0xb5e3659d, 0xb8172f2b, 0xb77d77dd, 0xb698a553, 0xb89e3010, 0xb8ca17f7, 0x38f227dc, 0x39edd60f,
    0x3a1b0c15, 0x39b53d58, 0xb94c0c89, 0xba6c36b4, 0xbad42af7, 0xbb0db412, 0xbb1ea136, 0xbb28a800,
    0xbb37ed83, 0xbb4d7a28, 0xbb604115, 0xbb727029, 0xbb884aab, 0xbba43dab, 0xbbc58e78, 0xbbd63139,
    0xbbc9b74d, 0xbbb50fbf, 0xbbb1e822, 0xbbb6db92, 0xbbae957c, 0xbba851f3, 0xbbbb6ea4, 0xbbcaedc8,
    0xbbb2b24b, 0xbb97372d, 0xbbaafc8f, 0xbbaeb00b, 0xbac23477, 0x3bbb69f6, 0x3c421f66, 0x3c7523bb,
    0x3cbc9320, 0x3cfafb79, 0x3d238966, 0x3d3a0716, 0x3d71ffda, 0x3d891cf3, 0x3d91e0a8, 0x3da11bbf,
    0x3d9ae967, 0x3d9b4bb7, 0x3d8d90f1, 0x3d8d34a1, 0x3d8493d7, 0x3d66a6df, 0x3d5cfb75, 0x3d3cce18,
    0x3d12fe21, 0x3ce00569, 0x3c820d4e, 0x3a93b282, 0xbca7ccab, 0xbd049f03, 0xbd29359f, 0xbd63b484,
    0xbd6ba7c4, 0xbd84af00, 0xbda2f7bb, 0xbdb8a92e, 0xbdd5ab40, 0xbde936c8, 0xbdf05f93, 0xbe047a3f,
    0xbe0663c2, 0xbdf7750c, 0xbe0753c7, 0xbe012833, 0xbdeefcc3, 0xbdf20f94, 0xbdf078d9, 0xbdd52643,
    0xbdbb8b41, 0xbdae00dc, 0xbd97ac69, 0xbd747d66, 0xbd353a98, 0xbcf89ff9, 0xbc8814a2, 0xbad54e71,
    0x3c91ee6d, 0x3cec9e21, 0x3d4b7a93, 0x3d8bf45a, 0x3da7c00e, 0x3dc1131b, 0x3ddee992, 0x3def5287,
    0x3e00b46f, 0x3e016178, 0x3e07634c, 0x3e04b6f4, 0x3dfc0051, 0x3e054d2d, 0x3e02aafa, 0x3e03a98f,
    0x3dfe4e4a, 0x3df3686f, 0x3dd8cb8d, 0x3dc43fea, 0x3da6c129, 0x3d914392, 0x3d778549, 0x3d2a5d76,
    0x3ced7ad9, 0x3c301421, 0xbbec67ea, 0xbc5022bf, 0xbcddcf0e, 0xbd37432e, 0xbd66645d, 0xbd884c1f,
    0xbd987b1c, 0xbda61d3c, 0xbdcc5355, 0xbdd4b44d, 0xbdd2d492, 0xbdf71c82, 0xbddf4c37, 0xbded0383,
    0xbdf337d8, 0xbddded57, 0xbdd8d0df, 0xbdd45000, 0xbdbb60bd, 0xbd9c2822, 0xbd8f1bf7, 0xbd8667d1,
];

#[test]
fn decodes_first_wideband_packet() {
    let mut params = CodecParameters::new(CodecId::Speex, MediaType::Audio);
    params.extradata = HEADER_WB.to_vec();
    params.sample_rate = 16_000;
    params.channel_layout = ChannelLayout::unspec(1);

    let mut dec = SpeexDecoder::new(params).unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(&PACKET_WB);
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();

    let oxmpeg_core::frame::FrameData::Audio(audio) = &frame.data else {
        panic!("expected an audio frame");
    };
    assert_eq!(audio.nb_samples, 320);
    assert_eq!(audio.format, SampleFormat::Flt);
    assert_eq!(audio.sample_rate, 16_000);

    let plane = &audio.planes[0];
    let bytes = &plane.buffer.data()[plane.offset..plane.offset + 320 * 4];
    let got: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut sig = 0f64;
    let mut noise = 0f64;
    let mut max_diff = 0f32;
    for (g, r) in got.iter().zip(REFERENCE_WB.iter()) {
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
