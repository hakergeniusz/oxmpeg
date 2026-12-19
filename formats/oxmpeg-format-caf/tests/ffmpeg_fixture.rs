//! Demux a CAF file written by FFmpeg, committed as a fixture so the check
//! also runs where the FFmpeg CLI is not installed.

// Link the inventory registrations of the crate under test.
use oxmpeg_format_caf as _;

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_format::context::InputContext;

/// `ffmpeg -f s16le -ar 44100 -ac 2 -i ramp.pcm -c:a pcm_s16le
/// ffmpeg_s16le_stereo.caf`, where ramp.pcm holds 2000 interleaved stereo
/// samples of the deterministic ramp below.
const CAF: &[u8] = include_bytes!("fixtures/ffmpeg_s16le_stereo.caf");

/// The interleaved s16le samples the fixture was made from.
fn expected_pcm() -> Vec<u8> {
    let mut out = Vec::with_capacity(2000 * 2);
    for i in 0..2000usize {
        let sample = ((i as i32 * 37) % 20000 - 10000) as i16;
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

#[test]
fn demuxes_ffmpeg_made_caf() {
    let path = std::env::temp_dir().join(format!("oxmpeg-caf-fixture-{}.caf", std::process::id()));
    std::fs::write(&path, CAF).unwrap();

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.format_name(), "caf");
    let stream = input.stream(0).expect("one stream");
    assert_eq!(stream.codec_params.codec_id, CodecId::PcmS16le);
    assert_eq!(stream.codec_params.sample_rate, 44100);
    assert_eq!(stream.codec_params.channel_layout.nb_channels, 2);
    assert_eq!(stream.codec_params.block_align, 4);
    assert_eq!(stream.duration, 1000, "frames, one sample per frame");

    let mut pcm = Vec::new();
    loop {
        match input.read_packet() {
            Ok(pkt) => pcm.extend_from_slice(pkt.data.data()),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    assert_eq!(pcm, expected_pcm());

    let _ = std::fs::remove_file(&path);
}
