//! FATE-style integration gate for mov_text (`tx3g`) in MP4.
//!
//! Covers the stream-copy path the MP4 muxer takes for `SubMovText`
//! input (raw tx3g samples pass through unchanged; see
//! `tx3g_sample_for_packet` in the muxer):
//!
//! 1. SRT-shaped subtitle packets -> MP4 -> demux as `SubMovText`.
//! 2. Those demuxed tx3g samples -> second MP4 -> demux again.
//!
//! Every sample (including the cue-boundary empty ones) must come back
//! byte-identical with the same timestamps and durations. No external
//! sample or FFmpeg binary is required.

mod common;

use oxmpeg_format_mp4 as _;

use common::TempDir;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;

fn subtitle_stream(codec: CodecId, tb_den: i32) -> Stream {
    let mut params = CodecParameters::new(codec, MediaType::Subtitle);
    params.time_base = Rational::new(1, tb_den);
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, tb_den);
    stream
}

fn subtitle_packet(pts: i64, duration: i64, data: &[u8]) -> Packet {
    let mut pkt = Packet::from_slice(data);
    pkt.pts = pts;
    pkt.dts = pts;
    pkt.duration = duration;
    pkt.flags = PacketFlags::KEY;
    pkt
}

/// Plain text of a tx3g sample: 2-byte BE length followed by UTF-8 bytes.
fn tx3g_text(data: &[u8]) -> String {
    assert!(data.len() >= 2, "tx3g sample too short");
    let len = u16::from_be_bytes([data[0], data[1]]) as usize;
    assert!(2 + len <= data.len(), "tx3g text overruns sample");
    String::from_utf8_lossy(&data[2..2 + len]).into_owned()
}

struct Demuxed {
    params: CodecParameters,
    time_base: Rational,
    packets: Vec<Packet>,
}

fn demux(path: &str) -> Demuxed {
    let mut input = InputContext::open(path).expect("open MP4");
    assert_eq!(input.nb_streams(), 1, "expected one subtitle stream");
    let params = input.streams[0].codec_params.clone();
    let time_base = input.streams[0].time_base;
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    Demuxed {
        params,
        time_base,
        packets,
    }
}

#[test]
fn mov_text_mp4_mux_demux_remux_roundtrip() {
    let tmp = TempDir::new("mov_text_remux");
    let first = tmp.path("first.mp4");
    let second = tmp.path("second.mp4");

    // 1. SRT-shaped packets -> mov_text MP4.
    let mut out = OutputContext::create(&first, "mp4", &[subtitle_stream(CodecId::SubSrt, 1000)])
        .expect("create first MP4");
    out.write_packet(&subtitle_packet(1000, 2500, b"Hello mov_text"))
        .expect("write first cue");
    out.write_packet(&subtitle_packet(5250, 1750, b"Second cue"))
        .expect("write second cue");
    out.finish().expect("finish first MP4");

    let demuxed = demux(&first);
    assert_eq!(demuxed.params.codec_id, CodecId::SubMovText);
    assert_eq!(demuxed.params.media_type, MediaType::Subtitle);
    assert_eq!(demuxed.time_base, Rational::new(1, 1000));
    // Leading empty sample, cue, gap empty, cue, final empty end sample.
    assert_eq!(demuxed.packets.len(), 5, "sample count");
    let cue_texts: Vec<String> = demuxed
        .packets
        .iter()
        .map(|p| tx3g_text(p.data.data()))
        .filter(|t| !t.is_empty())
        .collect();
    assert_eq!(cue_texts, ["Hello mov_text", "Second cue"]);

    // 2. Stream-copy the demuxed tx3g samples into a second MP4.
    let mut params = demuxed.params.clone();
    params.time_base = demuxed.time_base;
    let mut stream = Stream::new(0, params);
    stream.time_base = demuxed.time_base;
    let mut out = OutputContext::create(&second, "mp4", &[stream]).expect("create second MP4");
    for pkt in &demuxed.packets {
        out.write_packet(pkt).expect("stream-copy tx3g sample");
    }
    out.finish().expect("finish second MP4");

    // 3. The remuxed track demuxes to the same samples and timestamps.
    let remuxed = demux(&second);
    assert_eq!(remuxed.params.codec_id, CodecId::SubMovText);
    assert_eq!(remuxed.time_base, Rational::new(1, 1000));
    assert_eq!(
        remuxed.packets.len(),
        demuxed.packets.len(),
        "stream copy changed the sample count"
    );
    for (i, (before, after)) in demuxed.packets.iter().zip(&remuxed.packets).enumerate() {
        assert_eq!(before.data.data(), after.data.data(), "sample {i} payload");
        assert_eq!(before.pts, after.pts, "sample {i} pts");
        // The muxer gives a zero-duration sample (the trailing end-of-cue
        // marker) a one-tick stts duration, so allow exactly that adjustment.
        assert_eq!(
            before.duration.max(1),
            after.duration,
            "sample {i} duration"
        );
    }
}

/// Codec-level roundtrip, activated when a mov_text decoder is linked.
///
/// Main currently only carries the MP4 mux/demux side of mov_text, so this
/// skips cleanly until the decoder lands; once it does, demuxed tx3g samples
/// must decode to the cue text with microsecond timestamps.
#[test]
fn mov_text_decoder_roundtrip_when_registered() {
    use oxmpeg_codec::decoder::DecoderBuilder;
    use oxmpeg_codec::registry;

    if registry::find_decoder(CodecId::SubMovText).is_none() {
        eprintln!("SKIP: no mov_text decoder registered in this build");
        return;
    }

    let tmp = TempDir::new("mov_text_decode");
    let path = tmp.path("in.mp4");
    let mut out = OutputContext::create(&path, "mp4", &[subtitle_stream(CodecId::SubSrt, 1000)])
        .expect("create MP4");
    out.write_packet(&subtitle_packet(1000, 2500, b"Hello mov_text"))
        .expect("write first cue");
    out.write_packet(&subtitle_packet(5250, 1750, b"Second cue"))
        .expect("write second cue");
    out.finish().expect("finish MP4");

    let demuxed = demux(&path);
    let mut params = demuxed.params.clone();
    params.time_base = demuxed.time_base;
    let mut dec = DecoderBuilder::new(params)
        .open()
        .expect("open mov_text decoder");
    let mut cues = Vec::new();
    for pkt in &demuxed.packets {
        dec.send_packet(Some(pkt)).expect("send tx3g sample");
        while let Ok(frame) = dec.receive_frame() {
            let video = frame.video().expect("subtitle carrier frame");
            let plane = video.planes.first().expect("carrier plane");
            let bytes = plane.buffer.data();
            let start = plane.offset.min(bytes.len());
            let end = start.saturating_add(plane.linesize).min(bytes.len());
            let text = String::from_utf8_lossy(&bytes[start..end]).into_owned();
            if !text.is_empty() {
                cues.push((frame.pts, frame.duration, text));
            }
        }
    }
    dec.send_packet(None).expect("flush mov_text decoder");

    assert_eq!(cues.len(), 2, "decoded cues: {cues:?}");
    assert_eq!(
        cues[0],
        (1_000_000, 2_500_000, "Hello mov_text".to_string())
    );
    assert_eq!(cues[1], (5_250_000, 1_750_000, "Second cue".to_string()));
}
