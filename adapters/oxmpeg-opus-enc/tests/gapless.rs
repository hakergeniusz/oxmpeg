//! Gapless end-to-end gates for Opus: encode -> Ogg mux -> Ogg demux -> decode
//! must return exactly the number of samples that went in.
//!
//! The Opus pre-skip (OpusHead bytes 10..12, always in 48 kHz samples) is the
//! encoder lookahead the decoder must discard at the start; the final Ogg page
//! granule carries the end position (`pre_skip + input samples`), from which
//! the demuxer derives the tail padding to trim.

use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

use oxmpeg_codec::decoder::{CodecParameters, DecoderBuilder};
use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{Demuxer, Stream};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::registry::find_muxer_by_name;
use oxmpeg_format_ogg::OggDemuxer;

// Keep the adapter registrations linked into the test binary.
use oxmpeg_opus_enc as _;
use oxmpeg_symphonia as _;

const RATE: u32 = 48_000;
const FRAME_SIZE: usize = 960;

struct MemoryIo {
    shared: Arc<Mutex<Vec<u8>>>,
    pos: usize,
}

impl MemoryIo {
    fn new() -> (Self, Arc<Mutex<Vec<u8>>>) {
        let shared = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                shared: Arc::clone(&shared),
                pos: 0,
            },
            shared,
        )
    }

    fn from_bytes(data: Vec<u8>) -> Self {
        Self {
            shared: Arc::new(Mutex::new(data)),
            pos: 0,
        }
    }
}

impl IoContext for MemoryIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let shared = self.shared.lock().unwrap();
        let remaining = shared.len().saturating_sub(self.pos);
        let n = buf.len().min(remaining);
        buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        let mut shared = self.shared.lock().unwrap();
        let end = self.pos + buf.len();
        if end > shared.len() {
            shared.resize(end, 0);
        }
        shared[self.pos..end].copy_from_slice(buf);
        self.pos = end;
        Ok(buf.len())
    }

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        let shared = self.shared.lock().unwrap();
        let new_pos = match pos {
            SeekFrom::Start(p) => p as i64,
            SeekFrom::End(off) => shared.len() as i64 + off,
            SeekFrom::Current(off) => self.pos as i64 + off,
        }
        .max(0) as usize;
        self.pos = new_pos;
        Ok(new_pos as u64)
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos as u64)
    }

    fn size(&mut self) -> Result<u64> {
        Ok(self.shared.lock().unwrap().len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }
}

/// 440 Hz sine at half scale.
fn sine(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| 0.5 * (std::f32::consts::TAU * 440.0 * i as f32 / RATE as f32).sin())
        .collect()
}

fn audio_frame(samples: &[f32]) -> Frame {
    let mut frame = Frame::new_audio(
        samples.len() as u32,
        SampleFormat::Flt,
        RATE,
        ChannelLayout::mono(),
    );
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    if let FrameData::Audio(audio) = &mut frame.data {
        audio.planes = vec![FramePlane {
            buffer: Buffer::from_slice(&bytes),
            offset: 0,
            linesize: bytes.len(),
        }];
    }
    frame
}

/// Encode `source` and drain, returning OpusHead extradata and packets.
fn encode(source: &[f32], options: &[(&str, &str)]) -> (Vec<u8>, Vec<Packet>) {
    let mut builder = EncoderBuilder::new(CodecId::Opus, MediaType::Audio);
    builder.sample_rate = RATE;
    builder.channel_layout = ChannelLayout::mono();
    builder.time_base = Rational::new(1, RATE as i32);
    builder.bit_rate = 64_000;
    for (key, value) in options {
        builder = builder.option(key, value);
    }
    let mut encoder = builder.open().expect("Opus encoder is registered");
    let extradata = encoder.extradata().expect("OpusHead extradata");
    for chunk in source.chunks(FRAME_SIZE) {
        encoder.send_frame(Some(&audio_frame(chunk))).unwrap();
    }
    encoder.send_frame(None).unwrap();
    let mut packets = Vec::new();
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => packets.push(pkt),
            Err(oxmpeg_core::Error::Eof) => break,
            Err(e) => panic!("encoding failed: {e}"),
        }
    }
    (extradata, packets)
}

/// Mux packets into Ogg. `duration` is the stream duration in the stream time
/// base (what a transcode knows from the input); `None` leaves it unknown.
fn mux_ogg(stream: Stream, packets: &[Packet], duration: Option<i64>) -> Vec<u8> {
    let (io, shared) = MemoryIo::new();
    let mut io = BufferedIo::new(Box::new(io));
    let mut muxer = find_muxer_by_name("ogg")
        .expect("Ogg muxer registered")
        .create()
        .expect("create Ogg muxer");

    let mut stream = stream;
    stream.duration = duration.unwrap_or(0);

    muxer.write_header(&mut io, &[stream]).unwrap();
    for pkt in packets {
        muxer.write_packet(&mut io, pkt).unwrap();
    }
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();

    shared.lock().unwrap().clone()
}

/// An Opus stream over `extradata`, 48 kHz, mono.
fn opus_stream(extradata: &[u8]) -> Stream {
    let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
    params.extradata = extradata.to_vec();
    params.sample_rate = RATE;
    params.channel_layout = ChannelLayout::mono();
    let mut stream = Stream::new(0, params);
    stream.time_base = Rational::new(1, RATE as i32);
    stream
}

/// Demux Ogg bytes and decode every packet, returning the per-channel sample
/// count.
fn demux_and_decode(bytes: Vec<u8>) -> usize {
    let mut io = BufferedIo::new(Box::new(MemoryIo::from_bytes(bytes)));
    let mut demuxer = OggDemuxer::new();
    let header = demuxer.read_header(&mut io).unwrap();
    let params = header.streams[0].codec_params.clone();
    let mut decoder = DecoderBuilder::new(params)
        .open()
        .expect("Opus decoder is registered");

    let mut samples = 0usize;
    let mut feed = |pkt: Option<&Packet>| {
        decoder.send_packet(pkt).unwrap();
        while let Ok(frame) = decoder.receive_frame() {
            let FrameData::Audio(audio) = &frame.data else {
                panic!("expected audio");
            };
            samples += audio.nb_samples as usize;
        }
    };
    while let Ok(pkt) = demuxer.read_packet(&mut io) {
        feed(Some(&pkt));
    }
    feed(None);
    samples
}

/// Demux Ogg bytes into the stream description and packets.
fn demux(bytes: Vec<u8>) -> (Stream, Vec<Packet>) {
    let mut io = BufferedIo::new(Box::new(MemoryIo::from_bytes(bytes)));
    let mut demuxer = OggDemuxer::new();
    let header = demuxer.read_header(&mut io).unwrap();
    let mut packets = Vec::new();
    while let Ok(pkt) = demuxer.read_packet(&mut io) {
        packets.push(pkt);
    }
    (header.streams[0].clone(), packets)
}

/// Granule position of the last Ogg page.
fn last_granule(bytes: &[u8]) -> u64 {
    let mut at = 0usize;
    let mut last = 0u64;
    while at + 27 <= bytes.len() {
        assert_eq!(&bytes[at..at + 4], b"OggS", "capture pattern at {at}");
        let granule = u64::from_le_bytes(bytes[at + 6..at + 14].try_into().unwrap());
        let nsegs = bytes[at + 26] as usize;
        let body: usize = bytes[at + 27..at + 27 + nsegs]
            .iter()
            .map(|&v| usize::from(v))
            .sum();
        last = granule;
        at += 27 + nsegs + body;
    }
    assert_eq!(at, bytes.len(), "trailing bytes after the last page");
    last
}

#[test]
fn ogg_roundtrip_is_exactly_input_length() {
    // A length that is a multiple of the frame size, one that is not, and each
    // application's pre-skip value must all come back exactly.
    for (application, input_len) in [
        ("lowdelay", 48_000usize),
        ("audio", 48_000),
        ("voip", 48_000),
        ("lowdelay", 44_100),
    ] {
        let source = sine(input_len);
        let (extradata, packets) = encode(&source, &[("application", application)]);
        let bytes = mux_ogg(opus_stream(&extradata), &packets, Some(input_len as i64));
        let decoded = demux_and_decode(bytes);
        assert_eq!(
            decoded, input_len,
            "{application}: decoded {decoded} samples for {input_len} input samples"
        );
    }
}

#[test]
fn ogg_roundtrip_without_known_duration_is_exactly_input_length() {
    let input_len = 48_000usize;
    let source = sine(input_len);
    let (extradata, packets) = encode(&source, &[]);
    // No stream duration: the muxer cannot cap the final granule from it, so
    // the encoder's last packet duration must already end at pre_skip + input.
    let bytes = mux_ogg(opus_stream(&extradata), &packets, None);
    let decoded = demux_and_decode(bytes);
    assert_eq!(decoded, input_len);
}

/// Decode an ffmpeg-made Opus file: the demuxer derives the start trim from
/// OpusHead and the end trim from the EOS granule, and the decoder must apply
/// both. The reference is ffmpeg decoding the same file.
#[test]
fn ffmpeg_made_opus_file_decodes_to_exact_length() {
    let dir = std::env::temp_dir().join(format!("oxmpeg-opus-gapless-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("reference.opus");
    let encoded = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.5:sample_rate=48000",
            "-c:a",
            "libopus",
            "-y",
        ])
        .arg(&path)
        .status();
    let Ok(status) = encoded else {
        eprintln!("Skipping: ffmpeg not available");
        return;
    };
    if !status.success() {
        eprintln!("Skipping: ffmpeg cannot encode Opus");
        return;
    }

    // ffmpeg's own decode is the reference sample count (mono s16 output).
    let out = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&path)
        .args(["-f", "s16le", "-"])
        .output()
        .expect("run ffmpeg decode");
    let reference = out.stdout.len() / 2;
    assert_eq!(reference, 24_000, "0.5 s at 48 kHz");

    let bytes = std::fs::read(&path).unwrap();
    let ours = demux_and_decode(bytes.clone());
    assert_eq!(ours, reference, "our decode of an ffmpeg-made Opus file");

    // Remuxing must preserve the end granule and the decoded length: the
    // demuxed packet timeline already excludes the pre-skip, which the Ogg
    // muxer adds back.
    let (stream, packets) = demux(bytes.clone());
    let remuxed = mux_ogg(stream, &packets, None);
    assert_eq!(
        last_granule(&remuxed),
        last_granule(&bytes),
        "remuxed EOS granule"
    );
    assert_eq!(demux_and_decode(remuxed), reference);

    let _ = std::fs::remove_dir_all(&dir);
}
