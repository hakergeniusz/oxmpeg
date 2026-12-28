//! Unit tests using synthetic RIFF/AVI chunks.

use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::{PROBE_SCORE_MAX, ProbeData};
use oxmpeg_format::registry::{demuxers, find_demuxer_by_name};

fn chunk(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(tag);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() & 1 != 0 {
        out.push(0);
    }
    out
}

fn list(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(kind);
    body.extend_from_slice(payload);
    chunk(b"LIST", &body)
}

fn avih(width: u32, height: u32, frames: u32) -> Vec<u8> {
    avih_flags(width, height, frames, 0)
}

fn avih_flags(width: u32, height: u32, frames: u32, flags: u32) -> Vec<u8> {
    let fields = [
        40_000u32, // dwMicroSecPerFrame
        0,         // dwMaxBytesPerSec
        0,         // dwPaddingGranularity
        flags,     // dwFlags
        0,         // reserved[0]
        0,         // reserved[1]
        frames,    // dwTotalFrames
        0,         // dwInitialFrames
        width,     // dwWidth
        height,    // dwHeight
    ];
    let mut payload = Vec::new();
    for f in fields {
        payload.extend_from_slice(&f.to_le_bytes());
    }
    payload.resize(56, 0);
    chunk(b"avih", &payload)
}

fn strh_video(scale: u32, rate: u32, frames: u32) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"vids"); // fccType
    p.extend_from_slice(b"H264"); // fccHandler
    p.extend_from_slice(&0u32.to_le_bytes()); // dwFlags
    p.extend_from_slice(&0u16.to_le_bytes()); // wPriority
    p.extend_from_slice(&0u16.to_le_bytes()); // wLanguage
    p.extend_from_slice(&0u32.to_le_bytes()); // dwInitialFrames
    p.extend_from_slice(&scale.to_le_bytes());
    p.extend_from_slice(&rate.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes()); // dwStart
    p.extend_from_slice(&frames.to_le_bytes()); // dwLength
    p.extend_from_slice(&0u32.to_le_bytes()); // dwSuggestedBufferSize
    p.extend_from_slice(&0u32.to_le_bytes()); // dwQuality
    p.extend_from_slice(&0u32.to_le_bytes()); // dwSampleSize
    p.resize(56, 0);
    chunk(b"strh", &p)
}

fn strh_audio(sample_size: u32) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"auds");
    p.extend_from_slice(b"\x01\x00\x00\x00"); // WAVE_FORMAT_PCM handler
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend_from_slice(&0u16.to_le_bytes());
    p.extend_from_slice(&0u16.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend_from_slice(&1u32.to_le_bytes()); // scale
    p.extend_from_slice(&8000u32.to_le_bytes()); // rate
    p.extend_from_slice(&0u32.to_le_bytes()); // start
    p.extend_from_slice(&0u32.to_le_bytes()); // length
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend_from_slice(&sample_size.to_le_bytes());
    p.resize(56, 0);
    chunk(b"strh", &p)
}

fn strf_video(width: u32, height: u32, fourcc: &[u8; 4]) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&40u32.to_le_bytes()); // biSize
    p.extend_from_slice(&(width as i32).to_le_bytes());
    p.extend_from_slice(&(height as i32).to_le_bytes());
    p.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    p.extend_from_slice(&24u16.to_le_bytes()); // biBitCount
    p.extend_from_slice(fourcc);
    p.resize(40, 0);
    chunk(b"strf", &p)
}

fn strf_audio(channels: u16, sample_rate: u32, bits: u16, block_align: u16) -> Vec<u8> {
    strf_audio_tag(1, channels, sample_rate, bits, block_align)
}

fn strf_audio_tag(
    tag: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
    block_align: u16,
) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&tag.to_le_bytes()); // WAVE_FORMAT_*
    p.extend_from_slice(&channels.to_le_bytes());
    p.extend_from_slice(&sample_rate.to_le_bytes());
    p.extend_from_slice(&(sample_rate * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
    p.extend_from_slice(&block_align.to_le_bytes());
    p.extend_from_slice(&bits.to_le_bytes());
    p.resize(16, 0);
    chunk(b"strf", &p)
}

/// Build an AVI with one video stream and optional PCM audio stream.
fn build_avi(
    frames: &[&[u8]],
    audio: Option<&[u8]>,
    info_tags: &[([u8; 4], &[u8])],
    strn: Option<&[u8]>,
) -> Vec<u8> {
    let mut extra = Vec::new();
    if let Some(name) = strn {
        extra.extend_from_slice(&chunk(b"strn", name));
    }
    build_avi_with_video_strl(frames, audio, info_tags, &extra)
}

/// Same as [`build_avi`], with extra chunks appended to the video `strl`.
fn build_avi_with_video_strl(
    frames: &[&[u8]],
    audio: Option<&[u8]>,
    info_tags: &[([u8; 4], &[u8])],
    extra_strl: &[u8],
) -> Vec<u8> {
    let mut hdrl = avih(160, 120, frames.len() as u32);
    let mut strl = strh_video(1, 25, frames.len() as u32);
    strl.extend_from_slice(&strf_video(160, 120, b"H264"));
    strl.extend_from_slice(extra_strl);
    hdrl.extend_from_slice(&list(b"strl", &strl));

    let mut idx_entries = Vec::new();
    let mut movi = Vec::new();
    let mut video_pos = 0u32;
    for (i, frame) in frames.iter().enumerate() {
        let tag = if i == 0 { b"00dc" } else { b"00db" };
        let c = chunk(tag, frame);
        idx_entries.extend_from_slice(b"00dc");
        let key_flag: u32 = if i == 0 { 0x10 } else { 0 };
        idx_entries.extend_from_slice(&key_flag.to_le_bytes());
        idx_entries.extend_from_slice(&video_pos.to_le_bytes());
        idx_entries.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        video_pos += c.len() as u32;
        movi.extend_from_slice(&c);
    }
    if let Some(samples) = audio {
        let mut strl = strh_audio(2);
        strl.extend_from_slice(&strf_audio(1, 8000, 8, 2));
        hdrl.extend_from_slice(&list(b"strl", &strl));
        let c = chunk(b"01wb", samples);
        idx_entries.extend_from_slice(b"01wb");
        idx_entries.extend_from_slice(&0x10u32.to_le_bytes());
        idx_entries.extend_from_slice(&video_pos.to_le_bytes());
        idx_entries.extend_from_slice(&(samples.len() as u32).to_le_bytes());
        movi.extend_from_slice(&c);
    }

    let mut body = Vec::new();
    if !info_tags.is_empty() {
        let mut info = Vec::new();
        for (tag, value) in info_tags {
            info.extend_from_slice(&chunk(tag, value));
        }
        body.extend_from_slice(&list(b"INFO", &info));
    }
    body.extend_from_slice(&list(b"hdrl", &hdrl));
    body.extend_from_slice(&list(b"movi", &movi));
    body.extend_from_slice(&chunk(b"idx1", &idx_entries));

    let mut avi = Vec::new();
    avi.extend_from_slice(b"RIFF");
    avi.extend_from_slice(&(body.len() as u32).to_le_bytes());
    avi.extend_from_slice(b"AVI ");
    avi.extend_from_slice(&body);
    avi
}

/// Build an AVI with a single audio stream: `strh` sample size, WAVEFORMATEX
/// codec tag and block align, and the given `movi` chunks in order.
fn build_audio_avi(
    sample_size: u32,
    wave_tag: u16,
    block_align: u16,
    audio_chunks: &[Vec<u8>],
) -> Vec<u8> {
    let mut hdrl = avih(0, 0, 0);
    let mut strl = strh_audio(sample_size);
    strl.extend_from_slice(&strf_audio_tag(wave_tag, 1, 44100, 0, block_align));
    hdrl.extend_from_slice(&list(b"strl", &strl));

    let mut idx_entries = Vec::new();
    let mut movi = Vec::new();
    let mut pos = 0u32;
    for data in audio_chunks {
        let c = chunk(b"00wb", data);
        idx_entries.extend_from_slice(b"00wb");
        idx_entries.extend_from_slice(&0x10u32.to_le_bytes());
        idx_entries.extend_from_slice(&pos.to_le_bytes());
        idx_entries.extend_from_slice(&(data.len() as u32).to_le_bytes());
        pos += c.len() as u32;
        movi.extend_from_slice(&c);
    }

    let mut body = Vec::new();
    body.extend_from_slice(&list(b"hdrl", &hdrl));
    body.extend_from_slice(&list(b"movi", &movi));
    body.extend_from_slice(&chunk(b"idx1", &idx_entries));

    let mut avi = Vec::new();
    avi.extend_from_slice(b"RIFF");
    avi.extend_from_slice(&(body.len() as u32).to_le_bytes());
    avi.extend_from_slice(b"AVI ");
    avi.extend_from_slice(&body);
    avi
}

/// A unique temporary directory owned by a single test, removed on drop.
///
/// Tests run concurrently and `TMPDIR` may be a shared mount used by several
/// agents at once, so each test gets its own directory instead of writing
/// fixed file names straight into `std::env::temp_dir()`.
struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(test_name: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "oxmpeg-avi-unit-{test_name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        Self(dir)
    }

    /// Path of `name` inside the directory.
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn demuxer_is_registered() {
    let factory = find_demuxer_by_name("avi").expect("avi demuxer not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "avi");
    assert_eq!(desc.long_name, "AVI (Audio Video Interleaved)");
    assert_eq!(desc.extensions, "avi");
    assert_eq!(desc.mime_types, "video/x-msvideo");
    assert!(factory.create().is_ok());
    assert!(demuxers().any(|f| f.descriptor().name == "avi"));
}

#[test]
fn probe_detects_avi_headers() {
    let factory = find_demuxer_by_name("avi").unwrap();
    for form in [b"AVI ".as_slice(), b"AVIX", b"AVI\x19"] {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&100u32.to_le_bytes());
        buf.extend_from_slice(form);
        let data = ProbeData {
            filename: "x.avi",
            buf: &buf,
        };
        assert_eq!(factory.probe(&data), PROBE_SCORE_MAX);
    }
    let bad = b"RIFF\x64\x00\x00\x00WAVEfmt ";
    let data = ProbeData {
        filename: "x.wav",
        buf: bad,
    };
    assert_eq!(factory.probe(&data), 0);
    let short = ProbeData {
        filename: "x.avi",
        buf: b"RIFF",
    };
    assert_eq!(factory.probe(&short), 0);
}

#[test]
fn parses_synthetic_video_avi() {
    let data = build_avi(&[b"frame-one", b"two", b"three!"], None, &[], None);
    let dir = TempDir::new("video");
    let path = dir.path("clip.avi");
    std::fs::write(&path, &data).unwrap();

    let mut input = InputContext::open(&path).unwrap();
    assert_eq!(input.nb_streams(), 1);
    let st = input.stream(0).unwrap();
    assert_eq!(
        st.codec_params.codec_id,
        oxmpeg_core::codec_id::CodecId::H264
    );
    assert_eq!(st.codec_params.media_type, MediaType::Video);
    assert_eq!(st.codec_params.width, 160);
    assert_eq!(st.codec_params.height, 120);
    assert_eq!(st.time_base, Rational::new(1, 25));
    assert_eq!(st.nb_frames, 3);
    assert_eq!(st.duration, 3);

    let mut frames = Vec::new();
    let mut dts = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => {
                frames.push(p.data.data().to_vec());
                dts.push(p.dts);
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("unexpected error: {e}"),
        }
    }
    assert_eq!(
        frames,
        vec![b"frame-one".to_vec(), b"two".to_vec(), b"three!".to_vec()]
    );
    assert_eq!(dts, vec![0, 1, 2]);
}

/// Payload of a `vprp` chunk: header fields followed by one field entry.
fn vprp_payload(aspect_num: u16, aspect_den: u16, active_w: u32, active_h: u32) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&0u32.to_le_bytes()); // video format
    p.extend_from_slice(&0u32.to_le_bytes()); // video standard
    p.extend_from_slice(&25u32.to_le_bytes()); // frame rate
    p.extend_from_slice(&active_w.to_le_bytes()); // frame width
    p.extend_from_slice(&active_h.to_le_bytes()); // frame height
    p.extend_from_slice(&aspect_den.to_le_bytes());
    p.extend_from_slice(&aspect_num.to_le_bytes());
    p.extend_from_slice(&active_w.to_le_bytes()); // active width
    p.extend_from_slice(&active_h.to_le_bytes()); // active height
    p.extend_from_slice(&1u32.to_le_bytes()); // fields per frame
    p.resize(68, 0); // one 8-word field entry
    p
}

#[test]
fn parses_vprp_sample_aspect_ratio() {
    let vprp = chunk(b"vprp", &vprp_payload(16, 9, 160, 120));
    let data = build_avi_with_video_strl(&[b"frame"], None, &[], &vprp);
    let dir = TempDir::new("vprp");
    let path = dir.path("clip.avi");
    std::fs::write(&path, &data).unwrap();

    let input = InputContext::open(&path).unwrap();
    // 16/9 active aspect over a 160x120 frame is 4/3.
    assert_eq!(
        input.stream(0).unwrap().sample_aspect_ratio,
        Rational::new(4, 3)
    );
    drop(input);

    // A vprp with a zero active size is ignored, like FFmpeg.
    let vprp = chunk(b"vprp", &vprp_payload(16, 9, 0, 0));
    let data = build_avi_with_video_strl(&[b"frame"], None, &[], &vprp);
    std::fs::write(&path, &data).unwrap();
    let input = InputContext::open(&path).unwrap();
    assert_eq!(
        input.stream(0).unwrap().sample_aspect_ratio,
        Rational::new(0, 1)
    );
    drop(input);

    // A truncated vprp (<= 9 words) is skipped without reading past it.
    let vprp = chunk(b"vprp", &[0u8; 20]);
    let data = build_avi_with_video_strl(&[b"frame"], None, &[], &vprp);
    std::fs::write(&path, &data).unwrap();
    let input = InputContext::open(&path).unwrap();
    assert_eq!(
        input.stream(0).unwrap().sample_aspect_ratio,
        Rational::new(0, 1)
    );
}

#[test]
fn parses_synthetic_audio_video_avi() {
    let samples = [0u8, 1, 2, 3, 4, 5, 6, 7];
    let data = build_avi(&[b"v1", b"v2"], Some(&samples), &[], None);
    let dir = TempDir::new("audio-video");
    let path = dir.path("clip.avi");
    std::fs::write(&path, &data).unwrap();

    let mut input = InputContext::open(&path).unwrap();
    assert_eq!(input.nb_streams(), 2);
    assert_eq!(
        input.stream(0).unwrap().codec_params.media_type,
        MediaType::Video
    );
    let audio = input.stream(1).unwrap();
    assert_eq!(audio.codec_params.media_type, MediaType::Audio);
    assert_eq!(
        audio.codec_params.codec_id,
        oxmpeg_core::codec_id::CodecId::PcmU8
    );
    assert_eq!(audio.codec_params.sample_rate, 8000);
    assert_eq!(audio.codec_params.channel_layout.nb_channels, 1);
    assert_eq!(audio.time_base, Rational::new(1, 8000));

    // First the video frames, then the audio chunk (all packets are emitted
    // in file order).
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => packets.push((p.stream_index, p.dts, p.data.data().to_vec())),
            Err(Error::Eof) => break,
            Err(e) => panic!("unexpected error: {e}"),
        }
    }
    assert_eq!(packets.len(), 3);
    assert_eq!(packets[0].1, 0);
    assert_eq!(packets[1].1, 1);
    assert_eq!(packets[2].0, 1);
    assert_eq!(packets[2].2, samples.to_vec());
}

// ---------------------------------------------------------------------------
// Audio chunk grouping
// ---------------------------------------------------------------------------

/// A synthetic MPEG-1 Layer III frame at 128 kbit/s / 44100 Hz: 417 bytes
/// without the padding bit, 418 with it. The payload never looks like a
/// frame header.
fn mp3_frame(padded: bool) -> Vec<u8> {
    let (header, len): (u32, usize) = if padded {
        (0xFFFB_9200, 418)
    } else {
        (0xFFFB_9000, 417)
    };
    let mut frame = Vec::with_capacity(len);
    frame.extend_from_slice(&header.to_be_bytes());
    frame.extend(std::iter::repeat_n(0x11u8, len - 4));
    frame
}

/// Demux `data` and return the payload of every packet.
fn packet_payloads(data: &[u8], test_name: &str) -> Vec<Vec<u8>> {
    let dir = TempDir::new(test_name);
    let path = dir.path("clip.avi");
    std::fs::write(&path, data).unwrap();
    open_and_read(&path)
        .into_iter()
        .map(|(_, payload)| payload)
        .collect()
}

#[test]
fn groups_mp3_chunks_split_across_frames() {
    let frames = [mp3_frame(false), mp3_frame(true)];
    // Split every frame over three chunks, so no chunk is a whole frame.
    let mut chunks = Vec::new();
    for frame in &frames {
        chunks.push(frame[..100].to_vec());
        chunks.push(frame[100..300].to_vec());
        chunks.push(frame[300..].to_vec());
    }
    let data = build_audio_avi(0, 0x0055, 0, &chunks);
    assert_eq!(packet_payloads(&data, "mp3-split"), frames.to_vec());
}

#[test]
fn groups_mp3_chunks_with_several_frames() {
    let f1 = mp3_frame(false);
    let f2 = mp3_frame(true);
    let f3 = mp3_frame(false);
    let mut big = Vec::new();
    big.extend_from_slice(&f1);
    big.extend_from_slice(&f2);
    big.extend_from_slice(&f3[..50]);
    let chunks = vec![big, f3[50..].to_vec()];
    let data = build_audio_avi(0, 0x0055, 0, &chunks);
    assert_eq!(packet_payloads(&data, "mp3-multi"), vec![f1, f2, f3]);
}

#[test]
fn mp3_garbage_prefix_is_kept_with_the_next_frame() {
    // ff_combine_frame() returns everything up to the end of the frame,
    // including bytes that did not parse as a header.
    let frame = mp3_frame(false);
    let mut chunk = vec![0u8; 50];
    chunk.extend_from_slice(&frame);
    let data = build_audio_avi(0, 0x0055, 0, &[chunk]);
    let mut expected = vec![0u8; 50];
    expected.extend_from_slice(&frame);
    assert_eq!(packet_payloads(&data, "mp3-garbage"), vec![expected]);
}

#[test]
fn groups_audio_chunks_by_sample_size() {
    // dwSampleSize 64: chunks are regrouped into exact 64-byte blocks.
    let chunks = vec![vec![1u8; 40], vec![2u8; 40], vec![3u8; 40], vec![4u8; 10]];
    let data = build_audio_avi(64, 1, 64, &chunks);
    let packets = packet_payloads(&data, "block-align");
    assert_eq!(
        packets.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![64, 64, 2]
    );
    assert_eq!(packets.concat(), chunks.concat());
}

#[test]
fn small_sample_size_keeps_one_chunk_per_packet() {
    // dwSampleSize below 32 reads whole chunks, like FFmpeg (the 1024x
    // multiplier in avi_read_packet()).
    let chunks = vec![vec![7u8; 100], vec![8u8; 100]];
    let data = build_audio_avi(2, 1, 2, &chunks);
    assert_eq!(packet_payloads(&data, "small-sample-size"), chunks);
}

#[test]
fn parses_info_metadata() {
    let info: [([u8; 4], &[u8]); 2] = [
        (*b"INAM", b"Oxmpeg Test Clip\0"),
        (*b"ISFT", b"oxmpeg-unit-test\0"),
    ];
    let data = build_avi(&[b"frame"], None, &info, None);
    let dir = TempDir::new("info");
    let path = dir.path("clip.avi");
    std::fs::write(&path, &data).unwrap();

    // avidec.c converts the fourcc keys: INAM -> title, and ISFT -> software
    // (avi_metadata_conv runs before ff_riff_info_conv, so ISFT never reaches
    // the encoder mapping).
    let input = InputContext::open(&path).unwrap();
    assert_eq!(input.metadata.get("title"), Some("Oxmpeg Test Clip"));
    assert_eq!(input.metadata.get("software"), Some("oxmpeg-unit-test"));
}

#[test]
fn parses_strn_stream_name() {
    let data = build_avi(&[b"frame"], None, &[], Some(b"Camera\0"));
    let dir = TempDir::new("strn");
    let path = dir.path("clip.avi");
    std::fs::write(&path, &data).unwrap();

    // avidec.c: strn is stored on the stream and converted to `title`.
    let input = InputContext::open(&path).unwrap();
    assert_eq!(
        input.stream(0).unwrap().metadata.get("title"),
        Some("Camera")
    );
    assert!(input.metadata.is_empty());
}

#[test]
fn rejects_invalid_riff_header() {
    let data = b"RIFF\x00\x00\x00\x00WAVEfmt ";
    let dir = TempDir::new("invalid");
    let path = dir.path("clip.avi");
    std::fs::write(&path, data).unwrap();
    assert!(InputContext::open(&path).is_err());
}

// ---------------------------------------------------------------------------
// OpenDML (AVIX) multi-RIFF files
// ---------------------------------------------------------------------------

/// `##dc` (video) / `##wb` (audio) chunk tag for a stream.
fn stream_fourcc(stream: usize, video: bool) -> [u8; 4] {
    let mut tag = *b"00wb";
    tag[0] = b'0' + (stream / 10) as u8;
    tag[1] = b'0' + (stream % 10) as u8;
    if video {
        tag[2] = b'd';
        tag[3] = b'c';
    }
    tag
}

/// `ix##` OpenDML leaf index tag for a stream.
fn ix_fourcc(stream: usize) -> [u8; 4] {
    let mut tag = *b"ix00";
    tag[2] = b'0' + (stream / 10) as u8;
    tag[3] = b'0' + (stream % 10) as u8;
    tag
}

fn patch_u32(buf: &mut [u8], pos: usize, value: u32) {
    buf[pos..pos + 4].copy_from_slice(&value.to_le_bytes());
}

/// Build an OpenDML multi-RIFF AVI from `(stream, payload)` chunks, at most
/// `split` chunks per RIFF. Stream 0 is H.264 video, stream 1 is PCM audio.
///
/// With `with_index` the first RIFF carries a `dmlh`, one `indx` master index
/// per stream, every `movi` list ends with the `ix##` leaf indexes, and the
/// first RIFF ends with an `idx1`. Without it the file is plain multi-RIFF.
fn build_opendml_avi(
    chunks: &[(usize, Vec<u8>)],
    split: usize,
    with_index: bool,
    avih_flags_value: u32,
) -> Vec<u8> {
    assert!(split > 0);
    let video_frames = chunks.iter().filter(|(s, _)| *s == 0).count() as u32;
    let groups: Vec<&[(usize, Vec<u8>)]> = chunks.chunks(split).collect();

    // hdrl, with zeroed master index entries patched after the layout is known.
    let mut hdrl_payload = avih_flags(160, 120, video_frames, avih_flags_value);
    let mut strl = strh_video(1, 25, video_frames);
    strl.extend_from_slice(&strf_video(160, 120, b"H264"));
    hdrl_payload.extend_from_slice(&list(b"strl", &strl));
    let mut strl = strh_audio(2);
    strl.extend_from_slice(&strf_audio(1, 8000, 8, 2));
    hdrl_payload.extend_from_slice(&list(b"strl", &strl));
    hdrl_payload.extend_from_slice(&list(b"odml", &chunk(b"dmlh", &[0u8; 4])));

    // (stream, offset of the 16-byte master entry inside hdrl_payload)
    let mut master_entries = Vec::new();
    if with_index {
        for stream in 0..2usize {
            let leaves = groups
                .iter()
                .filter(|g| g.iter().any(|(s, _)| *s == stream))
                .count();
            let mut p = Vec::new();
            p.extend_from_slice(&4u16.to_le_bytes()); // wLongsPerEntry
            p.push(0); // bIndexSubType
            p.push(0); // bIndexType: AVI_INDEX_OF_INDEXES
            p.extend_from_slice(&(leaves as u32).to_le_bytes());
            p.extend_from_slice(&stream_fourcc(stream, stream == 0));
            p.extend_from_slice(&[0u8; 12]); // dwReserved[3]
            for _ in 0..leaves {
                master_entries.push((stream, 8 + hdrl_payload.len() + p.len()));
                p.extend_from_slice(&[0u8; 16]);
            }
            hdrl_payload.extend_from_slice(&chunk(b"indx", &p));
        }
    }

    let mut file = Vec::new();
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&0u32.to_le_bytes());
    file.extend_from_slice(b"AVI ");
    file.extend_from_slice(&list(b"hdrl", &hdrl_payload));

    // (stream, position of the ix## chunk header, payload size)
    let mut leaves: Vec<(usize, u64, u32)> = Vec::new();
    for (gi, group) in groups.iter().enumerate() {
        let riff_start = if gi == 0 {
            0
        } else {
            let start = file.len();
            file.extend_from_slice(b"RIFF");
            file.extend_from_slice(&0u32.to_le_bytes());
            file.extend_from_slice(b"AVIX");
            start
        };
        let movi_start = file.len();
        file.extend_from_slice(b"LIST");
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(b"movi");

        // Chunk header offsets relative to the movi fourcc, per stream.
        let mut entries: [Vec<(u32, u32)>; 2] = [Vec::new(), Vec::new()];
        let mut idx1 = Vec::new();
        for (stream, data) in group.iter() {
            let offset = (file.len() - movi_start) as u32;
            entries[*stream].push((offset, data.len() as u32));
            if gi == 0 {
                idx1.extend_from_slice(&stream_fourcc(*stream, *stream == 0));
                idx1.extend_from_slice(&0x10u32.to_le_bytes());
                idx1.extend_from_slice(&offset.to_le_bytes());
                idx1.extend_from_slice(&(data.len() as u32).to_le_bytes());
            }
            file.extend_from_slice(&stream_fourcc(*stream, *stream == 0));
            file.extend_from_slice(&(data.len() as u32).to_le_bytes());
            file.extend_from_slice(data);
            if data.len() & 1 != 0 {
                file.push(0);
            }
        }

        if with_index {
            for (stream, stream_entries) in entries.iter().enumerate() {
                if stream_entries.is_empty() {
                    continue;
                }
                let mut p = Vec::new();
                p.extend_from_slice(&2u16.to_le_bytes()); // wLongsPerEntry
                p.push(0); // bIndexSubType
                p.push(1); // bIndexType: AVI_INDEX_OF_CHUNKS
                p.extend_from_slice(&(stream_entries.len() as u32).to_le_bytes());
                p.extend_from_slice(&stream_fourcc(stream, stream == 0));
                p.extend_from_slice(&(movi_start as u64).to_le_bytes()); // qwBaseOffset
                p.extend_from_slice(&0u32.to_le_bytes()); // dwReserved_3
                for (offset, len) in stream_entries {
                    p.extend_from_slice(&(offset + 8).to_le_bytes());
                    p.extend_from_slice(&len.to_le_bytes()); // keyframe flag clear
                }
                let ix = chunk(&ix_fourcc(stream), &p);
                leaves.push((stream, file.len() as u64, (ix.len() - 8) as u32));
                file.extend_from_slice(&ix);
            }
        }

        let movi_size = (file.len() - movi_start - 8) as u32;
        patch_u32(&mut file, movi_start + 4, movi_size);

        if gi == 0 && !idx1.is_empty() {
            file.extend_from_slice(&chunk(b"idx1", &idx1));
        }

        let riff_size = (file.len() - riff_start - 8) as u32;
        patch_u32(&mut file, riff_start + 4, riff_size);
    }

    // Patch the master index entries now that the ix## positions are known.
    let mut per_stream: Vec<Vec<(u64, u32)>> = vec![Vec::new(); 2];
    for (stream, pos, size) in &leaves {
        per_stream[*stream].push((*pos, *size));
    }
    let mut next = [0usize; 2];
    for (stream, off) in master_entries {
        let (pos, size) = per_stream[stream][next[stream]];
        next[stream] += 1;
        let abs = 24 + off; // hdrl payload starts after the 12-byte RIFF header
        patch_u32(&mut file, abs, pos as u32);
        patch_u32(&mut file, abs + 4, (pos >> 32) as u32);
        patch_u32(&mut file, abs + 8, size);
        patch_u32(&mut file, abs + 12, 0); // dwDuration
    }
    file
}

/// Open `path` and drain every packet as `(stream, dts, payload)`.
fn open_and_read_full(path: &str) -> Vec<(usize, i64, Vec<u8>)> {
    let mut input = InputContext::open(path).unwrap();
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => packets.push((p.stream_index, p.dts, p.data.data().to_vec())),
            Err(Error::Eof) => break,
            Err(e) => panic!("unexpected error: {e}"),
        }
    }
    packets
}

/// Open `path` and drain every packet as `(stream, payload)`.
fn open_and_read(path: &str) -> Vec<(usize, Vec<u8>)> {
    open_and_read_full(path)
        .into_iter()
        .map(|(stream, _, payload)| (stream, payload))
        .collect()
}

/// Interleaved video/audio chunks with odd and even payload sizes.
fn opendml_chunks() -> Vec<(usize, Vec<u8>)> {
    let mut chunks = Vec::new();
    for i in 0..6u8 {
        chunks.push((0, vec![i.wrapping_mul(3); 11 + i as usize]));
        if i % 2 == 0 {
            chunks.push((1, vec![0xA0 + i; 4]));
        }
    }
    chunks.push((1, vec![0xEE; 6]));
    chunks
}

#[test]
fn opendml_multi_riff_with_index_reads_all_packets() {
    let chunks = opendml_chunks();
    let data = build_opendml_avi(&chunks, 3, true, 0);
    // Several RIFFs, only the first is 'AVI '.
    assert!(data.windows(4).any(|w| w == b"AVIX"));
    assert_eq!(&data[8..12], b"AVI ");

    let dir = TempDir::new("opendml-index");
    let path = dir.path("clip.avi");
    std::fs::write(&path, &data).unwrap();
    assert_eq!(open_and_read(&path), chunks);
}

#[test]
fn opendml_multi_riff_without_index_falls_back_to_linear_scan() {
    let chunks = opendml_chunks();
    let data = build_opendml_avi(&chunks, 3, false, 0);
    assert!(data.windows(4).any(|w| w == b"AVIX"));

    let dir = TempDir::new("opendml-linear");
    let path = dir.path("clip.avi");
    std::fs::write(&path, &data).unwrap();
    assert_eq!(open_and_read(&path), chunks);
}

#[test]
fn opendml_invalid_master_index_falls_back_to_linear_scan() {
    let chunks = opendml_chunks();
    let mut data = build_opendml_avi(&chunks, 3, true, 0);
    // Set bIndexType of the first master index to an invalid value.
    let p = data.windows(4).position(|w| w == b"indx").unwrap();
    data[p + 8 + 3] = 2;

    let dir = TempDir::new("opendml-bad-index");
    let path = dir.path("clip.avi");
    std::fs::write(&path, &data).unwrap();
    assert_eq!(open_and_read(&path), chunks);
}

#[test]
fn opendml_must_use_index_reads_by_index() {
    // Grouped layout: all video chunks first, then all audio. The index is
    // the only way to find every packet, and only the OpenDML index covers
    // the AVIX RIFFs (idx1 stops at the first RIFF end).
    let mut chunks = Vec::new();
    for i in 0..8u8 {
        chunks.push((0, vec![i; 5]));
    }
    for i in 0..8u8 {
        chunks.push((1, vec![0x40 + i; 4]));
    }
    let data = build_opendml_avi(&chunks, 4, true, 0x20 /* AVIF_MUSTUSEINDEX */);

    let dir = TempDir::new("opendml-ni");
    let path = dir.path("clip.avi");
    std::fs::write(&path, &data).unwrap();

    let packets = open_and_read_full(&path);
    // Every input packet is returned exactly once.
    let mut expected: Vec<(usize, Vec<u8>)> = chunks.clone();
    expected.sort();
    let mut got: Vec<(usize, Vec<u8>)> = packets
        .iter()
        .map(|(stream, _, payload)| (*stream, payload.clone()))
        .collect();
    got.sort();
    assert_eq!(got, expected);
    // Non-interleaved reading follows the index, i.e. per-stream DTS order.
    for stream in 0..2 {
        let dts: Vec<i64> = packets
            .iter()
            .filter(|(s, _, _)| *s == stream)
            .map(|(_, dts, _)| *dts)
            .collect();
        let mut sorted = dts.clone();
        sorted.sort();
        assert_eq!(dts, sorted, "stream {stream} packets out of order");
    }
}

mod seek_tests {
    use super::*;
    use crate::Result;
    use oxmpeg_core::error::Error;
    use oxmpeg_format::demuxer::{Demuxer, SeekFlags};
    use oxmpeg_format::io::{BufferedIo, Interrupt, IoContext};
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct MockSeekState {
        seek_pos: Option<u64>,
    }

    struct MockIoContext {
        state: Arc<Mutex<MockSeekState>>,
    }
    impl MockIoContext {
        fn new() -> Self {
            Self {
                state: Arc::default(),
            }
        }
        fn state(&self) -> Arc<Mutex<MockSeekState>> {
            Arc::clone(&self.state)
        }
    }
    impl IoContext for MockIoContext {
        fn read(&mut self, _buf: &mut [u8]) -> Result<usize> {
            Ok(0)
        }

        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Ok(0)
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            match pos {
                SeekFrom::Start(offset) => {
                    let mut s = self.state.lock().unwrap();
                    s.seek_pos = Some(offset);
                    Ok(offset)
                }
                _ => Err(Error::Other("unsupported seek".to_string())),
            }
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.state.lock().unwrap().seek_pos.unwrap_or(0))
        }

        fn size(&mut self) -> Result<u64> {
            Ok(0)
        }

        fn is_seekable(&self) -> bool {
            true
        }

        fn set_interrupt(&mut self, _: Interrupt) {}
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn test_seek_forward() {
        let mut demuxer = crate::AviDemuxer::new();
        demuxer.streams_state.push(crate::AviStreamState::new());
        {
            let ast = &mut demuxer.streams_state[0];
            ast.sample_size = 1;
            ast.index.push(crate::IndexEntry {
                pos: 1000,
                timestamp: 500,
                size: 200,
                flags: 0,
            });
        }
        demuxer.index_loaded = true;

        let mock = MockIoContext::new();
        let state = mock.state();
        let mut io = BufferedIo::new(Box::new(mock));

        demuxer.seek(&mut io, 0, 500, SeekFlags::empty()).unwrap();

        assert_eq!(demuxer.stream_index, 0);
        let ast = &mut demuxer.streams_state[0];
        assert_eq!(ast.packet_size, 200);
        assert_eq!(ast.remaining, 200);
        assert_eq!(ast.frame_offset, 500);
        assert_eq!(state.lock().unwrap().seek_pos, Some(1000));
    }

    #[test]
    fn test_seek_backward() {
        let mut demuxer = crate::AviDemuxer::new();
        demuxer.streams_state.push(crate::AviStreamState::new());
        {
            let ast = &mut demuxer.streams_state[0];
            ast.sample_size = 1;
            ast.index.push(crate::IndexEntry {
                pos: 2000,
                timestamp: 1000,
                size: 300,
                flags: 0,
            });
        }
        demuxer.index_loaded = true;

        let mock = MockIoContext::new();
        let state = mock.state();
        let mut io = BufferedIo::new(Box::new(mock));

        demuxer.seek(&mut io, 0, 1000, SeekFlags::BACKWARD).unwrap();

        assert_eq!(demuxer.stream_index, 0);
        let ast = &mut demuxer.streams_state[0];
        assert_eq!(ast.packet_size, 300);
        assert_eq!(ast.remaining, 300);
        assert_eq!(ast.frame_offset, 1000);
        assert_eq!(state.lock().unwrap().seek_pos, Some(2000));
    }

    #[test]
    fn test_seek_zero() {
        let mut demuxer = crate::AviDemuxer::new();
        demuxer.streams_state.push(crate::AviStreamState::new());
        {
            let ast = &mut demuxer.streams_state[0];
            ast.sample_size = 1;
            ast.index.push(crate::IndexEntry {
                pos: 0,
                timestamp: 0,
                size: 100,
                flags: 0,
            });
        }
        demuxer.index_loaded = true;

        let mock = MockIoContext::new();
        let state = mock.state();
        let mut io = BufferedIo::new(Box::new(mock));

        demuxer.seek(&mut io, 0, 0, SeekFlags::empty()).unwrap();

        assert_eq!(demuxer.stream_index, 0);
        let ast = &mut demuxer.streams_state[0];
        assert_eq!(ast.packet_size, 100);
        assert_eq!(ast.remaining, 100);
        assert_eq!(ast.frame_offset, 0);
        assert_eq!(state.lock().unwrap().seek_pos, Some(0));
    }
}
