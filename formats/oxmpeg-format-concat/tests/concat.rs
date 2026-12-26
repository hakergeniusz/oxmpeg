//! End-to-end tests for the concat demuxer: real WAV files are written with
//! the WAV muxer, listed in an `ffconcat` playlist, and read back through
//! [`InputContext`].

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;

// Force the format crates' inventory registrations into the test binary.
use oxmpeg_format_concat as _;
use oxmpeg_format_wav as _;

/// A unique scratch directory per test, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "oxmpeg-concat-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Write a PCM s16le WAV file with `samples` samples per channel.
fn write_wav(path: &Path, sample_rate: u32, channels: i32, samples: u32) {
    let mut params = CodecParameters::new(CodecId::PcmS16le, MediaType::Audio);
    params.sample_rate = sample_rate;
    params.channel_layout = if channels == 1 {
        ChannelLayout::mono()
    } else {
        ChannelLayout::stereo()
    };
    params.sample_format = SampleFormat::S16;
    params.block_align = channels as u32 * 2;

    let stream = Stream::new(0, params);
    let mut out = OutputContext::create(path.to_str().unwrap(), "wav", &[stream]).unwrap();
    let data: Vec<u8> = (0..samples * channels as u32 * 2)
        .map(|i| (i % 251) as u8)
        .collect();
    let mut packet = Packet::from_slice(&data);
    packet.stream_index = 0;
    out.write_packet(&packet).unwrap();
    out.finish().unwrap();
}

/// Read every packet until EOF; an error stops the loop and is returned.
fn read_all(input: &mut InputContext) -> (Vec<Packet>, Option<Error>) {
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(packet) => packets.push(packet),
            Err(Error::Eof) => return (packets, None),
            Err(e) => return (packets, Some(e)),
        }
    }
}

#[test]
fn concatenates_two_wavs_in_order() {
    let dir = TempDir::new("two-wavs");
    write_wav(&dir.join("a.wav"), 8000, 1, 800); // 0.1 s
    write_wav(&dir.join("b.wav"), 8000, 1, 800); // 0.1 s
    let list = dir.join("list.txt");
    std::fs::write(
        &list,
        "ffconcat version 1.0\n# two files\nfile 'a.wav'\nfile 'b.wav'\n",
    )
    .unwrap();

    // The version header lets plain probing select the demuxer.
    let mut input = InputContext::open(list.to_str().unwrap()).unwrap();
    assert_eq!(input.format_name(), "concat");
    assert_eq!(input.nb_streams(), 1);
    assert_eq!(input.streams[0].codec_params.codec_id, CodecId::PcmS16le);
    // Duration is the sum of both files: 0.1 s + 0.1 s.
    assert_eq!(input.duration, 200_000);

    let (packets, err) = read_all(&mut input);
    assert!(err.is_none(), "unexpected error: {err:?}");
    // 800 samples at 8 kHz mono s16 = 1600 bytes per file; the WAV demuxer
    // emits 1024-byte packets, so two packets per file.
    assert_eq!(packets.len(), 4);
    let total: usize = packets.iter().map(|p| p.data.size()).sum();
    assert_eq!(total, 3200);

    // Timestamps are shifted: the second file starts at sample 800.
    let pts: Vec<i64> = packets.iter().map(|p| p.pts).collect();
    assert_eq!(pts, vec![0, 512, 800, 1312]);
    assert!(pts.windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn explicit_duration_offsets_the_next_file() {
    let dir = TempDir::new("duration");
    write_wav(&dir.join("a.wav"), 8000, 1, 800); // 0.1 s
    write_wav(&dir.join("b.wav"), 8000, 1, 800); // 0.1 s
    let list = dir.join("list.txt");
    std::fs::write(&list, "file 'a.wav'\nduration 0.5\nfile 'b.wav'\n").unwrap();

    let mut input = InputContext::open_with_format(list.to_str().unwrap(), "concat", &[]).unwrap();
    // The script claims 0.5 s for the first file plus the real 0.1 s second.
    assert_eq!(input.duration, 600_000);

    let (packets, err) = read_all(&mut input);
    assert!(err.is_none(), "unexpected error: {err:?}");
    // b.wav starts at 0.5 s = 4000 samples, not at a.wav's 800 samples.
    let pts: Vec<i64> = packets.iter().map(|p| p.pts).collect();
    assert_eq!(pts, vec![0, 512, 4000, 4512]);
}

#[test]
fn inpoint_and_outpoint_trim_a_file() {
    let dir = TempDir::new("trim");
    write_wav(&dir.join("a.wav"), 48_000, 1, 48_000); // 1 s
    let list = dir.join("list.txt");
    std::fs::write(&list, "file 'a.wav'\ninpoint 0.25\noutpoint 0.5\n").unwrap();

    let mut input = InputContext::open_with_format(list.to_str().unwrap(), "concat", &[]).unwrap();
    assert_eq!(input.duration, 250_000);

    let (packets, err) = read_all(&mut input);
    assert!(err.is_none(), "unexpected error: {err:?}");
    assert!(!packets.is_empty());

    // First kept packet is placed at the output origin: the inpoint seek and
    // the start_time - file_inpoint shift cancel out.
    assert_eq!(packets[0].pts, 0);
    // Packets are 4096 samples at 48 kHz mono s16. The seek lands exactly on
    // the inpoint (12000 samples), and the packet starting at 24288 samples
    // (>= outpoint 24000) ends the file, so exactly three packets survive.
    let samples: i64 = packets.iter().map(|p| p.duration).sum();
    assert_eq!(samples, 3 * 4096);
    let pts: Vec<i64> = packets.iter().map(|p| p.pts).collect();
    assert_eq!(pts, vec![0, 4096, 8192]);
}

#[test]
fn mismatched_codec_parameters_fail_cleanly() {
    let dir = TempDir::new("mismatch");
    write_wav(&dir.join("a.wav"), 8000, 1, 800);
    write_wav(&dir.join("b.wav"), 44_100, 1, 4410);
    let list = dir.join("list.txt");
    std::fs::write(&list, "file 'a.wav'\nfile 'b.wav'\n").unwrap();

    let mut input = InputContext::open_with_format(list.to_str().unwrap(), "concat", &[]).unwrap();
    let (packets, err) = read_all(&mut input);
    let err = err.expect("a mismatched playlist must fail");
    assert!(!packets.is_empty(), "the first file still plays");
    assert_eq!(err.root_cause(), &Error::InvalidData);
    let message = err.to_string();
    assert!(message.contains("does not match"), "{message}");
    assert!(message.contains("b.wav"), "{message}");
}

#[test]
fn missing_file_names_the_path() {
    let dir = TempDir::new("missing");
    let list = dir.join("list.txt");
    std::fs::write(&list, "file 'nope.wav'\n").unwrap();

    let err = InputContext::open_with_format(list.to_str().unwrap(), "concat", &[])
        .err()
        .expect("a missing file must fail");
    assert!(err.to_string().contains("nope.wav"), "{err}");
}

#[test]
fn safe_mode_rejects_absolute_paths_unless_disabled() {
    let dir = TempDir::new("safe");
    write_wav(&dir.join("a.wav"), 8000, 1, 800);
    let list = dir.join("list.txt");
    std::fs::write(&list, format!("file '{}'\n", dir.join("a.wav").display())).unwrap();

    // FFmpeg's default safe=1 rejects names outside plain path components.
    let err = InputContext::open_with_format(list.to_str().unwrap(), "concat", &[])
        .err()
        .expect("safe mode must reject an absolute path");
    assert!(err.to_string().contains("unsafe file name"), "{err}");

    let mut input =
        InputContext::open_with_format(list.to_str().unwrap(), "concat", &[("safe", "0")]).unwrap();
    assert_eq!(input.nb_streams(), 1);
    let (packets, err) = read_all(&mut input);
    assert!(err.is_none(), "unexpected error: {err:?}");
    assert_eq!(packets.iter().map(|p| p.data.size()).sum::<usize>(), 1600);
}
