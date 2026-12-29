//! Round-trip tests for the WAV and Wave64 muxers, including RF64 output.

use std::io::SeekFrom;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::{Channel, ChannelLayout};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{DemuxerHeader, Stream};
use oxmpeg_format::io::{BufferedIo, FileIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format::registry::{DemuxerFactory, find_muxer_by_name, guess_muxer_by_extension};

use crate::demux::{
    W64_GUID_DATA, W64_GUID_FACT, W64_GUID_FMT, W64_GUID_RIFF, W64_GUID_WAVE, WavDemuxerFactory,
};
use crate::w64::W64Muxer;
use crate::{BEXT_RAW_KEY, DISP_KEY, INST_KEY, Rf64Mode, WavMuxer, encode_hex};

/// In-memory IoContext shared with the test so written bytes can be read
/// back by a second context.
struct MemoryIo {
    shared: Arc<Mutex<Vec<u8>>>,
    pos: usize,
}

impl MemoryIo {
    fn new(shared: Arc<Mutex<Vec<u8>>>) -> Self {
        Self { shared, pos: 0 }
    }
}

impl IoContext for MemoryIo {
    fn read(&mut self, buf: &mut [u8]) -> oxmpeg_core::error::Result<usize> {
        let shared = self.shared.lock().unwrap();
        let remaining = shared.len().saturating_sub(self.pos);
        let n = buf.len().min(remaining);
        buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn write(&mut self, buf: &[u8]) -> oxmpeg_core::error::Result<usize> {
        let mut shared = self.shared.lock().unwrap();
        let end = self.pos + buf.len();
        if end > shared.len() {
            shared.resize(end, 0);
        }
        shared[self.pos..end].copy_from_slice(buf);
        self.pos = end;
        Ok(buf.len())
    }

    fn seek(&mut self, pos: SeekFrom) -> oxmpeg_core::error::Result<u64> {
        let shared = self.shared.lock().unwrap();
        let new_pos = match pos {
            SeekFrom::Start(p) => p as i64,
            SeekFrom::End(off) => shared.len() as i64 + off,
            SeekFrom::Current(off) => self.pos as i64 + off,
        };
        self.pos = new_pos.max(0) as usize;
        Ok(self.pos as u64)
    }

    fn tell(&mut self) -> oxmpeg_core::error::Result<u64> {
        Ok(self.pos as u64)
    }

    fn size(&mut self) -> oxmpeg_core::error::Result<u64> {
        Ok(self.shared.lock().unwrap().len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }
}

fn temp_path(name: &str) -> PathBuf {
    temp_path_ext(name, "wav")
}

fn temp_path_ext(name: &str, ext: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "oxmpeg_wav_mux_{name}_{}_{}.{ext}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

fn test_params() -> CodecParameters {
    let mut params = CodecParameters::new(CodecId::PcmS16le, MediaType::Audio);
    params.sample_rate = 48000;
    params.sample_format = SampleFormat::S16;
    params.channel_layout = ChannelLayout::stereo();
    params.bits_per_coded_sample = 16;
    params.block_align = 4;
    params
}

/// Same stream layout, but big-endian samples: the muxer must pick RIFX.
fn test_params_be() -> CodecParameters {
    let mut params = test_params();
    params.codec_id = CodecId::PcmS16be;
    // Big-endian PCM is outside riffenc.c's bytespersec PCM list, so the
    // header takes bit_rate / 8 (48000 * 4 bytes * 8 = 1536000).
    params.bit_rate = 1_536_000;
    params
}

/// 8192 bytes of stereo s16le: 2048 samples.
fn test_pcm() -> Vec<u8> {
    (0..8192u32).map(|i| (i % 253) as u8).collect()
}

fn mux_to_file<M: Muxer>(muxer: &mut M, path: &Path, pcm: &[u8]) {
    mux_to_file_params(muxer, path, test_params(), pcm);
}

fn mux_to_file_params<M: Muxer>(muxer: &mut M, path: &Path, params: CodecParameters, pcm: &[u8]) {
    let stream = Stream::new(0, params);
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    muxer.write_header(&mut io, &[stream]).unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(pcm);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
}

fn demux_file(path: &Path) -> (DemuxerHeader, Vec<u8>) {
    let mut io = BufferedIo::new(Box::new(FileIo::open(path.to_str().unwrap()).unwrap()));
    let mut demuxer = WavDemuxerFactory.create().unwrap();
    let header = demuxer.read_header(&mut io).unwrap();
    let mut pcm = Vec::new();
    while let Ok(p) = demuxer.read_packet(&mut io) {
        pcm.extend_from_slice(p.data.data());
    }
    (header, pcm)
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

/// A RIFF chunk: fourcc, 32-bit size, payload, word padding.
fn riff_chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(id);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if !payload.len().is_multiple_of(2) {
        out.push(0);
    }
    out
}

/// Wrap already-serialized chunks in a RIFF/WAVE header.
fn wav_file(chunks: &[Vec<u8>]) -> Vec<u8> {
    let body: Vec<u8> = chunks.concat();
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(4 + body.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&body);
    out
}

fn pcm_fmt_payload() -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
    fmt.extend_from_slice(&2u16.to_le_bytes()); // channels
    fmt.extend_from_slice(&48000u32.to_le_bytes());
    fmt.extend_from_slice(&192000u32.to_le_bytes());
    fmt.extend_from_slice(&4u16.to_le_bytes()); // block align
    fmt.extend_from_slice(&16u16.to_le_bytes()); // bits
    fmt
}

/// Find a chunk in a WAV file, returning the offset of its id and its payload.
fn find_chunk_payload<'a>(bytes: &'a [u8], id: &[u8; 4]) -> Option<(usize, &'a [u8])> {
    let mut pos = 12; // skip RIFF size + WAVE
    while pos + 8 <= bytes.len() {
        let size = u32_at(bytes, pos + 4) as usize;
        let payload = bytes.get(pos + 8..pos + 8 + size)?;
        if &bytes[pos..pos + 4] == id {
            return Some((pos, payload));
        }
        pos += 8 + size + (size & 1);
    }
    None
}

#[test]
fn default_output_is_plain_riff() {
    let path = temp_path("riff");
    let pcm = test_pcm();
    mux_to_file(&mut WavMuxer::new(), &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(&bytes[36..40], b"data");
    assert_eq!(u32_at(&bytes, 4) as u64, bytes.len() as u64 - 8);
    assert_eq!(u32_at(&bytes, 40) as usize, pcm.len());
    // No RF64 machinery in the default output.
    assert!(!bytes[..44].windows(4).any(|w| w == b"JUNK"));

    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].codec_params.sample_rate, 48000);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rf64_always_writes_ds64() {
    let path = temp_path("rf64-always");
    let pcm = test_pcm();
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "always").unwrap();
    assert_eq!(muxer.rf64, Rf64Mode::Always);
    assert_eq!(
        muxer.options(),
        [("rf64".to_string(), "always".to_string())]
    );
    mux_to_file(&mut muxer, &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RF64");
    assert_eq!(u32_at(&bytes, 4), u32::MAX);
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"ds64");
    assert_eq!(u32_at(&bytes, 16), 28);
    assert_eq!(u64_at(&bytes, 20), bytes.len() as u64 - 8); // riff size
    assert_eq!(u64_at(&bytes, 28), pcm.len() as u64); // data size
    assert_eq!(u64_at(&bytes, 36), pcm.len() as u64 / 4); // sample count
    assert_eq!(u32_at(&bytes, 44), 0); // table entries
    assert_eq!(&bytes[48..52], b"fmt ");
    assert_eq!(&bytes[72..76], b"data");
    assert_eq!(u32_at(&bytes, 76), u32::MAX);

    let (_, demuxed) = demux_file(&path);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rf64_auto_small_file_stays_riff() {
    let path = temp_path("rf64-auto-small");
    let pcm = test_pcm();
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "auto").unwrap();
    mux_to_file(&mut muxer, &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    // The reserved ds64 slot stays a JUNK chunk.
    assert_eq!(&bytes[36..40], b"JUNK");
    assert_eq!(u32_at(&bytes, 40), 28);
    assert!(bytes[44..72].iter().all(|&b| b == 0));
    assert_eq!(&bytes[72..76], b"data");
    assert_eq!(u32_at(&bytes, 4) as u64, bytes.len() as u64 - 8);
    assert_eq!(u32_at(&bytes, 76) as usize, pcm.len());

    let (_, demuxed) = demux_file(&path);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rf64_auto_converts_large_file() {
    // Fake a > 4 GiB data size: the conversion only depends on the
    // accumulated size and actually writing 4 GiB in a unit test is not an
    // option. The header rewrite itself is the RF64 always-mode layout.
    let path = temp_path("rf64-auto-large");
    let pcm = test_pcm();
    let stream = Stream::new(0, test_params());
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "auto").unwrap();
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    muxer.write_header(&mut io, &[stream]).unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(&pcm);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.data_size = u64::from(u32::MAX) + 1;
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    drop(io);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RF64");
    assert_eq!(u32_at(&bytes, 4), u32::MAX);
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"ds64");
    assert_eq!(u32_at(&bytes, 16), 28);
    assert_eq!(u64_at(&bytes, 20), bytes.len() as u64 - 8); // riff size
    assert_eq!(u64_at(&bytes, 28), u64::from(u32::MAX) + 1); // data size
    assert_eq!(u64_at(&bytes, 36), (u64::from(u32::MAX) + 1) / 4); // sample count
    assert_eq!(u32_at(&bytes, 44), 0); // table entries
    assert_eq!(&bytes[48..52], b"fmt ");
    assert_eq!(&bytes[72..76], b"data");
    assert_eq!(u32_at(&bytes, 76), u32::MAX);
    assert_eq!(&bytes[80..80 + pcm.len()], &pcm[..]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rf64_option_rejects_unknown_value() {
    let mut muxer = WavMuxer::new();
    assert!(muxer.set_option("rf64", "sometimes").is_err());
    assert_eq!(muxer.rf64, Rf64Mode::Never);
    assert!(muxer.options().is_empty());
    // Unknown keys are ignored like the default Muxer::set_option().
    assert!(muxer.set_option("write_bext", "1").is_ok());
}

#[test]
fn rf64_never_writes_plain_riff() {
    let path = temp_path("rf64-never");
    let pcm = test_pcm();
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "never").unwrap();
    mux_to_file(&mut muxer, &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(u32_at(&bytes, 4) as u64, bytes.len() as u64 - 8);
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(&bytes[36..40], b"data");
    assert_eq!(u32_at(&bytes, 40) as usize, pcm.len());
    assert!(!bytes[..44].windows(4).any(|w| w == b"JUNK"));

    let (_, demuxed) = demux_file(&path);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

/// alaw/mulaw go through the same RF64 path: the ds64 sampleCount is the
/// number of frames (data size / block align), like FFmpeg's fact count.
#[test]
fn rf64_always_alaw_mulaw_round_trip() {
    for (codec_id, layout, block_align) in [
        (CodecId::PcmAlaw, ChannelLayout::stereo(), 2u32),
        (CodecId::PcmMulaw, ChannelLayout::mono(), 1u32),
    ] {
        let path = temp_path(&format!("rf64-{codec_id:?}"));
        let mut params = CodecParameters::new(codec_id, MediaType::Audio);
        params.sample_rate = 8000;
        params.channel_layout = layout;
        params.bits_per_coded_sample = 8;
        params.block_align = block_align;
        let pcm: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();

        let mut muxer = WavMuxer::new();
        muxer.set_option("rf64", "always").unwrap();
        let stream = Stream::new(0, params);
        let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
        muxer.write_header(&mut io, &[stream]).unwrap();
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&pcm);
        muxer.write_packet(&mut io, &pkt).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        drop(io);

        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..4], b"RF64");
        assert_eq!(&bytes[12..16], b"ds64");
        assert_eq!(u64_at(&bytes, 28), pcm.len() as u64);
        assert_eq!(
            u64_at(&bytes, 36),
            pcm.len() as u64 / u64::from(block_align)
        );

        let (header, demuxed) = demux_file(&path);
        assert_eq!(header.streams[0].codec_params.codec_id, codec_id);
        assert_eq!(demuxed, pcm);
        let _ = std::fs::remove_file(&path);
    }
}

/// A file that reports itself as a pipe: the trailer cannot seek back, so
/// the size placeholders stay as written in the header, exactly like
/// FFmpeg writing WAV to stdout (-1 for both sizes).
struct NonSeekableIo(FileIo);

impl IoContext for NonSeekableIo {
    fn read(&mut self, buf: &mut [u8]) -> oxmpeg_core::error::Result<usize> {
        IoContext::read(&mut self.0, buf)
    }
    fn write(&mut self, buf: &[u8]) -> oxmpeg_core::error::Result<usize> {
        IoContext::write(&mut self.0, buf)
    }
    fn seek(&mut self, pos: std::io::SeekFrom) -> oxmpeg_core::error::Result<u64> {
        IoContext::seek(&mut self.0, pos)
    }
    fn tell(&mut self) -> oxmpeg_core::error::Result<u64> {
        IoContext::tell(&mut self.0)
    }
    fn size(&mut self) -> oxmpeg_core::error::Result<u64> {
        IoContext::size(&mut self.0)
    }
    fn is_seekable(&self) -> bool {
        false
    }
}

#[test]
fn non_seekable_output_keeps_ffmpeg_placeholders() {
    let path = temp_path("non-seekable");
    let pcm = test_pcm();
    let mut muxer = WavMuxer::new();
    // Auto mode cannot patch a pipe, so it is demoted to never (wav_init()).
    muxer.set_option("rf64", "auto").unwrap();
    let io = FileIo::create(path.to_str().unwrap()).unwrap();
    let mut io = BufferedIo::new(Box::new(NonSeekableIo(io)));
    muxer
        .write_header(&mut io, &[Stream::new(0, test_params())])
        .unwrap();
    assert_eq!(muxer.rf64, Rf64Mode::Never);
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(&pcm);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    drop(io);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(u32_at(&bytes, 4), u32::MAX); // unpatched RIFF size
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(&bytes[36..40], b"data");
    assert_eq!(u32_at(&bytes, 40), u32::MAX); // unpatched data size
    assert_eq!(&bytes[44..], &pcm[..]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn non_seekable_with_ixml_appended_after_data() {
    let pcm = test_pcm();
    let path = temp_path("non-seekable-ixml");
    let mut muxer = WavMuxer::new();
    // Set iXML metadata so the non-seekable trailer path appends it after data.
    muxer.set_metadata("iXML", TEST_IXML).unwrap();
    let io = FileIo::create(path.to_str().unwrap()).unwrap();
    let mut io = BufferedIo::new(Box::new(NonSeekableIo(io)));
    muxer
        .write_header(&mut io, &[Stream::new(0, test_params())])
        .unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(&pcm);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    drop(io);

    let bytes = std::fs::read(&path).unwrap();
    // Genuine non-seekable output: the size placeholders stay unpatched and the
    // iXML chunk is appended after the audio payload.
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(u32_at(&bytes, 4), u32::MAX); // unpatched RIFF size
    assert_eq!(u32_at(&bytes, 40), u32::MAX); // unpatched data size
    let data_pos = bytes.windows(4).position(|w| w == b"data").unwrap();
    let ixml_pos = bytes.windows(4).position(|w| w == b"iXML").unwrap();
    assert!(
        ixml_pos > data_pos,
        "iXML should be after data in non-seekable output"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn non_seekable_rf64_always_keeps_zero_ds64() {
    let path = temp_path("non-seekable-always");
    let pcm = test_pcm();
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "always").unwrap();
    let io = FileIo::create(path.to_str().unwrap()).unwrap();
    let mut io = BufferedIo::new(Box::new(NonSeekableIo(io)));
    muxer
        .write_header(&mut io, &[Stream::new(0, test_params())])
        .unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(&pcm);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    drop(io);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RF64");
    assert_eq!(u32_at(&bytes, 4), u32::MAX);
    assert_eq!(&bytes[12..16], b"ds64");
    assert_eq!(u32_at(&bytes, 16), 28);
    // The ds64 sizes cannot be patched on a pipe and stay zero.
    assert_eq!(u64_at(&bytes, 20), 0);
    assert_eq!(u64_at(&bytes, 28), 0);
    assert_eq!(u64_at(&bytes, 36), 0);
    assert_eq!(u32_at(&bytes, 44), 0);
    assert_eq!(&bytes[48..52], b"fmt ");
    assert_eq!(&bytes[72..76], b"data");
    assert_eq!(u32_at(&bytes, 76), u32::MAX);
    assert_eq!(&bytes[80..], &pcm[..]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn bw64_magic_variant_round_trips() {
    // BW64 is the EBU 3306 successor of RF64: same ds64 layout, new magic.
    let path = temp_path("bw64-alias");
    let pcm = test_pcm();
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "always").unwrap();
    mux_to_file(&mut muxer, &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    // The RF64 output with the BW64 magic: the data chunk size field stays
    // 0xFFFFFFFF, so the demuxer keeps scanning past data like FFmpeg.
    let mut rf64_alias = bytes.clone();
    rf64_alias[0..4].copy_from_slice(b"BW64");
    std::fs::write(&path, &rf64_alias).unwrap();
    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].duration, 2048);
    assert_eq!(demuxed, pcm);

    // The usual BW64 layout: the data chunk size field is 0 and the real
    // size lives only in ds64 (wav_read_header() stops at data in that case).
    let mut bw64_zero = bytes;
    bw64_zero[0..4].copy_from_slice(b"BW64");
    bw64_zero[76..80].copy_from_slice(&0u32.to_le_bytes());
    std::fs::write(&path, &bw64_zero).unwrap();
    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].duration, 2048);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rf64_always_is_readable_by_ffprobe() {
    let Some(ffprobe) = find_program("ffprobe") else {
        eprintln!("skipping: ffprobe not found");
        return;
    };
    let path = temp_path("rf64-ffprobe");
    let pcm = test_pcm();
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "always").unwrap();
    mux_to_file(&mut muxer, &path, &pcm);

    let output = std::process::Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,duration",
            "-of",
            "default=nw=1",
            path.to_str().unwrap(),
        ])
        .output()
        .expect("run ffprobe");
    assert!(
        output.status.success(),
        "ffprobe rejected the RF64 file: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("codec_name=pcm_s16le"), "{stdout}");
    assert!(stdout.contains("sample_rate=48000"), "{stdout}");
    assert!(stdout.contains("channels=2"), "{stdout}");
    let duration: f64 = stdout
        .lines()
        .find_map(|l| l.strip_prefix("duration="))
        .expect("ffprobe duration")
        .parse()
        .unwrap();
    // 8192 bytes / 4 bytes per frame = 2048 frames at 48 kHz.
    assert!((duration - 2048.0 / 48000.0).abs() < 0.001, "{stdout}");
    let _ = std::fs::remove_file(&path);
}

/// The whole file for each rf64 mode is byte-identical to FFmpeg's output.
#[test]
fn rf64_modes_match_ffmpeg() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("skipping: ffmpeg not found");
        return;
    };
    let pcm = test_pcm();
    // The plain WAV source is already byte-identical to FFmpeg's.
    let src = temp_path("rf64-src");
    mux_to_file(&mut WavMuxer::new(), &src, &pcm);

    for mode in ["always", "auto", "never"] {
        let ours = temp_path(&format!("rf64-ours-{mode}"));
        let mut muxer = WavMuxer::new();
        muxer.set_option("rf64", mode).unwrap();
        mux_to_file(&mut muxer, &ours, &pcm);

        let theirs = temp_path(&format!("rf64-ff-{mode}"));
        let status = std::process::Command::new(&ffmpeg)
            .args([
                "-v",
                "error",
                "-y",
                "-i",
                src.to_str().unwrap(),
                "-c",
                "copy",
                "-fflags",
                "+bitexact",
                "-rf64",
                mode,
                theirs.to_str().unwrap(),
            ])
            .status()
            .expect("run ffmpeg");
        assert!(status.success(), "ffmpeg failed for rf64={mode}");

        let a = std::fs::read(&ours).unwrap();
        let b = std::fs::read(&theirs).unwrap();
        assert_eq!(a.len(), b.len(), "rf64={mode}: file size differs");
        assert_eq!(a, b, "rf64={mode}: output differs from ffmpeg");

        let _ = std::fs::remove_file(&ours);
        let _ = std::fs::remove_file(&theirs);
    }
    let _ = std::fs::remove_file(&src);
}

// --- RIFX (big-endian RIFF) ------------------------------------------------

fn u16_at_be(bytes: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

fn u32_at_be(bytes: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

#[test]
fn rifx_header_layout_and_round_trip() {
    let path = temp_path("rifx");
    let pcm = test_pcm();
    mux_to_file_params(&mut WavMuxer::new(), &path, test_params_be(), &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFX");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"fmt ");
    // Every integer in the header is big-endian, including the sizes.
    assert_eq!(u32_at_be(&bytes, 4) as u64, bytes.len() as u64 - 8);
    assert_eq!(u32_at_be(&bytes, 16), 16); // fmt chunk size
    assert_eq!(u16_at_be(&bytes, 20), 1); // WAVE_FORMAT_PCM
    assert_eq!(u16_at_be(&bytes, 22), 2); // channels
    assert_eq!(u32_at_be(&bytes, 24), 48000); // sample rate
    assert_eq!(u32_at_be(&bytes, 28), 192000); // byte rate
    assert_eq!(u16_at_be(&bytes, 32), 4); // block align
    assert_eq!(u16_at_be(&bytes, 34), 16); // bits per sample
    assert_eq!(&bytes[36..40], b"data");
    assert_eq!(u32_at_be(&bytes, 40) as usize, pcm.len());

    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::PcmS16be);
    assert_eq!(demuxed, pcm);

    // The RIFX file must be accepted by FFmpeg and decode as big-endian PCM.
    // The decoder is forced because newer FFmpeg no longer maps RIFX streams
    // to pcm_s16be (FFmpeg 6.1 does); the flag is a no-op on older releases.
    if let Some(ffmpeg) = find_program("ffmpeg") {
        let output = std::process::Command::new(ffmpeg)
            .args([
                "-v",
                "error",
                "-c:a",
                "pcm_s16be",
                "-i",
                path.to_str().unwrap(),
                "-f",
                "s16le",
                "-",
            ])
            .output()
            .expect("run ffmpeg");
        assert!(
            output.status.success(),
            "ffmpeg rejected the RIFX file: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut expected = pcm.clone();
        for pair in expected.chunks_exact_mut(2) {
            pair.swap(0, 1);
        }
        assert_eq!(output.stdout, expected, "ffmpeg decode of RIFX differs");
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn rifx_rejects_rf64_option() {
    // RIFX has no ds64 64-bit size extension; combining them is an error.
    let path = temp_path("rifx-rf64");
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "always").unwrap();
    let stream = Stream::new(0, test_params_be());
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    assert!(muxer.write_header(&mut io, &[stream]).is_err());
    let _ = std::fs::remove_file(&path);
}

/// Find a chunk in a RIFX file (big-endian chunk sizes), returning the
/// payload offset and size.
fn find_chunk_be(bytes: &[u8], id: &[u8; 4]) -> Option<(usize, usize)> {
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let size = u32_at_be(bytes, pos + 4) as usize;
        if &bytes[pos..pos + 4] == id {
            return Some((pos + 8, size));
        }
        pos = pos.checked_add(8 + size + (size & 1))?;
    }
    None
}

/// The fact chunk is big-endian in RIFX, size field included: a little-endian
/// size makes the demuxer skip past the data chunk and reject the file.
#[test]
fn rifx_float_fact_round_trips_through_demuxer() {
    let path = temp_path("rifx-f32be-fact");
    let data = test_pcm();
    let params = non_pcm_params(CodecId::PcmF32be, 48000, ChannelLayout::stereo(), 32);
    mux_params_to_file(&mut WavMuxer::new(), &path, params, &data);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFX");
    let (fact_ofs, fact_size) = find_chunk_be(&bytes, b"fact").expect("fact chunk");
    assert_eq!(fact_size, 4, "fact size field is big-endian");
    // 8192 bytes / 8-byte stereo f32 frames.
    assert_eq!(
        u32_at_be(&bytes, fact_ofs),
        1024,
        "fact count is big-endian"
    );

    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::PcmF32be);
    assert_eq!(header.streams[0].duration, 1024);
    assert_eq!(demuxed, data);
    let _ = std::fs::remove_file(&path);
}

/// riffenc.c gates the layout clause of `waveformatextensible` on
/// AV_CHANNEL_ORDER_NATIVE: an unspecified layout keeps WAVEFORMATEX.
#[test]
fn waveformatextensible_only_for_native_layouts() {
    for (layout, expected_fmt_size) in [
        (ChannelLayout::unspec(2), 18),
        (ChannelLayout::surround_5_1(), 40),
    ] {
        let path = temp_path("wfx-condition");
        let params = non_pcm_params(CodecId::PcmAlaw, 48000, layout, 8);
        mux_params_to_file(&mut WavMuxer::new(), &path, params, &[0u8; 64]);
        let bytes = std::fs::read(&path).unwrap();
        let (_, fmt_size) = find_chunk(&bytes, b"fmt ").unwrap();
        assert_eq!(fmt_size, expected_fmt_size);
        let _ = std::fs::remove_file(&path);
    }
}

/// High AVChannel positions (>= 32) must not overflow the mask shift; the
/// 64-bit mask puts them past 0x40000, so the written dwChannelMask is 0.
#[test]
fn channel_mask_shift_past_32_is_guarded() {
    let layout = ChannelLayout {
        order: oxmpeg_core::channel_layout::ChannelOrder::Native,
        nb_channels: 1,
        channels: vec![Channel::BottomFrontCenter], // AVChannel 38
    };
    assert_eq!(crate::layout_channel_mask(&layout) as u64, 1u64 << 38);

    let params = non_pcm_params(CodecId::PcmAlaw, 48000, layout, 8);
    let fmt = crate::build_wav_fmt(&params, 0x0006, 8, false);
    let payload = fmt.payload();
    // WAVEFORMATEXTENSIBLE: mask at offset 20 of the payload is zeroed.
    assert_eq!(payload.len(), 40);
    assert_eq!(
        u32::from_le_bytes(payload[20..24].try_into().unwrap()),
        0,
        "mask above 0x40000 is written as 0"
    );
}

/// riffenc.c's `bytespersec` switch: alaw/mulaw take `bit_rate / 8`, while
/// the PCM codecs in its list keep `sample_rate * blkalign` even when the
/// bit rate field is bogus.
#[test]
fn byte_rate_uses_bit_rate_for_non_pcm_codecs() {
    let mut alaw = non_pcm_params(CodecId::PcmAlaw, 8000, ChannelLayout::mono(), 8);
    alaw.bit_rate = 64_000;
    assert_eq!(
        crate::build_wav_fmt(&alaw, 0x0006, 8, false).byte_rate,
        8_000
    );

    // The C trusts the field even when it disagrees with the sample layout.
    alaw.bit_rate = 123_456;
    assert_eq!(
        crate::build_wav_fmt(&alaw, 0x0006, 8, false).byte_rate,
        15_432
    );

    let mut pcm = test_params();
    pcm.bit_rate = 1; // ignored: pcm_s16le is in the C's PCM list
    assert_eq!(
        crate::build_wav_fmt(&pcm, 0x0001, 16, false).byte_rate,
        192_000
    );
}

/// A sample rate above 48 kHz alone forces WAVEFORMATEXTENSIBLE.
#[test]
fn high_sample_rate_forces_waveformatextensible() {
    let params = non_pcm_params(CodecId::PcmAlaw, 96000, ChannelLayout::mono(), 8);
    let payload = crate::build_wav_fmt(&params, 0x0006, 8, false).payload();
    assert_eq!(payload.len(), 40);
    assert_eq!(
        u16::from_le_bytes(payload[0..2].try_into().unwrap()),
        0xFFFE
    );
}

#[test]
fn rifx_stays_waveformatex_for_multichannel_and_deep_pcm() {
    // RIFX keeps WAVEFORMATEX even for streams that are
    // WAVEFORMATEXTENSIBLE in RIFF. parse_waveformatex() reads the SubFormat
    // GUID's first two bytes big-endian for RIFX, so a standard little-endian
    // GUID comes back as codec tag 0x0100 and CodecId::None.
    let cases = [
        (CodecId::PcmS24be, 24, ChannelLayout::stereo(), 48000),
        (CodecId::PcmS16be, 16, ChannelLayout::surround_5_1(), 48000),
        (CodecId::PcmS16be, 16, ChannelLayout::stereo(), 96000),
    ];
    for (codec_id, bits, layout, sample_rate) in cases {
        let block_align = layout.nb_channels as usize * bits as usize / 8;
        let pcm: Vec<u8> = (0..block_align * 8).map(|i| (i % 251) as u8).collect();
        let mut params = CodecParameters::new(codec_id, MediaType::Audio);
        params.sample_rate = sample_rate;
        params.block_align = block_align as u32;
        params.channel_layout = layout.clone();
        params.bits_per_coded_sample = bits;

        let path = temp_path("rifx-ext");
        mux_to_file_params(&mut WavMuxer::new(), &path, params, &pcm);
        let bytes = std::fs::read(&path).unwrap();
        let (header, demuxed) = demux_file(&path);
        let _ = std::fs::remove_file(&path);

        let case = format!("{codec_id:?} {bits}-bit {sample_rate} Hz");
        assert_eq!(&bytes[0..4], b"RIFX", "{case}");
        // 16 bytes of WAVEFORMATEX, not the 40-byte WAVEFORMATEXTENSIBLE.
        assert_eq!(u32_at_be(&bytes, 16), 16, "{case}");
        assert_eq!(u16_at_be(&bytes, 20), 1, "{case}: WAVE_FORMAT_PCM");
        let demuxed_params = &header.streams[0].codec_params;
        assert_eq!(demuxed_params.codec_id, codec_id, "{case}");
        assert_eq!(demuxed_params.channel_layout, layout, "{case}");
        assert_eq!(demuxed, pcm, "{case}: pcm round trip");
    }
}

#[test]
fn w64_rejects_big_endian_codec() {
    // Wave64 stays little-endian, like FFmpeg's w64 muxer.
    let path = temp_path_ext("w64-be", "w64");
    let stream = Stream::new(0, test_params_be());
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    assert!(W64Muxer::new().write_header(&mut io, &[stream]).is_err());
    let _ = std::fs::remove_file(&path);
}

// --- Non-PCM WAVEFORMATEX / fact chunk -------------------------------------

/// Codec parameters for a non-PCM stream, with the block align derived from
/// the channel count and bit depth like FFmpeg's encoder sets it.
fn non_pcm_params(
    codec_id: CodecId,
    sample_rate: u32,
    layout: ChannelLayout,
    bits: u32,
) -> CodecParameters {
    let mut params = CodecParameters::new(codec_id, MediaType::Audio);
    params.sample_rate = sample_rate;
    params.channel_layout = layout;
    params.bits_per_coded_sample = bits;
    params.block_align = (params.channel_layout.nb_channels as u32) * (bits / 8);
    // Consistent bit rate: alaw/mulaw/f32be take bit_rate / 8 for the
    // header's byte rate, which then equals sample_rate * block_align.
    params.bit_rate =
        i64::from(sample_rate) * i64::from(params.channel_layout.nb_channels) * i64::from(bits);
    params
}

fn mux_params_to_file<M: Muxer>(muxer: &mut M, path: &Path, params: CodecParameters, data: &[u8]) {
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    muxer
        .write_header(&mut io, &[Stream::new(0, params)])
        .unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(data);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
}

/// Find a RIFF chunk by id and return (payload offset, payload size).
fn find_chunk(bytes: &[u8], id: &[u8; 4]) -> Option<(usize, usize)> {
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let size = u32_at(bytes, pos + 4) as usize;
        if &bytes[pos..pos + 4] == id {
            return Some((pos + 8, size));
        }
        pos += 8 + size + (size & 1);
    }
    None
}

/// alaw/mulaw/f32 get FFmpeg's WAVEFORMATEX fmt (cbSize = 0) and a fact chunk
/// whose count is the number of frames, patched by the trailer.
#[test]
fn non_pcm_fmt_has_cb_size_and_fact_chunk() {
    let cases = [
        (CodecId::PcmAlaw, 8000, ChannelLayout::mono(), 8),
        (CodecId::PcmMulaw, 8000, ChannelLayout::stereo(), 8),
        (CodecId::PcmF32le, 48000, ChannelLayout::stereo(), 32),
    ];
    for (codec_id, sample_rate, layout, bits) in cases {
        let path = temp_path(&format!("nonpcm-{codec_id:?}"));
        let params = non_pcm_params(codec_id, sample_rate, layout, bits);
        let block_align = params.block_align as usize;
        let data: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        mux_params_to_file(&mut WavMuxer::new(), &path, params, &data);

        let bytes = std::fs::read(&path).unwrap();
        let (fmt_ofs, fmt_size) = find_chunk(&bytes, b"fmt ").unwrap();
        assert_eq!(fmt_size, 18, "{codec_id:?}: WAVEFORMATEX fmt size");
        // cbSize sits right after the 16 WAVEFORMAT bytes; no extension here.
        let cb_size = u16::from_le_bytes(bytes[fmt_ofs + 16..fmt_ofs + 18].try_into().unwrap());
        assert_eq!(cb_size, 0, "{codec_id:?}: cbSize");

        let (fact_ofs, fact_size) = find_chunk(&bytes, b"fact").unwrap();
        assert_eq!(fact_size, 4, "{codec_id:?}: fact size");
        assert_eq!(
            u32_at(&bytes, fact_ofs) as usize,
            data.len() / block_align,
            "{codec_id:?}: fact sample count"
        );

        let (data_ofs, data_size) = find_chunk(&bytes, b"data").unwrap();
        assert!(fact_ofs < data_ofs, "{codec_id:?}: fact precedes data");
        assert_eq!(data_size, data.len(), "{codec_id:?}: data size");
        assert_eq!(&bytes[data_ofs..data_ofs + data.len()], &data[..]);

        let (header, demuxed) = demux_file(&path);
        assert_eq!(header.streams[0].codec_params.codec_id, codec_id);
        assert_eq!(demuxed, data, "{codec_id:?}: demux round trip");
        let _ = std::fs::remove_file(&path);
    }
}

/// A pipe cannot seek back to patch the fact count, so wav_write_header()
/// skips the chunk entirely (the fmt is still WAVEFORMATEX).
#[test]
fn non_seekable_non_pcm_has_no_fact() {
    let path = temp_path("nonpcm-non-seekable");
    let params = non_pcm_params(CodecId::PcmAlaw, 8000, ChannelLayout::mono(), 8);
    let data: Vec<u8> = (0..32u32).map(|i| i as u8).collect();
    let io = FileIo::create(path.to_str().unwrap()).unwrap();
    let mut io = BufferedIo::new(Box::new(NonSeekableIo(io)));
    let mut muxer = WavMuxer::new();
    muxer
        .write_header(&mut io, &[Stream::new(0, params)])
        .unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(&data);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    drop(io);

    let bytes = std::fs::read(&path).unwrap();
    assert!(find_chunk(&bytes, b"fmt ").is_some());
    assert!(find_chunk(&bytes, b"fact").is_none());
    // fmt 18 bytes: 12 (RIFF) + 8 + 18 = data header at 38.
    assert_eq!(&bytes[38..42], b"data");
    let _ = std::fs::remove_file(&path);
}

/// Run FFmpeg over a raw audio file and copy it into a WAV in `out` (a
/// stream copy keeps the raw bytes intact; some codecs do not survive a
/// decode/re-encode round trip, e.g. mulaw 0x7f becomes 0xff).
fn ffmpeg_raw_to_wav(
    ffmpeg: &str,
    demuxer: &str,
    sample_rate: u32,
    channels: i32,
    raw: &Path,
    out: &Path,
) {
    let status = std::process::Command::new(ffmpeg)
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            demuxer,
            "-ar",
            &sample_rate.to_string(),
            "-ac",
            &channels.to_string(),
            "-i",
            raw.to_str().unwrap(),
            "-c",
            "copy",
            "-fflags",
            "+bitexact",
            out.to_str().unwrap(),
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write {out:?}");
}

/// The whole file for alaw, mulaw and f32le is byte-identical to FFmpeg's
/// output: WAVEFORMATEX fmt, fact chunk and the odd-size data pad.
#[test]
fn non_pcm_output_matches_ffmpeg() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("skipping: ffmpeg not found");
        return;
    };
    type Case = (CodecId, &'static str, u32, ChannelLayout, u32, Vec<u8>);
    let cases: [Case; 3] = [
        (
            CodecId::PcmAlaw,
            "alaw",
            8000,
            ChannelLayout::mono(),
            8,
            // Odd size: also exercises the data chunk pad byte.
            (0..769u32).map(|i| (i % 251) as u8).collect(),
        ),
        (
            CodecId::PcmMulaw,
            "mulaw",
            8000,
            ChannelLayout::stereo(),
            8,
            (0..1024u32).map(|i| (i % 253) as u8).collect(),
        ),
        (
            CodecId::PcmF32le,
            "f32le",
            48000,
            ChannelLayout::stereo(),
            32,
            (0..2000u32).map(|i| (i % 255) as u8).collect(),
        ),
    ];

    for (codec_id, demuxer, sample_rate, layout, bits, data) in cases {
        let tag = format!("{codec_id:?}");
        let raw = temp_path_ext(&format!("nonpcm-raw-{tag}"), "raw");
        std::fs::write(&raw, &data).unwrap();
        let theirs = temp_path(&format!("nonpcm-ff-{tag}"));
        ffmpeg_raw_to_wav(
            &ffmpeg,
            demuxer,
            sample_rate,
            layout.nb_channels,
            &raw,
            &theirs,
        );

        let ours = temp_path(&format!("nonpcm-ours-{tag}"));
        let params = non_pcm_params(codec_id, sample_rate, layout, bits);
        mux_params_to_file(&mut WavMuxer::new(), &ours, params, &data);

        let a = std::fs::read(&ours).unwrap();
        let b = std::fs::read(&theirs).unwrap();
        assert_eq!(a.len(), b.len(), "{codec_id:?}: file size differs");
        assert_eq!(a, b, "{codec_id:?}: output differs from ffmpeg");

        for path in [&raw, &ours, &theirs] {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// 6-channel 48 kHz f32 needs WAVEFORMATEXTENSIBLE: a 40-byte fmt with the
/// 5.1 channel mask and the IEEE-float SubFormat GUID, plus a fact chunk.
#[test]
fn waveformatextensible_matches_ffmpeg() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("skipping: ffmpeg not found");
        return;
    };
    let layout = ChannelLayout::from_wav_channel_mask(0x3f); // 5.1
    let params = non_pcm_params(CodecId::PcmF32le, 48000, layout.clone(), 32);
    assert_eq!(params.block_align, 24);
    let data = vec![0u8; 4 * 6 * 100];

    let raw = temp_path_ext("wfx-raw", "raw");
    std::fs::write(&raw, &data).unwrap();
    let theirs = temp_path("wfx-ff");
    ffmpeg_raw_to_wav(&ffmpeg, "f32le", 48000, 6, &raw, &theirs);

    let ours = temp_path("wfx-ours");
    mux_params_to_file(&mut WavMuxer::new(), &ours, params, &data);

    let bytes = std::fs::read(&ours).unwrap();
    let (fmt_ofs, fmt_size) = find_chunk(&bytes, b"fmt ").unwrap();
    assert_eq!(fmt_size, 40);
    assert_eq!(
        u16::from_le_bytes(bytes[fmt_ofs..fmt_ofs + 2].try_into().unwrap()),
        0xFFFE
    );
    let cb_size = u16::from_le_bytes(bytes[fmt_ofs + 16..fmt_ofs + 18].try_into().unwrap());
    assert_eq!(cb_size, 22);
    // wValidBitsPerSample, then the 5.1 channel mask.
    assert_eq!(
        u16::from_le_bytes(bytes[fmt_ofs + 18..fmt_ofs + 20].try_into().unwrap()),
        32
    );
    assert_eq!(u32_at(&bytes, fmt_ofs + 20), 0x3f);

    assert_eq!(
        std::fs::read(&ours).unwrap(),
        std::fs::read(&theirs).unwrap(),
        "extensible output differs from ffmpeg"
    );

    for path in [&raw, &ours, &theirs] {
        let _ = std::fs::remove_file(path);
    }
}

/// RF64 always mode with a non-PCM codec: FFmpeg writes -1 as the fact
/// sample count (the real count lives in ds64) and -1 for the data size.
#[test]
fn non_pcm_rf64_always_matches_ffmpeg() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("skipping: ffmpeg not found");
        return;
    };
    let data: Vec<u8> = (0..769u32).map(|i| (i % 251) as u8).collect();
    let raw = temp_path_ext("rf64-nonpcm-raw", "raw");
    std::fs::write(&raw, &data).unwrap();
    let theirs = temp_path("rf64-nonpcm-ff");
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "alaw",
            "-ar",
            "8000",
            "-ac",
            "1",
            "-i",
            raw.to_str().unwrap(),
            "-c",
            "copy",
            "-fflags",
            "+bitexact",
            "-rf64",
            "always",
            theirs.to_str().unwrap(),
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write RF64");

    let ours = temp_path("rf64-nonpcm-ours");
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "always").unwrap();
    mux_params_to_file(
        &mut muxer,
        &ours,
        non_pcm_params(CodecId::PcmAlaw, 8000, ChannelLayout::mono(), 8),
        &data,
    );

    let bytes = std::fs::read(&ours).unwrap();
    let (fact_ofs, _) = find_chunk(&bytes, b"fact").unwrap();
    assert_eq!(u32_at(&bytes, fact_ofs), u32::MAX, "fact count is -1");
    assert_eq!(bytes, std::fs::read(&theirs).unwrap());

    for path in [&raw, &ours, &theirs] {
        let _ = std::fs::remove_file(path);
    }
}

// --- Wave64 ---------------------------------------------------------------

fn w64_fmt_payload() -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1u16.to_le_bytes()); // PCM
    fmt.extend_from_slice(&2u16.to_le_bytes()); // channels
    fmt.extend_from_slice(&48000u32.to_le_bytes());
    fmt.extend_from_slice(&192000u32.to_le_bytes()); // byte rate
    fmt.extend_from_slice(&4u16.to_le_bytes()); // block align
    fmt.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    fmt
}

#[test]
fn w64_header_layout_and_round_trip() {
    let path = temp_path_ext("w64", "w64");
    let pcm = test_pcm();
    mux_to_file(&mut W64Muxer::new(), &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..16], &W64_GUID_RIFF);
    // FFmpeg patches the RIFF size field with the total file size.
    assert_eq!(u64_at(&bytes, 16), bytes.len() as u64);
    assert_eq!(&bytes[24..40], &W64_GUID_WAVE);
    assert_eq!(&bytes[40..56], &W64_GUID_FMT);
    // Wave64 chunk sizes include the 24-byte GUID + size header.
    assert_eq!(u64_at(&bytes, 56), 24 + 16);
    assert_eq!(&bytes[64..80], w64_fmt_payload().as_slice());
    assert_eq!(&bytes[80..96], &W64_GUID_DATA);
    assert_eq!(
        u64_at(&bytes, 96),
        (24 + pcm.len() as u64).next_multiple_of(8)
    );
    assert_eq!(&bytes[104..104 + pcm.len()], pcm.as_slice());
    assert_eq!(bytes.len() as u64, 104 + pcm.len() as u64);

    let (header, demuxed) = demux_file(&path);
    let params = &header.streams[0].codec_params;
    assert_eq!(params.codec_id, CodecId::PcmS16le);
    assert_eq!(params.sample_rate, 48000);
    assert_eq!(params.channel_layout.nb_channels, 2);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn w64_fact_chunk_counts_samples_for_non_pcm() {
    let path = temp_path_ext("w64-fact", "w64");
    let mut params = CodecParameters::new(CodecId::PcmF32le, MediaType::Audio);
    params.sample_rate = 48000;
    params.sample_format = SampleFormat::Flt;
    params.channel_layout = ChannelLayout::stereo();
    params.bits_per_coded_sample = 32;
    params.block_align = 8;
    let mut stream = Stream::new(0, params);
    stream.time_base = oxmpeg_core::rational::Rational::new(1, 48000);

    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    let mut muxer = W64Muxer::new();
    muxer.write_header(&mut io, &[stream]).unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(&[0u8; 800]); // 100 stereo f32 samples
    pkt.pts = 0;
    pkt.duration = 100;
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    drop(io);

    let bytes = std::fs::read(&path).unwrap();
    // fmt (40..88, 18-byte WAVEFORMATEX padded to 48), fact (88..120), data (120..).
    assert_eq!(&bytes[88..104], &W64_GUID_FACT);
    assert_eq!(u64_at(&bytes, 104), 24 + 8);
    assert_eq!(u64_at(&bytes, 112), 100); // sample count
    assert_eq!(&bytes[120..136], &W64_GUID_DATA);

    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].duration, 100);
    assert_eq!(demuxed, vec![0u8; 800]);
    let _ = std::fs::remove_file(&path);
}

/// w64_write_header() shares ff_put_wav_header(): a 5.1 f32 stream gets the
/// 40-byte WAVEFORMATEXTENSIBLE fmt instead of the historical 16-byte one,
/// and the demuxer reads it back.
#[test]
fn w64_non_pcm_fmt_is_waveformatextensible() {
    let path = temp_path_ext("w64-wfx", "w64");
    let params = non_pcm_params(CodecId::PcmF32le, 48000, ChannelLayout::surround_5_1(), 32);
    let data = vec![0u8; 4 * 6 * 100];
    mux_params_to_file(&mut W64Muxer::new(), &path, params, &data);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[40..56], &W64_GUID_FMT);
    assert_eq!(u64_at(&bytes, 56), 24 + 40);
    assert_eq!(
        u16::from_le_bytes(bytes[64..66].try_into().unwrap()),
        0xFFFE
    );
    assert_eq!(u32_at(&bytes, 84), 0x3f); // dwChannelMask at fmt payload + 20

    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].codec_params.codec_id, CodecId::PcmF32le);
    assert_eq!(header.streams[0].codec_params.channel_layout.nb_channels, 6);
    assert_eq!(demuxed, data);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn w64_muxer_is_registered() {
    assert!(find_muxer_by_name("w64").is_some());
    assert_eq!(
        guess_muxer_by_extension("w64").map(|f| f.descriptor().name),
        Some("w64")
    );
    let factory = find_muxer_by_name("w64").unwrap();
    let desc = factory.descriptor();
    assert_eq!(desc.long_name, "Sony Wave64");
    assert_eq!(desc.audio_codec, CodecId::PcmS16le);
    assert!(factory.create().is_ok());
}

/// Find a program on PATH; tests that need it skip when it is absent.
fn find_program(name: &str) -> Option<String> {
    let output = std::process::Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() { None } else { Some(path) }
}

#[test]
fn w64_matches_ffmpeg_and_ffprobe_accepts_it() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        return;
    };
    let pcm = test_pcm();
    let raw = temp_path_ext("w64-raw", "pcm");
    std::fs::write(&raw, &pcm).unwrap();

    let ours = temp_path_ext("w64-ours", "w64");
    mux_to_file(&mut W64Muxer::new(), &ours, &pcm);

    let theirs = temp_path_ext("w64-ffmpeg", "w64");
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-i",
            raw.to_str().unwrap(),
            "-c:a",
            "pcm_s16le",
            theirs.to_str().unwrap(),
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to write Wave64");
    // The PCM writer is simple enough that the whole file is byte-identical.
    assert_eq!(
        std::fs::read(&ours).unwrap(),
        std::fs::read(&theirs).unwrap()
    );

    let output = std::process::Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "default=nw=1",
            ours.to_str().unwrap(),
        ])
        .output()
        .expect("run ffprobe");
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("codec_name=pcm_s16le"), "{stdout}");
    assert!(stdout.contains("sample_rate=48000"), "{stdout}");
    assert!(stdout.contains("channels=2"), "{stdout}");

    // And FFmpeg's decoder returns the exact PCM payload.
    let output = std::process::Command::new(&ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            ours.to_str().unwrap(),
            "-f",
            "s16le",
            "-",
        ])
        .output()
        .expect("run ffmpeg decode");
    assert!(output.status.success());
    assert_eq!(output.stdout, pcm);

    for path in [&raw, &ours, &theirs] {
        let _ = std::fs::remove_file(path);
    }
}

// ---------------------------------------------------------------------------
// DISP (displayable text / artwork)
// ---------------------------------------------------------------------------

/// A text `DISP` payload: display type 1, then NUL-terminated text.
fn text_disp_payload() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&1u32.to_le_bytes()); // 1 = text
    out.extend_from_slice(b"Oxmpeg display title\0");
    out
}

#[test]
fn disp_chunk_round_trips_through_demux_and_mux() {
    let pcm = test_pcm();
    let disp = text_disp_payload();
    let input = wav_file(&[
        riff_chunk(b"fmt ", &pcm_fmt_payload()),
        riff_chunk(b"DISP", &disp),
        riff_chunk(b"data", &pcm),
    ]);
    let in_path = temp_path("disp-in");
    std::fs::write(&in_path, &input).unwrap();

    let (header, demuxed) = demux_file(&in_path);
    assert_eq!(demuxed, pcm);
    let hex = header
        .metadata
        .get(DISP_KEY)
        .expect("DISP chunk captured")
        .to_string();
    assert_eq!(hex, encode_hex(&disp));

    let out_path = temp_path("disp-out");
    let mut muxer = WavMuxer::new();
    muxer.set_metadata(DISP_KEY, &hex).unwrap();
    mux_to_file(&mut muxer, &out_path, &pcm);

    let output = std::fs::read(&out_path).unwrap();
    let (offset, payload) = find_chunk_payload(&output, b"DISP").expect("DISP chunk re-emitted");
    let (input_offset, _) = find_chunk_payload(&input, b"DISP").unwrap();
    // The whole chunk (id, size and payload) is identical to the input's.
    assert_eq!(
        &output[offset..offset + 8 + payload.len()],
        &input[input_offset..input_offset + 8 + disp.len()]
    );
    assert_eq!(payload, disp.as_slice());

    // Audio preserved and the display data still parses after a second demux.
    assert_eq!(
        find_chunk_payload(&output, b"data").unwrap().1,
        pcm.as_slice()
    );
    let (reheader, redemuxed) = demux_file(&out_path);
    assert_eq!(redemuxed, pcm);
    assert_eq!(reheader.metadata.get(DISP_KEY), Some(hex.as_str()));

    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);
}

#[test]
fn no_disp_output_is_byte_identical() {
    let pcm = test_pcm();
    let first_path = temp_path("no-disp-first");
    mux_to_file(&mut WavMuxer::new(), &first_path, &pcm);
    let first = std::fs::read(&first_path).unwrap();

    let (header, demuxed) = demux_file(&first_path);
    assert_eq!(demuxed, pcm);
    assert!(header.metadata.get(DISP_KEY).is_none());

    let second_path = temp_path("no-disp-second");
    let mut muxer = WavMuxer::new();
    for (key, value) in header.metadata.iter() {
        muxer.set_metadata(key, value).unwrap();
    }
    mux_to_file(&mut muxer, &second_path, &pcm);
    assert_eq!(first, std::fs::read(&second_path).unwrap());
    assert!(find_chunk_payload(&first, b"DISP").is_none());

    let _ = std::fs::remove_file(&first_path);
    let _ = std::fs::remove_file(&second_path);
}

#[test]
fn disp_metadata_must_be_hex() {
    let mut muxer = WavMuxer::new();
    assert!(muxer.set_metadata(DISP_KEY, "abc").is_err()); // odd length
    assert!(muxer.set_metadata(DISP_KEY, "zz").is_err()); // not hex
    assert!(muxer.disp.is_none());
    // Uppercase hex is accepted and unknown keys are ignored.
    assert!(muxer.set_metadata(DISP_KEY, "00FF").is_ok());
    assert_eq!(muxer.disp.as_deref(), Some([0x00u8, 0xFF].as_slice()));
    assert!(muxer.set_metadata("title", "not hex").is_ok());
}

#[test]
fn oversized_disp_chunk_is_not_captured() {
    // One byte past the 1 MiB cap: the demuxer must skip it, not buffer it.
    let pcm = test_pcm();
    let disp = vec![0u8; (1 << 20) + 1];
    let input = wav_file(&[
        riff_chunk(b"fmt ", &pcm_fmt_payload()),
        riff_chunk(b"DISP", &disp),
        riff_chunk(b"data", &pcm),
    ]);
    let path = temp_path("disp-too-big");
    std::fs::write(&path, &input).unwrap();

    let (header, demuxed) = demux_file(&path);
    assert_eq!(demuxed, pcm);
    assert!(header.metadata.get(DISP_KEY).is_none());

    let _ = std::fs::remove_file(&path);
}

#[test]
fn w64_output_context_round_trip() {
    use oxmpeg_format::context::OutputContext;

    let path = temp_path_ext("w64-context", "w64");
    let pcm = test_pcm();
    {
        let stream = Stream::new(0, test_params());
        let mut out = OutputContext::create(path.to_str().unwrap(), "w64", &[stream]).unwrap();
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&pcm);
        out.write_packet(&pkt).unwrap();
        out.finish().unwrap();
    }

    let (header, demuxed) = demux_file(&path);
    assert_eq!(header.streams[0].codec_params.sample_rate, 48000);
    assert_eq!(header.streams[0].codec_params.channel_layout.nb_channels, 2);
    assert_eq!(demuxed, pcm);
    let _ = std::fs::remove_file(&path);
}

// --- Wave64 / RF64 mode matrix ---------------------------------------------

/// (codec, sample format, bits per sample, block align, FFmpeg raw demuxer,
/// FFmpeg encoder) for the Wave64 byte-identity matrix.
const PCM_CASES: &[(CodecId, SampleFormat, u32, u32, &str, &str)] = &[
    (
        CodecId::PcmS16le,
        SampleFormat::S16,
        16,
        4,
        "s16le",
        "pcm_s16le",
    ),
    (
        CodecId::PcmF32le,
        SampleFormat::Flt,
        32,
        8,
        "f32le",
        "pcm_f32le",
    ),
];

/// Stereo 48 kHz codec parameters for one matrix case.
fn pcm_params(
    codec_id: CodecId,
    sample_format: SampleFormat,
    bits: u32,
    block_align: u32,
) -> CodecParameters {
    let mut params = CodecParameters::new(codec_id, MediaType::Audio);
    params.sample_rate = 48000;
    params.sample_format = sample_format;
    params.channel_layout = ChannelLayout::stereo();
    params.bits_per_coded_sample = bits;
    params.block_align = block_align;
    params
}

/// Mux a single packet carrying explicit pts/duration, which is what the
/// Wave64 `fact` chunk and the RF64 `ds64` sample count are derived from.
fn mux_packet_to_file<M: Muxer>(
    muxer: &mut M,
    path: &Path,
    params: CodecParameters,
    pcm: &[u8],
    pts: i64,
    duration: i64,
) {
    let mut stream = Stream::new(0, params);
    stream.time_base = oxmpeg_core::rational::Rational::new(1, 48000);
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    muxer.write_header(&mut io, &[stream]).unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(pcm);
    pkt.pts = pts;
    pkt.duration = duration;
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
}

/// Encode one matrix case with FFmpeg's `w64` muxer from the raw PCM.
fn ffmpeg_w64(ffmpeg: &str, raw: &Path, out: &Path, raw_fmt: &str, ff_codec: &str) {
    let status = std::process::Command::new(ffmpeg)
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            raw_fmt,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-i",
            raw.to_str().unwrap(),
            "-c:a",
            ff_codec,
            out.to_str().unwrap(),
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed for {raw_fmt}");
}

/// PCM s16 and IEEE float f32 through the Wave64 muxer are byte-identical to
/// FFmpeg's `w64` muxer, and the result demuxes back to the same PCM.
#[test]
fn w64_pcm_matrix_matches_ffmpeg() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("skipping: ffmpeg not found");
        return;
    };
    let pcm = test_pcm();
    for &(codec_id, sample_format, bits, block_align, raw_fmt, ff_codec) in PCM_CASES {
        let frames = (pcm.len() / block_align as usize) as i64;
        let params = pcm_params(codec_id, sample_format, bits, block_align);

        let ours = temp_path_ext(&format!("w64-matrix-{raw_fmt}"), "w64");
        mux_packet_to_file(&mut W64Muxer::new(), &ours, params, &pcm, 0, frames);

        let raw = temp_path_ext(&format!("w64-matrix-{raw_fmt}"), "pcm");
        std::fs::write(&raw, &pcm).unwrap();
        let theirs = temp_path_ext(&format!("w64-matrix-{raw_fmt}-ff"), "w64");
        ffmpeg_w64(&ffmpeg, &raw, &theirs, raw_fmt, ff_codec);
        assert_eq!(
            std::fs::read(&ours).unwrap(),
            std::fs::read(&theirs).unwrap(),
            "{raw_fmt}: Wave64 output differs from ffmpeg"
        );

        let (header, demuxed) = demux_file(&ours);
        assert_eq!(header.streams[0].codec_params.codec_id, codec_id);
        assert_eq!(header.streams[0].codec_params.sample_rate, 48000);
        assert_eq!(demuxed, pcm, "{raw_fmt}: demux roundtrip differs");

        for path in [&ours, &raw, &theirs] {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// On a non-seekable output (a pipe) FFmpeg leaves the size placeholders as
/// written by the header: -1 for the RIFF size, INT64_MAX for the chunk GUID
/// sizes. The whole stream must match byte for byte.
#[test]
fn w64_non_seekable_matches_ffmpeg() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("skipping: ffmpeg not found");
        return;
    };
    let pcm = test_pcm();
    for &(codec_id, sample_format, bits, block_align, raw_fmt, ff_codec) in PCM_CASES {
        let raw = temp_path_ext(&format!("w64-pipe-{raw_fmt}"), "pcm");
        std::fs::write(&raw, &pcm).unwrap();
        let output = std::process::Command::new(&ffmpeg)
            .args([
                "-v",
                "error",
                "-f",
                raw_fmt,
                "-ar",
                "48000",
                "-ac",
                "2",
                "-i",
                raw.to_str().unwrap(),
                "-c:a",
                ff_codec,
                "-f",
                "w64",
                "-",
            ])
            .output()
            .expect("run ffmpeg");
        assert!(output.status.success(), "ffmpeg failed to write Wave64");
        // ffmpeg's stdout is a pipe: the RIFF and data sizes stay unpatched.
        assert_eq!(u64_at(&output.stdout, 16), u64::MAX);
        let fmt_payload = if codec_id == CodecId::PcmS16le {
            16u64
        } else {
            18
        };
        let fmt_end = 40 + (24 + fmt_payload).next_multiple_of(8);
        // The fmt size is patched while the header is still buffered.
        assert_eq!(u64_at(&output.stdout, 56), fmt_end - 40);
        let data = output
            .stdout
            .windows(16)
            .position(|w| w == W64_GUID_DATA)
            .unwrap();
        assert_eq!(data as u64, fmt_end);
        assert_eq!(u64_at(&output.stdout, data + 16), i64::MAX as u64);

        let path = temp_path_ext(&format!("w64-pipe-{raw_fmt}"), "w64");
        let io = FileIo::create(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(NonSeekableIo(io)));
        let mut muxer = W64Muxer::new();
        muxer
            .write_header(
                &mut io,
                &[Stream::new(
                    0,
                    pcm_params(codec_id, sample_format, bits, block_align),
                )],
            )
            .unwrap();
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&pcm);
        muxer.write_packet(&mut io, &pkt).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        drop(io);

        assert_eq!(
            std::fs::read(&path).unwrap(),
            output.stdout,
            "{raw_fmt}: non-seekable output differs"
        );
        for path in [&raw, &path] {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// RF64 auto mode promotes a file that crosses the size limit: with a small
/// test threshold the whole rewrite runs on real data, producing a valid
/// RF64 file that demuxes, with the same layout as `rf64=always`.
#[test]
fn rf64_auto_promotes_with_small_threshold() {
    let pcm = test_pcm();
    let path = temp_path("rf64-auto-threshold");
    let mut muxer = WavMuxer::new();
    muxer.set_option("rf64", "auto").unwrap();
    muxer.rf64_threshold = 64; // unit-test seam: promote after 64 bytes
    mux_to_file(&mut muxer, &path, &pcm);

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RF64");
    assert_eq!(u32_at(&bytes, 4), u32::MAX);
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"ds64");
    assert_eq!(u32_at(&bytes, 16), 28);
    assert_eq!(u64_at(&bytes, 20), bytes.len() as u64 - 8); // riff size
    assert_eq!(u64_at(&bytes, 28), pcm.len() as u64); // data size
    assert_eq!(u64_at(&bytes, 36), pcm.len() as u64 / 4); // sample count
    assert_eq!(u32_at(&bytes, 44), 0); // table entries
    assert_eq!(&bytes[48..52], b"fmt ");
    assert_eq!(&bytes[72..76], b"data");
    assert_eq!(u32_at(&bytes, 76), u32::MAX);

    let (_, demuxed) = demux_file(&path);
    assert_eq!(demuxed, pcm);

    // The promoted layout is exactly the rf64=always one.
    let always = temp_path("rf64-always-threshold");
    let mut m = WavMuxer::new();
    m.set_option("rf64", "always").unwrap();
    mux_to_file(&mut m, &always, &pcm);
    assert_eq!(bytes, std::fs::read(&always).unwrap());

    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&always);
}

// ---------------------------------------------------------------------------
// inst (instrument / MIDI mapping)
// ---------------------------------------------------------------------------

/// The 7-byte `inst` payload: baseNote, detune, gain, lowNote, highNote,
/// lowVelocity, highVelocity.
fn inst_payload() -> Vec<u8> {
    vec![60, 0, 0, 0, 127, 1, 127]
}

#[test]
fn inst_chunk_round_trips_through_demux_and_mux() {
    let pcm = test_pcm();
    let inst = inst_payload();
    let input = wav_file(&[
        riff_chunk(b"fmt ", &pcm_fmt_payload()),
        riff_chunk(b"inst", &inst),
        riff_chunk(b"data", &pcm),
    ]);
    let in_path = temp_path("inst-in");
    std::fs::write(&in_path, &input).unwrap();

    let (header, demuxed) = demux_file(&in_path);
    assert_eq!(demuxed, pcm);
    let hex = header
        .metadata
        .get(INST_KEY)
        .expect("inst chunk captured")
        .to_string();
    assert_eq!(hex, encode_hex(&inst));

    let out_path = temp_path("inst-out");
    let mut muxer = WavMuxer::new();
    muxer.set_metadata(INST_KEY, &hex).unwrap();
    mux_to_file(&mut muxer, &out_path, &pcm);

    let output = std::fs::read(&out_path).unwrap();
    let (offset, payload) = find_chunk_payload(&output, b"inst").expect("inst chunk re-emitted");
    let (input_offset, _) = find_chunk_payload(&input, b"inst").unwrap();
    // The whole chunk (id, size, payload and padding) is identical.
    let chunk_len = 8 + inst.len() + (inst.len() & 1);
    assert_eq!(
        &output[offset..offset + chunk_len],
        &input[input_offset..input_offset + chunk_len]
    );
    assert_eq!(payload, inst.as_slice());

    // Audio preserved and the instrument data still parses after a second demux.
    assert_eq!(
        find_chunk_payload(&output, b"data").unwrap().1,
        pcm.as_slice()
    );
    let (reheader, redemuxed) = demux_file(&out_path);
    assert_eq!(redemuxed, pcm);
    assert_eq!(reheader.metadata.get(INST_KEY), Some(hex.as_str()));

    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);
}

#[test]
fn bext_roundtrip_is_byte_identical() {
    use crate::test_util::{bext_payload, find_bext_chunk, riff_wav_with_chunk_pad};

    let payload = bext_payload();
    // An odd payload exercises the RIFF pad byte.
    assert!(!payload.len().is_multiple_of(2));
    let pcm = test_pcm();
    // A non-zero pad byte proves the chunk is copied verbatim.
    let src = riff_wav_with_chunk_pad(b"bext", &payload, &pcm, 0xAB);

    let in_path = temp_path("bext-in");
    std::fs::write(&in_path, &src).unwrap();
    let (header, demuxed) = demux_file(&in_path);
    assert_eq!(demuxed, pcm);
    assert_eq!(header.metadata.get("description"), Some("Broadcast test"));
    assert_eq!(header.metadata.get("time_reference"), Some("123456789"));

    let out_path = temp_path("bext-out");
    let mut muxer = WavMuxer::new();
    for (key, value) in header.metadata.iter() {
        muxer.set_metadata(key, value).unwrap();
    }
    mux_to_file(&mut muxer, &out_path, &demuxed);

    let out = std::fs::read(&out_path).unwrap();
    let src_chunk = find_bext_chunk(&src).unwrap();
    let out_chunk = find_bext_chunk(&out).unwrap();
    assert_eq!(out_chunk, src_chunk);
    assert_eq!(*out_chunk.last().unwrap(), 0xAB);

    // The re-emitted file still yields the same metadata and PCM.
    let (header2, pcm2) = demux_file(&out_path);
    assert_eq!(pcm2, pcm);
    for key in [
        "description",
        "originator",
        "originator_reference",
        "origination_date",
        "origination_time",
        "time_reference",
        "umid",
        "coding_history",
    ] {
        assert_eq!(header2.metadata.get(key), header.metadata.get(key), "{key}");
    }

    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);
}

#[test]
fn no_inst_output_is_byte_identical() {
    let pcm = test_pcm();
    let first_path = temp_path("no-inst-first");
    mux_to_file(&mut WavMuxer::new(), &first_path, &pcm);
    let first = std::fs::read(&first_path).unwrap();

    let (header, demuxed) = demux_file(&first_path);
    assert_eq!(demuxed, pcm);
    assert!(header.metadata.get(INST_KEY).is_none());

    let second_path = temp_path("no-inst-second");
    let mut muxer = WavMuxer::new();
    for (key, value) in header.metadata.iter() {
        muxer.set_metadata(key, value).unwrap();
    }
    mux_to_file(&mut muxer, &second_path, &pcm);
    assert_eq!(first, std::fs::read(&second_path).unwrap());
    assert!(find_chunk_payload(&first, b"inst").is_none());

    let _ = std::fs::remove_file(&first_path);
    let _ = std::fs::remove_file(&second_path);
}

#[test]
fn inst_metadata_must_be_hex() {
    let mut muxer = WavMuxer::new();
    assert!(muxer.set_metadata(INST_KEY, "abc").is_err()); // odd length
    assert!(muxer.set_metadata(INST_KEY, "zz").is_err()); // not hex
    assert!(muxer.inst.is_none());
    // Uppercase hex is accepted and unknown keys are ignored.
    assert!(muxer.set_metadata(INST_KEY, "00FF").is_ok());
    assert_eq!(muxer.inst.as_deref(), Some([0x00u8, 0xFF].as_slice()));
    assert!(muxer.set_metadata("title", "not hex").is_ok());
}
// iXML / BEXT metadata passthrough
// ---------------------------------------------------------------------------

/// Mux one packet in memory and return the file bytes.
fn mux_bytes(metadata: &[(&str, &str)], options: &[(&str, &str)], pcm: &[u8]) -> Vec<u8> {
    let shared = Arc::new(Mutex::new(Vec::new()));
    let mut io = BufferedIo::new(Box::new(MemoryIo::new(Arc::clone(&shared))));
    let mut muxer = WavMuxer::new();
    for (key, value) in options {
        muxer.set_option(key, value).unwrap();
    }
    for (key, value) in metadata {
        muxer.set_metadata(key, value).unwrap();
    }
    muxer
        .write_header(&mut io, &[Stream::new(0, test_params())])
        .unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(pcm);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    shared.lock().unwrap().clone()
}

/// Demux a whole in-memory file.
fn demux_bytes(bytes: &[u8]) -> (DemuxerHeader, Vec<u8>) {
    let shared = Arc::new(Mutex::new(bytes.to_vec()));
    let mut io = BufferedIo::new(Box::new(MemoryIo::new(shared)));
    let mut demuxer = WavDemuxerFactory.create().unwrap();
    let header = demuxer.read_header(&mut io).unwrap();
    let mut pcm = Vec::new();
    while let Ok(p) = demuxer.read_packet(&mut io) {
        pcm.extend_from_slice(p.data.data());
    }
    (header, pcm)
}

/// Insert a chunk before the data chunk and patch the RIFF size.
fn splice_chunk(wav: &[u8], id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut pos = 12;
    loop {
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if &wav[pos..pos + 4] == b"data" {
            let mut out = Vec::new();
            out.extend_from_slice(&wav[..pos]);
            out.extend_from_slice(id);
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(payload);
            if payload.len() & 1 == 1 {
                out.push(0);
            }
            out.extend_from_slice(&wav[pos..]);
            let riff = (out.len() - 8) as u32;
            out[4..8].copy_from_slice(&riff.to_le_bytes());
            return out;
        }
        pos += 8 + size + (size & 1);
    }
}

const TEST_IXML: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
<BWFXML><IXML_VERSION>1.5</IXML_VERSION><PROJECT>Field recording</PROJECT>\
<SCENE>4</SCENE><TAKE>3</TAKE><NOTE>windy</NOTE></BWFXML>";

#[test]
fn ixml_demux_then_mux_is_byte_identical() {
    let pcm = test_pcm();
    let source = splice_chunk(&mux_bytes(&[], &[], &pcm), b"iXML", TEST_IXML.as_bytes());

    // Demux: the raw XML lands in metadata untouched.
    let (header, demuxed) = demux_bytes(&source);
    assert_eq!(header.metadata.get("iXML"), Some(TEST_IXML));
    assert_eq!(demuxed, pcm);

    // Mux it back: the chunk payload is byte-identical to the source chunk.
    let ixml = header.metadata.get("iXML").unwrap().to_string();
    let out = mux_bytes(&[("iXML", &ixml)], &[], &pcm);
    assert_eq!(
        find_chunk_payload(&source, b"iXML").map(|(_, p)| p),
        find_chunk_payload(&out, b"iXML").map(|(_, p)| p)
    );
    assert_eq!(
        find_chunk_payload(&out, b"iXML").unwrap().1,
        TEST_IXML.as_bytes()
    );

    // iXML is emitted after the data payload.
    let data_pos = out.windows(4).position(|w| w == b"data").unwrap();
    let ixml_pos = out.windows(4).position(|w| w == b"iXML").unwrap();
    assert!(ixml_pos > data_pos);

    // And the muxer's own output demuxes back to the same tag and audio.
    let (header2, pcm2) = demux_bytes(&out);
    assert_eq!(header2.metadata.get("iXML"), Some(TEST_IXML));
    assert_eq!(pcm2, pcm);
}

#[test]
fn ixml_odd_length_is_padded_and_demuxed() {
    let pcm = test_pcm();
    let xml = "<BWFXML><NOTE>odd</NOTE></BWFXML>"; // 31 bytes, odd
    assert!(!xml.len().is_multiple_of(2));
    let out = mux_bytes(&[("iXML", xml)], &[], &pcm);

    assert_eq!(find_chunk_payload(&out, b"iXML").unwrap().1, xml.as_bytes());
    assert_eq!(u32_at(&out, 4) as u64, out.len() as u64 - 8);
    // The pad byte keeps the file even.
    assert!(out.len().is_multiple_of(2));
    let (header, _) = demux_bytes(&out);
    assert_eq!(header.metadata.get("iXML"), Some(xml));
}

#[test]
fn no_ixml_metadata_keeps_output_unchanged() {
    let pcm = test_pcm();
    let plain = mux_bytes(&[], &[], &pcm);
    // Metadata unrelated to iXML does not add chunks.
    let tagged = mux_bytes(&[("title", "not iXML"), ("artist", "oxmpeg")], &[], &pcm);
    assert_eq!(plain, tagged);
    assert_eq!(find_chunk(&plain, b"iXML"), None);
    assert_eq!(u32_at(&plain, 4) as u64, plain.len() as u64 - 8);
}

/// Append a fixed-width NUL-padded string, like bwf_write_bext_string().
fn push_fixed(out: &mut Vec<u8>, value: &str, len: usize) {
    let bytes = value.as_bytes();
    let n = bytes.len().min(len);
    out.extend_from_slice(&bytes[..n]);
    out.resize(out.len() + (len - n), 0);
}

/// A BEXT chunk payload with every field FFmpeg parses.
fn test_bext_payload() -> Vec<u8> {
    let mut out = Vec::new();
    push_fixed(&mut out, "field recording", 256);
    push_fixed(&mut out, "Sound Devices", 32);
    push_fixed(&mut out, "SD-001", 32);
    push_fixed(&mut out, "2026-12-22", 10);
    push_fixed(&mut out, "10:11:12", 8);
    out.extend_from_slice(&123_456u64.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // version 1 -> UMID present
    out.extend_from_slice(&0x060C_2B34_0100_0000u64.to_be_bytes());
    for _ in 1..8 {
        out.extend_from_slice(&0u64.to_be_bytes());
    }
    out.resize(out.len() + 190, 0); // reserved
    out.extend_from_slice(b"A=PCM,F=48000,W=24,M=stereo\r\n");
    out.push(0); // avio_put_str() terminates the coding history
    out
}

#[test]
fn bext_demux_reads_broadcast_metadata() {
    let pcm = test_pcm();
    let source = splice_chunk(&mux_bytes(&[], &[], &pcm), b"bext", &test_bext_payload());

    let (header, demuxed) = demux_bytes(&source);
    assert_eq!(demuxed, pcm);
    // wav_metadata_conv renames the native fields to generic tags.
    assert_eq!(header.metadata.get("comment"), Some("field recording"));
    assert_eq!(header.metadata.get("encoded_by"), Some("Sound Devices"));
    assert_eq!(header.metadata.get("originator_reference"), Some("SD-001"));
    assert_eq!(header.metadata.get("date"), Some("2026-12-22"));
    assert_eq!(header.metadata.get("creation_time"), Some("10:11:12"));
    assert_eq!(header.metadata.get("time_reference"), Some("123456"));
    let expected_umid = format!(
        "0x{:016X}{:016X}{:016X}{:016X}",
        0x060C_2B34_0100_0000u64, 0, 0, 0
    );
    assert_eq!(header.metadata.get("umid"), Some(expected_umid.as_str()));
    assert_eq!(
        header.metadata.get("coding_history"),
        Some("A=PCM,F=48000,W=24,M=stereo\r\n")
    );
    assert_eq!(header.metadata.get("description"), Some("field recording"));
}

#[test]
fn write_bext_emits_chunk_and_roundtrips() {
    let pcm = test_pcm();
    let out = mux_bytes(
        &[
            ("description", "field recording"),
            ("originator", "Sound Devices"),
            ("originator_reference", "SD-001"),
            ("origination_date", "2026-12-22"),
            ("origination_time", "10:11:12"),
            ("time_reference", "123456"),
            ("umid", "0x060C2B3401000000"),
            ("coding_history", "A=PCM,F=48000,W=24,M=stereo\r\n"),
        ],
        &[("write_bext", "1")],
        &pcm,
    );

    let (_, bext) = find_chunk_payload(&out, b"bext").expect("bext chunk written");
    assert_eq!(bext, test_bext_payload().as_slice());
    // BEXT precedes the data chunk, like FFmpeg's wav muxer.
    let bext_pos = out.windows(4).position(|w| w == b"bext").unwrap();
    let data_pos = out.windows(4).position(|w| w == b"data").unwrap();
    assert!(bext_pos < data_pos);

    let (header, demuxed) = demux_bytes(&out);
    assert_eq!(demuxed, pcm);
    assert_eq!(header.metadata.get("comment"), Some("field recording"));
    assert_eq!(header.metadata.get("time_reference"), Some("123456"));

    // No write_bext option -> no chunk.
    let plain = mux_bytes(&[("description", "field recording")], &[], &pcm);
    assert_eq!(find_chunk(&plain, b"bext"), None);
}

#[test]
fn bext_demux_then_mux_round_trips() {
    let pcm = test_pcm();
    let source = splice_chunk(&mux_bytes(&[], &[], &pcm), b"bext", &test_bext_payload());

    let (header, demuxed) = demux_bytes(&source);
    assert_eq!(demuxed, pcm);

    // Remux with write_bext, feeding the demuxed metadata back. The demux
    // converted native BEXT fields to generic tags (description->comment, etc.),
    // so the mux must fall back to them, and coding_history must regain its
    // trailing NUL (avio_put_str) for a byte-identical round trip.
    let metadata: Vec<(&str, &str)> = header.metadata.iter().collect();
    let out = mux_bytes(&metadata, &[("write_bext", "1")], &pcm);

    let (_, bext) = find_chunk_payload(&out, b"bext").expect("bext chunk re-emitted");
    assert_eq!(
        bext,
        test_bext_payload().as_slice(),
        "bext round trip differs"
    );
    let (header2, demuxed2) = demux_bytes(&out);
    assert_eq!(demuxed2, pcm);
    assert_eq!(
        header2.metadata.get("coding_history"),
        Some("A=PCM,F=48000,W=24,M=stereo\r\n")
    );
}

#[test]
fn write_bext_option_parsing() {}

#[test]
fn pad_chunk_round_trips_as_if_absent() {
    // A 'PAD ' alignment filler chunk in the source is skipped on demux, and
    // the WAV muxer never writes one (FFmpeg's muxer has no pad_size option),
    // so the remux is byte-identical to the mux of the same PCM without PAD.
    let pcm = test_pcm();
    let plain = temp_path("pad-plain");
    mux_to_file(&mut WavMuxer::new(), &plain, &pcm);
    let plain_bytes = std::fs::read(&plain).unwrap();
    assert!(!plain_bytes.windows(4).any(|w| w == b"PAD "));

    // Compute the data chunk offset from the RIFF header instead of hardcoding
    // 36. A RIFF WAV file has: 4 bytes "RIFF" + 4 bytes size + 4 bytes "WAVE"
    // + 4 bytes "fmt " + 4 bytes fmt chunk size + fmt_size bytes of fmt data.
    // The data chunk starts at offset 20 + fmt_chunk_size.
    let fmt_chunk_size = u32_at(&plain_bytes, 16) as usize;
    let data_offset = 20 + fmt_chunk_size;

    // Insert a 4-byte 'PAD ' chunk between the fmt chunk and data.
    let mut with_pad = plain_bytes[..data_offset].to_vec();
    with_pad.extend_from_slice(b"PAD ");
    with_pad.extend_from_slice(&4u32.to_le_bytes());
    with_pad.extend_from_slice(&[0u8; 4]);
    with_pad.extend_from_slice(&plain_bytes[data_offset..]);
    let riff_size = u32_at(&with_pad, 4) + 12;
    with_pad[4..8].copy_from_slice(&riff_size.to_le_bytes());

    let padded = temp_path("pad-source");
    std::fs::write(&padded, &with_pad).unwrap();
    let (_, padded_pcm) = demux_file(&padded);
    assert_eq!(padded_pcm, pcm);

    let remuxed = temp_path("pad-remux");
    mux_to_file(&mut WavMuxer::new(), &remuxed, &padded_pcm);
    assert_eq!(std::fs::read(&remuxed).unwrap(), plain_bytes);

    for path in [&plain, &padded, &remuxed] {
        let _ = std::fs::remove_file(path);
    }
}

// --- WAVEFORMATEXTENSIBLE channel masks -------------------------------------

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

fn layout_params(layout: ChannelLayout, sample_rate: u32) -> CodecParameters {
    let mut params = CodecParameters::new(CodecId::PcmS16le, MediaType::Audio);
    params.sample_rate = sample_rate;
    params.sample_format = SampleFormat::S16;
    params.block_align = layout.nb_channels as u32 * 2;
    params.channel_layout = layout;
    params.bits_per_coded_sample = 16;
    params
}

/// Mux one packet, then demux the file back. Returns the raw file, the
/// demuxed layout and the demuxed PCM.
fn mux_params_round_trip(params: CodecParameters, pcm: &[u8]) -> (Vec<u8>, ChannelLayout, Vec<u8>) {
    let path = temp_path("layout");
    let stream = Stream::new(0, params);
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));
    let mut muxer = WavMuxer::new();
    muxer.write_header(&mut io, &[stream]).unwrap();
    let mut pkt = Packet::new();
    pkt.data = Buffer::from_slice(pcm);
    muxer.write_packet(&mut io, &pkt).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    drop(io);

    let bytes = std::fs::read(&path).unwrap();
    let (header, demuxed) = demux_file(&path);
    let _ = std::fs::remove_file(&path);
    (
        bytes,
        header.streams[0].codec_params.channel_layout.clone(),
        demuxed,
    )
}

#[test]
fn extensible_channel_masks_round_trip() {
    for layout in [
        ChannelLayout::surround_5_1(),
        ChannelLayout::from_wav_channel_mask(0x60F), // 5.1(side)
        ChannelLayout::surround_7_1(),
        ChannelLayout::from_wav_channel_mask(0x33), // quad
        ChannelLayout::from_wav_channel_mask(0xF),  // 3.1, non-standard mask
    ] {
        let block_align = layout.nb_channels as usize * 2;
        let pcm = vec![0u8; block_align * 16];
        let params = layout_params(layout.clone(), 48000);
        let (_, demuxed_layout, demuxed) = mux_params_round_trip(params, &pcm);
        assert_eq!(demuxed_layout, layout, "layout round trip of {layout}");
        assert_eq!(demuxed, pcm, "pcm round trip of {layout}");
    }
}

#[test]
fn extensible_fmt_writes_channel_mask() {
    let pcm = vec![0u8; 12 * 10];

    // 5.1 (back) writes mask 0x3F.
    let (bytes, layout, _) =
        mux_params_round_trip(layout_params(ChannelLayout::surround_5_1(), 48000), &pcm);
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(u32_at(&bytes, 16), 40); // WAVEFORMATEXTENSIBLE chunk size
    assert_eq!(u16_at(&bytes, 20), 0xFFFE); // wFormatTag
    assert_eq!(u16_at(&bytes, 36), 22); // cbSize
    assert_eq!(u32_at(&bytes, 40), 0x3F); // dwChannelMask
    assert_eq!(layout, ChannelLayout::surround_5_1());

    // 5.1(side) writes its own mask and demuxes back to it.
    let (bytes, layout, _) = mux_params_round_trip(
        layout_params(ChannelLayout::from_wav_channel_mask(0x60F), 48000),
        &pcm,
    );
    assert_eq!(u32_at(&bytes, 40), 0x60F);
    assert_eq!(layout.to_string(), "5.1(side)");

    // 7.1 writes mask 0x63F.
    let (bytes, layout, _) =
        mux_params_round_trip(layout_params(ChannelLayout::surround_7_1(), 48000), &pcm);
    assert_eq!(u32_at(&bytes, 40), 0x63F);
    assert_eq!(layout, ChannelLayout::surround_7_1());
}

#[test]
fn extensible_is_used_for_high_sample_rate_and_deep_pcm() {
    // 96 kHz stereo: ff_put_wav_header() switches to WAVEFORMATEXTENSIBLE.
    let (bytes, layout, _) =
        mux_params_round_trip(layout_params(ChannelLayout::stereo(), 96000), &[0u8; 32]);
    assert_eq!(u32_at(&bytes, 16), 40);
    assert_eq!(u32_at(&bytes, 40), 0x3); // stereo mask
    assert_eq!(layout, ChannelLayout::stereo());

    // 24-bit stereo PCM at 48 kHz is extensible too.
    let mut params = layout_params(ChannelLayout::stereo(), 48000);
    params.codec_id = CodecId::PcmS24le;
    params.bits_per_coded_sample = 24;
    let (bytes, layout, _) = mux_params_round_trip(params, &[0u8; 60]);
    assert_eq!(u32_at(&bytes, 16), 40);
    assert_eq!(layout, ChannelLayout::stereo());

    // IEEE float keeps WAVEFORMATEX even at 32 bits, with the zero cbSize
    // ff_put_wav_header() writes for every non-PCM codec.
    let mut params = layout_params(ChannelLayout::stereo(), 48000);
    params.codec_id = CodecId::PcmF32le;
    params.sample_format = SampleFormat::Flt;
    params.bits_per_coded_sample = 32;
    let (bytes, _, _) = mux_params_round_trip(params, &[0u8; 64]);
    assert_eq!(u32_at(&bytes, 16), 18);
}
#[test]
fn mux_without_bext_metadata_writes_no_bext() {
    use crate::test_util::find_bext_chunk;

    let pcm = test_pcm();
    let plain_path = temp_path("plain-cmp");
    mux_to_file(&mut WavMuxer::new(), &plain_path, &pcm);

    let meta_path = temp_path("meta-only");
    let mut muxer = WavMuxer::new();
    muxer.set_metadata("title", "Example").unwrap();
    mux_to_file(&mut muxer, &meta_path, &pcm);

    let plain = std::fs::read(&plain_path).unwrap();
    let with_meta = std::fs::read(&meta_path).unwrap();
    assert!(find_bext_chunk(&with_meta).is_none());
    // Metadata that is not a raw bext leaves the output untouched.
    assert_eq!(plain, with_meta);

    let _ = std::fs::remove_file(&plain_path);
    let _ = std::fs::remove_file(&meta_path);
}

#[test]
fn malformed_bext_raw_is_rejected() {
    let path = temp_path("bad-bext");
    let mut io = BufferedIo::new(Box::new(FileIo::create(path.to_str().unwrap()).unwrap()));

    for value in ["zz", "00", "bext00000001"] {
        let stream = Stream::new(0, test_params());
        let mut muxer = WavMuxer::new();
        muxer.set_metadata(BEXT_RAW_KEY, value).unwrap();
        assert_eq!(
            muxer.write_header(&mut io, &[stream]).unwrap_err(),
            Error::InvalidData,
            "{value}"
        );
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn bext_roundtrip_rifx_is_byte_identical() {
    use crate::test_util::bext_payload;

    fn be_u16(v: u16) -> [u8; 2] {
        v.to_be_bytes()
    }
    fn be_u32(v: u32) -> [u8; 4] {
        v.to_be_bytes()
    }
    fn riff_chunk_be(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(id);
        out.extend_from_slice(&be_u32(payload.len() as u32));
        out.extend_from_slice(payload);
        if !payload.len().is_multiple_of(2) {
            out.push(0);
        }
        out
    }
    fn find_bext_chunk_be(bytes: &[u8]) -> Option<Vec<u8>> {
        let pos = bytes.windows(4).position(|w| w == b"bext")?;
        let size = u32::from_be_bytes(bytes.get(pos + 4..pos + 8)?.try_into().ok()?) as usize;
        let end = pos + 8 + size + (size & 1);
        bytes.get(pos..end).map(|s| s.to_vec())
    }

    let payload = bext_payload();
    assert!(!payload.len().is_multiple_of(2));

    // Build a RIFX (big-endian) WAV with a bext chunk.
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&be_u16(1)); // PCM
    fmt.extend_from_slice(&be_u16(2)); // channels
    fmt.extend_from_slice(&be_u32(48000));
    fmt.extend_from_slice(&be_u32(192_000));
    fmt.extend_from_slice(&be_u16(4)); // block align
    fmt.extend_from_slice(&be_u16(16)); // bits per sample

    let pcm: Vec<u8> = (0..4096u16)
        .flat_map(|i| {
            let s = i as i16;
            let neg = -s;
            [s.to_be_bytes(), neg.to_be_bytes()].into_iter().flatten()
        })
        .collect();

    let fmt_chunk = riff_chunk_be(b"fmt ", &fmt);
    let mut bext_chunk = riff_chunk_be(b"bext", &payload);
    // use a non-zero pad byte to prove verbatim preservation (payload is odd)
    if !payload.len().is_multiple_of(2) {
        *bext_chunk.last_mut().unwrap() = 0xAB;
    }
    let data_chunk = riff_chunk_be(b"data", &pcm);

    let mut body = Vec::new();
    body.extend_from_slice(&fmt_chunk);
    body.extend_from_slice(&bext_chunk);
    body.extend_from_slice(&data_chunk);

    let mut src = Vec::new();
    src.extend_from_slice(b"RIFX");
    src.extend_from_slice(&be_u32((4 + body.len()) as u32));
    src.extend_from_slice(b"WAVE");
    src.extend_from_slice(&body);

    let in_path = temp_path("bext-rifx-in");
    std::fs::write(&in_path, &src).unwrap();
    let (header, demuxed) = demux_file(&in_path);
    assert_eq!(demuxed, pcm);
    assert_eq!(header.metadata.get("description"), Some("Broadcast test"));

    // The stored raw chunk must be a valid RIFX chunk (BE size field).
    let raw = crate::decode_hex(header.metadata.get(BEXT_RAW_KEY).unwrap()).unwrap();
    let raw_size = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    assert_eq!(&raw[..4], b"bext");
    assert_eq!(raw_size, payload.len());
    assert_eq!(raw.len(), 8 + raw_size + (raw_size & 1));

    let out_path = temp_path("bext-rifx-out");
    let mut muxer = WavMuxer::new();
    for (key, value) in header.metadata.iter() {
        muxer.set_metadata(key, value).unwrap();
    }
    mux_to_file_params(&mut muxer, &out_path, test_params_be(), &demuxed);

    let out = std::fs::read(&out_path).unwrap();
    let src_bext = find_bext_chunk_be(&src).unwrap();
    let out_bext = find_bext_chunk_be(&out).unwrap();
    assert_eq!(out_bext, src_bext);
    assert_eq!(*out_bext.last().unwrap(), 0xAB);

    // Size field in the output must be big-endian for RIFX.
    let out_size =
        u32::from_be_bytes([out_bext[4], out_bext[5], out_bext[6], out_bext[7]]) as usize;
    assert_eq!(out_size, payload.len());

    let (header2, pcm2) = demux_file(&out_path);
    assert_eq!(pcm2, pcm);
    assert_eq!(header2.metadata.get("time_reference"), Some("123456789"));

    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);
}
