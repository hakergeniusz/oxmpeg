//! Unit and conformance tests for the ASF demuxer.
//!
//! The synthetic tests build a minimal ASF file byte by byte (Header Object
//! with File and Stream Properties, Data Object with three packets, Simple
//! Index Object) so they run without external samples.  The conformance tests
//! generate WMA/WMV files with the local `ffmpeg` when it has the encoders and
//! compare every packet (stream, pts, dts, size, Adler-32) against
//! `ffmpeg -c copy -f framecrc -`, the same bitexact comparison the AVI FATE
//! tests use.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::guid::{
    ASF_AUDIO_STREAM, ASF_DATA_HEADER, ASF_EXTENDED_CONTENT_HEADER, ASF_FILE_HEADER, ASF_HEADER,
    ASF_SIMPLE_INDEX_HEADER, ASF_STREAM_HEADER,
};
use adler2::Adler32;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::{PROBE_SCORE_MAX, ProbeData, SeekFlags};
use oxmpeg_format::registry::{demuxers, find_demuxer_by_name};

use super::*;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn temp_path(name: &str) -> PathBuf {
    let dir = std::env::var("TMPDIR").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(dir).join(format!(
        "oxmpeg_asf_{}_{}_{}",
        std::process::id(),
        name,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    ))
}

fn object(g: Guid, body: &[u8]) -> Vec<u8> {
    let mut o = Vec::with_capacity(24 + body.len());
    o.extend_from_slice(&g);
    o.extend_from_slice(&((body.len() + 24) as u64).to_le_bytes());
    o.extend_from_slice(body);
    o
}

fn wav_header(tag: u16, channels: u16, sample_rate: u32, bits: u16) -> Vec<u8> {
    let block_align = channels * bits.div_ceil(8);
    let byte_rate = sample_rate * u32::from(block_align);
    let mut w = Vec::new();
    w.extend_from_slice(&tag.to_le_bytes());
    w.extend_from_slice(&channels.to_le_bytes());
    w.extend_from_slice(&sample_rate.to_le_bytes());
    w.extend_from_slice(&byte_rate.to_le_bytes());
    w.extend_from_slice(&block_align.to_le_bytes());
    w.extend_from_slice(&bits.to_le_bytes());
    w.extend_from_slice(&0u16.to_le_bytes()); // cbSize
    w
}

/// Payload of one ASF data packet, with the replicated-data field carrying
/// the media object size and timestamp (what FFmpeg's muxer writes for a
/// single-payload packet).
fn asf_packet(timestamp: u32, payload: &[u8], packet_len: usize, key: bool) -> Vec<u8> {
    let mut p = Vec::new();
    p.push(0x00); // flags: no ECC, single payload, default length, no padding
    p.push(0x01); // property: replicated-data length field is a byte
    p.extend_from_slice(&timestamp.to_le_bytes()); // packet timestamp
    p.extend_from_slice(&0u16.to_le_bytes()); // duration
    p.push(if key { 0x81 } else { 0x01 }); // stream number 1 (+ key flag)
    p.push(8); // replicated-data size
    p.extend_from_slice(&(payload.len() as u32).to_le_bytes()); // media object size
    p.extend_from_slice(&timestamp.to_le_bytes()); // media object timestamp
    p.extend_from_slice(payload);
    p.resize(packet_len, 0); // padding
    p
}

/// A minimal WMA-in-ASF file: one WMAv2 audio stream, three 32-byte packets
/// at 0/100/200 ms, followed by a Simple Index Object.
fn make_wma_asf() -> (Vec<u8>, Vec<Vec<u8>>) {
    let payloads: Vec<Vec<u8>> = (0..3).map(|i| vec![0xA0 + i as u8; 32]).collect();
    let packet_len = 18 + 32;

    // File Properties Object.
    let mut fp = Vec::new();
    fp.extend_from_slice(&[0u8; 16]); // file id
    fp.extend_from_slice(&0u64.to_le_bytes()); // file size (unknown)
    fp.extend_from_slice(&0u64.to_le_bytes()); // creation time
    fp.extend_from_slice(&3u64.to_le_bytes()); // number of packets
    fp.extend_from_slice(&3_000_000u64.to_le_bytes()); // play time: 300 ms in 100ns
    fp.extend_from_slice(&0u64.to_le_bytes()); // send time
    fp.extend_from_slice(&0u32.to_le_bytes()); // preroll
    fp.extend_from_slice(&0u32.to_le_bytes()); // ignore
    fp.extend_from_slice(&0x02u32.to_le_bytes()); // flags: seekable
    fp.extend_from_slice(&(packet_len as u32).to_le_bytes()); // min packet size
    fp.extend_from_slice(&(packet_len as u32).to_le_bytes()); // max packet size
    fp.extend_from_slice(&64_000u32.to_le_bytes()); // max bitrate

    // Stream Properties Object for a WMAv2 stream.
    let wav = wav_header(0x0161, 1, 8000, 16);
    let mut sp = Vec::new();
    sp.extend_from_slice(&ASF_AUDIO_STREAM);
    sp.extend_from_slice(&[0u8; 16]); // error correction type
    sp.extend_from_slice(&0u64.to_le_bytes()); // time offset
    sp.extend_from_slice(&(wav.len() as u32).to_le_bytes()); // type-specific size
    sp.extend_from_slice(&0u32.to_le_bytes()); // error correction data size
    sp.extend_from_slice(&1u16.to_le_bytes()); // stream id
    sp.extend_from_slice(&0u32.to_le_bytes()); // reserved
    sp.extend_from_slice(&wav);

    // Extended Content Description Object with a title.
    let title = "Synthetic ASF";
    let title_utf16: Vec<u8> = title
        .encode_utf16()
        .flat_map(|c| c.to_le_bytes())
        .chain([0, 0])
        .collect();
    let mut ecd = Vec::new();
    ecd.extend_from_slice(&1u16.to_le_bytes()); // descriptor count
    let name: Vec<u8> = "WM/AlbumTitle"
        .encode_utf16()
        .flat_map(|c| c.to_le_bytes())
        .collect();
    ecd.extend_from_slice(&(name.len() as u16).to_le_bytes());
    ecd.extend_from_slice(&name);
    ecd.extend_from_slice(&0u16.to_le_bytes()); // value type: Unicode
    ecd.extend_from_slice(&(title_utf16.len() as u16).to_le_bytes());
    ecd.extend_from_slice(&title_utf16);

    let header_body = [
        object(ASF_FILE_HEADER, &fp),
        object(ASF_STREAM_HEADER, &sp),
        object(ASF_EXTENDED_CONTENT_HEADER, &ecd),
    ]
    .concat();
    // Header Object body: object count, reserved bytes, then the objects.
    let mut header_obj_body = Vec::new();
    header_obj_body.extend_from_slice(&3u32.to_le_bytes());
    header_obj_body.extend_from_slice(&[0x01, 0x02]);
    header_obj_body.extend_from_slice(&header_body);
    let header_obj = object(ASF_HEADER, &header_obj_body);

    // Data Object.
    let mut data_body = Vec::new();
    data_body.extend_from_slice(&[0u8; 16]); // file id
    data_body.extend_from_slice(&3u64.to_le_bytes()); // total data packets
    data_body.extend_from_slice(&0x0101u16.to_le_bytes()); // reserved
    for (i, payload) in payloads.iter().enumerate() {
        data_body.extend_from_slice(&asf_packet(100 * i as u32, payload, packet_len, true));
    }
    let data_obj = object(ASF_DATA_HEADER, &data_body);

    // Simple Index Object: itime = 10000 so entry i has pts i.
    let mut idx = Vec::new();
    idx.extend_from_slice(&[0u8; 16]); // file id
    idx.extend_from_slice(&10_000u64.to_le_bytes()); // index time
    idx.extend_from_slice(&1u32.to_le_bytes()); // index type + reserved
    idx.extend_from_slice(&3u32.to_le_bytes()); // entry count
    for i in 0..3u32 {
        idx.extend_from_slice(&i.to_le_bytes()); // packet number
        idx.extend_from_slice(&1u16.to_le_bytes()); // packet count
    }
    let index_obj = object(ASF_SIMPLE_INDEX_HEADER, &idx);

    let mut file = header_obj;
    file.extend_from_slice(&data_obj);
    file.extend_from_slice(&index_obj);
    (file, payloads)
}

fn write_temp(name: &str, bytes: &[u8]) -> PathBuf {
    let path = temp_path(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn read_all_packets(input: &mut InputContext) -> Vec<Packet> {
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => packets.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet failed: {e}"),
        }
    }
    packets
}

// ---------------------------------------------------------------------------
// Registration and probe
// ---------------------------------------------------------------------------

#[test]
fn registered_as_asf() {
    assert!(find_demuxer_by_name("asf").is_some());
    assert!(demuxers().any(|d| d.descriptor().name == "asf"));
}

#[test]
fn probe_matches_asf_header_guid() {
    let factory = find_demuxer_by_name("asf").unwrap();
    let data = ProbeData {
        filename: "x.wma",
        buf: &ASF_HEADER,
    };
    assert_eq!(factory.probe(&data), PROBE_SCORE_MAX);

    let mut wrong = ASF_HEADER;
    wrong[0] ^= 0xff;
    let data = ProbeData {
        filename: "x.wma",
        buf: &wrong,
    };
    assert_eq!(factory.probe(&data), 0);

    let data = ProbeData {
        filename: "x.wma",
        buf: &ASF_HEADER[..8],
    };
    assert_eq!(factory.probe(&data), 0);
}

// ---------------------------------------------------------------------------
// Synthetic file: header fields, packets, seeking
// ---------------------------------------------------------------------------

#[test]
fn demuxes_synthetic_wma_file() {
    let (file, payloads) = make_wma_asf();
    let path = write_temp("synthetic.wma", &file);
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();

    assert_eq!(input.format_name(), "asf");
    assert_eq!(input.nb_streams(), 1);
    let st = input.stream(0).unwrap();
    assert_eq!(st.codec_params.codec_id, CodecId::Wmav2);
    assert_eq!(st.codec_params.media_type, MediaType::Audio);
    assert_eq!(st.codec_params.sample_rate, 8000);
    assert_eq!(st.codec_params.channel_layout.nb_channels, 1);
    assert_eq!(st.time_base, Rational::new(1, 1000));
    assert_eq!(st.duration, 300);
    assert_eq!(input.duration, 300_000);
    // WM/AlbumTitle is converted to the generic "album" key.
    assert_eq!(input.metadata.get("WM/AlbumTitle"), Some("Synthetic ASF"));
    assert_eq!(input.metadata.get("album"), Some("Synthetic ASF"));

    let packets = read_all_packets(&mut input);
    assert_eq!(packets.len(), 3);
    for (i, (pkt, payload)) in packets.iter().zip(payloads.iter()).enumerate() {
        assert_eq!(pkt.stream_index, 0);
        assert_eq!(pkt.data.data(), payload.as_slice());
        assert_eq!(pkt.dts, 100 * i as i64);
        assert_eq!(pkt.pts, 100 * i as i64);
        assert!(pkt.flags.contains(oxmpeg_core::packet::PacketFlags::KEY));
    }

    let _ = std::fs::remove_file(path);
}

#[test]
fn seeks_with_simple_index() {
    let (file, _) = make_wma_asf();
    let path = write_temp("seek.wma", &file);
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();

    // Index entry i has pts i; a backward seek to 1 lands on entry 1, i.e.
    // the second packet (dts 100).
    input.seek(0, 1, SeekFlags::BACKWARD).expect("index seek");
    let pkt = input.read_packet().unwrap();
    assert_eq!(pkt.dts, 100);
    assert_eq!(pkt.data.data()[0], 0xA1);

    // Seeking to 0 rewinds to the start of the data object.
    input.seek(0, 0, SeekFlags::BACKWARD).unwrap();
    let pkt = input.read_packet().unwrap();
    assert_eq!(pkt.dts, 0);

    // A byte seek is advertised and works.
    assert!(input.byte_seek_size().is_some_and(|size| size > 0));

    let _ = std::fs::remove_file(path);
}

#[test]
fn rejects_truncated_header() {
    let (mut file, _) = make_wma_asf();
    file.truncate(40);
    let path = write_temp("truncated.wma", &file);
    // Probe needs 16 bytes of the ASF GUID, which are present; the header
    // parse then hits EOF.
    let res = InputContext::open(path.to_str().unwrap());
    assert!(res.is_err());
    let _ = std::fs::remove_file(path);
}

#[test]
fn converts_year_metadata_to_date() {
    use oxmpeg_core::metadata::Metadata;

    let mut meta = Metadata::new();
    meta.set("Year", "2005");
    super::tags::convert_metadata(&mut meta);
    assert_eq!(meta.get("Year"), Some("2005"));
    assert_eq!(meta.get("date"), Some("2005"));
}

// ---------------------------------------------------------------------------
// Conformance against ffmpeg-generated WMA/WMV files
// ---------------------------------------------------------------------------

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn has_encoder(name: &str) -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains(name))
        .unwrap_or(false)
}

/// Generate a file with ffmpeg; returns false when the encoder is missing.
fn generate(path: &Path, args: &[&str]) -> bool {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-y"])
        .args(args)
        .arg(path)
        .output();
    match out {
        Ok(o) => o.status.success(),
        Err(_) => false,
    }
}

#[derive(Debug, PartialEq)]
struct Pkt {
    stream: usize,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    crc: u32,
}

fn adler32(data: &[u8]) -> u32 {
    // FFmpeg's av_adler32_update(0, ...): s1 = s2 = 0.
    let mut hasher = Adler32::from_checksum(0);
    hasher.write_slice(data);
    hasher.checksum()
}

fn oxmpeg_packets(path: &Path) -> Vec<Pkt> {
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    read_all_packets(&mut input)
        .into_iter()
        .map(|p| Pkt {
            stream: p.stream_index,
            pts: (p.pts != i64::MIN).then_some(p.pts),
            dts: (p.dts != i64::MIN).then_some(p.dts),
            size: p.data.size(),
            crc: adler32(p.data.data()),
        })
        .collect()
}

fn ffmpeg_packets(path: &Path) -> Vec<Pkt> {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-bitexact",
            "-i",
            path.to_str().unwrap(),
            "-c",
            "copy",
            "-f",
            "framecrc",
            "-",
        ])
        .output()
        .expect("failed to run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            // stream, dts, pts, duration, size, crc
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            assert!(fields.len() >= 6, "malformed framecrc line: {line}");
            let opt = |v: &str| -> Option<i64> {
                if v == "NOPTS" {
                    None
                } else {
                    Some(v.parse().unwrap())
                }
            };
            Pkt {
                stream: fields[0].parse().unwrap(),
                dts: opt(fields[1]),
                pts: opt(fields[2]),
                size: fields[4].parse().unwrap(),
                crc: u32::from_str_radix(fields[5].trim_start_matches("0x"), 16).unwrap(),
            }
        })
        .collect()
}

fn compare_with_ffmpeg(name: &str, generate_args: &[&str]) {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg not available");
        return;
    }
    let path = temp_path(name);
    if !generate(&path, generate_args) {
        eprintln!("SKIP: ffmpeg could not generate {name}");
        let _ = std::fs::remove_file(path);
        return;
    }
    let expected = ffmpeg_packets(&path);
    let actual = oxmpeg_packets(&path);
    assert!(
        !expected.is_empty(),
        "ffmpeg produced no packets for {name}"
    );
    assert_eq!(
        actual.len(),
        expected.len(),
        "packet count mismatch for {name}"
    );
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(a, e, "packet {i} differs for {name}");
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn wma_matches_ffmpeg_packets() {
    if !has_encoder("wmav2") {
        eprintln!("SKIP: ffmpeg has no wmav2 encoder");
        return;
    }
    compare_with_ffmpeg(
        "gen.wma",
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:a",
            "wmav2",
            "-b:a",
            "64k",
        ],
    );
}

#[test]
fn wma1_matches_ffmpeg_packets() {
    if !has_encoder("wmav1") {
        eprintln!("SKIP: ffmpeg has no wmav1 encoder");
        return;
    }
    compare_with_ffmpeg(
        "gen1.wma",
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:a",
            "wmav1",
        ],
    );
}

#[test]
fn wmv_matches_ffmpeg_packets() {
    if !has_encoder("wmv2") {
        eprintln!("SKIP: ffmpeg has no wmv2 encoder");
        return;
    }
    compare_with_ffmpeg(
        "gen.wmv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=160x120:rate=10",
            "-c:v",
            "wmv2",
            "-g",
            "5",
        ],
    );
}

#[test]
fn wmv1_matches_ffmpeg_packets() {
    if !has_encoder("wmv1") {
        eprintln!("SKIP: ffmpeg has no wmv1 encoder");
        return;
    }
    compare_with_ffmpeg(
        "gen1.wmv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=160x120:rate=10",
            "-c:v",
            "wmv1",
            "-g",
            "5",
        ],
    );
}

#[test]
fn muxed_audio_video_matches_ffmpeg_packets() {
    if !has_encoder("wmv2") || !has_encoder("wmav2") {
        eprintln!("SKIP: ffmpeg has no wmv2/wmav2 encoder");
        return;
    }
    compare_with_ffmpeg(
        "gen_av.wmv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:v",
            "wmv2",
            "-g",
            "5",
            "-c:a",
            "wmav2",
            "-b:a",
            "64k",
        ],
    );
}

/// Seek into a generated WMV through the Simple Index Object and check that
/// playback continues from a keyframe at or before the target.
#[test]
fn seeks_generated_wmv_with_simple_index() {
    if !has_encoder("wmv2") {
        eprintln!("SKIP: ffmpeg has no wmv2 encoder");
        return;
    }
    let path = temp_path("seek_gen.wmv");
    if !generate(
        &path,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=160x120:rate=10",
            "-c:v",
            "wmv2",
            "-g",
            "5",
        ],
    ) {
        eprintln!("SKIP: ffmpeg could not generate the seek sample");
        let _ = std::fs::remove_file(path);
        return;
    }
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let target = 1000; // 1 s in the 1/1000 stream time base
    input
        .seek(0, target, SeekFlags::BACKWARD)
        .expect("seek with simple index");
    let first = input.read_packet().unwrap();
    assert!(
        first.flags.contains(oxmpeg_core::packet::PacketFlags::KEY),
        "seek must land on a keyframe"
    );
    assert!(
        first.pts <= target,
        "seek went past the target: {}",
        first.pts
    );
    let mut last_dts = first.dts;
    loop {
        match input.read_packet() {
            Ok(p) => {
                assert!(p.dts >= last_dts, "dts not monotonic after seek");
                last_dts = p.dts;
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet after seek failed: {e}"),
        }
    }
    let _ = std::fs::remove_file(path);
}

fn utf16le_nul(s: &str) -> Vec<u8> {
    s.encode_utf16()
        .flat_map(|c| c.to_le_bytes())
        .chain([0, 0])
        .collect()
}

fn ext_desc_entry(name: &str, value_type: u16, value: &[u8]) -> Vec<u8> {
    let name_bytes: Vec<u8> = name.encode_utf16().flat_map(|c| c.to_le_bytes()).collect();
    let mut out = Vec::new();
    out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(&name_bytes);
    out.extend_from_slice(&value_type.to_le_bytes());
    out.extend_from_slice(&(value.len() as u16).to_le_bytes());
    out.extend_from_slice(value);
    out
}

fn make_wm_picture(picture_type: u8, mime: &str, desc: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(picture_type);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&utf16le_nul(mime));
    out.extend_from_slice(&utf16le_nul(desc));
    out.extend_from_slice(data);
    out
}

fn make_wma_asf_with_ext_desc(entries: &[Vec<u8>]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let payloads: Vec<Vec<u8>> = (0..3).map(|i| vec![0xA0 + i as u8; 32]).collect();
    let packet_len = 18 + 32;

    let mut fp = Vec::new();
    fp.extend_from_slice(&[0u8; 16]);
    fp.extend_from_slice(&0u64.to_le_bytes());
    fp.extend_from_slice(&0u64.to_le_bytes());
    fp.extend_from_slice(&3u64.to_le_bytes());
    fp.extend_from_slice(&3_000_000u64.to_le_bytes());
    fp.extend_from_slice(&0u64.to_le_bytes());
    fp.extend_from_slice(&0u32.to_le_bytes());
    fp.extend_from_slice(&0u32.to_le_bytes());
    fp.extend_from_slice(&0x02u32.to_le_bytes());
    fp.extend_from_slice(&(packet_len as u32).to_le_bytes());
    fp.extend_from_slice(&(packet_len as u32).to_le_bytes());
    fp.extend_from_slice(&64_000u32.to_le_bytes());

    let wav = wav_header(0x0161, 1, 8000, 16);
    let mut sp = Vec::new();
    sp.extend_from_slice(&ASF_AUDIO_STREAM);
    sp.extend_from_slice(&[0u8; 16]);
    sp.extend_from_slice(&0u64.to_le_bytes());
    sp.extend_from_slice(&(wav.len() as u32).to_le_bytes());
    sp.extend_from_slice(&0u32.to_le_bytes());
    sp.extend_from_slice(&1u16.to_le_bytes());
    sp.extend_from_slice(&0u32.to_le_bytes());
    sp.extend_from_slice(&wav);

    let mut ecd = Vec::new();
    ecd.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for e in entries {
        ecd.extend_from_slice(e);
    }

    let header_body = [
        object(ASF_FILE_HEADER, &fp),
        object(ASF_STREAM_HEADER, &sp),
        object(ASF_EXTENDED_CONTENT_HEADER, &ecd),
    ]
    .concat();
    let mut header_obj_body = Vec::new();
    header_obj_body.extend_from_slice(&3u32.to_le_bytes());
    header_obj_body.extend_from_slice(&[0x01, 0x02]);
    header_obj_body.extend_from_slice(&header_body);
    let header_obj = object(ASF_HEADER, &header_obj_body);

    let mut data_body = Vec::new();
    data_body.extend_from_slice(&[0u8; 16]);
    data_body.extend_from_slice(&3u64.to_le_bytes());
    data_body.extend_from_slice(&0x0101u16.to_le_bytes());
    for (i, payload) in payloads.iter().enumerate() {
        data_body.extend_from_slice(&asf_packet(100 * i as u32, payload, packet_len, true));
    }
    let data_obj = object(ASF_DATA_HEADER, &data_body);

    let mut file = header_obj;
    file.extend_from_slice(&data_obj);
    (file, payloads)
}

fn make_id3v2_tag_title(title: &str) -> Vec<u8> {
    // Minimal ID3v2.3 tag with a single TIT2 frame (ISO-8859-1 text).
    let mut payload = Vec::new();
    payload.push(0); // encoding: ISO-8859-1
    payload.extend_from_slice(title.as_bytes());

    let mut frame = Vec::new();
    frame.extend_from_slice(b"TIT2");
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(&[0, 0]); // flags
    frame.extend_from_slice(&payload);

    let mut tag = Vec::new();
    tag.extend_from_slice(b"ID3");
    tag.push(3); // version
    tag.push(0); // revision
    tag.push(0); // flags
    let size = frame.len() as u32;
    tag.push(((size >> 21) & 0x7f) as u8);
    tag.push(((size >> 14) & 0x7f) as u8);
    tag.push(((size >> 7) & 0x7f) as u8);
    tag.push((size & 0x7f) as u8);
    tag.extend_from_slice(&frame);
    tag
}

#[test]
fn wm_picture_byte_array_creates_attached_pic_stream_and_packet() {
    let picture_bytes = vec![0xFF, 0xD8, 0xFF, 0xD9]; // tiny fake jpeg
    let wm_pic = make_wm_picture(3, "image/jpeg", "cover desc", &picture_bytes);
    let entry = ext_desc_entry("WM/Picture", 1 /* ASF_BYTE_ARRAY */, &wm_pic);
    let (bytes, payloads) = make_wma_asf_with_ext_desc(&[entry]);
    let path = write_temp("wm_picture.asf", &bytes);

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        input.streams.len(),
        2,
        "expected audio + attached picture stream"
    );
    let pic_st = &input.streams[1];
    assert_eq!(pic_st.codec_params.media_type, MediaType::Video);
    assert_eq!(pic_st.codec_params.codec_id, CodecId::Mjpeg);
    assert_eq!(pic_st.time_base, Rational::new(1, 90_000));
    assert_eq!(pic_st.metadata.get("comment"), Some("Cover (front)"));
    assert_eq!(pic_st.metadata.get("title"), Some("cover desc"));

    let packets = read_all_packets(&mut input);
    assert_eq!(packets.len(), 4, "3 audio packets + 1 attached picture");
    assert_eq!(packets[0].stream_index, 1);
    assert_eq!(packets[0].pts, 0);
    assert_eq!(packets[0].dts, 0);
    assert!(
        packets[0]
            .flags
            .contains(oxmpeg_core::packet::PacketFlags::KEY)
    );
    assert_eq!(packets[0].data.data(), picture_bytes.as_slice());
    for (i, p) in packets.iter().skip(1).enumerate() {
        assert_eq!(p.stream_index, 0);
        assert_eq!(p.data.data(), payloads[i].as_slice());
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn id3_byte_array_merges_metadata() {
    let id3 = make_id3v2_tag_title("ID3 Title");
    let entry = ext_desc_entry("ID3", 1 /* ASF_BYTE_ARRAY */, &id3);
    let (bytes, _payloads) = make_wma_asf_with_ext_desc(&[entry]);
    let path = write_temp("id3_tag.asf", &bytes);

    let input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.metadata.get("title"), Some("ID3 Title"));

    let _ = std::fs::remove_file(&path);
}

#[test]
fn wm_picture_unknown_mime_is_skipped() {
    let picture_bytes = vec![1, 2, 3, 4];
    let wm_pic = make_wm_picture(3, "application/octet-stream", "x", &picture_bytes);
    let entry = ext_desc_entry("WM/Picture", 1 /* ASF_BYTE_ARRAY */, &wm_pic);
    let (bytes, payloads) = make_wma_asf_with_ext_desc(&[entry]);
    let path = write_temp("wm_picture_unknown_mime.asf", &bytes);

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        input.streams.len(),
        1,
        "unknown mime must not create picture stream"
    );
    let packets = read_all_packets(&mut input);
    assert_eq!(packets.len(), 3);
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.stream_index, 0);
        assert_eq!(p.data.data(), payloads[i].as_slice());
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn wm_picture_malformed_size_returns_invalid_data() {
    // Too-small picture payload (< 1+4+2+2).
    let bad = vec![0u8; 4];
    let entry = ext_desc_entry("WM/Picture", 1 /* ASF_BYTE_ARRAY */, &bad);
    let (bytes, _payloads) = make_wma_asf_with_ext_desc(&[entry]);
    let path = write_temp("wm_picture_bad.asf", &bytes);

    let err = match InputContext::open(path.to_str().unwrap()) {
        Ok(_) => panic!("malformed WM/Picture should fail to open"),
        Err(e) => e,
    };
    let is_invalid = matches!(err, Error::InvalidData)
        || matches!(&err, Error::Context { source, .. } if matches!(source.as_ref(), Error::InvalidData));
    assert!(
        is_invalid,
        "malformed WM/Picture should be InvalidData, got {err:?}"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn wm_picture_desc_padding_does_not_corrupt_picture_bytes() {
    // Regression: desc budget can be larger than the NUL-terminated string.
    // The padding bytes must be skipped so picture bytes are read at the
    // correct offset (FFmpeg's avio_get_str16le consumes only the string).
    let picture_bytes = vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A]; // fake png header
    let mut wm_pic = Vec::new();
    wm_pic.push(3); // front cover
    wm_pic.extend_from_slice(&(picture_bytes.len() as u32).to_le_bytes());
    wm_pic.extend_from_slice(&utf16le_nul("image/png"));
    // description "x" + NUL, then 6 bytes of padding still inside desc budget
    wm_pic.extend_from_slice(&utf16le_nul("x"));
    wm_pic.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]);
    wm_pic.extend_from_slice(&picture_bytes);

    let entry = ext_desc_entry("WM/Picture", 1 /* ASF_BYTE_ARRAY */, &wm_pic);
    let (bytes, _payloads) = make_wma_asf_with_ext_desc(&[entry]);
    let path = write_temp("wm_picture_desc_padding.asf", &bytes);

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.streams.len(), 2, "expected audio + attached picture");
    let pic_st = &input.streams[1];
    assert_eq!(pic_st.codec_params.codec_id, CodecId::Png);
    assert_eq!(pic_st.metadata.get("title"), Some("x"));

    let packets = read_all_packets(&mut input);
    let pic_pkt = packets
        .iter()
        .find(|p| p.stream_index == 1)
        .expect("picture packet present");
    assert_eq!(pic_pkt.data.data(), picture_bytes.as_slice());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn wm_picture_picsize_ge_len_returns_invalid_data() {
    // picsize claims the whole remaining budget (or more), leaving no room for desc.
    let mut wm_pic = Vec::new();
    wm_pic.push(3);
    // picsize larger than remaining len after type+picsize+mime+desc fields
    wm_pic.extend_from_slice(&100u32.to_le_bytes());
    wm_pic.extend_from_slice(&utf16le_nul("image/jpeg"));
    wm_pic.extend_from_slice(&utf16le_nul("d"));
    wm_pic.extend_from_slice(&[0u8; 4]); // too small for declared picsize
    let entry = ext_desc_entry("WM/Picture", 1 /* ASF_BYTE_ARRAY */, &wm_pic);
    let (bytes, _payloads) = make_wma_asf_with_ext_desc(&[entry]);
    let path = write_temp("wm_picture_picsize_bad.asf", &bytes);

    let err = match InputContext::open(path.to_str().unwrap()) {
        Ok(_) => panic!("picsize >= len should fail to open"),
        Err(e) => e,
    };
    let is_invalid = matches!(err, Error::InvalidData)
        || matches!(&err, Error::Context { source, .. } if matches!(source.as_ref(), Error::InvalidData));
    assert!(
        is_invalid,
        "picsize >= len should be InvalidData, got {err:?}"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn wm_picture_out_of_range_type_defaults_to_other() {
    let picture_bytes = vec![0xFF, 0xD8, 0xFF, 0xD9];
    let wm_pic = make_wm_picture(255, "image/jpeg", "cover", &picture_bytes);
    let entry = ext_desc_entry("WM/Picture", 1 /* ASF_BYTE_ARRAY */, &wm_pic);
    let (bytes, _payloads) = make_wma_asf_with_ext_desc(&[entry]);
    let path = write_temp("wm_picture_type_oob.asf", &bytes);

    let input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.streams.len(), 2);
    assert_eq!(input.streams[1].metadata.get("comment"), Some("Other"));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn id3_byte_array_parse_error_is_non_fatal() {
    // Garbage bytes that are not a valid ID3 tag should not fail demux open.
    let bad_id3 = vec![0x00, 0x01, 0x02, 0x03, 0x04, 0x05];
    let entry = ext_desc_entry("ID3", 1 /* ASF_BYTE_ARRAY */, &bad_id3);
    let (bytes, payloads) = make_wma_asf_with_ext_desc(&[entry]);
    let path = write_temp("id3_bad.asf", &bytes);

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    // No ID3 metadata merged, but the file still opens and packets read fine.
    assert_eq!(input.metadata.get("title"), None);
    let packets = read_all_packets(&mut input);
    assert_eq!(packets.len(), 3);
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.stream_index, 0);
        assert_eq!(p.data.data(), payloads[i].as_slice());
    }
    let _ = std::fs::remove_file(&path);
}

// ---------------------------------------------------------------------------
// Aspect ratio (issue #414): AspectRatioX/Y -> sample_aspect_ratio
// ---------------------------------------------------------------------------

fn video_stream_properties(stream_id: u16, width: u32, height: u32) -> Vec<u8> {
    // BITMAPINFOHEADER as ASF stores it (51 bytes read by asf_read_stream_properties).
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&width.to_le_bytes()); // window width
    fmt.extend_from_slice(&height.to_le_bytes()); // window height
    fmt.push(0u8); // reserved
    fmt.extend_from_slice(&0u16.to_le_bytes()); // size
    fmt.extend_from_slice(&40u32.to_le_bytes()); // biSize
    fmt.extend_from_slice(&width.to_le_bytes());
    fmt.extend_from_slice(&height.to_le_bytes());
    fmt.extend_from_slice(&1u16.to_le_bytes()); // planes
    fmt.extend_from_slice(&24u16.to_le_bytes()); // bitcount
    fmt.extend_from_slice(&u32::from_le_bytes(*b"WMV2").to_le_bytes()); // compression
    fmt.extend_from_slice(&[0u8; 20]); // rest of BITMAPINFOHEADER

    let mut sp = Vec::new();
    sp.extend_from_slice(&crate::guid::ASF_VIDEO_STREAM);
    sp.extend_from_slice(&[0u8; 16]); // error correction type
    sp.extend_from_slice(&0u64.to_le_bytes()); // time offset
    sp.extend_from_slice(&(fmt.len() as u32).to_le_bytes()); // type-specific size
    sp.extend_from_slice(&0u32.to_le_bytes()); // error correction data size
    sp.extend_from_slice(&stream_id.to_le_bytes());
    sp.extend_from_slice(&0u32.to_le_bytes()); // reserved
    sp.extend_from_slice(&fmt);
    sp
}

fn file_properties(packet_len: u32, packets: u64) -> Vec<u8> {
    let mut fp = Vec::new();
    fp.extend_from_slice(&[0u8; 16]); // file id
    fp.extend_from_slice(&0u64.to_le_bytes()); // file size
    fp.extend_from_slice(&0u64.to_le_bytes()); // creation time
    fp.extend_from_slice(&packets.to_le_bytes()); // number of packets
    fp.extend_from_slice(&0u64.to_le_bytes()); // play time
    fp.extend_from_slice(&0u64.to_le_bytes()); // send time
    fp.extend_from_slice(&0u32.to_le_bytes()); // preroll
    fp.extend_from_slice(&0u32.to_le_bytes()); // ignore
    fp.extend_from_slice(&0x02u32.to_le_bytes()); // flags: seekable
    fp.extend_from_slice(&packet_len.to_le_bytes());
    fp.extend_from_slice(&packet_len.to_le_bytes());
    fp.extend_from_slice(&0u32.to_le_bytes()); // max bitrate
    fp
}

fn ext_content_desc_aspect_pairs(names_vals: &[(&str, u32)]) -> Vec<u8> {
    let mut ecd = Vec::new();
    ecd.extend_from_slice(&(names_vals.len() as u16).to_le_bytes());
    for (name, val) in names_vals {
        let name_utf16: Vec<u8> = name.encode_utf16().flat_map(|c| c.to_le_bytes()).collect();
        ecd.extend_from_slice(&(name_utf16.len() as u16).to_le_bytes());
        ecd.extend_from_slice(&name_utf16);
        ecd.extend_from_slice(&3u16.to_le_bytes()); // ASF_DWORD
        ecd.extend_from_slice(&4u16.to_le_bytes()); // value len
        ecd.extend_from_slice(&val.to_le_bytes());
    }
    ecd
}

fn metadata_aspect(stream_num: u16, pairs: &[(&str, u32)]) -> Vec<u8> {
    let mut md = Vec::new();
    md.extend_from_slice(&(pairs.len() as u16).to_le_bytes()); // record count
    for (name, val) in pairs {
        let name_utf16: Vec<u8> = name.encode_utf16().flat_map(|c| c.to_le_bytes()).collect();
        md.extend_from_slice(&0u16.to_le_bytes()); // lang list index
        md.extend_from_slice(&stream_num.to_le_bytes());
        md.extend_from_slice(&(name_utf16.len() as u16).to_le_bytes());
        md.extend_from_slice(&3u16.to_le_bytes()); // ASF_DWORD
        md.extend_from_slice(&4u32.to_le_bytes()); // value len
        md.extend_from_slice(&name_utf16);
        md.extend_from_slice(&val.to_le_bytes());
    }
    md
}

fn build_asf(header_objects: &[Vec<u8>], packet_len: usize, payloads: &[Vec<u8>]) -> Vec<u8> {
    let mut header_body: Vec<u8> = Vec::new();
    for obj in header_objects {
        header_body.extend_from_slice(obj);
    }
    let mut header_obj_body = Vec::new();
    header_obj_body.extend_from_slice(&(header_objects.len() as u32).to_le_bytes());
    header_obj_body.extend_from_slice(&[0x01, 0x02]);
    header_obj_body.extend_from_slice(&header_body);
    let header_obj = object(ASF_HEADER, &header_obj_body);

    let mut data_body = Vec::new();
    data_body.extend_from_slice(&[0u8; 16]); // file id
    data_body.extend_from_slice(&(payloads.len() as u64).to_le_bytes()); // total data packets
    data_body.extend_from_slice(&0x0101u16.to_le_bytes()); // reserved
    for (i, payload) in payloads.iter().enumerate() {
        data_body.extend_from_slice(&asf_packet(100 * i as u32, payload, packet_len, true));
    }
    let data_obj = object(ASF_DATA_HEADER, &data_body);

    let mut file = header_obj;
    file.extend_from_slice(&data_obj);
    file
}

#[test]
fn aspect_ratio_container_level_video() {
    let packet_len = 50;
    let payloads = vec![vec![0xAA; 32]];
    let fp = file_properties(packet_len as u32, 1);
    let sp = video_stream_properties(1, 320, 240);
    let ecd = ext_content_desc_aspect_pairs(&[("AspectRatioX", 4), ("AspectRatioY", 3)]);
    let file = build_asf(
        &[
            object(ASF_FILE_HEADER, &fp),
            object(ASF_STREAM_HEADER, &sp),
            object(ASF_EXTENDED_CONTENT_HEADER, &ecd),
        ],
        packet_len,
        &payloads,
    );
    let path = write_temp("aspect_container.wmv", &file);
    let input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.nb_streams(), 1);
    assert_eq!(
        input.stream(0).unwrap().sample_aspect_ratio,
        Rational::new(4, 3)
    );
}

#[test]
fn aspect_ratio_per_stream_metadata() {
    let packet_len = 50;
    let payloads = vec![vec![0xAA; 32]];
    let fp = file_properties(packet_len as u32, 1);
    let wav = wav_header(0x0161, 1, 8000, 16);
    let mut sp = Vec::new();
    sp.extend_from_slice(&ASF_AUDIO_STREAM);
    sp.extend_from_slice(&[0u8; 16]);
    sp.extend_from_slice(&0u64.to_le_bytes());
    sp.extend_from_slice(&(wav.len() as u32).to_le_bytes());
    sp.extend_from_slice(&0u32.to_le_bytes());
    sp.extend_from_slice(&1u16.to_le_bytes());
    sp.extend_from_slice(&0u32.to_le_bytes());
    sp.extend_from_slice(&wav);
    let md = metadata_aspect(1, &[("AspectRatioX", 16), ("AspectRatioY", 9)]);
    let file = build_asf(
        &[
            object(ASF_FILE_HEADER, &fp),
            object(ASF_STREAM_HEADER, &sp),
            object(crate::guid::ASF_METADATA_HEADER, &md),
        ],
        packet_len,
        &payloads,
    );
    let path = write_temp("aspect_meta.wma", &file);
    let input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        input.stream(0).unwrap().sample_aspect_ratio,
        Rational::new(16, 9)
    );
}

#[test]
fn aspect_ratio_order_independent() {
    let packet_len = 50;
    let payloads = vec![vec![0xAA; 32]];
    let fp = file_properties(packet_len as u32, 1);
    let sp = video_stream_properties(1, 320, 240);
    // Y before X
    let ecd = ext_content_desc_aspect_pairs(&[("AspectRatioY", 9), ("AspectRatioX", 16)]);
    let file = build_asf(
        &[
            object(ASF_FILE_HEADER, &fp),
            object(ASF_STREAM_HEADER, &sp),
            object(ASF_EXTENDED_CONTENT_HEADER, &ecd),
        ],
        packet_len,
        &payloads,
    );
    let path = write_temp("aspect_order.wmv", &file);
    let input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        input.stream(0).unwrap().sample_aspect_ratio,
        Rational::new(16, 9)
    );
}

#[test]
fn aspect_ratio_zero_invalid_default() {
    let packet_len = 50;
    let payloads = vec![vec![0xAA; 32]];
    let fp = file_properties(packet_len as u32, 1);
    let sp = video_stream_properties(1, 320, 240);
    let ecd = ext_content_desc_aspect_pairs(&[("AspectRatioX", 0), ("AspectRatioY", 9)]);
    let file = build_asf(
        &[
            object(ASF_FILE_HEADER, &fp),
            object(ASF_STREAM_HEADER, &sp),
            object(ASF_EXTENDED_CONTENT_HEADER, &ecd),
        ],
        packet_len,
        &payloads,
    );
    let path = write_temp("aspect_zero.wmv", &file);
    let input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        input.stream(0).unwrap().sample_aspect_ratio,
        Rational::new(0, 1)
    );
}

#[test]
fn aspect_ratio_payload_extension_0x54_overrides() {
    // Video stream with container DAR 4:3, but a packet payload extension 0x54
    // sets SAR directly to 16:9. The 0x54 value must override.
    let packet_len = 64;
    let payloads = [vec![0xBB; 16]];

    let fp = file_properties(packet_len as u32, 1);
    let sp = video_stream_properties(1, 320, 240);
    let ecd = ext_content_desc_aspect_pairs(&[("AspectRatioX", 4), ("AspectRatioY", 3)]);

    // Extended Stream Properties Object declaring payload extension 0x54 (size 2).
    let mut esp = Vec::new();
    esp.extend_from_slice(&0u64.to_le_bytes()); // start time
    esp.extend_from_slice(&0u64.to_le_bytes()); // end time
    esp.extend_from_slice(&0u32.to_le_bytes()); // data bitrate
    esp.extend_from_slice(&0u32.to_le_bytes()); // buffer size
    esp.extend_from_slice(&0u32.to_le_bytes()); // initial buffer fullness
    esp.extend_from_slice(&0u32.to_le_bytes()); // alt data bitrate
    esp.extend_from_slice(&0u32.to_le_bytes()); // alt buffer size
    esp.extend_from_slice(&0u32.to_le_bytes()); // alt initial buffer fullness
    esp.extend_from_slice(&0u32.to_le_bytes()); // max object size
    esp.extend_from_slice(&0u32.to_le_bytes()); // flags
    esp.extend_from_slice(&1u16.to_le_bytes()); // stream number
    esp.extend_from_slice(&0u16.to_le_bytes()); // stream language id index
    esp.extend_from_slice(&0u64.to_le_bytes()); // avg time per frame
    esp.extend_from_slice(&0u16.to_le_bytes()); // stream name count
    esp.extend_from_slice(&1u16.to_le_bytes()); // payload extension system count
    // payload extension: system id GUID (first byte is type 0x54), size 2, ext info len 0
    let mut sys_id = [0u8; 16];
    sys_id[0] = 0x54;
    esp.extend_from_slice(&sys_id);
    esp.extend_from_slice(&2u16.to_le_bytes()); // data size
    esp.extend_from_slice(&0u32.to_le_bytes()); // system info len

    // Build a packet with replicated data that includes the 0x54 extension bytes.
    // Replicated data: obj_size(4) + frag_timestamp(4) + ext(2 bytes for 0x54) = 10 bytes
    let mut pkt = Vec::new();
    pkt.push(0x00); // flags
    pkt.push(0x01); // property: rep data len is byte
    pkt.extend_from_slice(&0u32.to_le_bytes()); // packet timestamp
    pkt.extend_from_slice(&0u16.to_le_bytes()); // duration
    pkt.push(0x81); // stream 1, key
    pkt.push(10); // replicated data size
    pkt.extend_from_slice(&(payloads[0].len() as u32).to_le_bytes()); // media object size
    pkt.extend_from_slice(&0u32.to_le_bytes()); // media object timestamp / frag ts
    pkt.push(16); // aspect_num
    pkt.push(9); // aspect_den
    pkt.extend_from_slice(&payloads[0]);
    pkt.resize(packet_len, 0);

    let mut data_body = Vec::new();
    data_body.extend_from_slice(&[0u8; 16]); // file id
    data_body.extend_from_slice(&1u64.to_le_bytes()); // total data packets
    data_body.extend_from_slice(&0x0101u16.to_le_bytes()); // reserved
    data_body.extend_from_slice(&pkt);
    let data_obj = object(ASF_DATA_HEADER, &data_body);

    let header_objects = vec![
        object(ASF_FILE_HEADER, &fp),
        object(ASF_STREAM_HEADER, &sp),
        object(ASF_EXTENDED_CONTENT_HEADER, &ecd),
        object(crate::guid::ASF_EXT_STREAM_HEADER, &esp),
    ];
    let mut header_body: Vec<u8> = Vec::new();
    for obj in &header_objects {
        header_body.extend_from_slice(obj);
    }
    let mut header_obj_body = Vec::new();
    header_obj_body.extend_from_slice(&(header_objects.len() as u32).to_le_bytes());
    header_obj_body.extend_from_slice(&[0x01, 0x02]);
    header_obj_body.extend_from_slice(&header_body);
    let header_obj = object(ASF_HEADER, &header_obj_body);

    let mut file = header_obj;
    file.extend_from_slice(&data_obj);

    let path = write_temp("aspect_0x54.wmv", &file);
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    // After header, DAR from metadata gives 4:3.
    assert_eq!(
        input.stream(0).unwrap().sample_aspect_ratio,
        Rational::new(4, 3)
    );
    // Reading packet triggers 0x54 override to 16:9.
    let r = input.read_packet();
    let sar = input.stream(0).unwrap().sample_aspect_ratio;
    assert_eq!(
        sar,
        Rational::new(16, 9),
        "read_packet result: {:?}",
        r.err()
    );
}

// ---------------------------------------------------------------------------
// Language (RFC 1766 -> ISO 639-2) conversion
// ---------------------------------------------------------------------------

#[test]
fn rfc1766_to_iso639_2_conversions() {
    use super::tags::rfc1766_to_iso639_2;
    assert_eq!(rfc1766_to_iso639_2("en"), Some("eng".to_string()));
    assert_eq!(rfc1766_to_iso639_2("de"), Some("ger".to_string())); // BIBL, not TERM "deu"
    assert_eq!(rfc1766_to_iso639_2("fr"), Some("fre".to_string())); // BIBL, not TERM "fra"
    assert_eq!(rfc1766_to_iso639_2("zh"), Some("chi".to_string())); // BIBL, not TERM "zho"
    assert_eq!(rfc1766_to_iso639_2("bo"), Some("tib".to_string()));
    assert_eq!(rfc1766_to_iso639_2("xx"), None); // unknown code: no equivalent
    assert_eq!(rfc1766_to_iso639_2("sh"), None); // deprecated, no equivalent
}

/// Minimal WMA-in-ASF file with a Language List Object carrying `language` and
/// an extended stream header mapping stream 1 to language list entry 0, so
/// `stream_language_index < 128` and the language conversion runs.
fn make_wma_asf_with_language(language: &str) -> Vec<u8> {
    let packet_len = 18 + 32;

    // File Properties Object.
    let mut fp = Vec::new();
    fp.extend_from_slice(&[0u8; 16]); // file id
    fp.extend_from_slice(&0u64.to_le_bytes()); // file size (unknown)
    fp.extend_from_slice(&0u64.to_le_bytes()); // creation time
    fp.extend_from_slice(&3u64.to_le_bytes()); // number of packets
    fp.extend_from_slice(&3_000_000u64.to_le_bytes()); // play time: 300 ms in 100ns
    fp.extend_from_slice(&0u64.to_le_bytes()); // send time
    fp.extend_from_slice(&0u32.to_le_bytes()); // preroll
    fp.extend_from_slice(&0u32.to_le_bytes()); // ignore
    fp.extend_from_slice(&0x02u32.to_le_bytes()); // flags: seekable
    fp.extend_from_slice(&(packet_len as u32).to_le_bytes()); // min packet size
    fp.extend_from_slice(&(packet_len as u32).to_le_bytes()); // max packet size
    fp.extend_from_slice(&64_000u32.to_le_bytes()); // max bitrate

    // Stream Properties Object for a WMAv2 stream (stream id 1).
    let wav = wav_header(0x0161, 1, 8000, 16);
    let mut sp = Vec::new();
    sp.extend_from_slice(&ASF_AUDIO_STREAM);
    sp.extend_from_slice(&[0u8; 16]); // error correction type
    sp.extend_from_slice(&0u64.to_le_bytes()); // time offset
    sp.extend_from_slice(&(wav.len() as u32).to_le_bytes()); // type-specific size
    sp.extend_from_slice(&0u32.to_le_bytes()); // error correction data size
    sp.extend_from_slice(&1u16.to_le_bytes()); // stream id
    sp.extend_from_slice(&0u32.to_le_bytes()); // reserved
    sp.extend_from_slice(&wav);

    // Language List Object: one entry carrying `language` (RFC 1766, e.g. en-US).
    let lang_utf16: Vec<u8> = language
        .encode_utf16()
        .flat_map(|c| c.to_le_bytes())
        .collect();
    let mut ll = Vec::new();
    ll.extend_from_slice(&1u16.to_le_bytes()); // stream count
    ll.extend_from_slice(&[lang_utf16.len() as u8]); // language length
    ll.extend_from_slice(&lang_utf16);

    // Extended Stream Header Object: stream-num=1, stream-language-id-index=0.
    let mut es = Vec::new();
    es.extend_from_slice(&0u64.to_le_bytes()); // starttime
    es.extend_from_slice(&0u64.to_le_bytes()); // endtime
    es.extend_from_slice(&0u32.to_le_bytes()); // leak-datarate
    es.extend_from_slice(&0u32.to_le_bytes()); // bucket-datasize
    es.extend_from_slice(&0u32.to_le_bytes()); // init-bucket-fullness
    es.extend_from_slice(&0u32.to_le_bytes()); // alt-leak-datarate
    es.extend_from_slice(&0u32.to_le_bytes()); // alt-bucket-datasize
    es.extend_from_slice(&0u32.to_le_bytes()); // alt-init-bucket-fullness
    es.extend_from_slice(&0u32.to_le_bytes()); // max-object-size
    es.extend_from_slice(&0u32.to_le_bytes()); // flags
    es.extend_from_slice(&1u16.to_le_bytes()); // stream-num
    es.extend_from_slice(&0u16.to_le_bytes()); // stream-language-id-index
    es.extend_from_slice(&0u64.to_le_bytes()); // avg frametime
    es.extend_from_slice(&0u16.to_le_bytes()); // stream-name-count
    es.extend_from_slice(&0u16.to_le_bytes()); // payload-extension-system-count

    let header_body = [
        object(ASF_FILE_HEADER, &fp),
        object(ASF_STREAM_HEADER, &sp),
        object(ASF_LANGUAGE_GUID, &ll),
        object(ASF_EXT_STREAM_HEADER, &es),
    ]
    .concat();
    let mut header_obj_body = Vec::new();
    header_obj_body.extend_from_slice(&4u32.to_le_bytes());
    header_obj_body.extend_from_slice(&[0x01, 0x02]);
    header_obj_body.extend_from_slice(&header_body);
    let header_obj = object(ASF_HEADER, &header_obj_body);

    // Data Object: terminates header parsing; no packets needed for metadata.
    let mut data_body = Vec::new();
    data_body.extend_from_slice(&[0u8; 16]); // file id
    data_body.extend_from_slice(&0u64.to_le_bytes()); // total data packets
    data_body.extend_from_slice(&0x0101u16.to_le_bytes()); // reserved
    let data_obj = object(ASF_DATA_HEADER, &data_body);

    let mut file = header_obj;
    file.extend_from_slice(&data_obj);
    file
}

#[test]
fn stream_language_converted_to_iso639_2() {
    // "en-US": country code ignored, primary "en" converted to ISO 639-2/B.
    let path = write_temp("language_en.wma", &make_wma_asf_with_language("en-US"));
    let input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.format_name(), "asf");
    assert_eq!(input.nb_streams(), 1);
    let st = input.stream(0).unwrap();
    assert_eq!(st.metadata.get("language"), Some("eng"));
    let _ = std::fs::remove_file(path);

    // "de" primary tag -> "ger" (bibliographic code).
    let path = write_temp("language_de.wma", &make_wma_asf_with_language("de"));
    let input = InputContext::open(path.to_str().unwrap()).unwrap();
    let st = input.stream(0).unwrap();
    assert_eq!(st.metadata.get("language"), Some("ger"));
    let _ = std::fs::remove_file(path);
}

#[test]
fn stream_language_unknown_code_not_set() {
    // An unknown primary tag has no ISO 639-2/B equivalent, so FFmpeg leaves
    // the `language` metadata unset; Oxmpeg must do the same.
    let path = write_temp("language_xx.wma", &make_wma_asf_with_language("xx"));
    let input = InputContext::open(path.to_str().unwrap()).unwrap();
    let st = input.stream(0).unwrap();
    assert_eq!(st.metadata.get("language"), None);
    let _ = std::fs::remove_file(path);
}
