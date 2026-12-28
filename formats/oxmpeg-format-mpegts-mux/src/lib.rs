#![forbid(unsafe_code)]
//! MPEG-2 Transport Stream muxer, translated from FFmpeg's
//! `libavformat/mpegtsenc.c`.
//!
//! Packets are 188 bytes long and start with the 0x47 sync byte. The muxer
//! emits the mandatory PSI tables (PAT, PMT, SDT) and wraps elementary
//! stream data in PES packets with PTS/DTS and PCR where applicable.
//!
//! VBR mode of the FFmpeg muxer. By default there is one DVB service: PMT on
//! PID 0x1000, elementary streams on PIDs starting at 0x0100, PCR carried on
//! the first video stream. `Muxer::set_programs()` instead writes one service
//! per supplied [`Program`] (PAT program number, PMT PID, PCR PID and the
//! streams listed by the program), mirroring FFmpeg's `s->nb_programs` path
//! in `mpegts_init()`. For the default service, `Muxer::set_metadata()` sets
//! the SDT service name (`service_name`, falling back to `title`) and
//! provider (`service_provider`), like FFmpeg reads them from
//! `AVFormatContext->metadata`. The PSI-related muxer options
//! `mpegts_transport_stream_id`, `mpegts_original_network_id`,
//! `mpegts_service_id`, `mpegts_service_type`, `mpegts_pmt_start_pid` and
//! `tables_version` are accepted through `Muxer::set_option()`. Options such
//! as `latm`, `system_b`, `m2ts`, `nit` and `resend_headers` are not
//! available through the frozen `Muxer` trait.

mod crc;

use crc::crc32_mpeg2;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{Program, Stream};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::{debug, trace};

// ---------------------------------------------------------------------------
// Constants (libavformat/mpegts.h and mpegtsenc.c)
// ---------------------------------------------------------------------------

const TS_PACKET_SIZE: usize = 188;
const SYNC_BYTE: u8 = 0x47;
const STUFFING_BYTE: u8 = 0xFF;

const PAT_PID: u16 = 0x0000;
const SDT_PID: u16 = 0x0011;
const PMT_START_PID: u16 = 0x1000;
const START_PID: u16 = 0x0100;

const PAT_TID: u8 = 0x00;
const PMT_TID: u8 = 0x02;
const SDT_TID: u8 = 0x42;

const PCR_TIME_BASE: i64 = 27_000_000;
const SYSTEM_CLOCK_FREQUENCY_DIVISOR: i64 = 300;
const PAT_PERIOD: i64 = 2_700_000; // 100 ms in the PCR time base
const SDT_PERIOD: i64 = 13_500_000; // 500 ms in the PCR time base
/// FFmpeg's `PCR_RETRANS_TIME`: PCR retransmission interval in milliseconds
/// for a dedicated PCR PID.
const PCR_RETRANS_TIME_MS: i64 = 20;
/// PCR period of a dedicated PCR PID in the 27 MHz time base.
const PCR_ONLY_PERIOD: i64 = PCR_RETRANS_TIME_MS * PCR_TIME_BASE / 1000;
/// `FIRST_OTHER_PID` / `LAST_OTHER_PID` in FFmpeg `mpegts.h`: the range a
/// user-specified PCR PID must fall in.
const FIRST_OTHER_PID: u16 = 0x0020;
const LAST_OTHER_PID: u16 = 0x1ffa;

const DEFAULT_PES_HEADER_FREQ: usize = 16;
const DEFAULT_PES_PAYLOAD_SIZE: usize = (DEFAULT_PES_HEADER_FREQ - 1) * 184 + 170;

/// The ffmpeg CLI defaults its muxing delay to 0.7 s
/// (`fftools/ffmpeg_opt.c: o->mux_max_delay = 0.7`). Reproducing that default
/// keeps PTS/DTS and PCR values bitexact with `ffmpeg -f mpegts` output.
const CLI_MAX_DELAY_US: i64 = 700_000;
const DELAY_90K: i64 = CLI_MAX_DELAY_US * 90_000 / 1_000_000; // 63000
const MAX_AUDIO_DELAY_90K: i64 = DELAY_90K / 2; // 31500
const FIRST_PCR: i64 = CLI_MAX_DELAY_US * PCR_TIME_BASE / 1_000_000; // 18900000

const TIME_BASE_90K: Rational = Rational::new(1, 90_000);

// Stream ids (libavformat/mpegts.h)
const STREAM_ID_PRIVATE_STREAM_1: u8 = 0xBD;
const STREAM_ID_AUDIO_STREAM_0: u8 = 0xC0;
const STREAM_ID_VIDEO_STREAM_0: u8 = 0xE0;
const STREAM_ID_METADATA_STREAM: u8 = 0xFC;

// Stream types (ISO/IEC 13818-1 table 2-34)
const STREAM_TYPE_VIDEO_MPEG2: u8 = 0x02;
const STREAM_TYPE_AUDIO_MPEG1: u8 = 0x03;
const STREAM_TYPE_AUDIO_MPEG2: u8 = 0x04;
const STREAM_TYPE_PRIVATE_DATA: u8 = 0x06;
const STREAM_TYPE_AUDIO_AAC: u8 = 0x0F;
const STREAM_TYPE_VIDEO_MPEG4: u8 = 0x10;
const STREAM_TYPE_VIDEO_H264: u8 = 0x1B;
const STREAM_TYPE_VIDEO_HEVC: u8 = 0x24;

const SERVICE_DESCRIPTOR: u8 = 0x48;
const ISO_639_LANGUAGE_DESCRIPTOR: u8 = 0x0A;
const REGISTRATION_DESCRIPTOR: u8 = 0x05;
/// `format_identifier` of the DVB registration descriptor that signals AV1
/// in a private-data stream (ETSI TS 101 154).
const AV1_REGISTRATION: [u8; 4] = *b"AV01";
const DVB_EXTENSION_DESCRIPTOR: u8 = 0x7F;
/// `format_identifier` of the registration descriptor that signals Opus in
/// a private-data stream (ETSI TS 101 154).
const OPUS_REGISTRATION: [u8; 4] = *b"Opus";
/// User-defined extension descriptor tag inside the DVB extension descriptor
/// ("provisional Opus", ETSI TS 101 154).
const OPUS_EXTENSION_TAG: u8 = 0x80;
const MPEGTS_SERVICE_TYPE_DIGITAL_TV: u8 = 0x01;
const DEFAULT_PROVIDER_NAME: &str = "FFmpeg";
const DEFAULT_SERVICE_NAME: &str = "Service";

// ---------------------------------------------------------------------------
// Low-level helpers
// ---------------------------------------------------------------------------

/// Write one 188-byte transport packet and account for its size in the PCR
/// clock (FFmpeg's `write_packet()`).
fn write_ts_packet(
    io: &mut BufferedIo,
    total_size: &mut i64,
    data: &[u8; TS_PACKET_SIZE],
) -> Result<()> {
    io.write_bytes(data)?;
    *total_size = total_size.wrapping_add(TS_PACKET_SIZE as i64);
    Ok(())
}

/// Set an adaptation-field flag, creating a minimal adaptation field if one
/// is not present yet (FFmpeg's `set_af_flag()`).
fn set_af_flag(pkt: &mut [u8; TS_PACKET_SIZE], flag: u8) {
    if pkt[3] & 0x20 == 0 {
        pkt[3] |= 0x20;
        pkt[4] = 1;
        pkt[5] = 0;
    }
    pkt[5] |= flag;
}

/// Return the offset of the first payload byte (FFmpeg's
/// `get_ts_payload_start()`).
fn payload_start(pkt: &[u8; TS_PACKET_SIZE]) -> usize {
    if pkt[3] & 0x20 != 0 {
        5 + pkt[4] as usize
    } else {
        4
    }
}

/// Grow an existing adaptation field by `size` bytes (FFmpeg's `extend_af()`).
fn extend_af(pkt: &mut [u8; TS_PACKET_SIZE], size: usize) {
    pkt[4] = pkt[4].wrapping_add(size as u8);
}

/// Encode a PCR into 6 bytes (FFmpeg's `write_pcr_bits()`).
fn write_pcr_bits(buf: &mut [u8], pcr: i64) {
    let pcr_low = pcr.rem_euclid(SYSTEM_CLOCK_FREQUENCY_DIVISOR);
    let pcr_high = pcr.div_euclid(SYSTEM_CLOCK_FREQUENCY_DIVISOR) as u64;
    let pcr_low = pcr_low as u64;
    buf[0] = (pcr_high >> 25) as u8;
    buf[1] = (pcr_high >> 17) as u8;
    buf[2] = (pcr_high >> 9) as u8;
    buf[3] = (pcr_high >> 1) as u8;
    buf[4] = ((pcr_high << 7) | (pcr_low >> 8) | 0x7e) as u8;
    buf[5] = pcr_low as u8;
}

/// Encode a 33-bit PTS/DTS field into 5 bytes (FFmpeg's `write_pts()`).
fn write_pts(buf: &mut [u8], fourbits: u8, pts: i64) {
    let pts = pts as u64;
    let mut val = ((fourbits as u64) << 4) | (((pts >> 30) & 0x07) << 1) | 1;
    buf[0] = val as u8;
    val = (((pts >> 15) & 0x7fff) << 1) | 1;
    buf[1] = (val >> 8) as u8;
    buf[2] = val as u8;
    val = ((pts & 0x7fff) << 1) | 1;
    buf[3] = (val >> 8) as u8;
    buf[4] = val as u8;
}

/// Build a PSI section (table header + body + CRC), matching FFmpeg's
/// `mpegts_write_section1()`. `flags` is 0xb000 for PAT/PMT and 0xf000 for
/// SDT/NIT. FFmpeg rejects sections longer than 1024 bytes with
/// `AVERROR_INVALIDDATA`; the same limit is enforced here so an oversized
/// SDT/PMT can never silently corrupt the 12-bit section_length field.
fn build_section(tid: u8, id: u16, version: u8, flags: u16, body: &[u8]) -> Result<Vec<u8>> {
    let total_len = 3 + 5 + body.len() + 4;
    if total_len > 1024 {
        return Err(Error::InvalidData);
    }
    let mut section = Vec::with_capacity(total_len);
    section.push(tid);
    section.extend_from_slice(&(flags | (body.len() + 5 + 4) as u16).to_be_bytes());
    section.extend_from_slice(&id.to_be_bytes());
    section.push(0xc1 | (version << 1)); // current_next_indicator = 1
    section.push(0); // section_number
    section.push(0); // last_section_number
    section.extend_from_slice(body);
    let crc = crc32_mpeg2(&section);
    section.extend_from_slice(&crc.to_be_bytes());
    Ok(section)
}

/// Split a PSI section into 188-byte TS packets with a pointer field on the
/// first one (FFmpeg's `mpegts_write_section()`).
fn write_section(
    io: &mut BufferedIo,
    total_size: &mut i64,
    cc: &mut u8,
    pid: u16,
    section: &[u8],
) -> Result<()> {
    let mut offset = 0;
    let mut first = true;
    while offset < section.len() {
        let mut packet = [STUFFING_BYTE; TS_PACKET_SIZE];
        let mut q = 0;
        packet[q] = SYNC_BYTE;
        q += 1;
        let mut b = (pid >> 8) as u8 & 0x1f;
        if first {
            b |= 0x40; // payload_unit_start_indicator
        }
        packet[q] = b;
        q += 1;
        packet[q] = pid as u8;
        q += 1;
        *cc = cc.wrapping_add(1) & 0x0f;
        packet[q] = 0x10 | *cc; // payload only
        q += 1;
        if first {
            packet[q] = 0; // pointer_field
            q += 1;
        }
        let len = (TS_PACKET_SIZE - q).min(section.len() - offset);
        packet[q..q + len].copy_from_slice(&section[offset..offset + len]);
        offset += len;
        write_ts_packet(io, total_size, &packet)?;
        first = false;
    }
    Ok(())
}

/// Write a single transport packet with a PCR and no payload
/// (FFmpeg's `mpegts_insert_pcr_only_pid()`). The continuity counter does
/// not increment for adaptation-only packets (ISO/IEC 13818-1 2.4.3.3).
fn write_pcr_only_packet(
    io: &mut BufferedIo,
    total_size: &mut i64,
    pid: u16,
    pcr: i64,
) -> Result<()> {
    let mut packet = [STUFFING_BYTE; TS_PACKET_SIZE];
    packet[0] = SYNC_BYTE;
    packet[1] = (pid >> 8) as u8 & 0x1f;
    packet[2] = pid as u8;
    packet[3] = 0x20; // adaptation field only
    packet[4] = (TS_PACKET_SIZE - 5) as u8; // adaptation field length
    packet[5] = 0x10; // adaptation flags: PCR present
    write_pcr_bits(&mut packet[6..], pcr);
    write_ts_packet(io, total_size, &packet)
}

/// Encode a string the way FFmpeg's `encode_str8()` does: length-prefixed,
/// with a 0x15 UTF-8 marker when the string has multibyte characters.
fn encode_str8(s: &str) -> Result<Vec<u8>> {
    let bytes = s.as_bytes();
    if bytes.len() > 255 {
        return Err(Error::InvalidArgument);
    }
    let has_multibyte = bytes.iter().any(|&b| b >= 0x80);
    if has_multibyte {
        if bytes.len() > 254 {
            return Err(Error::InvalidArgument);
        }
        let mut out = Vec::with_capacity(bytes.len() + 2);
        out.push(bytes.len() as u8 + 1);
        out.push(0x15);
        out.extend_from_slice(bytes);
        Ok(out)
    } else {
        let mut out = Vec::with_capacity(bytes.len() + 1);
        out.push(bytes.len() as u8);
        out.extend_from_slice(bytes);
        Ok(out)
    }
}

/// FFmpeg's `get_dvb_stream_type()` for the codecs Oxmpeg can mux.
fn stream_type(codec_id: CodecId, sample_rate: u32) -> u8 {
    match codec_id {
        CodecId::Mpeg1video | CodecId::Mpeg2video => STREAM_TYPE_VIDEO_MPEG2,
        CodecId::Mpeg4 => STREAM_TYPE_VIDEO_MPEG4,
        CodecId::H264 => STREAM_TYPE_VIDEO_H264,
        CodecId::Hevc => STREAM_TYPE_VIDEO_HEVC,
        CodecId::Mp2 | CodecId::Mp3 => {
            if (1..32_000).contains(&sample_rate) {
                STREAM_TYPE_AUDIO_MPEG2
            } else {
                STREAM_TYPE_AUDIO_MPEG1
            }
        }
        CodecId::Aac => STREAM_TYPE_AUDIO_AAC,
        // AV1 has no dedicated MPEG-TS stream type: DVB signals it as a
        // private-data stream with an "AV01" registration descriptor.
        CodecId::Av1 => STREAM_TYPE_PRIVATE_DATA,
        // FFmpeg's `get_stream_type()`: Opus has no dedicated stream type.
        CodecId::Opus => STREAM_TYPE_PRIVATE_DATA,
        _ => STREAM_TYPE_PRIVATE_DATA,
    }
}

/// `channel_config_code` byte of the Opus DVB extension descriptor, mirroring
/// the Opus block of FFmpeg's `mpegts_write_pmt()`.
fn opus_channel_config_code(extradata: &[u8], channels: usize) -> u8 {
    // Tables from `mpegtsenc.c`.
    const COUPLED_STREAM_COUNTS: [u8; 9] = [1, 0, 1, 1, 2, 2, 2, 3, 3];
    const CHANNEL_MAP_A: [[u8; 8]; 8] = [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 2, 1, 0, 0, 0, 0, 0],
        [0, 1, 2, 3, 0, 0, 0, 0],
        [0, 4, 1, 2, 3, 0, 0, 0],
        [0, 4, 1, 2, 3, 5, 0, 0],
        [0, 4, 1, 2, 3, 5, 6, 0],
        [0, 6, 1, 2, 3, 4, 5, 7],
    ];
    const CHANNEL_MAP_B: [[u8; 8]; 8] = [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 2, 0, 0, 0, 0, 0],
        [0, 1, 2, 3, 0, 0, 0, 0],
        [0, 1, 2, 3, 4, 0, 0, 0],
        [0, 1, 2, 3, 4, 5, 0, 0],
        [0, 1, 2, 3, 4, 5, 6, 0],
        [0, 1, 2, 3, 4, 5, 6, 7],
    ];
    if extradata.len() >= 19 {
        let ch = channels;
        if extradata[18] == 0 && ch <= 2 {
            // RTP mapping family
            ch as u8
        } else if extradata[18] == 1 && (1..=8).contains(&ch) && extradata.len() >= 21 + ch {
            // Vorbis mapping family
            if usize::from(extradata[19]) == ch - usize::from(COUPLED_STREAM_COUNTS[ch])
                && extradata[20] == COUPLED_STREAM_COUNTS[ch]
                && extradata[21..21 + ch] == CHANNEL_MAP_A[ch - 1][..ch]
            {
                ch as u8
            } else if ch >= 2
                && usize::from(extradata[19]) == ch
                && extradata[20] == 0
                && extradata[21..21 + ch] == CHANNEL_MAP_B[ch - 1][..ch]
            {
                (ch as u8) | 0x80
            } else {
                // Unsupported, could write an extended descriptor here.
                0xff
            }
        } else {
            // Unsupported.
            0xff
        }
    } else if channels <= 2 {
        // Assume RTP mapping family.
        channels as u8
    } else {
        // Unsupported.
        0xff
    }
}

/// FFmpeg's `get_pes_stream_id()` for the stream types we support.
fn pes_stream_id(media_type: MediaType, codec_id: CodecId) -> u8 {
    match media_type {
        MediaType::Video => STREAM_ID_VIDEO_STREAM_0,
        MediaType::Audio if matches!(codec_id, CodecId::Mp2 | CodecId::Mp3 | CodecId::Aac) => {
            STREAM_ID_AUDIO_STREAM_0
        }
        MediaType::Audio => STREAM_ID_PRIVATE_STREAM_1,
        MediaType::Data => STREAM_ID_METADATA_STREAM,
        _ => STREAM_ID_PRIVATE_STREAM_1,
    }
}

/// Parse an integer option value (decimal or 0x-prefixed hexadecimal).
fn parse_option_int(value: &str) -> Option<u32> {
    let value = value.trim();
    match value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
    {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => value.parse().ok(),
    }
}

/// Parse a 16-bit PSI id option; FFmpeg's AVOptions accept 1..=0xffff.
fn parse_id_option(value: &str) -> Result<u16> {
    match parse_option_int(value) {
        Some(v) if (1..=u32::from(u16::MAX)).contains(&v) => Ok(v as u16),
        _ => Err(Error::InvalidArgument),
    }
}

/// `mpegts_service_type`: the named ETSI 300 468 service types of FFmpeg's
/// AVOption unit, or a raw value in 1..=0xff.
fn parse_service_type(value: &str) -> Result<u8> {
    let named = match value {
        "digital_tv" => Some(0x01u8),
        "digital_radio" => Some(0x02),
        "teletext" => Some(0x03),
        "advanced_codec_digital_radio" => Some(0x0a),
        "mpeg2_digital_hdtv" => Some(0x11),
        "advanced_codec_digital_sdtv" => Some(0x16),
        "advanced_codec_digital_hdtv" => Some(0x19),
        "hevc_digital_hdtv" => Some(0x1f),
        _ => None,
    };
    if let Some(service_type) = named {
        return Ok(service_type);
    }
    match parse_option_int(value) {
        Some(v) if (1..=0xff).contains(&v) => Ok(v as u8),
        _ => Err(Error::InvalidArgument),
    }
}

// ---------------------------------------------------------------------------
// Per-stream and muxer state
// ---------------------------------------------------------------------------

/// Mirrors FFmpeg's `MpegTSWriteStream` for the fields we use.
struct StreamState {
    pid: u16,
    cc: u8,
    media_type: MediaType,
    time_base: Rational,
    stream_type: u8,
    stream_id: u8,
    /// Elementary-stream descriptors for the PMT (ISO-639 language,
    /// registration for AV1/Opus, DVB extension for Opus), already serialized.
    descriptors: Vec<u8>,
    /// Buffered audio payload (FFmpeg accumulates small audio packets).
    payload: Vec<u8>,
    payload_pts: i64,
    payload_dts: i64,
    payload_flags: PacketFlags,
    prev_payload_key: bool,
    first_timestamp_checked: bool,
    /// PCR period in the 27 MHz time base; 0 disables PCR generation.
    pcr_period: i64,
    last_pcr: i64,
}

/// PCR scheduling for a dedicated PCR PID (one that is not an output
/// stream), mirroring FFmpeg's `pcr_stream_pcr_period` /
/// `pcr_stream_last_pcr`.
struct PcrOnlyState {
    pid: u16,
    last_pcr: i64,
}

/// Mirrors FFmpeg's `MpegTSService`: one DVB service per program.
struct ServiceState {
    /// PAT/PMT program number (FFmpeg's `MpegTSService::sid`).
    service_id: u16,
    /// PID carrying this program's PMT.
    pmt_pid: u16,
    /// PID carrying this program's PCR.
    pcr_pid: u16,
    pmt_cc: u8,
    pmt_section: Vec<u8>,
    /// Indices into `MpegTsMuxer::streams` advertised by this program's PMT.
    stream_indices: Vec<usize>,
    encoded_service_name: Vec<u8>,
    encoded_provider_name: Vec<u8>,
}

struct MpegTsMuxer {
    streams: Vec<StreamState>,
    services: Vec<ServiceState>,
    /// Dedicated PCR PIDs, one entry per distinct PID outside the streams.
    pcr_only: Vec<PcrOnlyState>,
    pat_cc: u8,
    sdt_cc: u8,
    transport_stream_id: u16,
    original_network_id: u16,
    tables_version: u8,
    /// PAT number and SDT service id of the default single service
    /// (FFmpeg's `service_id` option).
    service_id: u16,
    /// SDT service type of every service (FFmpeg's `service_type` option).
    service_type: u8,
    /// PID of the first PMT (FFmpeg's `pmt_start_pid` option).
    pmt_start_pid: u16,
    /// Context metadata from `Muxer::set_metadata()`, which names the default
    /// service's provider and service name (FFmpeg's `AVFormatContext->metadata`).
    metadata: Metadata,
    /// Option key/value pairs applied through `Muxer::set_option()`, for
    /// introspection via `Muxer::options()`.
    options: Vec<(String, String)>,
    /// Programs supplied through `Muxer::set_programs()`. Empty means the
    /// default single program derived from the output streams.
    programs: Vec<Program>,
    pes_payload_size: usize,
    first_pcr: i64,
    first_dts_checked: bool,
    total_size: i64,
    last_pat_ts: i64,
    last_sdt_ts: i64,
    pat_section: Vec<u8>,
    sdt_section: Vec<u8>,
}

impl MpegTsMuxer {
    fn new() -> Self {
        Self {
            streams: Vec::new(),
            services: Vec::new(),
            pcr_only: Vec::new(),
            pat_cc: 15,
            sdt_cc: 15,
            transport_stream_id: 0x0001,
            original_network_id: 0xff01, // DVB_PRIVATE_NETWORK_START
            tables_version: 0,
            service_id: 0x0001,
            service_type: MPEGTS_SERVICE_TYPE_DIGITAL_TV,
            pmt_start_pid: PMT_START_PID,
            metadata: Metadata::default(),
            options: Vec::new(),
            programs: Vec::new(),
            pes_payload_size: (DEFAULT_PES_PAYLOAD_SIZE + 14).div_ceil(184) * 184 - 14,
            first_pcr: FIRST_PCR,
            first_dts_checked: false,
            total_size: 0,
            last_pat_ts: NOPTS_VALUE,
            last_sdt_ts: NOPTS_VALUE,
            pat_section: Vec::new(),
            sdt_section: Vec::new(),
        }
    }

    /// Pick the PCR stream of a program like FFmpeg's `select_pcr_streams()`:
    /// the first video stream, otherwise the first stream. Returns 0x1fff when
    /// the program has no streams.
    fn select_pcr_pid(&self, stream_indices: &[usize]) -> u16 {
        let mut pcr_pid = 0x1fff;
        let mut pcr_is_video = false;
        for &si in stream_indices {
            let st = &self.streams[si];
            let is_video = st.media_type == MediaType::Video;
            if pcr_pid == 0x1fff || (!pcr_is_video && is_video) {
                pcr_pid = st.pid;
                pcr_is_video = is_video;
            }
        }
        pcr_pid
    }

    /// (Re)build the service list from `programs` (or the default single
    /// program) and regenerate the PAT/PMT/SDT sections. Mirrors the service
    /// setup in FFmpeg's `mpegts_init()`.
    fn rebuild_services(&mut self) -> Result<()> {
        self.services.clear();

        if self.programs.is_empty() {
            let stream_indices: Vec<usize> = (0..self.streams.len()).collect();
            // FFmpeg's mpegts_add_service() reads the default service's
            // names from AVFormatContext metadata: service_name, then title,
            // and service_provider.
            let service_name = self
                .metadata
                .get("service_name")
                .or_else(|| self.metadata.get("title"))
                .map(str::to_string)
                .unwrap_or_else(|| format!("{DEFAULT_SERVICE_NAME}01"));
            let provider_name = self
                .metadata
                .get("service_provider")
                .unwrap_or(DEFAULT_PROVIDER_NAME)
                .to_string();
            self.services.push(ServiceState {
                service_id: self.service_id,
                pmt_pid: self.pmt_start_pid,
                pcr_pid: self.select_pcr_pid(&stream_indices),
                pmt_cc: 15,
                pmt_section: Vec::new(),
                stream_indices,
                encoded_service_name: encode_str8(&service_name)?,
                encoded_provider_name: encode_str8(&provider_name)?,
            });
        } else {
            for (i, program) in self.programs.iter().enumerate() {
                // FFmpeg uses AVProgram::id as the service id; fall back to
                // program_num so metadata read from a demuxer roundtrips.
                let service_id = if program.program_num != 0 {
                    program.program_num
                } else {
                    program.id
                };
                if service_id == 0 || service_id > u32::from(u16::MAX) {
                    return Err(Error::InvalidArgument);
                }
                let pmt_pid = if program.pmt_pid != 0 {
                    program.pmt_pid
                } else {
                    self.pmt_start_pid.wrapping_add(i as u16)
                };
                if pmt_pid <= 0x000f || pmt_pid == 0x1fff {
                    return Err(Error::InvalidArgument);
                }
                let stream_indices: Vec<usize> = if program.stream_indices.is_empty() {
                    // No explicit mapping: advertise every output stream.
                    (0..self.streams.len()).collect()
                } else {
                    program.stream_indices.clone()
                };
                if stream_indices.iter().any(|&si| si >= self.streams.len()) {
                    return Err(Error::StreamNotFound);
                }
                let pcr_pid = if program.pcr_pid != 0 {
                    // A PCR PID outside the stream list is a dedicated PCR
                    // PID: it gets adaptation-only PCR packets, like FFmpeg's
                    // `ts->pcr_pid >= FIRST_OTHER_PID` path.
                    if program.pcr_pid != 0x1fff
                        && !self.streams.iter().any(|s| s.pid == program.pcr_pid)
                        && !(FIRST_OTHER_PID..=LAST_OTHER_PID).contains(&program.pcr_pid)
                    {
                        return Err(Error::InvalidArgument);
                    }
                    program.pcr_pid
                } else {
                    self.select_pcr_pid(&stream_indices)
                };
                let service_name = program
                    .metadata
                    .get("service_name")
                    .or_else(|| program.metadata.get("title"))
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("{DEFAULT_SERVICE_NAME}{:02}", i + 1));
                let provider_name = program
                    .metadata
                    .get("service_provider")
                    .unwrap_or(DEFAULT_PROVIDER_NAME);
                self.services.push(ServiceState {
                    service_id: service_id as u16,
                    pmt_pid,
                    pcr_pid,
                    pmt_cc: 15,
                    pmt_section: Vec::new(),
                    stream_indices,
                    encoded_service_name: encode_str8(&service_name)?,
                    encoded_provider_name: encode_str8(provider_name)?,
                });
            }
            // Duplicate program numbers or PMT PIDs make an ambiguous TS.
            for (i, a) in self.services.iter().enumerate() {
                for b in &self.services[i + 1..] {
                    if a.service_id == b.service_id || a.pmt_pid == b.pmt_pid {
                        return Err(Error::InvalidArgument);
                    }
                }
            }
        }

        // A new service layout restarts PCR scheduling for the affected pids.
        for st in &mut self.streams {
            st.pcr_period = 0;
            st.last_pcr = 0;
        }
        self.pcr_only.clear();
        for service in &self.services {
            let pid = service.pcr_pid;
            if pid == 0x1fff
                || self.streams.iter().any(|s| s.pid == pid)
                || self.pcr_only.iter().any(|p| p.pid == pid)
            {
                continue;
            }
            self.pcr_only.push(PcrOnlyState {
                pid,
                last_pcr: self.first_pcr.wrapping_sub(PCR_ONLY_PERIOD),
            });
        }

        self.build_sections()
    }

    /// Regenerate the prebuilt PSI sections after an option or metadata
    /// change. The sections are written lazily before the first PES packet,
    /// so a change is accepted exactly until the first packet is written.
    fn refresh_sections_if_unwritten(&mut self) -> Result<()> {
        if self.total_size > 0 {
            return Err(Error::InvalidArgument);
        }
        if self.streams.is_empty() {
            return Ok(());
        }
        self.rebuild_services()
    }

    /// Build the PAT/PMT/SDT sections. FFmpeg emits them lazily on the first
    /// PES packet; we only prepare them here.
    fn build_sections(&mut self) -> Result<()> {
        // PAT: one program_number -> PMT pid entry per service.
        let mut pat_body = Vec::with_capacity(4 * self.services.len());
        for service in &self.services {
            pat_body.extend_from_slice(&service.service_id.to_be_bytes());
            pat_body.extend_from_slice(&(0xe000 | service.pmt_pid).to_be_bytes());
        }
        self.pat_section = build_section(
            PAT_TID,
            self.transport_stream_id,
            self.tables_version,
            0xb000,
            &pat_body,
        )?;

        // PMT per service: PCR pid, program_info_length = 0, then one entry
        // per advertised stream.
        for service in &mut self.services {
            let mut pmt_body = Vec::with_capacity(5 + 5 * service.stream_indices.len());
            pmt_body.extend_from_slice(&(0xe000 | service.pcr_pid).to_be_bytes());
            pmt_body.extend_from_slice(&0xf000u16.to_be_bytes());
            for &si in &service.stream_indices {
                let st = &self.streams[si];
                // descriptor_length is 12 bits; reject instead of truncating.
                if st.descriptors.len() > 0xfff {
                    return Err(Error::InvalidArgument);
                }
                pmt_body.push(st.stream_type);
                pmt_body.extend_from_slice(&(0xe000 | st.pid).to_be_bytes());
                let desc_len = st.descriptors.len() as u16;
                pmt_body.extend_from_slice(&(0xf000 | desc_len).to_be_bytes());
                pmt_body.extend_from_slice(&st.descriptors);
            }
            service.pmt_section = build_section(
                PMT_TID,
                service.service_id,
                self.tables_version,
                0xb000,
                &pmt_body,
            )?;
        }

        // SDT: one service descriptor with provider and service name per
        // service.
        let mut sdt_body = Vec::with_capacity(3 + 5 * self.services.len());
        sdt_body.extend_from_slice(&self.original_network_id.to_be_bytes());
        sdt_body.push(0xff); // reserved_future_use
        for service in &self.services {
            let mut desc = Vec::with_capacity(
                3 + service.encoded_provider_name.len() + service.encoded_service_name.len(),
            );
            // The descriptor_length field is 8 bits: FFmpeg writes it with a
            // plain assignment (and would truncate), Oxmpeg rejects the names
            // instead of emitting a corrupt descriptor.
            let desc_payload_len =
                1 + service.encoded_provider_name.len() + service.encoded_service_name.len();
            if desc_payload_len > usize::from(u8::MAX) {
                return Err(Error::InvalidArgument);
            }
            desc.push(SERVICE_DESCRIPTOR);
            desc.push(desc_payload_len as u8);
            desc.push(self.service_type);
            desc.extend_from_slice(&service.encoded_provider_name);
            desc.extend_from_slice(&service.encoded_service_name);

            sdt_body.extend_from_slice(&service.service_id.to_be_bytes());
            sdt_body.push(0xfc); // no EIT information
            // running_status = 4 ("running") gives the top bit; free_ca_mode = 0.
            let desc_list_len = 0x8000u16 | desc.len() as u16;
            sdt_body.extend_from_slice(&desc_list_len.to_be_bytes());
            sdt_body.extend_from_slice(&desc);
        }
        self.sdt_section = build_section(
            SDT_TID,
            self.transport_stream_id,
            self.tables_version,
            0xf000,
            &sdt_body,
        )?;
        Ok(())
    }

    /// FFmpeg's `retransmit_si_info()`: send SDT, then PAT and PMT when their
    /// retransmission period has elapsed (or on the first PES packet).
    fn retransmit_si_info(&mut self, io: &mut BufferedIo, force_pat: bool, pcr: i64) -> Result<()> {
        if (pcr != NOPTS_VALUE && self.last_sdt_ts == NOPTS_VALUE)
            || (pcr != NOPTS_VALUE && pcr.wrapping_sub(self.last_sdt_ts) >= SDT_PERIOD)
        {
            if pcr != NOPTS_VALUE {
                self.last_sdt_ts = pcr.max(self.last_sdt_ts);
            }
            let section = self.sdt_section.clone();
            write_section(
                io,
                &mut self.total_size,
                &mut self.sdt_cc,
                SDT_PID,
                &section,
            )?;
        }
        if (pcr != NOPTS_VALUE && self.last_pat_ts == NOPTS_VALUE)
            || (pcr != NOPTS_VALUE && pcr.wrapping_sub(self.last_pat_ts) >= PAT_PERIOD)
            || force_pat
        {
            if pcr != NOPTS_VALUE {
                self.last_pat_ts = pcr.max(self.last_pat_ts);
            }
            let pat = self.pat_section.clone();
            write_section(io, &mut self.total_size, &mut self.pat_cc, PAT_PID, &pat)?;
            for service in &mut self.services {
                let pmt = service.pmt_section.clone();
                write_section(
                    io,
                    &mut self.total_size,
                    &mut service.pmt_cc,
                    service.pmt_pid,
                    &pmt,
                )?;
            }
        }
        Ok(())
    }

    /// Derive the PCR period from the first video packet duration when no
    /// frame rate is available (FFmpeg uses `avg_frame_rate`, which Oxmpeg's
    /// `Stream` does not expose).
    fn ensure_pcr_period(&mut self, si: usize, packet: &Packet) {
        let pid = self.streams[si].pid;
        // Only the stream a program selected as its PCR carrier generates PCR.
        if !self.services.iter().any(|s| s.pcr_pid == pid) {
            return;
        }
        let st = &mut self.streams[si];
        if st.pcr_period != 0 {
            return;
        }
        let frame_period = if packet.duration > 0 {
            rescale_q(packet.duration, st.time_base, TIME_BASE_90K)
                .wrapping_mul(SYSTEM_CLOCK_FREQUENCY_DIVISOR)
        } else {
            0
        };
        st.pcr_period = if frame_period > 0 && frame_period <= PCR_TIME_BASE / 10 {
            frame_period * (PCR_TIME_BASE / 10 / frame_period)
        } else {
            1
        };
        st.last_pcr = self.first_pcr.wrapping_sub(st.pcr_period);
    }

    /// FFmpeg's `mpegts_write_pes()`: prepend a PES header and segment the
    /// payload into whole 188-byte TS packets, padding the last one with an
    /// oversized adaptation field.
    fn write_pes(
        &mut self,
        io: &mut BufferedIo,
        si: usize,
        payload: &[u8],
        pts: i64,
        dts: i64,
        key: bool,
    ) -> Result<()> {
        let mut force_pat = self.streams[si].media_type == MediaType::Video
            && key
            && !self.streams[si].prev_payload_key;
        let mut is_start = true;
        let mut pos = 0usize;
        let mut remaining = payload.len();

        while remaining > 0 {
            // In VBR mode FFmpeg derives the PCR from the (delay-adjusted)
            // DTS of the packet.
            let pcr = if dts != NOPTS_VALUE {
                dts.wrapping_sub(DELAY_90K)
                    .wrapping_mul(SYSTEM_CLOCK_FREQUENCY_DIVISOR)
            } else {
                NOPTS_VALUE
            };
            self.retransmit_si_info(io, force_pat, pcr)?;
            force_pat = false;

            // Dedicated PCR PID: when a program's PCR PID is not one of the
            // output streams, carry the PCR in adaptation-only packets
            // (FFmpeg's `ts->pcr_pid >= FIRST_OTHER_PID` VBR path).
            if is_start && pcr != NOPTS_VALUE {
                let mut due = Vec::new();
                for state in &mut self.pcr_only {
                    if pcr.wrapping_sub(state.last_pcr) >= PCR_ONLY_PERIOD {
                        state.last_pcr = pcr
                            .wrapping_sub(PCR_ONLY_PERIOD)
                            .max(state.last_pcr.wrapping_add(PCR_ONLY_PERIOD));
                        due.push(state.pid);
                    }
                }
                for pid in due {
                    write_pcr_only_packet(io, &mut self.total_size, pid, pcr)?;
                }
            }

            let st = &mut self.streams[si];
            let mut write_pcr = false;
            if st.pcr_period != 0
                && pcr != NOPTS_VALUE
                && pcr.wrapping_sub(st.last_pcr) >= st.pcr_period
                && is_start
            {
                st.last_pcr =
                    (pcr.wrapping_sub(st.pcr_period)).max(st.last_pcr.wrapping_add(st.pcr_period));
                write_pcr = true;
            }

            // Prepare the TS packet header.
            let mut buf = [STUFFING_BYTE; TS_PACKET_SIZE];
            let mut q = 0usize;
            buf[q] = SYNC_BYTE;
            q += 1;
            let mut val = (st.pid >> 8) as u8 & 0x1f;
            if is_start {
                val |= 0x40;
            }
            buf[q] = val;
            q += 1;
            buf[q] = st.pid as u8;
            q += 1;
            st.cc = st.cc.wrapping_add(1) & 0x0f;
            buf[q] = 0x10 | st.cc; // payload present + continuity counter
            q += 1;

            // Random access indicator for key frames.
            if key && is_start && pts != NOPTS_VALUE {
                if st.pcr_period != 0 {
                    write_pcr = true;
                }
                set_af_flag(&mut buf, 0x40);
                q = payload_start(&buf);
            }
            if write_pcr {
                set_af_flag(&mut buf, 0x10);
                q = payload_start(&buf);
                write_pcr_bits(&mut buf[q..], pcr);
                extend_af(&mut buf, 6);
                q = payload_start(&buf);
            }

            if is_start {
                // PES header: start code prefix + stream id.
                buf[q] = 0x00;
                buf[q + 1] = 0x00;
                buf[q + 2] = 0x01;
                buf[q + 3] = st.stream_id;
                q += 4;

                let mut header_len = 0usize;
                let mut flags = 0u8;
                if pts != NOPTS_VALUE {
                    header_len += 5;
                    flags |= 0x80;
                }
                if dts != NOPTS_VALUE && pts != NOPTS_VALUE && dts != pts {
                    header_len += 5;
                    flags |= 0x40;
                }
                let mut len = remaining + header_len + 3;
                if len > 0xffff {
                    len = 0;
                }
                // FFmpeg omits the PES packet length for video by default.
                if st.media_type == MediaType::Video {
                    len = 0;
                }
                buf[q] = (len >> 8) as u8;
                q += 1;
                buf[q] = len as u8;
                q += 1;
                buf[q] = 0x80; // '10' marker bits
                q += 1;
                buf[q] = flags;
                q += 1;
                buf[q] = header_len as u8;
                q += 1;
                if pts != NOPTS_VALUE {
                    write_pts(&mut buf[q..], flags >> 6, pts);
                    q += 5;
                }
                if dts != NOPTS_VALUE && pts != NOPTS_VALUE && dts != pts {
                    write_pts(&mut buf[q..], 1, dts);
                    q += 5;
                }
                is_start = false;
            }

            let header_len = q;
            let len = (TS_PACKET_SIZE - header_len).min(remaining);
            let stuffing_len = TS_PACKET_SIZE - header_len - len;
            if stuffing_len > 0 {
                if buf[3] & 0x20 != 0 {
                    // An adaptation field is already present: grow it.
                    let afc_len = buf[4] as usize + 1;
                    buf.copy_within(4 + afc_len..header_len, 4 + afc_len + stuffing_len);
                    buf[4] = buf[4].wrapping_add(stuffing_len as u8);
                    buf[4 + afc_len..4 + afc_len + stuffing_len].fill(STUFFING_BYTE);
                } else {
                    // Add an adaptation field containing only stuffing.
                    buf.copy_within(4..header_len, 4 + stuffing_len);
                    buf[3] |= 0x20;
                    buf[4] = (stuffing_len - 1) as u8;
                    if stuffing_len >= 2 {
                        buf[5] = 0x00;
                        buf[6..4 + stuffing_len].fill(STUFFING_BYTE);
                    }
                }
            }
            buf[TS_PACKET_SIZE - len..].copy_from_slice(&payload[pos..pos + len]);
            pos += len;
            remaining -= len;
            write_ts_packet(io, &mut self.total_size, &buf)?;
            trace!(
                si,
                pid = st.pid,
                cc = st.cc,
                len,
                stuffing_len,
                "MPEG-TS packet written"
            );
        }
        self.streams[si].prev_payload_key = key;
        Ok(())
    }

    /// FFmpeg's `mpegts_write_flush()`: emit any buffered audio payloads.
    fn flush(&mut self, io: &mut BufferedIo) -> Result<()> {
        for si in 0..self.streams.len() {
            if self.streams[si].payload.is_empty() {
                continue;
            }
            let payload = std::mem::take(&mut self.streams[si].payload);
            let pts = self.streams[si].payload_pts;
            let dts = self.streams[si].payload_dts;
            let key = self.streams[si].payload_flags.contains(PacketFlags::KEY);
            self.write_pes(io, si, &payload, pts, dts, key)?;
        }
        Ok(())
    }
}

impl Muxer for MpegTsMuxer {
    /// Apply a PSI-related FFmpeg AVOption. Unknown keys are ignored, like the
    /// trait's default.
    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "mpegts_transport_stream_id" => self.transport_stream_id = parse_id_option(value)?,
            "mpegts_original_network_id" => self.original_network_id = parse_id_option(value)?,
            "mpegts_service_id" => self.service_id = parse_id_option(value)?,
            "mpegts_service_type" => self.service_type = parse_service_type(value)?,
            "mpegts_pmt_start_pid" => {
                let pmt_pid = parse_id_option(value)?;
                if !(FIRST_OTHER_PID..=LAST_OTHER_PID).contains(&pmt_pid) {
                    return Err(Error::InvalidArgument);
                }
                self.pmt_start_pid = pmt_pid;
            }
            "tables_version" => match parse_option_int(value) {
                Some(v) if v <= 31 => self.tables_version = v as u8,
                _ => return Err(Error::InvalidArgument),
            },
            _ => return Ok(()),
        }
        self.options.retain(|(k, _)| k != key);
        self.options.push((key.to_string(), value.to_string()));
        self.refresh_sections_if_unwritten()
    }

    /// Store context metadata. For the default service the SDT reads the
    /// service name (`service_name`, then `title`) and `service_provider`,
    /// exactly like FFmpeg's `mpegts_add_service(s, ..., s->metadata, ...)`.
    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        self.metadata.set(key, value);
        if matches!(key, "service_name" | "title" | "service_provider") {
            return self.refresh_sections_if_unwritten();
        }
        Ok(())
    }

    fn options(&self) -> &[(String, String)] {
        &self.options
    }

    /// Store the programs to advertise and rebuild the service list.
    ///
    /// PSI is written lazily before the first PES packet, so this also works
    /// after `write_header()` (the `OutputContext::create()` path) as long as
    /// no packet has been written yet. An empty slice restores the default
    /// single program.
    fn set_programs(&mut self, programs: &[Program]) -> Result<()> {
        if self.total_size > 0 {
            return Err(Error::InvalidArgument);
        }
        let previous = std::mem::replace(&mut self.programs, programs.to_vec());
        if self.streams.is_empty() {
            return Ok(());
        }
        match self.rebuild_services() {
            Ok(()) => Ok(()),
            Err(err) => {
                // Restore the previous, valid service list.
                self.programs = previous;
                self.rebuild_services().ok();
                Err(err)
            }
        }
    }

    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        for (i, stream) in streams.iter().enumerate() {
            let par = &stream.codec_params;
            let media_type = par.media_type;
            let mut descriptors = Vec::new();
            // Opus in a private-data stream is identified by a registration
            // descriptor plus the DVB extension descriptor carrying the
            // channel configuration (ETSI TS 101 154), the mirror of the
            // demuxer's "Opus"/0x80 checks.
            if par.codec_id == CodecId::Opus {
                descriptors.push(REGISTRATION_DESCRIPTOR);
                descriptors.push(OPUS_REGISTRATION.len() as u8);
                descriptors.extend_from_slice(&OPUS_REGISTRATION);
                descriptors.push(DVB_EXTENSION_DESCRIPTOR);
                descriptors.push(2);
                descriptors.push(OPUS_EXTENSION_TAG);
                let channels = par.channel_layout.nb_channels.max(0) as usize;
                descriptors.push(opus_channel_config_code(&par.extradata, channels));
            }
            if media_type == MediaType::Audio
                && let Some(lang) = stream.metadata.get("language")
                && lang != "und"
            {
                let codes: Vec<&str> = lang.split(',').filter(|c| c.len() == 3).collect();
                if !codes.is_empty() {
                    descriptors.push(ISO_639_LANGUAGE_DESCRIPTOR);
                    descriptors.push((codes.len() * 4) as u8);
                    for code in codes {
                        descriptors.extend_from_slice(code.as_bytes());
                        descriptors.push(0); // undefined audio type
                    }
                }
            }
            // AV1 in a private-data stream is identified by a registration
            // descriptor (ETSI TS 101 154), the mirror of the demuxer's
            // "AV01" check.
            if par.codec_id == CodecId::Av1 {
                descriptors.push(REGISTRATION_DESCRIPTOR);
                descriptors.push(AV1_REGISTRATION.len() as u8);
                descriptors.extend_from_slice(&AV1_REGISTRATION);
            }

            self.streams.push(StreamState {
                pid: START_PID.wrapping_add(i as u16),
                cc: 15,
                media_type,
                time_base: stream.time_base,
                stream_type: stream_type(par.codec_id, par.sample_rate),
                stream_id: pes_stream_id(media_type, par.codec_id),
                descriptors,
                payload: Vec::with_capacity(self.pes_payload_size),
                payload_pts: NOPTS_VALUE,
                payload_dts: NOPTS_VALUE,
                payload_flags: PacketFlags::empty(),
                prev_payload_key: false,
                first_timestamp_checked: false,
                pcr_period: 0,
                last_pcr: 0,
            });
        }

        // PCR carrier per program, as in FFmpeg's `select_pcr_streams()`.
        self.rebuild_services()?;
        debug!(
            streams = streams.len(),
            services = self.services.len(),
            pmt_pid = self.services.first().map(|s| s.pmt_pid).unwrap_or(0),
            pcr_pid = self.services.first().map(|s| s.pcr_pid).unwrap_or(0x1fff),
            "MPEG-TS muxer initialized"
        );
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let si = packet.stream_index;
        if si >= self.streams.len() {
            return Err(Error::StreamNotFound);
        }
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }

        let time_base = self.streams[si].time_base;
        let mut pts = if packet.pts == NOPTS_VALUE {
            NOPTS_VALUE
        } else {
            rescale_q(packet.pts, time_base, TIME_BASE_90K)
        };
        let mut dts = if packet.dts == NOPTS_VALUE {
            NOPTS_VALUE
        } else {
            rescale_q(packet.dts, time_base, TIME_BASE_90K)
        };

        if !self.first_dts_checked && dts != NOPTS_VALUE {
            self.first_pcr = self
                .first_pcr
                .wrapping_add(dts.wrapping_mul(SYSTEM_CLOCK_FREQUENCY_DIVISOR));
            self.first_dts_checked = true;
        }

        if pts != NOPTS_VALUE {
            pts = pts.wrapping_add(DELAY_90K * 2);
        }
        if dts != NOPTS_VALUE {
            dts = dts.wrapping_add(DELAY_90K * 2);
        }

        if !self.streams[si].first_timestamp_checked && (pts == NOPTS_VALUE || dts == NOPTS_VALUE) {
            return Err(Error::InvalidArgument);
        }
        self.streams[si].first_timestamp_checked = true;

        self.ensure_pcr_period(si, packet);

        let key = packet.flags.contains(PacketFlags::KEY);
        let is_audio = self.streams[si].media_type == MediaType::Audio;
        if !is_audio || data.len() > self.pes_payload_size {
            self.write_pes(io, si, data, pts, dts, key)?;
            return Ok(());
        }

        // Audio: accumulate small packets into one PES, like FFmpeg does.
        let st = &self.streams[si];
        let flush = !st.payload.is_empty()
            && (st.payload.len() + data.len() > self.pes_payload_size
                || (dts != NOPTS_VALUE
                    && st.payload_dts != NOPTS_VALUE
                    && dts.wrapping_sub(st.payload_dts) >= MAX_AUDIO_DELAY_90K));
        if flush {
            let buffered = std::mem::take(&mut self.streams[si].payload);
            let payload_pts = self.streams[si].payload_pts;
            let payload_dts = self.streams[si].payload_dts;
            let payload_key = self.streams[si].payload_flags.contains(PacketFlags::KEY);
            self.write_pes(io, si, &buffered, payload_pts, payload_dts, payload_key)?;
        }
        let st = &mut self.streams[si];
        if st.payload.is_empty() {
            st.payload_pts = pts;
            st.payload_dts = dts;
            st.payload_flags = packet.flags;
        }
        st.payload.extend_from_slice(data);
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        self.flush(io)?;
        io.flush()
    }
}

struct MpegTsMuxerFactory;

impl MuxerFactory for MpegTsMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "mpegts",
            long_name: "MPEG-TS (MPEG-2 Transport Stream)",
            extensions: "ts,m2ts,mts,m2t",
            mime_types: "video/MP2T",
            flags: OutputFormatFlags::VARIABLE_FPS.union(OutputFormatFlags::NODIMENSIONS),
            audio_codec: CodecId::Mp2,
            video_codec: CodecId::Mpeg2video,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(MpegTsMuxer::new()))
    }
}

inventory::submit!(&MpegTsMuxerFactory as &dyn MuxerFactory);

/// Create a default MPEG-TS muxer.
///
/// Container muxers chain MPEG-TS output through this (the HLS muxer writes
/// one MPEG-TS muxer per segment), mirroring FFmpeg's nested
/// `AVFormatContext` in `hlsenc.c`.
pub fn create_muxer() -> Box<dyn Muxer> {
    Box::new(MpegTsMuxer::new())
}

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    // Link the mpegts demuxer's inventory registration for the round-trip test.
    use oxmpeg_format_mpegts_demux as _;

    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_format::io::{BufferedIo, IoContext};

    use super::*;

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
    }

    impl IoContext for MemoryIo {
        fn read(&mut self, _buf: &mut [u8]) -> Result<usize> {
            Ok(0)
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
            self.pos = match pos {
                SeekFrom::Start(p) => p as usize,
                _ => self.pos,
            };
            Ok(self.pos as u64)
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

    fn pid(packet: &[u8]) -> u16 {
        (((packet[1] & 0x1f) as u16) << 8) | packet[2] as u16
    }

    fn stream(codec_id: CodecId, media_type: MediaType, sample_rate: u32) -> Stream {
        let params = CodecParameters::new(codec_id, media_type);
        let mut params = params;
        params.sample_rate = sample_rate;
        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 90_000);
        stream
    }

    fn mux(streams: &[Stream], packets: &[(usize, i64, i64, i64, u8, PacketFlags)]) -> Vec<u8> {
        let (io, shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MpegTsMuxer::new();
        muxer.write_header(&mut io, streams).unwrap();
        for (si, pts, dts, dur, byte, flags) in packets {
            let mut packet = Packet::from_slice(&[*byte; 16]);
            packet.stream_index = *si;
            packet.pts = *pts;
            packet.dts = *dts;
            packet.duration = *dur;
            packet.flags = *flags;
            muxer.write_packet(&mut io, &packet).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        shared.lock().unwrap().clone()
    }

    #[test]
    fn all_packets_are_188_bytes_with_sync_byte() {
        let out = mux(
            &[stream(CodecId::Mpeg2video, MediaType::Video, 0)],
            &[
                (0, 0, 0, 3600, 0xaa, PacketFlags::KEY),
                (0, 3600, 3600, 3600, 0xbb, PacketFlags::empty()),
            ],
        );
        assert!(!out.is_empty());
        assert_eq!(out.len() % TS_PACKET_SIZE, 0);
        for packet in out.chunks(TS_PACKET_SIZE) {
            assert_eq!(packet[0], SYNC_BYTE);
        }
    }

    #[test]
    fn first_three_packets_are_sdt_pat_pmt() {
        let out = mux(
            &[stream(CodecId::H264, MediaType::Video, 0)],
            &[(0, 0, 0, 3000, 0xaa, PacketFlags::KEY)],
        );
        assert_eq!(pid(&out[..TS_PACKET_SIZE]), SDT_PID);
        let start = TS_PACKET_SIZE;
        assert_eq!(pid(&out[start..start + TS_PACKET_SIZE]), PAT_PID);
        let start = 2 * TS_PACKET_SIZE;
        assert_eq!(pid(&out[start..start + TS_PACKET_SIZE]), PMT_START_PID);
    }

    #[test]
    fn continuity_counters_wrap_from_zero() {
        let out = mux(
            &[stream(CodecId::Mpeg2video, MediaType::Video, 0)],
            &[
                (0, 0, 0, 3600, 0xaa, PacketFlags::KEY),
                (0, 3600, 3600, 3600, 0xbb, PacketFlags::empty()),
            ],
        );
        // SDT, PAT, PMT all start at CC 0; the video PES then starts at CC 0.
        for i in 0..4 {
            assert_eq!(out[i * TS_PACKET_SIZE + 3] & 0x0f, 0);
        }
        assert_eq!(out[4 * TS_PACKET_SIZE + 3] & 0x0f, 1);
    }

    #[test]
    fn stream_ids_and_types_for_h264_aac_mp3() {
        let cases = [
            (
                CodecId::H264,
                MediaType::Video,
                0u32,
                0x1bu8,
                STREAM_ID_VIDEO_STREAM_0,
            ),
            (
                CodecId::Aac,
                MediaType::Audio,
                48_000,
                0x0f,
                STREAM_ID_AUDIO_STREAM_0,
            ),
            (
                CodecId::Mp3,
                MediaType::Audio,
                44_100,
                0x03,
                STREAM_ID_AUDIO_STREAM_0,
            ),
            (
                CodecId::Mp3,
                MediaType::Audio,
                22_050,
                0x04,
                STREAM_ID_AUDIO_STREAM_0,
            ),
        ];
        for (codec_id, media_type, rate, expected_type, expected_id) in cases {
            let out = mux(
                &[stream(codec_id, media_type, rate)],
                &[(0, 0, 0, 3600, 0xaa, PacketFlags::KEY)],
            );
            let pmt = &out[2 * TS_PACKET_SIZE..3 * TS_PACKET_SIZE];
            // PMT payload starts after 4-byte TS header + pointer field;
            // the stream entry follows the 8-byte section header and the
            // 4-byte PCR pid / program_info_length fields.
            assert_eq!(
                pmt[4 + 1 + 8 + 4],
                expected_type,
                "stream type for {codec_id:?}"
            );
            let pes = &out[3 * TS_PACKET_SIZE..];
            let afc = (pes[3] >> 4) & 3;
            let offset = 4 + if afc & 2 != 0 { 1 + pes[4] as usize } else { 0 };
            assert_eq!(pes[offset + 3], expected_id, "stream id for {codec_id:?}");
        }
    }

    #[test]
    fn av1_uses_private_data_with_registration_descriptor() {
        let out = mux(
            &[stream(CodecId::Av1, MediaType::Video, 0)],
            &[(0, 0, 0, 3600, 0xaa, PacketFlags::KEY)],
        );
        let pmt = &out[2 * TS_PACKET_SIZE..3 * TS_PACKET_SIZE];
        // Private-data stream type, then the "AV01" registration descriptor
        // (tag 0x05, length 4) as ES info.
        assert_eq!(
            &pmt[17..28],
            &[
                0x06, 0xe1, 0x00, 0xf0, 0x06, 0x05, 0x04, b'A', b'V', b'0', b'1'
            ],
            "AV1 PMT entry"
        );
        // Video PES stream id 0xe0.
        let pes = &out[3 * TS_PACKET_SIZE..];
        let afc = (pes[3] >> 4) & 3;
        let offset = 4 + if afc & 2 != 0 { 1 + pes[4] as usize } else { 0 };
        assert_eq!(pes[offset + 3], STREAM_ID_VIDEO_STREAM_0);
    }

    #[test]
    fn opus_uses_private_data_with_registration_descriptor() {
        let mut opus = stream(CodecId::Opus, MediaType::Audio, 48_000);
        opus.codec_params.channel_layout = ChannelLayout::stereo();
        let out = mux(&[opus], &[(0, 0, 0, 960, 0xaa, PacketFlags::KEY)]);
        let pmt = &out[2 * TS_PACKET_SIZE..3 * TS_PACKET_SIZE];
        // Private-data stream type, then the "Opus" registration descriptor
        // (tag 0x05, length 4) and the DVB extension descriptor
        // (tag 0x7f, length 2, user-defined tag 0x80, channel config 2) as ES
        // info.
        assert_eq!(
            &pmt[17..32],
            &[
                0x06, 0xe1, 0x00, 0xf0, 0x0a, 0x05, 0x04, b'O', b'p', b'u', b's', 0x7f, 0x02, 0x80,
                0x02
            ],
            "Opus PMT entry"
        );
        // Private-stream-1 PES stream id 0xbd.
        let pes = &out[3 * TS_PACKET_SIZE..];
        let afc = (pes[3] >> 4) & 3;
        let offset = 4 + if afc & 2 != 0 { 1 + pes[4] as usize } else { 0 };
        assert_eq!(pes[offset + 3], STREAM_ID_PRIVATE_STREAM_1);
    }

    #[test]
    fn opus_registration_composes_with_language_descriptor() {
        let mut opus = stream(CodecId::Opus, MediaType::Audio, 48_000);
        opus.codec_params.channel_layout = ChannelLayout::stereo();
        opus.metadata.set("language", "eng");
        let out = mux(&[opus], &[(0, 0, 0, 960, 0xaa, PacketFlags::KEY)]);
        let pmt = &out[2 * TS_PACKET_SIZE..3 * TS_PACKET_SIZE];
        // Registration + DVB extension first (like mpegtsenc.c), then the
        // ISO-639 language descriptor.
        assert_eq!(
            &pmt[17..38],
            &[
                0x06, 0xe1, 0x00, 0xf0, 0x10, 0x05, 0x04, b'O', b'p', b'u', b's', 0x7f, 0x02, 0x80,
                0x02, 0x0a, 0x04, b'e', b'n', b'g', 0x00
            ],
            "Opus PMT entry with language"
        );
    }

    /// In-memory read-only `IoContext` for demuxing muxer output.
    struct ReadIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl IoContext for ReadIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let remaining = self.data.len().saturating_sub(self.pos);
            let n = remaining.min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::Other("read-only".into()))
        }
        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            self.pos = match pos {
                SeekFrom::Start(p) => p as usize,
                SeekFrom::Current(d) => (self.pos as i64 + d).max(0) as usize,
                SeekFrom::End(d) => (self.data.len() as i64 + d).max(0) as usize,
            };
            Ok(self.pos as u64)
        }
        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }
        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }
        fn is_seekable(&self) -> bool {
            true
        }
    }

    #[test]
    fn opus_roundtrips_through_mpegts() {
        let mut opus = stream(CodecId::Opus, MediaType::Audio, 48_000);
        opus.codec_params.channel_layout = ChannelLayout::stereo();
        let payload = b"opus roundtrip payload";

        let (io, shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MpegTsMuxer::new();
        muxer.write_header(&mut io, &[opus]).unwrap();
        let mut packet = Packet::from_slice(payload);
        packet.stream_index = 0;
        packet.pts = 90_000;
        packet.dts = 90_000;
        packet.duration = 960;
        packet.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &packet).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        let ts = shared.lock().unwrap().clone();

        let mut io = BufferedIo::new(Box::new(ReadIo { data: ts, pos: 0 }));
        // The demuxer factory is registered by the mpegts demuxer crate linked
        // into this test binary.
        let factory = oxmpeg_format::registry::find_demuxer_by_name("mpegts").unwrap();
        let mut demuxer = factory.create().unwrap();
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Opus);
        assert_eq!(header.streams[0].codec_params.media_type, MediaType::Audio);
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.data.data(), payload, "payload parity");
        // The muxer delays timestamps by 2 * 0.7 s (mpegtsenc.c / ffmpeg CLI).
        assert_eq!(pkt.pts, 90_000 + 2 * 63_000);
    }

    #[test]
    fn factory_descriptor() {
        let factory = MpegTsMuxerFactory;
        let desc = factory.descriptor();
        assert_eq!(desc.name, "mpegts");
        assert_eq!(desc.long_name, "MPEG-TS (MPEG-2 Transport Stream)");
        assert_eq!(desc.extensions, "ts,m2ts,mts,m2t");
        assert_eq!(desc.mime_types, "video/MP2T");
        assert_eq!(desc.video_codec, CodecId::Mpeg2video);
        assert_eq!(desc.audio_codec, CodecId::Mp2);
        assert!(factory.create().is_ok());
    }

    fn program(id: u32, pmt_pid: u16, pcr_pid: u16, stream_indices: Vec<usize>) -> Program {
        Program {
            id,
            program_num: id,
            pmt_pid,
            pcr_pid,
            stream_indices,
            metadata: Default::default(),
        }
    }

    #[test]
    fn set_programs_rewrites_pat_and_pmt() {
        let streams = [
            stream(CodecId::H264, MediaType::Video, 0),
            stream(CodecId::Aac, MediaType::Audio, 48_000),
        ];
        let (io, shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MpegTsMuxer::new();
        muxer.write_header(&mut io, &streams).unwrap();
        // Programs may arrive after the header as long as no packet was
        // written: the PSI is emitted lazily.
        muxer
            .set_programs(&[program(42, 0x1234, 0x0101, vec![0, 1])])
            .unwrap();
        for (si, byte, flags) in [
            (0usize, 0xaau8, PacketFlags::KEY),
            (1, 0xbb, PacketFlags::KEY),
        ] {
            let mut packet = Packet::from_slice(&[byte; 16]);
            packet.stream_index = si;
            packet.pts = 0;
            packet.dts = 0;
            packet.duration = 3600;
            packet.flags = flags;
            muxer.write_packet(&mut io, &packet).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        let out = shared.lock().unwrap().clone();

        // SDT, PAT, then the single PMT on the program's PID.
        assert_eq!(pid(&out[188..376]), PAT_PID);
        assert_eq!(
            &out[188 + 13..188 + 17],
            &[0x00, 0x2a, 0xf2, 0x34],
            "PAT entry: program 42 -> PMT 0x1234"
        );
        assert_eq!(pid(&out[376..564]), 0x1234);
        assert_eq!(&out[376 + 13..376 + 15], &[0xe1, 0x01], "PCR pid 0x101");
        // H.264 on 0x100, AAC on 0x101.
        assert_eq!(&out[376 + 17..376 + 22], &[0x1b, 0xe1, 0x00, 0xf0, 0x00]);
        assert_eq!(&out[376 + 22..376 + 27], &[0x0f, 0xe1, 0x01, 0xf0, 0x00]);
    }

    #[test]
    fn invalid_programs_are_rejected() {
        let streams = [stream(CodecId::H264, MediaType::Video, 0)];
        let (io, _shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MpegTsMuxer::new();
        muxer.write_header(&mut io, &streams).unwrap();

        let cases: Vec<(Vec<Program>, Error)> = vec![
            // Duplicate program number.
            (
                vec![
                    program(1, 0x1000, 0, vec![0]),
                    program(1, 0x1001, 0, vec![0]),
                ],
                Error::InvalidArgument,
            ),
            // Duplicate PMT PID.
            (
                vec![
                    program(1, 0x1000, 0, vec![0]),
                    program(2, 0x1000, 0, vec![0]),
                ],
                Error::InvalidArgument,
            ),
            // Reserved PMT PID.
            (vec![program(1, 0x0001, 0, vec![0])], Error::InvalidArgument),
            // Program number 0 is the NIT.
            (vec![program(0, 0x1000, 0, vec![0])], Error::InvalidArgument),
            // PCR PID outside the legal range.
            (
                vec![program(1, 0x1000, 0x0010, vec![0])],
                Error::InvalidArgument,
            ),
            (
                vec![program(1, 0x1000, 0x1ffb, vec![0])],
                Error::InvalidArgument,
            ),
            // Stream index out of range.
            (vec![program(1, 0x1000, 0, vec![5])], Error::StreamNotFound),
        ];
        for (programs, expected) in &cases {
            assert_eq!(
                muxer.set_programs(programs).err(),
                Some(expected.clone()),
                "programs: {programs:?}"
            );
        }
        // The muxer state is unchanged: the default program still works.
        assert_eq!(muxer.services.len(), 1);
        assert_eq!(muxer.services[0].service_id, 1);
    }

    /// Collect `(pid, afc, has_pcr_flag, pcr)` for every packet.
    fn packets(out: &[u8]) -> Vec<(u16, u8, bool, i64)> {
        out.chunks(TS_PACKET_SIZE)
            .map(|packet| {
                let afc = (packet[3] >> 4) & 3;
                let mut has_pcr = false;
                let mut pcr = 0i64;
                if afc & 2 != 0 && packet[4] >= 7 && packet[5] & 0x10 != 0 {
                    has_pcr = true;
                    let b = &packet[6..12];
                    let base = (u64::from(b[0]) << 25)
                        | (u64::from(b[1]) << 17)
                        | (u64::from(b[2]) << 9)
                        | (u64::from(b[3]) << 1)
                        | u64::from(b[4] >> 7);
                    pcr = (base * 300 + u64::from(b[4] & 1) * 256 + u64::from(b[5])) as i64;
                }
                (pid(packet), afc, has_pcr, pcr)
            })
            .collect()
    }

    #[test]
    fn dedicated_pcr_pid_gets_pcr_only_packets() {
        let streams = [stream(CodecId::H264, MediaType::Video, 0)];
        let (io, shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MpegTsMuxer::new();
        muxer.write_header(&mut io, &streams).unwrap();
        // PCR on 0x200, which is not one of the output streams.
        muxer
            .set_programs(&[program(1, 0x1000, 0x0200, vec![0])])
            .unwrap();
        for i in 0..8i64 {
            let mut packet = Packet::from_slice(&[0xaa; 16]);
            packet.stream_index = 0;
            packet.pts = i * 3600;
            packet.dts = i * 3600;
            packet.duration = 3600;
            packet.flags = if i == 0 {
                PacketFlags::KEY
            } else {
                PacketFlags::empty()
            };
            muxer.write_packet(&mut io, &packet).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        let out = shared.lock().unwrap().clone();

        let pkts = packets(&out);
        let pcr_only: Vec<i64> = pkts
            .iter()
            .filter(|(pid, afc, has_pcr, _)| *pid == 0x0200 && *afc == 2 && *has_pcr)
            .map(|(_, _, _, pcr)| *pcr)
            .collect();
        assert!(
            pcr_only.len() >= 2,
            "expected repeated PCR-only packets, got {pcr_only:?}"
        );
        assert!(
            pcr_only.windows(2).all(|w| w[0] < w[1]),
            "PCR must increase: {pcr_only:?}"
        );
        // The PCR-only PID carries no payload.
        assert!(
            pkts.iter()
                .all(|(pid, afc, _, _)| *pid != 0x0200 || *afc == 2)
        );
        // The PMT advertises the dedicated PCR PID.
        let pmt = pkts.iter().position(|(p, _, _, _)| *p == 0x1000).unwrap();
        let pmt_bytes = &out[pmt * TS_PACKET_SIZE..(pmt + 1) * TS_PACKET_SIZE];
        assert_eq!(&pmt_bytes[4 + 1 + 8..4 + 1 + 10], &[0xe2, 0x00]);
    }

    #[test]
    fn set_programs_after_first_packet_is_rejected() {
        let streams = [stream(CodecId::H264, MediaType::Video, 0)];
        let (io, _shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MpegTsMuxer::new();
        muxer.write_header(&mut io, &streams).unwrap();
        let mut packet = Packet::from_slice(&[0xaa; 16]);
        packet.pts = 0;
        packet.dts = 0;
        packet.duration = 3600;
        packet.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &packet).unwrap();
        assert_eq!(
            muxer.set_programs(&[program(2, 0x1001, 0, vec![0])]).err(),
            Some(Error::InvalidArgument)
        );
    }

    /// First complete PSI section on `target_pid`. The sections written by
    /// these tests are short enough to fit in one TS packet.
    fn section(out: &[u8], target_pid: u16) -> Vec<u8> {
        for packet in out.chunks(TS_PACKET_SIZE) {
            if pid(packet) != target_pid || packet[3] & 0x10 == 0 || packet[1] & 0x40 == 0 {
                continue;
            }
            let packet: &[u8; TS_PACKET_SIZE] = packet.try_into().unwrap();
            let start = payload_start(packet);
            assert_eq!(packet[start], 0, "pointer field of a single-section packet");
            let payload = &packet[start + 1..];
            let len = 3 + (((payload[1] as usize & 0x0f) << 8) | payload[2] as usize);
            return payload[..len].to_vec();
        }
        panic!("no PSI section on pid {target_pid:#x}");
    }

    fn mux_one_video() -> Vec<u8> {
        mux(
            &[stream(CodecId::H264, MediaType::Video, 0)],
            &[(0, 0, 0, 3000, 0xaa, PacketFlags::KEY)],
        )
    }

    #[test]
    fn psi_sections_have_valid_crc_and_ffmpeg_fields() {
        let out = mux_one_video();
        let sdt = section(&out, SDT_PID);
        let pat = section(&out, PAT_PID);
        let pmt = section(&out, PMT_START_PID);
        for table in [&sdt, &pat, &pmt] {
            // A section with its CRC appended has a CRC residue of zero.
            assert_eq!(crc32_mpeg2(table), 0, "invalid section CRC");
        }

        // SDT: tsid 1, version 0/current, original network id 0xff01,
        // service 1, running status 4, one service descriptor.
        assert_eq!(sdt[0], SDT_TID);
        assert_eq!(u16::from_be_bytes([sdt[3], sdt[4]]), 0x0001);
        assert_eq!(sdt[5], 0xc1);
        assert_eq!(&sdt[6..8], &[0, 0], "section_number/last_section_number");
        assert_eq!(u16::from_be_bytes([sdt[8], sdt[9]]), 0xff01);
        assert_eq!(sdt[10], 0xff);
        assert_eq!(u16::from_be_bytes([sdt[11], sdt[12]]), 1);
        assert_eq!(sdt[13], 0xfc);
        assert_eq!(u16::from_be_bytes([sdt[14], sdt[15]]), 0x8014);
        assert_eq!(sdt[16], SERVICE_DESCRIPTOR);
        assert_eq!(sdt[17], 0x12);
        assert_eq!(sdt[18], MPEGTS_SERVICE_TYPE_DIGITAL_TV);
        assert_eq!(&sdt[19..26], &[6, b'F', b'F', b'm', b'p', b'e', b'g']);
        assert_eq!(
            &sdt[26..36],
            &[9, b'S', b'e', b'r', b'v', b'i', b'c', b'e', b'0', b'1']
        );

        // PAT: one program, number 1 -> PMT pid 0x1000.
        assert_eq!(pat[0], PAT_TID);
        assert_eq!(u16::from_be_bytes([pat[3], pat[4]]), 0x0001);
        assert_eq!(pat[5], 0xc1);
        assert_eq!(&pat[8..12], &[0x00, 0x01, 0xf0, 0x00]);

        // PMT: program 1, PCR pid 0x100, program_info_length 0, one H.264
        // stream on 0x100 with an empty ES info.
        assert_eq!(pmt[0], PMT_TID);
        assert_eq!(u16::from_be_bytes([pmt[3], pmt[4]]), 0x0001);
        assert_eq!(pmt[5], 0xc1);
        assert_eq!(u16::from_be_bytes([pmt[8], pmt[9]]), 0xe100);
        assert_eq!(u16::from_be_bytes([pmt[10], pmt[11]]), 0xf000);
        assert_eq!(pmt[12], STREAM_TYPE_VIDEO_H264);
        assert_eq!(&pmt[13..15], &[0xe1, 0x00]);
        assert_eq!(&pmt[15..17], &[0xf0, 0x00]);
    }

    /// Mux a single video packet after configuring metadata/options.
    fn mux_configured(configure: impl FnOnce(&mut MpegTsMuxer)) -> (Vec<u8>, MpegTsMuxer) {
        let streams = [stream(CodecId::H264, MediaType::Video, 0)];
        let (io, shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MpegTsMuxer::new();
        configure(&mut muxer);
        muxer.write_header(&mut io, &streams).unwrap();
        let mut packet = Packet::from_slice(&[0xaa; 16]);
        packet.pts = 0;
        packet.dts = 0;
        packet.duration = 3000;
        packet.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &packet).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        (shared.lock().unwrap().clone(), muxer)
    }

    #[test]
    fn context_metadata_names_the_default_service() {
        for (key, expected_name) in [
            ("service_name", "Meta TV"),
            // FFmpeg falls back from service_name to title.
            ("title", "Title TV"),
        ] {
            let (out, _) = mux_configured(|muxer| {
                muxer.set_metadata(key, expected_name).unwrap();
                muxer.set_metadata("service_provider", "Prov").unwrap();
            });
            let sdt = section(&out, SDT_PID);
            // service descriptor: tag, length, type, provider, service name
            assert_eq!(sdt[16], SERVICE_DESCRIPTOR);
            assert_eq!(sdt[18], MPEGTS_SERVICE_TYPE_DIGITAL_TV);
            assert_eq!(&sdt[19..24], &[4, b'P', b'r', b'o', b'v']);
            let mut name = vec![expected_name.len() as u8];
            name.extend_from_slice(expected_name.as_bytes());
            assert_eq!(&sdt[24..24 + name.len()], &name, "service name via {key}");
            assert_eq!(sdt[17] as usize, 1 + 5 + 1 + expected_name.len());
        }
    }

    #[test]
    fn psi_options_set_table_fields() {
        let (out, muxer) = mux_configured(|muxer| {
            for (key, value) in [
                ("mpegts_transport_stream_id", "0x1234"),
                ("mpegts_original_network_id", "0x4321"),
                ("mpegts_service_id", "42"),
                ("mpegts_service_type", "hevc_digital_hdtv"),
                ("mpegts_pmt_start_pid", "0x1f00"),
                ("tables_version", "7"),
            ] {
                muxer.set_option(key, value).unwrap();
            }
        });
        let sdt = section(&out, SDT_PID);
        let pat = section(&out, PAT_PID);
        let pmt = section(&out, 0x1f00);
        assert_eq!(u16::from_be_bytes([pat[3], pat[4]]), 0x1234);
        assert_eq!(u16::from_be_bytes([sdt[3], sdt[4]]), 0x1234);
        assert_eq!(u16::from_be_bytes([sdt[8], sdt[9]]), 0x4321);
        assert_eq!(u16::from_be_bytes([sdt[11], sdt[12]]), 42);
        assert_eq!(sdt[18], 0x1f);
        // version 7, current_next_indicator 1
        assert_eq!(sdt[5], 0xc1 | (7 << 1));
        assert_eq!(pat[5], 0xc1 | (7 << 1));
        assert_eq!(pmt[5], 0xc1 | (7 << 1));
        // PAT entry: program 42 -> PMT pid 0x1f00.
        assert_eq!(&pat[8..12], &[0x00, 0x2a, 0xff, 0x00]);
        assert_eq!(muxer.options().len(), 6);
    }

    #[test]
    fn invalid_psi_options_are_rejected() {
        let mut muxer = MpegTsMuxer::new();
        for (key, value) in [
            ("tables_version", "32"),
            ("mpegts_service_id", "0"),
            ("mpegts_transport_stream_id", "nope"),
            ("mpegts_service_type", "0"),
            ("mpegts_pmt_start_pid", "0x10"),
            ("mpegts_pmt_start_pid", "0x1ffb"),
        ] {
            assert_eq!(
                muxer.set_option(key, value).err(),
                Some(Error::InvalidArgument),
                "{key}={value}"
            );
        }
    }

    #[test]
    fn options_after_first_packet_are_rejected() {
        let streams = [stream(CodecId::H264, MediaType::Video, 0)];
        let (io, _shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MpegTsMuxer::new();
        muxer.write_header(&mut io, &streams).unwrap();
        let mut packet = Packet::from_slice(&[0xaa; 16]);
        packet.pts = 0;
        packet.dts = 0;
        packet.duration = 3600;
        packet.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &packet).unwrap();
        assert_eq!(
            muxer.set_option("tables_version", "1").err(),
            Some(Error::InvalidArgument)
        );
        assert_eq!(
            muxer.set_metadata("service_name", "late").err(),
            Some(Error::InvalidArgument)
        );
    }

    #[test]
    fn oversized_sections_are_rejected() {
        // 12 bytes of header/CRC + body: 1012 fits exactly in 1024 bytes,
        // one more byte does not (FFmpeg: AVERROR_INVALIDDATA).
        assert!(build_section(PAT_TID, 1, 0, 0xb000, &[0; 1012]).is_ok());
        assert_eq!(
            build_section(PAT_TID, 1, 0, 0xb000, &[0; 1013]).err(),
            Some(Error::InvalidData)
        );

        // A service descriptor longer than its 8-bit length field.
        let streams = [stream(CodecId::H264, MediaType::Video, 0)];
        let (io, _shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = MpegTsMuxer::new();
        muxer
            .set_metadata("service_name", &"n".repeat(200))
            .unwrap();
        muxer
            .set_metadata("service_provider", &"p".repeat(200))
            .unwrap();
        assert_eq!(
            muxer.write_header(&mut io, &streams).err(),
            Some(Error::InvalidArgument)
        );
    }
}
