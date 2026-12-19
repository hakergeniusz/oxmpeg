#![forbid(unsafe_code)]
//! FLV muxer, translated from FFmpeg's `libavformat/flvenc.c` (with constants
//! from `libavformat/flv.h`).
//!
//! File structure (all multi-byte integers big-endian):
//!
//!   [FLV header: "FLV" 01 flags 00000009 00000000]
//!   [script-data tag: onMetaData]
//!   [video/audio sequence-header tags (AVC/AAC, ...)]
//!   [media tags ...]
//!   [AVC/MPEG4 end-of-sequence tag]
//!
//! Every tag is `tag-type (1) | data-size (3) | timestamp (3+1) | stream-id (3)
//! | data | previous-tag-size (4)`. The previous-tag-size field equals
//! `data-size + 11`.
//!
//! AMF0 is used for the script-data tag. `put_amf_string` writes a 16-bit
//! big-endian length followed by the bytes, and `put_amf_double` writes the
//! `AMF_DATA_TYPE_NUMBER` marker followed by the raw IEEE-754 bits - exactly
//! matching `av_double2int()` in FFmpeg.
//!
//! FFmpeg patches the metadata's duration/filesize in `write_trailer` using
//! `avio_seek`. We build the metadata tag in memory first (so no seeking is
//! required for the header) and remember the absolute offsets of the two
//! doubles, which are patched in place when the stream is seekable. For
//! non-seekable output the initial guesses remain, matching FFmpeg's
//! behaviour (it logs a warning and leaves them untouched).
//!
//! Multitrack (enhanced FLV) features that require a per-stream `track_idx`
//! are not exposed by the Oxmpeg `Muxer` interface; the single-track path is
//! implemented in full. HEVC/VP9/AV1/Opus/FLAC/AC-3 use the enhanced-RTMP
//! "ex-header" layout with the already-built codec configuration record from
//! `extradata` (FFmpeg's `ff_isom_write_hvcc`/`vpcc`/`av1c` transforms are a
//! pipeline responsibility in Oxmpeg, as there is no bitstream-filter hook on
//! the muxer).

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideDataType};
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::{debug, error, trace, warn};

// --- flv.h constants -------------------------------------------------------

const FLV_HEADER_FLAG_HASVIDEO: u8 = 1;
const FLV_HEADER_FLAG_HASAUDIO: u8 = 4;

const FLV_TAG_TYPE_AUDIO: u8 = 0x08;
const FLV_TAG_TYPE_VIDEO: u8 = 0x09;
const FLV_TAG_TYPE_META: u8 = 0x12;

const FLV_IS_EX_HEADER: u8 = 0x80;
const FLV_CODECID_EX_HEADER: u8 = 9 << 4;

const FLV_SAMPLESSIZE_8BIT: u8 = 0;
const FLV_SAMPLESSIZE_16BIT: u8 = 1 << 1;
const FLV_SAMPLERATE_11025HZ: u8 = 1 << 2;
const FLV_SAMPLERATE_22050HZ: u8 = 2 << 2;
const FLV_SAMPLERATE_44100HZ: u8 = 3 << 2;

const FLV_FRAME_KEY: u8 = 1 << 4;
const FLV_FRAME_INTER: u8 = 2 << 4;

// Video CodecID values (flv_video_codec_ids).
const FLV_CODECID_H263: u8 = 2;
const FLV_CODECID_MPEG4: u8 = 9;
const FLV_CODECID_H264: u8 = 7;

// Enhanced-RTMP packet types (flv.h).
const PACKET_TYPE_SEQUENCE_START: u8 = 0;
const PACKET_TYPE_CODEDFRAMES: u8 = 1;
const PACKET_TYPE_CODEDFRAMES_X: u8 = 3;
const AUDIO_PACKET_TYPE_SEQUENCE_START: u8 = 0;
const AUDIO_PACKET_TYPE_CODEDFRAMES: u8 = 1;

// AMF0 data types (flv.h).
const AMF_DATA_TYPE_NUMBER: u8 = 0x00;
const AMF_DATA_TYPE_BOOL: u8 = 0x01;
const AMF_DATA_TYPE_STRING: u8 = 0x02;
const AMF_DATA_TYPE_OBJECT: u8 = 0x03;
const AMF_DATA_TYPE_MIXEDARRAY: u8 = 0x08;
const AMF_END_OF_OBJECT: u8 = 0x09;
const AMF_DATA_TYPE_ARRAY: u8 = 0x0a;

// 1 << 24: FFmpeg rejects packets whose tag would be this large.
const MAX_TAG_DATA_SIZE: usize = 1 << 24;

// --- big-endian writers ----------------------------------------------------

fn wb8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

fn wb16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn wb24(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
}

fn wb32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn io_wb24(io: &mut BufferedIo, v: u32) -> Result<()> {
    io.write_bytes(&[(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

fn io_put_timestamp(io: &mut BufferedIo, ts: i64) -> Result<()> {
    io_wb24(io, (ts as u32) & 0x00FF_FFFF)?;
    io.write_u8(((ts >> 24) & 0x7F) as u8)
}

fn io_put_f64(io: &mut BufferedIo, d: f64) -> Result<()> {
    io.write_bytes(&d.to_bits().to_be_bytes())
}

fn put_amf_string(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize);
    wb16(out, len as u16);
    out.extend_from_slice(&bytes[..len]);
}

/// `put_amf_double()` from flvenc.c. Returns the offset of the 8-byte value
/// (after the type marker) so the trailer can patch it in place.
fn put_amf_double(out: &mut Vec<u8>, d: f64) -> usize {
    wb8(out, AMF_DATA_TYPE_NUMBER);
    let value_pos = out.len();
    out.extend_from_slice(&d.to_bits().to_be_bytes());
    value_pos
}

fn put_amf_bool(out: &mut Vec<u8>, b: bool) {
    wb8(out, AMF_DATA_TYPE_BOOL);
    wb8(out, u8::from(b));
}

/// `put_amf_string()` on the output stream, used when the keyframe index is
/// written into the already-emitted metadata tag in `write_trailer`.
fn io_put_amf_string(io: &mut BufferedIo, s: &str) -> Result<()> {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize);
    io.write_u16be(len as u16)?;
    io.write_bytes(&bytes[..len])
}

/// `put_amf_dword_array()`: AMF array marker plus the element count.
fn io_put_amf_dword_array(io: &mut BufferedIo, count: u32) -> Result<()> {
    io.write_u8(AMF_DATA_TYPE_ARRAY)?;
    io.write_u32be(count)
}

fn io_put_amf_double(io: &mut BufferedIo, d: f64) -> Result<()> {
    io.write_u8(AMF_DATA_TYPE_NUMBER)?;
    io_put_f64(io, d)
}

/// Write one complete FLV tag, including the trailing "previous tag size".
fn write_tag(io: &mut BufferedIo, tag_type: u8, data: &[u8], ts: i64) -> Result<()> {
    write_tag_ex(io, tag_type, data, ts, 0)
}

/// `write_tag` with an explicit StreamID. FFmpeg's `flv->reserved` is 5 when a
/// stream has codec_tag 5 and is written in the StreamID field of media tags.
fn write_tag_ex(
    io: &mut BufferedIo,
    tag_type: u8,
    data: &[u8],
    ts: i64,
    stream_id: u8,
) -> Result<()> {
    io.write_u8(tag_type)?;
    io_wb24(io, data.len() as u32)?;
    io_put_timestamp(io, ts)?;
    io.write_bytes(&[0, 0, stream_id])?;
    io.write_bytes(data)?;
    io.write_u32be((data.len() + 11) as u32)
}

/// `ff_format_shift_data()` from libavformat/mux_utils.c: move everything from
/// `start` to the end of the file forward by `shift` bytes, so the keyframe
/// index can be inserted into the already-written metadata tag.
fn shift_data_forward(io: &mut BufferedIo, start: u64, shift: u64) -> Result<()> {
    if shift == 0 {
        return Ok(());
    }
    io.flush()?;
    let end = io.tell()?;
    if end <= start {
        return Ok(());
    }

    // Copy backwards so a chunk is never overwritten before it is read. The
    // chunk is at most `shift` bytes, which keeps destination and source
    // disjoint, and at most 8 MiB to bound memory.
    let mut remaining = end - start;
    while remaining > 0 {
        let chunk = remaining.min(shift).min(8 * 1024 * 1024) as usize;
        let read_pos = start + remaining - chunk as u64;
        io.seek(read_pos)?;
        let data = io.read_up_to(chunk)?;
        if data.is_empty() {
            break;
        }
        io.seek(read_pos + shift)?;
        io.write_bytes(&data)?;
        io.flush()?;
        if data.len() < chunk {
            // Short read: the source ends here, nothing left to relocate.
            break;
        }
        remaining -= chunk as u64;
    }
    Ok(())
}

// --- codec helpers ---------------------------------------------------------

fn make_tag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from_be_bytes([a, b, c, d])
}

/// The subset of `flv_video_codec_ids` available in Oxmpeg's `CodecId`, plus
/// the fourcc-based ids used by enhanced FLV.
fn video_codec_tag(codec_id: CodecId) -> Option<u32> {
    match codec_id {
        CodecId::H263 => Some(FLV_CODECID_H263 as u32),
        CodecId::Mpeg4 => Some(FLV_CODECID_MPEG4 as u32),
        CodecId::H264 => Some(FLV_CODECID_H264 as u32),
        CodecId::Hevc => Some(make_tag(b'h', b'v', b'c', b'1')),
        CodecId::Av1 => Some(make_tag(b'a', b'v', b'0', b'1')),
        CodecId::Vp9 => Some(make_tag(b'v', b'p', b'0', b'9')),
        _ => None,
    }
}

/// The subset of `flv_audio_codec_ids` available in Oxmpeg's `CodecId`.
/// Returns the *unshifted* 4-bit codec id (FFmpeg stores `tag >> 4`).
fn audio_codec_id(codec_id: CodecId) -> Option<u8> {
    match codec_id {
        CodecId::PcmU8 | CodecId::PcmS16be => Some(0),
        CodecId::Mp3 => Some(2),
        CodecId::PcmS16le => Some(3),
        CodecId::PcmAlaw => Some(7),
        CodecId::PcmMulaw => Some(8),
        // FLV_CODECID_EX_HEADER >> 4 - only needed for the codec support check.
        CodecId::Opus | CodecId::Flac | CodecId::Ac3 => Some(9),
        CodecId::Aac => Some(10),
        _ => None,
    }
}

fn codec_fourcc(codec_id: CodecId) -> Option<[u8; 4]> {
    match codec_id {
        CodecId::Aac => Some(*b"mp4a"),
        CodecId::Opus => Some(*b"Opus"),
        CodecId::Flac => Some(*b"fLaC"),
        CodecId::Mp3 => Some(*b".mp3"),
        CodecId::Ac3 => Some(*b"ac-3"),
        CodecId::H264 => Some(*b"avc1"),
        CodecId::Hevc => Some(*b"hvc1"),
        CodecId::Av1 => Some(*b"av01"),
        CodecId::Vp9 => Some(*b"vp09"),
        _ => None,
    }
}

fn is_extended_video(codec_id: CodecId) -> bool {
    matches!(codec_id, CodecId::Hevc | CodecId::Av1 | CodecId::Vp9)
}

fn is_extended_audio(codec_id: CodecId) -> bool {
    matches!(codec_id, CodecId::Opus | CodecId::Flac | CodecId::Ac3)
}

/// `get_audio_flags()` from flvenc.c.
fn get_audio_flags(par: &Stream) -> Result<u8> {
    let codec_id = par.codec_params.codec_id;
    let sample_rate = par.codec_params.sample_rate as i32;
    let channels = par.codec_params.channel_layout.nb_channels;
    let mut flags = if par.codec_params.bits_per_coded_sample == 16 {
        FLV_SAMPLESSIZE_16BIT
    } else {
        FLV_SAMPLESSIZE_8BIT
    };

    if codec_id == CodecId::Aac {
        // Specs force these parameters.
        return Ok(FLV_CODECID_AAC | FLV_SAMPLERATE_44100HZ | FLV_SAMPLESSIZE_16BIT | 1);
    }
    if is_extended_audio(codec_id) {
        // Only needed for the codec support check; real packets use the
        // enhanced-RTMP ex-header layout.
        return Ok(FLV_CODECID_EX_HEADER);
    }

    match sample_rate {
        48000 if codec_id == CodecId::Mp3 => {
            // 48khz mp3 is stored with 44k1 samplerate identifier.
            flags |= FLV_SAMPLERATE_44100HZ;
        }
        44100 => flags |= FLV_SAMPLERATE_44100HZ,
        22050 => flags |= FLV_SAMPLERATE_22050HZ,
        11025 => flags |= FLV_SAMPLERATE_11025HZ,
        // nellymoser only / not MP3 - no NellyMosher in Oxmpeg, so reject.
        16000 | 8000 | 5512 => {
            warn!(
                sample_rate,
                codec = codec_id.name(),
                "FLV does not support sample rate"
            );
            return Err(Error::InvalidArgument);
        }
        _ => {
            warn!(
                sample_rate,
                codec = codec_id.name(),
                "FLV does not support sample rate"
            );
            return Err(Error::InvalidArgument);
        }
    }

    if channels > 1 {
        flags |= 1; // FLV_STEREO
    }

    let codec_bits = audio_codec_id(codec_id).ok_or_else(|| {
        error!(
            codec = codec_id.name(),
            "Audio codec not compatible with FLV"
        );
        Error::InvalidArgument
    })?;

    flags |= match codec_id {
        CodecId::Mp3 => (codec_bits << 4) | FLV_SAMPLESSIZE_16BIT,
        CodecId::PcmU8 => (codec_bits << 4) | FLV_SAMPLESSIZE_8BIT,
        CodecId::PcmS16be | CodecId::PcmS16le | CodecId::PcmMulaw | CodecId::PcmAlaw => {
            (codec_bits << 4) | FLV_SAMPLESSIZE_16BIT
        }
        _ => return Err(Error::InvalidArgument),
    };
    Ok(flags)
}

const FLV_CODECID_AAC: u8 = 10 << 4;

// --- AVC configuration record ---------------------------------------------

/// Find NAL units in an Annex-B byte stream and return their payload ranges.
fn annexb_units(data: &[u8]) -> Vec<(usize, usize)> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut units = Vec::new();
    for (n, &begin) in starts.iter().enumerate() {
        // A 4-byte start code (00 00 00 01) leaves one trailing zero in the
        // preceding unit; trim it, as ff_nal_parse_units_buf() does.
        let mut end = starts.get(n + 1).copied().unwrap_or(data.len());
        if end > begin && data[end - 1] == 0 {
            end -= 1;
        }
        if end > begin {
            units.push((begin, end));
        }
    }
    units
}

/// `ff_isom_write_avcc()` from libavformat/avc.c. When `extradata` is already
/// an AVCDecoderConfigurationRecord (starts with 0x01), FFmpeg writes it
/// verbatim; otherwise an Annex-B SPS/PPS stream is converted.
fn build_avcc(extradata: &[u8]) -> Result<Vec<u8>> {
    if extradata.len() <= 6 {
        return Err(Error::InvalidData);
    }
    let has_start_code = extradata.len() >= 4
        && ((extradata[0] == 0 && extradata[1] == 0 && extradata[2] == 1)
            || (extradata[0] == 0 && extradata[1] == 0 && extradata[2] == 0 && extradata[3] == 1));
    if !has_start_code {
        return Ok(extradata.to_vec());
    }

    let mut sps: Vec<u8> = Vec::new();
    let mut pps: Vec<u8> = Vec::new();
    let mut nb_sps: u8 = 0;
    let mut nb_pps: u8 = 0;
    for (begin, end) in annexb_units(extradata) {
        let nal = &extradata[begin..end];
        if nal.is_empty() {
            continue;
        }
        match nal[0] & 0x1f {
            7 => {
                // SPS
                nb_sps = nb_sps.wrapping_add(1);
                if end - begin > u16::MAX as usize {
                    return Err(Error::InvalidData);
                }
                wb16(&mut sps, (end - begin) as u16);
                sps.extend_from_slice(nal);
            }
            8 => {
                // PPS
                nb_pps = nb_pps.wrapping_add(1);
                if end - begin > u16::MAX as usize {
                    return Err(Error::InvalidData);
                }
                wb16(&mut pps, (end - begin) as u16);
                pps.extend_from_slice(nal);
            }
            _ => {}
        }
    }
    if sps.len() < 6 || pps.is_empty() || nb_sps == 0 {
        return Err(Error::InvalidData);
    }

    let mut out = Vec::with_capacity(sps.len() + pps.len() + 6);
    wb8(&mut out, 1); // configurationVersion
    wb8(&mut out, sps[3]); // profile
    wb8(&mut out, sps[4]); // profile compatibility
    wb8(&mut out, sps[5]); // level
    wb8(&mut out, 0xff); // 6 bits reserved + 2 bits NAL length - 1
    wb8(&mut out, 0xe0 | (nb_sps & 0x1f));
    out.extend_from_slice(&sps);
    wb8(&mut out, nb_pps);
    out.extend_from_slice(&pps);
    Ok(out)
}

// --- per-stream state ------------------------------------------------------

#[derive(Clone, Debug)]
struct StreamCfg {
    index: usize,
    codec_id: CodecId,
    media_type: MediaType,
    /// FLV codec id for video, the 4-bit FLV id for audio.
    codec_tag: u32,
    audio_flags: u8,
    extradata: Vec<u8>,
    width: u32,
    height: u32,
    bit_rate: i64,
    sample_rate: u32,
    channels: i32,
    sample_size: u8,
    last_ts: i64,
    track_idx: usize,
}

impl StreamCfg {
    fn from_stream(stream: &Stream, track_idx: usize) -> Result<Self> {
        let par = &stream.codec_params;
        let codec_id = par.codec_id;
        let (codec_tag, audio_flags) = match par.media_type {
            MediaType::Video => {
                let tag = video_codec_tag(codec_id).ok_or_else(|| {
                    error!(
                        codec = codec_id.name(),
                        "Video codec not compatible with FLV"
                    );
                    Error::InvalidArgument
                })?;
                (tag, 0)
            }
            MediaType::Audio => {
                let flags = get_audio_flags(stream)?;
                let tag = audio_codec_id(codec_id).ok_or(Error::InvalidArgument)? as u32;
                (tag, flags)
            }
            MediaType::Data | MediaType::Subtitle => (0, 0),
            MediaType::Attachment => return Err(Error::InvalidArgument),
        };

        Ok(Self {
            index: stream.index,
            codec_id,
            media_type: par.media_type,
            codec_tag,
            audio_flags,
            extradata: par.extradata.clone(),
            width: par.width,
            height: par.height,
            bit_rate: par.bit_rate,
            sample_rate: par.sample_rate,
            channels: par.channel_layout.nb_channels,
            sample_size: if par.bits_per_coded_sample == 16 {
                16
            } else {
                8
            },
            last_ts: -1,
            track_idx,
        })
    }

    fn needs_sequence_header(&self) -> bool {
        match self.codec_id {
            // Legacy MP3 has no sequence header; only enhanced/multitrack MP3
            // carries the ex-header sequence start.
            CodecId::Mp3 => self.track_idx != 0,
            CodecId::Aac
            | CodecId::H264
            | CodecId::Mpeg4
            | CodecId::Hevc
            | CodecId::Av1
            | CodecId::Vp9
            | CodecId::Opus
            | CodecId::Flac
            | CodecId::Ac3 => true,
            _ => false,
        }
    }

    /// `flv_write_codec_header()` from flvenc.c (single-track path).
    fn build_codec_header(&self) -> Result<Option<Vec<u8>>> {
        if !self.needs_sequence_header() {
            return Ok(None);
        }
        let mut out = Vec::new();

        if self.media_type == MediaType::Audio {
            if is_extended_audio(self.codec_id)
                || (self.codec_id == CodecId::Mp3 && self.track_idx != 0)
            {
                if self.track_idx != 0 {
                    wb8(&mut out, FLV_CODECID_EX_HEADER | 0x05 /* Multitrack */);
                    wb8(&mut out, AUDIO_PACKET_TYPE_SEQUENCE_START);
                } else {
                    wb8(
                        &mut out,
                        FLV_CODECID_EX_HEADER | AUDIO_PACKET_TYPE_SEQUENCE_START,
                    );
                }
                if let Some(fourcc) = codec_fourcc(self.codec_id) {
                    out.extend_from_slice(&fourcc);
                }
                if self.track_idx != 0 {
                    wb8(&mut out, self.track_idx as u8);
                }
                out.extend_from_slice(&self.extradata);
            } else if self.codec_id == CodecId::Aac {
                wb8(&mut out, self.audio_flags);
                wb8(&mut out, 0); // AAC sequence header
                out.extend_from_slice(&self.extradata);
            }
        } else {
            if is_extended_video(self.codec_id)
                || (self.codec_id == CodecId::H264 && self.track_idx != 0)
            {
                if self.track_idx != 0 {
                    wb8(
                        &mut out,
                        FLV_IS_EX_HEADER | 0x06 /* Multitrack */ | FLV_FRAME_KEY,
                    );
                    wb8(&mut out, PACKET_TYPE_SEQUENCE_START);
                } else {
                    wb8(
                        &mut out,
                        FLV_IS_EX_HEADER | PACKET_TYPE_SEQUENCE_START | FLV_FRAME_KEY,
                    );
                }
                if let Some(fourcc) = codec_fourcc(self.codec_id) {
                    out.extend_from_slice(&fourcc);
                }
                if self.track_idx != 0 {
                    wb8(&mut out, self.track_idx as u8);
                }
                // FFmpeg calls ff_isom_write_hvcc/vpcc/av1c here. Oxmpeg passes
                // the configuration record from extradata through unchanged.
                out.extend_from_slice(&self.extradata);
            } else {
                wb8(&mut out, self.codec_tag as u8 | FLV_FRAME_KEY);
                wb8(&mut out, 0); // AVC sequence header
                wb24(&mut out, 0); // composition time
                if self.codec_id == CodecId::H264 {
                    out.extend_from_slice(&build_avcc(&self.extradata)?);
                } else if self.codec_id == CodecId::Mpeg4 {
                    out.extend_from_slice(&self.extradata);
                }
            }
        }
        if out.is_empty() {
            Ok(None)
        } else {
            Ok(Some(out))
        }
    }
}

// --- muxer state -----------------------------------------------------------

/// One entry of the `keyframes` AMF index (FFmpeg's `FLVFileposition`): the
/// position of a keyframe tag and its timestamp in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct KeyframeEntry {
    position: u64,
    timestamp: f64,
}

/// Offsets of the doubles inside the script-data tag that are patched in
/// `write_trailer` when the keyframe index is enabled (flvenc.c's
/// `*_offset` fields of `FLVContext`).
#[derive(Clone, Copy, Debug)]
struct IndexOffsets {
    datasize: u64,
    videosize: u64,
    audiosize: u64,
    lasttimestamp: u64,
    lastkeyframetimestamp: u64,
    lastkeyframelocation: u64,
    /// Start of the filepositions/times arrays (after the `keyframes` key and
    /// its object marker).
    keyframes_info: u64,
}

impl IndexOffsets {
    fn offset_by(self, base: u64) -> Self {
        Self {
            datasize: base + self.datasize,
            videosize: base + self.videosize,
            audiosize: base + self.audiosize,
            lasttimestamp: base + self.lasttimestamp,
            lastkeyframetimestamp: base + self.lastkeyframetimestamp,
            lastkeyframelocation: base + self.lastkeyframelocation,
            keyframes_info: base + self.keyframes_info,
        }
    }
}

/// FLV muxer state. Mirrors FFmpeg's `FLVContext` for the fields that are
/// reachable through the Oxmpeg `Muxer` interface.
struct FlvMuxer {
    streams: Vec<StreamCfg>,
    audio_index: Option<usize>,
    video_index: Option<usize>,
    data_index: Option<usize>,
    framerate: f64,
    duration_guess: f64,
    duration_offset: Option<u64>,
    filesize_offset: Option<u64>,
    /// FFmpeg's `flv->duration`, in milliseconds.
    duration_ms: i64,
    delay: Option<i64>,
    reserved: u8,
    /// `flvflags` `add_keyframe_index` was requested.
    add_keyframe_index: bool,
    /// The index is written only when the output can be shifted/patched.
    keyframe_index_active: bool,
    /// Keyframes collected while writing, in file order.
    keyframe_entries: Vec<KeyframeEntry>,
    /// Absolute positions of the patched index fields, when active.
    index_offsets: Option<IndexOffsets>,
    /// Position of the script-data tag's 24-bit data size.
    metadata_size_pos: u64,
    /// Script-data data size as first written.
    metadata_totalsize: u32,
    /// Position of the script-data tag's trailing PreviousTagSize.
    metadata_totalsize_pos: u64,
    /// Position of the first media tag (flv->datastart_offset).
    datastart_offset: u64,
    // Values accumulated by write_packet and patched into onMetaData.
    videosize: f64,
    audiosize: f64,
    datasize: f64,
    lasttimestamp: f64,
    lastkeyframetimestamp: f64,
    lastkeyframelocation: f64,
    /// No layout option may be changed once the header is on the wire.
    header_written: bool,
}

impl FlvMuxer {
    fn new() -> Self {
        Self {
            streams: Vec::new(),
            audio_index: None,
            video_index: None,
            data_index: None,
            framerate: 0.0,
            duration_guess: 0.0,
            duration_offset: None,
            filesize_offset: None,
            duration_ms: 0,
            delay: None,
            reserved: 0,
            add_keyframe_index: false,
            keyframe_index_active: false,
            keyframe_entries: Vec::new(),
            index_offsets: None,
            metadata_size_pos: 0,
            metadata_totalsize: 0,
            metadata_totalsize_pos: 0,
            datastart_offset: 0,
            videosize: 0.0,
            audiosize: 0.0,
            datasize: 0.0,
            lasttimestamp: 0.0,
            lastkeyframetimestamp: 0.0,
            lastkeyframelocation: 0.0,
            header_written: false,
        }
    }

    fn cfg_index(&self, stream_index: usize) -> Option<usize> {
        self.streams.iter().position(|c| c.index == stream_index)
    }

    /// Build the script-data tag body. Returns the body plus the offsets of
    /// the `duration` and `filesize` doubles inside it, and (when the keyframe
    /// index is active) the offsets of the fields patched by the trailer.
    fn build_metadata(&self) -> (Vec<u8>, usize, usize, Option<IndexOffsets>) {
        let mut out = Vec::new();

        // First event name as a string: "onMetaData".
        wb8(&mut out, AMF_DATA_TYPE_STRING);
        put_amf_string(&mut out, "onMetaData");

        // Mixed array (hash) with string/type/data tuples.
        wb8(&mut out, AMF_DATA_TYPE_MIXEDARRAY);
        let count_pos = out.len();
        wb32(&mut out, 0); // patched below
        let mut count: u32 = 2; // duration + filesize

        put_amf_string(&mut out, "duration");
        let duration_pos = put_amf_double(&mut out, self.duration_guess);

        if let Some(i) = self.video_index {
            let v = &self.streams[i];
            put_amf_string(&mut out, "width");
            put_amf_double(&mut out, v.width as f64);

            put_amf_string(&mut out, "height");
            put_amf_double(&mut out, v.height as f64);

            put_amf_string(&mut out, "videodatarate");
            put_amf_double(&mut out, v.bit_rate as f64 / 1024.0);

            if self.framerate != 0.0 {
                put_amf_string(&mut out, "framerate");
                put_amf_double(&mut out, self.framerate);
                count = count.wrapping_add(1);
            }

            put_amf_string(&mut out, "videocodecid");
            put_amf_double(&mut out, v.codec_tag as f64);
            count = count.wrapping_add(4);
        }

        if let Some(i) = self.audio_index {
            let a = &self.streams[i];
            put_amf_string(&mut out, "audiodatarate");
            put_amf_double(&mut out, a.bit_rate as f64 / 1024.0);

            put_amf_string(&mut out, "audiosamplerate");
            put_amf_double(&mut out, a.sample_rate as f64);

            put_amf_string(&mut out, "audiosamplesize");
            put_amf_double(&mut out, a.sample_size as f64);

            put_amf_string(&mut out, "stereo");
            put_amf_bool(&mut out, a.channels == 2);

            put_amf_string(&mut out, "audiocodecid");
            put_amf_double(&mut out, a.codec_tag as f64);
            count = count.wrapping_add(5);
        }

        if self.data_index.is_some() {
            put_amf_string(&mut out, "datastream");
            put_amf_double(&mut out, 0.0);
            count = count.wrapping_add(1);
        }

        put_amf_string(&mut out, "filesize");
        let filesize_pos = put_amf_double(&mut out, 0.0); // patched by write_trailer

        let mut index_offsets = None;
        if self.keyframe_index_active {
            // flvenc.c: the keyframe-index metadata. The `keyframes` object is
            // left open (only its marker is written); its filepositions/times
            // arrays and end marker are inserted by write_trailer.
            put_amf_string(&mut out, "hasVideo");
            put_amf_bool(&mut out, self.video_index.is_some());

            put_amf_string(&mut out, "hasKeyframes");
            put_amf_bool(&mut out, true);

            put_amf_string(&mut out, "hasAudio");
            put_amf_bool(&mut out, self.audio_index.is_some());

            put_amf_string(&mut out, "hasMetadata");
            put_amf_bool(&mut out, true);

            put_amf_string(&mut out, "canSeekToEnd");
            put_amf_bool(&mut out, true);

            put_amf_string(&mut out, "datasize");
            let datasize = put_amf_double(&mut out, 0.0);

            put_amf_string(&mut out, "videosize");
            let videosize = put_amf_double(&mut out, 0.0);

            put_amf_string(&mut out, "audiosize");
            let audiosize = put_amf_double(&mut out, 0.0);

            put_amf_string(&mut out, "lasttimestamp");
            let lasttimestamp = put_amf_double(&mut out, 0.0);

            put_amf_string(&mut out, "lastkeyframetimestamp");
            let lastkeyframetimestamp = put_amf_double(&mut out, 0.0);

            put_amf_string(&mut out, "lastkeyframelocation");
            let lastkeyframelocation = put_amf_double(&mut out, 0.0);

            put_amf_string(&mut out, "keyframes");
            wb8(&mut out, AMF_DATA_TYPE_OBJECT);
            let keyframes_info = out.len();
            count = count.wrapping_add(12);

            index_offsets = Some(IndexOffsets {
                datasize: datasize as u64,
                videosize: videosize as u64,
                audiosize: audiosize as u64,
                lasttimestamp: lasttimestamp as u64,
                lastkeyframetimestamp: lastkeyframetimestamp as u64,
                lastkeyframelocation: lastkeyframelocation as u64,
                keyframes_info: keyframes_info as u64,
            });
        }

        put_amf_string(&mut out, "");
        wb8(&mut out, AMF_END_OF_OBJECT);

        let count_bytes = count.to_be_bytes();
        out[count_pos..count_pos + 4].copy_from_slice(&count_bytes);
        (out, duration_pos, filesize_pos, index_offsets)
    }

    /// `put_eos_tag()` from flvenc.c.
    fn write_eos_tag(&self, io: &mut BufferedIo, cfg: &StreamCfg) -> Result<()> {
        let mut tag = cfg.codec_tag as u8 | FLV_FRAME_KEY;
        tag |= 1 << 4;
        let mut data = vec![tag, 2]; // AVC end of sequence
        wb24(&mut data, 0); // always 0 for AVC EOS
        write_tag(io, FLV_TAG_TYPE_VIDEO, &data, cfg.last_ts)
    }

    /// Write the AMF keyframe index into the already-emitted onMetaData tag.
    ///
    /// Follows flvenc.c `flv_write_trailer()` and `shift_data()`: the reserved
    /// fields are patched first, then the media data is shifted forward to
    /// make room for the filepositions/times arrays. Returns the shifted
    /// position of the old end of file.
    fn write_keyframe_index(&mut self, io: &mut BufferedIo, cur_pos: u64) -> Result<u64> {
        let Some(offsets) = self.index_offsets else {
            return Ok(cur_pos);
        };

        // Patch the accumulated values, in FFmpeg's order. Like flvenc.c,
        // lastkeyframelocation is patched *without* the index size: it is
        // only known after shift_data() has computed it.
        for (offset, value) in [
            (offsets.videosize, self.videosize),
            (offsets.audiosize, self.audiosize),
            (offsets.lasttimestamp, self.lasttimestamp),
            (offsets.lastkeyframetimestamp, self.lastkeyframetimestamp),
            (offsets.lastkeyframelocation, self.lastkeyframelocation),
        ] {
            io.seek(offset)?;
            io_put_f64(io, value)?;
        }
        io.seek(cur_pos)?;

        // shift_data(): (2+13) + (2+5) + two arrays of 5 + 9 per entry + 3.
        let index_size = 18 * self.keyframe_entries.len() as u64 + 35;

        shift_data_forward(io, offsets.keyframes_info, index_size)?;

        io.seek(self.metadata_size_pos)?;
        io_wb24(io, self.metadata_totalsize + index_size as u32)?;
        io.seek(self.metadata_totalsize_pos + index_size)?;
        io.write_u32be(self.metadata_totalsize + 11 + index_size as u32)?;

        io.seek(offsets.keyframes_info)?;
        io_put_amf_string(io, "filepositions")?;
        io_put_amf_dword_array(io, self.keyframe_entries.len() as u32)?;
        for entry in &self.keyframe_entries {
            io_put_amf_double(io, (entry.position + index_size) as f64)?;
        }
        io_put_amf_string(io, "times")?;
        io_put_amf_dword_array(io, self.keyframe_entries.len() as u32)?;
        for entry in &self.keyframe_entries {
            io_put_amf_double(io, entry.timestamp)?;
        }
        io_put_amf_string(io, "")?;
        io.write_u8(AMF_END_OF_OBJECT)?;

        Ok(cur_pos + index_size)
    }
}

impl Muxer for FlvMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }

        // The keyframe index is inserted by shifting the media data in the
        // trailer, which needs a seekable output. FFmpeg assumes one; degrade
        // to a plain FLV instead of writing an index that cannot be patched.
        self.keyframe_index_active = self.add_keyframe_index && io.is_seekable();
        if self.add_keyframe_index && !io.is_seekable() {
            warn!("non-seekable output: FLV keyframe index disabled");
        }

        let mut video_ctr = 0usize;
        let mut audio_ctr = 0usize;
        for stream in streams {
            let par = &stream.codec_params;
            match par.media_type {
                MediaType::Video => {
                    // flvenc.c flv_init(): the keyframe index has room for the
                    // positions of a single video stream only.
                    if self.add_keyframe_index && video_ctr > 0 {
                        error!("at most one video stream is supported in FLV with keyframe index");
                        return Err(Error::InvalidArgument);
                    }
                    let cfg = StreamCfg::from_stream(stream, video_ctr)?;
                    if self.video_index.is_none() {
                        self.video_index = Some(self.streams.len());
                    }
                    self.framerate = if stream.time_base.num > 0 && stream.time_base.den > 0 {
                        stream.time_base.den as f64 / stream.time_base.num as f64
                    } else {
                        0.0
                    };
                    self.streams.push(cfg);
                    video_ctr = video_ctr.wrapping_add(1);
                }
                MediaType::Audio => {
                    let cfg = StreamCfg::from_stream(stream, audio_ctr)?;
                    if self.audio_index.is_none() {
                        self.audio_index = Some(self.streams.len());
                    }
                    self.streams.push(cfg);
                    audio_ctr = audio_ctr.wrapping_add(1);
                }
                MediaType::Data | MediaType::Subtitle => {
                    let cfg = StreamCfg::from_stream(stream, 0)?;
                    if self.data_index.is_none() {
                        self.data_index = Some(self.streams.len());
                    }
                    self.streams.push(cfg);
                }
                MediaType::Attachment => return Err(Error::InvalidArgument),
            }
        }

        // Guess the duration from stream metadata, as FFmpeg does with
        // `s->duration / AV_TIME_BASE`. The trailer patches it when packets
        // were written.
        for stream in streams {
            let seconds = stream.duration as f64 * stream.time_base.to_f64();
            if seconds.is_finite() && seconds > self.duration_guess {
                self.duration_guess = seconds;
            }
        }

        // "FLV" + version + flags + offset of first tag + previous tag size.
        io.write_bytes(b"FLV")?;
        io.write_u8(1)?;
        let mut flags = 0u8;
        if self.audio_index.is_some() {
            flags |= FLV_HEADER_FLAG_HASAUDIO;
        }
        if self.video_index.is_some() {
            flags |= FLV_HEADER_FLAG_HASVIDEO;
        }
        io.write_u8(flags)?;
        io.write_u32be(9)?;
        io.write_u32be(0)?;
        let mut pos = 13u64;

        // FFmpeg writes a special 8-byte message for streams with codec_tag 5.
        for stream in streams {
            if stream.codec_params.codec_tag == 5 {
                io.write_u8(8)?; // message type
                io_wb24(io, 0)?; // include flags
                io_wb24(io, 0)?; // timestamp
                io.write_u32be(0)?; // reserved
                io.write_u32be(11)?; // size
                self.reserved = 5;
                pos = pos.wrapping_add(11);
            }
        }

        // Script-data tag. Build it in memory so no seeking is needed here.
        let (metadata, duration_pos, filesize_pos, index_offsets) = self.build_metadata();
        self.duration_offset = Some(pos + 11 + duration_pos as u64);
        self.filesize_offset = Some(pos + 11 + filesize_pos as u64);
        self.index_offsets = index_offsets.map(|o| o.offset_by(pos + 11));
        if self.keyframe_index_active {
            self.metadata_size_pos = pos + 1;
            self.metadata_totalsize = metadata.len() as u32;
            self.metadata_totalsize_pos = pos + 11 + metadata.len() as u64;
        }
        write_tag(io, FLV_TAG_TYPE_META, &metadata, 0)?;

        // Sequence headers (AVC/AAC/...).
        for i in 0..self.streams.len() {
            let data = self.streams[i].build_codec_header()?;
            if let Some(data) = data {
                let tag_type = if self.streams[i].media_type == MediaType::Audio {
                    FLV_TAG_TYPE_AUDIO
                } else {
                    FLV_TAG_TYPE_VIDEO
                };
                write_tag(io, tag_type, &data, 0)?;
            }
        }

        self.datastart_offset = io.tell()?;
        self.header_written = true;

        trace!(streams = streams.len(), flags, "FLV header written");
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        // flvenc.c FLVContext accounting for the keyframe index measures the
        // bytes written by this call from cur_offset.
        let cur_offset = io.tell()?;
        let cfg_index = self
            .cfg_index(packet.stream_index)
            .ok_or(Error::StreamNotFound)?;
        let cfg = self.streams[cfg_index].clone();
        let mut data = packet.data.data().to_vec();

        // FFmpeg's flv_check_bitstream() would attach aac_adtstoasc / bsf
        // extract_extradata. Oxmpeg has no muxer-side BSF hook, so the pipeline
        // must supply raw AAC and AVCC/HVCC extradata.
        if cfg.codec_id == CodecId::Aac
            && data.len() > 2
            && (u16::from_be_bytes([data[0], data[1]]) & 0xfff0) == 0xfff0
        {
            warn!("Malformed AAC bitstream detected: use the aac_adtstoasc bitstream filter");
            return Err(Error::InvalidData);
        }

        if self.delay.is_none() {
            self.delay = Some(packet.dts.wrapping_neg());
        }
        if packet.dts < self.delay.unwrap_or(0).wrapping_neg() {
            warn!("Packets are not in the proper order with respect to DTS");
            return Err(Error::InvalidArgument);
        }
        if matches!(
            cfg.codec_id,
            CodecId::H264 | CodecId::Mpeg4 | CodecId::Hevc | CodecId::Av1 | CodecId::Vp9
        ) && packet.pts == oxmpeg_core::timestamp::NOPTS_VALUE
        {
            error!("Packet is missing PTS");
            return Err(Error::InvalidArgument);
        }

        if cfg.last_ts < packet.dts {
            self.streams[cfg_index].last_ts = packet.dts;
        }
        // Conservative pre-check (FFmpeg: size + flags_size >= 1 << 24).
        if data.len() + 32 >= MAX_TAG_DATA_SIZE {
            error!(size = data.len(), "Too large FLV packet");
            return Err(Error::InvalidArgument);
        }

        let ts = packet.dts;
        let frametype = if packet.flags.contains(PacketFlags::KEY) {
            FLV_FRAME_KEY
        } else {
            FLV_FRAME_INTER
        };

        let tag_type = match cfg.media_type {
            MediaType::Video => FLV_TAG_TYPE_VIDEO,
            MediaType::Audio => FLV_TAG_TYPE_AUDIO,
            MediaType::Data | MediaType::Subtitle => FLV_TAG_TYPE_META,
            MediaType::Attachment => return Err(Error::InvalidArgument),
        };

        let mut tag_data = Vec::with_capacity(data.len() + 16);

        if cfg.media_type == MediaType::Data || cfg.media_type == MediaType::Subtitle {
            if cfg.codec_id == CodecId::SubText {
                // The text is written as an AMF0 string with a 16-bit length.
                wb8(&mut tag_data, AMF_DATA_TYPE_STRING);
                put_amf_string(&mut tag_data, "onTextData");
                wb8(&mut tag_data, AMF_DATA_TYPE_MIXEDARRAY);
                wb32(&mut tag_data, 2);
                put_amf_string(&mut tag_data, "type");
                wb8(&mut tag_data, AMF_DATA_TYPE_STRING);
                put_amf_string(&mut tag_data, "Text");
                put_amf_string(&mut tag_data, "text");
                wb8(&mut tag_data, AMF_DATA_TYPE_STRING);
                let text = String::from_utf8_lossy(&data);
                put_amf_string(&mut tag_data, &text);
                put_amf_string(&mut tag_data, "");
                wb8(&mut tag_data, AMF_END_OF_OBJECT);
            } else {
                tag_data.append(&mut data);
            }
        } else if is_extended_video(cfg.codec_id)
            || (cfg.codec_id == CodecId::H264 && cfg.track_idx != 0)
        {
            let h26456 = matches!(cfg.codec_id, CodecId::H264 | CodecId::Hevc);
            let mut pkttype = PACKET_TYPE_CODEDFRAMES;
            if h26456 && packet.pts == packet.dts {
                pkttype = PACKET_TYPE_CODEDFRAMES_X;
            }
            if cfg.track_idx != 0 {
                wb8(&mut tag_data, FLV_IS_EX_HEADER | 0x06 | frametype);
                wb8(&mut tag_data, pkttype);
            } else {
                wb8(&mut tag_data, FLV_IS_EX_HEADER | pkttype | frametype);
            }
            if let Some(fourcc) = codec_fourcc(cfg.codec_id) {
                tag_data.extend_from_slice(&fourcc);
            }
            if cfg.track_idx != 0 {
                wb8(&mut tag_data, cfg.track_idx as u8);
            }
            if h26456 && pkttype == PACKET_TYPE_CODEDFRAMES {
                wb24(&mut tag_data, packet.pts.wrapping_sub(packet.dts) as u32);
            }
            tag_data.extend_from_slice(&data);
        } else if is_extended_audio(cfg.codec_id)
            || (cfg.codec_id == CodecId::Aac && cfg.track_idx != 0)
        {
            if cfg.track_idx != 0 {
                wb8(&mut tag_data, FLV_CODECID_EX_HEADER | 0x05);
                wb8(&mut tag_data, AUDIO_PACKET_TYPE_CODEDFRAMES);
            } else {
                wb8(
                    &mut tag_data,
                    FLV_CODECID_EX_HEADER | AUDIO_PACKET_TYPE_CODEDFRAMES,
                );
            }
            if let Some(fourcc) = codec_fourcc(cfg.codec_id) {
                tag_data.extend_from_slice(&fourcc);
            }
            if cfg.track_idx != 0 {
                wb8(&mut tag_data, cfg.track_idx as u8);
            }
            tag_data.extend_from_slice(&data);
        } else {
            let flags = if cfg.media_type == MediaType::Video {
                cfg.codec_tag as u8 | frametype
            } else {
                cfg.audio_flags
            };
            wb8(&mut tag_data, flags);
            match cfg.codec_id {
                CodecId::Aac => {
                    wb8(&mut tag_data, 1); // AAC raw
                }
                CodecId::H264 | CodecId::Mpeg4 => {
                    wb8(&mut tag_data, 1); // AVC NALU
                    wb24(&mut tag_data, packet.pts.wrapping_sub(packet.dts) as u32);
                }
                _ => {}
            }
            tag_data.extend_from_slice(&data);
        }

        if tag_data.len() >= MAX_TAG_DATA_SIZE {
            error!(size = tag_data.len(), "Too large FLV packet");
            return Err(Error::InvalidArgument);
        }
        // The index entry points at the tag header, like FFmpeg's cur_offset
        // (which is taken at the top of flv_write_packet).
        let tag_offset = io.tell()?;
        write_tag_ex(io, tag_type, &tag_data, ts, self.reserved)?;

        // flv->duration = FFMAX(flv->duration, pkt->pts + flv->delay + pkt->duration)
        if matches!(cfg.media_type, MediaType::Video | MediaType::Audio) {
            let packet_end = packet
                .pts
                .wrapping_add(self.delay.unwrap_or(0))
                .wrapping_add(packet.duration);
            if packet_end > self.duration_ms {
                self.duration_ms = packet_end;
            }
        }

        // NEW_EXTRADATA updates the codec header tag in place in FFmpeg; with
        // our in-memory header we append a fresh sequence-header tag instead.
        for side in &packet.side_data {
            if side.data_type == PacketSideDataType::NewExtradata && !side.data.is_empty() {
                self.streams[cfg_index].extradata = side.data.clone();
                if let Some(new_header) = self.streams[cfg_index].build_codec_header()? {
                    write_tag(io, tag_type, &new_header, ts)?;
                }
            }
        }

        // flvenc.c: collect keyframe positions and per-kind sizes for the AMF
        // index written by the trailer.
        if self.keyframe_index_active {
            let written = io.tell()?.wrapping_sub(cur_offset) as f64;
            match cfg.media_type {
                MediaType::Video => {
                    self.videosize += written;
                    self.lasttimestamp = packet.dts as f64 / 1000.0;
                    if packet.flags.contains(PacketFlags::KEY) {
                        self.lastkeyframetimestamp = self.lasttimestamp;
                        self.lastkeyframelocation = tag_offset as f64;
                        self.keyframe_entries.push(KeyframeEntry {
                            position: tag_offset,
                            timestamp: self.lasttimestamp,
                        });
                    }
                }
                MediaType::Audio => self.audiosize += written,
                _ => {}
            }
        }

        trace!(
            stream_index = packet.stream_index,
            ts,
            size = data.len(),
            "FLV packet written"
        );
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        let mut cur_pos = io.tell()?;

        // flvenc.c writes the keyframe index (and shifts the media data) before
        // the end-of-sequence tag.
        if self.keyframe_index_active && io.is_seekable() {
            cur_pos = self.write_keyframe_index(io, cur_pos)?;
            io.seek(cur_pos)?;
        }

        // Add the AVC end-of-sequence tag for H.264/MPEG-4 video streams.
        for i in 0..self.streams.len() {
            let isvideo = self.streams[i].media_type == MediaType::Video;
            let codec = self.streams[i].codec_id;
            if isvideo && (codec == CodecId::H264 || codec == CodecId::Mpeg4) {
                let cfg = self.streams[i].clone();
                self.write_eos_tag(io, &cfg)?;
            }
        }

        let end = io.tell()?;
        if io.is_seekable() {
            if self.keyframe_index_active
                && let Some(offsets) = self.index_offsets
            {
                self.datasize = end.wrapping_sub(self.datastart_offset) as f64;
                io.seek(offsets.datasize)?;
                io_put_f64(io, self.datasize)?;
            }
            if let Some(offset) = self.duration_offset {
                io.seek(offset)?;
                io_put_f64(io, self.duration_ms as f64 / 1000.0)?;
            }
            if let Some(offset) = self.filesize_offset {
                io.seek(offset)?;
                io_put_f64(io, end as f64)?;
            }
            io.seek(end)?;
        } else {
            warn!("non-seekable output: FLV duration/filesize not patched");
        }
        io.flush()?;
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        if self.header_written && key == "flvflags" {
            return Err(Error::Other(
                "flvflags cannot be set after the FLV header is written".into(),
            ));
        }
        if key == "flvflags" {
            for flag in value.split(['+', ',', ' ']).filter(|f| !f.is_empty()) {
                match flag {
                    "add_keyframe_index" => self.add_keyframe_index = true,
                    // The other FFmpeg flvflags (aac_seq_header_detect,
                    // no_sequence_end, no_metadata, no_duration_filesize) are
                    // not implemented by this muxer.
                    _ => debug!(flag, "ignoring unsupported flvflags value"),
                }
            }
        }
        Ok(())
    }
}

/// Muxer factory registration, following `oxmpeg-format-ivf-mux`.
struct FlvMuxerFactory;

impl MuxerFactory for FlvMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "flv",
            long_name: "FLV (Flash Video)",
            extensions: "flv",
            mime_types: "video/x-flv",
            flags: OutputFormatFlags::GLOBALHEADER
                .union(OutputFormatFlags::VARIABLE_FPS)
                .union(OutputFormatFlags::TS_NONSTRICT),
            audio_codec: CodecId::Mp3,
            video_codec: CodecId::H263,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(FlvMuxer::new()))
    }
}

inventory::submit!(&FlvMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::rational::Rational;
    use oxmpeg_format::io::IoContext;

    use super::*;

    /// In-memory IoContext, shared with the test through `Arc<Mutex<_>>`.
    struct MemoryIo {
        shared: Arc<Mutex<Vec<u8>>>,
        pos: usize,
        seekable: bool,
    }

    impl MemoryIo {
        fn new(seekable: bool) -> (Self, Arc<Mutex<Vec<u8>>>) {
            let shared = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    shared: Arc::clone(&shared),
                    pos: 0,
                    seekable,
                },
                shared,
            )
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
            assert!(self.seekable, "seek() on non-seekable MemoryIo");
            let shared = self.shared.lock().unwrap();
            let new_pos = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => shared.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = new_pos.max(0) as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.shared.lock().unwrap().len() as u64)
        }

        fn is_seekable(&self) -> bool {
            self.seekable
        }
    }

    fn video_stream(id: CodecId, w: u32, h: u32, tb: Rational, duration: i64) -> Stream {
        let mut par = CodecParameters::new(id, MediaType::Video);
        par.width = w;
        par.height = h;
        let mut s = Stream::new(0, par);
        s.time_base = tb;
        s.duration = duration;
        s
    }

    fn audio_stream(
        id: CodecId,
        rate: u32,
        channels: i32,
        bit_rate: i64,
        extradata: &[u8],
    ) -> Stream {
        let mut par = CodecParameters::new(id, MediaType::Audio);
        par.sample_rate = rate;
        par.channel_layout = if channels == 1 {
            oxmpeg_core::channel_layout::ChannelLayout::mono()
        } else {
            oxmpeg_core::channel_layout::ChannelLayout::stereo()
        };
        par.bit_rate = bit_rate;
        par.bits_per_coded_sample = 16;
        par.extradata = extradata.to_vec();
        Stream::new(0, par)
    }

    fn be24(b: &[u8]) -> u32 {
        (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32
    }

    fn f64_at(b: &[u8]) -> f64 {
        f64::from_bits(u64::from_be_bytes(b[..8].try_into().unwrap()))
    }

    fn write_all(
        streams: &[Stream],
        packets: &[(i64, i64, i64, &[u8], PacketFlags)],
        seekable: bool,
    ) -> Vec<u8> {
        let (io, shared) = MemoryIo::new(seekable);
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = FlvMuxer::new();
        muxer.write_header(&mut io, streams).unwrap();
        for (pts, dts, duration, payload, flags) in packets {
            let mut p = Packet::from_slice(payload);
            p.pts = *pts;
            p.dts = *dts;
            p.duration = *duration;
            p.flags = *flags;
            p.stream_index = 0;
            muxer.write_packet(&mut io, &p).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        shared.lock().unwrap().clone()
    }

    #[test]
    fn flv_header_and_metadata_layout() {
        let mut stream = video_stream(CodecId::H264, 64, 48, Rational::new(1, 5), 2);
        stream.codec_params.extradata = vec![
            0x01, 0x42, 0xc0, 0x0a, 0xff, 0xe1, 0x00, 0x02, 0x67, 0x42, 0x00, 0x00, 0x03,
        ];
        let bytes = write_all(&[stream], &[], true);

        assert_eq!(&bytes[0..3], b"FLV");
        assert_eq!(bytes[3], 1); // version
        assert_eq!(bytes[4], FLV_HEADER_FLAG_HASVIDEO);
        assert_eq!(u32::from_be_bytes(bytes[5..9].try_into().unwrap()), 9);
        assert_eq!(u32::from_be_bytes(bytes[9..13].try_into().unwrap()), 0);

        // First tag is script data.
        assert_eq!(bytes[13], FLV_TAG_TYPE_META);
        let meta_size = be24(&bytes[14..17]) as usize;
        assert_eq!(meta_size, 159, "onMetaData size must match ffmpeg flvenc.c");
        // metadata tag + AVC sequence-header tag + AVC end-of-sequence tag.
        assert_eq!(bytes.len(), 13 + 15 + meta_size + (15 + 18) + (15 + 5));
        assert_eq!(&bytes[24..27], &[0x02, 0x00, 0x0a]); // AMF string "onMetaData"
        assert_eq!(&bytes[27..37], b"onMetaData");
        assert_eq!(bytes[37], AMF_DATA_TYPE_MIXEDARRAY);
        assert_eq!(u32::from_be_bytes(bytes[38..42].try_into().unwrap()), 7);
    }

    #[test]
    fn amf_primitives_match_ffmpeg() {
        let mut v = Vec::new();
        put_amf_string(&mut v, "onMetaData");
        assert_eq!(&v[..2], &[0x00, 0x0a]);
        assert_eq!(&v[2..], b"onMetaData");

        let mut v = Vec::new();
        let pos = put_amf_double(&mut v, 0.4);
        assert_eq!(v[0], AMF_DATA_TYPE_NUMBER);
        assert_eq!(pos, 1);
        assert_eq!(
            f64::from_bits(u64::from_be_bytes(v[1..9].try_into().unwrap())),
            0.4
        );

        let mut v = Vec::new();
        put_amf_bool(&mut v, true);
        assert_eq!(v, vec![AMF_DATA_TYPE_BOOL, 1]);
    }

    #[test]
    fn audio_flags_for_aac_and_pcm() {
        let aac = audio_stream(CodecId::Aac, 44100, 2, 32000, &[0x12, 0x10]);
        assert_eq!(get_audio_flags(&aac).unwrap(), 0xaf);

        let mp3 = audio_stream(CodecId::Mp3, 44100, 2, 128000, &[]);
        let flags = get_audio_flags(&mp3).unwrap();
        assert_eq!(
            flags,
            2 << 4 | FLV_SAMPLERATE_44100HZ | FLV_SAMPLESSIZE_16BIT | 1
        );

        let pcm = audio_stream(CodecId::PcmS16le, 44100, 1, 0, &[]);
        let flags = get_audio_flags(&pcm).unwrap();
        assert_eq!(
            flags,
            3 << 4 | FLV_SAMPLERATE_44100HZ | FLV_SAMPLESSIZE_16BIT
        );

        let mut bad = audio_stream(CodecId::Mp3, 48000, 2, 0, &[]);
        bad.codec_params.sample_rate = 22050;
        assert!(get_audio_flags(&bad).is_ok());
    }

    #[test]
    fn avcc_passthrough_and_annexb_conversion() {
        let avcc = [0x01, 0x42, 0xc0, 0x0a, 0xff, 0xe1, 0x00, 0x02, 0x67, 0x42];
        assert_eq!(build_avcc(&avcc).unwrap(), avcc);

        // Annex-B: 4-byte start code + SPS, 3-byte start code + PPS.
        let annexb = [
            0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0xc0, 0x0a, 0x00, 0x00, 0x01, 0x68, 0xce,
        ];
        let out = build_avcc(&annexb).unwrap();
        assert_eq!(out[0], 1);
        assert_eq!(out[1], 0x42); // profile from SPS
        assert_eq!(out[4], 0xff);
        assert_eq!(out[5], 0xe1); // one SPS
    }

    #[test]
    fn rejects_empty_and_unsupported_streams() {
        let (io, _) = MemoryIo::new(true);
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = FlvMuxer::new();
        assert_eq!(muxer.write_header(&mut io, &[]), Err(Error::StreamNotFound));

        let stream = video_stream(CodecId::Vp8, 64, 48, Rational::new(1, 30), 0);
        let (io, _) = MemoryIo::new(true);
        let mut io = BufferedIo::new(Box::new(io));
        assert_eq!(
            muxer.write_header(&mut io, &[stream]),
            Err(Error::InvalidArgument)
        );
    }

    #[test]
    fn audio_sequence_header_and_raw_tag() {
        let mut stream = audio_stream(CodecId::Aac, 44100, 2, 32000, &[0x12, 0x10]);
        stream.duration = 123;
        stream.time_base = Rational::new(1, 1000);
        let packets = [
            (0, 0, 23, &b"\x01\x02\x03"[..], PacketFlags::KEY),
            (23, 23, 23, &b"\x04\x05"[..], PacketFlags::empty()),
        ];
        let bytes = write_all(&[stream], &packets, true);

        assert_eq!(bytes[4], FLV_HEADER_FLAG_HASAUDIO);
        // Metadata tag: type, size, ts, streamid.
        assert_eq!(bytes[13], FLV_TAG_TYPE_META);
        let meta_size = be24(&bytes[14..17]) as usize;
        // Sequence header tag follows the metadata tag.
        let seq = 13 + 15 + meta_size;
        assert_eq!(bytes[seq], FLV_TAG_TYPE_AUDIO);
        assert_eq!(be24(&bytes[seq + 1..]), 4); // af 00 12 10
        assert_eq!(&bytes[seq + 11..seq + 15], &[0xaf, 0x00, 0x12, 0x10]);
        assert_eq!(
            u32::from_be_bytes(bytes[seq + 15..seq + 19].try_into().unwrap()),
            15
        );

        // First raw AAC tag.
        let raw = seq + 19;
        assert_eq!(bytes[raw], FLV_TAG_TYPE_AUDIO);
        assert_eq!(be24(&bytes[raw + 1..]), 5); // af 01 + 3 bytes
        assert_eq!(&bytes[raw + 11..raw + 14], &[0xaf, 0x01, 0x01]);
        assert_eq!(be24(&bytes[raw + 4..]), 0); // timestamp 0
    }

    #[test]
    fn video_packet_timestamps_and_eos() {
        let mut stream = video_stream(CodecId::H264, 64, 48, Rational::new(1, 5), 2);
        stream.codec_params.extradata = vec![
            0x01, 0x42, 0xc0, 0x0a, 0xff, 0xe1, 0x00, 0x02, 0x67, 0x42, 0x00, 0x00, 0x03,
        ];
        let packets = [
            (
                0,
                0,
                200,
                &b"\x00\x00\x00\x02\x65\xaa"[..],
                PacketFlags::KEY,
            ),
            (
                200,
                200,
                200,
                &b"\x00\x00\x00\x02\x41\xbb"[..],
                PacketFlags::empty(),
            ),
        ];
        let bytes = write_all(&[stream], &packets, true);
        assert_eq!(bytes[4], FLV_HEADER_FLAG_HASVIDEO);

        // Walk tags and verify types, timestamps and sizes.
        let mut pos = 13usize;
        let mut tags = Vec::new();
        while pos < bytes.len() {
            let ty = bytes[pos];
            let size = be24(&bytes[pos + 1..]) as usize;
            let ts = be24(&bytes[pos + 4..]) as i64 | ((bytes[pos + 7] as i64 & 0x7f) << 24);
            let prev =
                u32::from_be_bytes(bytes[pos + 11 + size..pos + 15 + size].try_into().unwrap());
            assert_eq!(prev as usize, size + 11);
            tags.push((ty, size, ts));
            pos += 15 + size;
        }
        assert_eq!(tags.len(), 5); // metadata, sequence header, 2 packets, EOS
        assert_eq!(tags[0].0, FLV_TAG_TYPE_META);
        assert_eq!(tags[1].0, FLV_TAG_TYPE_VIDEO);
        assert_eq!(
            &bytes[13 + 15 + be24(&bytes[14..17]) as usize + 11..][..5],
            &[0x17, 0, 0, 0, 0]
        );
        assert_eq!(tags[2], (FLV_TAG_TYPE_VIDEO, 11, 0));
        assert_eq!(tags[3], (FLV_TAG_TYPE_VIDEO, 11, 200));
        assert_eq!(tags[4], (FLV_TAG_TYPE_VIDEO, 5, 200)); // EOS tag

        // Duration patched to 0.4 s; filesize patched to final length.
        let meta_data = 13 + 11;
        let mut off = meta_data
            + 1 + 2 + 10 /* AMF string: marker + length + "onMetaData" */
            + 1 /* mixedarray */
            + 4 /* count */;
        off += 1 + 2 + 8 /* "duration" key: marker + length + bytes */;
        assert_eq!(f64_at(&bytes[off..]), 0.4);
    }

    #[test]
    fn trailer_patch_on_non_seekable_output_is_skipped() {
        let mut stream = audio_stream(CodecId::Aac, 44100, 2, 32000, &[0x12, 0x10]);
        stream.duration = 0;
        stream.time_base = Rational::new(1, 1000);
        let bytes = write_all(&[stream], &[], false);
        assert_eq!(bytes[13], FLV_TAG_TYPE_META);
        // No EOS tag for audio; duration stays at the initial guess (0.0).
        let meta_data = 13 + 11;
        let mut off = meta_data + 1 + 2 + 10 + 1 + 4;
        off += 1 + 2 + 8;
        assert_eq!(f64_at(&bytes[off..]), 0.0);
    }

    #[test]
    fn mp3_and_pcm_audio_tags() {
        let mp3 = audio_stream(CodecId::Mp3, 44100, 2, 128000, &[]);
        let bytes = write_all(
            &[mp3],
            &[(0, 0, 26, &b"\xff\xfb\x90\x64"[..], PacketFlags::KEY)],
            true,
        );
        let meta_size = be24(&bytes[14..17]) as usize;
        let tag = 13 + 15 + meta_size; // no sequence header for MP3
        assert_eq!(bytes[tag], FLV_TAG_TYPE_AUDIO);
        assert_eq!(be24(&bytes[tag + 1..]), 5); // 1 flag byte + 4 payload bytes
        assert_eq!(bytes[tag + 11], 0x2f); // MP3 | 44.1kHz | 16-bit | stereo
        assert_eq!(&bytes[tag + 12..tag + 16], b"\xff\xfb\x90\x64");

        let pcm = audio_stream(CodecId::PcmS16le, 22050, 1, 0, &[]);
        let bytes = write_all(
            &[pcm],
            &[(0, 0, 10, &b"\x01\x02"[..], PacketFlags::empty())],
            true,
        );
        let tag = 13 + 15 + be24(&bytes[14..17]) as usize;
        assert_eq!(
            bytes[tag + 11],
            3 << 4 | FLV_SAMPLERATE_22050HZ | FLV_SAMPLESSIZE_16BIT
        );
    }

    #[test]
    fn extended_video_and_audio_headers() {
        let mut hevc = video_stream(CodecId::Hevc, 64, 48, Rational::new(1, 25), 1);
        hevc.codec_params.extradata = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07];
        let bytes = write_all(
            &[hevc],
            &[(0, 0, 40, &b"\x26\x01\xaa"[..], PacketFlags::KEY)],
            true,
        );
        let meta_size = be24(&bytes[14..17]) as usize;
        let seq = 13 + 15 + meta_size;
        assert_eq!(bytes[seq], FLV_TAG_TYPE_VIDEO);
        assert_eq!(bytes[seq + 11], 0x90); // ex-header + sequence start + key
        assert_eq!(&bytes[seq + 12..seq + 16], b"hvc1");
        assert_eq!(&bytes[seq + 16..seq + 23], &[1, 2, 3, 4, 5, 6, 7]);
        let pkt = seq + 15 + be24(&bytes[seq + 1..]) as usize;
        assert_eq!(bytes[pkt + 11], 0x93); // ex-header + coded frames X + key
        assert_eq!(&bytes[pkt + 12..pkt + 16], b"hvc1");
        assert_eq!(&bytes[pkt + 16..pkt + 19], b"\x26\x01\xaa");

        let mut opus = audio_stream(CodecId::Opus, 48000, 2, 64000, &[0x80, 0x01]);
        opus.duration = 20;
        opus.time_base = Rational::new(1, 1000);
        let bytes = write_all(
            &[opus],
            &[(0, 0, 20, &b"\xfc\xaa"[..], PacketFlags::empty())],
            true,
        );
        let meta_size = be24(&bytes[14..17]) as usize;
        let seq = 13 + 15 + meta_size;
        assert_eq!(bytes[seq], FLV_TAG_TYPE_AUDIO);
        assert_eq!(bytes[seq + 11], 0x90); // ex-header + sequence start
        assert_eq!(&bytes[seq + 12..seq + 16], b"Opus");
        assert_eq!(&bytes[seq + 16..seq + 18], &[0x80, 0x01]);
        let pkt = seq + 15 + be24(&bytes[seq + 1..]) as usize;
        assert_eq!(bytes[pkt + 11], 0x91); // ex-header + coded frames
        assert_eq!(&bytes[pkt + 12..pkt + 16], b"Opus");
    }

    #[test]
    fn factory_descriptor() {
        let factory = FlvMuxerFactory;
        let d = factory.descriptor();
        assert_eq!(d.name, "flv");
        assert_eq!(d.long_name, "FLV (Flash Video)");
        assert_eq!(d.extensions, "flv");
        assert_eq!(d.mime_types, "video/x-flv");
        assert_eq!(d.video_codec, CodecId::H263);
        assert_eq!(d.audio_codec, CodecId::Mp3);
        assert!(d.flags.contains(OutputFormatFlags::GLOBALHEADER));
        assert!(factory.create().is_ok());
    }

    // --- keyframe index (`flvflags add_keyframe_index`) --------------------

    /// One packet for [`write_packets`]: (stream index, pts, dts, duration,
    /// payload, flags).
    type TestPacket<'a> = (usize, i64, i64, i64, &'a [u8], PacketFlags);

    /// Like [`write_all`], with per-packet stream indices, muxer options and
    /// a controllable output seekability.
    fn write_packets(
        streams: &[Stream],
        packets: &[TestPacket<'_>],
        seekable: bool,
        options: &[(&str, &str)],
    ) -> Vec<u8> {
        let (io, shared) = MemoryIo::new(seekable);
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = FlvMuxer::new();
        for (key, value) in options {
            muxer.set_option(key, value).unwrap();
        }
        muxer.write_header(&mut io, streams).unwrap();
        for (stream_index, pts, dts, duration, payload, flags) in packets {
            let mut p = Packet::from_slice(payload);
            p.pts = *pts;
            p.dts = *dts;
            p.duration = *duration;
            p.flags = *flags;
            p.stream_index = *stream_index;
            muxer.write_packet(&mut io, &p).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        shared.lock().unwrap().clone()
    }

    /// A tag found by [`walk_tags`].
    struct Tag<'a> {
        tag_type: u8,
        size: usize,
        ts: i64,
        pos: usize,
        data: &'a [u8],
    }

    impl Tag<'_> {
        fn total(&self) -> usize {
            15 + self.size
        }
    }

    /// Walk the FLV tag chain from the header to EOF.
    fn walk_tags(bytes: &[u8]) -> Vec<Tag<'_>> {
        assert_eq!(&bytes[..3], b"FLV");
        let mut tags = Vec::new();
        let mut pos = 13usize;
        while pos < bytes.len() {
            let tag_type = bytes[pos] & 0x1f;
            let size = be24(&bytes[pos + 1..]) as usize;
            let ts = be24(&bytes[pos + 4..]) as i64 | ((bytes[pos + 7] as i64 & 0x7f) << 24);
            let prev =
                u32::from_be_bytes(bytes[pos + 11 + size..pos + 15 + size].try_into().unwrap());
            assert_eq!(prev as usize, size + 11);
            tags.push(Tag {
                tag_type,
                size,
                ts,
                pos,
                data: &bytes[pos + 11..pos + 11 + size],
            });
            pos += 15 + size;
        }
        assert_eq!(pos, bytes.len());
        tags
    }

    /// Minimal AMF0 value tree, for reading onMetaData back.
    #[derive(Debug, PartialEq)]
    enum Amf {
        Number(f64),
        Bool(bool),
        String(String),
        Object(Vec<(String, Amf)>),
        Array(Vec<Amf>),
    }

    fn parse_amf(data: &[u8], pos: &mut usize) -> Amf {
        let ty = data[*pos];
        *pos += 1;
        match ty {
            AMF_DATA_TYPE_NUMBER => {
                let v = f64_at(&data[*pos..]);
                *pos += 8;
                Amf::Number(v)
            }
            AMF_DATA_TYPE_BOOL => {
                let v = data[*pos] != 0;
                *pos += 1;
                Amf::Bool(v)
            }
            AMF_DATA_TYPE_STRING => {
                let len = u16::from_be_bytes([data[*pos], data[*pos + 1]]) as usize;
                *pos += 2;
                let s = String::from_utf8(data[*pos..*pos + len].to_vec()).unwrap();
                *pos += len;
                Amf::String(s)
            }
            AMF_DATA_TYPE_OBJECT | AMF_DATA_TYPE_MIXEDARRAY => {
                if ty == AMF_DATA_TYPE_MIXEDARRAY {
                    *pos += 4; // element count
                }
                let mut entries = Vec::new();
                loop {
                    let len = u16::from_be_bytes([data[*pos], data[*pos + 1]]) as usize;
                    *pos += 2;
                    if len == 0 {
                        assert_eq!(data[*pos], AMF_END_OF_OBJECT);
                        *pos += 1;
                        break;
                    }
                    let key = String::from_utf8(data[*pos..*pos + len].to_vec()).unwrap();
                    *pos += len;
                    entries.push((key, parse_amf(data, pos)));
                }
                Amf::Object(entries)
            }
            AMF_DATA_TYPE_ARRAY => {
                let count = u32::from_be_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
                *pos += 4;
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(parse_amf(data, pos));
                }
                Amf::Array(items)
            }
            _ => panic!("unhandled AMF type {ty:#x}"),
        }
    }

    fn metadata_entries(bytes: &[u8]) -> Vec<(String, Amf)> {
        let tags = walk_tags(bytes);
        let meta = tags
            .iter()
            .find(|t| t.tag_type == FLV_TAG_TYPE_META)
            .unwrap();
        let mut pos = 0;
        assert_eq!(
            parse_amf(meta.data, &mut pos),
            Amf::String("onMetaData".into())
        );
        match parse_amf(meta.data, &mut pos) {
            Amf::Object(entries) => entries,
            other => panic!("expected metadata object, got {other:?}"),
        }
    }

    fn amf_field<'a>(entries: &'a [(String, Amf)], key: &str) -> &'a Amf {
        &entries
            .iter()
            .find(|(k, _)| k == key)
            .unwrap_or_else(|| panic!("missing {key}"))
            .1
    }

    fn amf_number(entries: &[(String, Amf)], key: &str) -> f64 {
        match amf_field(entries, key) {
            Amf::Number(n) => *n,
            other => panic!("{key} is not a number: {other:?}"),
        }
    }

    fn amf_array(entries: &[(String, Amf)], key: &str) -> Vec<f64> {
        match amf_field(entries, key) {
            Amf::Array(items) => items
                .iter()
                .map(|v| match v {
                    Amf::Number(n) => *n,
                    other => panic!("{key} element is not a number: {other:?}"),
                })
                .collect(),
            other => panic!("{key} is not an array: {other:?}"),
        }
    }

    fn h264_stream() -> Stream {
        let mut stream = video_stream(CodecId::H264, 64, 48, Rational::new(1, 5), 2);
        stream.codec_params.extradata = vec![
            0x01, 0x42, 0xc0, 0x0a, 0xff, 0xe1, 0x00, 0x02, 0x67, 0x42, 0x00, 0x00, 0x03,
        ];
        stream
    }

    /// dts/timestamp of every video media tag (not sequence header/EOS).
    fn video_media_tags<'a>(tags: &'a [Tag<'a>]) -> Vec<&'a Tag<'a>> {
        tags.iter()
            .filter(|t| t.tag_type == FLV_TAG_TYPE_VIDEO && t.data.get(1) == Some(&1))
            .collect()
    }

    #[test]
    fn keyframe_index_metadata_matches_written_tags() {
        let stream = h264_stream();
        let packets = [
            (
                0,
                0,
                0,
                200,
                &b"\x00\x00\x00\x02\x65\xaa"[..],
                PacketFlags::KEY,
            ),
            (
                0,
                200,
                200,
                200,
                &b"\x00\x00\x00\x02\x41\xbb"[..],
                PacketFlags::empty(),
            ),
            (
                0,
                400,
                400,
                200,
                &b"\x00\x00\x00\x02\x65\xcc"[..],
                PacketFlags::KEY,
            ),
            (
                0,
                600,
                600,
                200,
                &b"\x00\x00\x00\x02\x41\xdd"[..],
                PacketFlags::empty(),
            ),
            (
                0,
                800,
                800,
                200,
                &b"\x00\x00\x00\x02\x65\xee"[..],
                PacketFlags::KEY,
            ),
        ];
        let bytes = write_packets(
            &[stream],
            &packets,
            true,
            &[("flvflags", "add_keyframe_index")],
        );

        let tags = walk_tags(&bytes);
        let entries = metadata_entries(&bytes);

        assert_eq!(amf_field(&entries, "hasVideo"), &Amf::Bool(true));
        assert_eq!(amf_field(&entries, "hasKeyframes"), &Amf::Bool(true));
        assert_eq!(amf_field(&entries, "hasAudio"), &Amf::Bool(false));
        assert_eq!(amf_field(&entries, "hasMetadata"), &Amf::Bool(true));
        assert_eq!(amf_field(&entries, "canSeekToEnd"), &Amf::Bool(true));

        // Three keyframes, pointing at the key video tags.
        let media = video_media_tags(&tags);
        let key_positions: Vec<f64> = media
            .iter()
            .filter(|t| t.data[0] & 0xf0 == FLV_FRAME_KEY)
            .map(|t| t.pos as f64)
            .collect();
        assert_eq!(key_positions.len(), 3);
        let keyframes = match amf_field(&entries, "keyframes") {
            Amf::Object(entries) => entries,
            other => panic!("keyframes is not an object: {other:?}"),
        };
        assert_eq!(amf_array(keyframes, "filepositions"), key_positions);
        // The times are the tag timestamps (ms) in seconds.
        let key_times: Vec<f64> = media
            .iter()
            .filter(|t| t.data[0] & 0xf0 == FLV_FRAME_KEY)
            .map(|t| t.ts as f64 / 1000.0)
            .collect();
        assert_eq!(key_times, vec![0.0, 0.4, 0.8]);
        assert_eq!(amf_array(keyframes, "times"), key_times);

        let index_size = 18.0 * 3.0 + 35.0;
        assert_eq!(amf_number(&entries, "lasttimestamp"), 0.8);
        assert_eq!(amf_number(&entries, "lastkeyframetimestamp"), 0.8);
        // flvenc.c patches lastkeyframelocation before shift_data() computes
        // the index size, so it holds the unshifted position.
        assert_eq!(
            amf_number(&entries, "lastkeyframelocation"),
            key_positions[2] - index_size
        );

        let videosize: usize = media.iter().map(|t| t.total()).sum();
        assert_eq!(amf_number(&entries, "videosize"), videosize as f64);
        assert_eq!(amf_number(&entries, "audiosize"), 0.0);
        // datastart is the first media tag, unshifted; datasize covers
        // everything after it, index included.
        let datastart = key_positions[0] - index_size;
        assert_eq!(
            amf_number(&entries, "datasize"),
            bytes.len() as f64 - datastart
        );
        assert_eq!(amf_number(&entries, "filesize"), bytes.len() as f64);

        // The duration covers the last packet's pts + duration (1.0 s).
        assert_eq!(amf_number(&entries, "duration"), 1.0);
    }

    #[test]
    fn keyframe_index_counts_audio_and_video_sizes() {
        let video = h264_stream();
        let mut audio = audio_stream(CodecId::Aac, 44100, 2, 32000, &[0x12, 0x10]);
        audio.index = 1;
        let packets = [
            (
                0,
                0,
                0,
                200,
                &b"\x00\x00\x00\x02\x65\xaa"[..],
                PacketFlags::KEY,
            ),
            (1, 0, 0, 23, &b"\x01\x02"[..], PacketFlags::KEY),
            (
                0,
                200,
                200,
                200,
                &b"\x00\x00\x00\x02\x41\xbb"[..],
                PacketFlags::empty(),
            ),
            (1, 23, 23, 23, &b"\x03\x04"[..], PacketFlags::KEY),
            (
                0,
                400,
                400,
                200,
                &b"\x00\x00\x00\x02\x65\xcc"[..],
                PacketFlags::KEY,
            ),
            // A later audio packet must not move lasttimestamp: flvenc.c
            // updates it for video packets only.
            (1, 500, 500, 23, &b"\x05\x06"[..], PacketFlags::KEY),
        ];
        let bytes = write_packets(
            &[video, audio],
            &packets,
            true,
            &[("flvflags", "add_keyframe_index")],
        );
        let tags = walk_tags(&bytes);
        let entries = metadata_entries(&bytes);

        assert_eq!(amf_field(&entries, "hasVideo"), &Amf::Bool(true));
        assert_eq!(amf_field(&entries, "hasAudio"), &Amf::Bool(true));

        let keyframes = match amf_field(&entries, "keyframes") {
            Amf::Object(entries) => entries,
            other => panic!("keyframes is not an object: {other:?}"),
        };
        let media = video_media_tags(&tags);
        let key_positions: Vec<f64> = media
            .iter()
            .filter(|t| t.data[0] & 0xf0 == FLV_FRAME_KEY)
            .map(|t| t.pos as f64)
            .collect();
        assert_eq!(key_positions.len(), 2);
        assert_eq!(amf_array(keyframes, "filepositions"), key_positions);
        assert_eq!(amf_array(keyframes, "times"), vec![0.0, 0.4]);

        let videosize: usize = media.iter().map(|t| t.total()).sum();
        let audiosize: usize = tags
            .iter()
            .filter(|t| t.tag_type == FLV_TAG_TYPE_AUDIO && t.data.get(1) == Some(&1))
            .map(|t| t.total())
            .sum();
        assert!(audiosize > 0);
        assert_eq!(amf_number(&entries, "videosize"), videosize as f64);
        assert_eq!(amf_number(&entries, "audiosize"), audiosize as f64);
        assert_eq!(amf_number(&entries, "lasttimestamp"), 0.4);
    }

    #[test]
    fn keyframe_index_only_shifts_media_data() {
        let stream = h264_stream();
        let packets = [
            (
                0,
                0,
                0,
                200,
                &b"\x00\x00\x00\x02\x65\xaa"[..],
                PacketFlags::KEY,
            ),
            (
                0,
                200,
                200,
                200,
                &b"\x00\x00\x00\x02\x41\xbb"[..],
                PacketFlags::empty(),
            ),
            (
                0,
                400,
                400,
                200,
                &b"\x00\x00\x00\x02\x65\xcc"[..],
                PacketFlags::KEY,
            ),
        ];
        let plain = write_packets(&[stream.clone()], &packets, true, &[]);
        let indexed = write_packets(
            &[stream],
            &packets,
            true,
            &[("flvflags", "add_keyframe_index")],
        );

        let plain_tags = walk_tags(&plain);
        let indexed_tags = walk_tags(&indexed);
        let plain_start = video_media_tags(&plain_tags)[0].pos;
        let indexed_start = video_media_tags(&indexed_tags)[0].pos;
        // The script-data tag grows by the index fields plus the inserted
        // arrays, and everything after it moves by exactly that much.
        let metadata_growth = indexed_tags[0].size as i64 - plain_tags[0].size as i64;
        assert!(metadata_growth > 18 * 2 + 35);
        assert_eq!(
            indexed_start as i64,
            plain_start as i64 + metadata_growth,
            "media data must move only because the metadata tag grew"
        );
        assert_eq!(&indexed[indexed_start..], &plain[plain_start..]);
    }

    #[test]
    fn default_output_is_byte_identical_to_pre_index_muxer() {
        let stream = h264_stream();
        let packets = [
            (
                0,
                0,
                0,
                200,
                &b"\x00\x00\x00\x02\x65\xaa"[..],
                PacketFlags::KEY,
            ),
            (
                0,
                200,
                200,
                200,
                &b"\x00\x00\x00\x02\x41\xbb"[..],
                PacketFlags::empty(),
            ),
            (
                0,
                400,
                400,
                200,
                &b"\x00\x00\x00\x02\x65\xcc"[..],
                PacketFlags::KEY,
            ),
        ];
        let bytes = write_packets(&[stream.clone()], &packets, true, &[]);
        let golden = "464c56010100000009000000001200009f0000000000000002000a6f6e4d65746144617461080000000700086475726174696f6e003fe3333333333333000577696474680040500000000000000006686569676874004048000000000000000d766964656f646174617261746500000000000000000000096672616d6572617465004014000000000000000c766964656f636f646563696400401c000000000000000866696c6573697a65004073e00000000000000009000000aa090000120000000000000017000000000142c00affe1000267420000030000001d0900000b0000000000000017010000000000000265aa000000160900000b0000c80000000027010000000000000241bb000000160900000b0001900000000017010000000000000265cc000000160900000500019000000000170200000000000010";
        let expected: Vec<u8> = (0..golden.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&golden[i..i + 2], 16).unwrap())
            .collect();
        assert_eq!(bytes, expected, "default FLV output changed");
        // Setting an empty/unknown flvflags value is the same as not setting it.
        let same = write_packets(
            &[stream],
            &packets,
            true,
            &[("flvflags", ""), ("flvflags", "no_metadata")],
        );
        assert_eq!(same, expected);
    }

    #[test]
    fn non_seekable_output_disables_keyframe_index() {
        let stream = h264_stream();
        let packets = [(
            0,
            0,
            0,
            200,
            &b"\x00\x00\x00\x02\x65\xaa"[..],
            PacketFlags::KEY,
        )];
        let plain = write_packets(&[stream.clone()], &packets, false, &[]);
        let flagged = write_packets(
            &[stream],
            &packets,
            false,
            &[("flvflags", "add_keyframe_index")],
        );
        assert_eq!(flagged, plain);
    }

    #[test]
    fn keyframe_index_rejects_multiple_video_streams() {
        let (io, _) = MemoryIo::new(true);
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = FlvMuxer::new();
        muxer.set_option("flvflags", "add_keyframe_index").unwrap();
        let a = h264_stream();
        let mut b = h264_stream();
        b.index = 1;
        assert_eq!(
            muxer.write_header(&mut io, &[a, b]),
            Err(Error::InvalidArgument)
        );
    }

    #[test]
    fn flvflags_option_parsing() {
        let mut muxer = FlvMuxer::new();
        assert!(!muxer.add_keyframe_index);
        muxer.set_option("flvflags", "+add_keyframe_index").unwrap();
        assert!(muxer.add_keyframe_index);
        // Unknown flags (implemented or not) are ignored, like movflags.
        muxer.set_option("flvflags", "no_metadata").unwrap();
        assert!(muxer.add_keyframe_index);
        muxer.set_option("unrelated", "1").unwrap();

        let (io, _) = MemoryIo::new(true);
        let mut io = BufferedIo::new(Box::new(io));
        muxer.write_header(&mut io, &[h264_stream()]).unwrap();
        assert!(muxer.set_option("flvflags", "add_keyframe_index").is_err());
    }
}
