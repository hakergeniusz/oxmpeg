#![forbid(unsafe_code)]
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

mod demux;
mod w64;

#[cfg(test)]
mod mux_tests;
#[cfg(test)]
mod test_util;

/// WAVE format codes
const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_ALAW: u16 = 0x0006;
const WAVE_FORMAT_MULAW: u16 = 0x0007;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Metadata key carrying the raw payload of a `DISP` chunk as lowercase hex.
/// The chunk starts with a 32-bit display type (1 = text, 2 = BMP picture,
/// 3 = TIFF picture, ...) followed by the displayable data. FFmpeg's WAV
/// demuxer ignores `DISP` entirely, so oxmpeg keeps the bytes verbatim and
/// re-emits them on mux: title text and artwork survive a demux/mux round trip
/// byte for byte.
pub(crate) const DISP_KEY: &str = "DISP";

/// Metadata key carrying the raw payload of an `inst` instrument chunk as
/// lowercase hex. FFmpeg's WAV demuxer ignores `inst` entirely, so oxmpeg
/// keeps the bytes verbatim and re-emits them on mux: the instrument
/// definition survives a demux/mux round trip byte for byte.
pub(crate) const INST_KEY: &str = "inst";

/// Metadata key holding the raw `bext` chunk (hex encoded, including the
/// chunk id, the little-endian size field, the payload and any pad byte).
///
/// The demuxer sets it and the muxer re-emits it verbatim, so a Broadcast
/// Wave file survives a demux/mux cycle without losing fields the parser
/// does not model (loudness, reserved bytes, non-UTF-8 text).
pub const BEXT_RAW_KEY: &str = "bext_raw";

/// Lowercase hex encoding, used to carry binary chunk payloads through the
/// string-typed [`oxmpeg_core::metadata::Metadata`] container.
pub(crate) fn encode_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Inverse of [`encode_hex`]; `None` for odd lengths or non-hex characters.
pub(crate) fn decode_hex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    text.as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16)?;
            let lo = (pair[1] as char).to_digit(16)?;
            Some(((hi as u8) << 4) | lo as u8)
        })
        .collect()
}

/// Metadata key carrying the raw XML of an `iXML` production-metadata chunk.
pub(crate) const IXML_KEY: &str = "iXML";

/// `set_string_bool()` from libavutil/opt.c, for boolean AVOptions.
fn parse_bool_option(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "y" | "yes" | "enable" | "enabled" | "on" => Some(true),
        "false" | "n" | "no" | "disable" | "disabled" | "off" => Some(false),
        _ => match value.parse::<i64>().ok()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        },
    }
}

// --- WAV Muxer ---

/// Reverse mapping from CodecId to WAV format tag, bits per sample and
/// whether the samples are big-endian. Big-endian codecs are written as RIFX
/// (big-endian RIFF) because a RIFF header can only describe little-endian
/// PCM. FFmpeg's wav muxer rejects these codecs outright, so RIFX output is
/// an oxmpeg extension (see DIVERGENCES.md).
fn codec_id_to_wav_format(codec_id: CodecId) -> Option<(u16, u16, bool)> {
    match codec_id {
        CodecId::PcmU8 => Some((WAVE_FORMAT_PCM, 8, false)),
        CodecId::PcmS16le => Some((WAVE_FORMAT_PCM, 16, false)),
        CodecId::PcmS24le => Some((WAVE_FORMAT_PCM, 24, false)),
        CodecId::PcmS32le => Some((WAVE_FORMAT_PCM, 32, false)),
        CodecId::PcmF32le => Some((WAVE_FORMAT_IEEE_FLOAT, 32, false)),
        CodecId::PcmF64le => Some((WAVE_FORMAT_IEEE_FLOAT, 64, false)),
        CodecId::PcmS16be => Some((WAVE_FORMAT_PCM, 16, true)),
        CodecId::PcmS24be => Some((WAVE_FORMAT_PCM, 24, true)),
        CodecId::PcmS32be => Some((WAVE_FORMAT_PCM, 32, true)),
        CodecId::PcmF32be => Some((WAVE_FORMAT_IEEE_FLOAT, 32, true)),
        CodecId::PcmF64be => Some((WAVE_FORMAT_IEEE_FLOAT, 64, true)),
        CodecId::PcmAlaw => Some((WAVE_FORMAT_ALAW, 8, false)),
        CodecId::PcmMulaw => Some((WAVE_FORMAT_MULAW, 8, false)),
        _ => None,
    }
}

/// RF64 selection, mirroring FFmpeg's `rf64` AVOption (libavformat/wavenc.c).
/// The default stays "never" so a normal WAV file is a plain RIFF file,
/// byte-identical to FFmpeg's default output.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rf64Mode {
    Never,
    /// Reserve a ds64 slot and switch to RF64 when the file exceeds 4 GiB.
    Auto,
    /// Write an RF64 header from the start.
    Always,
}

/// The `fmt ` payload, shared by the header writer and the RF64 conversion in
/// [`WavMuxer::write_trailer`].
#[derive(Clone, Copy)]
struct WavFmt {
    format_tag: u16,
    channels: u16,
    sample_rate: u32,
    byte_rate: u32,
    block_align: u16,
    bits_per_sample: u16,
    /// RIFX: every integer in the header is big-endian.
    big_endian: bool,
    /// `dwChannelMask` of a WAVEFORMATEXTENSIBLE fmt chunk (0 when the
    /// stream layout has no WAV speaker mask).
    channel_mask: u32,
    /// Write a 40-byte WAVEFORMATEXTENSIBLE fmt chunk, like
    /// `ff_put_wav_header()`.
    extensible: bool,
}

impl WavFmt {
    /// The complete `fmt ` chunk payload: the 16-byte base fields, the
    /// WAVEFORMATEX `cbSize` for non-PCM codecs, and the WAVEFORMATEXTENSIBLE
    /// extension bytes for extensible formats. RIFX stores every integer
    /// big-endian.
    fn payload(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(40);
        let field16 = |v: u16| {
            if self.big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        };
        let field32 = |v: u32| {
            if self.big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        };
        // The base fields carry the extensible format tag when the fmt
        // chunk is a WAVEFORMATEXTENSIBLE.
        let base_tag = if self.extensible {
            WAVE_FORMAT_EXTENSIBLE
        } else {
            self.format_tag
        };
        out.extend_from_slice(&field16(base_tag));
        out.extend_from_slice(&field16(self.channels));
        out.extend_from_slice(&field32(self.sample_rate));
        out.extend_from_slice(&field32(self.byte_rate));
        out.extend_from_slice(&field16(self.block_align));
        out.extend_from_slice(&field16(self.bits_per_sample));
        if self.format_tag != WAVE_FORMAT_PCM || self.extensible {
            // ff_put_wav_header() appends a zero cbSize for every non-PCM
            // codec (a plain PCMWAVEFORMAT has no cbSize field).
            if self.extensible {
                out.extend_from_slice(&field16(22)); // cbSize
            } else {
                out.extend_from_slice(&field16(0)); // cbSize
            }
        }
        if self.extensible {
            // WAVEFORMATEXTENSIBLE: wValidBitsPerSample, dwChannelMask and
            // the SubFormat GUID, in the header byte order.
            out.extend_from_slice(&field16(self.bits_per_sample)); // wValidBitsPerSample
            out.extend_from_slice(&field32(self.channel_mask)); // dwChannelMask
            // KSDATAFORMAT_SUBTYPE_<format_tag>, in the header byte order.
            for word in [
                u32::from(self.format_tag),
                0x0010_0000,
                0xAA00_0080,
                0x719B_3800,
            ] {
                out.extend_from_slice(&field32(word));
            }
        }
        out
    }

    fn write_chunk(&self, io: &mut BufferedIo) -> Result<()> {
        let payload = self.payload();
        io.write_bytes(b"fmt ")?;
        if self.big_endian {
            io.write_u32be(payload.len() as u32)?;
        } else {
            io.write_u32le(payload.len() as u32)?;
        }
        io.write_bytes(&payload)
    }
}

/// `ff_put_wav_header()`'s layout clause for WAVEFORMATEXTENSIBLE: only a
/// NATIVE layout that is neither mono nor stereo forces the extension.
fn native_layout_needs_extension(layout: &ChannelLayout) -> bool {
    layout.order == ChannelOrder::Native
        && !((layout.nb_channels == 1 && layout.channels == [Channel::FrontCenter])
            || (layout.nb_channels == 2
                && layout.channels == [Channel::FrontLeft, Channel::FrontRight]))
}

/// The WAVEFORMATEXTENSIBLE `dwChannelMask` for a native layout: one bit per
/// channel, using FFmpeg's AVChannel bit positions. The mask is 64-bit like
/// `AVChannelLayout.u.mask`; only its low 32 bits are ever written.
fn layout_channel_mask(layout: &ChannelLayout) -> u64 {
    if layout.order != ChannelOrder::Native {
        return 0;
    }
    layout.channels.iter().fold(0u64, |mask, channel| {
        // Channel positions past bit 63 (and malformed negative values)
        // contribute no bit instead of panicking on an overflowing shift.
        let bit = 1u64.checked_shl(*channel as i32 as u32).unwrap_or(0);
        mask | bit
    })
}

/// riffenc.c's `bytespersec` switch: only these PCM codecs use
/// `sample_rate * blkalign`; every other codec (alaw, mulaw, big-endian PCM)
/// falls back to `bit_rate / 8`.
fn byte_rate_follows_sample_rate(codec_id: CodecId) -> bool {
    matches!(
        codec_id,
        CodecId::PcmU8
            | CodecId::PcmS16le
            | CodecId::PcmS24le
            | CodecId::PcmS32le
            | CodecId::PcmF32le
            | CodecId::PcmF64le
    )
}

/// Build the `fmt ` payload like `ff_put_wav_header()` (riffenc.c): PCM keeps
/// the 16-byte PCMWAVEFORMAT this muxer has always written, everything else
/// gets the WAVEFORMATEX `cbSize` field and, for wide or high-rate layouts,
/// the WAVEFORMATEXTENSIBLE extension.
fn build_wav_fmt(
    params: &CodecParameters,
    codec_tag: u16,
    bits_per_sample: u16,
    big_endian: bool,
) -> WavFmt {
    let channels = params.channel_layout.nb_channels as u16;
    // Non-PCM follows ff_put_wav_header() and trusts a codec-provided block
    // align; PCM keeps this muxer's historical channels * bytes/sample so its
    // output stays byte-identical.
    let block_align = if codec_tag != WAVE_FORMAT_PCM && params.block_align != 0 {
        params.block_align as u16
    } else {
        channels * (bits_per_sample / 8)
    };
    let sample_rate = params.sample_rate;
    // riffenc.c trusts the codec's bit rate for alaw/mulaw and the
    // big-endian PCM variants it has no constant for.
    let byte_rate = if byte_rate_follows_sample_rate(params.codec_id) {
        sample_rate * u32::from(block_align)
    } else {
        (params.bit_rate / 8) as u32
    };
    // The WAVEFORMATEXTENSIBLE `dwChannelMask`: one bit per channel, using
    // FFmpeg's AVChannel bit positions. ff_put_wav_header() zeroes masks at
    // or above 0x40000 at normal strictness; the 64-bit mask is only ever
    // written as 32 bits.
    let mask = layout_channel_mask(&params.channel_layout);
    let channel_mask = if mask < 0x40000 { mask as u32 } else { 0 };

    // ff_put_wav_header()'s `waveformatextensible` condition. RIFX keeps
    // WAVEFORMATATEX: parse_waveformatex() reads the SubFormat GUID's first
    // two bytes big-endian for RIFX, so a standard little-endian GUID would
    // demux as codec tag 0x0100.
    let extensible = !big_endian
        && (native_layout_needs_extension(&params.channel_layout)
            || sample_rate > 48000
            || (bits_per_sample > 16 && codec_tag != WAVE_FORMAT_IEEE_FLOAT));

    WavFmt {
        format_tag: codec_tag,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        big_endian,
        channel_mask,
        extensible,
    }
}

/// WAV muxer state.
struct WavMuxer {
    /// Position of the data chunk payload start.
    data_offset: u64,
    /// Accumulated data size written so far.
    data_size: u64,
    /// Position of the RIFF size field (offset 4 in the file).
    riff_size_pos: u64,
    /// Position of the data chunk size field.
    data_size_pos: u64,
    /// Start of the fmt chunk id. In RF64 auto mode fmt + JUNK is overwritten
    /// by ds64 + fmt when the file turns out to be larger than 4 GiB.
    fmt_pos: u64,
    /// Start of the 28-byte ds64 payload (RF64 always mode).
    ds64_pos: u64,
    /// RF64 output mode.
    rf64: Rf64Mode,
    /// RIFX output: big-endian header fields for big-endian PCM codecs.
    big_endian: bool,
    /// Format fields, kept for the RF64 auto-mode header rewrite.
    fmt: Option<WavFmt>,
    /// Raw payload of a `DISP` chunk (displayable text/artwork), re-emitted
    /// verbatim before the data chunk when set.
    disp: Option<Vec<u8>>,
    /// Container metadata (FFmpeg's `AVFormatContext->metadata`): iXML is
    /// written back verbatim and BEXT fields feed the `write_bext` chunk.
    metadata: Metadata,
    /// Write a BEXT broadcast-extension chunk (`write_bext` AVOption).
    write_bext: bool,
    /// Base WAV format tag (never 0xFFFE): decides whether a `fact` chunk is
    /// needed, like wavenc.c's `codec_tag != 0x01` check.
    codec_tag: u16,
    /// Position of the `fact` sample count, when the chunk was written.
    fact_pos: Option<u64>,
    /// RF64 auto-mode promotion limit. Production uses the 32-bit size limit
    /// of the RIFF fields; unit tests lower it to exercise the rewrite path
    /// with real data instead of faking `data_size`.
    #[cfg(test)]
    rf64_threshold: u64,
    /// Raw payload of an `inst` instrument chunk, re-emitted verbatim
    /// before the data chunk when set.
    inst: Option<Vec<u8>>,
    /// Applied options, for introspection.
    options: Vec<(String, String)>,
}

impl WavMuxer {
    fn new() -> Self {
        Self {
            data_offset: 0,
            data_size: 0,
            riff_size_pos: 0,
            data_size_pos: 0,
            fmt_pos: 0,
            ds64_pos: 0,
            rf64: Rf64Mode::Never,
            big_endian: false,
            fmt: None,
            disp: None,
            metadata: Metadata::new(),
            write_bext: false,
            codec_tag: 0,
            fact_pos: None,
            #[cfg(test)]
            rf64_threshold: u64::from(u32::MAX),
            inst: None,
            options: Vec::new(),
        }
    }

    /// Append the iXML chunk when the metadata carries one.
    fn write_ixml(&self, io: &mut BufferedIo) -> Result<()> {
        if let Some(ixml) = self.metadata.get(IXML_KEY) {
            write_chunk(io, b"iXML", ixml.as_bytes())?;
        }
        Ok(())
    }
}

/// Write a RIFF chunk: fourcc, 32-bit payload size, payload, word padding.
fn write_chunk(io: &mut BufferedIo, id: &[u8; 4], payload: &[u8]) -> Result<()> {
    io.write_bytes(id)?;
    io.write_u32le(payload.len() as u32)?;
    io.write_bytes(payload)?;
    if !payload.len().is_multiple_of(2) {
        io.write_u8(0)?;
    }
    Ok(())
}

/// `bwf_write_bext_chunk()` from libavformat/wavenc.c: the Broadcast Wave
/// extension built from the same metadata keys FFmpeg's demuxer produces.
fn write_bext_payload(metadata: &Metadata) -> Vec<u8> {
    fn push_string(
        out: &mut Vec<u8>,
        metadata: &Metadata,
        key: &str,
        fallback: &str,
        maxlen: usize,
    ) {
        let value = metadata
            .get(key)
            .or_else(|| metadata.get(fallback))
            .unwrap_or("");
        let bytes = value.as_bytes();
        let len = bytes.len().min(maxlen);
        out.extend_from_slice(&bytes[..len]);
        out.resize(out.len() + (maxlen - len), 0);
    }

    let mut out = Vec::new();
    push_string(&mut out, metadata, "description", "comment", 256);
    push_string(&mut out, metadata, "originator", "encoded_by", 32);
    push_string(&mut out, metadata, "originator_reference", "", 32);
    push_string(&mut out, metadata, "origination_date", "date", 10);
    push_string(&mut out, metadata, "origination_time", "creation_time", 8);

    let time_reference = metadata
        .get("time_reference")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(0) as u64;
    out.extend_from_slice(&time_reference.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // version 1

    let umid = metadata.get("umid").filter(|v| v.len() > 2);
    let mut umid_parts = 0;
    if let Some(umid) = umid {
        let hex = umid.get(2..).unwrap_or("");
        for group in hex.as_bytes().chunks_exact(16).take(8) {
            let text = std::str::from_utf8(group).unwrap_or("");
            let part = u64::from_str_radix(text, 16).unwrap_or(0);
            out.extend_from_slice(&part.to_be_bytes());
            umid_parts += 1;
        }
    }
    out.resize(out.len() + 64 - umid_parts * 8, 0); // zero UMID / remainder
    out.resize(out.len() + 190, 0); // reserved

    if let Some(coding_history) = metadata.get("coding_history") {
        out.extend_from_slice(coding_history.as_bytes());
        out.push(0); // avio_put_str() writes the trailing NUL
    }
    out
}

impl Muxer for WavMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }

        let params = &streams[0].codec_params;
        let (codec_tag, bits_per_sample, big_endian) =
            codec_id_to_wav_format(params.codec_id).ok_or(Error::InvalidArgument)?;
        self.big_endian = big_endian;

        let fmt = build_wav_fmt(params, codec_tag, bits_per_sample, big_endian);
        self.codec_tag = codec_tag;
        self.fmt = Some(fmt);

        // RIFX has no 64-bit size extension: the RF64 machinery is RIFF-only.
        if big_endian && self.rf64 != Rf64Mode::Never {
            return Err(Error::InvalidArgument);
        }

        // RF64 auto mode cannot patch the header on a non-seekable output
        // (wav_init() in wavenc.c demotes it to "never").
        if self.rf64 == Rf64Mode::Auto && !io.is_seekable() {
            self.rf64 = Rf64Mode::Never;
        }

        if big_endian {
            // RIFX: same layout as RIFF, every integer big-endian. FFmpeg's
            // demuxer accepts it; its muxer refuses to write it.
            io.write_bytes(b"RIFX")?;
            self.riff_size_pos = 4;
            io.write_u32be(u32::MAX)?;
            io.write_bytes(b"WAVE")?;
        } else if self.rf64 == Rf64Mode::Always {
            // RF64 header: the real sizes live in ds64.
            io.write_bytes(b"RF64")?;
            self.riff_size_pos = 4;
            io.write_u32le(u32::MAX)?;
            io.write_bytes(b"WAVE")?;

            io.write_bytes(b"ds64")?;
            io.write_u32le(28)?;
            self.ds64_pos = io.tell()?;
            io.write_u64le(0)?; // RF64 chunk size
            io.write_u64le(0)?; // data chunk size
            io.write_u64le(0)?; // sample count
            io.write_u32le(0)?; // table entries for non-'data' chunks
        } else {
            // RIFF header. Like wav_write_header() the size fields start as
            // -1 and are patched by the trailer; on a non-seekable output
            // they stay -1, which is what FFmpeg writes.
            io.write_bytes(b"RIFF")?;
            self.riff_size_pos = 4; // position of the size field
            io.write_u32le(u32::MAX)?; // placeholder for RIFF size
            io.write_bytes(b"WAVE")?;
        }

        // fmt chunk
        self.fmt_pos = io.tell()?;
        fmt.write_chunk(io)?;

        if self.rf64 == Rf64Mode::Auto {
            // Reserve the ds64 slot: at trailer time fmt + JUNK is overwritten
            // by ds64 + fmt if the file grew past 4 GiB.
            io.write_bytes(b"JUNK")?;
            io.write_u32le(28)?;
            for _ in 0..28 {
                io.write_u8(0)?;
            }
        }

        // Display chunk (text or artwork), captured from the input and kept
        // verbatim. FFmpeg's WAV muxer has no equivalent, so this is an
        // oxmpeg-only passthrough; it goes before data like other header
        // chunks and never overlaps the RF64 auto-mode rewrite region.
        if let Some(disp) = &self.disp {
            write_chunk(io, b"DISP", disp)?;
        }

        // wav_write_header() writes a fact chunk for every non-PCM stream on
        // a seekable output; the sample count is patched by the trailer.
        // RIFX stores the chunk size and the count big-endian, like every
        // other integer in the file.
        self.fact_pos = if self.codec_tag != WAVE_FORMAT_PCM && io.is_seekable() {
            io.write_bytes(b"fact")?;
            if self.big_endian {
                io.write_u32be(4)?;
            } else {
                io.write_u32le(4)?;
            }
            let pos = io.tell()?;
            if self.big_endian {
                io.write_u32be(0)?;
            } else {
                io.write_u32le(0)?;
            }
            Some(pos)
        } else {
            None
        };

        // Instrument chunk (MIDI note/velocity mapping), captured from the
        // input and kept verbatim. FFmpeg's WAV muxer has no equivalent, so
        // this is an oxmpeg-only passthrough; it goes before data like other
        // header chunks and never overlaps the RF64 auto-mode rewrite region.
        if let Some(inst) = &self.inst {
            write_chunk(io, b"inst", inst)?;
        }

        // Broadcast Wave Extension: re-emit the chunk captured by the
        // demuxer verbatim (wavenc.c writes it after fmt/fact, before data).
        if let Some(raw) = self.metadata.get(BEXT_RAW_KEY) {
            let chunk = decode_hex(raw).ok_or(Error::InvalidData)?;
            let size = chunk
                .get(4..8)
                .map(|b| {
                    if self.big_endian {
                        u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize
                    } else {
                        u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
                    }
                })
                .ok_or(Error::InvalidData)?;
            if chunk.len() < 8 || &chunk[..4] != b"bext" || chunk.len() != 8 + size + (size & 1) {
                return Err(Error::InvalidData);
            }
            io.write_bytes(&chunk)?;
        }

        if self.write_bext {
            // bwf_write_bext_chunk(): BEXT goes before the data chunk.
            let payload = write_bext_payload(&self.metadata);
            write_chunk(io, b"bext", &payload)?;
        }

        // data chunk header
        io.write_bytes(b"data")?;
        self.data_size_pos = io.tell()?;
        if big_endian {
            io.write_u32be(u32::MAX)?; // placeholder for data size
        } else {
            io.write_u32le(u32::MAX)?;
        }
        self.data_offset = io.tell()?;

        io.flush()?;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let data = packet.data.data();
        io.write_bytes(data)?;
        self.data_size += data.len() as u64;
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        io.flush()?;

        if !io.is_seekable() {
            // Chunk sizes cannot be patched, but the iXML chunk carries its
            // own size and can still be appended.
            if self.metadata.get(IXML_KEY).is_some() {
                if !self.data_size.is_multiple_of(2) {
                    io.write_u8(0)?;
                }
                self.write_ixml(io)?;
                io.flush()?;
            }
            return Ok(());
        }

        // Pad to even boundary if data size is odd
        if !self.data_size.is_multiple_of(2) {
            io.write_u8(0)?;
            io.flush()?;
        }

        // iXML goes after the audio payload; the RIFF and data sizes below
        // are patched once the chunk is on disk.
        self.write_ixml(io)?;
        io.flush()?;

        let file_size = io.tell()?;
        let riff_size = file_size.saturating_sub(8);
        // Same trigger as wavenc.c: the size fields no longer fit in 32 bits.
        // Unit tests lower the limit to reach the rewrite with real data.
        #[cfg(test)]
        let limit = self.rf64_threshold;
        #[cfg(not(test))]
        let limit = u64::from(u32::MAX);
        let needs_rf64 = riff_size > limit || self.data_size > limit;
        let samples = match &self.fmt {
            Some(fmt) if fmt.block_align > 0 => self.data_size / u64::from(fmt.block_align),
            _ => 0,
        };

        // `rf64` local in wav_write_trailer(): set by the size check, and
        // again by the fact chunk when its count does not fit in 32 bits.
        let mut rf64 = self.rf64 == Rf64Mode::Always || (self.rf64 == Rf64Mode::Auto && needs_rf64);

        if let Some(fact_pos) = self.fact_pos {
            io.seek(fact_pos)?;
            let count = if rf64 || (self.rf64 == Rf64Mode::Auto && samples > u64::from(u32::MAX)) {
                rf64 = true;
                u32::MAX
            } else {
                samples as u32
            };
            if self.big_endian {
                io.write_u32be(count)?;
            } else {
                io.write_u32le(count)?;
            }
        }

        match self.rf64 {
            Rf64Mode::Always => {
                // Fill the ds64 chunk reserved by write_header().
                io.seek(self.ds64_pos)?;
                io.write_u64le(riff_size)?;
                io.write_u64le(self.data_size)?;
                io.write_u64le(samples)?;
                io.write_u32le(0)?;
            }
            Rf64Mode::Auto if rf64 => {
                // Rewrite RIFF as RF64 and fmt + JUNK as ds64 + fmt, exactly
                // like wav_write_trailer().
                let fmt = self.fmt.as_ref().ok_or(Error::InvalidData)?;
                io.seek(0)?;
                io.write_bytes(b"RF64")?;
                io.write_u32le(u32::MAX)?;

                io.seek(self.fmt_pos)?;
                io.write_bytes(b"ds64")?;
                io.write_u32le(28)?;
                io.write_u64le(riff_size)?;
                io.write_u64le(self.data_size)?;
                io.write_u64le(samples)?;
                io.write_u32le(0)?;
                fmt.write_chunk(io)?;

                // The data chunk size field is 0xFFFFFFFF in RF64.
                io.seek(self.data_size_pos)?;
                io.write_u32le(u32::MAX)?;
            }
            _ => {
                if self.data_size < u64::from(u32::MAX) {
                    io.seek(self.data_size_pos)?;
                    if self.big_endian {
                        io.write_u32be(self.data_size as u32)?;
                    } else {
                        io.write_u32le(self.data_size as u32)?;
                    }
                }
                if riff_size > u64::from(u32::MAX) {
                    tracing::warn!(
                        riff_size,
                        "WAV file size exceeds 4 GiB: use rf64=auto or rf64=always"
                    );
                } else {
                    io.seek(self.riff_size_pos)?;
                    if self.big_endian {
                        io.write_u32be(riff_size as u32)?;
                    } else {
                        io.write_u32le(riff_size as u32)?;
                    }
                }
            }
        }

        io.seek(file_size)?;
        io.flush()?;
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "rf64" => {
                self.rf64 = match value {
                    "always" | "1" => Rf64Mode::Always,
                    "auto" | "-1" => Rf64Mode::Auto,
                    "never" | "0" => Rf64Mode::Never,
                    _ => return Err(Error::InvalidArgument),
                };
            }
            "write_bext" => {
                self.write_bext = parse_bool_option(value).ok_or(Error::InvalidArgument)?;
            }
            _ => return Ok(()),
        }
        self.options.retain(|(k, _)| k != key);
        self.options.push((key.to_string(), value.to_string()));
        Ok(())
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        if key.eq_ignore_ascii_case(DISP_KEY) {
            // The demuxer stores the raw chunk payload as hex; anything else
            // is rejected rather than silently muxing garbage.
            self.disp = Some(decode_hex(value).ok_or(Error::InvalidArgument)?);
        } else {
            self.metadata.set(key, value);
        }
        if key.eq_ignore_ascii_case(INST_KEY) {
            // The demuxer stores the raw chunk payload as hex; anything else
            // is rejected rather than silently muxing garbage.
            self.inst = Some(decode_hex(value).ok_or(Error::InvalidArgument)?);
        }
        self.metadata.set(key, value);
        Ok(())
    }

    fn options(&self) -> &[(String, String)] {
        &self.options
    }
}

// --- Muxer Factory Registration ---

struct WavMuxerFactory;

impl MuxerFactory for WavMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "wav",
            long_name: "WAV / WAVE (Waveform Audio)",
            extensions: "wav",
            mime_types: "audio/x-wav",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::PcmS16le,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(WavMuxer::new()))
    }
}

inventory::submit!(&WavMuxerFactory as &dyn MuxerFactory);
