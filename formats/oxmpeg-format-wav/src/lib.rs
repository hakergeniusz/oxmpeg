#![forbid(unsafe_code)]
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_format::demuxer::{Chapter, Stream};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

mod demux;
mod w64;

#[cfg(test)]
mod mux_tests;

/// WAVE format codes
const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_ALAW: u16 = 0x0006;
const WAVE_FORMAT_MULAW: u16 = 0x0007;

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

/// The 16-byte `fmt ` payload, shared by the header writer and the RF64
/// conversion in [`WavMuxer::write_trailer`].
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
}

impl WavFmt {
    /// The WAVEFORMATEX payload shared by RIFF and Wave64. FFmpeg's
    /// `ff_put_wav_header()` appends a zero `cbSize` for every non-PCM codec
    /// (a plain PCMWAVEFORMAT has no cbSize field). RIFX stores every field
    /// big-endian.
    fn payload(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(18);
        if self.big_endian {
            out.extend_from_slice(&self.format_tag.to_be_bytes());
            out.extend_from_slice(&self.channels.to_be_bytes());
            out.extend_from_slice(&self.sample_rate.to_be_bytes());
            out.extend_from_slice(&self.byte_rate.to_be_bytes());
            out.extend_from_slice(&self.block_align.to_be_bytes());
            out.extend_from_slice(&self.bits_per_sample.to_be_bytes());
            if self.format_tag != WAVE_FORMAT_PCM {
                out.extend_from_slice(&0u16.to_be_bytes()); // cbSize
            }
        } else {
            out.extend_from_slice(&self.format_tag.to_le_bytes());
            out.extend_from_slice(&self.channels.to_le_bytes());
            out.extend_from_slice(&self.sample_rate.to_le_bytes());
            out.extend_from_slice(&self.byte_rate.to_le_bytes());
            out.extend_from_slice(&self.block_align.to_le_bytes());
            out.extend_from_slice(&self.bits_per_sample.to_le_bytes());
            if self.format_tag != WAVE_FORMAT_PCM {
                out.extend_from_slice(&0u16.to_le_bytes()); // cbSize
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
    /// RF64 auto-mode promotion limit. Production uses the 32-bit size limit
    /// of the RIFF fields; unit tests lower it to exercise the rewrite path
    /// with real data instead of faking `data_size`.
    #[cfg(test)]
    rf64_threshold: u64,
    /// Raw payload of an `inst` instrument chunk, re-emitted verbatim
    /// before the data chunk when set.
    inst: Option<Vec<u8>>,
    /// Chapters to write as `cue ` points plus `LIST adtl` labels in the
    /// trailer. FFmpeg's WAV muxer does not write them; the layout follows the
    /// RIFF specification so `wavdec.c` reads them back.
    chapters: Vec<Chapter>,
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
            #[cfg(test)]
            rf64_threshold: u64::from(u32::MAX),
            inst: None,
            chapters: Vec::new(),
            options: Vec::new(),
        }
    }

    /// Sample offset of a chapter start, in the stream's 1/sample_rate time
    /// base.
    fn chapter_sample_offset(chapter: &Chapter, sample_rate: u32) -> u32 {
        if sample_rate == 0 {
            return 0;
        }
        let samples = rescale_q(
            chapter.start,
            chapter.time_base,
            Rational::new(1, sample_rate as i32),
        );
        samples.clamp(0, i64::from(u32::MAX)) as u32
    }

    /// Write a chunk size in the file's byte order. RIFX chunk sizes are
    /// big-endian; payload fields keep their own fixed layout.
    fn write_chunk_size(&self, io: &mut BufferedIo, size: u64) -> Result<()> {
        let size = u32::try_from(size).map_err(|_| Error::InvalidArgument)?;
        if self.big_endian {
            io.write_u32be(size)
        } else {
            io.write_u32le(size)
        }
    }

    /// Write the `cue ` chunk: one 24-byte cue point per chapter, named by
    /// its 1-based index (the `labl` labels in the `adtl` list use the same
    /// ids). The chunk size follows the file byte order; cue point fields are
    /// always little-endian.
    fn write_cue_chunk(&self, io: &mut BufferedIo, sample_rate: u32) -> Result<()> {
        let nb_cues = u32::try_from(self.chapters.len()).map_err(|_| Error::InvalidArgument)?;
        let payload_size = 4u64
            .checked_add(24 * u64::from(nb_cues))
            .ok_or(Error::InvalidArgument)?;
        io.write_bytes(b"cue ")?;
        self.write_chunk_size(io, payload_size)?;
        io.write_u32le(nb_cues)?;
        for (i, chapter) in self.chapters.iter().enumerate() {
            let id = u32::try_from(i + 1).map_err(|_| Error::InvalidArgument)?;
            io.write_u32le(id)?; // dwName (cue point id)
            io.write_u32le(0)?; // dwPosition (play order; unused by FFmpeg)
            io.write_bytes(b"data")?; // fccChunk
            io.write_u32le(0)?; // dwChunkStart (0 for WAV)
            io.write_u32le(0)?; // dwBlockStart (0 for WAV)
            io.write_u32le(Self::chapter_sample_offset(chapter, sample_rate))?;
        }
        Ok(())
    }

    /// Write the `LIST adtl` chunk with one `labl` title per titled chapter.
    /// Chapters without a title keep their cue point but get no `labl` entry;
    /// the LIST chunk is omitted when no chapter has a title.
    fn write_adtl_chunk(&self, io: &mut BufferedIo) -> Result<()> {
        let mut labels: Vec<(u32, &str)> = Vec::new();
        for (i, chapter) in self.chapters.iter().enumerate() {
            if let Some(title) = chapter.title()
                && !title.is_empty()
            {
                let id = u32::try_from(i + 1).map_err(|_| Error::InvalidArgument)?;
                labels.push((id, title));
            }
        }
        if labels.is_empty() {
            return Ok(());
        }
        let mut list_size = 4u64; // "adtl"
        let mut sub_sizes = Vec::with_capacity(labels.len());
        for (_, title) in &labels {
            let title_len = u64::try_from(title.len()).map_err(|_| Error::InvalidArgument)?;
            let sub_size = 4u64
                .checked_add(title_len)
                .and_then(|v| v.checked_add(1)) // id + text + NUL
                .ok_or(Error::InvalidArgument)?;
            u32::try_from(sub_size).map_err(|_| Error::InvalidArgument)?;
            list_size = list_size
                .checked_add(8)
                .and_then(|v| v.checked_add(sub_size))
                .and_then(|v| v.checked_add(sub_size & 1))
                .ok_or(Error::InvalidArgument)?;
            sub_sizes.push(sub_size);
        }
        io.write_bytes(b"LIST")?;
        self.write_chunk_size(io, list_size)?;
        io.write_bytes(b"adtl")?;
        for ((id, title), sub_size) in labels.iter().zip(&sub_sizes) {
            io.write_bytes(b"labl")?;
            self.write_chunk_size(io, *sub_size)?;
            io.write_u32le(*id)?;
            io.write_bytes(title.as_bytes())?;
            io.write_u8(0)?;
            if sub_size & 1 == 1 {
                io.write_u8(0)?; // word alignment
            }
        }
        Ok(())
    }
}

/// Write a RIFF chunk: fourcc, 32-bit payload size, payload, word padding.
fn write_chunk(io: &mut BufferedIo, id: &[u8; 4], payload: &[u8], big_endian: bool) -> Result<()> {
    let size = u32::try_from(payload.len()).map_err(|_| Error::InvalidArgument)?;
    io.write_bytes(id)?;
    if big_endian {
        io.write_u32be(size)?;
    } else {
        io.write_u32le(size)?;
    }
    io.write_bytes(payload)?;
    if !payload.len().is_multiple_of(2) {
        io.write_u8(0)?;
    }
    Ok(())
}

impl Muxer for WavMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }

        let params = &streams[0].codec_params;
        let (format_tag, bits_per_sample, big_endian) =
            codec_id_to_wav_format(params.codec_id).ok_or(Error::InvalidArgument)?;
        self.big_endian = big_endian;

        let nb_channels = params.channel_layout.nb_channels as u16;
        let sample_rate = params.sample_rate;
        let block_align = nb_channels * (bits_per_sample / 8);
        let byte_rate = sample_rate * block_align as u32;
        let fmt = WavFmt {
            format_tag,
            channels: nb_channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            big_endian,
        };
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
            write_chunk(io, b"DISP", disp, self.big_endian)?;
        }

        // Instrument chunk (MIDI note/velocity mapping), captured from the
        // input and kept verbatim. FFmpeg's WAV muxer has no equivalent, so
        // this is an oxmpeg-only passthrough; it goes before data like other
        // header chunks and never overlaps the RF64 auto-mode rewrite region.
        if let Some(inst) = &self.inst {
            write_chunk(io, b"inst", inst, self.big_endian)?;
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
            return Ok(());
        }

        // Pad to even boundary if data size is odd
        if !self.data_size.is_multiple_of(2) {
            io.write_u8(0)?;
            io.flush()?;
        }

        // Chapters go after the data chunk and before the size fields are
        // patched, so the RIFF size covers them.
        if !self.chapters.is_empty() {
            let sample_rate = self.fmt.map(|fmt| fmt.sample_rate).unwrap_or(0);
            self.write_cue_chunk(io, sample_rate)?;
            self.write_adtl_chunk(io)?;
        }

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

        match self.rf64 {
            Rf64Mode::Always => {
                // Fill the ds64 chunk reserved by write_header().
                io.seek(self.ds64_pos)?;
                io.write_u64le(riff_size)?;
                io.write_u64le(self.data_size)?;
                io.write_u64le(samples)?;
                io.write_u32le(0)?;
            }
            Rf64Mode::Auto if needs_rf64 => {
                // Rewrite RIFF as RF64 and fmt + JUNK as ds64 + fmt, exactly
                // like wav_write_trailer().
                let fmt = self.fmt.ok_or(Error::InvalidData)?;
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

    fn set_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
        self.chapters = chapters.to_vec();
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        if key != "rf64" {
            return Ok(());
        }
        self.rf64 = match value {
            "always" | "1" => Rf64Mode::Always,
            "auto" | "-1" => Rf64Mode::Auto,
            "never" | "0" => Rf64Mode::Never,
            _ => return Err(Error::InvalidArgument),
        };
        self.options.retain(|(k, _)| k != key);
        self.options.push((key.to_string(), value.to_string()));
        Ok(())
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        if key.eq_ignore_ascii_case(DISP_KEY) {
            // The demuxer stores the raw chunk payload as hex; anything else
            // is rejected rather than silently muxing garbage.
            self.disp = Some(decode_hex(value).ok_or(Error::InvalidArgument)?);
        }
        if key.eq_ignore_ascii_case(INST_KEY) {
            // The demuxer stores the raw chunk payload as hex; anything else
            // is rejected rather than silently muxing garbage.
            self.inst = Some(decode_hex(value).ok_or(Error::InvalidArgument)?);
        }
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
