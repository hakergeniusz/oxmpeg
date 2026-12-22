#![forbid(unsafe_code)]
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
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
    /// The 16-byte WAVEFORMATEX payload shared by RIFF and Wave64.
    fn write_payload(&self, io: &mut BufferedIo) -> Result<()> {
        if self.big_endian {
            io.write_u16be(self.format_tag)?;
            io.write_u16be(self.channels)?;
            io.write_u32be(self.sample_rate)?;
            io.write_u32be(self.byte_rate)?;
            io.write_u16be(self.block_align)?;
            io.write_u16be(self.bits_per_sample)?;
        } else {
            io.write_u16le(self.format_tag)?;
            io.write_u16le(self.channels)?;
            io.write_u32le(self.sample_rate)?;
            io.write_u32le(self.byte_rate)?;
            io.write_u16le(self.block_align)?;
            io.write_u16le(self.bits_per_sample)?;
        }
        Ok(())
    }

    fn write_chunk(&self, io: &mut BufferedIo) -> Result<()> {
        io.write_bytes(b"fmt ")?;
        if self.big_endian {
            io.write_u32be(16)?; // fmt chunk size (PCM = 16 bytes)
        } else {
            io.write_u32le(16)?;
        }
        self.write_payload(io)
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
            options: Vec::new(),
        }
    }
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

        let file_size = io.tell()?;
        let riff_size = file_size.saturating_sub(8);
        // Same trigger as wavenc.c: the size fields no longer fit in 32 bits.
        let needs_rf64 = riff_size > u64::from(u32::MAX) || self.data_size > u64::from(u32::MAX);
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
