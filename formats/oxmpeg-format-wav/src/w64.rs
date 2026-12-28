//! Sony Wave64 (W64) muxer.
//!
//! Ported from FFmpeg's W64 section of `libavformat/wavenc.c`
//! (`start_guid` / `end_guid` / `w64_write_header` / `w64_write_trailer`) with
//! the chunk GUIDs of `libavformat/w64.c`. A Wave64 file is a RIFF-like
//! structure whose chunk ids are 16-byte GUIDs and whose 64-bit sizes include
//! the 24-byte chunk header, so it needs no RF64-style size workaround for
//! files above 4 GiB. Chunks are padded to an 8-byte boundary.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

use crate::demux::{W64_GUID_DATA, W64_GUID_FACT, W64_GUID_FMT, W64_GUID_RIFF, W64_GUID_WAVE};
use crate::{WavFmt, codec_id_to_wav_format};

/// Size of a Wave64 chunk header: 16-byte GUID plus 64-bit size.
const W64_CHUNK_HEADER: u64 = 24;

/// Wave64 muxer state, mirroring FFmpeg's `WAVMuxContext` fields used by the
/// W64 writer.
pub(crate) struct W64Muxer {
    /// Start of the data chunk (its GUID).
    data_start: u64,
    /// Start of the `fact` chunk, when one was written.
    fact_start: Option<u64>,
    /// Format tag written to `fmt `, deciding whether `fact` is needed.
    codec_tag: u16,
    /// Stream time base, for the `fact` sample count.
    time_base: Rational,
    sample_rate: u32,
    /// Timestamp span of the written packets (FFmpeg's `minpts`/`maxpts`).
    min_pts: i64,
    max_pts: i64,
    last_duration: i64,
    header_written: bool,
}

impl W64Muxer {
    pub(crate) fn new() -> Self {
        Self {
            data_start: 0,
            fact_start: None,
            codec_tag: 0,
            time_base: Rational::new(1, 1),
            sample_rate: 0,
            min_pts: i64::MAX,
            max_pts: i64::MIN,
            last_duration: 0,
            header_written: false,
        }
    }

    /// FFmpeg's `start_guid()`: write the GUID and a placeholder size.
    /// The placeholder is `INT64_MAX`, not `UINT64_MAX` (the RIFF size field
    /// above uses -1): on a non-seekable output it is never patched, so the
    /// exact value is part of the byte stream.
    fn start_guid(io: &mut BufferedIo, guid: &[u8; 16]) -> Result<u64> {
        let pos = io.tell()?;
        io.write_bytes(guid)?;
        io.write_u64le(i64::MAX as u64)?;
        Ok(pos)
    }

    /// Write a GUID chunk whose payload is known up front. The size field is
    /// final immediately, so no backward seek is needed: FFmpeg's `end_guid()`
    /// patches exactly this value, and on a non-seekable output its patch only
    /// succeeds while the chunk is still buffered. Writing it directly keeps
    /// seekable and non-seekable output byte-identical.
    fn write_guid_chunk(io: &mut BufferedIo, guid: &[u8; 16], payload: &[u8]) -> Result<()> {
        let size = W64_CHUNK_HEADER + payload.len() as u64;
        let padded = size.next_multiple_of(8);
        io.write_bytes(guid)?;
        io.write_u64le(padded)?;
        io.write_bytes(payload)?;
        for _ in size..padded {
            io.write_u8(0)?;
        }
        Ok(())
    }

    /// FFmpeg's `end_guid()`: pad to 8 bytes, then patch the size field with
    /// the padded distance from `start` (header included).
    fn end_guid(io: &mut BufferedIo, start: u64) -> Result<u64> {
        let pos = io.tell()?;
        let end = pos.wrapping_add(7) & !7;
        for _ in pos..end {
            io.write_u8(0)?;
        }
        let after = io.tell()?;
        io.seek(start + 16)?;
        io.write_u64le(end - start)?;
        io.seek(after)?;
        Ok(end)
    }
}

impl Muxer for W64Muxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        let params = &stream.codec_params;
        let (format_tag, bits_per_sample, big_endian) =
            codec_id_to_wav_format(params.codec_id).ok_or(Error::InvalidArgument)?;
        // Wave64 is little-endian only, like FFmpeg's w64 muxer.
        if big_endian {
            return Err(Error::InvalidArgument);
        }

        let nb_channels = params.channel_layout.nb_channels as u16;
        let block_align = nb_channels * (bits_per_sample / 8);
        let byte_rate = params.sample_rate * u32::from(block_align);
        let fmt = WavFmt {
            format_tag,
            channels: nb_channels,
            sample_rate: params.sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            big_endian: false,
            // Wave64 keeps writing the bare 16-byte WAVEFORMATEX payload.
            channel_mask: 0,
            extensible: false,
        };
        self.codec_tag = format_tag;
        // wav_write_header() pins the stream time base to 1/sample_rate;
        // accept whatever the caller set when it is valid.
        self.time_base = if stream.time_base.num > 0 && stream.time_base.den > 0 {
            stream.time_base
        } else {
            Rational::new(1, params.sample_rate.max(1) as i32)
        };
        self.sample_rate = params.sample_rate;
        self.min_pts = i64::MAX;
        self.max_pts = i64::MIN;
        self.last_duration = 0;

        io.write_bytes(&W64_GUID_RIFF)?;
        io.write_u64le(u64::MAX)?; // RIFF size, patched by the trailer
        io.write_bytes(&W64_GUID_WAVE)?;

        Self::write_guid_chunk(io, &W64_GUID_FMT, &fmt.payload())?;

        // FFmpeg writes a fact chunk for every non-PCM stream, so the sample
        // count survives even when the data chunk is cut short.
        self.fact_start = if self.codec_tag != 0x0001 && io.is_seekable() {
            let fact = Self::start_guid(io, &W64_GUID_FACT)?;
            io.write_u64le(0)?; // sample count, patched by the trailer
            Self::end_guid(io, fact)?;
            Some(fact)
        } else {
            None
        };

        self.data_start = Self::start_guid(io, &W64_GUID_DATA)?;
        self.header_written = true;
        io.flush()
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let data = packet.data.data();
        io.write_bytes(data)?;
        // wav_write_packet(): remember the timestamp span for the fact chunk.
        if packet.pts != NOPTS_VALUE {
            self.max_pts = self.max_pts.max(packet.pts);
            self.min_pts = self.min_pts.min(packet.pts);
            self.last_duration = packet.duration;
        }
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !self.header_written {
            return Ok(());
        }
        io.flush()?;
        if !io.is_seekable() {
            return Ok(());
        }

        // Close the data chunk: pad to 8 bytes and patch its size.
        Self::end_guid(io, self.data_start)?;

        let file_size = io.tell()?;
        io.seek(16)?;
        io.write_u64le(file_size)?;

        if let Some(fact) = self.fact_start {
            let span = if self.max_pts >= self.min_pts {
                self.max_pts - self.min_pts + self.last_duration
            } else {
                0
            };
            let samples = oxmpeg_core::rational::rescale_q(
                span,
                self.time_base,
                Rational::new(1, self.sample_rate as i32),
            );
            io.seek(fact + W64_CHUNK_HEADER)?;
            io.write_u64le(samples.max(0) as u64)?;
        }

        io.seek(file_size)?;
        io.flush()
    }
}

/// Muxer factory registration, following the other format crates.
pub(crate) struct W64MuxerFactory;

impl MuxerFactory for W64MuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "w64",
            long_name: "Sony Wave64",
            extensions: "w64",
            mime_types: "",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::PcmS16le,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(W64Muxer::new()))
    }
}

inventory::submit!(&W64MuxerFactory as &dyn MuxerFactory);
