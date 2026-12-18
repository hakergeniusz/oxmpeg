#![forbid(unsafe_code)]
//! Apple CAF (Core Audio Format) demuxer and muxer.
//!
//! The demuxer is a native port of FFmpeg's `cafdec.c`; the muxer writes the
//! inverse layout of `cafenc.c` for constant-size PCM packets:
//!
//! ```text
//! caff <version:16be> <flags:16be>
//!   desc 32  <sample rate:f64be> 'lpcm' <flags:32be> <bytes/packet:32be>
//!            <frames/packet:32be> <channels:32be> <bits/channel:32be>
//!   [chan 12 <layout tag:32be> <bitmap:32be> <descriptions:32be>]
//!   [info <size> <count:32be> (key NUL value NUL)...]
//!   data <size:64be> <edit count:32be> <PCM>
//!   [pakt 24 <packets:64be> <valid frames:64be> <priming:32be> <remainder:32be>]
//! ```
//!
//! Linear PCM uses format id `lpcm` with flags bit 0 = float and bit 1 =
//! little-endian (Apple's CoreAudio convention). Supported muxed codecs are
//! 16/32-bit little-endian integer PCM and 32-bit little-endian float.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

mod demux;

#[cfg(test)]
mod mux_tests;

/// CAF linear PCM format id, written as the raw bytes 'l','p','c','m'.
const LPCM: &[u8; 4] = b"lpcm";

/// CAF linear PCM flags (CoreAudioTypes.h).
const LPCM_FLAG_FLOAT: u32 = 1;
const LPCM_FLAG_LITTLE_ENDIAN: u32 = 2;

// --- CAF Muxer ---

/// Codec description for the muxer: (bits per channel, CAF format flags).
fn codec_id_to_caf(codec_id: CodecId) -> Option<(u32, u32)> {
    match codec_id {
        CodecId::PcmS16le => Some((16, LPCM_FLAG_LITTLE_ENDIAN)),
        CodecId::PcmS32le => Some((32, LPCM_FLAG_LITTLE_ENDIAN)),
        CodecId::PcmF32le => Some((32, LPCM_FLAG_FLOAT | LPCM_FLAG_LITTLE_ENDIAN)),
        _ => None,
    }
}

/// MOV channel layout tag for the common native layouts, mirroring what
/// `ff_mov_get_channel_layout_tag()` finds first in `mov_ch_layouts_wav`.
fn mov_layout_tag(layout: &oxmpeg_core::channel_layout::ChannelLayout) -> Option<u32> {
    match layout.nb_channels {
        1 => Some((100 << 16) | 1),
        2 => Some((101 << 16) | 2),
        6 => Some((121 << 16) | 6),
        8 => Some((128 << 16) | 8),
        _ => None,
    }
}

/// CAF muxer state.
struct CafMuxer {
    /// Position of the data chunk size field.
    data_size_pos: u64,
    /// Bytes of PCM written since the header.
    data_size: u64,
    /// Metadata to emit in the `info` chunk, in insertion order.
    metadata: Vec<(String, String)>,
}

impl CafMuxer {
    fn new() -> Self {
        Self {
            data_size_pos: 0,
            data_size: 0,
            metadata: Vec::new(),
        }
    }
}

impl Muxer for CafMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }

        let params = &streams[0].codec_params;
        let (bits, flags) = codec_id_to_caf(params.codec_id).ok_or(Error::InvalidArgument)?;

        let channels = params.channel_layout.nb_channels;
        if channels <= 0 || params.sample_rate == 0 {
            return Err(Error::InvalidArgument);
        }
        let sample_rate = params.sample_rate;
        let block_align = channels as u32 * (bits / 8);

        // File header: magic, version, flags (cafenc.c).
        io.write_bytes(b"caff")?;
        io.write_u16be(1)?; // mFileVersion
        io.write_u16be(0)?; // mFileFlags

        // Audio Description chunk.
        io.write_bytes(b"desc")?;
        io.write_bytes(&32u64.to_be_bytes())?; // mChunkSize
        io.write_bytes(&(sample_rate as f64).to_bits().to_be_bytes())?; // mSampleRate
        io.write_bytes(LPCM)?; // mFormatID
        io.write_u32be(flags)?; // mFormatFlags
        io.write_u32be(block_align)?; // mBytesPerPacket
        io.write_u32be(1)?; // mFramesPerPacket
        io.write_u32be(channels as u32)?; // mChannelsPerFrame
        io.write_u32be(bits)?; // mBitsPerChannel

        if let Some(tag) = mov_layout_tag(&params.channel_layout) {
            io.write_bytes(b"chan")?;
            io.write_bytes(&12u64.to_be_bytes())?;
            io.write_u32be(tag)?; // mMaskLayoutTag
            io.write_u32be(0)?; // mMaskBitmap
            io.write_u32be(0)?; // mNumberChannelDescriptions
        }

        if !self.metadata.is_empty() {
            let mut chunk_size = 4u64;
            for (key, value) in &self.metadata {
                chunk_size += (key.len() + 1 + value.len() + 1) as u64;
            }
            io.write_bytes(b"info")?;
            io.write_bytes(&chunk_size.to_be_bytes())?;
            io.write_u32be(self.metadata.len() as u32)?;
            for (key, value) in &self.metadata {
                io.write_bytes(key.as_bytes())?;
                io.write_u8(0)?;
                io.write_bytes(value.as_bytes())?;
                io.write_u8(0)?;
            }
        }

        // Audio Data chunk; the size is patched in write_trailer().
        io.write_bytes(b"data")?;
        self.data_size_pos = io.tell()?;
        io.write_bytes(&u64::MAX.to_be_bytes())?; // mChunkSize (unknown until the trailer)
        io.write_u32be(0)?; // mEditCount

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
        if io.is_seekable() {
            let end = io.tell()?;
            io.seek(self.data_size_pos)?;
            // mChunkSize covers the 4-byte edit count as well as the payload
            // (cafenc.c writes file_size - data_pos - 8).
            io.write_bytes(&(self.data_size + 4).to_be_bytes())?;
            io.seek(end)?;
        }
        io.flush()?;
        Ok(())
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        if let Some(entry) = self.metadata.iter_mut().find(|(k, _)| k == key) {
            entry.1 = value.to_string();
        } else {
            self.metadata.push((key.to_string(), value.to_string()));
        }
        Ok(())
    }
}

// --- Muxer Factory Registration ---

struct CafMuxerFactory;

impl MuxerFactory for CafMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "caf",
            long_name: "Apple CAF (Core Audio Format)",
            extensions: "caf",
            mime_types: "audio/x-caf",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::PcmS16le,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(CafMuxer::new()))
    }
}

inventory::submit!(&CafMuxerFactory as &dyn MuxerFactory);
