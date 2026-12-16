#![forbid(unsafe_code)]
//! PNG still-image format for oxmpeg: `png` demuxer and muxer.
//!
//! Mirrors FFmpeg's `png_pipe` demuxer / `png` muxer pairing: one packet
//! is one complete PNG file. The muxer therefore writes packet bytes
//! verbatim (the png encoder emits whole files) and accepts exactly one
//! packet; a second packet is an error rather than a corrupt
//! concatenated file.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::{DemuxerFactory, MuxerFactory};
use tracing::debug;

const SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

fn invalid(msg: &str) -> Error {
    Error::InvalidData.with_context(format!("png: {msg}"))
}

/// Pixel format implied by IHDR fields plus whether a tRNS chunk was seen
/// before IDAT. Mirrors the mapping in the png decoder (which is
/// authoritative for the frames it produces); unknown combinations map
/// to `None` here and are rejected by the decoder.
fn pixel_format_for(bit_depth: u8, color_type: u8, has_trns: bool) -> PixelFormat {
    match (color_type, bit_depth) {
        (0, 1) => PixelFormat::MonoBlack,
        (0, 2) | (0, 4) | (0, 8) => {
            if has_trns {
                PixelFormat::Ya8
            } else {
                PixelFormat::Gray8
            }
        }
        (0, 16) => {
            if has_trns {
                PixelFormat::Ya16be
            } else {
                PixelFormat::Gray16be
            }
        }
        (2, 8) => {
            if has_trns {
                PixelFormat::Rgba
            } else {
                PixelFormat::Rgb24
            }
        }
        (2, 16) => {
            if has_trns {
                PixelFormat::Rgba64be
            } else {
                PixelFormat::Rgb48be
            }
        }
        (3, _) => PixelFormat::Pal8,
        (4, 8) => PixelFormat::Ya8,
        (4, 16) => PixelFormat::Ya16be,
        (6, 8) => PixelFormat::Rgba,
        (6, 16) => PixelFormat::Rgba64be,
        _ => PixelFormat::None,
    }
}

/// Parse width/height/bit-depth/color-type and tRNS presence from a
/// complete PNG byte string (stops scanning at the first IDAT).
fn sniff_header(data: &[u8]) -> Result<(u32, u32, PixelFormat)> {
    if data.len() < 8 || data[..8] != SIGNATURE {
        return Err(invalid("missing PNG signature"));
    }
    let mut pos = 8usize;
    let mut dims: Option<(u32, u32, u8, u8)> = None;
    let mut has_trns = false;
    while pos + 8 <= data.len() {
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let kind = &data[pos + 4..pos + 8];
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            break;
        };
        if data_end > data.len() {
            break;
        }
        match kind {
            b"IHDR" if len == 13 => {
                let chunk = &data[data_start..data_end];
                let g32 = |i: usize| {
                    u32::from_be_bytes([chunk[i], chunk[i + 1], chunk[i + 2], chunk[i + 3]])
                };
                dims = Some((g32(0), g32(4), chunk[8], chunk[9]));
            }
            b"tRNS" => has_trns = len > 0,
            b"IDAT" | b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }
    let (width, height, bit_depth, color_type) = dims.ok_or_else(|| invalid("missing IHDR"))?;
    Ok((
        width,
        height,
        pixel_format_for(bit_depth, color_type, has_trns && color_type != 3),
    ))
}

// ---------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------

struct PngDemuxer {
    packet: Vec<u8>,
    delivered: bool,
}

impl PngDemuxer {
    fn new() -> Self {
        Self {
            packet: Vec::new(),
            delivered: false,
        }
    }
}

impl Demuxer for PngDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // A PNG file is a single packet: consume the whole input now
        // (streaming-friendly, no seeking) and hand it out in
        // read_packet.
        let mut all: Vec<u8> = Vec::new();
        loop {
            let chunk = io.read_up_to(64 * 1024)?;
            if chunk.is_empty() {
                break;
            }
            all.extend_from_slice(&chunk);
        }
        let (width, height, pixel_format) = sniff_header(&all)?;
        debug!(width, height, ?pixel_format, "png: header");
        self.packet = all;
        self.delivered = false;

        let mut params = CodecParameters::new(CodecId::Png, MediaType::Video);
        params.width = width;
        params.height = height;
        params.pixel_format = pixel_format;
        params.time_base = Rational::new(1, 25);
        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 25);
        stream.duration = 1;
        stream.nb_frames = 1;
        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        if self.delivered || self.packet.is_empty() {
            return Err(Error::Eof);
        }
        self.delivered = true;
        let mut pkt = Packet::from_slice(&self.packet);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.flags |= oxmpeg_core::packet::PacketFlags::KEY;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        _stream_index: usize,
        _timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        // Single-packet format: rewinding redelivers the packet.
        self.delivered = false;
        Ok(())
    }
}

struct PngDemuxerFactory;

impl DemuxerFactory for PngDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "png",
            long_name: "PNG image",
            extensions: "png",
            mime_types: "image/png",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        if data.buf.len() >= SIGNATURE.len() && data.buf[..SIGNATURE.len()] == SIGNATURE {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(PngDemuxer::new()))
    }
}

inventory::submit!(&PngDemuxerFactory as &dyn DemuxerFactory);

// ---------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------

struct PngMuxer {
    written: bool,
}

impl Muxer for PngMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }
        if streams.len() != 1 {
            return Err(Error::InvalidArgument
                .with_context("png: muxer writes a single image stream; got extra streams"));
        }
        if streams[0].codec_params.codec_id != CodecId::Png {
            return Err(Error::InvalidArgument
                .with_context("png: muxer requires the png codec (re-encode, no stream copy)"));
        }
        // No file header: each packet already is a complete PNG file.
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if packet.stream_index != 0 {
            return Err(Error::InvalidArgument
                .with_context("png: muxer writes a single image stream; packet is not stream 0"));
        }
        if self.written {
            return Err(Error::InvalidArgument
                .with_context("png: muxer writes a single image; got a second packet"));
        }
        self.written = true;
        io.write_bytes(packet.data.data())?;
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !self.written {
            return Err(Error::InvalidArgument.with_context("png: muxer wrote no image packet"));
        }
        io.flush()
    }
}

struct PngMuxerFactory;

impl MuxerFactory for PngMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "png",
            long_name: "PNG image",
            extensions: "png",
            mime_types: "image/png",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::None,
            video_codec: CodecId::Png,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(PngMuxer { written: false }))
    }
}

inventory::submit!(&PngMuxerFactory as &dyn MuxerFactory);
