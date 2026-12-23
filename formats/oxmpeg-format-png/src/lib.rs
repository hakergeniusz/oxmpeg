#![forbid(unsafe_code)]
//! PNG still-image format for oxmpeg: `png` demuxer and muxer.
//!
//! Mirrors FFmpeg's `png_pipe` demuxer / `png` muxer pairing: one packet
//! is one complete PNG file. The muxer therefore writes packet bytes
//! verbatim (the png encoder emits whole files) and accepts exactly one
//! packet; a second packet is an error rather than a corrupt
//! concatenated file.
//!
//! Animated PNG (an `acTL` chunk before the first IDAT) is demuxed like
//! FFmpeg's `apng` demuxer: everything from IHDR up to the first fcTL
//! becomes codec extradata, and each fcTL plus the IDAT/fdAT chunks that
//! follow it is emitted as one packet whose duration comes from the
//! fcTL delay fields (time base 1/100000). The stream is tagged
//! `CodecId::Apng`; a file without acTL or fcTL keeps the still-image
//! single-packet path. Unlike FFmpeg, an acTL without any fcTL falls
//! back to the still image instead of failing to open.

use std::borrow::Cow;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketSideData, PacketSideDataType};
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
            b"tRNS" => has_trns = true,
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
// APNG (animated PNG)
// ---------------------------------------------------------------------------

/// One chunk located in the buffered PNG byte string.
#[derive(Debug, Clone, Copy)]
struct ChunkRef {
    /// Offset of the 4-byte length field.
    pos: usize,
    /// Payload length.
    len: usize,
    kind: [u8; 4],
    /// Offset of the payload.
    data_start: usize,
}

/// Walk the chunk list of a complete PNG byte string, stopping after IEND.
fn scan_chunks(data: &[u8]) -> Result<Vec<ChunkRef>> {
    let mut chunks = Vec::new();
    let mut pos = SIGNATURE.len();
    while pos + 8 <= data.len() {
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let kind = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| invalid("chunk too long"))?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| invalid("chunk too long"))?;
        if crc_end > data.len() {
            return Err(invalid("truncated chunk"));
        }
        chunks.push(ChunkRef {
            pos,
            len,
            kind,
            data_start,
        });
        if &kind == b"IEND" {
            break;
        }
        pos = crc_end;
    }
    Ok(chunks)
}

/// Latin-1 (ISO 8859-1) bytes to UTF-8, matching the png decoder's
/// iso88591_to_utf8 treatment of tEXt keywords and text.
fn latin1_to_utf8(bytes: &[u8]) -> String {
    bytes.iter().copied().map(char::from).collect()
}

/// Parse a tEXt chunk into (keyword, text); malformed chunks are ignored.
fn decode_text_chunk(chunk: &[u8]) -> Option<(String, String)> {
    let nul = chunk.iter().position(|&b| b == 0)?;
    if nul == 0 {
        return None;
    }
    Some((
        latin1_to_utf8(&chunk[..nul]),
        latin1_to_utf8(&chunk[nul + 1..]),
    ))
}

/// APNG output pixel format, mirroring the APNG branch of FFmpeg's png
/// decoder (pngdec.c): palette frames always decode to RGBA, 2/4-bit gray
/// expands to gray8, and tRNS promotes gray/RGB to the alpha formats.
/// 1-bit gray differs deliberately: FFmpeg reports it as unsupported, we
/// expand it to gray8.
fn apng_pixel_format(bit_depth: u8, color_type: u8, has_trns: bool) -> PixelFormat {
    match (color_type, bit_depth) {
        (3, _) => PixelFormat::Rgba,
        (0, 1) => PixelFormat::Gray8,
        (0, 2..=8) => {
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
        (4, 8) => PixelFormat::Ya8,
        (4, 16) => PixelFormat::Ya16be,
        (6, 8) => PixelFormat::Rgba,
        (6, 16) => PixelFormat::Rgba64be,
        _ => PixelFormat::None,
    }
}

/// One APNG frame packet, as sliced out of the buffered file.
#[derive(Debug, Clone, Copy)]
struct ApngFrameInfo {
    /// Offset of the leading fcTL chunk.
    start: usize,
    /// End of the packet (start of the next fcTL or the IEND chunk).
    end: usize,
    /// Presentation timestamp in the 1/100000 stream time base.
    pts: i64,
    /// Frame duration in the 1/100000 stream time base.
    duration: i64,
    key: bool,
    /// Byte offset of the fcTL chunk, reported as the packet position.
    pos: i64,
}

/// APNG stream description extracted from a buffered file.
struct ApngInfo {
    extradata: Vec<u8>,
    frames: Vec<ApngFrameInfo>,
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    duration: i64,
}

const APNG_FCTL_LEN: usize = 26;
const APNG_DISPOSE_OP_PREVIOUS: u8 = 2;
const APNG_DISPOSE_OP_BACKGROUND: u8 = 1;
const APNG_BLEND_OP_SOURCE: u8 = 0;
const APNG_TIME_BASE: i64 = 100_000;

/// FFmpeg apngdec.c delay handling: a zero denominator means hundredths of
/// a second, a zero numerator (or an absurd rate) falls back to 15 fps.
/// The duration is rescaled to the 1/100000 demuxer time base.
fn apng_duration(delay_num: u16, delay_den: u16) -> i64 {
    let mut num = i64::from(delay_num);
    let mut den = i64::from(delay_den);
    if den == 0 {
        den = 100;
    }
    if num == 0 {
        num = 1;
        den = 15;
    }
    (num * APNG_TIME_BASE + den / 2) / den
}

fn be32(data: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

/// Parse the APNG packet layout out of a complete animated PNG file.
///
/// Chunk order and validation mirror FFmpeg's apngdec.c: acTL must sit
/// before the first IDAT, extradata is everything up to the first fcTL,
/// and a frame packet runs from its fcTL to the next fcTL or IEND.
fn parse_apng(data: &[u8], chunks: &[ChunkRef]) -> Result<ApngInfo> {
    let ihdr_chunk = chunks
        .first()
        .filter(|c| &c.kind == b"IHDR" && c.len == 13)
        .ok_or_else(|| invalid("missing IHDR"))?;
    let ihdr = &data[ihdr_chunk.data_start..ihdr_chunk.data_start + 13];
    let (width, height) = (be32(ihdr, 0), be32(ihdr, 4));
    if width == 0 || height == 0 {
        return Err(invalid("zero width or height"));
    }
    let (bit_depth, color_type) = (ihdr[8], ihdr[9]);

    let first_fctl = chunks
        .iter()
        .position(|c| &c.kind == b"fcTL")
        .ok_or_else(|| invalid("missing fcTL"))?;
    let has_trns = chunks[..first_fctl].iter().any(|c| &c.kind == b"tRNS");
    let extradata = data[SIGNATURE.len()..chunks[first_fctl].pos].to_vec();

    let mut frames: Vec<ApngFrameInfo> = Vec::new();
    let mut pts = 0i64;
    for (idx, chunk) in chunks.iter().enumerate() {
        if &chunk.kind != b"fcTL" {
            continue;
        }
        if chunk.len != APNG_FCTL_LEN {
            return Err(invalid("fcTL length is not 26"));
        }
        let payload = &data[chunk.data_start..chunk.data_start + chunk.len];
        let sequence = be32(payload, 0);
        let (fw, fh, fx, fy) = (
            be32(payload, 4),
            be32(payload, 8),
            be32(payload, 12),
            be32(payload, 16),
        );
        let delay_num = u16::from_be_bytes([payload[20], payload[21]]);
        let delay_den = u16::from_be_bytes([payload[22], payload[23]]);
        let dispose = payload[24];
        let blend = payload[25];

        let next = chunks
            .get(idx + 1)
            .ok_or_else(|| invalid("fcTL without image data"))?;
        if &next.kind == b"fcTL" || &next.kind == b"IEND" {
            return Err(invalid("empty APNG frame"));
        }
        let end = chunks[idx + 1..]
            .iter()
            .find(|c| &c.kind == b"fcTL" || &c.kind == b"IEND")
            .map_or(data.len(), |c| c.pos);

        if fw == 0 || fh == 0 || fx >= width || fw > width - fx || fy >= height || fh > height - fy
        {
            return Err(invalid("APNG frame outside the canvas"));
        }
        let mut dispose = dispose;
        let key = if fw != width || fh != height || fx != 0 || fy != 0 {
            if sequence == 0 {
                return Err(invalid("first APNG frame is not the full canvas"));
            }
            false
        } else {
            if sequence == 0 && dispose == APNG_DISPOSE_OP_PREVIOUS {
                // No previous frame to revert to: spec says treat as BACKGROUND.
                dispose = APNG_DISPOSE_OP_BACKGROUND;
            }
            dispose == APNG_DISPOSE_OP_BACKGROUND || blend == APNG_BLEND_OP_SOURCE
        };

        let duration = apng_duration(delay_num, delay_den);
        frames.push(ApngFrameInfo {
            start: chunk.pos,
            end,
            pts,
            duration,
            key,
            pos: chunk.pos as i64,
        });
        pts += duration;
    }
    if frames.is_empty() {
        return Err(invalid("APNG without frames"));
    }

    Ok(ApngInfo {
        extradata,
        frames,
        width,
        height,
        pixel_format: apng_pixel_format(bit_depth, color_type, has_trns),
        duration: pts,
    })
}

// ---------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------

struct PngDemuxer {
    data: Vec<u8>,
    delivered: bool,
    /// APNG frame packets; empty for a still PNG.
    frames: Vec<ApngFrameInfo>,
    next_frame: usize,
    /// Chunk metadata carried on the packet(s): raw eXIf bytes as Exif side
    /// data. Attached to the single still packet or the first APNG frame.
    side_data: Vec<PacketSideData>,
}

impl PngDemuxer {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            delivered: false,
            frames: Vec::new(),
            next_frame: 0,
            side_data: Vec::new(),
        }
    }
}

/// An acTL before the first IDAT marks an APNG (FFmpeg's apng probe),
/// and at least one fcTL is needed to slice out frame packets. Like the
/// probe, acTL must be 8 bytes with a non-zero frame count; its play
/// count is ignored because FFmpeg's demuxer defaults to playing once.
fn is_apng(data: &[u8], chunks: &[ChunkRef]) -> bool {
    let actl = chunks
        .iter()
        .position(|c| &c.kind == b"acTL" && c.len == 8 && be32(data, c.data_start) > 0);
    let idat = chunks.iter().position(|c| &c.kind == b"IDAT");
    let fctl = chunks.iter().position(|c| &c.kind == b"fcTL");
    matches!((actl, idat, fctl), (Some(a), Some(i), Some(_)) if a < i)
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
        self.delivered = false;
        self.frames.clear();
        self.next_frame = 0;
        let chunks = if all.len() >= SIGNATURE.len() && all[..SIGNATURE.len()] == SIGNATURE {
            scan_chunks(&all).ok()
        } else {
            None
        };
        // Raw eXIf bytes ride as packet side data (the workspace's raw
        // metadata channel, as in the webp demuxer); tEXt keywords go to
        // header metadata because `Metadata` holds strings only.
        self.side_data.clear();
        let mut metadata = Metadata::new();
        if let Some(chunks) = &chunks {
            if let Some(exif) = chunks.iter().find(|c| &c.kind == b"eXIf") {
                self.side_data.push(PacketSideData {
                    data_type: PacketSideDataType::Exif,
                    data: all[exif.data_start..exif.data_start + exif.len].to_vec(),
                });
            }
            for text in chunks.iter().filter(|c| &c.kind == b"tEXt") {
                if let Some((key, value)) =
                    decode_text_chunk(&all[text.data_start..text.data_start + text.len])
                {
                    metadata.set(key, value);
                }
            }
        }
        if let Some(chunks) = chunks.as_ref().filter(|c| is_apng(&all, c.as_slice())) {
            let info = parse_apng(&all, chunks)?;
            debug!(
                width = info.width,
                height = info.height,
                frames = info.frames.len(),
                ?info.pixel_format,
                "png: APNG header"
            );
            let time_base = Rational::new(1, APNG_TIME_BASE as i32);
            let mut params = CodecParameters::new(CodecId::Apng, MediaType::Video);
            params.width = info.width;
            params.height = info.height;
            params.pixel_format = info.pixel_format;
            params.time_base = time_base;
            params.extradata = info.extradata;
            let mut stream = Stream::new(0, params);
            stream.time_base = time_base;
            stream.duration = info.duration;
            stream.nb_frames = info.frames.len() as i64;
            self.data = all;
            self.frames = info.frames;
            return Ok(DemuxerHeader {
                streams: vec![stream],
                metadata,
                duration: info.duration * 10,
                start_time: 0,
                chapters: Vec::new(),
                programs: Vec::new(),
            });
        }

        let (width, height, pixel_format) = sniff_header(&all)?;
        debug!(width, height, ?pixel_format, "png: header");
        self.data = all;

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
            metadata,
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        if !self.frames.is_empty() {
            let Some(info) = self.frames.get(self.next_frame).copied() else {
                return Err(Error::Eof);
            };
            let first = self.next_frame == 0;
            self.next_frame += 1;
            let bytes = self
                .data
                .get(info.start..info.end)
                .ok_or(Error::InvalidData)?;
            let mut pkt = Packet::from_slice(bytes);
            pkt.pts = info.pts;
            pkt.dts = info.pts;
            pkt.duration = info.duration;
            pkt.stream_index = 0;
            pkt.pos = info.pos;
            if info.key {
                pkt.flags |= oxmpeg_core::packet::PacketFlags::KEY;
            }
            if first {
                pkt.side_data = self.side_data.clone();
            }
            return Ok(pkt);
        }
        if self.delivered || self.data.is_empty() {
            return Err(Error::Eof);
        }
        self.delivered = true;
        let mut pkt = Packet::from_slice(&self.data);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.flags |= oxmpeg_core::packet::PacketFlags::KEY;
        pkt.side_data = self.side_data.clone();
        Ok(pkt)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        _stream_index: usize,
        timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        if !self.frames.is_empty() {
            // APNG frames are only decodable in order from the start, so a
            // seek can only restart the stream (same as a flush + rewind).
            if timestamp > 0 {
                return Err(Error::PatchwelcomeNotImplemented
                    .with_context("png: seeking into an APNG is not supported"));
            }
            self.next_frame = 0;
            return Ok(());
        }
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

/// IEEE CRC-32 as used by PNG chunks (bitwise: chunk payloads here are
/// metadata-sized, so a table buys nothing).
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xedb8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    crc ^ 0xffff_ffff
}

fn write_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let start = out.len() - 4 - payload.len();
    out.extend_from_slice(&crc32(&out[start..]).to_be_bytes());
}

/// Packet bytes with an Exif side-data chunk applied.
///
/// The muxer takes whole PNG files from the encoder, so the normal path is
/// borrowed and untouched. When the packet carries `Exif` side data but its
/// bytes have no eXIf chunk yet (e.g. a side-data producer without a file
/// parser), the chunk is spliced in right after IHDR; an existing eXIf chunk
/// is kept as-is so demux -> mux stays byte-identical.
fn png_with_exif(packet: &Packet) -> Cow<'_, [u8]> {
    let data = packet.data.data();
    let Some(exif) = packet
        .side_data
        .iter()
        .find(|sd| sd.data_type == PacketSideDataType::Exif)
    else {
        return Cow::Borrowed(data);
    };
    let Ok(chunks) = scan_chunks(data) else {
        return Cow::Borrowed(data);
    };
    if chunks.iter().any(|c| &c.kind == b"eXIf") {
        return Cow::Borrowed(data);
    }
    let Some(ihdr) = chunks.first().filter(|c| &c.kind == b"IHDR") else {
        return Cow::Borrowed(data);
    };
    let insert_at = ihdr.data_start + ihdr.len + 4;
    let mut out = Vec::with_capacity(data.len() + exif.data.len() + 12);
    out.extend_from_slice(&data[..insert_at]);
    write_chunk(&mut out, b"eXIf", &exif.data);
    out.extend_from_slice(&data[insert_at..]);
    Cow::Owned(out)
}

struct PngMuxer {
    written: bool,
}

impl Muxer for PngMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }
        if streams[0].codec_params.codec_id != CodecId::Png {
            return Err(Error::InvalidArgument
                .with_context("png: muxer requires the png codec (re-encode, no stream copy)"));
        }
        // No file header: each packet already is a complete PNG file.
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if self.written {
            return Err(Error::InvalidArgument
                .with_context("png: muxer writes a single image; got a second packet"));
        }
        self.written = true;
        io.write_bytes(&png_with_exif(packet))?;
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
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
