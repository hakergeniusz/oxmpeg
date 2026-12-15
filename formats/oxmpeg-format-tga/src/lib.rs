#![forbid(unsafe_code)]
// TGA (Truevision Targa) still-image demuxer and muxer.
//
// Pixel behaviour follows FFmpeg's libavcodec/targa.c (decoder) and
// libavcodec/targaenc.c plus libavcodec/rle.c (encoder) byte for byte:
// same header fields, same pixel formats, same orientation and interleave
// handling, same right-to-left flip (including the missing 15bpp case in
// FFmpeg's flip switch), and the same RLE-vs-raw fallback driven by the
// uncompressed picture size.
//
// Packet contract (mirroring the rawvideo packet convention used elsewhere
// in this workspace): a demuxed packet holds decoded, tightly packed
// top-down pixels in the stream pixel format, with the 256-entry palette
// (when the pixel format is pal8) attached as PacketSideDataType::Palette
// side data: 256 little-endian u32 values 0xAARRGGBB in FFmpeg pal8 plane
// order. The muxer consumes the same representation and re-encodes it.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_EXTENSION,
    PROBE_SCORE_MAX, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::{DemuxerFactory, MuxerFactory};
use tracing::{debug, trace};

// Compression types from libavcodec/targa.h.
const TGA_NODATA: u8 = 0;
const TGA_PAL: u8 = 1;
const TGA_RGB: u8 = 2;
const TGA_BW: u8 = 3;
const TGA_RLE: u8 = 8;

// Descriptor flags from libavcodec/targa.h.
const TGA_RIGHTTOLEFT: u8 = 0x10;
const TGA_TOPTOBOTTOM: u8 = 0x20;
const TGA_INTERLEAVE2: u8 = 0x40;
const TGA_INTERLEAVE4: u8 = 0x80;

const TGA_HEADER_SIZE: usize = 18;
const TGA_FOOTER: &[u8; 26] = b"\0\0\0\0\0\0\0\0TRUEVISION-XFILE.\0";
const TGA_FOOTER_MAGIC: &[u8] = b"TRUEVISION-XFILE.";

/// Parsed TGA header (libavcodec/targa.c decode_frame prologue).
#[derive(Debug, Clone, Copy)]
struct TgaHeader {
    id_length: usize,
    image_type: u8,
    first_entry: u16,
    color_entries: u16,
    entry_size_bits: u8,
    width: u16,
    height: u16,
    bits_per_pixel: u8,
    descriptor: u8,
    pixel_format: PixelFormat,
}

impl TgaHeader {
    fn is_rle(&self) -> bool {
        self.image_type & TGA_RLE != 0
    }

    fn has_no_data(&self) -> bool {
        self.image_type & !TGA_RLE == TGA_NODATA
    }

    fn bytes_per_pixel(&self) -> usize {
        (usize::from(self.bits_per_pixel) + 1) >> 3
    }
}

fn le16(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

/// Parse and validate the 18-byte header exactly as targa.c does, including
/// discarding colormap fields when the colormap flag byte is zero.
fn parse_header(data: &[u8]) -> Result<TgaHeader> {
    if data.len() < TGA_HEADER_SIZE {
        return Err(Error::InvalidData);
    }
    let id_length = usize::from(data[0]);
    let colormap_flag = data[1];
    let image_type = data[2];
    let mut first_entry = le16(data, 3);
    let mut color_entries = le16(data, 5);
    let mut entry_size_bits = data[7];
    // X/Y origin at bytes 8..12 are skipped by FFmpeg as well.
    let width = le16(data, 12);
    let height = le16(data, 14);
    let bits_per_pixel = data[16];
    let descriptor = data[17];

    if colormap_flag == 0 && (first_entry != 0 || color_entries != 0 || entry_size_bits != 0) {
        debug!("TGA file without colormap has colormap information set; ignoring it");
        first_entry = 0;
        color_entries = 0;
        entry_size_bits = 0;
    }

    // FFmpeg checks 2*colors (not the real palette size) at this point.
    let available = data.len() - TGA_HEADER_SIZE;
    if available < id_length + 2 * usize::from(color_entries) {
        return Err(Error::InvalidData);
    }

    let pixel_format = match bits_per_pixel {
        8 => {
            if image_type & !TGA_RLE == TGA_BW {
                PixelFormat::Gray8
            } else {
                PixelFormat::Pal8
            }
        }
        15 | 16 => PixelFormat::Rgb555le,
        24 => PixelFormat::Bgr24,
        32 => PixelFormat::Bgra,
        _ => return Err(Error::InvalidData),
    };

    if color_entries != 0 && usize::from(color_entries) + usize::from(first_entry) > 256 {
        return Err(Error::InvalidData);
    }

    // ff_set_dimensions rejects zero dimensions.
    if width == 0 || height == 0 {
        return Err(Error::InvalidData);
    }

    Ok(TgaHeader {
        id_length,
        image_type,
        first_entry,
        color_entries,
        entry_size_bits,
        width,
        height,
        bits_per_pixel,
        descriptor,
        pixel_format,
    })
}

/// Row walker replicating advance_line() in libavcodec/targa.c: the stored
/// row order for bottom-up images and 2/4-way interleaves. Rows are signed
/// indices into the top-down output buffer.
struct RowWalker {
    start_row: i64,
    /// Row step between stored rows: +1 top-down, -1 bottom-up.
    step: i64,
    height: i64,
    interleave: i64,
    y: i64,
    current: Option<i64>,
}

impl RowWalker {
    fn new(height: u16, descriptor: u8) -> Self {
        let interleave: i64 = if descriptor & TGA_INTERLEAVE2 != 0 {
            2
        } else if descriptor & TGA_INTERLEAVE4 != 0 {
            4
        } else {
            1
        };
        let top_to_bottom = descriptor & TGA_TOPTOBOTTOM != 0;
        let h = i64::from(height);
        let start_row = if top_to_bottom { 0 } else { h - 1 };
        let step = if top_to_bottom { 1 } else { -1 };
        Self {
            start_row,
            step,
            height: h,
            interleave,
            y: 0,
            current: if h > 0 { Some(start_row) } else { None },
        }
    }

    fn advance(&mut self) {
        self.y += self.interleave;
        if self.y < self.height {
            if let Some(row) = self.current {
                self.current = Some(row + self.interleave * self.step);
            }
        } else {
            self.y = (self.y + 1) & (self.interleave - 1);
            if self.y != 0 && self.y < self.height {
                self.current = Some(self.start_row + self.y * self.step);
            } else {
                self.current = None;
            }
        }
    }
}

/// Read the palette into FFmpeg pal8 plane order (little-endian u32
/// 0xAARRGGBB entries), starting at pos. Returns the palette and the new pos.
fn read_palette(data: &[u8], hdr: &TgaHeader, mut pos: usize) -> Result<([u32; 256], usize)> {
    let sample_size = match hdr.entry_size_bits {
        32 => 4,
        24 => 3,
        16 | 15 => 2,
        _ => return Err(Error::InvalidData),
    };
    let count = usize::from(hdr.color_entries);
    let pal_size = count * sample_size;
    if data.len() - pos < pal_size {
        return Err(Error::InvalidData);
    }
    let mut palette = [0u32; 256];
    let first = usize::from(hdr.first_entry);
    for i in 0..count {
        let entry = &data[pos + i * sample_size..pos + (i + 1) * sample_size];
        palette[first + i] = match sample_size {
            4 => u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]),
            3 => {
                0xFF00_0000
                    | u32::from(entry[0])
                    | u32::from(entry[1]) << 8
                    | u32::from(entry[2]) << 16
            }
            _ => {
                // RGB555 expansion with left bit replication, as in targa.c.
                let v = u32::from(u16::from_le_bytes([entry[0], entry[1]]));
                let mut expanded = ((v & 0x7C00) << 9) | ((v & 0x03E0) << 6) | ((v & 0x001F) << 3);
                expanded |= (expanded & 0x00E0_E0E0) >> 5;
                0xFF00_0000 | expanded
            }
        };
    }
    pos += pal_size;
    Ok((palette, pos))
}

/// Decode the pixel data of a TGA image (targa.c decode_frame body, with
/// the palette already handled by the caller when pixel_format is pal8).
/// Returns decoded top-down pixels and the palette when present.
fn decode_image(data: &[u8], hdr: &TgaHeader) -> Result<(Vec<u8>, Option<[u32; 256]>)> {
    let w = usize::from(hdr.width);
    let h = usize::from(hdr.height);
    let depth = hdr.bytes_per_pixel();
    let row_bytes = w.checked_mul(depth).ok_or(Error::InvalidData)?;
    let total_size = row_bytes.checked_mul(h).ok_or(Error::InvalidData)?;

    let mut pos = TGA_HEADER_SIZE + hdr.id_length;

    if !hdr.is_rle() && data.len() - pos < total_size {
        return Err(Error::InvalidData);
    }

    // Colormap: read into a palette plane for pal8, skipped otherwise
    // exactly as FFmpeg does.
    let mut palette: Option<[u32; 256]> = None;
    if hdr.color_entries != 0 {
        if hdr.pixel_format == PixelFormat::Pal8 {
            let (pal, next) = read_palette(data, hdr, pos)?;
            palette = Some(pal);
            pos = next;
        } else {
            let sample_size = match hdr.entry_size_bits {
                32 => 4,
                24 => 3,
                16 | 15 => 2,
                _ => return Err(Error::InvalidData),
            };
            let pal_size = usize::from(hdr.color_entries) * sample_size;
            if data.len() - pos < pal_size {
                return Err(Error::InvalidData);
            }
            pos += pal_size;
        }
    }

    let mut out = vec![0u8; total_size];
    let mut walker = RowWalker::new(hdr.height, hdr.descriptor);

    if hdr.is_rle() {
        // targa_decode_rle().
        let mut x: usize = 0;
        let mut count: usize = 0;
        while walker.current.is_some() {
            if pos >= data.len() {
                return Err(Error::InvalidData);
            }
            let packet_type = data[pos];
            pos += 1;
            count = (usize::from(packet_type & 0x7F)) + 1;
            if packet_type & 0x80 == 0 {
                while walker.current.is_some() && count > 0 {
                    let row = walker.current.unwrap() as usize;
                    let n = count.min(w - x);
                    let need = n * depth;
                    if data.len() - pos < need {
                        return Err(Error::InvalidData);
                    }
                    let dst = row * row_bytes + x * depth;
                    out[dst..dst + need].copy_from_slice(&data[pos..pos + need]);
                    pos += need;
                    count -= n;
                    x += n;
                    if x == w {
                        x = 0;
                        walker.advance();
                    }
                }
            } else {
                if data.len() - pos < depth {
                    return Err(Error::InvalidData);
                }
                let mut pixel = [0u8; 4];
                pixel[..depth].copy_from_slice(&data[pos..pos + depth]);
                pos += depth;
                while walker.current.is_some() && count > 0 {
                    let row = walker.current.unwrap() as usize;
                    let n = count.min(w - x);
                    count -= n;
                    x += n;
                    let mut dst = row * row_bytes + (x - n) * depth;
                    for _ in 0..n {
                        out[dst..dst + depth].copy_from_slice(&pixel[..depth]);
                        dst += depth;
                    }
                    if x == w {
                        x = 0;
                        walker.advance();
                    }
                }
            }
        }
        if count > 0 {
            return Err(Error::InvalidData);
        }
    } else {
        if data.len() - pos < total_size {
            return Err(Error::InvalidData);
        }
        loop {
            let row = walker.current.unwrap() as usize;
            let dst = row * row_bytes;
            out[dst..dst + row_bytes].copy_from_slice(&data[pos..pos + row_bytes]);
            pos += row_bytes;
            walker.advance();
            if walker.current.is_none() {
                break;
            }
        }
    }

    // Right-to-left stored order needs a horizontal flip. FFmpeg's flip
    // switch has no 15bpp case, so 15bpp rows stay unflipped there too.
    if hdr.descriptor & TGA_RIGHTTOLEFT != 0 {
        let unit = match hdr.bits_per_pixel {
            32 => 4,
            24 => 3,
            16 => 2,
            8 => 1,
            _ => 0,
        };
        if unit > 0 {
            for row in 0..h {
                let base = row * row_bytes;
                for x in 0..w / 2 {
                    let a = base + x * unit;
                    let b = base + (w - 1 - x) * unit;
                    for k in 0..unit {
                        out.swap(a + k, b + k);
                    }
                }
            }
        }
    }

    if hdr.pixel_format == PixelFormat::Pal8 && palette.is_none() {
        palette = Some([0u32; 256]);
    }
    Ok((out, palette))
}

fn palette_side_data(palette: &[u32; 256]) -> PacketSideData {
    let mut data = Vec::with_capacity(1024);
    for entry in palette {
        data.extend_from_slice(&entry.to_le_bytes());
    }
    PacketSideData {
        data_type: PacketSideDataType::Palette,
        data,
    }
}

fn palette_from_packet(packet: &Packet) -> Result<[u32; 256]> {
    let mut palette = [0u32; 256];
    if let Some(side) = packet
        .side_data
        .iter()
        .find(|s| s.data_type == PacketSideDataType::Palette)
    {
        if side.data.len() < 1024 {
            return Err(Error::InvalidData);
        }
        for (i, entry) in palette.iter_mut().enumerate() {
            *entry = u32::from_le_bytes([
                side.data[4 * i],
                side.data[4 * i + 1],
                side.data[4 * i + 2],
                side.data[4 * i + 3],
            ]);
        }
    }
    Ok(palette)
}

fn read_all(io: &mut BufferedIo) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    loop {
        let chunk = io.read_up_to(64 * 1024)?;
        if chunk.is_empty() {
            break;
        }
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

// ---------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------

struct TgaDemuxer {
    data: Vec<u8>,
    header: Option<TgaHeader>,
    returned: bool,
}

impl TgaDemuxer {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            header: None,
            returned: false,
        }
    }
}

impl Demuxer for TgaDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let data = read_all(io)?;
        let hdr = parse_header(&data)?;
        debug!(
            width = hdr.width,
            height = hdr.height,
            bpp = hdr.bits_per_pixel,
            image_type = hdr.image_type,
            "TGA header"
        );

        let mut params = CodecParameters::new(CodecId::Targa, MediaType::Video);
        params.width = u32::from(hdr.width);
        params.height = u32::from(hdr.height);
        params.pixel_format = hdr.pixel_format;
        params.bits_per_coded_sample = u32::from(hdr.bits_per_pixel);

        let mut stream = Stream::new(0, params);
        // Single still images use the image2 default frame rate of 25 fps.
        stream.time_base = Rational::new(1, 25);

        self.data = data;
        self.header = Some(hdr);
        self.returned = false;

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
        let hdr = self.header.ok_or(Error::InvalidData)?;
        if self.returned {
            return Err(Error::Eof);
        }
        self.returned = true;
        if hdr.has_no_data() {
            // FFmpeg consumes the packet without producing a frame.
            return Err(Error::Eof);
        }
        let (pixels, palette) = decode_image(&self.data, &hdr)?;
        trace!(
            width = hdr.width,
            height = hdr.height,
            size = pixels.len(),
            "TGA image decoded"
        );
        let mut packet = Packet::from_slice(&pixels);
        packet.pts = 0;
        packet.dts = 0;
        packet.duration = 1;
        packet.flags = PacketFlags::KEY;
        if let Some(palette) = palette {
            packet.side_data.push(palette_side_data(&palette));
        }
        Ok(packet)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        if stream_index != 0 || self.header.is_none() {
            return Err(Error::InvalidArgument);
        }
        if timestamp == 0 {
            self.returned = false;
            Ok(())
        } else {
            Err(Error::PatchwelcomeNotImplemented)
        }
    }
}

struct TgaDemuxerFactory;

impl DemuxerFactory for TgaDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "tga",
            long_name: "Truevision Targa image",
            extensions: "tga",
            mime_types: "image/x-tga",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        if parse_header(buf).is_err() {
            return 0;
        }
        // The 26-byte TRUEVISION-XFILE footer is a definite match.
        if buf.len() >= TGA_FOOTER.len() && &buf[buf.len() - 18..buf.len() - 1] == TGA_FOOTER_MAGIC
        {
            return PROBE_SCORE_MAX;
        }
        let name = data.filename.to_ascii_lowercase();
        if ["tga", "icb", "vda", "vst"]
            .iter()
            .any(|ext| name.ends_with(&format!(".{ext}")))
        {
            return PROBE_SCORE_EXTENSION;
        }
        0
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(TgaDemuxer::new()))
    }
}

inventory::submit!(&TgaDemuxerFactory as &dyn DemuxerFactory);

// ---------------------------------------------------------------------------
// Encoder helpers (libavcodec/rle.c ff_rle_count_pixels / ff_rle_encode)
// ---------------------------------------------------------------------------

/// ff_rle_count_pixels() over one row of packed pixels.
fn rle_count_pixels(row: &[u8], start: usize, len: usize, bpp: usize, same: bool) -> usize {
    let limit = len.min(127);
    let mut count: usize = 1;
    let mut idx = start + 1;
    while count < limit {
        let equal = row[idx * bpp..(idx + 1) * bpp] == row[(idx - 1) * bpp..idx * bpp];
        if same {
            if !equal {
                break;
            }
        } else if equal {
            if bpp == 1 && count + 1 < limit && row[idx] != row[idx + 1] {
                count += 1;
                idx += 1;
                continue;
            }
            count -= 1;
            break;
        }
        idx += 1;
        count += 1;
    }
    count
}

/// Try to RLE-encode all rows with a total budget of picsize bytes, exactly
/// like targa_encode_rle(). Returns None when FFmpeg would return -1 (the
/// caller then falls back to uncompressed data).
fn targa_encode_rle(
    pixels: &[u8],
    bpp: usize,
    w: usize,
    h: usize,
    picsize: usize,
) -> Option<Vec<u8>> {
    let row_bytes = w * bpp;
    let mut out: Vec<u8> = Vec::new();
    let mut remaining = picsize;
    for y in 0..h {
        let row = &pixels[y * row_bytes..(y + 1) * row_bytes];
        let budget_at_row_start = remaining;
        let mut written_this_row: usize = 0;
        let mut x: usize = 0;
        while x < w {
            let len = w - x;
            let mut count = rle_count_pixels(row, x, len, bpp, true);
            if count > 1 {
                if written_this_row + bpp + 1 > budget_at_row_start {
                    return None;
                }
                out.push((count as u8).wrapping_add(0x7F));
                out.extend_from_slice(&row[x * bpp..(x + 1) * bpp]);
                written_this_row += bpp + 1;
            } else {
                count = rle_count_pixels(row, x, len, bpp, false);
                if count == 0 {
                    count = 1;
                }
                if written_this_row + bpp * count >= budget_at_row_start {
                    return None;
                }
                out.push((count as u8).wrapping_sub(1));
                out.extend_from_slice(&row[x * bpp..(x + count) * bpp]);
                written_this_row += bpp * count + 1;
            }
            x += count;
        }
        remaining -= written_this_row;
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Muxer (libavcodec/targaenc.c)
// ---------------------------------------------------------------------------

struct TgaMuxer {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    rle: bool,
    written: bool,
    options: Vec<(String, String)>,
}

impl TgaMuxer {
    fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            pixel_format: PixelFormat::None,
            // FFmpeg's targa encoder defaults to rle=1.
            rle: true,
            written: false,
            options: Vec::new(),
        }
    }
}

impl Muxer for TgaMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        let params = &stream.codec_params;
        if params.codec_id != CodecId::Targa && params.codec_id != CodecId::Rawvideo {
            return Err(Error::InvalidArgument);
        }
        if params.width == 0
            || params.height == 0
            || params.width > 0xFFFF
            || params.height > 0xFFFF
        {
            return Err(Error::InvalidArgument);
        }
        match params.pixel_format {
            PixelFormat::Pal8
            | PixelFormat::Gray8
            | PixelFormat::Rgb555le
            | PixelFormat::Bgr24
            | PixelFormat::Bgra => {}
            _ => return Err(Error::InvalidArgument),
        }
        self.width = params.width;
        self.height = params.height;
        self.pixel_format = params.pixel_format;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if self.written {
            return Err(Error::InvalidArgument);
        }
        let (bpp_bits, image_type_base): (u8, u8) = match self.pixel_format {
            PixelFormat::Pal8 => (8, TGA_PAL),
            PixelFormat::Gray8 => (8, TGA_BW),
            PixelFormat::Rgb555le => (16, TGA_RGB),
            PixelFormat::Bgr24 => (24, TGA_RGB),
            PixelFormat::Bgra => (32, TGA_RGB),
            _ => return Err(Error::InvalidArgument),
        };
        let bpp = usize::from(bpp_bits) / 8;
        let w = self.width as usize;
        let h = self.height as usize;
        let pixels = packet.data.data();
        if pixels.len() != w * h * bpp {
            return Err(Error::InvalidArgument);
        }

        let mut header = [0u8; TGA_HEADER_SIZE];
        header[2] = image_type_base;
        header[12..14].copy_from_slice(&(self.width as u16).to_le_bytes());
        header[14..16].copy_from_slice(&(self.height as u16).to_le_bytes());
        header[16] = bpp_bits;
        // Origin is always top-left; low bits carry the alpha depth.
        header[17] = TGA_TOPTOBOTTOM
            | if self.pixel_format == PixelFormat::Bgra {
                8
            } else {
                0
            };

        let mut palette_bytes: Vec<u8> = Vec::new();
        if self.pixel_format == PixelFormat::Pal8 {
            let palette = palette_from_packet(packet)?;
            let has_alpha = palette.iter().any(|entry| entry >> 24 != 0xFF);
            let pal_bpp: u8 = if has_alpha { 32 } else { 24 };
            header[1] = 1;
            header[6] = 1; // color_entries = 256 (little-endian at bytes 5..7)
            header[7] = pal_bpp;
            for entry in palette {
                palette_bytes.extend_from_slice(&entry.to_le_bytes()[..pal_bpp as usize / 8]);
            }
        }

        // av_image_get_buffer_size() includes the 1024-byte palette plane
        // for PAL8, which widens the RLE budget.
        let picsize = w * h * bpp
            + if self.pixel_format == PixelFormat::Pal8 {
                1024
            } else {
                0
            };
        let rle_data = if self.rle {
            targa_encode_rle(pixels, bpp, w, h, picsize)
        } else {
            None
        };
        let (image_type, encoded) = match rle_data {
            Some(data) => (image_type_base | TGA_RLE, data),
            None => (image_type_base, pixels.to_vec()),
        };
        header[2] = image_type;

        io.write_bytes(&header)?;
        io.write_bytes(&palette_bytes)?;
        io.write_bytes(&encoded)?;
        io.write_bytes(TGA_FOOTER)?;
        self.written = true;
        trace!(
            width = self.width,
            height = self.height,
            rle = self.rle,
            "TGA image written"
        );
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        io.flush()
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "rle" => {
                self.rle = match value {
                    "1" | "true" | "True" | "TRUE" => true,
                    "0" | "false" | "False" | "FALSE" => false,
                    _ => return Err(Error::InvalidArgument),
                };
                self.options.retain(|(existing, _)| existing != key);
                self.options.push((key.to_string(), value.to_string()));
                Ok(())
            }
            _ => Err(Error::OptionNotFound),
        }
    }

    fn options(&self) -> &[(String, String)] {
        &self.options
    }
}

struct TgaMuxerFactory;

impl MuxerFactory for TgaMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "tga",
            long_name: "Truevision Targa image",
            extensions: "tga",
            mime_types: "image/x-tga",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::None,
            video_codec: CodecId::Targa,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(TgaMuxer::new()))
    }
}

inventory::submit!(&TgaMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use super::*;
    use oxmpeg_format::io::IoContext;

    struct MemoryIo {
        shared: Arc<Mutex<Vec<u8>>>,
        pos: usize,
    }

    impl MemoryIo {
        fn new(data: Vec<u8>) -> (Self, Arc<Mutex<Vec<u8>>>) {
            let shared = Arc::new(Mutex::new(data));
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
            true
        }
    }

    fn demux(data: &[u8]) -> Result<(Stream, Packet)> {
        let (io, _) = MemoryIo::new(data.to_vec());
        let mut io = BufferedIo::new(Box::new(io));
        let mut demuxer = TgaDemuxer::new();
        let header = demuxer.read_header(&mut io)?;
        let stream = header.streams.into_iter().next().unwrap();
        let packet = demuxer.read_packet(&mut io)?;
        Ok((stream, packet))
    }

    fn mux(
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
        pixels: &[u8],
        palette: Option<&[u32; 256]>,
        rle: bool,
    ) -> Result<Vec<u8>> {
        let (io, shared) = MemoryIo::new(Vec::new());
        let mut io = BufferedIo::new(Box::new(io));
        let mut params = CodecParameters::new(CodecId::Targa, MediaType::Video);
        params.width = width;
        params.height = height;
        params.pixel_format = pixel_format;
        let stream = Stream::new(0, params);
        let mut muxer = TgaMuxer::new();
        if !rle {
            muxer.set_option("rle", "0")?;
        }
        muxer.write_header(&mut io, &[stream])?;
        let mut packet = Packet::from_slice(pixels);
        if let Some(palette) = palette {
            packet.side_data.push(palette_side_data(palette));
        }
        muxer.write_packet(&mut io, &packet)?;
        muxer.write_trailer(&mut io)?;
        io.flush()?;
        Ok(shared.lock().unwrap().clone())
    }

    fn header(image_type: u8, width: u16, height: u16, bpp: u8, descriptor: u8) -> Vec<u8> {
        let mut h = vec![0u8; 18];
        h[2] = image_type;
        h[12..14].copy_from_slice(&width.to_le_bytes());
        h[14..16].copy_from_slice(&height.to_le_bytes());
        h[16] = bpp;
        h[17] = descriptor;
        h
    }

    #[test]
    fn demux_uncompressed_bottom_up_bgr24() {
        // Stored rows are bottom-up; output must be top-down.
        let mut data = header(2, 2, 2, 24, 0x00);
        data.extend_from_slice(&[30, 31, 32, 40, 41, 42]); // bottom row
        data.extend_from_slice(&[10, 11, 12, 20, 21, 22]); // top row
        let (stream, packet) = demux(&data).unwrap();
        assert_eq!(stream.codec_params.pixel_format, PixelFormat::Bgr24);
        assert_eq!(stream.codec_params.width, 2);
        assert_eq!(
            packet.data.data(),
            &[10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42]
        );
    }

    #[test]
    fn demux_top_down_and_right_to_left() {
        let mut data = header(2, 2, 1, 24, 0x30);
        data.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        let (_, packet) = demux(&data).unwrap();
        assert_eq!(packet.data.data(), &[4, 5, 6, 1, 2, 3]);
    }

    #[test]
    fn demux_rle_packets_split_across_rows() {
        // One raw packet of 4 pixels for a 2x2 image crosses the row edge
        // exactly like FFmpeg's decoder allows.
        let mut data = header(10, 2, 2, 24, 0x20);
        data.push(3); // raw packet, 4 pixels
        data.extend_from_slice(&[1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]);
        let (_, packet) = demux(&data).unwrap();
        assert_eq!(packet.data.data(), &[1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]);

        // Run packet of 3 identical pixels then a raw packet of 1.
        let mut data = header(10, 2, 2, 24, 0x20);
        data.extend_from_slice(&[0x82, 9, 9, 9, 0, 7, 7, 7]);
        let (_, packet) = demux(&data).unwrap();
        assert_eq!(packet.data.data(), &[9, 9, 9, 9, 9, 9, 9, 9, 9, 7, 7, 7]);
    }

    #[test]
    fn demux_gray8_and_rgb555() {
        let mut data = header(3, 2, 1, 8, 0x20);
        data.extend_from_slice(&[17, 250]);
        let (stream, packet) = demux(&data).unwrap();
        assert_eq!(stream.codec_params.pixel_format, PixelFormat::Gray8);
        assert_eq!(packet.data.data(), &[17, 250]);

        let mut data = header(2, 2, 1, 16, 0x20);
        data.extend_from_slice(&[0x00, 0x7C, 0xE0, 0x03]); // le 555 pixels
        let (stream, packet) = demux(&data).unwrap();
        assert_eq!(stream.codec_params.pixel_format, PixelFormat::Rgb555le);
        assert_eq!(packet.data.data(), &[0x00, 0x7C, 0xE0, 0x03]);
    }

    #[test]
    fn demux_pal8_24bit_palette_with_offset() {
        let mut data = vec![0u8; 18];
        data[1] = 1; // colormap present
        data[2] = 1; // palettised
        data[3..5].copy_from_slice(&1u16.to_le_bytes()); // first entry 1
        data[5..7].copy_from_slice(&2u16.to_le_bytes()); // 2 entries
        data[7] = 24;
        data[12..14].copy_from_slice(&2u16.to_le_bytes());
        data[14..16].copy_from_slice(&1u16.to_le_bytes());
        data[16] = 8;
        data[17] = 0x20;
        // Entries in BGR order.
        data.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        data.extend_from_slice(&[1, 2]);
        let (stream, packet) = demux(&data).unwrap();
        assert_eq!(stream.codec_params.pixel_format, PixelFormat::Pal8);
        assert_eq!(packet.data.data(), &[1, 2]);
        let side = packet
            .side_data
            .iter()
            .find(|s| s.data_type == PacketSideDataType::Palette)
            .unwrap();
        let entry = |i: usize| {
            u32::from_le_bytes([
                side.data[4 * i],
                side.data[4 * i + 1],
                side.data[4 * i + 2],
                side.data[4 * i + 3],
            ])
        };
        assert_eq!(entry(0), 0);
        assert_eq!(entry(1), 0xFF1E_140A);
        assert_eq!(entry(2), 0xFF3C_3228);
    }

    #[test]
    fn demux_interleave2_rows() {
        // 2-way interleave stores rows 0,2,1,3 for a 1x4 image.
        let mut data = header(2, 1, 4, 24, 0x60);
        data.extend_from_slice(&[0, 0, 0, 2, 2, 2, 1, 1, 1, 3, 3, 3]);
        let (_, packet) = demux(&data).unwrap();
        assert_eq!(packet.data.data(), &[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]);
    }

    #[test]
    fn mux_matches_ffmpeg_uncompressed_layout() {
        let out = mux(2, 1, PixelFormat::Bgr24, &[1, 2, 3, 4, 5, 6], None, false).unwrap();
        let mut expected = header(2, 2, 1, 24, 0x20);
        expected.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        expected.extend_from_slice(TGA_FOOTER);
        assert_eq!(out, expected);
    }

    #[test]
    fn mux_rle_run_and_raw_budget() {
        // Solid colour compresses to one run packet per row.
        let pixels = [9u8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9];
        let out = mux(2, 2, PixelFormat::Bgr24, &pixels, None, true).unwrap();
        assert_eq!(out[2], 10);
        assert_eq!(&out[18..26], &[0x81, 9, 9, 9, 0x81, 9, 9, 9]);

        // Noisy pixels exceed the picsize budget, so FFmpeg (and this
        // muxer) fall back to uncompressed data.
        let mut noisy = Vec::new();
        for i in 0..24u8 {
            noisy.push(i.wrapping_mul(37).wrapping_add(11));
        }
        let out = mux(4, 2, PixelFormat::Bgr24, &noisy, None, true).unwrap();
        assert_eq!(out[2], 2);
        assert_eq!(&out[18..42], &noisy[..]);
    }

    #[test]
    fn mux_pal8_palette_alpha_switch() {
        // All entries opaque -> 24-bit palette entries.
        let mut palette = [0xFF00_0000u32; 256];
        palette[0] = 0xFF00_000A; // B=10,G=0,R=0,A=FF
        palette[1] = 0xFF00_0014;
        let out = mux(2, 1, PixelFormat::Pal8, &[0, 1], Some(&palette), false).unwrap();
        assert_eq!(out[1], 1);
        assert_eq!(out[7], 24);
        assert_eq!(out[5..7], [0, 1]);
        assert_eq!(&out[18..21], &[10, 0, 0]);

        palette[1] = 0x8000_0014; // one transparent entry -> 32-bit entries
        let out = mux(2, 1, PixelFormat::Pal8, &[0, 1], Some(&palette), false).unwrap();
        assert_eq!(out[7], 32);
        assert_eq!(&out[18..22], &[10, 0, 0, 0xFF]);
    }

    #[test]
    fn roundtrip_all_pixel_formats() {
        let cases: Vec<(PixelFormat, Vec<u8>)> = vec![
            (PixelFormat::Bgr24, (0..30u8).map(|i| i * 7).collect()),
            (PixelFormat::Bgra, (0..40u8).map(|i| i * 3 + 1).collect()),
            (PixelFormat::Gray8, (0..10u8).map(|i| i * 11).collect()),
            (PixelFormat::Rgb555le, (0..20u8).map(|i| i * 13).collect()),
        ];
        for (format, pixels) in cases {
            let w = 5;
            let h = 2;
            let encoded = mux(w, h, format, &pixels, None, true).unwrap();
            let (stream, packet) = demux(&encoded).unwrap();
            assert_eq!(stream.codec_params.pixel_format, format);
            assert_eq!(packet.data.data(), &pixels[..], "format {format:?}");
        }
        // pal8 with palette.
        let mut palette = [0u32; 256];
        for (i, entry) in palette.iter_mut().enumerate() {
            *entry = 0xFF00_0000 | (i as u32) | (i as u32) << 8 | (i as u32) << 16;
        }
        let pixels: Vec<u8> = (0..10u8).collect();
        let encoded = mux(5, 2, PixelFormat::Pal8, &pixels, Some(&palette), true).unwrap();
        let (_, packet) = demux(&encoded).unwrap();
        assert_eq!(packet.data.data(), &pixels[..]);
        assert_eq!(packet.side_data[0].data_type, PacketSideDataType::Palette);
    }

    #[test]
    fn malformed_inputs_error_cleanly() {
        // Truncated header.
        assert!(demux(&[0u8; 10]).is_err());
        // Unsupported bpp.
        let mut data = header(2, 1, 1, 12, 0x20);
        data.extend_from_slice(&[0, 0]);
        assert!(demux(&data).is_err());
        // Zero dimension.
        let data = header(2, 0, 1, 24, 0x20);
        assert!(demux(&data).is_err());
        // Truncated uncompressed data.
        let mut data = header(2, 2, 2, 24, 0x20);
        data.extend_from_slice(&[1, 2, 3]);
        assert_eq!(
            demux(&data).err().map(|e| e.root_cause().clone()),
            Some(Error::InvalidData)
        );
        // RLE packet running past the image bounds.
        let mut data = header(10, 1, 1, 24, 0x20);
        data.extend_from_slice(&[0x85, 1, 2, 3]);
        assert!(demux(&data).is_err());
        // RLE raw packet with missing pixel bytes.
        let mut data = header(10, 2, 1, 24, 0x20);
        data.extend_from_slice(&[1, 1, 2]);
        assert!(demux(&data).is_err());
    }

    #[test]
    fn probe_scores() {
        let factory = TgaDemuxerFactory;
        let mut data = header(2, 1, 1, 24, 0x20);
        data.extend_from_slice(&[1, 2, 3]);
        data.extend_from_slice(TGA_FOOTER);
        let probe = ProbeData {
            filename: "image.bin",
            buf: &data,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX);

        let no_footer = &data[..21];
        let probe = ProbeData {
            filename: "image.tga",
            buf: no_footer,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_EXTENSION);

        let probe = ProbeData {
            filename: "image.bin",
            buf: no_footer,
        };
        assert_eq!(factory.probe(&probe), 0);

        let probe = ProbeData {
            filename: "image.tga",
            buf: &[0u8; 4],
        };
        assert_eq!(factory.probe(&probe), 0);
    }

    #[test]
    fn muxer_validates_header() {
        let (io, _) = MemoryIo::new(Vec::new());
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = TgaMuxer::new();
        assert_eq!(
            muxer
                .write_header(&mut io, &[])
                .err()
                .map(|e| e.root_cause().clone()),
            Some(Error::StreamNotFound)
        );

        let mut params = CodecParameters::new(CodecId::Targa, MediaType::Video);
        params.width = 0x1_0000;
        params.height = 4;
        params.pixel_format = PixelFormat::Bgr24;
        let stream = Stream::new(0, params);
        assert!(muxer.write_header(&mut io, &[stream]).is_err());

        let mut params = CodecParameters::new(CodecId::Targa, MediaType::Video);
        params.width = 4;
        params.height = 4;
        params.pixel_format = PixelFormat::Rgb24;
        let stream = Stream::new(0, params);
        assert!(muxer.write_header(&mut io, &[stream]).is_err());

        // Unknown option.
        assert_eq!(
            muxer.set_option("nope", "1").err(),
            Some(Error::OptionNotFound)
        );
        assert!(muxer.set_option("rle", "banana").is_err());
    }

    #[test]
    fn second_packet_and_short_payload_rejected() {
        let (io, shared) = MemoryIo::new(Vec::new());
        let mut io = BufferedIo::new(Box::new(io));
        let mut params = CodecParameters::new(CodecId::Targa, MediaType::Video);
        params.width = 1;
        params.height = 1;
        params.pixel_format = PixelFormat::Gray8;
        let stream = Stream::new(0, params);
        let mut muxer = TgaMuxer::new();
        muxer.write_header(&mut io, &[stream]).unwrap();
        let short = Packet::from_slice(&[]);
        assert!(muxer.write_packet(&mut io, &short).is_err());
        let packet = Packet::from_slice(&[42]);
        muxer.write_packet(&mut io, &packet).unwrap();
        assert!(muxer.write_packet(&mut io, &packet).is_err());
        drop(shared);
    }

    #[test]
    fn factory_descriptors() {
        let demux = TgaDemuxerFactory;
        assert_eq!(demux.descriptor().name, "tga");
        assert_eq!(demux.descriptor().priority, 100);
        assert!(demux.create().is_ok());
        let mux = TgaMuxerFactory;
        assert_eq!(mux.descriptor().name, "tga");
        assert_eq!(mux.descriptor().video_codec, CodecId::Targa);
        assert!(mux.create().is_ok());
    }
}
