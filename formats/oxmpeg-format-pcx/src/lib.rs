#![forbid(unsafe_code)]
// PCX (PC Paintbrush) still-image demuxer and muxer.
//
// Pixel behaviour follows FFmpeg's libavcodec/pcx.c (decoder) and
// libavcodec/pcxenc.c (encoder) byte for byte: header layout, the planar
// and packed layouts, the RLE decoder quirks (zero-filled short rows, a
// trailing 0xC0-or-larger byte kept literal at EOF), the encoder run
// splitting and odd plane-size padding, and both palette locations (the
// 16-colour header palette and the 256-colour 0x0C trailer).
//
// Packet contract (mirroring the rawvideo packet convention used elsewhere
// in this workspace): a demuxed packet holds decoded, tightly packed
// top-down pixels in the stream pixel format, with the 256-entry palette
// (when the pixel format is pal8) attached as PacketSideDataType::Palette
// side data: 256 little-endian u32 values 0xAARRGGBB in FFmpeg pal8 plane
// order. The muxer consumes the same representation and re-encodes it.
// The sample aspect ratio from the header DPI pair is carried in stream
// metadata under "sample_aspect_ratio" as "num:den".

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
    ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::{DemuxerFactory, MuxerFactory};
use tracing::{debug, trace};

const PCX_HEADER_SIZE: usize = 128;

/// Parsed PCX header (libavcodec/pcx.c pcx_decode_frame prologue).
#[derive(Debug, Clone, Copy)]
struct PcxHeader {
    compressed: u8,
    bits_per_pixel: u8,
    width: u32,
    height: u32,
    hdpi: u16,
    vdpi: u16,
    nplanes: u8,
    bytes_per_line: u16,
    pixel_format: PixelFormat,
}

impl PcxHeader {
    fn bytes_per_scanline(&self) -> usize {
        usize::from(self.nplanes) * usize::from(self.bytes_per_line)
    }
}

fn le16(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

/// Parse and validate the 128-byte header exactly as pcx.c does.
fn parse_header(data: &[u8]) -> Result<PcxHeader> {
    if data.len() < PCX_HEADER_SIZE {
        return Err(Error::InvalidData);
    }
    if data[0] != 0x0A || data[1] > 5 {
        return Err(Error::InvalidData);
    }
    let compressed = data[2];
    let bits_per_pixel = data[3];
    let xmin = le16(data, 4);
    let ymin = le16(data, 6);
    let xmax = le16(data, 8);
    let ymax = le16(data, 10);
    let hdpi = le16(data, 12);
    let vdpi = le16(data, 14);
    if xmax < xmin || ymax < ymin {
        return Err(Error::InvalidData);
    }
    let width = u32::from(xmax - xmin) + 1;
    let height = u32::from(ymax - ymin) + 1;
    // Bytes 16..65 (16-colour palette and reserved) are skipped here.
    let nplanes = data[65];
    let bytes_per_line = le16(data, 66);
    let bytes_per_scanline = u64::from(nplanes) * u64::from(bytes_per_line);

    let needed = (u64::from(width) * u64::from(bits_per_pixel) * u64::from(nplanes)).div_ceil(8);
    if bytes_per_scanline < needed {
        return Err(Error::InvalidData);
    }
    if compressed == 0 && bytes_per_scanline > ((data.len() - 68) as u64) / u64::from(height) {
        return Err(Error::InvalidData);
    }

    let pixel_format = match (usize::from(nplanes) << 8) + usize::from(bits_per_pixel) {
        0x0308 => PixelFormat::Rgb24,
        0x0108 | 0x0104 | 0x0102 | 0x0101 | 0x0401 | 0x0301 | 0x0201 => PixelFormat::Pal8,
        _ => return Err(Error::InvalidData),
    };

    Ok(PcxHeader {
        compressed,
        bits_per_pixel,
        width,
        height,
        hdpi,
        vdpi,
        nplanes,
        bytes_per_line,
        pixel_format,
    })
}

/// pcx_rle_decode(): decode one scanline, zero-filling any short tail.
fn rle_decode_row(
    data: &[u8],
    pos: &mut usize,
    scanline: &mut [u8],
    compressed: bool,
) -> Result<()> {
    if data.len() - *pos < 1 {
        return Err(Error::InvalidData);
    }
    let mut i: usize = 0;
    if compressed {
        while i < scanline.len() && *pos < data.len() {
            let mut run: usize = 1;
            let mut value = data[*pos];
            *pos += 1;
            if value >= 0xC0 && *pos < data.len() {
                run = usize::from(value & 0x3F);
                value = data[*pos];
                *pos += 1;
            }
            while i < scanline.len() && run > 0 {
                scanline[i] = value;
                i += 1;
                run -= 1;
            }
        }
    } else {
        let n = scanline.len().min(data.len() - *pos);
        scanline[..n].copy_from_slice(&data[*pos..*pos + n]);
        *pos += n;
        i = n;
    }
    scanline[i..].fill(0);
    Ok(())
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

/// Decode a whole PCX image (pcx.c pcx_decode_frame body).
fn decode_image(data: &[u8], hdr: &PcxHeader) -> Result<(Vec<u8>, Option<[u32; 256]>)> {
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let bpp = usize::from(hdr.bits_per_pixel);
    let nplanes = usize::from(hdr.nplanes);
    let bytes_per_line = usize::from(hdr.bytes_per_line);
    let compressed = hdr.compressed != 0;

    let out_size = match hdr.pixel_format {
        PixelFormat::Rgb24 => w
            .checked_mul(3)
            .and_then(|n| n.checked_mul(h))
            .ok_or(Error::InvalidData)?,
        _ => w.checked_mul(h).ok_or(Error::InvalidData)?,
    };
    let mut out = vec![0u8; out_size];
    let mut scanline = vec![0u8; hdr.bytes_per_scanline()];
    let mut pos = PCX_HEADER_SIZE;
    let mut palette: Option<[u32; 256]> = None;

    if nplanes == 3 && bpp == 8 {
        for y in 0..h {
            rle_decode_row(data, &mut pos, &mut scanline, compressed)?;
            for x in 0..w {
                out[(y * w + x) * 3] = scanline[x];
                out[(y * w + x) * 3 + 1] = scanline[x + bytes_per_line];
                out[(y * w + x) * 3 + 2] = scanline[x + 2 * bytes_per_line];
            }
        }
    } else if nplanes == 1 && bpp == 8 {
        if data.len() < 769 {
            return Err(Error::InvalidData);
        }
        for y in 0..h {
            rle_decode_row(data, &mut pos, &mut scanline, compressed)?;
            out[y * w..(y + 1) * w].copy_from_slice(&scanline[..w]);
        }
        let palstart = data.len() - 769;
        if pos != palstart {
            debug!(pos, palstart, "PCX image data possibly corrupted");
            pos = palstart;
        }
        if data[pos] != 12 {
            return Err(Error::InvalidData);
        }
        pos += 1;
        let mut pal = [0u32; 256];
        for entry in pal.iter_mut() {
            *entry = 0xFF00_0000
                | u32::from(data[pos]) << 16
                | u32::from(data[pos + 1]) << 8
                | u32::from(data[pos + 2]);
            pos += 3;
        }
        palette = Some(pal);
    } else if nplanes == 1 {
        // Packed 1/2/4bpp, most significant bits first (get_bits).
        for y in 0..h {
            rle_decode_row(data, &mut pos, &mut scanline, compressed)?;
            for x in 0..w {
                let bitpos = x * bpp;
                let byte = scanline[bitpos / 8];
                let shift = 8 - bpp - (bitpos % 8);
                let mask = (1u16 << bpp) - 1;
                out[y * w + x] = ((u16::from(byte) >> shift) & mask) as u8;
            }
        }
    } else {
        // Planar 1bpp (2, 3 or 4 planes), plane 0 is the most significant bit.
        for y in 0..h {
            rle_decode_row(data, &mut pos, &mut scanline, compressed)?;
            for x in 0..w {
                let mask = 0x80u16 >> (x & 7);
                let mut v: u8 = 0;
                for plane in (0..nplanes).rev() {
                    v <<= 1;
                    v += u8::from(scanline[plane * bytes_per_line + (x >> 3)] & mask as u8 != 0);
                }
                out[y * w + x] = v;
            }
        }
    }

    if hdr.pixel_format == PixelFormat::Pal8 && palette.is_none() {
        let mut pal = [0u32; 256];
        if bpp * nplanes == 1 {
            pal[0] = 0xFF00_0000;
            pal[1] = 0xFFFF_FFFF;
        } else if hdr.bits_per_pixel < 8 {
            // 16-colour palette from the header at offset 16.
            let available = (data.len() - 16) / 3;
            let count = 16usize.min(available);
            for (i, entry) in pal.iter_mut().take(count).enumerate() {
                let o = 16 + 3 * i;
                *entry = 0xFF00_0000
                    | u32::from(data[o]) << 16
                    | u32::from(data[o + 1]) << 8
                    | u32::from(data[o + 2]);
            }
        }
        palette = Some(pal);
    }

    Ok((out, palette))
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

struct PcxDemuxer {
    data: Vec<u8>,
    header: Option<PcxHeader>,
    returned: bool,
}

impl PcxDemuxer {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            header: None,
            returned: false,
        }
    }
}

impl Demuxer for PcxDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let data = read_all(io)?;
        let hdr = parse_header(&data)?;
        debug!(
            width = hdr.width,
            height = hdr.height,
            planes = hdr.nplanes,
            bpp = hdr.bits_per_pixel,
            "PCX header"
        );

        let mut params = CodecParameters::new(CodecId::Pcx, MediaType::Video);
        params.width = hdr.width;
        params.height = hdr.height;
        params.pixel_format = hdr.pixel_format;
        params.bits_per_coded_sample = u32::from(hdr.bits_per_pixel) * u32::from(hdr.nplanes);

        let mut stream = Stream::new(0, params);
        // Single still images use the image2 default frame rate of 25 fps.
        stream.time_base = Rational::new(1, 25);
        stream
            .metadata
            .set("sample_aspect_ratio", format!("{}:{}", hdr.hdpi, hdr.vdpi));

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
        let (pixels, palette) = decode_image(&self.data, &hdr)?;
        trace!(
            width = hdr.width,
            height = hdr.height,
            size = pixels.len(),
            "PCX image decoded"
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

struct PcxDemuxerFactory;

impl DemuxerFactory for PcxDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "pcx",
            long_name: "PC Paintbrush PCX image",
            extensions: "pcx",
            mime_types: "image/x-pcx",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // Mirrors pcx_probe() in libavformat/img2dec.c.
        let buf = data.buf;
        if buf.len() < 128
            || buf[0] != 10
            || buf[1] > 5
            || buf[2] > 1
            || buf[3].count_ones() != 1
            || buf[3] > 8
            || le16(buf, 4) > le16(buf, 8)
            || le16(buf, 6) > le16(buf, 10)
            || buf[64] != 0
        {
            return 0;
        }
        if buf[74..128].iter().any(|&b| b != 0) {
            return PROBE_SCORE_EXTENSION / 4;
        }
        PROBE_SCORE_EXTENSION + 1
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(PcxDemuxer::new()))
    }
}

inventory::submit!(&PcxDemuxerFactory as &dyn DemuxerFactory);

// ---------------------------------------------------------------------------
// Encoder helpers (libavcodec/pcxenc.c)
// ---------------------------------------------------------------------------

/// avpriv_set_systematic_pal2() from libavutil/imgutils.c.
fn systematic_palette(pixel_format: PixelFormat) -> [u32; 256] {
    let mut pal = [0u32; 256];
    for (i, entry) in pal.iter_mut().enumerate() {
        let i = i as u32;
        let (r, g, b) = match pixel_format {
            PixelFormat::Rgb8 => ((i >> 5) * 36, ((i >> 2) & 7) * 36, (i & 3) * 85),
            PixelFormat::Bgr8 => ((i & 7) * 36, ((i >> 3) & 7) * 36, (i >> 6) * 85),
            PixelFormat::Rgb4Byte => ((i >> 3) * 255, ((i >> 1) & 3) * 85, (i & 1) * 255),
            PixelFormat::Bgr4Byte => ((i & 1) * 255, ((i >> 1) & 3) * 85, (i >> 3) * 255),
            _ => (i, i, i), // Gray8
        };
        // C adds the components (int arithmetic), so values above 255 carry
        // into the next channel; bitwise OR would lose those carries.
        *entry = b
            .wrapping_add(g << 8)
            .wrapping_add(r << 16)
            .wrapping_add(0xFF00_0000);
    }
    pal
}

fn put_be24(out: &mut Vec<u8>, value: u32) {
    out.push((value >> 16) as u8);
    out.push((value >> 8) as u8);
    out.push(value as u8);
}

fn put_run(out: &mut Vec<u8>, value: u8, count: u8) {
    if count != 1 || value >= 0xC0 {
        out.push(0xC0 | count);
    }
    out.push(value);
}

/// pcx_rle_encode() for one scanline. `plane_byte(plane, i)` yields the
/// i-th byte of the given plane; planes are encoded back to back, each
/// padded up to an even decoded length exactly like FFmpeg.
fn rle_encode_row(
    out: &mut Vec<u8>,
    plane_len: usize,
    nplanes: usize,
    plane_byte: impl Fn(usize, usize) -> u8,
) {
    let pad_even = plane_len & 1 == 1;
    for plane in 0..nplanes {
        let mut count: u8 = 1;
        let mut zero_pad = pad_even;
        let mut prev = plane_byte(plane, 0);
        for i in 1..plane_len {
            let cur = plane_byte(plane, i);
            if cur == prev && count < 0x3F {
                count += 1;
                continue;
            }
            put_run(out, prev, count);
            count = 1;
            prev = cur;
        }
        if zero_pad && prev == 0 && count < 0x3F {
            count += 1;
            zero_pad = false;
        }
        put_run(out, prev, count);
        if zero_pad {
            out.push(0);
        }
    }
}

fn parse_sar(value: &str) -> Option<(u64, u64)> {
    let (num, den) = value.split_once(':').or_else(|| value.split_once('/'))?;
    let num: u64 = num.trim().parse().ok()?;
    let den: u64 = den.trim().parse().ok()?;
    Some((num, den))
}

// ---------------------------------------------------------------------------
// Muxer (libavcodec/pcxenc.c)
// ---------------------------------------------------------------------------

struct PcxMuxer {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    sar_option: Option<(u64, u64)>,
    sar_metadata: Option<(u64, u64)>,
    written: bool,
    options: Vec<(String, String)>,
}

impl PcxMuxer {
    fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            pixel_format: PixelFormat::None,
            sar_option: None,
            sar_metadata: None,
            written: false,
            options: Vec::new(),
        }
    }

    fn aspect_ratio(&self) -> (u64, u64) {
        let (mut sw, mut sh) = self.sar_option.or(self.sar_metadata).unwrap_or((0, 1));
        if sw > 0xFFFF || sh > 0xFFFF {
            // av_reduce(&sw, &sh, sw, sh, 0xFFFF)
            let num = i32::try_from(sw.min(u64::from(u32::MAX))).unwrap_or(i32::MAX);
            let den = i32::try_from(sh.min(u64::from(u32::MAX))).unwrap_or(i32::MAX);
            let mut ratio = Rational::new(num, den);
            ratio.reduce(0xFFFF);
            sw = u64::try_from(ratio.num).unwrap_or(0);
            sh = u64::try_from(ratio.den).unwrap_or(0);
        }
        (sw, sh)
    }
}

impl Muxer for PcxMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        let params = &stream.codec_params;
        if params.codec_id != CodecId::Pcx && params.codec_id != CodecId::Rawvideo {
            return Err(Error::InvalidArgument);
        }
        if params.width == 0 || params.height == 0 || params.width > 65535 || params.height > 65535
        {
            return Err(Error::InvalidArgument);
        }
        match params.pixel_format {
            PixelFormat::Rgb24
            | PixelFormat::Rgb8
            | PixelFormat::Bgr8
            | PixelFormat::Rgb4Byte
            | PixelFormat::Bgr4Byte
            | PixelFormat::Gray8
            | PixelFormat::Pal8
            | PixelFormat::MonoBlack => {}
            _ => return Err(Error::InvalidArgument),
        }
        self.width = params.width;
        self.height = params.height;
        self.pixel_format = params.pixel_format;
        self.sar_metadata = stream
            .metadata
            .get("sample_aspect_ratio")
            .and_then(parse_sar);
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if self.written {
            return Err(Error::InvalidArgument);
        }
        let (bpp, nplanes): (u8, usize) = match self.pixel_format {
            PixelFormat::Rgb24 => (8, 3),
            PixelFormat::MonoBlack => (1, 1),
            _ => (8, 1),
        };
        let w = self.width as usize;
        let h = self.height as usize;
        let expected = match self.pixel_format {
            PixelFormat::Rgb24 => w * h * 3,
            PixelFormat::MonoBlack => h * w.div_ceil(8),
            _ => w * h,
        };
        let pixels = packet.data.data();
        if pixels.len() != expected {
            return Err(Error::InvalidArgument);
        }

        // Palette selection mirrors pcx_encode_frame(). pal8 without
        // palette side data uses zeros, like a zero-initialised palette plane.
        let mut mono_pal = [0u32; 256];
        mono_pal[1] = 0x00FF_FFFF;
        let pal8_palette = palette_from_packet(packet)?;
        let systematic = systematic_palette(self.pixel_format);
        let palette: Option<&[u32; 256]> = match self.pixel_format {
            PixelFormat::Rgb24 => None,
            PixelFormat::Pal8 => Some(&pal8_palette),
            PixelFormat::MonoBlack => Some(&mono_pal),
            _ => Some(&systematic),
        };

        let plane_size = (w * usize::from(bpp) + 7) >> 3;
        let line_bytes = (plane_size + 1) & !1;
        let (sw, sh) = self.aspect_ratio();

        let mut out: Vec<u8> = vec![
            10, // manufacturer
            5,  // version
            1,  // encoding (RLE)
            bpp,
        ];
        out.extend_from_slice(&0u16.to_le_bytes()); // x min
        out.extend_from_slice(&0u16.to_le_bytes()); // y min
        out.extend_from_slice(&((self.width - 1) as u16).to_le_bytes()); // x max
        out.extend_from_slice(&((self.height - 1) as u16).to_le_bytes()); // y max
        out.extend_from_slice(&(sw as u16).to_le_bytes()); // horizontal DPI
        out.extend_from_slice(&(sh as u16).to_le_bytes()); // vertical DPI
        for i in 0..16 {
            put_be24(&mut out, palette.map_or(0, |pal| pal[i]));
        }
        out.push(0); // reserved
        out.push(nplanes as u8);
        out.extend_from_slice(&(line_bytes as u16).to_le_bytes());
        while out.len() < PCX_HEADER_SIZE {
            out.push(0);
        }

        let row_stride = expected / h.max(1);
        for y in 0..h {
            let row = &pixels[y * row_stride..(y + 1) * row_stride];
            rle_encode_row(&mut out, plane_size, nplanes, |plane, i| {
                if nplanes == 3 {
                    row[i * 3 + plane]
                } else {
                    row[i]
                }
            });
        }

        if nplanes == 1 && bpp == 8 {
            out.push(12);
            let pal = palette.ok_or(Error::InvalidData)?;
            for entry in pal.iter() {
                put_be24(&mut out, *entry);
            }
        }

        io.write_bytes(&out)?;
        self.written = true;
        trace!(
            width = self.width,
            height = self.height,
            "PCX image written"
        );
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        io.flush()
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "sample_aspect_ratio" => {
                let sar = parse_sar(value).ok_or(Error::InvalidArgument)?;
                self.sar_option = Some(sar);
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

struct PcxMuxerFactory;

impl MuxerFactory for PcxMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "pcx",
            long_name: "PC Paintbrush PCX image",
            extensions: "pcx",
            mime_types: "image/x-pcx",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::None,
            video_codec: CodecId::Pcx,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(PcxMuxer::new()))
    }
}

inventory::submit!(&PcxMuxerFactory as &dyn MuxerFactory);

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
        let mut demuxer = PcxDemuxer::new();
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
    ) -> Result<Vec<u8>> {
        let (io, shared) = MemoryIo::new(Vec::new());
        let mut io = BufferedIo::new(Box::new(io));
        let mut params = CodecParameters::new(CodecId::Pcx, MediaType::Video);
        params.width = width;
        params.height = height;
        params.pixel_format = pixel_format;
        let mut stream = Stream::new(0, params);
        stream.metadata.set("sample_aspect_ratio", "1:1");
        let mut muxer = PcxMuxer::new();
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

    fn pcx_header(
        encoding: u8,
        bpp: u8,
        xmax: u16,
        ymax: u16,
        nplanes: u8,
        bytes_per_line: u16,
    ) -> Vec<u8> {
        let mut h = vec![0u8; 128];
        h[0] = 10;
        h[1] = 5;
        h[2] = encoding;
        h[3] = bpp;
        h[8..10].copy_from_slice(&xmax.to_le_bytes());
        h[10..12].copy_from_slice(&ymax.to_le_bytes());
        h[12..14].copy_from_slice(&1u16.to_le_bytes());
        h[14..16].copy_from_slice(&1u16.to_le_bytes());
        h[65] = nplanes;
        h[66..68].copy_from_slice(&bytes_per_line.to_le_bytes());
        h
    }

    fn entry(side: &PacketSideData, i: usize) -> u32 {
        u32::from_le_bytes([
            side.data[4 * i],
            side.data[4 * i + 1],
            side.data[4 * i + 2],
            side.data[4 * i + 3],
        ])
    }

    #[test]
    fn demux_rgb24_planar_rle() {
        let mut data = pcx_header(1, 8, 1, 0, 3, 2);
        // Planes R=[10,11], G=[20,21], B=[30,31] as literals.
        data.extend_from_slice(&[10, 11, 20, 21, 30, 31]);
        let (stream, packet) = demux(&data).unwrap();
        assert_eq!(stream.codec_params.pixel_format, PixelFormat::Rgb24);
        assert_eq!(packet.data.data(), &[10, 20, 30, 11, 21, 31]);
        assert_eq!(stream.metadata.get("sample_aspect_ratio"), Some("1:1"));
    }

    #[test]
    fn demux_pal8_trailer_palette() {
        let mut data = pcx_header(1, 8, 1, 0, 1, 2);
        data.extend_from_slice(&[7, 8]);
        data.push(12);
        for i in 0..256u32 {
            data.extend_from_slice(&[(i >> 16) as u8, (i >> 8) as u8, i as u8]);
        }
        let (stream, packet) = demux(&data).unwrap();
        assert_eq!(stream.codec_params.pixel_format, PixelFormat::Pal8);
        assert_eq!(packet.data.data(), &[7, 8]);
        let side = &packet.side_data[0];
        assert_eq!(entry(side, 3), 0xFF00_0003);
        assert_eq!(entry(side, 255), 0xFF00_00FF);
    }

    #[test]
    fn demux_uncompressed_pal8() {
        let mut data = pcx_header(0, 8, 1, 0, 1, 2);
        data.extend_from_slice(&[7, 8]);
        data.push(12);
        data.resize(data.len() + 768, 0);
        let (_, packet) = demux(&data).unwrap();
        assert_eq!(packet.data.data(), &[7, 8]);
    }

    #[test]
    fn demux_planar_1bpp_four_planes() {
        let mut data = pcx_header(1, 1, 7, 0, 4, 1);
        data[16..19].copy_from_slice(&[1, 2, 3]); // header palette entry 0 = 010203
        data.extend_from_slice(&[0x80, 0x40, 0x20, 0x10]);
        let (_, packet) = demux(&data).unwrap();
        // Plane 0 is the LSB: FFmpeg combines planes from nplanes-1 down to 0.
        assert_eq!(packet.data.data(), &[1, 2, 4, 8, 0, 0, 0, 0]);
        let side = &packet.side_data[0];
        assert_eq!(entry(side, 0), 0xFF01_0203);
        // pcx_palette() forces the alpha to FF for all 16 header entries;
        // entries past the palette stay zero.
        assert_eq!(entry(side, 1), 0xFF00_0000);
        assert_eq!(entry(side, 16), 0);
    }

    #[test]
    fn demux_packed_2bpp_and_mono_palette() {
        // 2bpp packed: pixels 0,1,2,3 in one byte 0x1B.
        let mut data = pcx_header(1, 2, 3, 0, 1, 1);
        data.extend_from_slice(&[0x1B]);
        let (_, packet) = demux(&data).unwrap();
        assert_eq!(packet.data.data(), &[0, 1, 2, 3]);

        // 1bpp single plane: mono palette entries 0 and 1.
        let mut data = pcx_header(1, 1, 7, 0, 1, 1);
        data.extend_from_slice(&[0b1010_0000]);
        let (_, packet) = demux(&data).unwrap();
        assert_eq!(packet.data.data(), &[1, 0, 1, 0, 0, 0, 0, 0]);
        let side = &packet.side_data[0];
        assert_eq!(entry(side, 0), 0xFF00_0000);
        assert_eq!(entry(side, 1), 0xFFFF_FFFF);
    }

    #[test]
    fn mux_rgb24_header_and_planes() {
        let out = mux(2, 1, PixelFormat::Rgb24, &[10, 20, 30, 11, 21, 31], None).unwrap();
        assert_eq!(&out[0..4], &[10, 5, 1, 8]);
        assert_eq!(le16(&out, 8), 1);
        assert_eq!(le16(&out, 12), 1); // hdpi from SAR metadata
        assert_eq!(out[65], 3);
        assert_eq!(le16(&out, 66), 2);
        assert_eq!(&out[16..64], &[0u8; 48]);
        assert_eq!(&out[128..], &[10, 11, 20, 21, 30, 31]);
    }

    #[test]
    fn mux_rle_edges() {
        // 70 identical bytes: runs of 63 and 7.
        let pixels = vec![42u8; 70];
        let out = mux(70, 1, PixelFormat::Gray8, &pixels, None).unwrap();
        assert_eq!(&out[128..132], &[0xFF, 42, 0xC7, 42]);
        // Gray8 systematic palette trailer: last entry is white.
        let trailer = &out[out.len() - 768..];
        assert_eq!(&trailer[765..768], &[255, 255, 255]);

        // Single literal >= 0xC0 with odd plane size: C1 FF then pad 0.
        let out = mux(1, 1, PixelFormat::Pal8, &[0xFF], None).unwrap();
        assert_eq!(&out[128..131], &[0xC1, 0xFF, 0x00]);

        // Single zero with odd plane size: run extended to C2 00.
        let out = mux(1, 1, PixelFormat::Pal8, &[0], None).unwrap();
        assert_eq!(&out[128..130], &[0xC2, 0x00]);
    }

    #[test]
    fn mux_mono_black() {
        let out = mux(8, 1, PixelFormat::MonoBlack, &[0b1010_0000], None).unwrap();
        assert_eq!(out[3], 1); // bits per pixel
        assert_eq!(out[65], 1);
        assert_eq!(le16(&out, 66), 2);
        assert_eq!(&out[16..19], &[0, 0, 0]);
        assert_eq!(&out[19..22], &[0xFF, 0xFF, 0xFF]);
        // 0xA0 is a bare literal (count 1, value < 0xC0), then the odd-plane pad.
        assert_eq!(&out[128..], &[0b1010_0000, 0x00]);
    }

    #[test]
    fn roundtrips() {
        let rgb: Vec<u8> = (0..45u8).map(|i| i.wrapping_mul(13)).collect();
        let encoded = mux(5, 3, PixelFormat::Rgb24, &rgb, None).unwrap();
        let (_, packet) = demux(&encoded).unwrap();
        assert_eq!(packet.data.data(), &rgb[..]);

        let indices: Vec<u8> = (0..15u8).collect();
        let mut palette = [0u32; 256];
        for (i, e) in palette.iter_mut().enumerate() {
            *e = 0xFF00_0000 | (i as u32) << 16 | (i as u32) << 8 | i as u32;
        }
        let encoded = mux(5, 3, PixelFormat::Pal8, &indices, Some(&palette)).unwrap();
        // Header palette carries the first 16 entries.
        assert_eq!(&encoded[16..19], &[0, 0, 0]);
        assert_eq!(&encoded[19..22], &[1, 1, 1]);
        let (_, packet) = demux(&encoded).unwrap();
        assert_eq!(packet.data.data(), &indices[..]);
        assert_eq!(entry(&packet.side_data[0], 200), palette[200]);

        // Gray8 decodes back as pal8 with a grey ramp (FFmpeg behaviour).
        let grey: Vec<u8> = (0..15u8).map(|i| i * 9).collect();
        let encoded = mux(5, 3, PixelFormat::Gray8, &grey, None).unwrap();
        let (stream, packet) = demux(&encoded).unwrap();
        assert_eq!(stream.codec_params.pixel_format, PixelFormat::Pal8);
        assert_eq!(packet.data.data(), &grey[..]);
        assert_eq!(entry(&packet.side_data[0], 128), 0xFF80_8080);
    }

    #[test]
    fn malformed_inputs_error_cleanly() {
        // Too short.
        assert!(demux(&[10u8; 64]).is_err());
        // Bad magic.
        let mut data = pcx_header(1, 8, 1, 0, 3, 2);
        data[0] = 11;
        assert!(demux(&data).is_err());
        // xmax < xmin.
        let mut data = pcx_header(1, 8, 1, 0, 3, 2);
        data[4..6].copy_from_slice(&5u16.to_le_bytes());
        assert!(demux(&data).is_err());
        // Unsupported plane/bpp combination (2 planes of 8bpp).
        let data = pcx_header(1, 8, 1, 0, 2, 2);
        assert!(demux(&data).is_err());
        // bytes_per_line too small for the width.
        let data = pcx_header(1, 8, 9, 0, 3, 2);
        assert!(demux(&data).is_err());
        // Missing palette trailer marker for pal8.
        let mut data = pcx_header(1, 8, 0, 0, 1, 2);
        data.extend_from_slice(&[5]);
        data.push(9);
        data.resize(data.len() + 768, 0);
        assert!(demux(&data).is_err());
        // Truncated RLE data on the second row.
        let mut data = pcx_header(1, 8, 1, 1, 3, 2);
        data.extend_from_slice(&[10, 11, 20, 21, 30, 31]);
        assert!(demux(&data).is_err());
        // Uncompressed claim with too little data.
        let mut data = pcx_header(0, 8, 1, 4, 1, 2);
        data.extend_from_slice(&[1, 2]);
        assert!(demux(&data).is_err());
    }

    #[test]
    fn probe_scores_match_ffmpeg() {
        let factory = PcxDemuxerFactory;
        let data = pcx_header(1, 8, 1, 0, 3, 2);
        let probe = ProbeData {
            filename: "image.pcx",
            buf: &data,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_EXTENSION + 1);

        let mut dirty = data.clone();
        dirty[100] = 1;
        let probe = ProbeData {
            filename: "image.pcx",
            buf: &dirty,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_EXTENSION / 4);

        let mut bad = data.clone();
        bad[0] = 0;
        let probe = ProbeData {
            filename: "image.pcx",
            buf: &bad,
        };
        assert_eq!(factory.probe(&probe), 0);
    }

    #[test]
    fn muxer_validates_header_and_options() {
        let (io, _) = MemoryIo::new(Vec::new());
        let mut io = BufferedIo::new(Box::new(io));
        let mut muxer = PcxMuxer::new();
        assert_eq!(
            muxer.write_header(&mut io, &[]).err(),
            Some(Error::StreamNotFound)
        );
        let mut params = CodecParameters::new(CodecId::Pcx, MediaType::Video);
        params.width = 70000;
        params.height = 4;
        params.pixel_format = PixelFormat::Rgb24;
        let stream = Stream::new(0, params.clone());
        assert!(muxer.write_header(&mut io, &[stream]).is_err());
        params.width = 4;
        params.pixel_format = PixelFormat::Bgra;
        let stream = Stream::new(0, params);
        assert!(muxer.write_header(&mut io, &[stream]).is_err());

        assert!(muxer.set_option("sample_aspect_ratio", "4:3").is_ok());
        assert!(muxer.set_option("sample_aspect_ratio", "banana").is_err());
        assert_eq!(
            muxer.set_option("rle", "1").err(),
            Some(Error::OptionNotFound)
        );
    }

    #[test]
    fn factory_descriptors() {
        let demux = PcxDemuxerFactory;
        assert_eq!(demux.descriptor().name, "pcx");
        assert!(demux.create().is_ok());
        let mux = PcxMuxerFactory;
        assert_eq!(mux.descriptor().name, "pcx");
        assert_eq!(mux.descriptor().video_codec, CodecId::Pcx);
        assert!(mux.create().is_ok());
    }
}
