//! BMP demuxer, mirroring FFmpeg's libavcodec/bmp.c (`bmp_decode_frame`)
//! for uncompressed images. One packet is one tightly packed, top-down
//! frame in the stream pixel format (see the crate docs). The only
//! demuxer option is `framerate` (alias `r`), default 25, mirroring
//! the bmp_pipe demuxer: still images carry no frame rate.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_EXTENSION,
    PROBE_SCORE_MAX, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

/// Default frame rate, matching FFmpeg's image pipe demuxers.
pub const DEFAULT_FRAMERATE: Rational = Rational::new(25, 1);

/// Parse a frame rate: an integer (`25`), a fraction (`30000/1001`) or a
/// decimal (`29.97`), like FFmpeg's `av_parse_video_rate()`.
pub fn parse_framerate(value: &str) -> Option<Rational> {
    let value = value.trim();
    let rate = if let Some((num, den)) = value.split_once('/') {
        Rational::new(num.trim().parse().ok()?, den.trim().parse().ok()?)
    } else if let Some((int, frac)) = value.split_once('.') {
        if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let den = 10i32.checked_pow(frac.len() as u32)?;
        let num = int
            .parse::<i32>()
            .ok()?
            .checked_mul(den)?
            .checked_add(frac.parse::<i32>().ok()?)?;
        Rational::new(num, den)
    } else {
        Rational::new(value.parse().ok()?, 1)
    };
    if rate.num <= 0 || rate.den <= 0 {
        return None;
    }
    let mut rate = rate;
    rate.reduce(i32::MAX as i64);
    Some(rate)
}

const COMPRESSION_RGB: u32 = 0;
const COMPRESSION_BITFIELDS: u32 = 3;

fn le16(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

fn le32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

struct Reader<'a> {
    io: &'a mut BufferedIo,
}

impl Reader<'_> {
    /// Read up to `len` bytes, returning short reads at EOF (for clean
    /// end-of-stream detection before a header).
    fn counted(&mut self, len: usize) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            match self.io.read_u8() {
                Ok(b) => out.push(b),
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    fn exact(&mut self, len: usize) -> Result<Vec<u8>> {
        self.io.read_bytes(len).map_err(|e| match e {
            Error::Eof => Error::InvalidData,
            other => other,
        })
    }
}

/// One parsed BMP header plus everything needed to read its raster.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageInfo {
    pub width: u32,
    pub height: u32,
    pub bit_count: u32,
    pub pixel_format: PixelFormat,
    /// 256-entry `0xAARRGGBB` palette for pal8 images, empty otherwise.
    pub extradata: Vec<u8>,
    top_down: bool,
    row_file_size: usize,
}

fn parse_header(reader: &mut Reader<'_>) -> Result<Option<ImageInfo>> {
    let file_header = reader.counted(14)?;
    if file_header.is_empty() {
        return Ok(None);
    }
    if file_header.len() < 14 || &file_header[0..2] != b"BM" {
        return Err(Error::InvalidData);
    }
    let bits_offset = le32(&file_header, 10) as usize;

    let size_bytes = reader.exact(4)?;
    let ihsize = le32(&size_bytes, 0) as usize;
    // bmp.c accepts the OS/2 v1 (12) and Windows/OS2 v2+ (40/56/64/108/124)
    // information headers and reports the rest as unsupported.
    if !matches!(ihsize, 12 | 40 | 56 | 64 | 108 | 124) {
        return Err(Error::InvalidData);
    }
    // Keep biSize at info[0..4] so the field offsets below match the
    // BITMAPINFOHEADER layout.
    let mut info = size_bytes;
    if ihsize > 4 {
        info.extend_from_slice(&reader.exact(ihsize - 4)?);
    }

    let (width, height, top_down, bit_count, compression) = if ihsize == 12 {
        let width = i32::from(le16(&info, 4));
        let height = i32::from(le16(&info, 6));
        if le16(&info, 8) != 1 {
            return Err(Error::InvalidData);
        }
        (
            width,
            height,
            false,
            u32::from(le16(&info, 10)),
            COMPRESSION_RGB,
        )
    } else {
        let width = le32(&info, 4) as i32;
        let height = le32(&info, 8) as i32;
        if le16(&info, 12) != 1 {
            return Err(Error::InvalidData);
        }
        (
            width,
            height,
            height < 0,
            u32::from(le16(&info, 14)),
            le32(&info, 16),
        )
    };
    if width <= 0 || height == 0 {
        return Err(Error::InvalidData);
    }
    if compression != COMPRESSION_RGB && compression != COMPRESSION_BITFIELDS {
        // BI_RLE4/BI_RLE8 and friends are unsupported (see crate docs).
        return Err(Error::InvalidData);
    }
    let height_abs = height.unsigned_abs();
    let width = width as u32;
    oxmpeg_limits::check_dimensions(width as usize, height_abs as usize)
        .map_err(|_| Error::InvalidData)?;

    let header_end = 14usize.checked_add(ihsize).ok_or(Error::InvalidData)?;
    let region_len = bits_offset
        .checked_sub(header_end)
        .ok_or(Error::InvalidData)?;
    if region_len > 16 * 1024 * 1024 {
        return Err(Error::InvalidData);
    }
    let region = reader.exact(region_len)?;

    // Bitfield masks: inside V3+ headers at offset 40, after a 40-byte
    // header they sit at the start of the region before the pixel data.
    let mut masks = [0u32; 3];
    let mut masks_in_region = 0usize;
    if compression == COMPRESSION_BITFIELDS {
        if ihsize > 40 {
            if info.len() < 52 {
                return Err(Error::InvalidData);
            }
            masks = [le32(&info, 40), le32(&info, 44), le32(&info, 48)];
        } else {
            if region.len() < 12 {
                return Err(Error::InvalidData);
            }
            masks = [le32(&region, 0), le32(&region, 4), le32(&region, 8)];
            masks_in_region = 12;
        }
    }

    let palette_region = region.get(masks_in_region..).ok_or(Error::InvalidData)?;
    let has_palette = !palette_region.is_empty();
    let mut extradata = Vec::new();
    if bit_count <= 8 {
        let colors_default = 1u32 << bit_count;
        let colors = if ihsize >= 40 {
            let used = le32(&info, 32);
            if used > 0 && used <= colors_default {
                used
            } else {
                colors_default
            }
        } else {
            colors_default.min((palette_region.len() / 3) as u32)
        };
        if has_palette && colors > 0 {
            let entry_size = if palette_region.len() >= colors as usize * 4 {
                4
            } else if palette_region.len() >= colors as usize * 3 {
                3
            } else {
                return Err(Error::InvalidData);
            };
            extradata = vec![0u8; 1024];
            for i in 0..colors as usize {
                let base = i * entry_size;
                let value = if entry_size == 4 {
                    le32(palette_region, base)
                } else {
                    u32::from(palette_region[base])
                        | (u32::from(palette_region[base + 1]) << 8)
                        | (u32::from(palette_region[base + 2]) << 16)
                };
                // bmp.c forces the palette alpha byte to 0xFF.
                extradata[i * 4..i * 4 + 4].copy_from_slice(&(value | 0xFF00_0000).to_le_bytes());
            }
        }
    }

    let pixel_format = match bit_count {
        32 => {
            if compression == COMPRESSION_BITFIELDS {
                match masks {
                    [0xFF00_0000, 0x00FF_0000, 0x0000_FF00] => PixelFormat::Abgr,
                    [0x00FF_0000, 0x0000_FF00, 0x0000_00FF] => PixelFormat::Bgra,
                    [0x0000_FF00, 0x00FF_0000, 0xFF00_0000] => PixelFormat::Argb,
                    [0x0000_00FF, 0x0000_FF00, 0x00FF_0000] => PixelFormat::Rgba,
                    _ => return Err(Error::InvalidData),
                }
            } else {
                // bmp.c relabels the all-zero-alpha case bgr0; the pixel
                // bytes are the same, and this format reports bgra.
                PixelFormat::Bgra
            }
        }
        24 => PixelFormat::Bgr24,
        16 => {
            if compression == COMPRESSION_BITFIELDS {
                match masks {
                    [0xF800, 0x07E0, 0x001F] => PixelFormat::Rgb565le,
                    [0x7C00, 0x03E0, 0x001F] => PixelFormat::Rgb555le,
                    [0x0F00, 0x00F0, 0x000F] => PixelFormat::Rgb444le,
                    _ => return Err(Error::InvalidData),
                }
            } else {
                PixelFormat::Rgb555le
            }
        }
        8 => {
            if has_palette {
                PixelFormat::Pal8
            } else {
                PixelFormat::Gray8
            }
        }
        1 | 4 => {
            if !has_palette {
                return Err(Error::InvalidData);
            }
            PixelFormat::Pal8
        }
        _ => return Err(Error::InvalidData),
    };
    if pixel_format == PixelFormat::Gray8 {
        extradata.clear();
    }

    let row_file_size = (u64::from(width) * u64::from(bit_count)).div_ceil(32) * 4;
    let row_file_size = usize::try_from(row_file_size).map_err(|_| Error::InvalidData)?;

    Ok(Some(ImageInfo {
        width,
        height: height_abs,
        bit_count,
        pixel_format,
        extradata,
        top_down,
        row_file_size,
    }))
}

fn read_raster(reader: &mut Reader<'_>, info: &ImageInfo) -> Result<Vec<u8>> {
    let total = info
        .row_file_size
        .checked_mul(info.height as usize)
        .ok_or(Error::InvalidData)?;
    let raw = reader.exact(total)?;
    let width = info.width as usize;
    let height = info.height as usize;
    let mut out = Vec::with_capacity(match info.bit_count {
        1 | 4 | 8 => width * height,
        16 => width * height * 2,
        24 => width * height * 3,
        _ => width * height * 4,
    });
    for out_row in 0..height {
        let src_row = if info.top_down {
            out_row
        } else {
            height - 1 - out_row
        };
        let src = &raw[src_row * info.row_file_size..(src_row + 1) * info.row_file_size];
        match info.bit_count {
            1 => {
                for x in 0..width {
                    out.push((src[x / 8] >> (7 - (x % 8))) & 1);
                }
            }
            4 => {
                for x in 0..width {
                    let byte = src[x / 2];
                    out.push(if x % 2 == 0 { byte >> 4 } else { byte & 0xF });
                }
            }
            16 => out.extend_from_slice(&src[..width * 2]),
            24 => out.extend_from_slice(&src[..width * 3]),
            32 => out.extend_from_slice(&src[..width * 4]),
            _ => out.extend_from_slice(&src[..width]),
        }
    }
    Ok(out)
}

/// BMP demuxer state.
pub struct BmpDemuxer {
    framerate: Rational,
    pending_info: Option<ImageInfo>,
    header_read: bool,
    next_pts: i64,
}

impl BmpDemuxer {
    pub fn new() -> Self {
        Self {
            framerate: DEFAULT_FRAMERATE,
            pending_info: None,
            header_read: false,
            next_pts: 0,
        }
    }

    /// Info of the image whose raster the next packet will carry, when the
    /// header has been read and that packet has not.
    pub fn pending_info(&self) -> Option<&ImageInfo> {
        self.pending_info.as_ref()
    }
}

impl Default for BmpDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Demuxer for BmpDemuxer {
    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "framerate" | "r" => {
                self.framerate = parse_framerate(value).ok_or(Error::InvalidArgument)?;
            }
            _ => return Err(Error::InvalidArgument),
        }
        Ok(())
    }

    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        if self.header_read {
            return Err(Error::InvalidData);
        }
        let mut reader = Reader { io };
        let info = parse_header(&mut reader)?.ok_or(Error::InvalidData)?;

        let mut params = CodecParameters::new(CodecId::Bmp, MediaType::Video);
        params.width = info.width;
        params.height = info.height;
        params.pixel_format = info.pixel_format;
        params.bits_per_coded_sample = info.bit_count;
        params.bits_per_raw_sample = info.bit_count;
        params.extradata = info.extradata.clone();

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(self.framerate.den, self.framerate.num);

        self.pending_info = Some(info);
        self.header_read = true;

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        let pos = io.tell().unwrap_or(0) as i64;
        let mut reader = Reader { io };
        let info = match self.pending_info.take() {
            Some(info) => Some(info),
            None => parse_header(&mut reader)?,
        };
        let Some(info) = info else {
            return Err(Error::Eof);
        };
        let data = read_raster(&mut reader, &info)?;

        let mut pkt = Packet::from_slice(&data);
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = 1;
        pkt.stream_index = 0;
        pkt.pos = pos;
        pkt.flags = PacketFlags::KEY;
        self.next_pts += 1;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        _stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        if flags.contains(SeekFlags::BYTE) {
            io.seek(timestamp.max(0) as u64)?;
            self.pending_info = None;
            self.next_pts = 0;
            return Ok(());
        }
        if timestamp < 0 {
            return Err(Error::InvalidArgument);
        }
        io.seek(0)?;
        self.pending_info = None;
        self.next_pts = 0;
        while self.next_pts < timestamp {
            match self.read_packet(io) {
                Ok(_) => {}
                Err(Error::Eof) => return Err(Error::InvalidArgument),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn supports_byte_seek(&self) -> bool {
        true
    }
}

/// DemuxerFactory registration for `bmp`.
pub struct BmpDemuxerFactory;

impl DemuxerFactory for BmpDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "bmp",
            long_name: "BMP (Windows and OS/2 bitmap)",
            extensions: "bmp",
            mime_types: "image/bmp",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        if buf.len() >= 18 && &buf[0..2] == b"BM" {
            let ihsize = u32::from_le_bytes([buf[14], buf[15], buf[16], buf[17]]);
            if matches!(ihsize, 12 | 40 | 56 | 64 | 108 | 124) {
                return PROBE_SCORE_MAX;
            }
        }
        if buf.len() >= 2
            && &buf[0..2] == b"BM"
            && data.filename.to_ascii_lowercase().ends_with(".bmp")
        {
            return PROBE_SCORE_EXTENSION;
        }
        0
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(BmpDemuxer::new()))
    }
}

inventory::submit!(&BmpDemuxerFactory as &dyn DemuxerFactory);
