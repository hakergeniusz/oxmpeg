//! PNM demuxer, mirroring FFmpeg's libavcodec/pnm.c header parsing and
//! the pixel production of libavcodec/pnmdec.c.
//!
//! One packet is one frame of tightly packed pixels in the stream pixel
//! format (see the crate docs). The only demuxer option is `framerate`
//! (alias `r`), default 25, mirroring the image2pipe demuxers: still
//! images carry no frame rate, so packets get `pts` in frame units at
//! that rate (time_base is its inverse).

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

/// Default frame rate, matching FFmpeg's image2pipe demuxers.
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

fn is_space(c: u8) -> bool {
    // pnm_space() in libavcodec/pnm.c
    matches!(c, b' ' | b'\n' | b'\r' | b'\t')
}

/// `atoi()` on a header token: optional sign, then leading digits.
fn atoi(token: &str) -> i64 {
    let mut value: i64 = 0;
    let mut chars = token.chars().peekable();
    let negative = match chars.peek() {
        Some('-') => {
            chars.next();
            true
        }
        Some('+') => {
            chars.next();
            false
        }
        _ => false,
    };
    let mut seen_digit = false;
    for c in chars {
        let Some(digit) = c.to_digit(10) else { break };
        seen_digit = true;
        value = value.saturating_mul(10).saturating_add(i64::from(digit));
    }
    if !seen_digit {
        0
    } else if negative {
        -value
    } else {
        value
    }
}

/// Byte reader with the one-byte pushback the ASCII sample reader needs
/// (the byte that terminates a number belongs to whatever comes next).
struct Reader<'a> {
    io: &'a mut BufferedIo,
    pushback: Option<u8>,
}

impl Reader<'_> {
    fn byte(&mut self) -> Result<Option<u8>> {
        if let Some(b) = self.pushback.take() {
            return Ok(Some(b));
        }
        match self.io.read_u8() {
            Ok(b) => Ok(Some(b)),
            Err(Error::Eof) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn unread(&mut self, b: u8) {
        debug_assert!(self.pushback.is_none());
        self.pushback = Some(b);
    }

    /// `pnm_get()` from libavcodec/pnm.c: skip whitespace and `#` comments,
    /// then read one whitespace-delimited token, consuming its single
    /// terminating delimiter byte.
    fn token(&mut self) -> Result<Option<String>> {
        let mut first = None;
        while let Some(c) = self.byte()? {
            if c == b'#' {
                let mut ended = false;
                while let Some(c2) = self.byte()? {
                    if c2 == b'\n' {
                        ended = true;
                        break;
                    }
                }
                if !ended {
                    return Ok(None);
                }
            } else if !is_space(c) {
                first = Some(c);
                break;
            }
        }
        let Some(mut c) = first else {
            return Ok(None);
        };
        let mut token = String::new();
        loop {
            if token.len() < 128 {
                token.push(c as char);
            }
            match self.byte()? {
                None => break,
                Some(next) if is_space(next) => break,
                Some(next) => c = next,
            }
        }
        Ok(Some(token))
    }

    /// The next ASCII sample value (P2/P3 raster): skip non-digits, then
    /// read a run of digits, as the `s->type < 4` branch of
    /// `pnm_decode_frame` does. The terminating byte is pushed back so a
    /// following image header stays intact.
    fn ascii_value(&mut self) -> Result<Option<u32>> {
        while let Some(c) = self.byte()? {
            if c.is_ascii_digit() {
                let mut value = u32::from(c - b'0');
                loop {
                    match self.byte()? {
                        None => break,
                        Some(next) if next.is_ascii_digit() => {
                            value = value
                                .saturating_mul(10)
                                .saturating_add(u32::from(next - b'0'));
                        }
                        Some(next) => {
                            self.unread(next);
                            break;
                        }
                    }
                }
                return Ok(Some(value));
            }
        }
        Ok(None)
    }

    /// One P1 bit: skip non-digit bytes, take the next digit `& 1`.
    fn ascii_bit(&mut self) -> Result<Option<u32>> {
        while let Some(c) = self.byte()? {
            if c.is_ascii_digit() {
                return Ok(Some(u32::from(c & 1)));
            }
        }
        Ok(None)
    }

    fn exact(&mut self, len: usize) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(len);
        if let Some(b) = self.pushback.take() {
            out.push(b);
        }
        if out.len() < len {
            let rest = self.io.read_bytes(len - out.len()).map_err(|e| match e {
                Error::Eof => Error::InvalidData,
                other => other,
            })?;
            out.extend_from_slice(&rest);
        }
        Ok(out)
    }
}

/// One parsed PNM image header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageInfo {
    /// Magic digit: `1`..=`7`.
    pub kind: u8,
    pub width: u32,
    pub height: u32,
    /// Sample maximum (1 for PBM, 255 after the P2/P3/P5/P6 fallback).
    pub maxval: u32,
    /// Samples per pixel (the PAM depth for P7).
    pub depth: u32,
    pub pixel_format: PixelFormat,
    pub codec_id: CodecId,
    /// PAM TUPLTYPE string, `None` for non-PAM images.
    pub tuple_type: Option<String>,
}

impl ImageInfo {
    /// Samples per pixel for this image flavour.
    pub fn components(&self) -> u32 {
        match self.kind {
            b'1' | b'4' | b'2' | b'5' => 1,
            b'3' | b'6' => 3,
            _ => self.depth,
        }
    }

    fn is_ascii(&self) -> bool {
        matches!(self.kind, b'1' | b'2' | b'3')
    }

    /// PAM BLACKANDWHITE raster: one byte per pixel in the file.
    fn is_pam_mono(&self) -> bool {
        self.kind == b'7' && self.depth == 1 && self.maxval == 1
    }
}

fn checked_count(width: u32, height: u32, components: u32) -> Result<usize> {
    let count = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|n| n.checked_mul(u64::from(components)))
        .ok_or(Error::InvalidData)?;
    usize::try_from(count).map_err(|_| Error::InvalidData)
}

/// Scale formulas from pnmdec.c. The ASCII path divides exactly.
fn scale_ascii(value: u32, maxval: u32, bits: u32) -> u32 {
    let full = (1u64 << bits) - 1;
    ((full * u64::from(value) + u64::from(maxval) / 2) / u64::from(maxval)) as u32
}

/// Binary upgrade path, maxval < 255 to 8 bit.
fn scale_binary8(value: u8, maxval: u32) -> u8 {
    let f = (255 * 128 + maxval / 2) / maxval;
    ((u32::from(value) * f + 64) >> 7) as u8
}

/// Binary upgrade path, maxval < 65535 to 16 bit.
fn scale_binary16(value: u16, maxval: u32) -> u16 {
    let f = (65535 * 32768 + maxval / 2) / maxval;
    ((u64::from(value) * u64::from(f) + 16384) >> 15) as u16
}

fn parse_header(reader: &mut Reader<'_>) -> Result<Option<ImageInfo>> {
    let Some(token) = reader.token()? else {
        return Ok(None);
    };
    let bytes = token.as_bytes();
    if bytes.len() != 2 || bytes[0] != b'P' || !(b'1'..=b'7').contains(&bytes[1]) {
        return Err(Error::InvalidData);
    }
    let kind = bytes[1];

    if kind == b'7' {
        return parse_pam_header(reader).map(Some);
    }

    let width_token = reader.token()?.ok_or(Error::InvalidData)?;
    let height_token = reader.token()?.ok_or(Error::InvalidData)?;
    let width = atoi(&width_token);
    let height = atoi(&height_token);
    if width <= 0 || height <= 0 {
        return Err(Error::InvalidData);
    }
    let (width, height) = (
        u32::try_from(width).map_err(|_| Error::InvalidData)?,
        u32::try_from(height).map_err(|_| Error::InvalidData)?,
    );
    oxmpeg_limits::check_dimensions(width as usize, height as usize)
        .map_err(|_| Error::InvalidData)?;
    let _ = checked_count(width, height, 3)?;

    let (maxval, pixel_format, codec_id) = if kind == b'1' || kind == b'4' {
        // ff_pnm_decode_header(): PBM is monowhite with maxval 1.
        (1, PixelFormat::MonoWhite, CodecId::Pbm)
    } else {
        let maxval_token = reader.token()?.ok_or(Error::InvalidData)?;
        let mut maxval = atoi(&maxval_token);
        if maxval <= 0 || maxval > 0xFFFF {
            // ff_pnm_decode_header() logs the bad maxval and uses 255.
            maxval = 255;
        }
        let maxval = maxval as u32;
        let (pixel_format, codec_id) = match kind {
            b'2' | b'5' => (
                if maxval < 256 {
                    PixelFormat::Gray8
                } else {
                    PixelFormat::Gray16le
                },
                CodecId::Pgm,
            ),
            _ => (
                if maxval < 256 {
                    PixelFormat::Rgb24
                } else {
                    PixelFormat::Rgb48le
                },
                CodecId::Ppm,
            ),
        };
        (maxval, pixel_format, codec_id)
    };

    Ok(Some(ImageInfo {
        kind,
        width,
        height,
        maxval,
        depth: match kind {
            b'3' | b'6' => 3,
            _ => 1,
        },
        pixel_format,
        codec_id,
        tuple_type: None,
    }))
}

fn parse_pam_header(reader: &mut Reader<'_>) -> Result<ImageInfo> {
    let (mut width, mut height, mut depth, mut maxval) = (-1i64, -1i64, -1i64, -1i64);
    let mut tuple_type: Option<String> = None;
    loop {
        let token = reader.token()?.ok_or(Error::InvalidData)?;
        match token.as_str() {
            "WIDTH" => {
                let v = reader.token()?.ok_or(Error::InvalidData)?;
                width = atoi(&v);
            }
            "HEIGHT" => {
                let v = reader.token()?.ok_or(Error::InvalidData)?;
                height = atoi(&v);
            }
            "DEPTH" => {
                let v = reader.token()?.ok_or(Error::InvalidData)?;
                depth = atoi(&v);
            }
            "MAXVAL" => {
                let v = reader.token()?.ok_or(Error::InvalidData)?;
                maxval = atoi(&v);
            }
            // libavcodec used to write the misspelling; pnm.c accepts both.
            "TUPLTYPE" | "TUPLETYPE" => {
                tuple_type = Some(reader.token()?.ok_or(Error::InvalidData)?);
            }
            "ENDHDR" => break,
            _ => return Err(Error::InvalidData),
        }
    }
    let tuple_type = tuple_type.filter(|t| !t.is_empty());
    if width <= 0
        || height <= 0
        || maxval <= 0
        || maxval > 0xFFFF
        || !(1..=4).contains(&depth)
        || tuple_type.is_none()
    {
        return Err(Error::InvalidData);
    }
    let (width, height) = (
        u32::try_from(width).map_err(|_| Error::InvalidData)?,
        u32::try_from(height).map_err(|_| Error::InvalidData)?,
    );
    oxmpeg_limits::check_dimensions(width as usize, height as usize)
        .map_err(|_| Error::InvalidData)?;
    let _ = checked_count(width, height, 4)?;
    let maxval = maxval as u32;
    let depth = depth as u32;
    let pixel_format = match (depth, maxval) {
        (1, 1) => PixelFormat::MonoBlack,
        (1, 0..=255) => PixelFormat::Gray8,
        (1, _) => PixelFormat::Gray16le,
        (2, 0..=255) => PixelFormat::Ya8,
        (2, _) => PixelFormat::Ya16le,
        (3, 0..=255) => PixelFormat::Rgb24,
        (3, _) => PixelFormat::Rgb48le,
        (_, 0..=255) => PixelFormat::Rgba,
        _ => PixelFormat::Rgba64le,
    };
    Ok(ImageInfo {
        kind: b'7',
        width,
        height,
        maxval,
        depth,
        pixel_format,
        codec_id: CodecId::Pam,
        tuple_type,
    })
}

fn read_raster(reader: &mut Reader<'_>, info: &ImageInfo) -> Result<Vec<u8>> {
    let components = info.components();
    if info.kind == b'1' {
        let row_bytes = (info.width as usize).div_ceil(8);
        let mut out = vec![0u8; row_bytes * info.height as usize];
        for row in out.chunks_mut(row_bytes) {
            for x in 0..info.width as usize {
                let bit = reader.ascii_bit()?.ok_or(Error::InvalidData)?;
                if bit == 1 {
                    row[x / 8] |= 1 << (7 - (x % 8));
                }
            }
        }
        return Ok(out);
    }
    if info.is_pam_mono() {
        // One raster byte per pixel, bit = byte & 1 (no digit skipping in
        // the type-7 branch of pnm_decode_frame).
        let count = checked_count(info.width, info.height, 1)?;
        let raw = reader.exact(count)?;
        let row_bytes = (info.width as usize).div_ceil(8);
        let mut out = vec![0u8; row_bytes * info.height as usize];
        for (index, &sample) in raw.iter().enumerate() {
            if sample & 1 == 1 {
                let row = index / info.width as usize;
                let x = index % info.width as usize;
                out[row * row_bytes + x / 8] |= 1 << (7 - (x % 8));
            }
        }
        return Ok(out);
    }
    if info.is_ascii() {
        let count = checked_count(info.width, info.height, components)?;
        let bits = if info.maxval < 256 { 8 } else { 16 };
        let mut out = Vec::with_capacity(count * (bits as usize / 8));
        for _ in 0..count {
            let value = reader.ascii_value()?.ok_or(Error::InvalidData)?;
            if value > info.maxval {
                return Err(Error::InvalidData);
            }
            let scaled = scale_ascii(value, info.maxval, bits);
            if bits == 8 {
                out.push(scaled as u8);
            } else {
                out.extend_from_slice(&(scaled as u16).to_le_bytes());
            }
        }
        return Ok(out);
    }
    if info.kind == b'4' {
        let row_bytes = (info.width as usize).div_ceil(8);
        let total = row_bytes
            .checked_mul(info.height as usize)
            .ok_or(Error::InvalidData)?;
        return reader.exact(total);
    }

    // Binary P5/P6 and PAM with depth > 1 (or maxval > 1).
    let count = checked_count(info.width, info.height, components)?;
    if info.maxval < 256 {
        let raw = reader.exact(count)?;
        let scale = matches!(info.pixel_format, PixelFormat::Gray8 | PixelFormat::Rgb24)
            && info.maxval < 255;
        if scale {
            Ok(raw.iter().map(|&b| scale_binary8(b, info.maxval)).collect())
        } else {
            Ok(raw)
        }
    } else {
        let total = count.checked_mul(2).ok_or(Error::InvalidData)?;
        let raw = reader.exact(total)?;
        let scale = matches!(
            info.pixel_format,
            PixelFormat::Gray16le
                | PixelFormat::Rgb48le
                | PixelFormat::Ya16le
                | PixelFormat::Rgba64le
        ) && info.maxval < 65535;
        let mut out = Vec::with_capacity(total);
        for chunk in raw.chunks_exact(2) {
            let value = u16::from_be_bytes([chunk[0], chunk[1]]);
            let value = if scale {
                scale_binary16(value, info.maxval)
            } else {
                value
            };
            out.extend_from_slice(&value.to_le_bytes());
        }
        Ok(out)
    }
}

/// PNM demuxer state.
pub struct PnmDemuxer {
    framerate: Rational,
    pending_info: Option<ImageInfo>,
    pushback: Option<u8>,
    tuple_type: Option<String>,
    header_read: bool,
    next_pts: i64,
}

impl PnmDemuxer {
    pub fn new() -> Self {
        Self {
            framerate: DEFAULT_FRAMERATE,
            pending_info: None,
            pushback: None,
            tuple_type: None,
            header_read: false,
            next_pts: 0,
        }
    }

    /// PAM TUPLTYPE of the first image, when it is a PAM file.
    pub fn tuple_type(&self) -> Option<&str> {
        self.tuple_type.as_deref()
    }

    /// Info of the image whose raster the next packet will carry, when the
    /// header has been read and that packet has not.
    pub fn pending_info(&self) -> Option<&ImageInfo> {
        self.pending_info.as_ref()
    }

    fn reader<'a>(&mut self, io: &'a mut BufferedIo) -> Reader<'a> {
        Reader {
            io,
            pushback: self.pushback.take(),
        }
    }

    fn finish_reader(&mut self, reader: Reader<'_>) {
        self.pushback = reader.pushback;
    }
}

impl Default for PnmDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Demuxer for PnmDemuxer {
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
        let info = {
            let mut reader = self.reader(io);
            let info = parse_header(&mut reader)?;
            self.finish_reader(reader);
            info
        };
        let info = info.ok_or(Error::InvalidData)?;
        self.tuple_type = info.tuple_type.clone();

        let mut params = CodecParameters::new(info.codec_id, MediaType::Video);
        params.width = info.width;
        params.height = info.height;
        params.pixel_format = info.pixel_format;
        // avctx->bits_per_raw_sample = av_log2(maxval) + 1 (pnmdec.c).
        params.bits_per_raw_sample = 32 - info.maxval.leading_zeros();
        params.bits_per_coded_sample = params.bits_per_raw_sample;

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
        let data = {
            let mut reader = self.reader(io);
            let info = match self.pending_info.take() {
                Some(info) => Some(info),
                None => parse_header(&mut reader)?,
            };
            let Some(info) = info else {
                self.finish_reader(reader);
                return Err(Error::Eof);
            };
            let data = read_raster(&mut reader, &info)?;
            self.finish_reader(reader);
            data
        };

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
            self.pushback = None;
            self.pending_info = None;
            self.next_pts = 0;
            return Ok(());
        }
        if timestamp < 0 {
            return Err(Error::InvalidArgument);
        }
        io.seek(0)?;
        self.pushback = None;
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

/// DemuxerFactory registration for `pnm`.
pub struct PnmDemuxerFactory;

impl DemuxerFactory for PnmDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "pnm",
            long_name: "PNM (Portable AnyMap) image",
            extensions: "pnm,ppm,pgm,pbm,pam",
            mime_types: "",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        if buf.len() >= 3 && buf[0] == b'P' && (b'1'..=b'7').contains(&buf[1]) && is_space(buf[2]) {
            return PROBE_SCORE_MAX;
        }
        if buf.len() >= 2 && buf[0] == b'P' && (b'1'..=b'7').contains(&buf[1]) {
            return PROBE_SCORE_EXTENSION;
        }
        0
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(PnmDemuxer::new()))
    }
}

inventory::submit!(&PnmDemuxerFactory as &dyn DemuxerFactory);
