#![forbid(unsafe_code)]
//! 3GPP TS 26.245 timed-text (`mov_text` / `tx3g`) subtitle codec.
//!
//! The decoder is translated from FFmpeg's `libavcodec/movtextdec.c` and the
//! encoder from `libavcodec/movtextenc.c`. A tx3g sample is
//! `uint16 text_length`, the UTF-8 text, then a sequence of boxes (`styl`,
//! `hlit`, `hclr`, `twrp`); the MP4 sample entry carries a configuration blob
//! with the default style and the `ftab` font table (`ISO/IEC 14496-12`
//! timed-text sample entry, `ISO/IEC 14496-30`).
//!
//! # Carrier frames
//!
//! `oxmpeg_core::Frame` has no subtitle variant, so the inventory-registered
//! `Decoder`/`Encoder` facade carries one cue per zero-sized video frame,
//! following the convention of the `oxmpeg-subtitle-oxideav` adapters: plane
//! 0 holds the cue text as UTF-8, `pts`/`duration` are in microseconds, and
//! the frame metadata records the subtitle kind. The semantically correct
//! API is also exposed through [`oxmpeg_codec::subtitle`]'s
//! `SubtitleDecoder`/`SubtitleEncoder` traits.
//!
//! # Plain-text output
//!
//! Decoding produces plain cue text: `\\r` is dropped, `\\n` is kept as a line
//! break and every other byte is copied verbatim (FFmpeg's `text_to_ass()`
//! does the same before it wraps the text in ASS override tags). Style boxes
//! are validated structurally but their style spans are not rendered as ASS
//! tags, because oxmpeg's subtitle pipeline is plain text.
//!
//! Encoding writes the text with its byte length, plus a `styl` box for
//! `<b>`, `<i>`, `<u>` and `<font color="...">` markup spans that differ from
//! the default style, like `movtextenc.c`.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::{DecoderFactory, EncoderFactory};
use oxmpeg_codec::subtitle::{Subtitle, SubtitleDecoder, SubtitleEncoder, SubtitleRect};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;

/// tx3g face-style flag bits (`STYLE_FLAG_*` in movtextdec.c/movtextenc.c).
const STYLE_FLAG_BOLD: u8 = 1 << 0;
const STYLE_FLAG_ITALIC: u8 = 1 << 1;
const STYLE_FLAG_UNDERLINE: u8 = 1 << 2;

/// One `styl` record is 12 bytes (`STYLE_RECORD_SIZE` in movtextenc.c).
const STYLE_RECORD_SIZE: usize = 12;
/// `styl` box overhead: 8-byte header + 2-byte entry count.
const STYL_BOX_ADD: usize = 10;

/// FFmpeg's `DEFAULT_STYLE_*` defaults for a sample entry without a config.
const DEFAULT_STYLE_FONT_ID: u16 = 0x01;
/// Font size of FFmpeg's default ASS header (`ASS_DEFAULT_FONT_SIZE`), which
/// is what movtextenc.c sees when it encodes a text subtitle: its own
/// `DEFAULT_STYLE_FONTSIZE` (0x12) only applies without a subtitle header.
const DEFAULT_STYLE_FONTSIZE: u8 = 16;
const DEFAULT_STYLE_COLOR: u32 = 0xFFFF_FFFF;
const DEFAULT_STYLE_FLAG: u8 = 0x00;

/// FFmpeg's default font (`ASS_DEFAULT_FONT`).
const DEFAULT_FONT: &str = "Arial";

const CARRIER_KIND_KEY: &str = "oxmpeg.subtitle.kind";

/// `TEXT_SUB`; the sample text is kept verbatim and only styled spans are
/// described out of band, but the style spans are not reconstructed on
/// decode, so the codec is not marked lossless.
const TEXT_SUB: CodecProperties = CodecProperties::TEXT_SUB;

fn us_time_base() -> Rational {
    Rational::new(1, 1_000_000)
}

/// Input timestamp base for packets fed to the decoder. `CodecParameters`
/// normally leaves this unset (0/1); an unset base keeps the historical
/// contract that packet timestamps are already microseconds.
fn input_time_base(params: &CodecParameters) -> Rational {
    let tb = params.time_base;
    if tb.num > 0 && tb.den > 0 && tb != Rational::new(1, 1) {
        tb
    } else {
        us_time_base()
    }
}

fn to_us(value: i64, tb: Rational) -> i64 {
    rescale_q(value, tb, us_time_base())
}

fn be16(data: &[u8]) -> u16 {
    u16::from_be_bytes([data[0], data[1]])
}

fn be32(data: &[u8]) -> u32 {
    u32::from_be_bytes([data[0], data[1], data[2], data[3]])
}

// ---------------------------------------------------------------------------
// Sample-entry configuration (extradata)
// ---------------------------------------------------------------------------

/// The tx3g default style record (`StyleBox` in movtextdec.c).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Style {
    font_id: u16,
    flags: u8,
    fontsize: u8,
    /// RGBA, the byte order of the tx3g style record.
    color: u32,
}

impl Style {
    const fn defaults() -> Self {
        Self {
            font_id: DEFAULT_STYLE_FONT_ID,
            flags: DEFAULT_STYLE_FLAG,
            fontsize: DEFAULT_STYLE_FONTSIZE,
            color: DEFAULT_STYLE_COLOR,
        }
    }
}

/// Parsed sample-entry configuration (`mov_text_tx3g()` in movtextdec.c).
#[derive(Debug, Clone)]
#[allow(dead_code)] // parsed for mov_text_init() parity; plain-text output renders no styles
struct Tx3gHeader {
    style: Style,
    /// ASS numpad alignment (1..9) derived from the tx3g justification.
    alignment: u8,
    /// Background RGBA.
    background: u32,
    font: String,
}

impl Default for Tx3gHeader {
    fn default() -> Self {
        Self {
            style: Style::defaults(),
            alignment: 2, // bottom center
            background: 0x0000_00FF,
            font: DEFAULT_FONT.to_string(),
        }
    }
}

/// Parse the tx3g configuration blob (30 fixed bytes, then the `ftab` box).
///
/// Returns `None` when the layout does not match, like `mov_text_tx3g()`
/// returning -1 (the caller then keeps FFmpeg's default ASS header).
fn parse_tx3g_config(data: &[u8]) -> Option<(Tx3gHeader, Vec<(u16, String)>)> {
    // BOX_SIZE_INITIAL in movtextdec.c: the fixed fields plus the ftab count.
    if data.len() < 40 {
        return None;
    }
    let h_align = data[4] as i8;
    let v_align = data[5] as i8;
    let alignment = match (h_align, v_align) {
        (0, 0) => 7,   // top left
        (0, 1) => 4,   // middle left
        (0, -1) => 1,  // bottom left
        (1, 0) => 8,   // top center
        (1, 1) => 5,   // middle center
        (1, -1) => 2,  // bottom center
        (-1, 0) => 9,  // top right
        (-1, 1) => 6,  // middle right
        (-1, -1) => 3, // bottom right
        _ => 2,
    };
    let background = be32(&data[6..10]);
    let style = Style {
        font_id: be16(&data[22..24]),
        flags: data[24],
        fontsize: data[25],
        color: be32(&data[26..30]),
    };

    let ftab_size = be32(&data[30..34]) as usize;
    if ftab_size < 10 || 30 + ftab_size > data.len() || &data[34..38] != b"ftab" {
        return None;
    }
    let count = be16(&data[38..40]) as usize;
    let mut remaining = data.len() - 40;
    remaining = remaining.checked_sub(3 * count)?;
    let ftab_end = 30 + ftab_size;
    let mut fonts = Vec::with_capacity(count);
    let mut pos = 40usize;
    for _ in 0..count {
        if pos + 3 > ftab_end {
            return None;
        }
        let font_id = be16(&data[pos..pos + 2]);
        let name_len = data[pos + 2] as usize;
        pos += 3;
        remaining = remaining.checked_sub(name_len)?;
        if pos + name_len > ftab_end {
            return None;
        }
        fonts.push((
            font_id,
            String::from_utf8_lossy(&data[pos..pos + name_len]).into_owned(),
        ));
        pos += name_len;
    }

    let mut header = Tx3gHeader {
        style,
        alignment,
        background,
        font: DEFAULT_FONT.to_string(),
    };
    // The font of the default style record wins over the first ftab entry.
    if let Some((_, font)) = fonts.iter().find(|(id, _)| *id == style.font_id) {
        header.font = font.clone();
    }
    Some((header, fonts))
}

/// Build a tx3g configuration blob: the 30 fixed bytes of
/// `encode_sample_description()` (movtextenc.c) plus a one-entry `ftab`.
fn build_tx3g_config(style: &Style, fonts: &[String]) -> Vec<u8> {
    let mut out = Vec::with_capacity(40 + 3 + 8);
    out.extend_from_slice(&0u32.to_be_bytes()); // displayFlags
    out.extend_from_slice(&[0x01, 0xFF]); // horizontal center, vertical bottom
    out.extend_from_slice(&0x0000_00FFu32.to_be_bytes()); // background RGBA
    out.extend_from_slice(&[0u8; 8]); // BoxRecord: top, left, bottom, right
    out.extend_from_slice(&0u16.to_be_bytes()); // StyleRecord startChar
    out.extend_from_slice(&0u16.to_be_bytes()); // StyleRecord endChar
    out.extend_from_slice(&style.font_id.to_be_bytes());
    out.push(style.flags);
    out.push(style.fontsize);
    out.extend_from_slice(&style.color.to_be_bytes());

    let default_font = DEFAULT_FONT.to_string();
    let fonts: &[String] = if fonts.is_empty() {
        std::slice::from_ref(&default_font)
    } else {
        fonts
    };
    let ftab_size = 10 + fonts.iter().map(|f| 3 + f.len()).sum::<usize>();
    out.extend_from_slice(&(ftab_size as u32).to_be_bytes());
    out.extend_from_slice(b"ftab");
    out.extend_from_slice(&(fonts.len() as u16).to_be_bytes());
    for (i, font) in fonts.iter().enumerate() {
        out.extend_from_slice(&((i + 1) as u16).to_be_bytes());
        let name = &font.as_bytes()[..font.len().min(255)];
        out.push(name.len() as u8);
        out.extend_from_slice(name);
    }
    out
}

// ---------------------------------------------------------------------------
// Carrier frame helpers
// ---------------------------------------------------------------------------

fn carrier_text(frame: &Frame) -> Result<String> {
    let video = frame.video().ok_or(Error::InvalidData)?;
    let plane = video.planes.first().ok_or(Error::InvalidData)?;
    let bytes = plane.buffer.data();
    let start = plane.offset.min(bytes.len());
    let end = start.saturating_add(plane.linesize).min(bytes.len());
    Ok(String::from_utf8_lossy(&bytes[start..end]).into_owned())
}

/// Build a carrier frame: cue text in plane 0 of a zero-sized video frame.
fn carrier_frame(text: &[u8], pts: i64, duration: i64) -> Frame {
    let mut frame = Frame::new_video(0, 0, PixelFormat::None);
    frame.pts = pts;
    frame.duration = duration.max(0);
    frame.time_base = us_time_base();
    frame.metadata.set(CARRIER_KIND_KEY, "mov_text");
    if let FrameData::Video(video) = &mut frame.data {
        video.planes = vec![FramePlane {
            buffer: Buffer::from_slice(text),
            offset: 0,
            linesize: text.len(),
        }];
    }
    frame
}

fn frame_to_subtitle(frame: &Frame) -> Result<Subtitle> {
    let text = carrier_text(frame)?;
    let start_us = if frame.pts == NOPTS_VALUE {
        0
    } else {
        frame.pts
    };
    Ok(Subtitle {
        start_display_time: 0,
        end_display_time: (frame.duration.max(0) / 1000) as u32,
        pts: start_us,
        rects: vec![SubtitleRect::Text(text)],
    })
}

fn subtitle_to_frame(sub: &Subtitle) -> Result<Frame> {
    let text = match sub.rects.first() {
        Some(SubtitleRect::Text(text)) | Some(SubtitleRect::Ass(text)) => text.clone(),
        Some(SubtitleRect::Bitmap { .. }) => return Err(Error::InvalidArgument),
        None => String::new(),
    };
    Ok(carrier_frame(
        text.as_bytes(),
        sub.pts,
        i64::from(sub.end_display_time) * 1000,
    ))
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// `mov_text` decoder, a port of FFmpeg's `MovTextContext` decode path.
pub struct MovTextDecoder {
    /// Default style/alignment parsed from the sample entry, like
    /// `MovTextContext::d`. Plain-text output does not render styles yet.
    #[allow(dead_code)] // kept for ASS-style rendering parity work
    header: Tx3gHeader,
    /// The `ftab` font table; the default style's font name is resolved from
    /// it in [`parse_tx3g_config`].
    #[allow(dead_code)] // kept for ASS-style rendering parity work
    fonts: Vec<(u16, String)>,
    input_tb: Rational,
    frames: VecDeque<Frame>,
    draining: bool,
}

impl MovTextDecoder {
    fn new(params: CodecParameters) -> Result<Self> {
        let (header, fonts) = parse_tx3g_config(&params.extradata)
            .unwrap_or_else(|| (Tx3gHeader::default(), Vec::new()));
        Ok(Self {
            header,
            fonts,
            input_tb: input_time_base(&params),
            frames: VecDeque::new(),
            draining: false,
        })
    }

    /// Parse one tx3g sample. Returns `None` for the empty end-of-cue sample
    /// (a two-byte zero packet), which FFmpeg's movtextdec drops because the
    /// duration information already describes the cue.
    fn decode_sample(&self, packet: &Packet) -> Result<Option<Frame>> {
        let data = packet.data.data();
        if data.len() < 2 {
            return Err(Error::InvalidData);
        }
        let text_length = be16(&data[0..2]) as usize;
        if data.len() == 2 {
            return if text_length == 0 {
                Ok(None)
            } else {
                Err(Error::InvalidData)
            };
        }
        // In complex samples the text length is shorter than the packet
        // because style descriptors follow it.
        let end = (2 + text_length).min(data.len());
        // text_to_ass(): '\r' is dropped, '\n' stays a line break, everything
        // else is copied verbatim.
        let text: Vec<u8> = data[2..end]
            .iter()
            .copied()
            .filter(|b| *b != b'\r')
            .collect();
        walk_boxes(&data[end..])?;

        let pts = if packet.pts != NOPTS_VALUE {
            to_us(packet.pts, self.input_tb)
        } else {
            NOPTS_VALUE
        };
        let duration = if packet.duration > 0 {
            to_us(packet.duration, self.input_tb)
        } else {
            0
        };
        Ok(Some(carrier_frame(&text, pts, duration)))
    }
}

/// Walk the box list of a tx3g sample. Payloads (`styl`, `hlit`, `hclr`,
/// `twrp`) are not rendered: the output stream is plain text. A box whose
/// declared size is smaller than its header is invalid data, like
/// movtextdec.c; a truncated trailing box is ignored, as FFmpeg breaks out of
/// the loop there.
fn walk_boxes(mut rest: &[u8]) -> Result<()> {
    while rest.len() >= 8 {
        let mut size = u64::from(be32(&rest[0..4]));
        rest = &rest[8..];
        let size_var = if size == 1 {
            if rest.len() < 8 {
                break;
            }
            size = u64::from_be_bytes(rest[0..8].try_into().map_err(|_| Error::InvalidData)?);
            rest = &rest[8..];
            16
        } else {
            8
        };
        if size < size_var {
            return Err(Error::InvalidData);
        }
        let payload = usize::try_from(size - size_var).map_err(|_| Error::InvalidData)?;
        if rest.len() < payload {
            break;
        }
        rest = &rest[payload..];
    }
    Ok(())
}

impl Decoder for MovTextDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(packet) => {
                if let Some(frame) = self.decode_sample(packet)? {
                    self.frames.push_back(frame);
                }
                Ok(())
            }
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        self.frames.pop_front().ok_or(if self.draining {
            Error::Eof
        } else {
            Error::Again
        })
    }

    fn flush(&mut self) {
        self.frames.clear();
        self.draining = false;
    }

    fn descriptor(&self) -> &oxmpeg_codec::descriptor::CodecDescriptor {
        static DESC: oxmpeg_codec::descriptor::CodecDescriptor =
            oxmpeg_codec::descriptor::CodecDescriptor {
                id: CodecId::SubMovText,
                media_type: MediaType::Subtitle,
                name: "mov_text",
                long_name: "3GPP Timed Text subtitle",
                properties: TEXT_SUB,
                profiles: &[],
            };
        &DESC
    }
}

impl SubtitleDecoder for MovTextDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Option<Subtitle>> {
        self.send_packet(Some(packet))?;
        match self.receive_frame() {
            Ok(frame) => Ok(Some(frame_to_subtitle(&frame)?)),
            Err(Error::Again | Error::Eof) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn flush(&mut self) {
        Decoder::flush(self);
    }
}

struct MovTextDecoderFactory;

impl DecoderFactory for MovTextDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::SubMovText,
            name: "mov_text",
            long_name: "3GPP Timed Text subtitle",
            media_type: MediaType::Subtitle,
            capabilities: CodecCapabilities::empty(),
            properties: TEXT_SUB,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(MovTextDecoder::new(params)?))
    }
}

inventory::submit!(&MovTextDecoderFactory as &dyn DecoderFactory);

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// A styled span of the encoded text, in Unicode scalar offsets like
/// movtextenc.c's `StyleBox`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    start: usize,
    end: usize,
    style: Style,
}

/// Accumulates text plus style spans while markup tags are parsed.
struct SpanBuilder {
    text: String,
    chars: usize,
    spans: Vec<Span>,
    current: Style,
    span_start: usize,
}

impl SpanBuilder {
    fn new(default: Style) -> Self {
        Self {
            text: String::new(),
            chars: 0,
            spans: Vec::new(),
            current: default,
            span_start: 0,
        }
    }

    fn push_text(&mut self, text: &str) {
        self.chars += text.chars().count();
        self.text.push_str(text);
    }

    fn set_style(&mut self, style: Style) {
        if style == self.current {
            return;
        }
        if self.chars > self.span_start {
            self.spans.push(Span {
                start: self.span_start,
                end: self.chars,
                style: self.current,
            });
        }
        self.span_start = self.chars;
        self.current = style;
    }

    fn finish(mut self) -> (String, Vec<Span>) {
        if self.chars > self.span_start {
            self.spans.push(Span {
                start: self.span_start,
                end: self.chars,
                style: self.current,
            });
        }
        (self.text, self.spans)
    }
}

fn decode_entities(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn parse_html_color(value: &str) -> Option<u32> {
    let value = value.trim().trim_matches('"').trim_matches('\'');
    let rgb = match value.strip_prefix('#') {
        Some(hex) if hex.len() == 3 && hex.bytes().all(|b| b.is_ascii_hexdigit()) => {
            let v = u32::from_str_radix(hex, 16).ok()?;
            let r = (v >> 8) & 0xF;
            let g = (v >> 4) & 0xF;
            let b = v & 0xF;
            ((r << 4 | r) << 16) | ((g << 4 | g) << 8) | (b << 4 | b)
        }
        Some(hex) if hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()) => {
            u32::from_str_radix(hex, 16).ok()?
        }
        _ => return None,
    };
    Some((rgb << 8) | 0xFF)
}

/// Parse the SRT/WebVTT-style markup the text encoders emit (`<b>`, `<i>`,
/// `<u>`, `<font color="...">`) into plain text plus style spans.
fn parse_markup(input: &str, default: Style) -> (String, Vec<Span>) {
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    let mut builder = SpanBuilder::new(default);
    let mut style = default;
    let mut color_stack: Vec<u32> = Vec::new();

    let mut pos = 0usize;
    while pos < normalized.len() {
        let Some(lt_rel) = normalized[pos..].find('<') else {
            let text = decode_entities(&normalized[pos..]);
            builder.push_text(&text);
            break;
        };
        let lt = pos + lt_rel;
        if lt > pos {
            let text = decode_entities(&normalized[pos..lt]);
            builder.push_text(&text);
        }
        let Some(gt_rel) = normalized[lt..].find('>') else {
            let text = decode_entities(&normalized[lt..]);
            builder.push_text(&text);
            break;
        };
        let gt = lt + gt_rel;
        let tag = normalized[lt + 1..gt].trim().to_ascii_lowercase();
        let (closing, name) = match tag.strip_prefix('/') {
            Some(rest) => (true, rest.trim_start()),
            None => (false, tag.as_str()),
        };
        let name: String = name
            .chars()
            .take_while(|c| c.is_ascii_alphabetic())
            .collect();
        match name.as_str() {
            "b" | "i" | "u" => {
                let flag = match name.as_str() {
                    "b" => STYLE_FLAG_BOLD,
                    "i" => STYLE_FLAG_ITALIC,
                    _ => STYLE_FLAG_UNDERLINE,
                };
                if closing {
                    style.flags &= !flag;
                } else {
                    style.flags |= flag;
                }
                builder.set_style(style);
            }
            "font" if !closing => {
                if let Some(attr) = tag.find("color") {
                    let after = tag[attr + "color".len()..]
                        .trim_start()
                        .strip_prefix('=')
                        .map(str::trim_start)
                        .unwrap_or_else(|| tag[attr + "color".len()..].trim_start());
                    let raw = if let Some(rest) =
                        after.strip_prefix('"').or_else(|| after.strip_prefix('\''))
                    {
                        let quote = after.chars().next().unwrap_or('"');
                        rest.split(quote).next().unwrap_or(rest)
                    } else {
                        after.split_whitespace().next().unwrap_or("")
                    };
                    if let Some(color) = parse_html_color(raw) {
                        color_stack.push(style.color);
                        style.color = color;
                        builder.set_style(style);
                    }
                }
            }
            "font" => {
                if let Some(prev) = color_stack.pop() {
                    style.color = prev;
                    builder.set_style(style);
                }
            }
            "br" if !closing => builder.push_text("\n"),
            _ => {}
        }
        pos = gt + 1;
    }
    builder.finish()
}

/// Build the `styl` box for spans that differ from the default style, like
/// `encode_styl()` in movtextenc.c.
fn build_styl_box(spans: &[Span], default: Style, char_count: usize) -> Vec<u8> {
    let records: Vec<Span> = spans
        .iter()
        .filter(|span| span.style != default)
        .filter_map(|span| {
            let start = span.start.min(char_count);
            let end = span.end.min(char_count);
            (start < end).then_some(Span {
                start,
                end,
                style: span.style,
            })
        })
        .collect();
    if records.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(STYL_BOX_ADD + records.len() * STYLE_RECORD_SIZE);
    out.extend_from_slice(
        &((records.len() * STYLE_RECORD_SIZE + STYL_BOX_ADD) as u32).to_be_bytes(),
    );
    out.extend_from_slice(b"styl");
    out.extend_from_slice(&(records.len() as u16).to_be_bytes());
    for record in records {
        out.extend_from_slice(&(record.start as u16).to_be_bytes());
        out.extend_from_slice(&(record.end as u16).to_be_bytes());
        out.extend_from_slice(&record.style.font_id.to_be_bytes());
        out.push(record.style.flags);
        out.push(record.style.fontsize);
        out.extend_from_slice(&record.style.color.to_be_bytes());
    }
    out
}

/// `mov_text` encoder, a port of the sample-writing path of FFmpeg's
/// `movtextenc.c` for plain text plus SRT-style markup.
pub struct MovTextEncoder {
    default: Style,
    pending: VecDeque<Packet>,
    draining: bool,
    extradata: Vec<u8>,
}

impl MovTextEncoder {
    fn new(_builder: &EncoderBuilder) -> Self {
        let default = Style::defaults();
        Self {
            default,
            pending: VecDeque::new(),
            draining: false,
            extradata: build_tx3g_config(&default, &[DEFAULT_FONT.to_string()]),
        }
    }

    fn encode_frame(&mut self, frame: &Frame) -> Result<()> {
        let raw = carrier_text(frame)?;
        let (mut text, spans) = parse_markup(&raw, self.default);
        // movtextenc.c returns no packet for an empty cue (its muxer writes
        // the end-of-cue samples itself).
        if text.is_empty() {
            return Ok(());
        }
        if text.len() > u16::MAX as usize {
            let mut len = u16::MAX as usize;
            while len > 0 && !text.is_char_boundary(len) {
                len -= 1;
            }
            text.truncate(len);
        }
        let char_count = text.chars().count();
        let styl = build_styl_box(&spans, self.default, char_count);

        let mut sample = Vec::with_capacity(2 + text.len() + styl.len());
        sample.extend_from_slice(&(text.len() as u16).to_be_bytes());
        sample.extend_from_slice(text.as_bytes());
        sample.extend_from_slice(&styl);

        let mut packet = Packet::from_slice(&sample);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = PacketFlags::KEY;
        self.pending.push_back(packet);
        Ok(())
    }
}

impl Encoder for MovTextEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => self.encode_frame(frame),
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        self.pending.pop_front().ok_or(if self.draining {
            Error::Eof
        } else {
            Error::Again
        })
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.draining = false;
    }

    fn extradata(&self) -> Option<Vec<u8>> {
        Some(self.extradata.clone())
    }
}

impl SubtitleEncoder for MovTextEncoder {
    fn encode(&mut self, subtitle: &Subtitle) -> Result<Packet> {
        let frame = subtitle_to_frame(subtitle)?;
        self.send_frame(Some(&frame))?;
        self.receive_packet()
    }
}

struct MovTextEncoderFactory;

impl EncoderFactory for MovTextEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::SubMovText,
            name: "mov_text",
            long_name: "3GPP Timed Text subtitle",
            media_type: MediaType::Subtitle,
            capabilities: CodecCapabilities::empty(),
            properties: TEXT_SUB,
            supported_sample_formats: &[],
            supported_pixel_formats: &[],
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(MovTextEncoder::new(&builder)))
    }
}

inventory::submit!(&MovTextEncoderFactory as &dyn EncoderFactory);

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(text: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(text.len() as u16).to_be_bytes());
        out.extend_from_slice(text.as_bytes());
        out
    }

    fn packet(data: &[u8], pts: i64, duration: i64) -> Packet {
        let mut pkt = Packet::from_slice(data);
        pkt.pts = pts;
        pkt.dts = pts;
        pkt.duration = duration;
        pkt
    }

    #[test]
    fn decodes_plain_sample_with_timestamps() {
        let mut dec = MovTextDecoder::new(CodecParameters::new(
            CodecId::SubMovText,
            MediaType::Subtitle,
        ))
        .unwrap();
        dec.send_packet(Some(&packet(&sample("Hello oxmpeg"), 1_000_000, 1_500_000)))
            .unwrap();
        let frame = dec.receive_frame().unwrap();
        assert_eq!(frame.pts, 1_000_000);
        assert_eq!(frame.duration, 1_500_000);
        assert_eq!(carrier_text(&frame).unwrap(), "Hello oxmpeg");
    }

    #[test]
    fn drops_empty_end_samples_and_rejects_bad_ones() {
        let mut dec = MovTextDecoder::new(CodecParameters::new(
            CodecId::SubMovText,
            MediaType::Subtitle,
        ))
        .unwrap();
        dec.send_packet(Some(&packet(&[0, 0], 0, 0))).unwrap();
        assert!(matches!(dec.receive_frame(), Err(Error::Again)));

        let err = dec
            .send_packet(Some(&packet(&[0, 5], 0, 0)))
            .expect_err("non-zero length with no text is invalid");
        assert!(matches!(err, Error::InvalidData));
    }

    #[test]
    fn keeps_newlines_and_drops_carriage_returns() {
        let mut dec = MovTextDecoder::new(CodecParameters::new(
            CodecId::SubMovText,
            MediaType::Subtitle,
        ))
        .unwrap();
        dec.send_packet(Some(&packet(&sample("line one\r\nline two"), 0, 1000)))
            .unwrap();
        let frame = dec.receive_frame().unwrap();
        assert_eq!(carrier_text(&frame).unwrap(), "line one\nline two");
    }

    #[test]
    fn skips_style_boxes_after_the_text() {
        let mut data = sample("Hi");
        // A valid 12-byte `hlit` box followed by a truncated `twrp` box.
        data.extend_from_slice(&12u32.to_be_bytes());
        data.extend_from_slice(b"hlit");
        data.extend_from_slice(&[0, 1, 0, 2]);
        data.extend_from_slice(&[0, 0, 0, 9, b't', b'w', b'r', b'p']);
        let mut dec = MovTextDecoder::new(CodecParameters::new(
            CodecId::SubMovText,
            MediaType::Subtitle,
        ))
        .unwrap();
        dec.send_packet(Some(&packet(&data, 0, 1000))).unwrap();
        let frame = dec.receive_frame().unwrap();
        assert_eq!(carrier_text(&frame).unwrap(), "Hi");
    }

    #[test]
    fn rejects_a_box_smaller_than_its_header() {
        let mut data = sample("Hi");
        data.extend_from_slice(&4u32.to_be_bytes());
        data.extend_from_slice(b"styl");
        let mut dec = MovTextDecoder::new(CodecParameters::new(
            CodecId::SubMovText,
            MediaType::Subtitle,
        ))
        .unwrap();
        let err = dec
            .send_packet(Some(&packet(&data, 0, 1000)))
            .expect_err("a box smaller than its header is invalid");
        assert!(matches!(err, Error::InvalidData));
    }

    #[test]
    fn encoder_writes_length_prefixed_text() {
        let builder = EncoderBuilder::new(CodecId::SubMovText, MediaType::Subtitle);
        let mut enc = MovTextEncoder::new(&builder);
        enc.send_frame(Some(&carrier_frame(b"Hello", 2_000_000, 500_000)))
            .unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.data.data(), sample("Hello").as_slice());
        assert_eq!(pkt.pts, 2_000_000);
        assert_eq!(pkt.duration, 500_000);
    }

    #[test]
    fn encoder_drops_empty_cues() {
        let builder = EncoderBuilder::new(CodecId::SubMovText, MediaType::Subtitle);
        let mut enc = MovTextEncoder::new(&builder);
        enc.send_frame(Some(&carrier_frame(b"", 0, 1000))).unwrap();
        assert!(matches!(enc.receive_packet(), Err(Error::Again)));
    }

    #[test]
    fn encoder_marks_bold_spans() {
        let builder = EncoderBuilder::new(CodecId::SubMovText, MediaType::Subtitle);
        let mut enc = MovTextEncoder::new(&builder);
        enc.send_frame(Some(&carrier_frame(b"a<b>bc</b>d", 0, 1000)))
            .unwrap();
        let pkt = enc.receive_packet().unwrap();
        let data = pkt.data.data();
        assert_eq!(be16(&data[0..2]) as usize, 4);
        assert_eq!(&data[2..6], b"abcd");
        // styl box: size, type, count, then start=1 end=3 bold record.
        assert_eq!(be32(&data[6..10]), 22);
        assert_eq!(&data[10..14], b"styl");
        assert_eq!(be16(&data[14..16]), 1);
        assert_eq!(be16(&data[16..18]), 1);
        assert_eq!(be16(&data[18..20]), 3);
        assert_eq!(data[22], STYLE_FLAG_BOLD);
    }

    #[test]
    fn encoder_extradata_is_a_tx3g_config() {
        let builder = EncoderBuilder::new(CodecId::SubMovText, MediaType::Subtitle);
        let enc = MovTextEncoder::new(&builder);
        let extradata = enc.extradata().expect("tx3g config");
        let (header, fonts) = parse_tx3g_config(&extradata).expect("valid config");
        assert_eq!(header.font, "Arial");
        assert_eq!(header.style.fontsize, DEFAULT_STYLE_FONTSIZE);
        assert_eq!(header.alignment, 2);
        assert_eq!(fonts, vec![(1u16, "Arial".to_string())]);
    }

    #[test]
    fn decode_of_encoded_sample_roundtrips_text() {
        let builder = EncoderBuilder::new(CodecId::SubMovText, MediaType::Subtitle);
        let mut enc = MovTextEncoder::new(&builder);
        enc.send_frame(Some(&carrier_frame(b"two\nlines", 1_000_000, 2000)))
            .unwrap();
        let pkt = enc.receive_packet().unwrap();

        let mut dec = MovTextDecoder::new(CodecParameters::new(
            CodecId::SubMovText,
            MediaType::Subtitle,
        ))
        .unwrap();
        dec.send_packet(Some(&pkt)).unwrap();
        let frame = dec.receive_frame().unwrap();
        assert_eq!(frame.pts, 1_000_000);
        assert_eq!(frame.duration, 2000);
        assert_eq!(carrier_text(&frame).unwrap(), "two\nlines");
    }

    #[test]
    fn extradata_defaults_are_applied() {
        let config = build_tx3g_config(
            &Style {
                font_id: 1,
                flags: STYLE_FLAG_ITALIC,
                fontsize: 20,
                color: 0xFF00_00FF,
            },
            &["Serif".to_string()],
        );
        let (header, fonts) = parse_tx3g_config(&config).unwrap();
        assert_eq!(header.style.font_id, 1);
        assert_eq!(header.style.flags, STYLE_FLAG_ITALIC);
        assert_eq!(header.style.fontsize, 20);
        assert_eq!(header.font, "Serif");
        assert_eq!(fonts.len(), 1);
    }

    #[test]
    fn subtitle_traits_roundtrip() {
        let mut enc = MovTextEncoder::new(&EncoderBuilder::new(
            CodecId::SubMovText,
            MediaType::Subtitle,
        ));
        let sub = Subtitle {
            start_display_time: 0,
            end_display_time: 1500,
            pts: 1_000_000,
            rects: vec![SubtitleRect::Text("Hello".to_string())],
        };
        let pkt = enc.encode(&sub).unwrap();

        let mut dec = MovTextDecoder::new(CodecParameters::new(
            CodecId::SubMovText,
            MediaType::Subtitle,
        ))
        .unwrap();
        let decoded = dec.decode(&pkt).unwrap().expect("cue");
        assert_eq!(decoded.pts, 1_000_000);
        assert_eq!(decoded.end_display_time, 1500);
        assert!(matches!(&decoded.rects[0], SubtitleRect::Text(t) if t == "Hello"));
    }

    #[test]
    fn factories_are_registered() {
        assert!(oxmpeg_codec::registry::find_decoder(CodecId::SubMovText).is_some());
        assert!(oxmpeg_codec::registry::find_encoder(CodecId::SubMovText).is_some());
        assert!(oxmpeg_codec::registry::find_decoder_by_name("mov_text").is_some());
        assert!(oxmpeg_codec::registry::find_encoder_by_name("mov_text").is_some());
    }
}
