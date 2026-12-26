//! TTML subtitle muxer, translated from FFmpeg's `libavformat/ttmlenc.c`.
//!
//! FFmpeg's muxer writes a fixed document skeleton and one `<p>` paragraph per
//! packet, with `hh:mm:ss.mmm` clock time expressions. Its packet payloads
//! come from the TTML encoder in `libavcodec/ttmlenc.c`, which has already
//! escaped the text and turned line breaks into `<br/>`; oxmpeg's packets are
//! plain text (the TTML demuxer strips the markup), so the muxer does that
//! part itself here.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::warn;

use crate::{MS_TIME_BASE, rescale_duration, rescale_ts};

/// `TTML_DEFAULT_NAMESPACING` from `libavcodec/ttmlenc.h`.
const TTML_DEFAULT_NAMESPACING: &str = concat!(
    "  xmlns=\"http://www.w3.org/ns/ttml\"\n",
    "  xmlns:ttm=\"http://www.w3.org/ns/ttml#metadata\"\n",
    "  xmlns:tts=\"http://www.w3.org/ns/ttml#styling\"\n",
    "  xmlns:ttp=\"http://www.w3.org/ns/ttml#parameter\"\n",
);

/// TTML muxer, a port of FFmpeg's `TTMLMuxContext` (paragraph input only).
#[derive(Debug)]
pub struct TtmlMuxer {
    /// Time base of the incoming packets.
    time_base: Rational,
}

impl TtmlMuxer {
    /// Create a TTML muxer.
    pub fn new() -> Self {
        Self {
            time_base: MS_TIME_BASE,
        }
    }
}

impl Default for TtmlMuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// `ttml_write_time()`: `tag="hh:mm:ss.mmm"` from a millisecond value.
fn write_time(out: &mut String, tag: &str, millisec: i64) {
    let mut millisec = millisec;
    let mut sec = millisec / 1000;
    millisec -= 1000 * sec;
    let mut min = sec / 60;
    sec -= 60 * min;
    let hour = min / 60;
    min -= 60 * hour;
    out.push_str(&format!(
        "{tag}=\"{hour:02}:{min:02}:{sec:02}.{millisec:03}\""
    ));
}

/// Escape XML character data like FFmpeg's `av_escape()` with
/// `AV_ESCAPE_MODE_XML`: `&`, `<` and `>`; `"` and `'` only inside attribute
/// values (`AV_ESCAPE_FLAG_XML_DOUBLE_QUOTES`).
fn escape_xml(out: &mut String, text: &str, quotes: bool) {
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' if quotes => out.push_str("&quot;"),
            '\'' if quotes => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
}

/// Write paragraph text: XML-escaped, with line breaks as `<br/>` (the TTML
/// encoder's `ttml_new_line_cb()`). `\r\n` and a lone `\r` count as one break,
/// since XML parsers normalize them to `\n` anyway.
fn write_text(out: &mut String, text: &str) {
    let mut lines = text.split('\n').peekable();
    while let Some(line) = lines.next() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        escape_xml(out, line, false);
        if lines.peek().is_some() {
            out.push_str("<br/>");
        }
    }
}

impl Muxer for TtmlMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        // FFmpeg's muxer does not check the codec, but only text subtitle
        // payloads can be escaped into a paragraph.
        match stream.codec_params.codec_id {
            CodecId::SubTtml | CodecId::SubText | CodecId::SubSrt | CodecId::SubWebvtt => {}
            codec => {
                warn!(codec = codec.name(), "Unsupported subtitles codec");
                return Err(Error::InvalidArgument);
            }
        }

        // avpriv_set_pts_info(avf->streams[0], 64, 1, 1000)
        self.time_base = stream.time_base;

        let mut lang = String::new();
        escape_xml(
            &mut lang,
            stream.metadata.get("language").unwrap_or(""),
            true,
        );

        let mut header = String::from("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<tt\n");
        header.push_str(TTML_DEFAULT_NAMESPACING);
        header.push_str(&format!("  xml:lang=\"{lang}\">\n"));
        header.push_str("  <head>\n    <styling/>\n  </head>\n  <body>\n    <div>\n");
        io.write_bytes(header.as_bytes())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let start = rescale_ts(packet.pts, self.time_base, MS_TIME_BASE);
        let duration = rescale_duration(packet.duration, self.time_base, MS_TIME_BASE);
        if start == NOPTS_VALUE {
            warn!("Insufficient timestamps in TTML packet");
            return Ok(());
        }
        let end = start.wrapping_add(duration);

        let mut out = String::from("      <p\n");
        write_time(&mut out, "        begin", start);
        out.push('\n');
        write_time(&mut out, "        end", end);
        out.push('>');
        write_text(&mut out, &String::from_utf8_lossy(packet.data.data()));
        out.push_str("</p>\n");
        io.write_bytes(out.as_bytes())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        io.write_bytes(b"    </div>\n  </body>\n</tt>\n")
    }
}

/// `ff_ttml_muxer` registration.
struct TtmlMuxerFactory;

impl MuxerFactory for TtmlMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "ttml",
            long_name: "TTML subtitle",
            extensions: "ttml",
            mime_types: "text/ttml",
            flags: OutputFormatFlags::GLOBALHEADER
                .union(OutputFormatFlags::VARIABLE_FPS)
                .union(OutputFormatFlags::TS_NONSTRICT),
            audio_codec: CodecId::None,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::SubTtml,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(TtmlMuxer::new()))
    }
}

inventory::submit!(&TtmlMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_core::rational::Rational;

    use crate::test_support::{MemoryIo, mux, subtitle_packet, subtitle_stream};

    use super::*;

    fn stream() -> Stream {
        subtitle_stream(CodecId::SubTtml, Rational::new(1, 1000), &[])
    }

    #[test]
    fn writes_a_ttml_document() {
        let packets = [
            subtitle_packet(b"Hello", 1000, 2000),
            subtitle_packet(b"World", 4_500, 1_750),
        ];
        let out = mux(&mut TtmlMuxer::new(), &[stream()], &packets);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
             <tt\n\
             \x20 xmlns=\"http://www.w3.org/ns/ttml\"\n\
             \x20 xmlns:ttm=\"http://www.w3.org/ns/ttml#metadata\"\n\
             \x20 xmlns:tts=\"http://www.w3.org/ns/ttml#styling\"\n\
             \x20 xmlns:ttp=\"http://www.w3.org/ns/ttml#parameter\"\n\
             \x20 xml:lang=\"\">\n\
             \x20 <head>\n\
             \x20   <styling/>\n\
             \x20 </head>\n\
             \x20 <body>\n\
             \x20   <div>\n\
             \x20     <p\n\
             \x20       begin=\"00:00:01.000\"\n\
             \x20       end=\"00:00:03.000\">Hello</p>\n\
             \x20     <p\n\
             \x20       begin=\"00:00:04.500\"\n\
             \x20       end=\"00:00:06.250\">World</p>\n\
             \x20   </div>\n\
             \x20 </body>\n\
             </tt>\n"
        );
    }

    #[test]
    fn escapes_xml_and_writes_line_breaks_as_br() {
        let packets = [subtitle_packet(b"a < b & c > d\nsecond \"line\"", 0, 1000)];
        let out = mux(&mut TtmlMuxer::new(), &[stream()], &packets);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains(">a &lt; b &amp; c &gt; d<br/>second \"line\"</p>"));
    }

    #[test]
    fn normalizes_crlf_to_a_single_break() {
        let packets = [subtitle_packet(b"one\r\ntwo\rthree", 0, 1000)];
        let out = mux(&mut TtmlMuxer::new(), &[stream()], &packets);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains(">one<br/>two\rthree</p>"));
    }

    #[test]
    fn writes_clock_time_past_an_hour() {
        let mut out = String::new();
        write_time(&mut out, "begin", 3_723_004);
        assert_eq!(out, "begin=\"01:02:03.004\"");
        out.clear();
        write_time(&mut out, "end", 0);
        assert_eq!(out, "end=\"00:00:00.000\"");
    }

    #[test]
    fn escapes_the_language_attribute() {
        let mut stream = subtitle_stream(CodecId::SubTtml, Rational::new(1, 1000), &[]);
        stream.metadata.set("language", "en\"&");
        let out = mux(&mut TtmlMuxer::new(), &[stream], &[]);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("xml:lang=\"en&quot;&amp;\">"), "{text}");
    }

    #[test]
    fn rescales_packet_timestamps_from_the_stream_time_base() {
        // A 1/100 time base, as the ASS demuxer uses, becomes milliseconds.
        let stream = subtitle_stream(CodecId::SubTtml, Rational::new(1, 100), &[]);
        let packets = [subtitle_packet(b"x", 150, 250)];
        let out = mux(&mut TtmlMuxer::new(), &[stream], &packets);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("begin=\"00:00:01.500\""), "{text}");
        assert!(text.contains("end=\"00:00:04.000\""), "{text}");
    }

    #[test]
    fn skips_packets_without_timestamps() {
        let packets = [
            subtitle_packet(b"lost", NOPTS_VALUE, 1000),
            subtitle_packet(b"kept", 0, 1000),
        ];
        let out = mux(&mut TtmlMuxer::new(), &[stream()], &packets);
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("lost"), "{text}");
        assert!(text.contains(">kept</p>"), "{text}");
    }

    #[test]
    fn rejects_bitmap_subtitle_codec() {
        let stream = subtitle_stream(CodecId::SubPgs, Rational::new(1, 1000), &[]);
        let (memory, _) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(memory));
        assert!(TtmlMuxer::new().write_header(&mut io, &[stream]).is_err());
    }

    #[test]
    fn factory_is_registered() {
        let factory = oxmpeg_format::registry::find_muxer_by_name("ttml").expect("ttml muxer");
        let desc = factory.descriptor();
        assert_eq!(desc.subtitle_codec, CodecId::SubTtml);
        assert_eq!(desc.audio_codec, CodecId::None);
        assert_eq!(desc.video_codec, CodecId::None);
        assert!(desc.extensions.split(',').any(|e| e == "ttml"));
        assert_eq!(
            oxmpeg_format::registry::guess_muxer_by_extension("ttml").map(|f| f.descriptor().name),
            Some("ttml")
        );
    }
}
