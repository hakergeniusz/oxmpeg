//! WebVTT muxer, translated from FFmpeg's `libavformat/webvttenc.c`.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::packet::{Packet, PacketSideData, PacketSideDataType};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

use crate::{MS_TIME_BASE, rescale_duration, rescale_ts};

/// WebVTT muxer, a port of FFmpeg's webvtt muxer.
#[derive(Debug)]
pub struct WebVttMuxer {
    /// Time base of the incoming packets.
    time_base: Rational,
}

impl WebVttMuxer {
    /// Create a WebVTT muxer.
    pub fn new() -> Self {
        Self {
            time_base: MS_TIME_BASE,
        }
    }
}

impl Default for WebVttMuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// `webvtt_write_time()`: `HH:` is only printed when the hour is non-zero.
fn write_time(out: &mut String, mut millisec: i64) {
    let mut sec = millisec / 1000;
    millisec -= 1000 * sec;
    let mut min = sec / 60;
    sec -= 60 * min;
    let hour = min / 60;
    min -= 60 * hour;

    if hour > 0 {
        out.push_str(&format!("{hour:02}:"));
    }
    out.push_str(&format!("{min:02}:{sec:02}.{millisec:03}"));
}

/// First side data entry of `kind`, mirroring `av_packet_get_side_data()`.
fn side_data(packet: &Packet, kind: PacketSideDataType) -> Option<&PacketSideData> {
    packet.side_data.iter().find(|sd| sd.data_type == kind)
}

/// FFmpeg prints side data with `%.*s`, which stops at the first NUL.
fn c_string(data: &[u8]) -> &[u8] {
    match data.iter().position(|&b| b == 0) {
        Some(nul) => &data[..nul],
        None => data,
    }
}

impl Muxer for WebVttMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        // avpriv_set_pts_info(s, 64, 1, 1000)
        if let Some(stream) = streams.first() {
            self.time_base = stream.time_base;
        }
        io.write_bytes(b"WEBVTT\n")
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        io.write_bytes(b"\n")?;

        if let Some(id) = side_data(packet, PacketSideDataType::WebvttIdentifier) {
            let id = c_string(&id.data);
            if !id.is_empty() {
                io.write_bytes(id)?;
                io.write_bytes(b"\n")?;
            }
        }

        let start = rescale_ts(packet.pts, self.time_base, MS_TIME_BASE);
        let duration = rescale_duration(packet.duration, self.time_base, MS_TIME_BASE);
        let end = start.wrapping_add(duration);

        let mut times = String::new();
        write_time(&mut times, start);
        times.push_str(" --> ");
        write_time(&mut times, end);
        io.write_bytes(times.as_bytes())?;

        if let Some(settings) = side_data(packet, PacketSideDataType::WebvttSettings) {
            let settings = c_string(&settings.data);
            if !settings.is_empty() {
                io.write_bytes(b" ")?;
                io.write_bytes(settings)?;
            }
        }

        io.write_bytes(b"\n")?;
        io.write_bytes(packet.data.data())?;
        io.write_bytes(b"\n")
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        Ok(())
    }
}

/// `ff_webvtt_muxer` registration.
struct WebVttMuxerFactory;

impl MuxerFactory for WebVttMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "webvtt",
            long_name: "WebVTT subtitle",
            extensions: "vtt",
            mime_types: "text/vtt",
            flags: OutputFormatFlags::VARIABLE_FPS.union(OutputFormatFlags::TS_NONSTRICT),
            audio_codec: CodecId::None,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::SubWebvtt,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(WebVttMuxer::new()))
    }
}

inventory::submit!(&WebVttMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_core::rational::Rational;

    use crate::test_support::{mux, subtitle_packet, subtitle_stream};

    use super::*;

    fn stream() -> Stream {
        subtitle_stream(CodecId::SubWebvtt, Rational::new(1, 1000), &[])
    }

    #[test]
    fn header_only() {
        let out = mux(&mut WebVttMuxer::new(), &[stream()], &[]);
        assert_eq!(out, b"WEBVTT\n");
    }

    #[test]
    fn writes_cues_with_identifier_and_settings() {
        use oxmpeg_core::packet::PacketSideData;

        let mut first = subtitle_packet(b"Hello", 1000, 2000);
        first.side_data.push(PacketSideData {
            data_type: PacketSideDataType::WebvttIdentifier,
            data: b"cue-1".to_vec(),
        });
        let mut second = subtitle_packet(b"World", 4500, 1750);
        second.side_data.push(PacketSideData {
            data_type: PacketSideDataType::WebvttSettings,
            data: b"align:start position:10%".to_vec(),
        });
        let out = mux(&mut WebVttMuxer::new(), &[stream()], &[first, second]);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\ncue-1\n00:01.000 --> 00:03.000\nHello\n\
             \n00:04.500 --> 00:06.250 align:start position:10%\nWorld\n"
        );
    }

    #[test]
    fn prints_hours_only_when_non_zero() {
        let mut out = String::new();
        write_time(&mut out, 3_600_000 + 61_500);
        assert_eq!(out, "01:01:01.500");
        out.clear();
        write_time(&mut out, 61_500);
        assert_eq!(out, "01:01.500");
        out.clear();
        write_time(&mut out, 0);
        assert_eq!(out, "00:00.000");
    }

    #[test]
    fn rescales_from_the_stream_time_base() {
        let stream = subtitle_stream(CodecId::SubWebvtt, Rational::new(1, 90_000), &[]);
        let packets = [subtitle_packet(b"x", 90_000, 45_000)];
        let out = mux(&mut WebVttMuxer::new(), &[stream], &packets);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:01.000 --> 00:01.500\nx\n"
        );
    }

    #[test]
    fn factory_is_registered() {
        let factory = oxmpeg_format::registry::find_muxer_by_name("webvtt").expect("webvtt muxer");
        let desc = factory.descriptor();
        assert_eq!(desc.subtitle_codec, CodecId::SubWebvtt);
        assert_eq!(desc.audio_codec, CodecId::None);
        assert_eq!(desc.video_codec, CodecId::None);
        assert_eq!(
            oxmpeg_format::registry::guess_muxer_by_extension("vtt").map(|f| f.descriptor().name),
            Some("webvtt")
        );
    }
}
