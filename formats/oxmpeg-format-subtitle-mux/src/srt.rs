//! SubRip (SRT) muxer, translated from FFmpeg's `libavformat/srtenc.c`.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::{Packet, PacketSideData, PacketSideDataType};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::warn;

use crate::{MS_TIME_BASE, rescale_duration, rescale_ts};

/// SubRip muxer, a port of FFmpeg's `SRTContext`.
#[derive(Debug)]
pub struct SrtMuxer {
    /// Event number, FFmpeg's `SRTContext.index` (starts at 1).
    index: u32,
    /// Time base of the incoming packets.
    time_base: Rational,
}

impl SrtMuxer {
    /// Create a SubRip muxer.
    pub fn new() -> Self {
        Self {
            index: 0,
            time_base: MS_TIME_BASE,
        }
    }
}

impl Default for SrtMuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// First side data entry of `kind`, mirroring `av_packet_get_side_data()`.
fn side_data(packet: &Packet, kind: PacketSideDataType) -> Option<&PacketSideData> {
    packet.side_data.iter().find(|sd| sd.data_type == kind)
}

/// Read one little-endian `int` from a 16-byte position side data blob.
fn read_i32(data: &[u8], offset: usize) -> i32 {
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(&data[offset..offset + 4]);
    i32::from_le_bytes(bytes)
}

impl Muxer for SrtMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        let codec_id = stream.codec_params.codec_id;
        if codec_id != CodecId::SubText && codec_id != CodecId::SubSrt {
            warn!(codec = codec_id.name(), "Unsupported subtitles codec");
            return Err(Error::InvalidArgument);
        }
        // avpriv_set_pts_info(avf->streams[0], 64, 1, 1000)
        self.time_base = stream.time_base;
        self.index = 1;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let start = rescale_ts(packet.pts, self.time_base, MS_TIME_BASE);
        let duration = rescale_duration(packet.duration, self.time_base, MS_TIME_BASE);

        let position = side_data(packet, PacketSideDataType::SubtitlePosition);
        let (mut x1, mut y1, mut x2, mut y2) = (-1i32, -1i32, -1i32, -1i32);
        if let Some(sd) = position
            && sd.data.len() == 16
        {
            x1 = read_i32(&sd.data, 0);
            y1 = read_i32(&sd.data, 4);
            x2 = read_i32(&sd.data, 8);
            y2 = read_i32(&sd.data, 12);
        }

        if start == NOPTS_VALUE || duration < 0 {
            warn!(
                event = self.index,
                "Insufficient timestamps in event number"
            );
            return Ok(());
        }

        let end = start.wrapping_add(duration);
        let mut line = format!(
            "{}\n{:02}:{:02}:{:02},{:03} --> {:02}:{:02}:{:02},{:03}",
            self.index,
            start / 3_600_000,
            (start / 60_000) % 60,
            (start / 1_000) % 60,
            start % 1_000,
            end / 3_600_000,
            (end / 60_000) % 60,
            (end / 1_000) % 60,
            end % 1_000,
        );
        if position.is_some() {
            line.push_str(&format!("  X1:{x1:03} X2:{x2:03} Y1:{y1:03} Y2:{y2:03}"));
        }
        line.push('\n');

        io.write_bytes(line.as_bytes())?;
        io.write_bytes(packet.data.data())?;
        io.write_bytes(b"\n\n")?;
        self.index += 1;
        Ok(())
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        Ok(())
    }
}

/// `ff_srt_muxer` registration.
struct SrtMuxerFactory;

impl MuxerFactory for SrtMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "srt",
            long_name: "SubRip subtitle",
            extensions: "srt",
            mime_types: "application/x-subrip",
            flags: OutputFormatFlags::VARIABLE_FPS.union(OutputFormatFlags::TS_NONSTRICT),
            audio_codec: CodecId::None,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::SubSrt,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(SrtMuxer::new()))
    }
}

inventory::submit!(&SrtMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_core::rational::Rational;

    use crate::test_support::{MemoryIo, mux, subtitle_packet, subtitle_stream};

    use super::*;

    fn stream() -> Stream {
        subtitle_stream(CodecId::SubSrt, Rational::new(1, 1000), &[])
    }

    #[test]
    fn writes_indexed_events() {
        let packets = [
            subtitle_packet(b"Hello", 1000, 2000),
            subtitle_packet(b"World,\nline two", 4500, 1750),
        ];
        let out = mux(&mut SrtMuxer::new(), &[stream()], &packets);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "1\n00:00:01,000 --> 00:00:03,000\nHello\n\n\
             2\n00:00:04,500 --> 00:00:06,250\nWorld,\nline two\n\n"
        );
    }

    #[test]
    fn rescales_packet_timestamps_from_the_stream_time_base() {
        // A 1/100 time base, as the ASS demuxer uses, becomes milliseconds.
        let stream = subtitle_stream(CodecId::SubSrt, Rational::new(1, 100), &[]);
        let packets = [subtitle_packet(b"x", 150, 250)];
        let out = mux(&mut SrtMuxer::new(), &[stream], &packets);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "1\n00:00:01,500 --> 00:00:04,000\nx\n\n"
        );
    }

    #[test]
    fn skips_events_without_timestamps() {
        let packets = [
            subtitle_packet(b"lost", NOPTS_VALUE, 1000),
            subtitle_packet(b"neg", 0, -1),
            subtitle_packet(b"kept", 0, 1000),
        ];
        let out = mux(&mut SrtMuxer::new(), &[stream()], &packets);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "1\n00:00:00,000 --> 00:00:01,000\nkept\n\n"
        );
    }

    #[test]
    fn writes_position_side_data() {
        use oxmpeg_core::packet::PacketSideData;

        let mut packet = subtitle_packet(b"pos", 0, 1000);
        let mut data = Vec::new();
        for value in [1i32, 2, 30, 40] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        packet.side_data.push(PacketSideData {
            data_type: PacketSideDataType::SubtitlePosition,
            data,
        });
        let out = mux(&mut SrtMuxer::new(), &[stream()], &[packet]);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "1\n00:00:00,000 --> 00:00:01,000  X1:001 X2:030 Y1:002 Y2:040\npos\n\n"
        );
    }

    #[test]
    fn rejects_non_subtitle_codec() {
        let stream = subtitle_stream(CodecId::H264, Rational::new(1, 1000), &[]);
        let (memory, _) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(memory));
        assert!(SrtMuxer::new().write_header(&mut io, &[stream]).is_err());
    }

    #[test]
    fn factory_is_registered() {
        let factory = oxmpeg_format::registry::find_muxer_by_name("srt").expect("srt muxer");
        let desc = factory.descriptor();
        assert_eq!(desc.subtitle_codec, CodecId::SubSrt);
        assert_eq!(desc.audio_codec, CodecId::None);
        assert_eq!(desc.video_codec, CodecId::None);
        assert!(desc.extensions.split(',').any(|e| e == "srt"));
    }
}
