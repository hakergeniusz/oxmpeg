#![forbid(unsafe_code)]
//! Raw HDMV Presentation Graphic Stream (`.sup`) demuxer.
//!
//! Translated from FFmpeg `libavformat/supdec.c`: each `.sup` record
//! starts with a 10-byte `PG` header (magic, PTS, DTS) followed by one
//! PGS segment (`type, length, body`). The demuxer emits one packet per
//! record with the raw segment bytes (3-byte segment header included),
//! which is exactly the packet shape MKV `S_HDMV/PGS` tracks carry and
//! the native `pgssub` decoder consumes.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_EXTENSION,
    PROBE_SCORE_MAX, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

const SUP_PGS_MAGIC: u16 = 0x5047; /* "PG", big endian */
const TIME_BASE: Rational = Rational::new(1, 90_000);
const PROBE_SCORE_RETRY: i32 = 25;

pub struct SupDemuxer;

impl SupDemuxer {
    pub fn new() -> Self {
        Self
    }
}

impl Default for SupDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Demuxer for SupDemuxer {
    fn read_header(&mut self, _io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let mut params = CodecParameters::new(CodecId::SubPgs, MediaType::Subtitle);
        params.time_base = TIME_BASE;
        let mut stream = Stream::new(0, params);
        stream.time_base = TIME_BASE;
        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: Default::default(),
            duration: NOPTS_VALUE,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        let pos = io.tell().unwrap_or(0) as i64;
        if io.read_u16be()? != SUP_PGS_MAGIC {
            return Err(Error::InvalidData);
        }
        let pts = i64::from(io.read_u32be()?);
        let dts = i64::from(io.read_u32be()?);

        let mut data = io.read_bytes(3)?;
        if data.len() >= 3 {
            // The full packet size is stored as part of the packet.
            let len = usize::from(u16::from_be_bytes([data[1], data[2]]));
            if len > 0 {
                data.extend_from_slice(&io.read_bytes(len)?);
            }
        }

        let mut pkt = Packet::from_slice(&data);
        pkt.stream_index = 0;
        pkt.flags |= PacketFlags::KEY;
        pkt.pos = pos;
        pkt.pts = pts;
        // Many files have DTS set to 0 for all packets, so assume 0 means unset.
        pkt.dts = if dts != 0 { dts } else { NOPTS_VALUE };
        Ok(pkt)
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        _stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if flags.contains(SeekFlags::BYTE) {
            io.seek(timestamp.max(0) as u64)?;
            Ok(())
        } else {
            Err(Error::PatchwelcomeNotImplemented)
        }
    }
}

struct SupDemuxerFactory;

impl DemuxerFactory for SupDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "sup",
            long_name: "raw HDMV Presentation Graphic Stream subtitles",
            extensions: "sup",
            mime_types: "application/x-pgs",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let mut buf = data.buf;
        let mut nb_packets = 0;
        while nb_packets < 10 {
            if buf.len() < 10 + 3 {
                break;
            }
            if u16::from_be_bytes([buf[0], buf[1]]) != SUP_PGS_MAGIC {
                return 0;
            }
            let full_packet_size = usize::from(u16::from_be_bytes([buf[11], buf[12]])) + 10 + 3;
            if buf.len() < full_packet_size {
                break;
            }
            buf = &buf[full_packet_size..];
            nb_packets += 1;
        }
        if nb_packets == 0 {
            return 0;
        }
        if nb_packets < 2 {
            return PROBE_SCORE_RETRY / 2;
        }
        if nb_packets < 4 {
            return PROBE_SCORE_RETRY;
        }
        if nb_packets < 10 {
            return PROBE_SCORE_EXTENSION;
        }
        PROBE_SCORE_MAX
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(SupDemuxer::new()))
    }
}

inventory::submit!(&SupDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;

    use super::*;
    use oxmpeg_format::io::IoContext;

    struct MemoryIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl IoContext for MemoryIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let remaining = self.data.len().saturating_sub(self.pos);
            let n = buf.len().min(remaining);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::InvalidArgument)
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let new_pos = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => self.data.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = new_pos.max(0) as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn record(pts: u32, dts: u32, segment: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&SUP_PGS_MAGIC.to_be_bytes());
        out.extend_from_slice(&pts.to_be_bytes());
        out.extend_from_slice(&dts.to_be_bytes());
        out.extend_from_slice(segment);
        out
    }

    fn end_record(pts: u32) -> Vec<u8> {
        record(pts, 0, &[0x80, 0x00, 0x00])
    }

    #[test]
    fn probe_scores_complete_records() {
        let factory = SupDemuxerFactory;
        let one = end_record(90_000);
        let probe = ProbeData {
            filename: "one.sup",
            buf: &one,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_RETRY / 2);

        let mut two = Vec::new();
        for i in 0..2 {
            two.extend_from_slice(&end_record(90_000 * (i + 1)));
        }
        let probe = ProbeData {
            filename: "two.sup",
            buf: &two,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_RETRY);

        let mut four = Vec::new();
        for i in 0..4 {
            four.extend_from_slice(&end_record(90_000 * (i + 1)));
        }
        let probe = ProbeData {
            filename: "four.sup",
            buf: &four,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_EXTENSION);

        let mut ten = Vec::new();
        for i in 0..10 {
            ten.extend_from_slice(&end_record(90_000 * (i + 1)));
        }
        let probe = ProbeData {
            filename: "ten.sup",
            buf: &ten,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX);
    }

    #[test]
    fn probe_rejects_non_pgs_and_truncated_first_record() {
        let factory = SupDemuxerFactory;
        let probe = ProbeData {
            filename: "x.sup",
            buf: b"not a sup file at all",
        };
        assert_eq!(factory.probe(&probe), 0);

        let one = end_record(90_000);
        let probe = ProbeData {
            filename: "short.sup",
            buf: &one[..12],
        };
        assert_eq!(factory.probe(&probe), 0);
    }

    #[test]
    fn read_packets_roundtrip_header_and_segment_bytes() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&record(90_000, 0, &[0x80, 0x00, 0x00]));
        bytes.extend_from_slice(&record(180_000, 1_000, &[0x16, 0x00, 0x02, 0xAA, 0xBB]));
        let mut io = BufferedIo::new(Box::new(MemoryIo {
            data: bytes,
            pos: 0,
        }));
        let mut demuxer = SupDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::SubPgs);
        assert_eq!(
            header.streams[0].codec_params.media_type,
            MediaType::Subtitle
        );
        assert_eq!(header.streams[0].time_base, TIME_BASE);

        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.data.data(), &[0x80, 0x00, 0x00]);
        assert_eq!(pkt.pts, 90_000);
        assert_eq!(pkt.dts, NOPTS_VALUE);
        assert!(pkt.flags.contains(PacketFlags::KEY));

        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.data.data(), &[0x16, 0x00, 0x02, 0xAA, 0xBB]);
        assert_eq!(pkt.pts, 180_000);
        assert_eq!(pkt.dts, 1_000);

        assert!(matches!(demuxer.read_packet(&mut io), Err(Error::Eof)));
    }

    #[test]
    fn bad_magic_is_invalid_data() {
        let mut io = BufferedIo::new(Box::new(MemoryIo {
            data: b"XX000000000000000000".to_vec(),
            pos: 0,
        }));
        let mut demuxer = SupDemuxer::new();
        assert!(matches!(
            demuxer.read_packet(&mut io),
            Err(Error::InvalidData)
        ));
    }
}
