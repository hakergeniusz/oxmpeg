// Native TTA (True Audio) demuxer.
//
// C reference: libavformat/tta.c
//   tta_probe, tta_read_header, tta_read_packet, tta_read_seek
//
// Container layout: a 22-byte "TTA1" header, a seek table (one 32-bit byte
// size per frame plus a CRC-32), then the raw TTA frames. Each frame becomes
// one packet; the packet's PTS is its first sample in the stream time base
// 1/sample_rate.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_EXTENSION,
    ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::id3v2;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::debug;

/// Size of the TTA1 header, also stored verbatim as codec extradata.
const TTA_HEADER_SIZE: usize = 22;

/// One entry of the seek table.
#[derive(Clone, Copy)]
struct IndexEntry {
    /// Absolute file offset of the frame.
    pos: u64,
    /// First sample of the frame (packet PTS in the 1/sample_rate time base).
    timestamp: i64,
    /// Frame size in bytes.
    size: u32,
}

/// TTA demuxer state (FFmpeg's `TTAContext`).
pub struct TtaDemuxer {
    totalframes: u32,
    currentframe: u32,
    frame_size: u32,
    last_frame_size: u32,
    index: Vec<IndexEntry>,
    header_read: bool,
}

impl TtaDemuxer {
    fn new() -> Self {
        Self {
            totalframes: 0,
            currentframe: 0,
            frame_size: 0,
            last_frame_size: 0,
            index: Vec::new(),
            header_read: false,
        }
    }

    /// `ff_index_search_timestamp()` over the seek table: binary search for
    /// `wanted`, returning the last entry at or before it when seeking
    /// backward and the first entry at or after it otherwise.
    fn find_timestamp(&self, wanted: i64, flags: SeekFlags) -> Option<usize> {
        let mut a: i64 = -1;
        let mut b: i64 = self.index.len() as i64;
        while b - a > 1 {
            let m = (a + b) >> 1;
            let timestamp = self.index[m as usize].timestamp;
            if timestamp >= wanted {
                b = m;
            }
            if timestamp <= wanted {
                a = m;
            }
        }
        let m = if flags.contains(SeekFlags::BACKWARD) {
            a
        } else {
            b
        };
        if m < 0 || m >= self.index.len() as i64 {
            None
        } else {
            Some(m as usize)
        }
    }
}

/// CRC-32/ISO-HDLC (reflected 0xEDB88320), the table used by FFmpeg's
/// `av_crc(AV_CRC_32_IEEE_LE, ...)`. The caller supplies the initial value and
/// the final xor, exactly like `av_crc()` callers do.
fn crc32_ieee_le(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc
}

/// Probe score of a buffer that starts with a TTA1 header (`tta_probe`).
fn tta1_score(buf: &[u8]) -> i32 {
    if buf.len() >= 14
        && &buf[0..4] == b"TTA1"
        && matches!(u16::from_le_bytes([buf[4], buf[5]]), 1 | 2)
        && u16::from_le_bytes([buf[6], buf[7]]) > 0
        && u16::from_le_bytes([buf[8], buf[9]]) > 0
        && u32::from_le_bytes([buf[10], buf[11], buf[12], buf[13]]) > 0
    {
        PROBE_SCORE_EXTENSION + 30
    } else {
        0
    }
}

/// Offset just past any leading ID3v2 tags (FFmpeg's
/// `FF_INFMT_FLAG_ID3V2_AUTO`), or 0 when the data does not start with one.
fn id3v2_len(buf: &[u8]) -> usize {
    let mut off = 0usize;
    while buf.len() >= off + id3v2::ID3V2_HEADER_SIZE && &buf[off..off + 3] == b"ID3" {
        let header = &buf[off..];
        let size = id3v2::syncsafe(&header[6..10]) as usize;
        let footer = if header[3] == 4 && header[5] & 0x10 != 0 {
            id3v2::ID3V2_HEADER_SIZE
        } else {
            0
        };
        off += id3v2::ID3V2_HEADER_SIZE + size + footer;
    }
    off
}

/// Consume leading ID3v2 tags from `io`, returning the number of bytes skipped.
fn skip_id3v2(io: &mut BufferedIo) -> Result<u64> {
    let mut skipped = 0u64;
    loop {
        let header = io.read_up_to(id3v2::ID3V2_HEADER_SIZE)?;
        if header.len() < id3v2::ID3V2_HEADER_SIZE || &header[..3] != b"ID3" {
            // Not an ID3v2 tag: put the bytes back for the TTA1 header reader.
            io.prepend(&header);
            return Ok(skipped);
        }
        let size = u64::from(id3v2::syncsafe(&header[6..10]));
        let footer = if header[3] == 4 && header[5] & 0x10 != 0 {
            id3v2::ID3V2_HEADER_SIZE as u64
        } else {
            0
        };
        io.skip(size + footer)?;
        skipped += id3v2::ID3V2_HEADER_SIZE as u64 + size + footer;
    }
}

impl Demuxer for TtaDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // ff_id3v1_read() only reads the trailing tag; leading ID3v2 tags are
        // consumed by the generic layer in FFmpeg (FF_INFMT_FLAG_ID3V2_AUTO).
        skip_id3v2(io)?;

        let mut header = [0u8; TTA_HEADER_SIZE];
        io.read_exact(&mut header)?;

        if &header[0..4] != b"TTA1" {
            return Err(Error::InvalidData);
        }

        let channels = u16::from_le_bytes([header[6], header[7]]);
        let bps = u16::from_le_bytes([header[8], header[9]]);
        let samplerate = u32::from_le_bytes([header[10], header[11], header[12], header[13]]);
        if samplerate == 0 || samplerate > 1_000_000 {
            debug!(samplerate, "tta: nonsense samplerate");
            return Err(Error::InvalidData);
        }

        let nb_samples = u32::from_le_bytes([header[14], header[15], header[16], header[17]]);
        if nb_samples == 0 {
            debug!("tta: invalid number of samples");
            return Err(Error::InvalidData);
        }

        let stored_crc = u32::from_le_bytes([header[18], header[19], header[20], header[21]]);
        let crc = crc32_ieee_le(u32::MAX, &header[..18]) ^ u32::MAX;
        if crc != stored_crc {
            debug!(
                crc = format!("{crc:#010x}"),
                stored = format!("{stored_crc:#010x}"),
                "tta: header CRC error"
            );
            return Err(Error::InvalidData);
        }

        let frame_size = samplerate * 256 / 245;
        let mut last_frame_size = nb_samples % frame_size;
        if last_frame_size == 0 {
            last_frame_size = frame_size;
        }
        let totalframes = nb_samples / frame_size + u32::from(last_frame_size < frame_size);
        if totalframes == 0 || totalframes >= (i32::MAX as u32 - 4) / 4 {
            debug!(totalframes, "tta: totalframes invalid");
            return Err(Error::InvalidData);
        }

        self.frame_size = frame_size;
        self.last_frame_size = last_frame_size;
        self.totalframes = totalframes;

        // The seek table holds one 32-bit size per frame plus its CRC, so the
        // frames start right after it.
        let mut framepos = io.tell()? + 4 * u64::from(totalframes) + 4;
        if let Ok(file_size) = io.size()
            && framepos > file_size
        {
            return Err(Error::InvalidData);
        }

        self.index.reserve_exact(totalframes as usize);
        let mut crc = u32::MAX;
        for i in 0..totalframes {
            let size = io.read_u32le()?;
            crc = crc32_ieee_le(crc, &size.to_le_bytes());
            self.index.push(IndexEntry {
                pos: framepos,
                timestamp: i64::from(i) * i64::from(frame_size),
                size,
            });
            framepos = framepos
                .checked_add(u64::from(size))
                .ok_or(Error::InvalidData)?;
        }
        crc ^= u32::MAX;
        let stored_crc = io.read_u32le()?;
        if crc != stored_crc {
            debug!(
                crc = format!("{crc:#010x}"),
                stored = format!("{stored_crc:#010x}"),
                "tta: seek table CRC error"
            );
            return Err(Error::InvalidData);
        }

        let time_base = Rational::new(1, samplerate as i32);
        let mut params = CodecParameters::new(CodecId::Tta, MediaType::Audio);
        params.sample_rate = samplerate;
        params.channel_layout = ChannelLayout::unspec(i32::from(channels));
        params.bits_per_coded_sample = u32::from(bps);
        params.extradata = header.to_vec();
        params.time_base = time_base;

        let mut stream = Stream::new(0, params);
        stream.time_base = time_base;
        stream.duration = i64::from(nb_samples);

        self.header_read = true;
        debug!(
            channels,
            bps, samplerate, nb_samples, totalframes, "TTA header"
        );

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: Metadata::new(),
            duration: i64::from(nb_samples),
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read || self.currentframe >= self.totalframes {
            return Err(Error::Eof);
        }

        let entry = self.index[self.currentframe as usize];
        let data = io.read_up_to(entry.size as usize)?;
        if data.is_empty() {
            return Err(Error::Eof);
        }

        let mut pkt = Packet::new();
        pkt.data = oxmpeg_core::buffer::Buffer::from_slice(&data);
        pkt.pts = entry.timestamp;
        pkt.dts = entry.timestamp;
        pkt.duration = if self.currentframe + 1 == self.totalframes {
            i64::from(self.last_frame_size)
        } else {
            i64::from(self.frame_size)
        };
        pkt.stream_index = 0;
        pkt.flags = PacketFlags::KEY;
        pkt.pos = entry.pos as i64;

        self.currentframe += 1;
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
            return Err(Error::InvalidArgument);
        }
        let index = self
            .find_timestamp(timestamp, flags)
            .ok_or(Error::InvalidArgument)?;
        io.seek(self.index[index].pos)?;
        self.currentframe = index as u32;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Factory / registration
// ---------------------------------------------------------------------------

struct TtaDemuxerFactory;

impl DemuxerFactory for TtaDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "tta",
            long_name: "TTA (True Audio)",
            extensions: "tta",
            mime_types: "audio/x-tta",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // tta_probe() from libavformat/tta.c, extended to look past leading
        // ID3v2 tags (the tag FFmpeg's generic layer strips for this format).
        let buf = data.buf.get(id3v2_len(data.buf)..).unwrap_or(&[]);
        tta1_score(buf)
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(TtaDemuxer::new()))
    }
}

inventory::submit!(&TtaDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_format::io::FileIo;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn build_tta(channels: u16, bps: u16, rate: u32, nb_samples: u32, sizes: &[u32]) -> Vec<u8> {
        let mut header = Vec::new();
        header.extend_from_slice(b"TTA1");
        header.extend_from_slice(&1u16.to_le_bytes()); // format
        header.extend_from_slice(&channels.to_le_bytes());
        header.extend_from_slice(&bps.to_le_bytes());
        header.extend_from_slice(&rate.to_le_bytes());
        header.extend_from_slice(&nb_samples.to_le_bytes());
        let crc = crc32_ieee_le(u32::MAX, &header) ^ u32::MAX;
        header.extend_from_slice(&crc.to_le_bytes());
        assert_eq!(header.len(), TTA_HEADER_SIZE);

        let mut seek_table = Vec::new();
        let mut crc = u32::MAX;
        for &size in sizes {
            seek_table.extend_from_slice(&size.to_le_bytes());
            crc = crc32_ieee_le(crc, &size.to_le_bytes());
        }
        seek_table.extend_from_slice(&(crc ^ u32::MAX).to_le_bytes());

        let mut out = header;
        out.extend_from_slice(&seek_table);
        for (i, &size) in sizes.iter().enumerate() {
            out.extend(std::iter::repeat_n(i as u8, size as usize));
        }
        out
    }

    fn demux_bytes(bytes: &[u8]) -> (DemuxerHeader, Vec<Packet>, TtaDemuxer) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "oxmpeg_tta_demux_unit_{}_{}.tta",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        let mut io = BufferedIo::new(Box::new(FileIo::open(path.to_str().unwrap()).unwrap()));
        let mut demuxer = TtaDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        let mut packets = Vec::new();
        while let Ok(p) = demuxer.read_packet(&mut io) {
            packets.push(p);
        }
        let _ = std::fs::remove_file(&path);
        (header, packets, demuxer)
    }

    #[test]
    fn probe_matches_ffmpeg() {
        let factory = TtaDemuxerFactory;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"TTA1");
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(&44100u32.to_le_bytes());
        let probe = ProbeData {
            filename: "test.tta",
            buf: &buf,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_EXTENSION + 30);

        // Encrypted TTA still probes; other formats and short buffers do not.
        let mut encrypted = buf.clone();
        encrypted[4..6].copy_from_slice(&2u16.to_le_bytes());
        let probe = ProbeData {
            filename: "test.tta",
            buf: &encrypted,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_EXTENSION + 30);
        let mut bad = buf.clone();
        bad[4..6].copy_from_slice(&3u16.to_le_bytes());
        let probe = ProbeData {
            filename: "test.tta",
            buf: &bad,
        };
        assert_eq!(factory.probe(&probe), 0);
        let probe = ProbeData {
            filename: "test.tta",
            buf: &buf[..10],
        };
        assert_eq!(factory.probe(&probe), 0);
    }

    #[test]
    fn demux_reads_seek_table_and_packets() {
        // 44100 Hz: frame_size = 44100 * 256 / 245 = 46080.
        let frame_size = 44100 * 256 / 245;
        let nb_samples = frame_size * 2 + 100;
        let sizes = [100u32, 50, 7];
        let bytes = build_tta(2, 16, 44100, nb_samples, &sizes);
        let (header, packets, _) = demux_bytes(&bytes);

        assert_eq!(header.streams.len(), 1);
        let params = &header.streams[0].codec_params;
        assert_eq!(params.codec_id, CodecId::Tta);
        assert_eq!(params.sample_rate, 44100);
        assert_eq!(params.channel_layout.nb_channels, 2);
        assert_eq!(params.bits_per_coded_sample, 16);
        assert_eq!(params.extradata.len(), TTA_HEADER_SIZE);
        assert_eq!(header.streams[0].duration, i64::from(nb_samples));
        assert_eq!(header.duration, i64::from(nb_samples));

        assert_eq!(packets.len(), 3);
        let expected_sizes = [100usize, 50, 7];
        for (i, pkt) in packets.iter().enumerate() {
            assert_eq!(pkt.pts, i as i64 * i64::from(frame_size));
            assert_eq!(pkt.dts, pkt.pts);
            assert_eq!(pkt.data.size(), expected_sizes[i]);
            assert!(pkt.flags.contains(PacketFlags::KEY));
        }
        assert_eq!(packets[0].duration, i64::from(frame_size));
        assert_eq!(packets[1].duration, i64::from(frame_size));
        assert_eq!(packets[2].duration, 100);
    }

    #[test]
    fn seek_uses_the_index() {
        let frame_size = 44100 * 256 / 245;
        let bytes = build_tta(1, 16, 44100, frame_size * 3, &[10, 20, 30]);
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "oxmpeg_tta_seek_unit_{}_{}.tta",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, &bytes).unwrap();
        let mut io = BufferedIo::new(Box::new(FileIo::open(path.to_str().unwrap()).unwrap()));
        let mut demuxer = TtaDemuxer::new();
        demuxer.read_header(&mut io).unwrap();

        // Forward seek lands on the first frame at or after the timestamp.
        demuxer
            .seek(&mut io, 0, i64::from(frame_size) + 5, SeekFlags::empty())
            .unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, 2 * i64::from(frame_size));

        // Backward seek lands on the last frame at or before the timestamp.
        demuxer
            .seek(&mut io, 0, i64::from(frame_size) + 5, SeekFlags::BACKWARD)
            .unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, i64::from(frame_size));

        // Seeking before the first timestamp with BACKWARD fails, like -1.
        assert!(demuxer.seek(&mut io, 0, -10, SeekFlags::BACKWARD).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn corrupt_header_crc_is_rejected() {
        let mut bytes = build_tta(2, 16, 44100, 44100, &[10]);
        bytes[18] ^= 0xFF;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "oxmpeg_tta_crc_unit_{}_{}.tta",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, &bytes).unwrap();
        let mut io = BufferedIo::new(Box::new(FileIo::open(path.to_str().unwrap()).unwrap()));
        let mut demuxer = TtaDemuxer::new();
        assert!(demuxer.read_header(&mut io).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
