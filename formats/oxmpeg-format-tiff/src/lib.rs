#![forbid(unsafe_code)]
//! TIFF still-image demuxer for oxmpeg.
//!
//! TIFF has no dedicated FFmpeg demuxer: `image2` handles it through
//! `tiff_probe` (libavformat/img2dec.c), which only checks the byte-order
//! magic. This demuxer mirrors that: one TIFF file is one packet carrying
//! the whole file, tagged `CodecId::Tiff`. Header fields come from a
//! best-effort first-IFD sniff in the codec crate.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec_tiff::{TIFF_MAGIC_BE, TIFF_MAGIC_LE, probe_image_info};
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
use tracing::debug;

/// FFmpeg's image2 demuxer defaults to 25 fps for a single still image.
const TIME_BASE: Rational = Rational::new(1, 25);

struct TiffDemuxer {
    packet: Vec<u8>,
    delivered: bool,
}

impl TiffDemuxer {
    fn new() -> Self {
        Self {
            packet: Vec::new(),
            delivered: false,
        }
    }
}

impl Demuxer for TiffDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // A TIFF file is a single packet: read the whole input now.
        let mut all: Vec<u8> = Vec::new();
        loop {
            let chunk = io.read_up_to(64 * 1024)?;
            if chunk.is_empty() {
                break;
            }
            all.extend_from_slice(&chunk);
        }
        if !has_tiff_magic(&all) {
            return Err(Error::InvalidData.with_context("tiff: missing TIFF magic"));
        }
        let (width, height, pixel_format) = match probe_image_info(&all) {
            Some(info) => (info.width, info.height, info.pixel_format),
            None => (0, 0, PixelFormat::None),
        };
        debug!(width, height, ?pixel_format, "tiff: header");
        self.packet = all;
        self.delivered = false;

        let mut params = CodecParameters::new(CodecId::Tiff, MediaType::Video);
        params.width = width;
        params.height = height;
        params.pixel_format = pixel_format;
        params.time_base = TIME_BASE;
        let mut stream = Stream::new(0, params);
        stream.time_base = TIME_BASE;
        stream.duration = 1;
        stream.nb_frames = 1;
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
        if self.delivered || self.packet.is_empty() {
            return Err(Error::Eof);
        }
        self.delivered = true;
        let mut pkt = Packet::from_slice(&self.packet);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.flags |= PacketFlags::KEY;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        _stream_index: usize,
        _timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        // Single-packet format: rewinding redelivers the packet.
        self.delivered = false;
        Ok(())
    }
}

fn has_tiff_magic(buf: &[u8]) -> bool {
    buf.len() >= 4 && (buf[..4] == TIFF_MAGIC_LE || buf[..4] == TIFF_MAGIC_BE)
}

struct TiffDemuxerFactory;

impl DemuxerFactory for TiffDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "tiff",
            long_name: "TIFF image",
            extensions: "tif,tiff",
            mime_types: "image/tiff",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        if has_tiff_magic(data.buf) {
            PROBE_SCORE_MAX
        } else if data.filename.ends_with(".tif") || data.filename.ends_with(".tiff") {
            PROBE_SCORE_EXTENSION
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(TiffDemuxer::new()))
    }
}

inventory::submit!(&TiffDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;

    fn le_header(ifd_offset: u32) -> Vec<u8> {
        let mut v = vec![b'I', b'I', 42, 0];
        v.extend_from_slice(&ifd_offset.to_le_bytes());
        v
    }

    fn probe(buf: &[u8], filename: &str) -> i32 {
        TiffDemuxerFactory.probe(&ProbeData { filename, buf })
    }

    #[test]
    fn probes_both_byte_orders() {
        assert_eq!(probe(b"II*\0\x08\0\0\0", "x.bin"), PROBE_SCORE_MAX);
        assert_eq!(probe(b"MM\0*\0\0\0\x08", "x.bin"), PROBE_SCORE_MAX);
        assert_eq!(probe(b"not a tiff at all", "x.bin"), 0);
    }

    #[test]
    fn extension_fallback_needs_magic_absent() {
        assert_eq!(probe(b"junk", "image.tif"), PROBE_SCORE_EXTENSION);
        assert_eq!(probe(b"junk", "image.tiff"), PROBE_SCORE_EXTENSION);
        assert_eq!(probe(b"junk", "image.png"), 0);
    }

    #[test]
    fn demuxes_a_whole_file_as_one_packet() {
        use oxmpeg_format::io::{BufferedIo, FileIo};

        // Minimal little-endian TIFF: one IFD with a single Width entry.
        let mut file = le_header(8);
        file.extend_from_slice(&1u16.to_le_bytes()); // one entry
        file.extend_from_slice(&0x100u16.to_le_bytes()); // Width
        file.extend_from_slice(&3u16.to_le_bytes()); // SHORT
        file.extend_from_slice(&1u32.to_le_bytes()); // count
        file.extend_from_slice(&16u16.to_le_bytes()); // value 16
        file.extend_from_slice(&0u16.to_le_bytes()); // pad
        file.extend_from_slice(&0u32.to_le_bytes()); // next IFD

        let dir = std::env::temp_dir().join("oxmpeg-tiff-demux-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("one.tif");
        std::fs::write(&path, &file).unwrap();

        let mut io = BufferedIo::new(Box::new(FileIo::open(path.to_str().unwrap()).unwrap()));
        let mut demuxer = TiffDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Tiff);
        assert_eq!(header.streams[0].codec_params.width, 16);
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.data.data(), &file[..]);
        assert!(matches!(demuxer.read_packet(&mut io), Err(Error::Eof)));
        // seek rewinds and redelivers
        demuxer.seek(&mut io, 0, 0, SeekFlags::BACKWARD).unwrap();
        assert!(demuxer.read_packet(&mut io).is_ok());
        std::fs::remove_file(&path).ok();
    }
}
