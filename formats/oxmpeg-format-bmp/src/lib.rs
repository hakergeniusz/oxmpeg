#![forbid(unsafe_code)]
//! BMP still-image format for oxmpeg: `bmp` demuxer and muxer.
//!
//! Mirrors FFmpeg's `bmp_pipe` image demuxer / `bmp` image2-style muxer
//! pairing: one packet is one complete BMP file. The muxer writes packet
//! bytes verbatim (the BMP encoder emits whole files) and accepts exactly one
//! packet; a second packet is an error rather than a corrupt concatenated
//! file.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::{DemuxerFactory, MuxerFactory};
use tracing::debug;

/// `BM` magic followed by a plausible information-header size, matching
/// FFmpeg's `bmp_probe` in libavformat/img2dec.c.
fn probe_score(buf: &[u8]) -> i32 {
    if buf.len() < 18 || &buf[0..2] != b"BM" {
        return 0;
    }
    let ihsize = u32::from_le_bytes([buf[14], buf[15], buf[16], buf[17]]);
    if !(12..=255).contains(&ihsize) {
        return 0;
    }
    if buf[6..10].iter().all(|&b| b == 0) {
        // Reserved field zero: a real file rather than a random BM blob.
        PROBE_SCORE_MAX
    } else {
        PROBE_SCORE_MAX / 4
    }
}

// ---------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------

struct BmpDemuxer {
    packet: Vec<u8>,
    delivered: bool,
}

impl BmpDemuxer {
    fn new() -> Self {
        Self {
            packet: Vec::new(),
            delivered: false,
        }
    }
}

impl Demuxer for BmpDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // A BMP file is a single packet: consume the whole input now and hand
        // it out in read_packet.
        let mut all: Vec<u8> = Vec::new();
        loop {
            let chunk = io.read_up_to(64 * 1024)?;
            if chunk.is_empty() {
                break;
            }
            all.extend_from_slice(&chunk);
        }
        let header = oxmpeg_codec_bmp::parse_header(&all)?;
        debug!(
            width = header.width,
            height = header.height,
            depth = header.depth,
            ?header.pixel_format,
            "bmp: header"
        );
        self.packet = all;
        self.delivered = false;

        let mut params = CodecParameters::new(CodecId::Bmp, MediaType::Video);
        params.width = header.width;
        params.height = header.height;
        params.pixel_format = header.pixel_format;
        params.bits_per_coded_sample = header.depth;
        params.time_base = Rational::new(1, 25);
        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 25);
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
        pkt.flags |= oxmpeg_core::packet::PacketFlags::KEY;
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

struct BmpDemuxerFactory;

impl DemuxerFactory for BmpDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "bmp",
            long_name: "BMP (Windows and OS/2 bitmap)",
            extensions: "bmp,dib",
            mime_types: "image/bmp",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        probe_score(data.buf)
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(BmpDemuxer::new()))
    }
}

inventory::submit!(&BmpDemuxerFactory as &dyn DemuxerFactory);

// ---------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------

struct BmpMuxer {
    written: bool,
}

impl Muxer for BmpMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }
        if streams[0].codec_params.codec_id != CodecId::Bmp {
            return Err(Error::InvalidArgument
                .with_context("bmp: muxer requires the bmp codec (re-encode, no stream copy)"));
        }
        // No file header: each packet already is a complete BMP file.
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if self.written {
            return Err(Error::InvalidArgument
                .with_context("bmp: muxer writes a single image; got a second packet"));
        }
        self.written = true;
        io.write_bytes(packet.data.data())?;
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        io.flush()
    }
}

struct BmpMuxerFactory;

impl MuxerFactory for BmpMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "bmp",
            long_name: "BMP (Windows and OS/2 bitmap)",
            extensions: "bmp,dib",
            mime_types: "image/bmp",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::None,
            video_codec: CodecId::Bmp,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(BmpMuxer { written: false }))
    }
}

inventory::submit!(&BmpMuxerFactory as &dyn MuxerFactory);
