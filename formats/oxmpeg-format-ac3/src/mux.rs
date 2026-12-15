#![forbid(unsafe_code)]
//! Raw AC-3 / E-AC-3 muxer.
//!
//! Mirrors FFmpeg's `ff_ac3_muxer` and `ff_eac3_muxer` (libavformat/rawenc.c):
//! no header, no trailer, every packet is written verbatim (`ff_raw_write_packet`)
//! and timestamps are ignored (`AVFMT_NOTIMESTAMPS`).

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

/// Passthrough muxer for raw AC-3 or E-AC-3 packets.
///
/// `expected` is the codec id the muxer accepts, like FFmpeg's
/// `FF_OFMT_FLAG_ONLY_DEFAULT_CODECS` restriction of each raw muxer to its
/// own audio codec.
#[derive(Debug)]
pub struct Ac3Muxer {
    expected: CodecId,
    header_written: bool,
}

impl Ac3Muxer {
    /// Create a muxer accepting `expected` ([`CodecId::Ac3`] or
    /// [`CodecId::Eac3`]).
    pub fn new(expected: CodecId) -> Self {
        Self {
            expected,
            header_written: false,
        }
    }
}

impl Muxer for Ac3Muxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        if stream.codec_params.codec_id != self.expected {
            return Err(Error::InvalidArgument);
        }
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::InvalidArgument);
        }
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        io.write_all(data)
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        io.flush()
    }
}

/// Raw AC-3 muxer factory (FFmpeg's `ff_ac3_muxer`).
struct Ac3MuxerFactory;

impl MuxerFactory for Ac3MuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "ac3",
            long_name: "raw AC-3",
            extensions: "ac3",
            mime_types: "audio/x-ac3",
            flags: OutputFormatFlags::NOTIMESTAMPS,
            audio_codec: CodecId::Ac3,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Ac3Muxer::new(CodecId::Ac3)))
    }
}

inventory::submit!(&Ac3MuxerFactory as &dyn MuxerFactory);

/// Raw E-AC-3 muxer factory (FFmpeg's `ff_eac3_muxer`).
struct Eac3MuxerFactory;

impl MuxerFactory for Eac3MuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "eac3",
            long_name: "raw E-AC-3",
            extensions: "eac3,ec3",
            mime_types: "audio/x-eac3",
            flags: OutputFormatFlags::NOTIMESTAMPS,
            audio_codec: CodecId::Eac3,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Ac3Muxer::new(CodecId::Eac3)))
    }
}

inventory::submit!(&Eac3MuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;

    /// In-memory `IoContext` so the tests do not touch the filesystem.
    struct VecIo {
        data: Vec<u8>,
        pos: u64,
    }

    impl IoContext for VecIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let start = (self.pos as usize).min(self.data.len());
            let available = &self.data[start..];
            let n = available.len().min(buf.len());
            buf[..n].copy_from_slice(&available[..n]);
            self.pos += n as u64;
            Ok(n)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let start = self.pos as usize;
            if self.data.len() < start + buf.len() {
                self.data.resize(start + buf.len(), 0);
            }
            self.data[start..start + buf.len()].copy_from_slice(buf);
            self.pos += buf.len() as u64;
            Ok(buf.len())
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            self.pos = match pos {
                SeekFrom::Start(offset) => offset,
                SeekFrom::Current(_) | SeekFrom::End(_) => return Err(Error::InvalidData),
            };
            Ok(self.pos)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn stream(codec_id: CodecId) -> Stream {
        let params = CodecParameters::new(codec_id, MediaType::Audio);
        Stream::new(0, params)
    }

    fn mux(codec_id: CodecId, packets: &[&[u8]]) -> Vec<u8> {
        let mut muxer = Ac3Muxer::new(codec_id);
        let mut io = BufferedIo::new(Box::new(VecIo {
            data: Vec::new(),
            pos: 0,
        }));
        muxer.write_header(&mut io, &[stream(codec_id)]).unwrap();
        for data in packets {
            muxer
                .write_packet(&mut io, &Packet::from_slice(data))
                .unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.seek(0).unwrap();
        let mut all = Vec::new();
        loop {
            let chunk = io.read_up_to(4096).unwrap();
            if chunk.is_empty() {
                break;
            }
            all.extend_from_slice(&chunk);
        }
        all
    }

    #[test]
    fn writes_packets_verbatim() {
        let a = [0x0b, 0x77, 0x01, 0x02];
        let b = [0x0b, 0x77, 0x03];
        let out = mux(CodecId::Ac3, &[&a, &b]);
        assert_eq!(out, [a.as_slice(), b.as_slice()].concat());
    }

    #[test]
    fn rejects_a_mismatched_codec() {
        let mut muxer = Ac3Muxer::new(CodecId::Ac3);
        let mut io = BufferedIo::new(Box::new(VecIo {
            data: Vec::new(),
            pos: 0,
        }));
        assert!(matches!(
            muxer.write_header(&mut io, &[stream(CodecId::Eac3)]),
            Err(Error::InvalidArgument)
        ));
    }

    #[test]
    fn rejects_a_packet_before_the_header() {
        let mut muxer = Ac3Muxer::new(CodecId::Ac3);
        let mut io = BufferedIo::new(Box::new(VecIo {
            data: Vec::new(),
            pos: 0,
        }));
        assert!(matches!(
            muxer.write_packet(&mut io, &Packet::from_slice(&[0x0b, 0x77])),
            Err(Error::InvalidArgument)
        ));
    }

    #[test]
    fn skips_empty_packets() {
        let out = mux(CodecId::Ac3, &[&[], &[0x0b, 0x77]]);
        assert_eq!(out, [0x0b, 0x77]);
    }

    #[test]
    fn descriptors_match_ffmpeg_raw_formats() {
        let ac3 = Ac3MuxerFactory.descriptor();
        assert_eq!(ac3.name, "ac3");
        assert_eq!(ac3.extensions, "ac3");
        assert_eq!(ac3.audio_codec, CodecId::Ac3);
        assert!(ac3.flags.contains(OutputFormatFlags::NOTIMESTAMPS));

        let eac3 = Eac3MuxerFactory.descriptor();
        assert_eq!(eac3.name, "eac3");
        assert_eq!(eac3.extensions, "eac3,ec3");
        assert_eq!(eac3.audio_codec, CodecId::Eac3);
    }
}
