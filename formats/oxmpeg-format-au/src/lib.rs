#![forbid(unsafe_code)]
//! Sun AU (`.au`, `.snd`) demuxer and muxer.
//!
//! The demuxer is a native port of FFmpeg's `au.c`; the muxer writes the
//! inverse layout:
//!
//! ```text
//! ".snd"  u32be 24          header size (no annotations are written)
//!         u32be data size   patched in the trailer when the output is seekable
//!         u32be encoding    Sun codec tag (3 = 16-bit big-endian PCM, ...)
//!         u32be sample rate
//!         u32be channels
//!         <samples>
//! ```
//!
//! Supported PCM encodings: mu-law (1), signed 8-bit (2), 16/24/32-bit
//! big-endian (3/4/5), 32/64-bit big-endian float (6/7) and A-law (27).

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

mod demux;

pub use demux::{AU_UNKNOWN_SIZE, au_tag_to_codec, bits_per_sample, codec_to_au_tag};

// --- AU muxer ---

/// Sun AU muxer state.
struct AuMuxer {
    /// Sound payload bytes written so far.
    data_size: u64,
    /// Index of the audio stream packets are written for.
    audio_stream_index: usize,
}

impl Muxer for AuMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams
            .iter()
            .find(|s| s.codec_params.media_type == MediaType::Audio)
            .ok_or(Error::StreamNotFound)?;
        self.audio_stream_index = stream.index;
        let params = &stream.codec_params;

        let tag = codec_to_au_tag(params.codec_id).ok_or(Error::InvalidArgument)?;
        let channels = params.channel_layout.nb_channels;
        if channels <= 0 || params.sample_rate == 0 {
            return Err(Error::InvalidArgument);
        }

        // au_write_header() in au.c writes AU_UNKNOWN_SIZE; the trailer
        // patches it once the payload length is known.
        io.write_bytes(b".snd")?;
        io.write_u32be(24)?;
        io.write_u32be(AU_UNKNOWN_SIZE)?;
        io.write_u32be(tag)?;
        io.write_u32be(params.sample_rate)?;
        io.write_u32be(channels as u32)?;
        io.flush()?;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if packet.stream_index != self.audio_stream_index {
            return Ok(());
        }
        let data = packet.data.data();
        io.write_bytes(data)?;
        self.data_size += data.len() as u64;
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        io.flush()?;
        if io.is_seekable() {
            let file_size = io.tell()?;
            // au_write_trailer(): patch the data size field.
            io.seek(8)?;
            io.write_u32be(self.data_size as u32)?;
            io.seek(file_size)?;
            io.flush()?;
        }
        Ok(())
    }
}

// --- Muxer factory registration ---

struct AuMuxerFactory;

impl MuxerFactory for AuMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "au",
            long_name: "Sun AU",
            extensions: "au,snd",
            mime_types: "audio/basic",
            flags: OutputFormatFlags::NOTIMESTAMPS,
            audio_codec: CodecId::PcmS16be,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(AuMuxer {
            data_size: 0,
            audio_stream_index: 0,
        }))
    }
}

inventory::submit!(&AuMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::metadata::Metadata;
    use oxmpeg_format::demuxer::Demuxer;
    use oxmpeg_format::io::IoContext;
    use oxmpeg_format::registry::{find_demuxer_by_name, find_muxer_by_name};

    use super::*;

    /// In-memory IoContext shared with the test so written bytes can be read
    /// back by a second context.
    struct MemoryIo {
        shared: Arc<Mutex<Vec<u8>>>,
        pos: usize,
    }

    impl MemoryIo {
        fn new(shared: Arc<Mutex<Vec<u8>>>) -> Self {
            Self { shared, pos: 0 }
        }
    }

    impl IoContext for MemoryIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let shared = self.shared.lock().unwrap();
            let remaining = shared.len().saturating_sub(self.pos);
            let n = buf.len().min(remaining);
            buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let mut shared = self.shared.lock().unwrap();
            let end = self.pos + buf.len();
            if end > shared.len() {
                shared.resize(end, 0);
            }
            shared[self.pos..end].copy_from_slice(buf);
            self.pos = end;
            Ok(buf.len())
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let shared = self.shared.lock().unwrap();
            let new_pos = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => shared.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = new_pos.max(0) as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.shared.lock().unwrap().len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn pcm_stream(codec_id: CodecId) -> Stream {
        let mut params = CodecParameters::new(codec_id, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout = ChannelLayout::stereo();
        Stream::new(0, params)
    }

    /// Mux one packet into memory and return the shared file bytes.
    fn mux(codec_id: CodecId, payload: &[u8]) -> Vec<u8> {
        let shared = Arc::new(Mutex::new(Vec::new()));
        let mut io = BufferedIo::new(Box::new(MemoryIo::new(Arc::clone(&shared))));
        let factory = find_muxer_by_name("au").expect("au muxer registered");
        let mut muxer = factory.create().unwrap();
        muxer
            .write_header(&mut io, &[pcm_stream(codec_id)])
            .unwrap();
        muxer
            .write_packet(&mut io, &Packet::from_slice(payload))
            .unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        shared.lock().unwrap().clone()
    }

    /// Demux a whole in-memory file and return (payload, stream, metadata).
    fn demux(bytes: &[u8]) -> (Vec<u8>, Stream, Metadata) {
        let shared = Arc::new(Mutex::new(bytes.to_vec()));
        let mut io = BufferedIo::new(Box::new(MemoryIo::new(shared)));
        let factory = find_demuxer_by_name("au").expect("au demuxer registered");
        let mut demuxer: Box<dyn Demuxer> = factory.create().unwrap();
        let header = demuxer.read_header(&mut io).unwrap();
        let mut data = Vec::new();
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(packet) => data.extend_from_slice(packet.data.data()),
                Err(Error::Eof) => break,
                Err(e) => panic!("read_packet: {e}"),
            }
        }
        (data, header.streams[0].clone(), header.metadata)
    }

    #[test]
    fn muxer_writes_sun_header_and_patches_size() {
        let payload = [0x12u8, 0x34, 0x56, 0x78, 0x9a, 0xbc];
        let bytes = mux(CodecId::PcmS16be, &payload);

        assert_eq!(&bytes[0..4], b".snd");
        assert_eq!(u32::from_be_bytes(bytes[4..8].try_into().unwrap()), 24);
        assert_eq!(
            u32::from_be_bytes(bytes[8..12].try_into().unwrap()),
            payload.len() as u32
        );
        assert_eq!(u32::from_be_bytes(bytes[12..16].try_into().unwrap()), 3);
        assert_eq!(u32::from_be_bytes(bytes[16..20].try_into().unwrap()), 44100);
        assert_eq!(u32::from_be_bytes(bytes[20..24].try_into().unwrap()), 2);
        assert_eq!(&bytes[24..], &payload[..]);
    }

    #[test]
    fn demuxer_reads_back_muxer_output() {
        for (codec_id, payload) in [
            (CodecId::PcmS16be, vec![0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff]),
            (CodecId::PcmS8, vec![1u8, 2, 3, 250]),
            (CodecId::PcmS24be, vec![9; 12]),
            (CodecId::PcmS32be, vec![7; 16]),
            (CodecId::PcmF32be, vec![0x3f, 0x80, 0, 0]),
            (CodecId::PcmAlaw, vec![0x11; 8]),
            (CodecId::PcmMulaw, vec![0x22; 8]),
        ] {
            let bytes = mux(codec_id, &payload);
            let (data, stream, _) = demux(&bytes);
            assert_eq!(data, payload, "{codec_id:?}");
            assert_eq!(stream.codec_params.codec_id, codec_id, "{codec_id:?}");
            assert_eq!(stream.codec_params.sample_rate, 44100, "{codec_id:?}");
            assert_eq!(
                stream.time_base,
                oxmpeg_core::rational::Rational::new(1, 44100)
            );
        }
    }

    #[test]
    fn demuxer_handles_unknown_data_size() {
        // Header with AU_UNKNOWN_SIZE, as written before the trailer patch.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b".snd");
        bytes.extend_from_slice(&24u32.to_be_bytes());
        bytes.extend_from_slice(&AU_UNKNOWN_SIZE.to_be_bytes());
        bytes.extend_from_slice(&3u32.to_be_bytes());
        bytes.extend_from_slice(&8000u32.to_be_bytes());
        bytes.extend_from_slice(&1u32.to_be_bytes());
        let payload = [0x01u8, 0x02, 0x03, 0x04];
        bytes.extend_from_slice(&payload);

        let (data, stream, _) = demux(&bytes);
        assert_eq!(data, payload);
        assert_eq!(stream.codec_params.channel_layout.nb_channels, 1);
        assert_eq!(stream.duration, 0, "unknown size has no duration");
    }

    #[test]
    fn demuxer_rejects_negative_data_size() {
        // FFmpeg reads `data_size` as a signed 32-bit integer and rejects every
        // negative value except `AU_UNKNOWN_SIZE` (0xFFFFFFFF == -1 as signed);
        // values with the sign bit set must be invalid data, not a huge size.
        for size in [0x80000000u32, 0xFFFF0000u32, 0xFFFFFFFEu32] {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(b".snd");
            bytes.extend_from_slice(&24u32.to_be_bytes());
            bytes.extend_from_slice(&size.to_be_bytes());
            bytes.extend_from_slice(&3u32.to_be_bytes());
            bytes.extend_from_slice(&8000u32.to_be_bytes());
            bytes.extend_from_slice(&1u32.to_be_bytes());

            let shared = Arc::new(Mutex::new(bytes));
            let mut io = BufferedIo::new(Box::new(MemoryIo::new(shared)));
            let factory = find_demuxer_by_name("au").expect("au demuxer registered");
            let mut demuxer = factory.create().unwrap();
            assert!(
                matches!(demuxer.read_header(&mut io), Err(Error::InvalidData)),
                "size 0x{size:08X} should be rejected as invalid data"
            );
        }
    }

    #[test]
    fn demuxer_parses_annotations() {
        let annotation = b"title=Hello\0artist=World\0genre=Rock\0\0\0\0";
        let mut bytes = Vec::new();
        let data_offset = 24 + annotation.len() as u32;
        bytes.extend_from_slice(b".snd");
        bytes.extend_from_slice(&data_offset.to_be_bytes());
        bytes.extend_from_slice(&4u32.to_be_bytes());
        bytes.extend_from_slice(&3u32.to_be_bytes());
        bytes.extend_from_slice(&44100u32.to_be_bytes());
        bytes.extend_from_slice(&2u32.to_be_bytes());
        bytes.extend_from_slice(annotation);
        bytes.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);

        let (data, _, metadata) = demux(&bytes);
        assert_eq!(data, [0xde, 0xad, 0xbe, 0xef]);
        assert_eq!(metadata.get("title"), Some("Hello"));
        assert_eq!(metadata.get("artist"), Some("World"));
        assert_eq!(metadata.get("genre"), Some("Rock"));
    }

    #[test]
    fn demuxer_respects_data_size() {
        let mut bytes = mux(CodecId::PcmS16be, &[1, 2, 3, 4, 5, 6]);
        // Shrink the declared data size to two bytes.
        bytes[8..12].copy_from_slice(&2u32.to_be_bytes());
        let (data, _, _) = demux(&bytes);
        assert_eq!(data, [1, 2]);
    }

    #[test]
    fn demuxer_rejects_bad_magic() {
        let shared = Arc::new(Mutex::new(b"RIFFxxxxxxxxxxxxxxxxxxxxxxxx".to_vec()));
        let mut io = BufferedIo::new(Box::new(MemoryIo::new(shared)));
        let factory = find_demuxer_by_name("au").unwrap();
        let mut demuxer = factory.create().unwrap();
        assert!(matches!(
            demuxer.read_header(&mut io),
            Err(Error::InvalidData)
        ));
    }

    #[test]
    fn probe_scores_sun_files() {
        use oxmpeg_format::demuxer::ProbeData;
        let bytes = mux(CodecId::PcmS16be, &[1, 2, 3, 4]);
        let factory = find_demuxer_by_name("au").unwrap();
        let probe_data = ProbeData {
            filename: "test.au",
            buf: &bytes,
        };
        assert_eq!(factory.probe(&probe_data), 100);
        let probe_data = ProbeData {
            filename: "test.au",
            buf: b"RIFFxxxx",
        };
        assert_eq!(factory.probe(&probe_data), 0);
    }

    #[test]
    fn au_tag_to_codec_maps_g726le_and_g722() {
        // G.726LE encodings 23, 25, 26
        assert_eq!(au_tag_to_codec(23), Some(CodecId::AdpcmG726Le));
        assert_eq!(au_tag_to_codec(25), Some(CodecId::AdpcmG726Le));
        assert_eq!(au_tag_to_codec(26), Some(CodecId::AdpcmG726Le));
        // G.722 encoding 24
        assert_eq!(au_tag_to_codec(24), Some(CodecId::AdpcmG722));
        // Unknown encoding returns None
        assert_eq!(au_tag_to_codec(0), None);
        assert_eq!(au_tag_to_codec(100), None);
    }

    #[test]
    fn codec_to_au_tag_maps_g726le_and_g722() {
        // G.726Le maps back to encoding 23 (default)
        assert_eq!(codec_to_au_tag(CodecId::AdpcmG726Le), Some(23));
        // G.722 maps back to encoding 24
        assert_eq!(codec_to_au_tag(CodecId::AdpcmG722), Some(24));
        // Known PCM codecs also map back (these are the original mappings)
        assert_eq!(codec_to_au_tag(CodecId::PcmS16be), Some(3));
        assert_eq!(codec_to_au_tag(CodecId::PcmMulaw), Some(1));
        // Unknown codecs return None
        assert_eq!(codec_to_au_tag(CodecId::None), None);
    }

    #[test]
    fn bits_per_sample_includes_adpcm_g726le_and_g722() {
        // G.726LE default is 4 bits per sample
        assert_eq!(bits_per_sample(CodecId::AdpcmG726Le), 4);
        // G.722 is 16 bits per sample
        assert_eq!(bits_per_sample(CodecId::AdpcmG722), 16);
        // Other codecs unchanged
        assert_eq!(bits_per_sample(CodecId::PcmS16be), 16);
        assert_eq!(bits_per_sample(CodecId::PcmMulaw), 8);
    }

    #[test]
    fn name_and_from_name_round_trip_for_g726le_and_g722() {
        // Test name() round-trip
        assert_eq!(CodecId::AdpcmG726Le.name(), "adpcm_g726le");
        assert_eq!(CodecId::AdpcmG722.name(), "adpcm_g722");
        // Test from_name() round-trip
        assert_eq!(
            CodecId::from_name("adpcm_g726le"),
            Some(CodecId::AdpcmG726Le)
        );
        assert_eq!(CodecId::from_name("adpcm_g722"), Some(CodecId::AdpcmG722));
    }
}
