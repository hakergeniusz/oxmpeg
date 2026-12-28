#![forbid(unsafe_code)]
//! Creative Voice File (`.voc`) demuxer and muxer.
//!
//! The demuxer is a native port of FFmpeg's `vocdec.c` / `voc_packet.c`; the
//! muxer writes the inverse layout of `vocenc.c`:
//!
//! ```text
//! "Creative Voice File\x1A"  u16le 26  u16le 0x0114  u16le check
//! <type:u8> <size:u24le> <payload>
//! ...
//! 0x00
//! ```
//!
//! The first packet emits either a type 9 block (with the exact sample rate)
//! for codec tags above 3, or a type 1 block (time constant) preceded by a
//! type 8 extended block when there is more than one channel. Later packets
//! are type 2 continuation blocks. Supported codecs: unsigned 8-bit PCM,
//! 16-bit little-endian PCM, A-law and mu-law.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

mod demux;

pub use demux::{
    VOC_HEADER_SIZE, VOC_MAGIC, VocType, bits_per_sample, codec_to_voc_tag, voc_tag_to_codec,
};

/// The version stamped into the header (vocenc.c).
const VOC_VERSION: u16 = 0x0114;

/// Write a 24-bit little-endian value, like avio_wl24().
fn write_u24le(io: &mut BufferedIo, value: u32) -> Result<()> {
    io.write_u8(value as u8)?;
    io.write_u8((value >> 8) as u8)?;
    io.write_u8((value >> 16) as u8)?;
    Ok(())
}

// --- VOC muxer ---

/// Creative Voice muxer state.
struct VocMuxer {
    /// Whether the first packet (with its parameter block) was written.
    param_written: bool,
    /// Codec tag chosen from the stream codec.
    codec_tag: u16,
    /// Sample rate of the stream.
    sample_rate: u32,
    /// Channel count of the stream.
    channels: u32,
    /// Bits per coded sample of the stream.
    bits: u32,
    /// Index of the audio stream packets are written for.
    audio_stream_index: usize,
}

impl Muxer for VocMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.len() != 1 || streams[0].codec_params.media_type != MediaType::Audio {
            return Err(Error::PatchwelcomeNotImplemented);
        }
        let stream = &streams[0];
        self.audio_stream_index = stream.index;
        let params = &stream.codec_params;

        self.codec_tag = codec_to_voc_tag(params.codec_id).ok_or(Error::InvalidArgument)?;
        self.sample_rate = params.sample_rate;
        self.channels = params.channel_layout.nb_channels.max(0) as u32;
        self.bits = bits_per_sample(params.codec_id);
        if self.sample_rate == 0 || self.channels == 0 || self.bits == 0 {
            return Err(Error::InvalidArgument);
        }

        // voc_write_header() in vocenc.c.
        io.write_bytes(VOC_MAGIC)?;
        io.write_u16le(VOC_HEADER_SIZE)?;
        io.write_u16le(VOC_VERSION)?;
        io.write_u16le((!VOC_VERSION).wrapping_add(0x1234))?;
        io.flush()?;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if packet.stream_index != self.audio_stream_index {
            return Ok(());
        }
        let data = packet.data.data();
        let len = data.len() as u32;

        if !self.param_written {
            if self.codec_tag > 3 {
                // Type 9: new sound data with the exact sample rate.
                io.write_u8(VocType::NewVoiceData as u8)?;
                write_u24le(io, len + 12)?;
                io.write_u32le(self.sample_rate)?;
                io.write_u8(self.bits as u8)?;
                io.write_u8(self.channels as u8)?;
                io.write_u16le(self.codec_tag)?;
                io.write_u32le(0)?;
            } else {
                let rate_channels = self.sample_rate * self.channels;
                if self.channels > 1 {
                    // Type 8: extended block with the real channel count.
                    io.write_u8(VocType::Extended as u8)?;
                    write_u24le(io, 4)?;
                    let tc = 65536u32 - (256_000_000 + rate_channels / 2) / rate_channels;
                    io.write_u16le(tc as u16)?;
                    io.write_u8(self.codec_tag as u8)?;
                    io.write_u8((self.channels - 1) as u8)?;
                }
                // Type 1: sound data with a time constant.
                io.write_u8(VocType::VoiceData as u8)?;
                write_u24le(io, len + 2)?;
                let tc = 256u32 - (1_000_000 + self.sample_rate / 2) / self.sample_rate;
                io.write_u8(tc as u8)?;
                io.write_u8(self.codec_tag as u8)?;
            }
            self.param_written = true;
        } else {
            io.write_u8(VocType::VoiceDataCont as u8)?;
            write_u24le(io, len)?;
        }

        io.write_bytes(data)?;
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        // voc_write_trailer(): the EOF marker.
        io.write_u8(VocType::Eof as u8)?;
        io.flush()?;
        Ok(())
    }
}

// --- Muxer factory registration ---

struct VocMuxerFactory;

impl MuxerFactory for VocMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "voc",
            long_name: "Creative Voice",
            extensions: "voc",
            mime_types: "audio/x-voc",
            flags: OutputFormatFlags::NOTIMESTAMPS,
            audio_codec: CodecId::PcmS16le,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(VocMuxer {
            param_written: false,
            codec_tag: 0,
            sample_rate: 0,
            channels: 0,
            bits: 0,
            audio_stream_index: 0,
        }))
    }
}

inventory::submit!(&VocMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::media_type::MediaType;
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

    fn pcm_stream(codec_id: CodecId, channels: i32) -> Stream {
        let mut params = CodecParameters::new(codec_id, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout = if channels == 1 {
            ChannelLayout::mono()
        } else {
            ChannelLayout::stereo()
        };
        Stream::new(0, params)
    }

    /// Mux one or more packets into memory and return the file bytes.
    fn mux(codec_id: CodecId, channels: i32, payloads: &[&[u8]]) -> Vec<u8> {
        let shared = Arc::new(Mutex::new(Vec::new()));
        let mut io = BufferedIo::new(Box::new(MemoryIo::new(Arc::clone(&shared))));
        let factory = find_muxer_by_name("voc").expect("voc muxer registered");
        let mut muxer = factory.create().unwrap();
        muxer
            .write_header(&mut io, &[pcm_stream(codec_id, channels)])
            .unwrap();
        for payload in payloads {
            muxer
                .write_packet(&mut io, &Packet::from_slice(payload))
                .unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        shared.lock().unwrap().clone()
    }

    /// Demux a whole in-memory file and return (payload, stream).
    fn demux(bytes: &[u8]) -> (Vec<u8>, Stream) {
        let shared = Arc::new(Mutex::new(bytes.to_vec()));
        let mut io = BufferedIo::new(Box::new(MemoryIo::new(shared)));
        let factory = find_demuxer_by_name("voc").expect("voc demuxer registered");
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
        (data, header.streams[0].clone())
    }

    #[test]
    fn muxer_writes_voc_header() {
        let bytes = mux(CodecId::PcmS16le, 2, &[&[1, 2, 3, 4]]);
        assert_eq!(&bytes[0..20], VOC_MAGIC);
        assert_eq!(u16::from_le_bytes(bytes[20..22].try_into().unwrap()), 26);
        assert_eq!(
            u16::from_le_bytes(bytes[22..24].try_into().unwrap()),
            0x0114
        );
        assert_eq!(
            u16::from_le_bytes(bytes[24..26].try_into().unwrap()),
            (!0x0114u16).wrapping_add(0x1234)
        );
        // Type 9 block with the exact rate, channels and tag.
        assert_eq!(bytes[26], VocType::NewVoiceData as u8);
        assert_eq!(
            u32::from_le_bytes([bytes[27], bytes[28], bytes[29], 0]),
            4 + 12
        );
        assert_eq!(u32::from_le_bytes(bytes[30..34].try_into().unwrap()), 44100);
        assert_eq!(bytes[34], 16);
        assert_eq!(bytes[35], 2);
        assert_eq!(u16::from_le_bytes(bytes[36..38].try_into().unwrap()), 4);
        assert_eq!(&bytes[42..46], &[1, 2, 3, 4]);
        assert_eq!(bytes[46], VocType::Eof as u8);
    }

    #[test]
    fn muxer_writes_extended_block_for_multichannel_u8() {
        let bytes = mux(CodecId::PcmU8, 2, &[&[9u8, 8, 7][..]]);
        assert_eq!(bytes[26], VocType::Extended as u8);
        assert_eq!(bytes[27], 4, "extended block size");
        assert_eq!(bytes[33], 1, "channels - 1");
        assert_eq!(bytes[34], VocType::VoiceData as u8);
        assert_eq!(bytes[35], 3 + 2, "voice block size");
    }

    #[test]
    fn demuxer_reads_back_muxer_output() {
        for (codec_id, channels, payload) in [
            (CodecId::PcmU8, 1, vec![1u8, 2, 3, 250]),
            (CodecId::PcmU8, 2, vec![4u8, 5, 6, 7]),
            (
                CodecId::PcmS16le,
                2,
                vec![0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff],
            ),
            (CodecId::PcmAlaw, 1, vec![0x11; 8]),
            (CodecId::PcmMulaw, 1, vec![0x22; 8]),
        ] {
            let bytes = mux(codec_id, channels, &[&payload]);
            let (data, stream) = demux(&bytes);
            assert_eq!(data, payload, "{codec_id:?}/{channels}");
            assert_eq!(stream.codec_params.codec_id, codec_id, "{codec_id:?}");
            assert_eq!(
                stream.codec_params.channel_layout.nb_channels, channels,
                "{codec_id:?}"
            );
            if codec_id != CodecId::PcmU8 {
                // Type 9 stores the exact rate; type 1/8 time constants are lossy.
                assert_eq!(stream.codec_params.sample_rate, 44100, "{codec_id:?}");
            }
            assert_eq!(
                stream.time_base,
                oxmpeg_core::rational::Rational::new(1, stream.codec_params.sample_rate as i32)
            );
        }
    }

    #[test]
    fn demuxer_joins_continuation_blocks() {
        let first = vec![0x10u8; 100];
        let second = vec![0x20u8; 100];
        let bytes = mux(CodecId::PcmS16le, 1, &[&first, &second]);
        let (data, _) = demux(&bytes);
        let mut expected = first;
        expected.extend_from_slice(&second);
        assert_eq!(data, expected);
    }

    #[test]
    fn demuxer_caps_packets_at_2048_bytes() {
        // One big block is served as several 2048-byte packets.
        let payload = vec![0x5au8; 5000];
        let bytes = mux(CodecId::PcmU8, 1, &[&payload]);
        let (data, _) = demux(&bytes);
        assert_eq!(data, payload);
    }

    #[test]
    fn probe_scores_voc_files() {
        use oxmpeg_format::demuxer::ProbeData;
        let bytes = mux(CodecId::PcmS16le, 1, &[&[0u8; 4]]);
        let factory = find_demuxer_by_name("voc").unwrap();
        let probe_data = ProbeData {
            filename: "test.voc",
            buf: &bytes,
        };
        assert_eq!(factory.probe(&probe_data), 100);
        let probe_data = ProbeData {
            filename: "test.voc",
            buf: b"RIFFxxxx",
        };
        assert_eq!(factory.probe(&probe_data), 0);
    }

    #[test]
    fn demuxer_rejects_bad_magic() {
        let shared = Arc::new(Mutex::new(b"RIFFxxxxxxxxxxxxxxxxxxxxxxxxxx".to_vec()));
        let mut io = BufferedIo::new(Box::new(MemoryIo::new(shared)));
        let factory = find_demuxer_by_name("voc").unwrap();
        let mut demuxer = factory.create().unwrap();
        assert!(matches!(
            demuxer.read_header(&mut io),
            Err(Error::InvalidData)
        ));
    }

    fn voc_header() -> Vec<u8> {
        let mut out = VOC_MAGIC.to_vec();
        out.extend_from_slice(&26u16.to_le_bytes());
        out.extend_from_slice(&0x0114u16.to_le_bytes());
        out.extend_from_slice(&((!0x0114u16).wrapping_add(0x1234)).to_le_bytes());
        out
    }

    #[test]
    fn voc_codec_tag_mapping_matches_ffmpeg() {
        // ff_voc_codec_tags in FFmpeg voc.c
        let cases = [
            (0x00u16, CodecId::PcmU8),
            (0x01, CodecId::AdpcmSbpro4),
            (0x02, CodecId::AdpcmSbpro3),
            (0x03, CodecId::AdpcmSbpro2),
            (0x04, CodecId::PcmS16le),
            (0x06, CodecId::PcmAlaw),
            (0x07, CodecId::PcmMulaw),
            (0x0200, CodecId::AdpcmCt),
        ];
        for (tag, codec) in cases {
            assert_eq!(voc_tag_to_codec(tag), Some(codec), "tag 0x{tag:04x}");
            assert_eq!(codec_to_voc_tag(codec), Some(tag), "codec {codec:?}");
        }
        assert_eq!(voc_tag_to_codec(0x05), None);
        assert_eq!(voc_tag_to_codec(0xFFFF), None);
    }

    #[test]
    fn demuxer_reads_type9_adpcm_ct_wide_tag() {
        // Type 9 carries a 16-bit codec tag, so 0x0200 (ADPCM_CT) must round-trip.
        let payload = [0x10u8, 0x20, 0x30, 0x40];
        let mut bytes = voc_header();
        bytes.push(VocType::NewVoiceData as u8);
        let size = (payload.len() as u32 + 12).to_le_bytes();
        bytes.extend_from_slice(&size[..3]);
        bytes.extend_from_slice(&11025u32.to_le_bytes()); // sample rate
        bytes.push(4); // bits per coded sample
        bytes.push(1); // channels
        bytes.extend_from_slice(&0x0200u16.to_le_bytes()); // ADPCM_CT
        bytes.extend_from_slice(&0u32.to_le_bytes()); // reserved
        bytes.extend_from_slice(&payload);
        bytes.push(VocType::Eof as u8);

        let (data, stream) = demux(&bytes);
        assert_eq!(data, payload);
        assert_eq!(stream.codec_params.codec_id, CodecId::AdpcmCt);
        assert_eq!(stream.codec_params.sample_rate, 11025);
        assert_eq!(stream.codec_params.channel_layout.nb_channels, 1);
        assert_eq!(stream.codec_params.bits_per_coded_sample, 4);
    }

    #[test]
    fn demuxer_reads_type1_sbpro_tags() {
        // Type 1 stores the codec tag as a single byte.
        let cases = [
            (0x01u8, CodecId::AdpcmSbpro4, 4u32),
            (0x02, CodecId::AdpcmSbpro3, 3),
            (0x03, CodecId::AdpcmSbpro2, 2),
        ];
        for (tag, codec, bits) in cases {
            let payload = [0xAAu8, 0x55, 0xAA, 0x55];
            let mut bytes = voc_header();
            bytes.push(VocType::VoiceData as u8);
            let size = (payload.len() as u32 + 2).to_le_bytes();
            bytes.extend_from_slice(&size[..3]);
            // time constant for 11025 Hz: 256 - 1000000/11025 = 256 - 90 = 166
            bytes.push(166);
            bytes.push(tag);
            bytes.extend_from_slice(&payload);
            bytes.push(VocType::Eof as u8);

            let (data, stream) = demux(&bytes);
            assert_eq!(data, payload, "tag 0x{tag:02x}");
            assert_eq!(stream.codec_params.codec_id, codec, "tag 0x{tag:02x}");
            assert_eq!(
                stream.codec_params.bits_per_coded_sample, bits,
                "tag 0x{tag:02x}"
            );
            assert_eq!(
                stream.codec_params.channel_layout.nb_channels, 1,
                "tag 0x{tag:02x}"
            );
        }
    }

    #[test]
    fn muxer_round_trips_sbpro_and_ct_tags() {
        // Container-level round-trip: demuxer reads back the raw payload and codec
        // params. No ADPCM decoder exists in oxmpeg for these codecs yet; this
        // verifies tag mapping, bits-per-sample, and block layout only.
        for (codec_id, channels, payload) in [
            (CodecId::AdpcmSbpro4, 1, vec![0x11u8; 16]),
            (CodecId::AdpcmSbpro3, 1, vec![0x22u8; 16]),
            (CodecId::AdpcmSbpro2, 1, vec![0x33u8; 16]),
            (CodecId::AdpcmCt, 1, vec![0x44u8; 16]),
        ] {
            let bytes = mux(codec_id, channels, &[&payload]);
            let (data, stream) = demux(&bytes);
            assert_eq!(data, payload, "{codec_id:?}");
            assert_eq!(stream.codec_params.codec_id, codec_id, "{codec_id:?}");
            assert_eq!(
                stream.codec_params.channel_layout.nb_channels, channels,
                "{codec_id:?}"
            );
            let expected_bits = bits_per_sample(codec_id);
            assert_eq!(
                stream.codec_params.bits_per_coded_sample, expected_bits,
                "{codec_id:?}"
            );
        }
    }

    #[test]
    fn demuxer_reads_zero_size_voice_data_to_eof() {
        // A type-1 block with size 0 means "the rest of the file is the
        // payload", matching ff_voc_get_packet() falling back to
        // filesize - avio_tell(pb).
        let payload = [0x11u8, 0x22, 0x33, 0x44];
        let mut bytes = voc_header();
        bytes.push(VocType::VoiceData as u8);
        bytes.extend_from_slice(&0u32.to_le_bytes()[..3]); // size = 0
        bytes.push(166); // time constant for ~11 kHz
        bytes.push(0x04); // PCM_S16le
        bytes.extend_from_slice(&payload);
        // No EOF marker: the zero-size block runs to the end of the file.

        let (data, stream) = demux(&bytes);
        assert_eq!(data, payload);
        assert_eq!(stream.codec_params.codec_id, CodecId::PcmS16le);
    }

    #[test]
    fn demuxer_reads_zero_size_continuation_to_eof() {
        // A zero-size VoiceDataCont continuation block reads to EOF.
        let first = [0x10u8; 4];
        let second = [0x20u8; 3];
        let mut bytes = voc_header();
        // First sound block establishes the stream, sized normally.
        bytes.push(VocType::VoiceData as u8);
        let size = (2u32 + first.len() as u32).to_le_bytes();
        bytes.extend_from_slice(&size[..3]);
        bytes.push(166);
        bytes.push(0x04);
        bytes.extend_from_slice(&first);
        // Continuation block with size 0: the rest of the file is its payload.
        bytes.push(VocType::VoiceDataCont as u8);
        bytes.extend_from_slice(&0u32.to_le_bytes()[..3]); // size = 0
        bytes.extend_from_slice(&second);

        let (data, _) = demux(&bytes);
        let mut expected = first.to_vec();
        expected.extend_from_slice(&second);
        assert_eq!(data, expected);
    }
}
