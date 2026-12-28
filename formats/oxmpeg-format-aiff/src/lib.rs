#![forbid(unsafe_code)]
//! AIFF / AIFF-C demuxer and muxer.
//!
//! The demuxer is a native port of FFmpeg's `aiffdec.c`; the muxer writes the
//! inverse layout of `aiffenc.c`:
//!
//! ```text
//! FORM <size> AIFF|AIFC
//!   [FVER 4 0xA2805140]                 (AIFC only)
//!   [NAME/AUTH/(c) /ANNO metadata]
//!   COMM <18|24> channels frames bits <80-bit extended rate> [tag pstring-len]
//!   SSND <size> offset blocksize <samples>
//! ```
//!
//! The muxer supports big-endian PCM (8/16/24/32), IEEE float ('fl32'/'fl64'),
//! A-law/mu-law and little-endian 'sowt' PCM through AIFC. The 80-bit extended
//! sample rate is encoded exactly from the integer rate (see `extended`).

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

mod demux;
mod extended;

use extended::encode_sample_rate;

// --- AIFF Muxer ---

/// Codec description for the muxer: sample size plus the AIFF-C compression
/// fourcc (`None` means plain AIFF, like FFmpeg's 'NONE' codec tag).
fn codec_id_to_aiff(codec_id: CodecId) -> Option<(u16, Option<[u8; 4]>)> {
    match codec_id {
        CodecId::PcmS8 => Some((8, None)),
        CodecId::PcmS16be => Some((16, None)),
        CodecId::PcmS24be => Some((24, None)),
        CodecId::PcmS32be => Some((32, None)),
        CodecId::PcmF32be => Some((32, Some(*b"fl32"))),
        CodecId::PcmF64be => Some((64, Some(*b"fl64"))),
        CodecId::PcmAlaw => Some((8, Some(*b"alaw"))),
        CodecId::PcmMulaw => Some((8, Some(*b"ulaw"))),
        CodecId::PcmU8 => Some((8, Some(*b"raw "))),
        CodecId::PcmS16le => Some((16, Some(*b"sowt"))),
        _ => None,
    }
}

/// Writes a metadata string chunk, zero-padded to an even length.
///
/// Mirrors `put_meta()` in aiffenc.c: the size field is the padded length and
/// an odd string is followed by its terminating NUL.
fn write_meta(io: &mut BufferedIo, id: &[u8; 4], value: &str) -> Result<()> {
    let bytes = value.as_bytes();
    let size = (bytes.len() + 1) & !1;
    io.write_bytes(id)?;
    io.write_u32be(size as u32)?;
    io.write_bytes(bytes)?;
    if bytes.len() != size {
        io.write_u8(0)?;
    }
    Ok(())
}

/// AIFF muxer state.
struct AiffMuxer {
    /// Position of the FORM size field.
    form_pos: u64,
    /// Position of the COMM frame-count field.
    frames_pos: u64,
    /// Position of the SSND size field.
    ssnd_pos: u64,
    /// Sound payload bytes written so far.
    data_size: u64,
    /// Block align, used to turn the payload size into a frame count.
    block_align: u32,
    /// Index of the audio stream packets are written for.
    audio_stream_index: usize,
    /// Container metadata collected through `set_metadata`.
    metadata: Metadata,
}

impl Muxer for AiffMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        // AIFF holds a single audio stream; other mapped streams (pictures)
        // are ignored, like FFmpeg's aiff muxer without ID3 writing.
        let stream = streams
            .iter()
            .find(|s| s.codec_params.media_type == MediaType::Audio)
            .ok_or(Error::StreamNotFound)?;
        self.audio_stream_index = stream.index;
        let params: &CodecParameters = &stream.codec_params;

        let (bits, tag) = codec_id_to_aiff(params.codec_id).ok_or(Error::InvalidArgument)?;
        let channels = params.channel_layout.nb_channels;
        if channels <= 0 || params.sample_rate == 0 {
            return Err(Error::InvalidArgument);
        }
        self.block_align = if params.block_align > 0 {
            params.block_align
        } else {
            (u32::from(bits) * channels as u32) >> 3
        };
        if self.block_align == 0 {
            return Err(Error::InvalidArgument);
        }

        let aifc = tag.is_some();

        // FORM AIFF header.
        io.write_bytes(b"FORM")?;
        self.form_pos = io.tell()?;
        io.write_u32be(0)?; // file length placeholder
        io.write_bytes(if aifc { b"AIFC" } else { b"AIFF" })?;

        if aifc {
            // Version chunk.
            io.write_bytes(b"FVER")?;
            io.write_u32be(4)?;
            io.write_u32be(demux::AIFF_C_VERSION1)?;
        }

        for (key, id) in [
            ("title", b"NAME"),
            ("author", b"AUTH"),
            ("copyright", b"(c) "),
            ("comment", b"ANNO"),
        ] {
            if let Some(value) = self.metadata.get(key) {
                let value = value.to_string();
                write_meta(io, id, &value)?;
            }
        }

        // Common chunk.
        io.write_bytes(b"COMM")?;
        io.write_u32be(if aifc { 24 } else { 18 })?;
        io.write_u16be(channels as u16)?;
        self.frames_pos = io.tell()?;
        io.write_u32be(0)?; // number of frames placeholder
        io.write_u16be(bits)?;
        let extended = encode_sample_rate(params.sample_rate).ok_or(Error::InvalidArgument)?;
        io.write_bytes(&extended)?;
        if let Some(tag) = tag {
            io.write_bytes(&tag)?;
            io.write_u16be(0)?; // empty compression name
        }

        // Sound data chunk.
        io.write_bytes(b"SSND")?;
        self.ssnd_pos = io.tell()?;
        io.write_u32be(0)?; // sound data size placeholder
        io.write_u32be(0)?; // data offset
        io.write_u32be(0)?; // block size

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

        // Chunk sizes must be even. The padding byte is part of the file but
        // not of the SSND payload (aiff_write_trailer in aiffenc.c).
        let data_size = self.data_size;
        if !data_size.is_multiple_of(2) {
            io.write_u8(0)?;
        }
        io.flush()?;

        if io.is_seekable() {
            let file_size = io.tell()?;

            // File length.
            io.seek(self.form_pos)?;
            io.write_u32be((file_size - self.form_pos - 4) as u32)?;

            // Number of sample frames.
            io.seek(self.frames_pos)?;
            io.write_u32be((data_size / u64::from(self.block_align)) as u32)?;

            // Sound data chunk size (offset + block size + payload).
            io.seek(self.ssnd_pos)?;
            io.write_u32be((data_size + 8) as u32)?;

            io.flush()?;
            // Leave the writer at the end of the file.
            io.seek(file_size)?;
        }

        Ok(())
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        self.metadata.set(key, value);
        Ok(())
    }
}

// --- Muxer factory registration ---

struct AiffMuxerFactory;

impl MuxerFactory for AiffMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "aiff",
            long_name: "Audio IFF",
            extensions: "aif,aiff,afc,aifc",
            mime_types: "audio/aiff",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::PcmS16be,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(AiffMuxer {
            form_pos: 0,
            frames_pos: 0,
            ssnd_pos: 0,
            data_size: 0,
            block_align: 0,
            audio_stream_index: 0,
            metadata: Metadata::new(),
        }))
    }
}

inventory::submit!(&AiffMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use oxmpeg_core::channel_layout::{Channel, ChannelLayout};
    use oxmpeg_core::error::Error;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_format::demuxer::{Demuxer, DemuxerHeader};
    use oxmpeg_format::id3v2;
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
        let factory = find_muxer_by_name("aiff").expect("aiff muxer registered");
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

    /// Demux a whole in-memory file and return (payload, stream).
    fn demux(bytes: &[u8]) -> (Vec<u8>, Stream) {
        let shared = Arc::new(Mutex::new(bytes.to_vec()));
        let mut io = BufferedIo::new(Box::new(MemoryIo::new(shared)));
        let factory = find_demuxer_by_name("aiff").expect("aiff demuxer registered");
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
    fn muxer_writes_aiff_chunk_layout() {
        let payload = [0x12u8, 0x34, 0x56, 0x78];
        let bytes = mux(CodecId::PcmS16be, &payload);

        assert_eq!(&bytes[0..4], b"FORM");
        assert_eq!(&bytes[8..12], b"AIFF");
        assert_eq!(&bytes[12..16], b"COMM");
        assert_eq!(u32::from_be_bytes(bytes[16..20].try_into().unwrap()), 18);
        assert_eq!(u16::from_be_bytes(bytes[20..22].try_into().unwrap()), 2);
        // 4 payload bytes / 4-byte block = one sample frame.
        assert_eq!(u32::from_be_bytes(bytes[22..26].try_into().unwrap()), 1);
        assert_eq!(u16::from_be_bytes(bytes[26..28].try_into().unwrap()), 16);
        // 44.1 kHz extended rate.
        assert_eq!(
            &bytes[28..38],
            &[0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0][..]
        );
        assert_eq!(&bytes[38..42], b"SSND");
        assert_eq!(u32::from_be_bytes(bytes[42..46].try_into().unwrap()), 12);
        assert_eq!(&bytes[54..], &payload[..]);
        // FORM size covers everything after the size field.
        assert_eq!(
            u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize,
            bytes.len() - 8
        );
    }

    #[test]
    fn muxer_writes_aifc_for_sowt() {
        let payload = [1u8, 2, 3, 4, 5, 6];
        let bytes = mux(CodecId::PcmS16le, &payload);

        assert_eq!(&bytes[8..12], b"AIFC");
        assert_eq!(&bytes[12..16], b"FVER");
        assert_eq!(u32::from_be_bytes(bytes[16..20].try_into().unwrap()), 4);
        assert_eq!(
            u32::from_be_bytes(bytes[20..24].try_into().unwrap()),
            demux::AIFF_C_VERSION1
        );
        assert_eq!(&bytes[24..28], b"COMM");
        assert_eq!(u32::from_be_bytes(bytes[28..32].try_into().unwrap()), 24);
        // Compression fourcc and empty pstring length.
        assert_eq!(&bytes[50..54], b"sowt");
        assert_eq!(&bytes[54..56], &[0, 0]);
    }

    #[test]
    fn demuxer_reads_back_muxer_output() {
        for (codec_id, payload) in [
            (CodecId::PcmS16be, vec![0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff]),
            (CodecId::PcmS16le, vec![1, 2, 3, 4]),
            (CodecId::PcmS24be, vec![9; 12]),
            (CodecId::PcmS32be, vec![7; 16]),
        ] {
            let bytes = mux(codec_id, &payload);
            let (data, stream) = demux(&bytes);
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
    fn demuxer_handles_odd_chunk_padding() {
        // An odd payload forces a pad byte after SSND; the demuxed payload
        // must not include it.
        let payload = [0x11u8, 0x22, 0x33];
        let bytes = mux(CodecId::PcmS16be, &payload);
        assert!(bytes.len().is_multiple_of(2), "AIFF files are word aligned");
        let (data, _) = demux(&bytes);
        assert_eq!(data, payload);
    }

    // ---------------------------------------------------------------------------
    // Issue #404: CHAN layout and ID3v2 metadata chunks are parsed like FFmpeg.
    // ---------------------------------------------------------------------------

    /// Build one AIFF chunk: tag + big-endian size + payload, padded to even.
    fn aiff_chunk(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(tag);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(payload);
        if payload.len() & 1 != 0 {
            out.push(0);
        }
        out
    }

    /// Build a FORM AIFF file from chunks.
    fn form_aiff(chunks: Vec<Vec<u8>>) -> Vec<u8> {
        let mut body = b"AIFF".to_vec();
        for chunk in chunks {
            body.extend_from_slice(&chunk);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"FORM");
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// COMM chunk: `channels` channels, one frame, 16-bit, 44.1 kHz, plain AIFF.
    fn comm_chunk(channels: u16) -> Vec<u8> {
        aiff_chunk(
            b"COMM",
            &[
                (channels >> 8) as u8,
                channels as u8, // channels
                0,
                0,
                0,
                1, // num_frames
                0,
                16, // bits
                0x40,
                0x0e,
                0xac,
                0x44,
                0,
                0,
                0,
                0,
                0,
                0, // 44.1 kHz extended
            ],
        )
    }

    /// SSND chunk with no payload.
    fn ssnd_chunk() -> Vec<u8> {
        aiff_chunk(b"SSND", &[0u8; 8])
    }

    /// ID3v2.4 tag carrying `TIT2` (title) and `TPE1` (artist) text frames.
    fn id3v2_tag() -> Vec<u8> {
        let mut title = vec![0x03u8];
        title.extend_from_slice(b"Hello World");
        let mut artist = vec![0x03u8];
        artist.extend_from_slice(b"Test Artist");
        let mut body = Vec::new();
        for (id, payload) in [
            (b"TIT2".as_slice(), title.as_slice()),
            (b"TPE1".as_slice(), artist.as_slice()),
        ] {
            body.extend_from_slice(id);
            body.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            body.extend_from_slice(&[0u8, 0]);
            body.extend_from_slice(payload);
        }
        let mut tag = Vec::new();
        tag.extend_from_slice(b"ID3");
        tag.push(4); // version
        tag.push(0); // revision
        tag.push(0); // flags
        tag.extend_from_slice(&id3v2::syncsafe_bytes(body.len() as u32));
        tag.extend_from_slice(&body);
        tag
    }

    /// Demux and return the header (for metadata/chapters assertions).
    fn demux_header(bytes: &[u8]) -> DemuxerHeader {
        let shared = Arc::new(Mutex::new(bytes.to_vec()));
        let mut io = BufferedIo::new(Box::new(MemoryIo::new(shared)));
        let factory = find_demuxer_by_name("aiff").expect("aiff demuxer registered");
        let mut demuxer: Box<dyn Demuxer> = factory.create().unwrap();
        demuxer.read_header(&mut io).unwrap()
    }

    #[test]
    fn demuxer_parses_chan_channel_layout() {
        // COMM establishes 6 channels → FFmpeg's default 5.1 (rear surrounds).
        let mut chan = Vec::new();
        chan.extend_from_slice(&0u32.to_be_bytes()); // layout_tag = USE_DESCRIPTIONS
        chan.extend_from_slice(&0u32.to_be_bytes()); // bitmap
        chan.extend_from_slice(&6u32.to_be_bytes()); // num_descriptions
        for &label in &[1u32, 2, 3, 4, 10, 11] {
            // FL, FR, FC, LFE, SL, SR (sides instead of rear surrounds).
            chan.extend_from_slice(&label.to_be_bytes());
            chan.extend_from_slice(&[0u8, 0, 0, 0]); // mChannelFlags
            chan.extend_from_slice(&[0u8; 12]); // mCoordinates[3]
        }
        let bytes = form_aiff(vec![
            comm_chunk(6),
            aiff_chunk(b"CHAN", &chan),
            ssnd_chunk(),
        ]);
        let header = demux_header(&bytes);
        let layout = &header.streams[0].codec_params.channel_layout;
        assert_eq!(layout.nb_channels, 6);
        assert_eq!(
            layout.channels,
            vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::SideLeft,
                Channel::SideRight,
            ],
            "CHAN descriptions must override the COMM default layout"
        );
    }

    #[test]
    fn demuxer_parses_chan_standard_layout_tag() {
        // COMM establishes 6 channels → default 5.1 (rear surrounds).
        // CHAN standard tag MPEG_5_1_A (0x0079_0006) specifies side surrounds.
        let bytes = form_aiff(vec![
            comm_chunk(6),
            aiff_chunk(b"CHAN", &[0x00, 0x79, 0x00, 0x06, 0, 0, 0, 0, 0, 0, 0, 0]),
            ssnd_chunk(),
        ]);
        let header = demux_header(&bytes);
        let layout = &header.streams[0].codec_params.channel_layout;
        assert_eq!(
            layout.channels,
            vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::SideLeft,
                Channel::SideRight,
            ],
            "standard CHAN layout tag must override the COMM default layout"
        );
    }

    #[test]
    fn demuxer_parses_chan_bitmap() {
        // COMM establishes 6 channels → default 5.1 (rear surrounds).
        // CHAN bitmap 0x60F = FL+FR+FC+LFE+SL+SR (sides, not rears).
        let bytes = form_aiff(vec![
            comm_chunk(6),
            aiff_chunk(
                b"CHAN",
                &[0x00, 0x01, 0x00, 0x00, 0, 0, 0x06, 0x0F, 0, 0, 0, 0],
            ),
            ssnd_chunk(),
        ]);
        let header = demux_header(&bytes);
        let layout = &header.streams[0].codec_params.channel_layout;
        assert_eq!(
            layout.channels,
            vec![
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
                Channel::LowFrequency,
                Channel::SideLeft,
                Channel::SideRight,
            ],
            "CHAN bitmap must override the COMM default layout"
        );
    }

    #[test]
    fn demuxer_parses_id3v2_metadata() {
        let bytes = form_aiff(vec![
            comm_chunk(2),
            aiff_chunk(b"ID3 ", &id3v2_tag()),
            ssnd_chunk(),
        ]);
        let header = demux_header(&bytes);
        assert_eq!(header.metadata.get("title"), Some("Hello World"));
        assert_eq!(header.metadata.get("artist"), Some("Test Artist"));
    }
}
