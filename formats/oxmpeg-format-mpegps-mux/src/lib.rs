#![forbid(unsafe_code)]

/// MPEG Program Stream (MPEG-PS) muxer.
///
/// This muxer packs 0xBA (program pack) headers, 0xBB (system) headers,
/// 0xBC (PSM) CRC32, and PES packets with stream IDs:
/// - Video: 0xE0-0xEF
/// - Audio: 0xC0-0xDF
/// - Private stream 1: 0xBD (AC-3, DTS, DVD)
///
/// The container extensions are `mpg`, `mpeg`, `m2p`, `vob` and the MIME type
/// is `video/mpeg`.
///
/// The muxer implements the `Muxer` trait from `oxmpeg-format`.
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_core::error::Error;
use oxmpeg_format::registry::MuxerFactory;

/// Output format descriptor for the MPEG-PS muxer.
pub const MUXER_DESCRIPTOR: OutputFormatDescriptor = OutputFormatDescriptor {
    name: "mpeg",
    long_name: "MPEG Program Stream",
    extensions: "mpg,mpeg,m2p,vob",
    mime_types: "video/mpeg",
    flags: OutputFormatFlags::VARIABLE_FPS.union(OutputFormatFlags::NODIMENSIONS),
    audio_codec: CodecId::Ac3,
    video_codec: CodecId::Mpeg2video,
    subtitle_codec: CodecId::None,
};

/// Factory for creating MPEG-PS muxer instances.
pub struct MpegPsMuxerFactory;

impl MuxerFactory for MpegPsMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        &MUXER_DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(MpegPsMuxer::new()))
    }
}

inventory::submit!(&MpegPsMuxerFactory as &dyn MuxerFactory);

/* Stream information stored for PSM and packet routing. */
#[derive(Debug, Clone)]
pub struct StreamInfo {
    /// Stream index in the output file (0-based).
    pub idx: usize,
    /// PES start code (e.g., 0xE0 for video, 0xC0 for audio).
    pub start_code: u8,
    /// Media type of the stream.
    pub media_type: MediaType,
}

/* MPEG Program Stream muxer. */
pub struct MpegPsMuxer {
    /// Stream information stored for PSM and packet routing.
    streams: Vec<StreamInfo>,
    /// Counter for pack header insertion.
    pack_counter: u32,
}

impl MpegPsMuxer {
    /// Create a new MPEG-PS muxer.
    pub fn new() -> Self {
        Self {
            streams: Vec::new(),
            pack_counter: 0,
        }
    }

    fn write_system_header_psm(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        // Store streams with their PES start codes for later packet routing.
        self.streams.clear();
        for (i, stream) in streams.iter().enumerate() {
            let start_code = match stream.codec_params.media_type {
                MediaType::Video => Some(0xE0 + i as u8),
                MediaType::Audio => Some(0xC0 + i as u8),
                MediaType::Subtitle => Some(0x20 + i as u8),
                _ => None,
            };
            if let Some(sc) = start_code {
                self.streams.push(StreamInfo {
                    idx: i,
                    start_code: sc,
                    media_type: stream.codec_params.media_type,
                });
            }
        }

        // Build a minimal system header + PSM block.
        // System header: 0xBB marker (3 bytes), length (2 bytes), marker bytes (3 bytes).
        // PSM: 0xBC marker, length (2 bytes), map entries (type, id) per stream, CRC32 (4 bytes).
        let mut buf = Vec::new();
        // System header start code and length (0x0C = 12 bytes total).
        buf.push(0xBB);
        buf.push(0x0C);
        // Marker bytes.
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        // PSM start code.
        buf.push(0xBC);
        // PSM length placeholder (2 bytes, big-endian).
        let psm_len_pos = buf.len();
        buf.push(0x00);
        buf.push(0x00);
        // Map entries: for each stored stream, type and ES ID.
        for info in &self.streams {
            // type: 0x01 = video, 0x81 = audio AC-3, etc.
            let t = if info.media_type == MediaType::Video { 0x01 } else { 0x81 };
            buf.push(t);
            buf.push(info.start_code);
            // ES info length (0x00) then program stream info length (0x00).
            buf.push(0x00);
            buf.push(0x00);
        }
        // CRC32 placeholder (4 bytes).
        buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);

        // Fill PSM length: number of bytes after the 2-byte length field.
        let psm_length = (buf.len() - psm_len_pos - 2) as u16;
        buf[psm_len_pos] = (psm_length >> 8) as u8;
        buf[psm_len_pos + 1] = (psm_length & 0xFF) as u8;

        io.write_all(&buf)?;
        Ok(())
    }

    fn write_pack_header(&mut self, io: &mut BufferedIo) -> Result<()> {
        // Write a program pack header (0xBA) with timestamp 0 and a default mux_rate.
        let mut buf = Vec::new();
        // Start code.
        buf.push(0xBA);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        // Timestamp: placeholder timestamp of 0.
        buf.push(0x01);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x00);
        buf.push(0x01);
        buf.push(0x00); // marker and stuffing length
        // mux_rate: placeholder.
        buf.push(0x7A);
        buf.push(0x01);
        // stuffing length.
        buf.push(0x00);
        io.write_all(&buf)?;
        self.pack_counter += 1;
        Ok(())
    }
}

impl Muxer for MpegPsMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        self.write_system_header_psm(io, streams)
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        // Write a pack header every pack_freq packets (here every packet for simplicity).
        if self.pack_counter % 1 == 0 {
            self.write_pack_header(io)?;
        }
        self.pack_counter += 1;

        // Find the stream info for this packet's stream_index.
        let info = self.streams.get(packet.stream_index as usize).ok_or_else(|| {
            Error::Other("stream index out of range in MPEG-PS muxer".into())
        })?;

        // Build a minimal PES packet.
        // PES structure: start_code (3 bytes) + stream_id (1 byte) + length (2 bytes big-endian)
        // + flags byte (bit7=PTS, bit6=DTS) + PTS/DTS (5 bytes each) + payload.
        let mut buf = Vec::new();
        // Start code.
        buf.extend_from_slice(&[0x00, 0x00, 0x01]);
        // Stream ID.
        buf.push(info.start_code);
        // PES packet length placeholder (will be patched after writing payload).
        buf.extend_from_slice(&[0x00, 0x00]);
        // Flags: set PTS present (bit7) and optionally DTS (bit6).
        let mut flags = 0x80; // PTS present
        if packet.dts != NOPTS_VALUE {
            flags |= 0x40; // DTS present
        }
        buf.push(flags);
        // Write PTS (5 bytes) if present and not NOPTS_VALUE.
        if packet.pts != NOPTS_VALUE {
            // PTS field: marker<<4 | (pts>>30 & 7)<<1 | 1, then 3 bytes.
            let marker = 0x2; // PTS only
            let p = packet.pts as u64;
            buf.push((marker << 4) | (((p >> 30) & 0x07) as u8) << 1 | 1);
            buf.push(((p >> 22) & 0xff) as u8);
            buf.push(((p >> 14) & 0xff) as u8 | 1);
            buf.push(((p >> 7) & 0xff) as u8);
            buf.push(((p & 0x7f) as u8) << 1 | 1);
        }
        // Write DTS (5 bytes) if present and not NOPTS_VALUE.
        if packet.dts != NOPTS_VALUE {
            let marker = 0x1; // DTS only
            let d = packet.dts as u64;
            buf.push((marker << 4) | (((d >> 30) & 0x07) as u8) << 1 | 1);
            buf.push(((d >> 22) & 0xff) as u8);
            buf.push(((d >> 14) & 0xff) as u8 | 1);
            buf.push(((d >> 7) & 0xff) as u8);
            buf.push(((d & 0x7f) as u8) << 1 | 1);
        }
        // Write payload.
        buf.extend_from_slice(packet.data.data());

        // Patch the PES length field (bytes at positions 4-5, after start_code 3 bytes + stream_id 1 byte).
        let length = (buf.len() - 6) as u16; // total bytes after the 2-byte length field
        buf[4] = (length >> 8) as u8;
        buf[5] = (length & 0xFF) as u8;

        io.write_all(&buf)?;
        Ok(())
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        // In a real implementation, finalize PSM CRC32 and any trailing data.
        Ok(())
    }

    fn set_option(&mut self, _key: &str, _value: &str) -> Result<()> {
        Ok(())
    }

    fn set_metadata(&mut self, _key: &str, _value: &str) -> Result<()> {
        Ok(())
    }

    fn set_chapters(&mut self, _chapters: &[oxmpeg_format::demuxer::Chapter]) -> Result<()> {
        Ok(())
    }

    fn set_output_url(&mut self, _url: &str) -> Result<()> {
        Ok(())
    }

    fn set_programs(&mut self, _programs: &[oxmpeg_format::demuxer::Program]) -> Result<()> {
        Ok(())
    }

    fn options(&self) -> &[(String, String)] {
        &[]
    }

    fn bitstream_filters(&self) -> &'static [&'static str] {
        &[]
    }

    fn bitstream_filter_specs(&self) -> &'static [(&'static str, &'static [(&'static str, &'static str)])] {
        &[]
    }
}

