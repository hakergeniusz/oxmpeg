//! Native FLAC muxer, ported from FFmpeg `libavformat/flacenc.c`,
//! `libavformat/flacenc_header.c` and `libavformat/vorbis/comment/writer.c`.
//!
//! The header is `fLaC` + STREAMINFO + VORBIS_COMMENT (+ optional PADDING);
//! audio frames are written verbatim. On a seekable output the trailer
//! rewrites STREAMINFO with the measured frame sizes, block sizes and sample
//! count (FFmpeg only does this when the encoder sends updated extradata).

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec_flac_native::StreamInfo;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::{debug, warn};

use crate::metadata;

/// Vendor string stored in the VORBIS_COMMENT block.
pub const VENDOR: &str = concat!("oxmpeg ", env!("CARGO_PKG_VERSION"));

/// Bits per sample implied by the stream parameters.
fn bits_per_sample(params: &CodecParameters) -> u32 {
    if params.bits_per_raw_sample > 0 {
        return params.bits_per_raw_sample;
    }
    match params.sample_format {
        SampleFormat::U8 => 8,
        SampleFormat::S16 => 16,
        SampleFormat::S32 => 32,
        SampleFormat::Flt => 32,
        SampleFormat::Dbl => 64,
        _ => 16,
    }
}

/// Metadata entries to write: stream tags first, then muxer-level tags
/// (`-metadata`), which override equal keys. Keys go through FFmpeg's
/// `ff_vorbis_comment_metadata_conv`.
fn collect_entries(stream: &Stream, own: &Metadata) -> Vec<(String, String)> {
    let mut entries: Vec<(String, String)> = Vec::new();
    let push = |key: &str, value: &str, entries: &mut Vec<(String, String)>| {
        let key = metadata::metadata_conv_key(key).unwrap_or(key);
        if let Some(entry) = entries
            .iter_mut()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
        {
            entry.1 = value.to_string();
        } else {
            entries.push((key.to_string(), value.to_string()));
        }
    };
    for (key, value) in stream.metadata.iter() {
        push(key, value, &mut entries);
    }
    for (key, value) in own.iter() {
        push(key, value, &mut entries);
    }
    entries
}

/// FLAC muxer state.
#[derive(Default)]
pub struct FlacMuxer {
    stream_index: usize,
    streaminfo: Option<StreamInfo>,
    streaminfo_pos: u64,
    min_blocksize: u16,
    max_blocksize: u16,
    min_framesize: u32,
    max_framesize: u32,
    written_samples: u64,
    original_samples: u64,
    packets_written: u64,
    /// Whether the input streaminfo was available (it stays authoritative for
    /// the block sizes: a short last frame must not turn a fixed-blocksize
    /// stream into a variable one).
    had_streaminfo: bool,
    /// Every frame seen so far uses the fixed blocking strategy.
    fixed_strategy: bool,
    padding: usize,
    metadata: Metadata,
    wrote_header: bool,
}

impl FlacMuxer {
    /// Create a new muxer.
    pub fn new() -> Self {
        Self {
            min_framesize: u32::MAX,
            min_blocksize: u16::MAX,
            fixed_strategy: true,
            ..Self::default()
        }
    }
}

impl Muxer for FlacMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let (stream_index, stream) = streams
            .iter()
            .enumerate()
            .find(|(_, s)| {
                s.codec_params.media_type == MediaType::Audio
                    && s.codec_params.codec_id == CodecId::Flac
            })
            .ok_or(Error::StreamNotFound)?;
        self.stream_index = stream_index;
        let params = &stream.codec_params;

        let parsed = metadata::streaminfo_from_extradata(&params.extradata);
        self.had_streaminfo = parsed.is_some();
        let mut si = parsed.unwrap_or_default();
        if si.samplerate == 0 {
            si.samplerate = params.sample_rate;
        }
        if si.channels == 0 {
            si.channels = params.channel_layout.nb_channels.max(0) as u32;
        }
        if si.bps == 0 {
            si.bps = bits_per_sample(params);
        }
        si.bps = si.bps.clamp(4, 32);
        if si.min_blocksize == 0 {
            si.min_blocksize = 4096;
        }
        if si.max_blocksize < si.min_blocksize {
            si.max_blocksize = si.min_blocksize;
        }
        if si.samples == 0 && stream.duration > 0 {
            si.samples = stream.duration as u64;
        }
        if si.samplerate == 0 || si.channels == 0 || si.channels > 8 {
            return Err(Error::InvalidArgument);
        }

        self.original_samples = si.samples;
        self.streaminfo = Some(si.clone());

        io.write_bytes(b"fLaC")?;
        let mut header = [0u8; 4];
        metadata::write_block_header(
            &mut header,
            false,
            metadata::METADATA_TYPE_STREAMINFO,
            metadata::STREAMINFO_SIZE,
        )?;
        io.write_bytes(&header)?;
        self.streaminfo_pos = io.tell()?;
        io.write_bytes(&metadata::pack_streaminfo(&si))?;

        let entries = collect_entries(stream, &self.metadata);
        let comment = metadata::write_vorbis_comment(VENDOR, &entries)?;
        let padding_last = self.padding == 0;
        metadata::write_block_header(
            &mut header,
            padding_last,
            metadata::METADATA_TYPE_VORBIS_COMMENT,
            comment.len(),
        )?;
        io.write_bytes(&header)?;
        io.write_bytes(&comment)?;

        if self.padding > 0 {
            metadata::write_block_header(
                &mut header,
                true,
                metadata::METADATA_TYPE_PADDING,
                self.padding,
            )?;
            io.write_bytes(&header)?;
            io.write_bytes(&vec![0u8; self.padding])?;
        }

        self.wrote_header = true;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.wrote_header {
            return Err(Error::InvalidArgument);
        }
        if packet.stream_index != self.stream_index {
            return Ok(());
        }
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        io.write_bytes(data)?;

        let len = data.len() as u32;
        self.min_framesize = self.min_framesize.min(len);
        self.max_framesize = self.max_framesize.max(len);

        match oxmpeg_codec_flac_native::parse_frame_header(data) {
            Ok(info) => {
                let blocksize = info.blocksize as u16;
                self.min_blocksize = self.min_blocksize.min(blocksize);
                self.max_blocksize = self.max_blocksize.max(blocksize);
                self.fixed_strategy &= !info.is_var_size;
                self.written_samples += info.blocksize as u64;
            }
            Err(_) => {
                // Not a whole frame: fall back to the packet duration.
                self.written_samples += packet.duration.max(0) as u64;
            }
        }
        self.packets_written += 1;
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !self.wrote_header || !io.is_seekable() {
            return Ok(());
        }
        let end = io.tell()?;
        let mut si = self.streaminfo.clone().unwrap_or_default();
        if self.packets_written > 0 {
            // Block sizes stay as declared unless the input had no STREAMINFO:
            // the last frame of a fixed-blocksize stream is shorter and must
            // not make the stream look variable-blocksize to decoders.
            if (!self.had_streaminfo || si.min_blocksize == 0 || si.max_blocksize == 0)
                && self.max_blocksize > 0
            {
                if self.fixed_strategy {
                    si.min_blocksize = self.max_blocksize;
                    si.max_blocksize = self.max_blocksize;
                } else {
                    si.min_blocksize = self.min_blocksize.min(self.max_blocksize);
                    si.max_blocksize = self.max_blocksize;
                }
            }
            si.min_framesize = if self.min_framesize == u32::MAX {
                0
            } else {
                self.min_framesize
            };
            si.max_framesize = self.max_framesize;
            si.samples = self.written_samples;
            if si.samples != self.original_samples {
                // The MD5 covers the decoded PCM; it no longer matches when
                // the sample count changed.
                si.md5 = [0; 16];
            }
        }
        debug!(
            samples = si.samples,
            min_framesize = si.min_framesize,
            max_framesize = si.max_framesize,
            "flac: rewriting STREAMINFO"
        );
        io.seek(self.streaminfo_pos)?;
        io.write_bytes(&metadata::pack_streaminfo(&si))?;
        io.seek(end)?;
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "padding" => {
                let padding: usize = value.parse().map_err(|_| Error::InvalidArgument)?;
                self.padding = padding.min(metadata::MAX_METADATA_SIZE);
                Ok(())
            }
            _ => {
                warn!(key, "unknown FLAC muxer option");
                Ok(())
            }
        }
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        self.metadata.set(key, value);
        Ok(())
    }
}

struct FlacMuxerFactory;

impl MuxerFactory for FlacMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "flac",
            long_name: "raw FLAC",
            extensions: "flac",
            mime_types: "audio/x-flac",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::Flac,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(FlacMuxer::new()))
    }
}

inventory::submit!(&FlacMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use oxmpeg_codec_flac_native::crc::{crc8_atm, crc16_ansi};
    use oxmpeg_format::demuxer::Demuxer;
    use oxmpeg_format::io::IoContext;

    use super::*;
    use crate::demux::FlacDemuxer;
    use crate::metadata::{pack_streaminfo, write_vorbis_comment};

    /// In-memory I/O shared between the muxer and the test.
    struct MemIo {
        data: Arc<Mutex<Vec<u8>>>,
        pos: usize,
    }

    impl IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let data = self.data.lock().unwrap();
            let n = data.len().saturating_sub(self.pos).min(buf.len());
            buf[..n].copy_from_slice(&data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let mut data = self.data.lock().unwrap();
            if self.pos > data.len() {
                data.resize(self.pos, 0);
            }
            let end = self.pos + buf.len();
            if end > data.len() {
                data.resize(end, 0);
            }
            data[self.pos..end].copy_from_slice(buf);
            self.pos = end;
            Ok(buf.len())
        }
        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let len = self.data.lock().unwrap().len() as i64;
            let target = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::Current(off) => self.pos as i64 + off,
                SeekFrom::End(off) => len + off,
            };
            if target < 0 {
                return Err(Error::InvalidData);
            }
            self.pos = target as usize;
            Ok(self.pos as u64)
        }
        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }
        fn size(&mut self) -> Result<u64> {
            Ok(self.data.lock().unwrap().len() as u64)
        }
        fn is_seekable(&self) -> bool {
            true
        }
    }

    /// A valid mono FLAC frame (44100 Hz, 16 bps, blocksize code 8 = 256).
    fn frame(fill: u8) -> Vec<u8> {
        let mut header = vec![0xff, 0xf8, 0x89, 0x08, 0x00];
        header.push(crc8_atm(&header));
        let mut data = header;
        data.extend(std::iter::repeat_n(fill, 64));
        let crc = crc16_ansi(&data);
        data.extend_from_slice(&crc.to_be_bytes());
        data
    }

    fn flac_file() -> Vec<u8> {
        let si = StreamInfo {
            min_blocksize: 256,
            max_blocksize: 256,
            samplerate: 44100,
            channels: 1,
            bps: 16,
            ..Default::default()
        };
        let mut data = b"fLaC".to_vec();
        data.extend_from_slice(&[0x00, 0x00, 0x00, 34]);
        data.extend_from_slice(&pack_streaminfo(&si));
        let comment =
            write_vorbis_comment("test", &[("ARTIST".to_string(), "Someone".to_string())]).unwrap();
        data.push(0x84);
        data.extend_from_slice(&(comment.len() as u32).to_be_bytes()[1..]);
        data.extend_from_slice(&comment);
        for fill in [0x55, 0x33, 0x11] {
            data.extend_from_slice(&frame(fill));
        }
        data
    }

    fn demux_all(
        data: &Arc<Mutex<Vec<u8>>>,
    ) -> (oxmpeg_format::demuxer::DemuxerHeader, Vec<Packet>) {
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: Arc::clone(data),
            pos: 0,
        }));
        let mut demuxer = FlacDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        let mut packets = Vec::new();
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(packet) => packets.push(packet),
                Err(Error::Eof) => break,
                Err(e) => panic!("read_packet: {e}"),
            }
        }
        (header, packets)
    }

    #[test]
    fn demux_remux_demux_roundtrip() {
        let src = Arc::new(Mutex::new(flac_file()));
        let (header, packets) = demux_all(&src);
        assert_eq!(packets.len(), 3);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Flac);

        let mut stream = header.streams[0].clone();
        for (key, value) in header.metadata.iter() {
            stream.metadata.set(key, value);
        }

        let dst = Arc::new(Mutex::new(Vec::new()));
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: Arc::clone(&dst),
            pos: 0,
        }));
        let mut muxer = FlacMuxer::new();
        muxer.set_metadata("TITLE", "Remuxed").unwrap();
        muxer.set_option("padding", "16").unwrap();
        muxer.write_header(&mut io, &[stream]).unwrap();
        for packet in &packets {
            muxer.write_packet(&mut io, packet).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        drop(io);

        let bytes = dst.lock().unwrap().clone();
        assert_eq!(&bytes[..4], b"fLaC");
        assert!(
            bytes.windows(4).any(|w| w == [0x81, 0x00, 0x00, 0x10]),
            "PADDING block with 16 bytes is written last"
        );

        let (header2, packets2) = demux_all(&dst);
        assert_eq!(packets2.len(), packets.len());
        for (a, b) in packets.iter().zip(&packets2) {
            assert_eq!(a.data.data(), b.data.data());
            assert_eq!(a.duration, b.duration);
            assert_eq!(a.pts, b.pts);
        }
        assert_eq!(header2.metadata.get("ARTIST"), Some("Someone"));
        assert_eq!(header2.metadata.get("TITLE"), Some("Remuxed"));
        // The trailer rewrote STREAMINFO with the measured sample count.
        assert_eq!(header2.streams[0].duration, 768);
        assert_eq!(header2.streams[0].codec_params.extradata.len(), 34);
    }
}
