//! Native WavPack muxer, ported from FFmpeg `libavformat/wvenc.c`
//! (with `wv.c` for the block header and `apetag.c` for the trailing tag).
//!
//! This is a container muxer only: it accepts already-encoded WavPack
//! packets (one or more `wvpk` blocks per packet, exactly what the WavPack
//! encoder or our demuxer produces) and writes them verbatim. On close it
//! patches the total sample count into the first block header when the
//! output is seekable, then appends an APE tag carrying the container
//! metadata, mirroring `wv_write_trailer()` and `ff_ape_write_tag()`.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::warn;

use crate::demux::{WV_HEADER_SIZE, parse_header};

/// `APE_TAG_VERSION` from `libavformat/apetag.h`.
const APE_TAG_VERSION: u32 = 2000;
/// `APE_TAG_FOOTER_BYTES`: the footer (and each header) is 32 bytes.
const APE_TAG_FOOTER_BYTES: usize = 32;
/// `APE_TAG_FLAG_CONTAINS_HEADER`.
const APE_TAG_FLAG_CONTAINS_HEADER: u32 = 1 << 31;
/// `APE_TAG_FLAG_IS_HEADER`.
const APE_TAG_FLAG_IS_HEADER: u32 = 1 << 29;

/// WavPack container muxer (FFmpeg's `WvMuxContext` plus `AVFormatContext`).
#[derive(Default)]
pub struct WvMuxer {
    /// Sum of the samples of every block written, patched into the first
    /// block header on close (`WvMuxContext.samples`).
    samples: u64,
    /// Container metadata, written as an APE tag on close.
    metadata: Metadata,
    header_written: bool,
}

impl WvMuxer {
    /// Create a new WavPack muxer.
    pub fn new() -> Self {
        Self::default()
    }
}

/// `string_is_ascii()` from `apetag.c`: printable ASCII only, and since the
/// C string ends at the first NUL, an embedded NUL is not printable either.
fn string_is_ascii(s: &str) -> bool {
    s.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

/// Write a 32-byte APE tag header or footer (`ff_ape_write_tag()`).
fn write_ape_header(io: &mut BufferedIo, size: u32, count: u32, flags: u32) -> Result<()> {
    let mut block = [0u8; APE_TAG_FOOTER_BYTES];
    block[0..8].copy_from_slice(b"APETAGEX");
    block[8..12].copy_from_slice(&APE_TAG_VERSION.to_le_bytes());
    block[12..16].copy_from_slice(&size.to_le_bytes());
    block[16..20].copy_from_slice(&count.to_le_bytes());
    block[20..24].copy_from_slice(&flags.to_le_bytes());
    io.write_all(&block)
}

/// `ff_ape_write_tag()`: append the metadata as an APE tag (header, items,
/// footer). Nothing is written when there is no metadata or no item has an
/// ASCII key.
fn write_ape_tag(io: &mut BufferedIo, metadata: &Metadata) -> Result<()> {
    let mut items = Vec::new();
    let mut count = 0u32;
    for (key, value) in metadata.iter() {
        if !string_is_ascii(key) {
            warn!("wavpack: non-ASCII APE tag key '{key}' skipped");
            continue;
        }
        // C strings: the value stops at its first NUL byte.
        let value = value
            .as_bytes()
            .split(|&b| b == 0)
            .next()
            .unwrap_or_default();
        items.extend_from_slice(&(value.len() as u32).to_le_bytes()); // value length
        items.extend_from_slice(&0u32.to_le_bytes()); // item flags
        items.extend_from_slice(key.as_bytes()); // key
        items.push(0); // key terminator
        items.extend_from_slice(value);
        count += 1;
    }
    if count == 0 {
        return Ok(());
    }
    let size =
        u32::try_from(items.len() + APE_TAG_FOOTER_BYTES).map_err(|_| Error::InvalidArgument)?;

    // header
    write_ape_header(
        io,
        size,
        count,
        APE_TAG_FLAG_CONTAINS_HEADER | APE_TAG_FLAG_IS_HEADER,
    )?;
    io.write_all(&items)?;
    // footer
    write_ape_header(io, size, count, APE_TAG_FLAG_CONTAINS_HEADER)
}

impl Muxer for WvMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        if stream.codec_params.codec_id != CodecId::WavPack {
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
        if data.len() < WV_HEADER_SIZE {
            warn!("wavpack: invalid WavPack packet ({} bytes)", data.len());
            return Err(Error::InvalidData);
        }
        let header: &[u8; WV_HEADER_SIZE] = data[..WV_HEADER_SIZE]
            .try_into()
            .map_err(|_| Error::InvalidData)?;
        let h = parse_header(header)?;
        self.samples += u64::from(h.samples);

        io.write_all(data)
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        // Update the total number of samples in the first block (offset 12 is
        // `total_samples` in the first `wvpk` header).
        if io.is_seekable() && self.samples != 0 && self.samples < u64::from(u32::MAX) {
            let pos = io.tell()?;
            io.seek(12)?;
            io.write_all(&(self.samples as u32).to_le_bytes())?;
            io.seek(pos)?;
        }

        write_ape_tag(io, &self.metadata)?;
        io.flush()
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        self.metadata.set(key, value);
        Ok(())
    }
}

/// WavPack muxer factory (FFmpeg's `ff_wv_muxer`).
struct WvMuxerFactory;

impl MuxerFactory for WvMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "wv",
            long_name: "raw WavPack",
            extensions: "wv",
            mime_types: "audio/x-wavpack",
            flags: OutputFormatFlags::NOTIMESTAMPS,
            audio_codec: CodecId::WavPack,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(WvMuxer::new()))
    }
}

inventory::submit!(&WvMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;

    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_format::io::IoContext;
    use oxmpeg_format::registry::find_muxer_by_name;

    use super::*;

    /// In-memory seekable I/O so the tests do not touch the filesystem.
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

    /// A `wvpk` block with a 32-byte header and `payload` as its data.
    fn block(samples: u32, total_samples: u32, payload: &[u8]) -> Vec<u8> {
        let blocksize = 24 + payload.len() as u32;
        let mut b = Vec::new();
        b.extend_from_slice(b"wvpk");
        b.extend_from_slice(&blocksize.to_le_bytes());
        b.extend_from_slice(&0x410u16.to_le_bytes());
        b.extend_from_slice(&0u16.to_le_bytes()); // track/index
        b.extend_from_slice(&total_samples.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // block index
        b.extend_from_slice(&samples.to_le_bytes());
        b.extend_from_slice(&0x9u32.to_le_bytes()); // flags
        b.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes()); // crc
        b.extend_from_slice(payload);
        b
    }

    fn stream(codec_id: CodecId) -> Stream {
        Stream::new(0, CodecParameters::new(codec_id, MediaType::Audio))
    }

    fn mux(packets: &[Vec<u8>], metadata: &[(&str, &str)]) -> Vec<u8> {
        let mut muxer = WvMuxer::new();
        let mut io = BufferedIo::new(Box::new(VecIo {
            data: Vec::new(),
            pos: 0,
        }));
        muxer
            .write_header(&mut io, &[stream(CodecId::WavPack)])
            .unwrap();
        for data in packets {
            muxer
                .write_packet(&mut io, &Packet::from_slice(data))
                .unwrap();
        }
        for (key, value) in metadata {
            muxer.set_metadata(key, value).unwrap();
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
    fn writes_packets_verbatim_and_patches_total_samples() {
        let a = block(100, 0xFFFF_FFFF, &[0xAA; 8]);
        let b = block(250, 0xFFFF_FFFF, &[0xBB; 4]);
        let out = mux(&[a.clone(), b.clone()], &[]);
        let mut expected = [a, b].concat();
        expected[12..16].copy_from_slice(&350u32.to_le_bytes());
        assert_eq!(out, expected);
    }

    #[test]
    fn ape_tag_matches_ffmpeg_layout() {
        let pkt = block(10, 10, &[0; 8]);
        let audio_len = pkt.len();
        let out = mux(&[pkt], &[("title", "Tone"), ("artist", "Ox")]);
        // items: title -> 4+4+5+1+4 = 18, artist -> 4+4+6+1+2 = 17
        let items_len = 18 + 17;
        assert_eq!(out.len(), audio_len + 32 + items_len + 32);

        let tag = &out[audio_len..];
        let size = (items_len + 32) as u32;
        let mut header = Vec::new();
        header.extend_from_slice(b"APETAGEX");
        header.extend_from_slice(&2000u32.to_le_bytes());
        header.extend_from_slice(&size.to_le_bytes());
        header.extend_from_slice(&2u32.to_le_bytes());
        header.extend_from_slice(&((1u32 << 31) | (1u32 << 29)).to_le_bytes());
        header.extend_from_slice(&[0u8; 8]);
        assert_eq!(&tag[..32], header.as_slice());

        let mut items = Vec::new();
        items.extend_from_slice(&4u32.to_le_bytes());
        items.extend_from_slice(&0u32.to_le_bytes());
        items.extend_from_slice(b"title\0Tone");
        items.extend_from_slice(&2u32.to_le_bytes());
        items.extend_from_slice(&0u32.to_le_bytes());
        items.extend_from_slice(b"artist\0Ox");
        assert_eq!(&tag[32..32 + items_len], items.as_slice());

        let footer = &tag[32 + items_len..];
        assert_eq!(footer.len(), 32);
        assert_eq!(&footer[..8], b"APETAGEX");
        assert_eq!(&footer[20..24], &(1u32 << 31).to_le_bytes());
    }

    #[test]
    fn no_metadata_writes_no_ape_tag() {
        let pkt = block(10, 10, &[0; 8]);
        let out = mux(std::slice::from_ref(&pkt), &[]);
        assert_eq!(out.len(), pkt.len());
    }

    #[test]
    fn non_ascii_key_is_skipped() {
        let pkt = block(10, 10, &[0; 8]);
        let out = mux(
            std::slice::from_ref(&pkt),
            &[("tytuł", "x"), ("title", "y")],
        );
        // Only the ASCII key is written.
        let tag = &out[pkt.len()..];
        assert!(tag.windows(7).any(|w| w == b"title\0y"));
        assert!(!tag.windows(2).any(|w| w == b"t\xc5"));
    }

    #[test]
    fn rejects_invalid_packets() {
        let mut muxer = WvMuxer::new();
        let mut io = BufferedIo::new(Box::new(VecIo {
            data: Vec::new(),
            pos: 0,
        }));
        assert!(
            muxer
                .write_packet(&mut io, &Packet::from_slice(&[0; 8]))
                .is_err()
        );
        muxer
            .write_header(&mut io, &[stream(CodecId::WavPack)])
            .unwrap();
        assert!(
            muxer
                .write_packet(&mut io, &Packet::from_slice(&[0; 32]))
                .is_err()
        );
        assert!(
            muxer
                .write_packet(&mut io, &Packet::from_slice(&block(1, 1, &[])))
                .is_ok()
        );
    }

    #[test]
    fn rejects_a_mismatched_codec() {
        let mut muxer = WvMuxer::new();
        let mut io = BufferedIo::new(Box::new(VecIo {
            data: Vec::new(),
            pos: 0,
        }));
        assert!(matches!(
            muxer.write_header(&mut io, &[stream(CodecId::Flac)]),
            Err(Error::InvalidArgument)
        ));
    }

    #[test]
    fn descriptor_matches_ffmpeg() {
        let factory = find_muxer_by_name("wv").expect("wv muxer registered");
        let desc = factory.descriptor();
        assert_eq!(desc.name, "wv");
        assert_eq!(desc.extensions, "wv");
        assert_eq!(desc.mime_types, "audio/x-wavpack");
        assert_eq!(desc.audio_codec, CodecId::WavPack);
        assert!(desc.flags.contains(OutputFormatFlags::NOTIMESTAMPS));
    }
}
