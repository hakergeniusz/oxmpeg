#![forbid(unsafe_code)]
//! Native pure-Rust GIF demuxer (and, in `mux`, muxer).
//!
//! Demuxer ported from FFmpeg `libavformat/gifdec.c`: it rescans the
//! file for the `GIF87a`/`GIF89a` signature, reads the logical
//! screen descriptor and global color table, scans the whole file
//! (when seekable) counting frames and summing Graphic Control
//! Extension delays for the stream `nb_frames`/`duration`, then
//! seeks back. Packets are split per image descriptor: the first
//! packet carries the file header (signature, logical screen
//! descriptor, global color table) followed by any extensions and
//! the first image, mirroring the packets FFmpeg's GIF parser
//! hands to `gifdec`. Packet timestamps are in the stream time
//! base 1/100 (centiseconds); a GCE delay of 0 becomes the FFmpeg
//! default delay of 10, and frames without a preceding GCE also
//! use 10. NETSCAPE loop counts are parsed but not acted on
//! (FFmpeg's demuxer defaults to `ignore_loop=1`), and comment
//! extensions become the `comment` metadata entry.
//!
//! Reference: FFmpeg `libavformat/gifdec.c`, `libavcodec/gif.h`.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::{DemuxerFactory, MuxerFactory};
use tracing::trace;

pub mod mux;

const GIF_TRAILER: u8 = 0x3b;
const GIF_EXTENSION_INTRODUCER: u8 = 0x21;
const GIF_IMAGE_SEPARATOR: u8 = 0x2c;
const GIF_GCE_EXT_LABEL: u8 = 0xf9;
const GIF_COM_EXT_LABEL: u8 = 0xfe;
const GIF_APP_EXT_LABEL: u8 = 0xff;
const NETSCAPE_EXT_STR: &[u8] = b"NETSCAPE2.0";
/// FFmpeg demuxer default frame delay in centiseconds.
const GIF_DEFAULT_DELAY: i64 = 10;
/// How far into the stream `read_header` searches for the signature.
const RESYNC_LIMIT: usize = 1024;

/// GIF demuxer state.
pub struct GifDemuxer {
    /// File header bytes (signature + LSD + global color table),
    /// prepended to the first packet.
    header_prefix: Vec<u8>,
    first_packet: bool,
    eof: bool,
    next_pts: i64,
    /// Loop count from a NETSCAPE2.0 application extension
    /// (0 = infinite in the file; parsed for parity, not looped).
    #[allow(dead_code)]
    loop_count: i64,
}

impl Default for GifDemuxer {
    fn default() -> Self {
        Self {
            header_prefix: Vec::new(),
            first_packet: true,
            eof: false,
            next_pts: 0,
            loop_count: 0,
        }
    }
}

impl GifDemuxer {
    pub fn new() -> Self {
        Self::default()
    }

    fn read_u8(io: &mut BufferedIo, append: Option<&mut Vec<u8>>) -> Result<u8> {
        let b = io.read_u8()?;
        if let Some(buf) = append {
            buf.push(b);
        }
        Ok(b)
    }

    fn read_bytes(io: &mut BufferedIo, n: usize, append: Option<&mut Vec<u8>>) -> Result<Vec<u8>> {
        let bytes = io.read_bytes(n)?;
        if let Some(buf) = append {
            buf.extend_from_slice(&bytes);
        }
        Ok(bytes)
    }

    fn skip_block(io: &mut BufferedIo, n: usize, append: Option<&mut Vec<u8>>) -> Result<()> {
        if append.is_some() {
            Self::read_bytes(io, n, append)?;
        } else {
            io.skip(n as u64)?;
        }
        Ok(())
    }

    /// Skip sub-blocks, optionally copying every byte into `append`.
    /// Returns the concatenated sub-block payloads.
    fn skip_subblocks(io: &mut BufferedIo, mut append: Option<&mut Vec<u8>>) -> Result<Vec<u8>> {
        let mut payload = Vec::new();
        loop {
            let size = Self::read_u8(io, append.as_deref_mut())? as usize;
            if size == 0 {
                break;
            }
            let chunk = Self::read_bytes(io, size, append.as_deref_mut())?;
            payload.extend_from_slice(&chunk);
        }
        Ok(payload)
    }

    /// Parse one extension (label byte already consumed via the
    /// introducer). Returns the frame delay (centiseconds) if this
    /// was a Graphic Control Extension, after FFmpeg demuxer
    /// substitution (0 -> default). When `collect` is set, comment
    /// text is appended to `metadata` and NETSCAPE loop counts to
    /// `loop_count`.
    fn read_extension(
        io: &mut BufferedIo,
        mut append: Option<&mut Vec<u8>>,
        metadata: Option<&mut Metadata>,
        loop_count: Option<&mut i64>,
    ) -> Result<Option<i64>> {
        let subtype = Self::read_u8(io, append.as_deref_mut())?;
        match subtype {
            GIF_COM_EXT_LABEL => {
                let payload = Self::skip_subblocks(io, append)?;
                if let Some(md) = metadata
                    && let Ok(text) = std::str::from_utf8(&payload)
                {
                    md.set("comment", text);
                }
                Ok(None)
            }
            GIF_GCE_EXT_LABEL => {
                let block_size = Self::read_u8(io, append.as_deref_mut())? as usize;
                let mut delay = None;
                if block_size == 4 {
                    // flags byte, delay le16, transparent index byte
                    let body = Self::read_bytes(io, 4, append.as_deref_mut())?;
                    let raw = u16::from_le_bytes([body[1], body[2]]) as i64;
                    delay = Some(if raw != 0 { raw } else { GIF_DEFAULT_DELAY });
                } else {
                    Self::skip_block(io, block_size, append.as_deref_mut())?;
                }
                Self::skip_subblocks(io, append)?;
                Ok(delay)
            }
            GIF_APP_EXT_LABEL => {
                let first_size = Self::read_u8(io, append.as_deref_mut())? as usize;
                let first = Self::read_bytes(io, first_size, append.as_deref_mut())?;
                if first == NETSCAPE_EXT_STR {
                    let sub = Self::skip_subblocks(io, append)?;
                    if sub.len() == 3
                        && sub[0] == 1
                        && let Some(lc) = loop_count
                    {
                        let count = u16::from_le_bytes([sub[1], sub[2]]) as i64;
                        // FFmpeg maps the file value 0 (loop
                        // forever) to -1 internally.
                        *lc = if count == 0 { -1 } else { count };
                    }
                } else {
                    // Remainder of this sub-block series: the first
                    // block was already consumed above; continue with
                    // following sub-blocks until the terminator.
                    let mut size = Self::read_u8(io, append.as_deref_mut())?;
                    while size != 0 {
                        Self::skip_block(io, size as usize, append.as_deref_mut())?;
                        size = Self::read_u8(io, append.as_deref_mut())?;
                    }
                }
                Ok(None)
            }
            _ => {
                Self::skip_subblocks(io, append)?;
                Ok(None)
            }
        }
    }

    /// Resynchronise on the GIF signature. Returns the byte offset
    /// at which the signature starts.
    fn resync(io: &mut BufferedIo) -> Result<(u64, [u8; 6])> {
        let start = io.tell().unwrap_or(0);
        let mut window: Vec<u8> = Vec::with_capacity(6);
        for _ in 0..RESYNC_LIMIT {
            let b = io.read_u8()?;
            window.push(b);
            if window.len() > 6 {
                window.remove(0);
            }
            if window.len() == 6 && (window == b"GIF87a" || window == b"GIF89a") {
                let mut sig = [0u8; 6];
                sig.copy_from_slice(&window);
                return Ok((io.tell()? - 6, sig));
            }
        }
        let _ = start;
        Err(Error::InvalidData.with_context("GIF signature not found"))
    }
}

impl Demuxer for GifDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let (sig_pos, sig) =
            Self::resync(io).map_err(|e| e.with_context_if_failure("reading GIF header"))?;
        let mut prefix: Vec<u8> = sig.to_vec();
        let width = io.read_u16le()? as u32;
        let height = io.read_u16le()? as u32;
        let flags = io.read_u8()?;
        let bg_index = io.read_u8()?;
        let aspect = io.read_u8()?;
        prefix.extend_from_slice(&(width as u16).to_le_bytes());
        prefix.extend_from_slice(&(height as u16).to_le_bytes());
        prefix.push(flags);
        prefix.push(bg_index);
        prefix.push(aspect);
        if width == 0 || height == 0 {
            return Err(Error::InvalidData.with_context("GIF screen dimension is zero"));
        }
        oxmpeg_limits::check_dimensions(width as usize, height as usize)
            .map_err(|e| e.with_context_if_failure("GIF screen dimensions"))?;
        if flags & 0x80 != 0 {
            let gct_len = 3 * (1usize << ((flags & 0x07) + 1));
            let gct = io.read_bytes(gct_len)?;
            prefix.extend_from_slice(&gct);
        }
        self.header_prefix.clone_from(&prefix);
        let after_header = io.tell()?;

        trace!(
            width,
            height,
            has_global_palette = flags & 0x80 != 0,
            "GIF logical screen"
        );

        // Whole-file scan for frame count / duration / metadata,
        // like FFmpeg's gif_read_header (seekable sources only).
        let mut metadata = Metadata::new();
        let mut nb_frames: i64 = 0;
        let mut duration: i64 = 0;
        if io.is_seekable() {
            let mut scan_error = false;
            while let Ok(type_byte) = io.read_u8() {
                match type_byte {
                    GIF_TRAILER => break,
                    GIF_EXTENSION_INTRODUCER => {
                        match Self::read_extension(
                            io,
                            None,
                            Some(&mut metadata),
                            Some(&mut self.loop_count),
                        ) {
                            Ok(Some(delay)) => duration += delay,
                            Ok(None) => {}
                            Err(_) => {
                                scan_error = true;
                                break;
                            }
                        }
                    }
                    GIF_IMAGE_SEPARATOR => {
                        // left/top/width/height (8 bytes) + flags.
                        if io.skip(8).is_err() {
                            scan_error = true;
                            break;
                        }
                        let Ok(img_flags) = io.read_u8() else {
                            scan_error = true;
                            break;
                        };
                        if img_flags & 0x80 != 0 {
                            let lct_len = 3 * (1usize << ((img_flags & 0x07) + 1));
                            if io.skip(lct_len as u64).is_err() {
                                scan_error = true;
                                break;
                            }
                        }
                        if io.skip(1).is_err() || Self::skip_subblocks(io, None).is_err() {
                            scan_error = true;
                            break;
                        }
                        nb_frames += 1;
                    }
                    _ => break,
                }
            }
            let _ = scan_error;
            io.seek(after_header)?;
        }

        let mut params = CodecParameters::new(CodecId::Gif, MediaType::Video);
        params.width = width;
        params.height = height;
        params.pixel_format = PixelFormat::Bgra;
        params.time_base = Rational::new(1, 100);

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, 100);
        stream.duration = duration;
        stream.nb_frames = nb_frames;

        self.first_packet = true;
        self.eof = false;
        self.next_pts = 0;
        let _ = sig_pos;
        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata,
            duration,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if self.eof {
            return Err(Error::Eof);
        }
        let pos = io.tell().unwrap_or(0);
        let mut data: Vec<u8> = Vec::new();
        if self.first_packet {
            data.extend_from_slice(&self.header_prefix);
        }
        let mut delay: i64 = GIF_DEFAULT_DELAY;
        loop {
            let type_byte = match io.read_u8() {
                Ok(b) => b,
                Err(Error::Eof) => {
                    self.eof = true;
                    if data.len()
                        > if self.first_packet {
                            self.header_prefix.len()
                        } else {
                            0
                        }
                    {
                        // Partial packet: hand it to the decoder,
                        // which tolerates a truncated final image
                        // the way FFmpeg's gifdec does.
                        break;
                    }
                    return Err(Error::Eof);
                }
                Err(e) => return Err(e),
            };
            data.push(type_byte);
            match type_byte {
                GIF_TRAILER => {
                    self.eof = true;
                    // Extensions-only packet at end of stream: no
                    // image to deliver.
                    return Err(Error::Eof);
                }
                GIF_EXTENSION_INTRODUCER => {
                    match Self::read_extension(io, Some(&mut data), None, None) {
                        Ok(Some(d)) => delay = d,
                        Ok(None) => {}
                        Err(Error::Eof) => {
                            self.eof = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                GIF_IMAGE_SEPARATOR => {
                    // Descriptor body (8 bytes) + flags.
                    let body = match Self::read_bytes(io, 8, Some(&mut data)) {
                        Ok(b) => b,
                        Err(Error::Eof) => {
                            self.eof = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    };
                    let _ = body;
                    let img_flags = match Self::read_u8(io, Some(&mut data)) {
                        Ok(b) => b,
                        Err(Error::Eof) => {
                            self.eof = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    };
                    if img_flags & 0x80 != 0 {
                        let lct_len = 3 * (1usize << ((img_flags & 0x07) + 1));
                        if let Err(e) = Self::read_bytes(io, lct_len, Some(&mut data)) {
                            if matches!(e, Error::Eof) {
                                self.eof = true;
                                break;
                            }
                            return Err(e);
                        }
                    }
                    // LZW minimum code size byte.
                    if let Err(e) = Self::read_u8(io, Some(&mut data)) {
                        if matches!(e, Error::Eof) {
                            self.eof = true;
                            break;
                        }
                        return Err(e);
                    }
                    match Self::skip_subblocks(io, Some(&mut data)) {
                        Ok(_) => {}
                        Err(Error::Eof) => {
                            self.eof = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                    let mut pkt = Packet::from_slice(&data);
                    pkt.pts = self.next_pts;
                    pkt.dts = self.next_pts;
                    pkt.duration = delay;
                    pkt.stream_index = 0;
                    pkt.pos = pos as i64;
                    if self.first_packet {
                        pkt.flags |= PacketFlags::KEY;
                    }
                    self.first_packet = false;
                    self.next_pts += delay;
                    return Ok(pkt);
                }
                other => {
                    return Err(Error::InvalidData
                        .with_context(format!("GIF unknown block code 0x{other:02x}")));
                }
            }
        }
        // Truncated final packet path.
        if data.is_empty() {
            return Err(Error::Eof);
        }
        let mut pkt = Packet::from_slice(&data);
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = delay;
        pkt.stream_index = 0;
        pkt.pos = pos as i64;
        if self.first_packet {
            pkt.flags |= PacketFlags::KEY;
        }
        self.first_packet = false;
        self.next_pts += delay;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        _stream_index: usize,
        _timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        Err(Error::PatchwelcomeNotImplemented)
    }
}

struct GifDemuxerFactory;

impl DemuxerFactory for GifDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "gif",
            long_name: "CompuServe Graphics Interchange Format (GIF)",
            extensions: "gif",
            mime_types: "image/gif",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // FFmpeg gif_probe: signature at offset 0 and non-zero
        // logical screen dimensions.
        if data.buf.len() < 10 {
            return 0;
        }
        if !data.buf.starts_with(b"GIF87a") && !data.buf.starts_with(b"GIF89a") {
            return 0;
        }
        let w = u16::from_le_bytes([data.buf[6], data.buf[7]]);
        let h = u16::from_le_bytes([data.buf[8], data.buf[9]]);
        if w == 0 || h == 0 {
            return 0;
        }
        PROBE_SCORE_MAX
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(GifDemuxer::new()))
    }
}

inventory::submit!(&GifDemuxerFactory as &dyn DemuxerFactory);

struct GifMuxerFactory;

impl MuxerFactory for GifMuxerFactory {
    fn descriptor(&self) -> &oxmpeg_format::muxer::OutputFormatDescriptor {
        static DESC: oxmpeg_format::muxer::OutputFormatDescriptor =
            oxmpeg_format::muxer::OutputFormatDescriptor {
                name: "gif",
                long_name: "CompuServe Graphics Interchange Format (GIF)",
                extensions: "gif",
                mime_types: "image/gif",
                flags: oxmpeg_format::muxer::OutputFormatFlags::empty(),
                audio_codec: CodecId::None,
                video_codec: CodecId::Gif,
                subtitle_codec: CodecId::None,
            };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn oxmpeg_format::muxer::Muxer>> {
        Ok(Box::new(mux::GifMuxer::new()))
    }
}

inventory::submit!(&GifMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests;
