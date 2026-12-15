//! BMP muxer, mirroring FFmpeg's libavcodec/bmpenc.c output.
//!
//! Packets carry one tightly packed, top-down frame in the stream pixel
//! format (see the crate docs). Each packet is written as a complete BMP
//! file: BITMAPFILEHEADER + 40-byte BITMAPINFOHEADER (positive height),
//! palette or bitfield masks when required, then rows bottom-up padded
//! to a multiple of four bytes with zeroes.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

const COMPRESSION_RGB: u32 = 0;
const COMPRESSION_BITFIELDS: u32 = 3;

/// The systematic grayscale palette bmpenc.c uses for `gray8`:
/// 256 entries `0xFFvvvvvv`-style B=G=R=i, as file bytes B,G,R,0.
pub fn systematic_palette() -> [u8; 1024] {
    let mut palette = [0u8; 1024];
    for (i, entry) in palette.chunks_exact_mut(4).enumerate() {
        entry[0] = i as u8;
        entry[1] = i as u8;
        entry[2] = i as u8;
    }
    palette
}

/// Tightly packed packet size for `pixel_format` at `width` x `height`,
/// or `None` when the muxer cannot write that pixel format.
pub fn packed_frame_size(pixel_format: PixelFormat, width: u32, height: u32) -> Option<usize> {
    let pixels = (width as u64).checked_mul(u64::from(height))?;
    let bytes = match pixel_format {
        PixelFormat::MonoBlack | PixelFormat::MonoWhite => {
            u64::from(width.div_ceil(8)).checked_mul(u64::from(height))?
        }
        PixelFormat::Gray8 | PixelFormat::Pal8 => pixels,
        PixelFormat::Rgb555le | PixelFormat::Rgb565le | PixelFormat::Rgb444le => {
            pixels.checked_mul(2)?
        }
        PixelFormat::Rgb24 | PixelFormat::Bgr24 => pixels.checked_mul(3)?,
        PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Argb | PixelFormat::Abgr => {
            pixels.checked_mul(4)?
        }
        _ => return None,
    };
    usize::try_from(bytes).ok()
}

struct Encoding {
    bit_count: u16,
    compression: u32,
    /// Palette or mask entries written after the info header, as LE32s.
    entries: Vec<u32>,
}

fn to_bgra(pixel_format: PixelFormat, data: &[u8]) -> Vec<u8> {
    match pixel_format {
        PixelFormat::Bgra => data.to_vec(),
        PixelFormat::Rgba => {
            // R,G,B,A -> B,G,R,A
            let mut out = data.to_vec();
            for p in out.chunks_exact_mut(4) {
                p.swap(0, 2);
            }
            out
        }
        PixelFormat::Argb => {
            // A,R,G,B -> B,G,R,A
            let mut out = Vec::with_capacity(data.len());
            for p in data.chunks_exact(4) {
                out.extend_from_slice(&[p[3], p[2], p[1], p[0]]);
            }
            out
        }
        PixelFormat::Abgr => {
            // A,B,G,R -> B,G,R,A
            let mut out = Vec::with_capacity(data.len());
            for p in data.chunks_exact(4) {
                out.extend_from_slice(&[p[1], p[2], p[3], p[0]]);
            }
            out
        }
        _ => data.to_vec(),
    }
}

/// BMP muxer state.
pub struct BmpMuxer {
    header_written: bool,
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    extradata: Vec<u8>,
}

impl BmpMuxer {
    pub fn new() -> Self {
        Self {
            header_written: false,
            width: 0,
            height: 0,
            pixel_format: PixelFormat::None,
            extradata: Vec::new(),
        }
    }

    fn encoding(&self) -> Option<Encoding> {
        let rgb = |bit_count: u16| Encoding {
            bit_count,
            compression: COMPRESSION_RGB,
            entries: Vec::new(),
        };
        let bitfields = |masks: [u32; 3]| Encoding {
            bit_count: 16,
            compression: COMPRESSION_BITFIELDS,
            entries: masks.to_vec(),
        };
        let palette_entries = |palette: &[u8]| {
            palette
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0x00FF_FFFF)
                .collect::<Vec<u32>>()
        };
        Some(match self.pixel_format {
            PixelFormat::Bgra | PixelFormat::Rgba | PixelFormat::Argb | PixelFormat::Abgr => {
                rgb(32)
            }
            PixelFormat::Bgr24 | PixelFormat::Rgb24 => rgb(24),
            PixelFormat::Rgb555le => rgb(16),
            PixelFormat::Rgb565le => bitfields([0xF800, 0x07E0, 0x001F]),
            PixelFormat::Rgb444le => bitfields([0x0F00, 0x00F0, 0x000F]),
            PixelFormat::Gray8 => Encoding {
                bit_count: 8,
                compression: COMPRESSION_RGB,
                entries: palette_entries(&systematic_palette()),
            },
            PixelFormat::Pal8 => {
                let palette = if self.extradata.len() >= 1024 {
                    self.extradata[..1024].to_vec()
                } else {
                    systematic_palette().to_vec()
                };
                Encoding {
                    bit_count: 8,
                    compression: COMPRESSION_RGB,
                    entries: palette_entries(&palette),
                }
            }
            PixelFormat::MonoBlack | PixelFormat::MonoWhite => Encoding {
                bit_count: 1,
                compression: COMPRESSION_RGB,
                // monoblack_pal in bmpenc.c
                entries: vec![0x000000, 0xFFFFFF],
            },
            _ => return None,
        })
    }

    fn converted_payload(&self, data: &[u8]) -> Vec<u8> {
        match self.pixel_format {
            PixelFormat::Rgb24 => {
                let mut out = data.to_vec();
                for p in out.chunks_exact_mut(3) {
                    p.swap(0, 2);
                }
                out
            }
            PixelFormat::Rgba | PixelFormat::Argb | PixelFormat::Abgr => {
                to_bgra(self.pixel_format, data)
            }
            PixelFormat::MonoWhite => {
                // monowhite bits are inverted monoblack bits; mask the
                // padding bits of the last byte in each row to zero.
                let row_bytes = (self.width as usize).div_ceil(8);
                let mut out = data.to_vec();
                let tail_bits = self.width % 8;
                for row in out.chunks_mut(row_bytes) {
                    for byte in row.iter_mut() {
                        *byte = !*byte;
                    }
                    if tail_bits != 0 {
                        let mask = 0xFFu8 << (8 - tail_bits);
                        if let Some(last) = row.last_mut() {
                            *last &= mask;
                        }
                    }
                }
                out
            }
            _ => data.to_vec(),
        }
    }
}

impl Default for BmpMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Muxer for BmpMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }
        if streams.len() > 1 || streams[0].codec_params.media_type != MediaType::Video {
            return Err(Error::InvalidArgument);
        }
        let params = &streams[0].codec_params;
        if params.width == 0 || params.height == 0 {
            return Err(Error::InvalidArgument);
        }
        self.width = params.width;
        self.height = params.height;
        self.pixel_format = params.pixel_format;
        self.extradata = params.extradata.clone();
        if self.encoding().is_none() {
            return Err(Error::InvalidArgument);
        }
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::InvalidData);
        }
        let encoding = self.encoding().ok_or(Error::InvalidArgument)?;
        let expected = packed_frame_size(self.pixel_format, self.width, self.height)
            .ok_or(Error::InvalidArgument)?;
        let data = packet.data.data();
        if data.len() != expected {
            return Err(Error::InvalidData);
        }

        let bit_count = u32::from(encoding.bit_count);
        let bytes_per_row = (u64::from(self.width) * u64::from(bit_count)).div_ceil(8) as usize;
        let pad = (4 - (bytes_per_row % 4)) % 4;
        let image_bytes = (bytes_per_row + pad) * self.height as usize;
        let header_size = 14 + 40 + encoding.entries.len() * 4;
        let total = header_size + image_bytes;

        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(header_size as u32).to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&encoding.bit_count.to_le_bytes());
        out.extend_from_slice(&encoding.compression.to_le_bytes());
        out.extend_from_slice(&(image_bytes as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for entry in &encoding.entries {
            out.extend_from_slice(&(entry & 0x00FF_FFFF).to_le_bytes());
        }

        let payload = self.converted_payload(data);
        let row_bytes = bytes_per_row;
        for row in (0..self.height as usize).rev() {
            let start = row * row_bytes;
            out.extend_from_slice(&payload[start..start + row_bytes]);
            out.resize(out.len() + pad, 0);
        }
        io.write_bytes(&out)
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        Ok(())
    }
}

/// MuxerFactory registration for `bmp`.
pub struct BmpMuxerFactory;

impl MuxerFactory for BmpMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "bmp",
            long_name: "BMP (Windows and OS/2 bitmap)",
            extensions: "bmp",
            mime_types: "image/bmp",
            // AVFMT_NOTIMESTAMPS | AVFMT_NODIMENSIONS, like FFmpeg's
            // image2pipe muxer.
            flags: OutputFormatFlags::NOTIMESTAMPS.union(OutputFormatFlags::NODIMENSIONS),
            audio_codec: CodecId::None,
            video_codec: CodecId::Bmp,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(BmpMuxer::new()))
    }
}

inventory::submit!(&BmpMuxerFactory as &dyn MuxerFactory);
