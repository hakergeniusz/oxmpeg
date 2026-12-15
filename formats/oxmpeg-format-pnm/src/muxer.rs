//! PNM muxer, mirroring FFmpeg's libavcodec/pnmenc.c and pamenc.c output.
//!
//! Packets carry one tightly packed frame in the stream pixel format (see
//! the crate docs); the concrete flavour is chosen from that format:
//! monowhite writes `P4`, gray `P5`, rgb `P6`, and alpha formats plus
//! monoblack write PAM (`P7`) with the pamenc.c header layout. The
//! little-endian 16-bit variants are byte-swapped to the big-endian file
//! representation, and BGR-ordered inputs are channel-swapped to RGB (the
//! conversions FFmpeg performs with swscale before its encoders run).
//! Each packet is written as a complete image, so several packets produce
//! a concatenated image2pipe-style stream.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

/// Tightly packed packet size for `pixel_format` at `width` x `height`,
/// or `None` when the muxer cannot write that pixel format.
pub fn packed_frame_size(pixel_format: PixelFormat, width: u32, height: u32) -> Option<usize> {
    let pixels = (width as u64).checked_mul(u64::from(height))?;
    let bytes = match pixel_format {
        PixelFormat::MonoWhite | PixelFormat::MonoBlack => {
            u64::from(width.div_ceil(8)).checked_mul(u64::from(height))?
        }
        PixelFormat::Gray8 => pixels,
        PixelFormat::Gray16be | PixelFormat::Gray16le => pixels.checked_mul(2)?,
        PixelFormat::Rgb24 | PixelFormat::Bgr24 => pixels.checked_mul(3)?,
        PixelFormat::Ya8 => pixels.checked_mul(2)?,
        PixelFormat::Ya16be | PixelFormat::Ya16le => pixels.checked_mul(4)?,
        PixelFormat::Rgb48be | PixelFormat::Rgb48le => pixels.checked_mul(6)?,
        PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Argb | PixelFormat::Abgr => {
            pixels.checked_mul(4)?
        }
        PixelFormat::Rgba64be | PixelFormat::Rgba64le => pixels.checked_mul(8)?,
        _ => return None,
    };
    usize::try_from(bytes).ok()
}

fn swap16_samples(data: &[u8]) -> Vec<u8> {
    data.chunks_exact(2).flat_map(|c| [c[1], c[0]]).collect()
}

fn swap_rb(data: &[u8], step: usize) -> Vec<u8> {
    let mut out = data.to_vec();
    for pixel in out.chunks_exact_mut(step) {
        pixel.swap(0, 2);
    }
    out
}

/// PNM muxer state.
pub struct PnmMuxer {
    header_written: bool,
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
}

impl PnmMuxer {
    pub fn new() -> Self {
        Self {
            header_written: false,
            width: 0,
            height: 0,
            pixel_format: PixelFormat::None,
        }
    }

    fn header(&self) -> Option<Vec<u8>> {
        let (w, h) = (self.width, self.height);
        let plain = |kind: u8, maxval: Option<u32>| {
            let mut s = format!("P{}\n{w} {h}\n", kind as char);
            if let Some(maxval) = maxval {
                s.push_str(&format!("{maxval}\n"));
            }
            s.into_bytes()
        };
        let pam = |depth: u32, maxval: u32, tuple: &str| {
            format!(
                "P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH {depth}\nMAXVAL {maxval}\nTUPLTYPE {tuple}\nENDHDR\n"
            )
            .into_bytes()
        };
        Some(match self.pixel_format {
            PixelFormat::MonoWhite => plain(b'4', None),
            PixelFormat::Gray8 => plain(b'5', Some(255)),
            PixelFormat::Gray16be | PixelFormat::Gray16le => plain(b'5', Some(65535)),
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => plain(b'6', Some(255)),
            PixelFormat::Rgb48be | PixelFormat::Rgb48le => plain(b'6', Some(65535)),
            PixelFormat::MonoBlack => pam(1, 1, "BLACKANDWHITE"),
            PixelFormat::Ya8 => pam(2, 255, "GRAYSCALE_ALPHA"),
            PixelFormat::Ya16be | PixelFormat::Ya16le => pam(2, 65535, "GRAYSCALE_ALPHA"),
            PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Argb | PixelFormat::Abgr => {
                pam(4, 255, "RGB_ALPHA")
            }
            PixelFormat::Rgba64be | PixelFormat::Rgba64le => pam(4, 65535, "RGB_ALPHA"),
            _ => return None,
        })
    }

    fn payload(&self, data: &[u8]) -> Vec<u8> {
        match self.pixel_format {
            PixelFormat::Bgr24 => swap_rb(data, 3),
            PixelFormat::Rgb48le | PixelFormat::Gray16le => swap16_samples(data),
            PixelFormat::Rgb48be | PixelFormat::Gray16be => data.to_vec(),
            PixelFormat::MonoBlack => {
                // PNMs monoblack raster is one 0/1 byte per pixel (pamenc.c).
                let row_bytes = (self.width as usize).div_ceil(8);
                let mut out = Vec::with_capacity((self.width * self.height) as usize);
                for row in data.chunks(row_bytes) {
                    for x in 0..self.width as usize {
                        out.push((row[x / 8] >> (7 - (x % 8))) & 1);
                    }
                }
                out
            }
            PixelFormat::Ya16le | PixelFormat::Rgba64le => swap16_samples(data),
            PixelFormat::Ya16be | PixelFormat::Rgba64be => data.to_vec(),
            PixelFormat::Bgra => swap_rb(data, 4),
            PixelFormat::Argb => {
                // A,R,G,B -> R,G,B,A
                let mut out = Vec::with_capacity(data.len());
                for p in data.chunks_exact(4) {
                    out.extend_from_slice(&[p[1], p[2], p[3], p[0]]);
                }
                out
            }
            PixelFormat::Abgr => {
                // A,B,G,R -> R,G,B,A
                let mut out = Vec::with_capacity(data.len());
                for p in data.chunks_exact(4) {
                    out.extend_from_slice(&[p[3], p[2], p[1], p[0]]);
                }
                out
            }
            _ => data.to_vec(),
        }
    }
}

impl Default for PnmMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Muxer for PnmMuxer {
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
        if packed_frame_size(params.pixel_format, params.width, params.height).is_none() {
            return Err(Error::InvalidArgument);
        }
        self.width = params.width;
        self.height = params.height;
        self.pixel_format = params.pixel_format;
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::InvalidData);
        }
        let expected = packed_frame_size(self.pixel_format, self.width, self.height)
            .ok_or(Error::InvalidArgument)?;
        let data = packet.data.data();
        if data.len() != expected {
            return Err(Error::InvalidData);
        }
        let header = self.header().ok_or(Error::InvalidArgument)?;
        io.write_bytes(&header)?;
        io.write_bytes(&self.payload(data))
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        Ok(())
    }
}

/// MuxerFactory registration for `pnm`.
pub struct PnmMuxerFactory;

impl MuxerFactory for PnmMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "pnm",
            long_name: "PNM (Portable AnyMap) image",
            extensions: "pnm,ppm,pgm,pbm,pam",
            mime_types: "",
            // AVFMT_NOTIMESTAMPS | AVFMT_NODIMENSIONS, like FFmpeg's
            // image2pipe muxer.
            flags: OutputFormatFlags::NOTIMESTAMPS.union(OutputFormatFlags::NODIMENSIONS),
            audio_codec: CodecId::None,
            video_codec: CodecId::Ppm,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(PnmMuxer::new()))
    }
}

inventory::submit!(&PnmMuxerFactory as &dyn MuxerFactory);
