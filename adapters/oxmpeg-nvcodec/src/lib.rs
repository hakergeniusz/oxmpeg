#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unsafe_code)]
//! NVIDIA NVDEC hardware decoder adapter for oxmpeg.
//!
//! The adapter is an optional, explicit-only hardware path: its decoder
//! factory registers at priority 40, below the pure-Rust/native decoders
//! (priority 100), so it is never selected unless a caller asks for it by
//! name. Per the project hardware policy it is feature-gated and never
//! replaces the software decoders.
//!
//! * With default features the crate only provides the hand-written FFI
//!   layout definitions in [`ffi`] (checked against the C headers by unit
//!   tests) and registers nothing.
//! * The `nvdec` feature enables the runtime loader, [`probe`], the H.264
//!   decode session (parser, decoder, frame download) and the decoder
//!   factory.
//!
//! M1 decodes 8-bit 4:2:0 H.264 to `yuv420p` frames. Other formats are
//! rejected with a "not yet implemented" error rather than silently decoded
//! by the software path.

pub mod ffi;

#[cfg(feature = "nvdec")]
mod decode;
#[cfg(feature = "nvdec")]
mod loader;

use ffi::cuvid::CudaVideoCodec;

/// NVIDIA video codecs known to the NVDEC API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NvCodec {
    H264,
    Hevc,
    Vp9,
    Av1,
    Vp8,
    Mpeg2,
    Mpeg4,
    Vc1,
    Mpeg1,
    Jpeg,
    H264Svc,
    H264Mvc,
}

impl NvCodec {
    /// Every codec in probe order (most common codecs first).
    pub const ALL: [NvCodec; 12] = [
        NvCodec::H264,
        NvCodec::Hevc,
        NvCodec::Vp9,
        NvCodec::Av1,
        NvCodec::Vp8,
        NvCodec::Mpeg2,
        NvCodec::Mpeg4,
        NvCodec::Vc1,
        NvCodec::Mpeg1,
        NvCodec::Jpeg,
        NvCodec::H264Svc,
        NvCodec::H264Mvc,
    ];

    /// Short lowercase name, e.g. `h264`.
    pub fn name(self) -> &'static str {
        match self {
            NvCodec::H264 => "h264",
            NvCodec::Hevc => "hevc",
            NvCodec::Vp9 => "vp9",
            NvCodec::Av1 => "av1",
            NvCodec::Vp8 => "vp8",
            NvCodec::Mpeg2 => "mpeg2",
            NvCodec::Mpeg4 => "mpeg4",
            NvCodec::Vc1 => "vc1",
            NvCodec::Mpeg1 => "mpeg1",
            NvCodec::Jpeg => "jpeg",
            NvCodec::H264Svc => "h264_svc",
            NvCodec::H264Mvc => "h264_mvc",
        }
    }

    /// The matching `cudaVideoCodec` value from the NVDEC headers.
    pub fn cuda_video_codec(self) -> CudaVideoCodec {
        match self {
            NvCodec::H264 => CudaVideoCodec::H264,
            NvCodec::Hevc => CudaVideoCodec::HEVC,
            NvCodec::Vp9 => CudaVideoCodec::VP9,
            NvCodec::Av1 => CudaVideoCodec::AV1,
            NvCodec::Vp8 => CudaVideoCodec::VP8,
            NvCodec::Mpeg2 => CudaVideoCodec::MPEG2,
            NvCodec::Mpeg4 => CudaVideoCodec::MPEG4,
            NvCodec::Vc1 => CudaVideoCodec::VC1,
            NvCodec::Mpeg1 => CudaVideoCodec::MPEG1,
            NvCodec::Jpeg => CudaVideoCodec::JPEG,
            NvCodec::H264Svc => CudaVideoCodec::H264_SVC,
            NvCodec::H264Mvc => CudaVideoCodec::H264_MVC,
        }
    }
}

/// NVDEC capabilities of one codec on the probed GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecCaps {
    /// Codec these capabilities belong to.
    pub codec: NvCodec,
    /// Whether the GPU can decode this codec at all.
    pub supported: bool,
    /// Minimum supported coded width.
    pub min_width: u16,
    /// Minimum supported coded height.
    pub min_height: u16,
    /// Maximum supported coded width.
    pub max_width: u32,
    /// Maximum supported coded height.
    pub max_height: u32,
    /// Maximum number of macroblocks (`width * height / 256`).
    pub max_mb_count: u32,
    /// Number of NVDEC engines that can decode the codec.
    pub num_nvdecs: u8,
    /// `nOutputFormatMask`: bit per `cudaVideoSurfaceFormat`.
    pub output_format_mask: u16,
    /// Bit `n` set when bit depth `n + 8` is supported.
    pub bit_depth_mask: u32,
    /// Bit `n` set when `cudaVideoChromaFormat` value `n` is supported.
    pub chroma_mask: u32,
}

impl CodecCaps {
    /// Placeholder for a codec that has not been queried yet.
    #[cfg(feature = "nvdec")]
    fn unsupported(codec: NvCodec) -> Self {
        Self {
            codec,
            supported: false,
            min_width: u16::MAX,
            min_height: u16::MAX,
            max_width: 0,
            max_height: 0,
            max_mb_count: 0,
            num_nvdecs: 0,
            output_format_mask: 0,
            bit_depth_mask: 0,
            chroma_mask: 0,
        }
    }
}

/// Capabilities of the first NVIDIA GPU, as reported by `cuvidGetDecoderCaps`.
#[derive(Debug, Clone)]
pub struct NvDecCapabilities {
    /// Device name reported by `cuDeviceGetName`.
    pub device_name: String,
    /// Compute capability as `(major, minor)`.
    pub compute_capability: (i32, i32),
    /// `cuDriverGetVersion` value (`major * 1000 + minor * 10`), when available.
    pub cuda_driver_version: Option<i32>,
    /// Per-codec capabilities in [`NvCodec::ALL`] order.
    pub codecs: Vec<CodecCaps>,
}

/// Probes the first NVIDIA GPU for NVDEC decoder capabilities.
///
/// Returns `None` when the NVIDIA libraries, a GPU or a CUDA context are not
/// available, so callers can fall back to software decoding.
#[cfg(feature = "nvdec")]
pub fn probe() -> Option<NvDecCapabilities> {
    loader::probe()
}

#[cfg(feature = "nvdec")]
mod registration {
    use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
    use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
    use oxmpeg_codec::registry::DecoderFactory;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::error::Result;
    use oxmpeg_core::frame::Frame;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::packet::Packet;

    use crate::decode::NvDecSession;

    static CODEC_DESCRIPTOR: CodecDescriptor = CodecDescriptor {
        id: CodecId::H264,
        media_type: MediaType::Video,
        name: "h264_nvdec",
        long_name: "H.264 / AVC (NVIDIA NVDEC)",
        properties: CodecProperties::REORDER,
        profiles: &[],
    };

    static DECODER_DESCRIPTOR: DecoderDescriptor = DecoderDescriptor {
        codec_id: CodecId::H264,
        name: "h264_nvdec",
        long_name: "H.264 / AVC hardware decoder via NVIDIA NVDEC",
        media_type: MediaType::Video,
        capabilities: CodecCapabilities::HARDWARE,
        properties: CodecProperties::REORDER,
        // Hardware is explicit-only: below the native decoder priority (100).
        priority: 40,
    };

    /// NVDEC-backed decoder factory.
    ///
    /// M1 opens a real NVDEC session for H.264 and downloads decoded frames
    /// to host YUV planes. Creation fails (rather than silently falling back)
    /// when no NVIDIA GPU or driver is available; the registry then keeps the
    /// software decoder for callers that did not ask for `h264_nvdec`.
    pub struct NvDecDecoderFactory;

    impl DecoderFactory for NvDecDecoderFactory {
        fn descriptor(&self) -> &DecoderDescriptor {
            &DECODER_DESCRIPTOR
        }

        fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
            Ok(Box::new(NvDecDecoder {
                codec_descriptor: &CODEC_DESCRIPTOR,
                session: NvDecSession::new(&params)?,
            }))
        }
    }

    struct NvDecDecoder {
        codec_descriptor: &'static CodecDescriptor,
        session: NvDecSession,
    }

    impl Decoder for NvDecDecoder {
        fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
            self.session.send_packet(packet)
        }

        fn receive_frame(&mut self) -> Result<Frame> {
            self.session.receive_frame()
        }

        fn flush(&mut self) {
            self.session.flush();
        }

        fn descriptor(&self) -> &CodecDescriptor {
            self.codec_descriptor
        }
    }

    inventory::submit!(&NvDecDecoderFactory as &dyn DecoderFactory);
}

#[cfg(feature = "nvdec")]
pub use registration::NvDecDecoderFactory;

#[cfg(test)]
mod tests {
    use oxmpeg_codec::registry::find_decoder_by_name;

    const FACTORY_NAME: &str = "h264_nvdec";

    #[test]
    fn nvcodec_names_and_cuda_values_are_unique() {
        let mut names = crate::NvCodec::ALL.map(|codec| codec.name()).to_vec();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), crate::NvCodec::ALL.len());

        let mut values = crate::NvCodec::ALL
            .map(|codec| codec.cuda_video_codec().0)
            .to_vec();
        values.sort_unstable();
        values.dedup();
        assert_eq!(values.len(), crate::NvCodec::ALL.len());
    }

    #[cfg(not(feature = "nvdec"))]
    #[test]
    fn registers_nothing_without_feature() {
        assert!(find_decoder_by_name(FACTORY_NAME).is_none());
    }

    #[cfg(feature = "nvdec")]
    #[test]
    fn factory_registers_as_explicit_hardware() {
        let factory = find_decoder_by_name(FACTORY_NAME).expect("nvdec factory registered");
        assert_eq!(factory.descriptor().priority, 40);
        assert!(
            factory
                .descriptor()
                .capabilities
                .contains(oxmpeg_codec::descriptor::CodecCapabilities::HARDWARE)
        );
    }

    #[cfg(feature = "nvdec")]
    #[test]
    fn probe_reports_capabilities() {
        match crate::probe() {
            Some(caps) => {
                println!(
                    "NVDEC device: {} (compute {}.{})",
                    caps.device_name, caps.compute_capability.0, caps.compute_capability.1
                );
                if let Some(version) = caps.cuda_driver_version {
                    println!("CUDA driver version: {version}");
                }
                for codec in &caps.codecs {
                    if codec.supported {
                        println!(
                            "  {:9} min {}x{} max {}x{} mb {} nvdecs {} bitdepth 0x{:x} chroma 0x{:x} outfmt 0x{:x}",
                            codec.codec.name(),
                            codec.min_width,
                            codec.min_height,
                            codec.max_width,
                            codec.max_height,
                            codec.max_mb_count,
                            codec.num_nvdecs,
                            codec.bit_depth_mask,
                            codec.chroma_mask,
                            codec.output_format_mask,
                        );
                    } else {
                        println!("  {:9} unsupported", codec.codec.name());
                    }
                }
                assert_eq!(caps.codecs.len(), crate::NvCodec::ALL.len());
                if let Some(h264) = caps
                    .codecs
                    .iter()
                    .find(|codec| codec.codec == crate::NvCodec::H264)
                    && h264.supported
                {
                    assert!(u32::from(h264.min_width) <= h264.max_width);
                    assert!(u32::from(h264.min_height) <= h264.max_height);
                    assert_ne!(h264.bit_depth_mask & 1, 0, "8-bit H.264 supported");
                }
            }
            None => {
                eprintln!("NVDEC probe returned None (no NVIDIA GPU or driver available)");
            }
        }
    }
}
