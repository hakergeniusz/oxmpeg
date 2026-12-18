//! FATE integration gate for the feature-gated NVDEC adapter.
//!
//! NVDEC is optional, explicit-only hardware: the tests here never require a
//! GPU. The selection test asserts the hardware decoder can never win over
//! the native software decoder, and the probe test skips cleanly when no
//! NVIDIA GPU/driver is available.

use oxmpeg_codec::descriptor::CodecCapabilities;
use oxmpeg_codec::registry::{find_decoder, find_decoder_by_name};
use oxmpeg_core::codec_id::CodecId;

// Link the NVDEC adapter (compiled with its `nvdec` feature) into this binary.
use oxmpeg_nvcodec as _;
// The native H.264 decoder the hardware path must never outrank.
use oxmpeg_codec_h264 as _;

#[test]
fn nvdec_is_explicit_only_and_never_auto_selected() {
    let native = find_decoder(CodecId::H264).expect("H.264 software decoder not registered");
    assert_ne!(
        native.descriptor().name,
        "h264_nvdec",
        "hardware decoder was selected by default"
    );
    assert!(
        native.descriptor().priority >= 100,
        "native H.264 decoder priority {} is below the NVDEC priority 40",
        native.descriptor().priority
    );

    let nvdec = find_decoder_by_name("h264_nvdec").expect("NVDEC adapter not registered");
    assert_eq!(nvdec.descriptor().priority, 40);
    assert!(
        nvdec
            .descriptor()
            .capabilities
            .contains(CodecCapabilities::HARDWARE),
        "NVDEC factory is not marked as HARDWARE"
    );
}

#[test]
fn nvdec_probe_skips_without_hardware() {
    match oxmpeg_nvcodec::probe() {
        None => {
            // No NVIDIA GPU, driver or CUDA context: the documented fallback
            // is a clean None, never a panic or an error.
            eprintln!("SKIP: no NVIDIA GPU/NVDEC available on this machine");
        }
        Some(caps) => {
            assert!(!caps.device_name.is_empty(), "probed device has no name");
            assert_eq!(
                caps.codecs.len(),
                oxmpeg_nvcodec::NvCodec::ALL.len(),
                "probe must report every known codec"
            );
            for codec in &caps.codecs {
                if codec.supported {
                    assert!(u32::from(codec.min_width) <= codec.max_width);
                    assert!(u32::from(codec.min_height) <= codec.max_height);
                    assert!(codec.num_nvdecs >= 1);
                }
            }
        }
    }
}
