use oxmpeg_nvcodec::probe as nvdec_probe;
use oxmpeg_vkvideo::probe as vk_probe;

#[test]
fn nvdec_probe_returns_none_without_feature() {
    // Without the `nvdec` feature the NVDEC probe returns None.
    assert!(nvdec_probe().is_none(), "NVDEC probe should return None when `nvdec` feature is not enabled");
}

#[test]
fn vk_probe_returns_none_without_feature() {
    // Without the `vulkan-video` feature the Vulkan probe returns None.
    assert!(vk_probe().is_none(), "Vulkan probe should return None when `vulkan-video` feature is not enabled");
}