#![deny(unsafe_op_in_unsafe_fn)]
//! Vulkan video decode adapter for oxmpeg.
//!
//! This crate is the hardware-acceleration boundary for Vulkan video decoding:
//! it is the only place in the workspace that talks to the Vulkan loader, and
//! it does so through the `ash` bindings (generated from `vk.xml`), so no
//! hand-written FFI for the Vulkan API is involved.
//!
//! All Vulkan runtime code is gated behind the `vulkan-video` cargo feature
//! (off by default):
//!
//! - Without the feature the crate exposes the capability data types and
//!   [`probe`] always returns `None`. Nothing is registered with the codec
//!   registry, and the crate builds and tests pass on machines without a
//!   Vulkan loader.
//! - With the feature [`probe`] loads the Vulkan loader, creates a Vulkan 1.3
//!   instance, picks a physical device that exposes a video decode queue
//!   family, creates a device with that queue, and queries the H.264/H.265
//!   decode capabilities plus the picture formats accepted for decode output
//!   and the decoded picture buffer.
//!
//! M0 scope: device setup and capability probing only. Creating a video
//! session and decoding an H.264 IDR frame arrive in M1, which is also when
//! the hardware decoder will be registered through `inventory`; M0 registers
//! nothing.

use std::fmt;

use ash::vk;

use oxmpeg_core::codec_id::CodecId;

/// Video codecs the Vulkan video adapter knows about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VideoCodec {
    /// ITU-T H.264 / MPEG-4 AVC.
    H264,
    /// ITU-T H.265 / HEVC.
    H265,
}

impl VideoCodec {
    /// The matching oxmpeg codec id.
    pub fn codec_id(self) -> CodecId {
        match self {
            VideoCodec::H264 => CodecId::H264,
            VideoCodec::H265 => CodecId::Hevc,
        }
    }

    /// Short human readable codec name.
    pub fn name(self) -> &'static str {
        match self {
            VideoCodec::H264 => "H.264",
            VideoCodec::H265 => "H.265",
        }
    }
}

impl fmt::Display for VideoCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One image format accepted by the video decoder for the queried image usage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PictureFormat {
    /// Raw `VkFormat` value.
    pub vk_format: i32,
    /// Vulkan format name, e.g. `G8_B8R8_2PLANE_420_UNORM`.
    pub name: String,
    /// Raw `VkImageUsageFlags` reported for this format.
    pub image_usage: u32,
}

impl PictureFormat {
    /// Raw `VkFormat` of NV12 (`VK_FORMAT_G8_B8R8_2PLANE_420_UNORM`).
    pub const NV12: i32 = vk::Format::G8_B8R8_2PLANE_420_UNORM.as_raw();
    /// Raw `VkFormat` of P010
    /// (`VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16`).
    pub const P010: i32 = vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16.as_raw();

    /// Whether this is NV12, the usual 8-bit 4:2:0 semi-planar decode output.
    pub fn is_nv12(&self) -> bool {
        self.vk_format == Self::NV12
    }

    /// Whether this is P010, the usual 10-bit 4:2:0 semi-planar decode output.
    pub fn is_p010(&self) -> bool {
        self.vk_format == Self::P010
    }
}

/// Decode capabilities for one codec at one bit depth.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecCaps {
    /// Codec the capabilities were queried for.
    pub codec: VideoCodec,
    /// Bit depth of the queried 4:2:0 profile (8 or 10).
    pub bit_depth: u32,
    /// `StdVideoH264ProfileIdc` / `StdVideoH265ProfileIdc` that was accepted.
    pub profile_idc: u32,
    /// `VkVideoCapabilitiesKHR::maxDpbSlots`.
    pub max_dpb_slots: u32,
    /// `VkVideoCapabilitiesKHR::maxActiveReferencePictures`.
    pub max_active_reference_pictures: u32,
    /// `VkVideoCapabilitiesKHR::minBitstreamBufferOffsetAlignment`.
    pub min_bitstream_buffer_offset_alignment: u64,
    /// `VkVideoCapabilitiesKHR::minBitstreamBufferSizeAlignment`.
    pub min_bitstream_buffer_size_alignment: u64,
    /// `VkVideoCapabilitiesKHR::minCodedExtent` as `(width, height)`.
    pub min_coded_extent: (u32, u32),
    /// `VkVideoCapabilitiesKHR::maxCodedExtent` as `(width, height)`.
    pub max_coded_extent: (u32, u32),
    /// Raw `VkVideoCapabilityFlagsKHR`.
    pub capability_flags: u32,
    /// Raw `VkVideoDecodeCapabilityFlagsKHR`.
    pub decode_flags: u32,
    /// Codec-specific `maxLevelIdc`.
    pub max_level_idc: u32,
    /// Formats the decoder accepts for decode output + DPB images.
    pub picture_formats: Vec<PictureFormat>,
}

impl CodecCaps {
    /// Whether protected content is supported.
    pub fn protected_content(&self) -> bool {
        self.capability_flags & vk::VideoCapabilityFlagsKHR::PROTECTED_CONTENT.as_raw() != 0
    }

    /// Whether the DPB needs separate reference images.
    pub fn separate_reference_images(&self) -> bool {
        self.capability_flags & vk::VideoCapabilityFlagsKHR::SEPARATE_REFERENCE_IMAGES.as_raw() != 0
    }

    /// Whether decode output and DPB images may be the same image.
    pub fn dpb_and_output_coincide(&self) -> bool {
        self.decode_flags & vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE.as_raw() != 0
    }

    /// Whether decode output and DPB images may be distinct images.
    pub fn dpb_and_output_distinct(&self) -> bool {
        self.decode_flags & vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_DISTINCT.as_raw() != 0
    }
}

/// Result of a successful Vulkan video probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoCaps {
    /// Name of the physical device that was picked.
    pub device_name: String,
    /// Vulkan API version of the physical device as `(major, minor, patch)`.
    pub api_version: (u32, u32, u32),
    /// Queue family index used for video decode.
    pub queue_family_index: u32,
    /// Per-codec capabilities that could be queried.
    pub codecs: Vec<CodecCaps>,
}

impl fmt::Display for VideoCaps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (major, minor, patch) = self.api_version;
        writeln!(
            f,
            "Vulkan video caps: {} (Vulkan {major}.{minor}.{patch}), video decode queue family {}",
            self.device_name, self.queue_family_index
        )?;
        for (index, codec) in self.codecs.iter().enumerate() {
            if index > 0 {
                writeln!(f)?;
            }
            write!(f, "{codec}")?;
        }
        Ok(())
    }
}

impl fmt::Display for CodecCaps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "  {} {}-bit (profile idc {}): maxDpbSlots={} maxActiveReferencePictures={} maxLevelIdc={}",
            self.codec,
            self.bit_depth,
            self.profile_idc,
            self.max_dpb_slots,
            self.max_active_reference_pictures,
            self.max_level_idc
        )?;
        writeln!(
            f,
            "    minBitstreamBufferSizeAlignment={} (offset alignment {}), coded extent {}x{}..{}x{}",
            self.min_bitstream_buffer_size_alignment,
            self.min_bitstream_buffer_offset_alignment,
            self.min_coded_extent.0,
            self.min_coded_extent.1,
            self.max_coded_extent.0,
            self.max_coded_extent.1
        )?;
        writeln!(
            f,
            "    capability flags: {} ({:#x})",
            capability_flag_names(self.capability_flags),
            self.capability_flags
        )?;
        writeln!(
            f,
            "    decode flags: {} ({:#x}) [dpb/output coincide={} distinct={}]",
            decode_flag_names(self.decode_flags),
            self.decode_flags,
            self.dpb_and_output_coincide(),
            self.dpb_and_output_distinct()
        )?;
        writeln!(f, "    picture formats:")?;
        for format in &self.picture_formats {
            let tag = if format.is_nv12() {
                " [NV12]"
            } else if format.is_p010() {
                " [P010]"
            } else {
                ""
            };
            writeln!(
                f,
                "      {}{} (image usage {:#x})",
                format.name, tag, format.image_usage
            )?;
        }
        Ok(())
    }
}

/// Names of the set bits in a raw `VkVideoCapabilityFlagsKHR`.
fn capability_flag_names(flags: u32) -> String {
    let mut names = Vec::new();
    if flags & vk::VideoCapabilityFlagsKHR::PROTECTED_CONTENT.as_raw() != 0 {
        names.push("PROTECTED_CONTENT");
    }
    if flags & vk::VideoCapabilityFlagsKHR::SEPARATE_REFERENCE_IMAGES.as_raw() != 0 {
        names.push("SEPARATE_REFERENCE_IMAGES");
    }
    join_or_none(&names)
}

/// Names of the set bits in a raw `VkVideoDecodeCapabilityFlagsKHR`.
fn decode_flag_names(flags: u32) -> String {
    let mut names = Vec::new();
    if flags & vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE.as_raw() != 0 {
        names.push("DPB_AND_OUTPUT_COINCIDE");
    }
    if flags & vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_DISTINCT.as_raw() != 0 {
        names.push("DPB_AND_OUTPUT_DISTINCT");
    }
    join_or_none(&names)
}

fn join_or_none(names: &[&str]) -> String {
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(" | ")
    }
}

/// Probe Vulkan video decode capabilities on the first suitable GPU.
///
/// Returns `None` when the crate is built without the `vulkan-video` feature,
/// when the Vulkan loader cannot be loaded, or when no physical device exposes
/// a video decode queue. With the feature enabled the reason is logged through
/// `tracing::warn`.
#[cfg(not(feature = "vulkan-video"))]
pub fn probe() -> Option<VideoCaps> {
    None
}

/// Probe Vulkan video decode capabilities on the first suitable GPU.
///
/// Returns `None` when the Vulkan loader cannot be loaded or when no physical
/// device exposes a video decode queue; the reason is logged through
/// `tracing::warn`.
#[cfg(feature = "vulkan-video")]
pub fn probe() -> Option<VideoCaps> {
    match vulkan::probe() {
        Ok(caps) => Some(caps),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan video probe failed");
            None
        }
    }
}

#[cfg(feature = "vulkan-video")]
mod vulkan {
    //! The only module that talks to the Vulkan loader.
    //!
    //! Every `unsafe` block documents its invariants with a `SAFETY` comment.

    use std::ffi::{CStr, c_char};

    use ash::vk;

    use super::{CodecCaps, PictureFormat, VideoCaps, VideoCodec};

    /// Video extensions enabled on the instance when the loader exposes them.
    const VIDEO_INSTANCE_EXTENSIONS: [&CStr; 4] = [
        ash::khr::video_queue::NAME,
        ash::khr::video_decode_queue::NAME,
        ash::khr::video_decode_h264::NAME,
        ash::khr::video_decode_h265::NAME,
    ];

    /// Video extensions enabled on the device when the GPU exposes them.
    const VIDEO_DEVICE_EXTENSIONS: [&CStr; 5] = [
        ash::khr::video_queue::NAME,
        ash::khr::video_decode_queue::NAME,
        ash::khr::video_decode_h264::NAME,
        ash::khr::video_decode_h265::NAME,
        ash::khr::video_maintenance1::NAME,
    ];

    /// Codec/bit-depth combinations the probe queries.
    const CODEC_JOBS: [(VideoCodec, u32); 3] = [
        (VideoCodec::H264, 8),
        (VideoCodec::H265, 8),
        (VideoCodec::H265, 10),
    ];

    /// A physical device picked for video decoding.
    struct GpuInfo {
        physical_device: vk::PhysicalDevice,
        name: String,
        api_version: (u32, u32, u32),
        queue_family_index: u32,
    }

    pub(super) fn probe() -> Result<VideoCaps, String> {
        // SAFETY: loading the Vulkan loader has no preconditions. The returned
        // `Entry` owns the loader handle and outlives every object created from
        // it below.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|err| format!("cannot load the Vulkan loader: {err}"))?;
        let instance = create_instance(&entry)?;
        let result = probe_with_instance(&entry, &instance);
        // SAFETY: `instance` was created from `entry` in this function, every
        // object created from it is gone again, and it is destroyed exactly once.
        unsafe { instance.destroy_instance(None) };
        result
    }

    fn create_instance(entry: &ash::Entry) -> Result<ash::Instance, String> {
        // SAFETY: version query on a loaded loader; it needs no Vulkan objects.
        let loader_version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|err| format!("vkEnumerateInstanceVersion failed: {err:?}"))?
            .unwrap_or(vk::API_VERSION_1_0);
        if loader_version < vk::API_VERSION_1_3 {
            let (major, minor, patch) = unpack_version(loader_version);
            return Err(format!(
                "Vulkan loader {major}.{minor}.{patch} is older than the required 1.3"
            ));
        }

        // SAFETY: enumerating instance extensions only needs a loaded loader.
        let available = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|err| format!("vkEnumerateInstanceExtensionProperties failed: {err:?}"))?;
        let enabled = supported_extensions(&available, &VIDEO_INSTANCE_EXTENSIONS);
        let enabled_ptrs = extension_ptrs(&enabled);

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"oxmpeg-vkvideo")
            .application_version(vk::make_api_version(0, 0, 2, 0))
            .api_version(vk::API_VERSION_1_3);
        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&enabled_ptrs);

        // SAFETY: every pointer in `create_info` refers to a local that outlives
        // the call, the extension names were reported by this loader, and no
        // allocation callbacks are passed.
        unsafe { entry.create_instance(&create_info, None) }
            .map_err(|err| format!("vkCreateInstance failed: {err:?}"))
    }

    fn probe_with_instance(
        entry: &ash::Entry,
        instance: &ash::Instance,
    ) -> Result<VideoCaps, String> {
        let gpu = pick_gpu(instance)?;
        let device = create_device(instance, &gpu)?;
        let result = query_caps(entry, instance, &gpu);
        // SAFETY: `device` was created in this function, no child objects exist,
        // and it is destroyed exactly once.
        unsafe { device.destroy_device(None) };
        result
    }

    fn pick_gpu(instance: &ash::Instance) -> Result<GpuInfo, String> {
        // SAFETY: `instance` is valid; the returned handles are owned by it.
        let devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|err| format!("vkEnumeratePhysicalDevices failed: {err:?}"))?;

        let mut candidates = Vec::new();
        for physical_device in devices {
            // SAFETY: `physical_device` was enumerated from this instance.
            let properties = unsafe { instance.get_physical_device_properties(physical_device) };
            let name = properties
                .device_name_as_c_str()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|_| format!("<unnamed device {physical_device:?}>"));

            // SAFETY: same instance/device pair as above.
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
            let Some((index, _)) = families.iter().enumerate().find(|(_, family)| {
                family
                    .queue_flags
                    .contains(vk::QueueFlags::VIDEO_DECODE_KHR)
            }) else {
                continue;
            };

            candidates.push(GpuInfo {
                physical_device,
                name,
                api_version: unpack_version(properties.api_version),
                queue_family_index: index as u32,
            });
        }

        if candidates.is_empty() {
            return Err(
                "no Vulkan physical device exposes a video decode queue family".to_string(),
            );
        }
        // Prefer the machine's RTX 3050 over software rasterizers that also
        // advertise a video decode queue.
        let index = candidates
            .iter()
            .position(|gpu| gpu.name.contains("RTX 3050"))
            .unwrap_or(0);
        Ok(candidates.swap_remove(index))
    }

    fn create_device(instance: &ash::Instance, gpu: &GpuInfo) -> Result<ash::Device, String> {
        // SAFETY: `gpu.physical_device` was enumerated from this instance.
        let available =
            unsafe { instance.enumerate_device_extension_properties(gpu.physical_device) }
                .map_err(|err| format!("vkEnumerateDeviceExtensionProperties failed: {err:?}"))?;
        let enabled = supported_extensions(&available, &VIDEO_DEVICE_EXTENSIONS);
        for required in [
            ash::khr::video_queue::NAME,
            ash::khr::video_decode_queue::NAME,
        ] {
            if !enabled.contains(&required) {
                return Err(format!(
                    "the GPU does not support the required Vulkan video extension {required:?}"
                ));
            }
        }
        let enabled_ptrs = extension_ptrs(&enabled);

        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(gpu.queue_family_index)
            .queue_priorities(&priorities);
        let queue_infos = [queue_info];
        let create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&enabled_ptrs);

        // SAFETY: every pointer in `create_info` refers to a local that outlives
        // the call; the queue family was selected for its video decode flag.
        unsafe { instance.create_device(gpu.physical_device, &create_info, None) }
            .map_err(|err| format!("vkCreateDevice failed: {err:?}"))
    }

    fn query_caps(
        entry: &ash::Entry,
        instance: &ash::Instance,
        gpu: &GpuInfo,
    ) -> Result<VideoCaps, String> {
        let video = ash::khr::video_queue::Instance::new(entry, instance);

        let mut codecs = Vec::new();
        for (codec, bit_depth) in CODEC_JOBS {
            match query_codec_caps(&video, gpu.physical_device, codec, bit_depth) {
                Ok(caps) => codecs.push(caps),
                Err(err) => tracing::debug!(
                    codec = %codec,
                    bit_depth,
                    error = %err,
                    "Vulkan video codec probe skipped"
                ),
            }
        }

        if codecs.is_empty() {
            return Err("the GPU reported no H.264/H.265 decode capabilities".to_string());
        }

        Ok(VideoCaps {
            device_name: gpu.name.clone(),
            api_version: gpu.api_version,
            queue_family_index: gpu.queue_family_index,
            codecs,
        })
    }

    fn query_codec_caps(
        video: &ash::khr::video_queue::Instance,
        physical_device: vk::PhysicalDevice,
        codec: VideoCodec,
        bit_depth: u32,
    ) -> Result<CodecCaps, String> {
        let depth = match bit_depth {
            8 => vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            10 => vk::VideoComponentBitDepthFlagsKHR::TYPE_10,
            other => return Err(format!("unsupported bit depth {other}")),
        };

        // The codec-specific profile info and the usage hint both extend
        // VkVideoProfileInfoKHR, so they are chained onto it.
        let mut usage = vk::VideoDecodeUsageInfoKHR::default()
            .video_usage_hints(vk::VideoDecodeUsageFlagsKHR::DEFAULT);
        let mut h264_profile = vk::VideoDecodeH264ProfileInfoKHR::default()
            .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE);
        let mut h265_profile = vk::VideoDecodeH265ProfileInfoKHR::default();

        let mut last_error = String::new();
        for &profile_idc in profile_candidates(codec, bit_depth) {
            h264_profile.std_profile_idc = profile_idc;
            h265_profile.std_profile_idc = profile_idc;

            let mut profile = vk::VideoProfileInfoKHR::default()
                .video_codec_operation(codec_operation(codec))
                .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
                .luma_bit_depth(depth)
                .chroma_bit_depth(depth)
                .push_next(&mut usage);
            profile = match codec {
                VideoCodec::H264 => profile.push_next(&mut h264_profile),
                VideoCodec::H265 => profile.push_next(&mut h265_profile),
            };

            // Codec-specific capabilities extend VkVideoCapabilitiesKHR, and
            // the decode capabilities extend it as well.
            let mut decode_caps = vk::VideoDecodeCapabilitiesKHR::default();
            let mut h264_caps = vk::VideoDecodeH264CapabilitiesKHR::default();
            let mut h265_caps = vk::VideoDecodeH265CapabilitiesKHR::default();
            let mut caps = vk::VideoCapabilitiesKHR::default().push_next(&mut decode_caps);
            caps = match codec {
                VideoCodec::H264 => caps.push_next(&mut h264_caps),
                VideoCodec::H265 => caps.push_next(&mut h265_caps),
            };

            let get_caps = video.fp().get_physical_device_video_capabilities_khr;
            // SAFETY: `profile` is a valid pNext chain of initialized std-video
            // profile structs, and `caps` is a valid chain of writable capability
            // structs, all alive for the duration of the call.
            let result = unsafe { get_caps(physical_device, &profile, &mut caps) };
            if result != vk::Result::SUCCESS {
                last_error = format!(
                    "vkGetPhysicalDeviceVideoCapabilitiesKHR({codec}, {bit_depth}-bit, profile {profile_idc}) failed: {result:?}"
                );
                continue;
            }

            let max_dpb_slots = caps.max_dpb_slots;
            let max_active_reference_pictures = caps.max_active_reference_pictures;
            let min_bitstream_buffer_offset_alignment = caps.min_bitstream_buffer_offset_alignment;
            let min_bitstream_buffer_size_alignment = caps.min_bitstream_buffer_size_alignment;
            let min_coded_extent = (caps.min_coded_extent.width, caps.min_coded_extent.height);
            let max_coded_extent = (caps.max_coded_extent.width, caps.max_coded_extent.height);
            let capability_flags = caps.flags.as_raw();
            // `caps` is not used past this point, so the borrows of the chained
            // structs end and their (driver-written) fields can be read.
            let decode_flags = decode_caps.flags.as_raw();
            let max_level_idc = match codec {
                VideoCodec::H264 => h264_caps.max_level_idc,
                VideoCodec::H265 => h265_caps.max_level_idc,
            };

            let picture_formats =
                query_picture_formats(video, physical_device, &profile, bit_depth)?;

            return Ok(CodecCaps {
                codec,
                bit_depth,
                profile_idc,
                max_dpb_slots,
                max_active_reference_pictures,
                min_bitstream_buffer_offset_alignment,
                min_bitstream_buffer_size_alignment,
                min_coded_extent,
                max_coded_extent,
                capability_flags,
                decode_flags,
                max_level_idc,
                picture_formats,
            });
        }

        Err(last_error)
    }

    fn query_picture_formats(
        video: &ash::khr::video_queue::Instance,
        physical_device: vk::PhysicalDevice,
        profile: &vk::VideoProfileInfoKHR<'_>,
        bit_depth: u32,
    ) -> Result<Vec<PictureFormat>, String> {
        let mut profile_list =
            vk::VideoProfileListInfoKHR::default().profiles(std::slice::from_ref(profile));

        // Decode output images must be writable as decode destination and as
        // DPB references; transfer source is needed for readback (M1).
        let full_usage = vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
            | vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
            | vk::ImageUsageFlags::TRANSFER_SRC;
        let mut formats = query_format_properties(
            video,
            physical_device,
            &mut profile_list,
            full_usage,
            bit_depth,
        )?;
        if formats.is_empty() {
            // Some drivers restrict the transfer usage; fall back to the
            // decode-only usage so the capability report is still useful.
            formats = query_format_properties(
                video,
                physical_device,
                &mut profile_list,
                vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
                    | vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR,
                bit_depth,
            )?;
        }
        Ok(formats)
    }

    fn query_format_properties(
        video: &ash::khr::video_queue::Instance,
        physical_device: vk::PhysicalDevice,
        profile_list: &mut vk::VideoProfileListInfoKHR<'_>,
        image_usage: vk::ImageUsageFlags,
        bit_depth: u32,
    ) -> Result<Vec<PictureFormat>, String> {
        let format_info = vk::PhysicalDeviceVideoFormatInfoKHR::default()
            .image_usage(image_usage)
            .push_next(profile_list);

        let get_formats = video.fp().get_physical_device_video_format_properties_khr;
        let mut count = 0u32;
        // SAFETY: `format_info` is a valid pNext chain, `count` is a valid out
        // pointer and a null properties pointer only asks for the count.
        let mut result = unsafe {
            get_formats(
                physical_device,
                &format_info,
                &mut count,
                std::ptr::null_mut(),
            )
        };
        if result != vk::Result::SUCCESS {
            return Err(format!(
                "vkGetPhysicalDeviceVideoFormatPropertiesKHR({bit_depth}-bit) count query failed: {result:?}"
            ));
        }
        if count == 0 {
            return Ok(Vec::new());
        }

        let mut properties = vec![vk::VideoFormatPropertiesKHR::default(); count as usize];
        // SAFETY: `properties` has room for `count` entries, each initialized
        // with the required sType, and `format_info` outlives the call.
        result = unsafe {
            get_formats(
                physical_device,
                &format_info,
                &mut count,
                properties.as_mut_ptr(),
            )
        };
        if result != vk::Result::SUCCESS && result != vk::Result::INCOMPLETE {
            return Err(format!(
                "vkGetPhysicalDeviceVideoFormatPropertiesKHR({bit_depth}-bit) failed: {result:?}"
            ));
        }
        properties.truncate(count as usize);

        let mut formats: Vec<PictureFormat> = Vec::new();
        for property in properties {
            let format = PictureFormat {
                vk_format: property.format.as_raw(),
                name: format!("{:?}", property.format),
                image_usage: property.image_usage_flags.as_raw(),
            };
            if !formats.iter().any(|seen| {
                seen.vk_format == format.vk_format && seen.image_usage == format.image_usage
            }) {
                formats.push(format);
            }
        }
        Ok(formats)
    }

    /// Profile idcs tried for a codec, most capable first.
    fn profile_candidates(codec: VideoCodec, bit_depth: u32) -> &'static [u32] {
        match (codec, bit_depth) {
            (VideoCodec::H264, 8) => &[
                vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH,
                vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN,
                vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_BASELINE,
            ],
            // Vulkan's H.264 decode extension only defines 8-bit 4:2:0 profiles.
            (VideoCodec::H264, _) => &[],
            (VideoCodec::H265, 10) => &[
                vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10,
                vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN,
            ],
            (VideoCodec::H265, _) => {
                &[vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN]
            }
        }
    }

    fn codec_operation(codec: VideoCodec) -> vk::VideoCodecOperationFlagsKHR {
        match codec {
            VideoCodec::H264 => vk::VideoCodecOperationFlagsKHR::DECODE_H264,
            VideoCodec::H265 => vk::VideoCodecOperationFlagsKHR::DECODE_H265,
        }
    }

    /// Extensions from `wanted` that `available` reports.
    fn supported_extensions<'a>(
        available: &[vk::ExtensionProperties],
        wanted: &[&'a CStr],
    ) -> Vec<&'a CStr> {
        wanted
            .iter()
            .copied()
            .filter(|wanted_name| {
                available.iter().any(|extension| {
                    extension
                        .extension_name_as_c_str()
                        .is_ok_and(|name| name == *wanted_name)
                })
            })
            .collect()
    }

    fn extension_ptrs(extensions: &[&CStr]) -> Vec<*const c_char> {
        extensions
            .iter()
            .map(|extension| extension.as_ptr())
            .collect()
    }

    fn unpack_version(version: u32) -> (u32, u32, u32) {
        (
            vk::api_version_major(version),
            vk::api_version_minor(version),
            vk::api_version_patch(version),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "vulkan-video"))]
    #[test]
    fn probe_returns_none_without_the_feature() {
        assert!(probe().is_none());
    }

    #[cfg(feature = "vulkan-video")]
    #[test]
    fn probe_reports_caps_on_this_gpu() {
        let caps =
            probe().expect("Vulkan video probe should succeed on a Vulkan video capable GPU");
        println!("{caps}");
        assert!(!caps.codecs.is_empty());
        assert!(!caps.device_name.is_empty());
        for codec in &caps.codecs {
            assert!(
                !codec.picture_formats.is_empty(),
                "{} {}-bit reported no picture formats",
                codec.codec,
                codec.bit_depth
            );
            assert!(codec.max_dpb_slots > 0);
            assert!(codec.max_active_reference_pictures > 0);
            assert!(
                codec.dpb_and_output_coincide() || codec.dpb_and_output_distinct(),
                "{} {}-bit reported neither DPB/output mode",
                codec.codec,
                codec.bit_depth
            );
        }
    }
}
