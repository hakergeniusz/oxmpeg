# oxmpeg-vkvideo

Vulkan video decode hardware acceleration adapter for oxmpeg.

## Overview

Vulkan video decode adapter for oxmpeg.
This crate is the hardware-acceleration boundary for Vulkan video decoding: it is the
only place in the workspace that talks to the Vulkan loader, and it does so through the
`ash` bindings (generated from `vk.xml`), so no hand-written FFI for the Vulkan API is
involved.
All Vulkan runtime code is gated behind the `vulkan-video` cargo feature (off by
default):
- Without the feature the crate exposes the capability data types and [`probe`] always

## API

- `VideoCodec` enum
- `PictureFormat` struct
- `CodecCaps` struct
- `VideoCaps` struct
- `fn probe() -> Option<VideoCaps>`
- `fn probe() -> Option<VideoCaps>`

## Status

- M0 scope: device setup and capability probing only. Creating a video session and decoding an H.264 IDR frame arrive in M1, which is also when the hardware decoder will be regist...
