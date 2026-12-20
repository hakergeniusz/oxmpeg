# oxmpeg-scale

Video scaling for oxmpeg (libswscale equivalent).

## API

- `fn is_supported(src: PixelFormat, dst: PixelFormat) -> bool`
- `fn conversion_path(src: PixelFormat, dst: PixelFormat) -> Option<Vec<PixelFormat>>`
- `Converter` struct
- `fn convert_frame(src: &Frame, dst_format: PixelFormat) -> Result<Frame>`

## Status

- Library crate with no `inventory` registration.

## Layout

- `src/lib.rs`
