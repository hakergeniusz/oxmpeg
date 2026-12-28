use bitflags::bitflags;

/// Pixel format, matching a subset of FFmpeg's AVPixelFormat.
/// Only the most common formats are included initially.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum PixelFormat {
    None = -1,
    Yuv420p = 0,
    Yuyv422 = 1,
    Rgb24 = 2,
    Bgr24 = 3,
    Yuv422p = 4,
    Yuv444p = 5,
    Yuv410p = 6,
    Yuv411p = 7,
    /// planar YUV 4:4:0, 24bpp, (1 Cr & Cb sample per 1x2 Y samples).
    /// Matches FFmpeg's `AV_PIX_FMT_YUV440P` (libavutil/pixfmt.h).
    Yuv440p = 33,
    Gray8 = 8,
    /// planar YUV 4:2:0 with a full-resolution alpha plane, 8-bit.
    /// Matches FFmpeg's `AV_PIX_FMT_YUVA420P` (libavutil/pixfmt.h).
    Yuva420p = 35,
    MonoWhite = 9,
    MonoBlack = 10,
    Pal8 = 11,
    Yuvj420p = 12,
    Yuvj422p = 13,
    Yuvj444p = 14,
    Uyvy422 = 15,
    Nv12 = 25,
    Nv21 = 26,
    Argb = 27,
    Rgba = 28,
    Abgr = 29,
    Bgra = 30,
    Gray16be = 31,
    Gray16le = 32,
    Yuv420p16le = 55,
    Yuv420p16be = 56,
    Rgb48be = 41,
    Rgb48le = 42,
    // The discriminants below are the numeric AVPixelFormat values from
    // FFmpeg's libavutil/pixfmt.h, so they can be compared with FFmpeg
    // output directly.
    /// planar YUV 4:2:2, 20bpp, (1 Cr & Cb sample per 2x1 Y samples), little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV422P10LE` (libavutil/pixfmt.h).
    Yuv422p10le = 64,
    /// planar YUV 4:2:2, 20bpp, (1 Cr & Cb sample per 2x1 Y samples), big-endian.
    Yuv422p10be = 63,
    /// planar YUV 4:4:4, 30bpp, 10-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV444P10LE`.
    Yuv444p10le = 68,
    /// planar YUV 4:4:4, 30bpp, 10-bit per component, big-endian.
    Yuv444p10be = 67,
    /// planar YUV 4:2:0, 15bpp, 10-bit per component, little-endian.
    Yuv420p10le = 62,
    /// planar YUV 4:2:0, 15bpp, 10-bit per component, big-endian.
    Yuv420p10be = 61,
    /// planar YUV 4:2:0, 18bpp, 12-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV420P12LE`.
    Yuv420p12le = 123,
    /// planar YUV 4:2:0, 18bpp, 12-bit per component, big-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV420P12BE`.
    Yuv420p12be = 122,
    /// planar YUV 4:2:2, 24bpp, 12-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV422P12LE`.
    Yuv422p12le = 127,
    /// planar YUV 4:2:2, 24bpp, 12-bit per component, big-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV422P12BE`.
    Yuv422p12be = 126,
    /// planar YUV 4:4:4, 36bpp, 12-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV444P12LE`.
    Yuv444p12le = 131,
    /// planar YUV 4:4:4, 36bpp, 12-bit per component, big-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV444P12BE`.
    Yuv444p12be = 130,
    /// planar YUV 4:4:0, 20bpp, 10-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV440P10LE`.
    Yuv440p10le = 151,
    /// planar YUV 4:4:0, 20bpp, 10-bit per component, big-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV440P10BE`.
    Yuv440p10be = 150,
    /// planar YUV 4:4:0, 24bpp, 12-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV440P12LE`.
    Yuv440p12le = 153,
    /// planar YUV 4:4:0, 24bpp, 12-bit per component, big-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV440P12BE`.
    Yuv440p12be = 152,
    /// planar gray, 9-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_GRAY9LE` (libavutil/pixfmt.h).
    Gray9le = 173,
    /// planar gray, 10-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_GRAY10LE`.
    Gray10le = 168,
    /// planar gray, 12-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_GRAY12LE`.
    Gray12le = 166,
    /// planar YUV 4:2:0, 13.5bpp, 9-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV420P9LE`.
    Yuv420p9le = 60,
    /// planar YUV 4:2:2, 18bpp, 9-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV422P9LE`.
    Yuv422p9le = 70,
    /// planar YUV 4:4:4, 27bpp, 9-bit per component, little-endian.
    /// Matches FFmpeg's `AV_PIX_FMT_YUV444P9LE`.
    Yuv444p9le = 66,
    /// packed gray+alpha, 8-bit gray and 8-bit alpha (`YA8`/`GRAY8A`).
    /// FFmpeg's discriminant (56) collides with repo-local `Yuv420p16be`, so
    /// this uses a free repo-local discriminant (190+ range).
    Ya8 = 190,
    /// packed gray+alpha, 16-bit big-endian gray and alpha (`YA16BE`).
    /// Repo-local discriminant; see `Ya8`.
    Ya16be = 191,
    /// packed gray+alpha, 16-bit little-endian gray and alpha (`YA16LE`).
    Ya16le = 192,
    /// packed RGBA, 16-bit big-endian per component (`RGBA64BE`).
    Rgba64be = 193,
    /// packed RGBA, 16-bit little-endian per component (`RGBA64LE`).
    Rgba64le = 194,
    // BMP-related packed formats. The discriminants are the exact
    // AVPixelFormat values from FFmpeg's libavutil/pixfmt.h (little-endian
    // variants, as produced by the BMP decoder on a little-endian host).
    /// packed RGB 5:6:5, 16bpp, little-endian (`AV_PIX_FMT_RGB565LE`).
    Rgb565 = 37,
    /// packed RGB 5:5:5, 16bpp, little-endian (`AV_PIX_FMT_RGB555LE`).
    Rgb555 = 39,
    /// packed RGB 4:4:4, 16bpp, little-endian (`AV_PIX_FMT_RGB444LE`).
    Rgb444 = 52,
    /// packed RGB 8:8:8, 32bpp, XRGBXRGB... X=unused (`AV_PIX_FMT_0RGB`).
    Xrgb = 118,
    /// packed RGB 8:8:8, 32bpp, RGBXRGBX... X=unused (`AV_PIX_FMT_RGB0`).
    Rgbx = 119,
    /// packed BGR 8:8:8, 32bpp, XBGRXBGR... X=unused (`AV_PIX_FMT_0BGR`).
    Xbgr = 120,
    /// packed BGR 8:8:8, 32bpp, BGRXBGRX... X=unused (`AV_PIX_FMT_BGR0`).
    Bgrx = 121,
    Gbrp = 94,
    Gbrap = 98,
}

impl PixelFormat {
    /// Every supported pixel format, excluding `None`.
    pub const ALL: &'static [PixelFormat] = &[
        PixelFormat::Yuv420p,
        PixelFormat::Yuyv422,
        PixelFormat::Rgb24,
        PixelFormat::Bgr24,
        PixelFormat::Yuv422p,
        PixelFormat::Yuv444p,
        PixelFormat::Yuv410p,
        PixelFormat::Yuv411p,
        PixelFormat::Yuv440p,
        PixelFormat::Gray8,
        PixelFormat::Yuva420p,
        PixelFormat::MonoWhite,
        PixelFormat::MonoBlack,
        PixelFormat::Pal8,
        PixelFormat::Yuvj420p,
        PixelFormat::Yuvj422p,
        PixelFormat::Yuvj444p,
        PixelFormat::Uyvy422,
        PixelFormat::Nv12,
        PixelFormat::Nv21,
        PixelFormat::Argb,
        PixelFormat::Rgba,
        PixelFormat::Abgr,
        PixelFormat::Bgra,
        PixelFormat::Gray16be,
        PixelFormat::Gray16le,
        PixelFormat::Yuv420p16le,
        PixelFormat::Yuv420p16be,
        PixelFormat::Rgb48be,
        PixelFormat::Rgb48le,
        PixelFormat::Yuv422p10le,
        PixelFormat::Yuv422p10be,
        PixelFormat::Yuv444p10le,
        PixelFormat::Yuv444p10be,
        PixelFormat::Yuv420p10le,
        PixelFormat::Yuv420p10be,
        PixelFormat::Yuv420p12le,
        PixelFormat::Yuv420p12be,
        PixelFormat::Yuv422p12le,
        PixelFormat::Yuv422p12be,
        PixelFormat::Yuv444p12le,
        PixelFormat::Yuv444p12be,
        PixelFormat::Yuv440p10le,
        PixelFormat::Yuv440p10be,
        PixelFormat::Yuv440p12le,
        PixelFormat::Yuv440p12be,
        PixelFormat::Gray9le,
        PixelFormat::Gray10le,
        PixelFormat::Gray12le,
        PixelFormat::Yuv420p9le,
        PixelFormat::Yuv422p9le,
        PixelFormat::Yuv444p9le,
        PixelFormat::Ya8,
        PixelFormat::Ya16be,
        PixelFormat::Ya16le,
        PixelFormat::Rgba64be,
        PixelFormat::Rgba64le,
        PixelFormat::Rgb565,
        PixelFormat::Rgb555,
        PixelFormat::Rgb444,
        PixelFormat::Xrgb,
        PixelFormat::Rgbx,
        PixelFormat::Xbgr,
        PixelFormat::Bgrx,
        PixelFormat::Gbrp,
        PixelFormat::Gbrap,
    ];

    pub fn name(self) -> &'static str {
        match self {
            PixelFormat::None => "none",
            PixelFormat::Yuv420p => "yuv420p",
            PixelFormat::Yuyv422 => "yuyv422",
            PixelFormat::Rgb24 => "rgb24",
            PixelFormat::Bgr24 => "bgr24",
            PixelFormat::Yuv422p => "yuv422p",
            PixelFormat::Yuv444p => "yuv444p",
            PixelFormat::Yuv410p => "yuv410p",
            PixelFormat::Yuv411p => "yuv411p",
            PixelFormat::Yuv440p => "yuv440p",
            PixelFormat::Gray8 => "gray8",
            PixelFormat::Yuva420p => "yuva420p",
            PixelFormat::MonoWhite => "monowhite",
            PixelFormat::MonoBlack => "monoblack",
            PixelFormat::Pal8 => "pal8",
            PixelFormat::Yuvj420p => "yuvj420p",
            PixelFormat::Yuvj422p => "yuvj422p",
            PixelFormat::Yuvj444p => "yuvj444p",
            PixelFormat::Uyvy422 => "uyvy422",
            PixelFormat::Nv12 => "nv12",
            PixelFormat::Nv21 => "nv21",
            PixelFormat::Argb => "argb",
            PixelFormat::Rgba => "rgba",
            PixelFormat::Abgr => "abgr",
            PixelFormat::Bgra => "bgra",
            PixelFormat::Gray16be => "gray16be",
            PixelFormat::Gray16le => "gray16le",
            PixelFormat::Yuv420p16le => "yuv420p16le",
            PixelFormat::Yuv420p16be => "yuv420p16be",
            PixelFormat::Rgb48be => "rgb48be",
            PixelFormat::Rgb48le => "rgb48le",
            PixelFormat::Yuv422p10le => "yuv422p10le",
            PixelFormat::Yuv422p10be => "yuv422p10be",
            PixelFormat::Yuv444p10le => "yuv444p10le",
            PixelFormat::Yuv444p10be => "yuv444p10be",
            PixelFormat::Yuv420p10le => "yuv420p10le",
            PixelFormat::Yuv420p10be => "yuv420p10be",
            PixelFormat::Yuv420p12le => "yuv420p12le",
            PixelFormat::Yuv420p12be => "yuv420p12be",
            PixelFormat::Yuv422p12le => "yuv422p12le",
            PixelFormat::Yuv422p12be => "yuv422p12be",
            PixelFormat::Yuv444p12le => "yuv444p12le",
            PixelFormat::Yuv444p12be => "yuv444p12be",
            PixelFormat::Yuv440p10le => "yuv440p10le",
            PixelFormat::Yuv440p10be => "yuv440p10be",
            PixelFormat::Yuv440p12le => "yuv440p12le",
            PixelFormat::Yuv440p12be => "yuv440p12be",
            PixelFormat::Gray9le => "gray9le",
            PixelFormat::Gray10le => "gray10le",
            PixelFormat::Gray12le => "gray12le",
            PixelFormat::Yuv420p9le => "yuv420p9le",
            PixelFormat::Yuv422p9le => "yuv422p9le",
            PixelFormat::Yuv444p9le => "yuv444p9le",
            PixelFormat::Ya8 => "ya8",
            PixelFormat::Ya16be => "ya16be",
            PixelFormat::Ya16le => "ya16le",
            PixelFormat::Rgba64be => "rgba64be",
            PixelFormat::Rgba64le => "rgba64le",
            PixelFormat::Rgb565 => "rgb565le",
            PixelFormat::Rgb555 => "rgb555le",
            PixelFormat::Rgb444 => "rgb444le",
            PixelFormat::Xrgb => "0rgb",
            PixelFormat::Rgbx => "rgb0",
            PixelFormat::Xbgr => "0bgr",
            PixelFormat::Bgrx => "bgr0",
            PixelFormat::Gbrp => "gbrp",
            PixelFormat::Gbrap => "gbrap",
        }
    }

    /// Parse a pixel format from its FFmpeg-style name (`av_get_pix_fmt()`).
    pub fn from_name(name: &str) -> Option<Self> {
        let format = match name {
            "none" => PixelFormat::None,
            "yuv420p" => PixelFormat::Yuv420p,
            "yuyv422" => PixelFormat::Yuyv422,
            "rgb24" => PixelFormat::Rgb24,
            "bgr24" => PixelFormat::Bgr24,
            "yuv422p" => PixelFormat::Yuv422p,
            "yuv444p" => PixelFormat::Yuv444p,
            "yuv410p" => PixelFormat::Yuv410p,
            "yuv411p" => PixelFormat::Yuv411p,
            "yuv440p" => PixelFormat::Yuv440p,
            "gray8" => PixelFormat::Gray8,
            "yuva420p" => PixelFormat::Yuva420p,
            "monowhite" => PixelFormat::MonoWhite,
            "monoblack" => PixelFormat::MonoBlack,
            "pal8" => PixelFormat::Pal8,
            "yuvj420p" => PixelFormat::Yuvj420p,
            "yuvj422p" => PixelFormat::Yuvj422p,
            "yuvj444p" => PixelFormat::Yuvj444p,
            "uyvy422" => PixelFormat::Uyvy422,
            "nv12" => PixelFormat::Nv12,
            "nv21" => PixelFormat::Nv21,
            "argb" => PixelFormat::Argb,
            "rgba" => PixelFormat::Rgba,
            "abgr" => PixelFormat::Abgr,
            "bgra" => PixelFormat::Bgra,
            "gray16be" => PixelFormat::Gray16be,
            "gray16le" => PixelFormat::Gray16le,
            "yuv420p16le" => PixelFormat::Yuv420p16le,
            "yuv420p16be" => PixelFormat::Yuv420p16be,
            "rgb48be" => PixelFormat::Rgb48be,
            "rgb48le" => PixelFormat::Rgb48le,
            "yuv422p10le" => PixelFormat::Yuv422p10le,
            "yuv422p10be" => PixelFormat::Yuv422p10be,
            "yuv444p10le" => PixelFormat::Yuv444p10le,
            "yuv444p10be" => PixelFormat::Yuv444p10be,
            "yuv420p10le" => PixelFormat::Yuv420p10le,
            "yuv420p10be" => PixelFormat::Yuv420p10be,
            "yuv420p12le" => PixelFormat::Yuv420p12le,
            "yuv420p12be" => PixelFormat::Yuv420p12be,
            "yuv422p12le" => PixelFormat::Yuv422p12le,
            "yuv422p12be" => PixelFormat::Yuv422p12be,
            "yuv444p12le" => PixelFormat::Yuv444p12le,
            "yuv444p12be" => PixelFormat::Yuv444p12be,
            "yuv440p10le" => PixelFormat::Yuv440p10le,
            "yuv440p10be" => PixelFormat::Yuv440p10be,
            "yuv440p12le" => PixelFormat::Yuv440p12le,
            "yuv440p12be" => PixelFormat::Yuv440p12be,
            "gray9le" => PixelFormat::Gray9le,
            "gray10le" => PixelFormat::Gray10le,
            "gray12le" => PixelFormat::Gray12le,
            "yuv420p9le" => PixelFormat::Yuv420p9le,
            "yuv422p9le" => PixelFormat::Yuv422p9le,
            "yuv444p9le" => PixelFormat::Yuv444p9le,
            "ya8" | "gray8a" => PixelFormat::Ya8,
            "ya16be" => PixelFormat::Ya16be,
            "ya16le" => PixelFormat::Ya16le,
            "rgba64be" => PixelFormat::Rgba64be,
            "rgba64le" => PixelFormat::Rgba64le,
            "rgb565le" | "rgb565" => PixelFormat::Rgb565,
            "rgb555le" | "rgb555" => PixelFormat::Rgb555,
            "rgb444le" | "rgb444" => PixelFormat::Rgb444,
            "0rgb" => PixelFormat::Xrgb,
            "rgb0" => PixelFormat::Rgbx,
            "gbrp" => PixelFormat::Gbrp,
            "gbrap" => PixelFormat::Gbrap,
            "0bgr" => PixelFormat::Xbgr,
            "bgr0" => PixelFormat::Bgrx,
            _ => return None,
        };
        Some(format)
    }
}

bitflags! {
    /// Pixel format descriptor flags, matching FFmpeg's AV_PIX_FMT_FLAG_*.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct PixelFormatFlags: u64 {
        const BIG_ENDIAN  = 1 << 0;
        const PAL         = 1 << 1;
        const BITSTREAM   = 1 << 2;
        const HWACCEL     = 1 << 3;
        const PLANAR      = 1 << 4;
        const RGB         = 1 << 5;
        const ALPHA       = 1 << 7;
        const BAYER       = 1 << 8;
        const FLOAT       = 1 << 9;
    }
}

/// Descriptor for a pixel format component.
#[derive(Debug, Clone, Copy)]
pub struct PixelFormatComponentDescriptor {
    /// Which of the 4 planes contains the component.
    pub plane: u16,
    /// Number of elements between two horizontally consecutive pixels.
    pub step: u16,
    /// Number of elements before the component of the first pixel.
    pub offset: u16,
    /// Number of least significant bits that must be shifted away to get the value.
    pub shift: u16,
    /// Number of bits in the component.
    pub depth: u16,
}

/// Descriptor for a pixel format.
#[derive(Debug, Clone)]
pub struct PixelFormatDescriptor {
    pub name: &'static str,
    pub nb_components: u8,
    /// Amount to shift the luma width right to find the chroma width.
    pub log2_chroma_w: u8,
    /// Amount to shift the luma height right to find the chroma height.
    pub log2_chroma_h: u8,
    pub flags: PixelFormatFlags,
    pub components: [PixelFormatComponentDescriptor; 4],
}
