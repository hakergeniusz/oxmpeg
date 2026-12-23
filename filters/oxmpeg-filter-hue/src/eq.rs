//! Equalizer video filter, ported from FFmpeg's `libavfilter/vf_eq.c`.

use super::{av_clipf, ceil_rshift, format_info, parse_f64_option, row_range};
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_filter::registry::FilterFactory;
use oxmpeg_filter::{
    Filter, FilterDescriptor, FilterFlags, FilterPadDescriptor, FilterPadDirection,
};

static EQ_INPUTS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Input,
}];

static EQ_OUTPUTS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Output,
}];

static EQ_DESCRIPTOR: FilterDescriptor = FilterDescriptor {
    name: "eq",
    description: "Adjust brightness, contrast, gamma, and saturation.",
    inputs: EQ_INPUTS,
    outputs: EQ_OUTPUTS,
    flags: FilterFlags::SUPPORT_TIMELINE_GENERIC,
};

/// `pixel_fmts_eq[]` from `vf_eq.c`, limited to the 8-bit formats whose plane
/// layout is implemented here.
const EQ_SUPPORTED_FORMATS: &[PixelFormat] = &[
    PixelFormat::Gray8,
    PixelFormat::Yuv420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv444p,
];

/// Which adjustment function `check_values()` selects for a plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Adjust {
    /// `adjust == NULL`: copy the plane unchanged.
    None,
    /// FFmpeg's integer `process_c` approximation.
    Process,
    /// `apply_lut`: a 256-entry LUT built with double math.
    Lut,
}

/// `EQParameters` from `vf_eq.h`: one per plane (Y, U, V).
#[derive(Debug, Clone)]
struct EqParam {
    adjust: Adjust,
    lut: [u8; 256],
    brightness: f64,
    contrast: f64,
    gamma: f64,
    gamma_weight: f64,
    lut_clean: bool,
}

impl EqParam {
    /// Zero-initialized, matching the C context before the setters run.
    fn new() -> Self {
        Self {
            adjust: Adjust::None,
            lut: [0; 256],
            brightness: 0.0,
            contrast: 0.0,
            gamma: 0.0,
            gamma_weight: 0.0,
            lut_clean: false,
        }
    }

    /// `create_lut()`: double math, truncating to 8 bits.
    fn create_lut(&mut self) {
        let g = 1.0 / self.gamma;
        let lw = 1.0 - self.gamma_weight;

        for (i, entry) in self.lut.iter_mut().enumerate() {
            let mut v = i as f64 / 255.0;
            v = self.contrast * (v - 0.5) + 0.5 + self.brightness;

            if v <= 0.0 {
                *entry = 0;
            } else {
                v = v * lw + v.powf(g) * self.gamma_weight;

                if v >= 1.0 {
                    *entry = 255;
                } else {
                    *entry = (256.0 * v) as u8;
                }
            }
        }
        self.lut_clean = true;
    }

    /// `check_values()`: pick the cheapest adjustment that is still faithful
    /// to FFmpeg's chosen rounding.
    fn check_values(&mut self) {
        if self.contrast == 1.0 && self.brightness == 0.0 && self.gamma == 1.0 {
            self.adjust = Adjust::None;
        } else if self.gamma == 1.0 && self.contrast.abs() < 7.9 {
            self.adjust = Adjust::Process;
        } else {
            self.adjust = Adjust::Lut;
        }
    }
}

/// The FFmpeg `eq` video filter.
#[derive(Debug)]
pub struct Eq {
    params: [EqParam; 3],
    contrast: f64,
    brightness: f64,
    saturation: f64,
    gamma: f64,
    gamma_r: f64,
    gamma_g: f64,
    gamma_b: f64,
    gamma_weight: f64,
}

impl Eq {
    /// Create the filter with FFmpeg's defaults (all neutral).
    pub fn new() -> Self {
        let mut eq = Self {
            params: [EqParam::new(), EqParam::new(), EqParam::new()],
            contrast: 1.0,
            brightness: 0.0,
            saturation: 1.0,
            gamma: 1.0,
            gamma_r: 1.0,
            gamma_g: 1.0,
            gamma_b: 1.0,
            gamma_weight: 1.0,
        };
        eq.configure();
        eq
    }

    /// Create the filter from FFmpeg option names. Unknown names are
    /// rejected like `av_opt_set()`.
    pub fn with_options(options: &[(&str, &str)]) -> Result<Self> {
        let mut eq = Self::new();
        for &(key, value) in options {
            match key {
                "contrast" => eq.contrast = parse_f64_option(value)?,
                "brightness" => eq.brightness = parse_f64_option(value)?,
                "saturation" => eq.saturation = parse_f64_option(value)?,
                "gamma" => eq.gamma = parse_f64_option(value)?,
                "gamma_r" => eq.gamma_r = parse_f64_option(value)?,
                "gamma_g" => eq.gamma_g = parse_f64_option(value)?,
                "gamma_b" => eq.gamma_b = parse_f64_option(value)?,
                "gamma_weight" => eq.gamma_weight = parse_f64_option(value)?,
                "eval" => match value {
                    // Constants give the same result in init and frame mode.
                    "init" | "0" | "frame" | "1" => {}
                    _ => return Err(Error::InvalidArgument),
                },
                _ => return Err(Error::InvalidArgument),
            }
        }
        eq.configure();
        Ok(eq)
    }

    /// `initialize()` in `vf_eq.c`: set_gamma, set_contrast, set_brightness,
    /// set_saturation, in that order (the order affects which `adjust`
    /// function each plane ends up with).
    fn configure(&mut self) {
        self.set_gamma();
        self.set_contrast();
        self.set_brightness();
        self.set_saturation();
    }

    fn set_gamma(&mut self) {
        self.gamma = av_clipf(self.gamma, 0.1, 10.0);
        self.gamma_r = av_clipf(self.gamma_r, 0.1, 10.0);
        self.gamma_g = av_clipf(self.gamma_g, 0.1, 10.0);
        self.gamma_b = av_clipf(self.gamma_b, 0.1, 10.0);
        self.gamma_weight = av_clipf(self.gamma_weight, 0.0, 1.0);

        self.params[0].gamma = self.gamma * self.gamma_g;
        self.params[1].gamma = (self.gamma_b / self.gamma_g).sqrt();
        self.params[2].gamma = (self.gamma_r / self.gamma_g).sqrt();

        for param in &mut self.params {
            param.gamma_weight = self.gamma_weight;
            param.lut_clean = false;
            param.check_values();
        }
    }

    fn set_contrast(&mut self) {
        self.contrast = av_clipf(self.contrast, -1000.0, 1000.0);
        self.params[0].contrast = self.contrast;
        self.params[0].lut_clean = false;
        self.params[0].check_values();
    }

    fn set_brightness(&mut self) {
        self.brightness = av_clipf(self.brightness, -1.0, 1.0);
        self.params[0].brightness = self.brightness;
        self.params[0].lut_clean = false;
        self.params[0].check_values();
    }

    fn set_saturation(&mut self) {
        self.saturation = av_clipf(self.saturation, 0.0, 3.0);
        for param in &mut self.params[1..] {
            param.contrast = self.saturation;
            param.lut_clean = false;
            param.check_values();
        }
    }

    /// Process one plane in place. Mirrors `apply_lut()` / `process_c()`.
    fn adjust_plane(
        &mut self,
        out: &mut Frame,
        index: usize,
        width: usize,
        height: usize,
    ) -> Result<()> {
        let param = &mut self.params[index];
        if param.adjust == Adjust::None {
            return Ok(());
        }
        if param.adjust == Adjust::Lut && !param.lut_clean {
            param.create_lut();
        }

        let video = out.video_mut().ok_or(Error::Bug)?;
        let plane = video.planes.get_mut(index).ok_or(Error::InvalidData)?;
        plane.buffer.make_writable();
        let offset = plane.offset;
        let linesize = plane.linesize;
        let buf = plane.buffer.data_mut();

        match param.adjust {
            Adjust::None => unreachable!(),
            Adjust::Process => {
                let contrast = (param.contrast * 256.0 * 16.0) as i32;
                let brightness =
                    ((100.0 * param.brightness + 100.0) as i32 * 511) / 200 - 128 - contrast / 32;
                for row in 0..height {
                    let row = buf
                        .get_mut(row_range(offset, linesize, row, width)?)
                        .ok_or(Error::InvalidData)?;
                    for pixel in row {
                        let mut pel = ((*pixel as i32 * contrast) >> 12) + brightness;
                        // if (pel & ~255) pel = (-pel) >> 31;
                        if pel & !255 != 0 {
                            pel = (-pel) >> 31;
                        }
                        *pixel = pel as u8;
                    }
                }
            }
            Adjust::Lut => {
                let lut = param.lut;
                for row in 0..height {
                    let row = buf
                        .get_mut(row_range(offset, linesize, row, width)?)
                        .ok_or(Error::InvalidData)?;
                    for pixel in row {
                        *pixel = lut[*pixel as usize];
                    }
                }
            }
        }
        Ok(())
    }

    fn apply(&mut self, mut out: Frame) -> Result<Frame> {
        let (width, height, format) = {
            let video = out.video().ok_or(Error::InvalidData)?;
            (video.width as usize, video.height as usize, video.format)
        };
        let info = format_info(format).ok_or(Error::InvalidData)?;

        // for (i = 0; i < desc->nb_components; i++): planes 1 and 2 are chroma.
        for i in 0..info.nb_components {
            let (w, h) = if i == 1 || i == 2 {
                (
                    ceil_rshift(width, info.hsub),
                    ceil_rshift(height, info.vsub),
                )
            } else {
                (width, height)
            };
            self.adjust_plane(&mut out, i, w, h)?;
        }
        Ok(out)
    }
}

impl Default for Eq {
    fn default() -> Self {
        Self::new()
    }
}

impl Filter for Eq {
    fn descriptor(&self) -> &FilterDescriptor {
        &EQ_DESCRIPTOR
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn query_formats(&self, cfg: &mut oxmpeg_filter::FormatsConfig) -> Result<()> {
        cfg.set_common_pixel_formats(EQ_SUPPORTED_FORMATS);
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        Ok(vec![self.apply(frame)?])
    }
}

struct EqFactory;

impl FilterFactory for EqFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &EQ_DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(Eq::new()))
    }

    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        Ok(Box::new(Eq::with_options(options)?))
    }
}

inventory::submit!(&EqFactory as &dyn FilterFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::FramePlane;

    fn make_frame(
        format: PixelFormat,
        width: u32,
        height: u32,
        planes: &[(&[u8], usize)],
    ) -> Frame {
        let mut frame = Frame::new_video(width, height, format);
        let video = frame.video_mut().unwrap();
        for &(data, linesize) in planes {
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(data),
                offset: 0,
                linesize,
            });
        }
        frame
    }

    fn plane(frame: &Frame, index: usize) -> Vec<u8> {
        let plane = &frame.video().unwrap().planes[index];
        plane.buffer.data()[plane.offset..].to_vec()
    }

    fn run(options: &[(&str, &str)], frame: Frame) -> Frame {
        let mut filter = Eq::with_options(options).unwrap();
        filter.activate().unwrap();
        let mut out = filter.filter_frame(frame).unwrap();
        assert_eq!(out.len(), 1);
        out.remove(0)
    }

    fn yuv420p_frame(y: &[u8], u: &[u8], v: &[u8]) -> Frame {
        make_frame(PixelFormat::Yuv420p, 4, 2, &[(y, 4), (u, 2), (v, 2)])
    }

    #[test]
    fn descriptor_matches_ffmpeg() {
        let filter = Eq::new();
        let desc = filter.descriptor();
        assert_eq!(desc.name, "eq");
        assert_eq!(
            desc.description,
            "Adjust brightness, contrast, gamma, and saturation."
        );
        assert_eq!(desc.flags, FilterFlags::SUPPORT_TIMELINE_GENERIC);
    }

    #[test]
    fn identity_is_byte_identical() {
        let frame = yuv420p_frame(&[0, 1, 2, 3, 4, 5, 6, 7], &[0, 128], &[255, 64]);
        let out = run(&[], frame);
        assert_eq!(plane(&out, 0), vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(plane(&out, 1), vec![0, 128]);
        assert_eq!(plane(&out, 2), vec![255, 64]);
    }

    #[test]
    fn contrast_two_uses_integer_process_path() {
        let frame = yuv420p_frame(
            &[0, 64, 65, 128, 192, 193, 255, 100],
            &[128, 128],
            &[128, 128],
        );
        let out = run(&[("contrast", "2")], frame);
        // process_c: 2*src - 129, with (pel & ~255) mapped to 0 / 255.
        assert_eq!(plane(&out, 0), vec![0, 0, 1, 127, 255, 255, 255, 71]);
        // Chroma stays untouched (saturation 1).
        assert_eq!(plane(&out, 1), vec![128, 128]);
        assert_eq!(plane(&out, 2), vec![128, 128]);
    }

    #[test]
    fn saturation_zero_uses_process_with_contrast_zero() {
        let frame = yuv420p_frame(&[10, 20, 30, 40, 50, 60, 70, 80], &[0, 255], &[16, 240]);
        let out = run(&[("saturation", "0")], frame);
        assert_eq!(plane(&out, 0), vec![10, 20, 30, 40, 50, 60, 70, 80]);
        // contrast 0, brightness term 127 -> every chroma sample becomes 127.
        assert_eq!(plane(&out, 1), vec![127, 127]);
        assert_eq!(plane(&out, 2), vec![127, 127]);
    }

    #[test]
    fn gamma_two_uses_lut() {
        let frame = yuv420p_frame(&[0, 64, 128, 255, 0, 0, 0, 0], &[128, 128], &[128, 128]);
        let out = run(&[("gamma", "2")], frame);
        // (256 * sqrt(i / 255)) truncated.
        assert_eq!(plane(&out, 0), vec![0, 128, 181, 255, 0, 0, 0, 0]);
        assert_eq!(plane(&out, 1), vec![128, 128]);
        assert_eq!(plane(&out, 2), vec![128, 128]);
    }

    #[test]
    fn brightness_half_offsets_luma() {
        let frame = yuv420p_frame(&[0, 1, 128, 129, 255, 0, 0, 0], &[128, 128], &[128, 128]);
        let out = run(&[("brightness", "0.5")], frame);
        // process_c: src + 127, clipped.
        assert_eq!(plane(&out, 0), vec![127, 128, 255, 255, 255, 127, 127, 127]);
    }

    #[test]
    fn gray8_adjusts_single_plane() {
        let frame = make_frame(PixelFormat::Gray8, 4, 1, &[(&[0, 64, 128, 255], 4)]);
        let out = run(&[("contrast", "2")], frame);
        assert_eq!(plane(&out, 0), vec![0, 0, 127, 255]);
    }

    #[test]
    fn factory_rejects_unknown_options() {
        assert!(Eq::with_options(&[]).is_ok());
        assert!(Eq::with_options(&[("nope", "1")]).is_err());
        assert!(Eq::with_options(&[("contrast", "not-a-number")]).is_err());
        assert!(Eq::with_options(&[("eval", "sometimes")]).is_err());
    }
}
