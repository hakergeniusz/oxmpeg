//! MJPEG/JPEG sequential DCT Huffman decoder, translated from FFmpeg's
//! `libavcodec/mjpegdec.c` (`ff_mjpeg_decode_frame_from_buf`,
//! `ff_mjpeg_decode_sof`, `ff_mjpeg_decode_dqt`, `ff_mjpeg_decode_dht`,
//! `ff_mjpeg_decode_sos`, `mjpeg_decode_scan`, `decode_block`,
//! `mjpeg_decode_dri`), `mjpegdec_common.c` and `jpegtabs.h`.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_codec::stream_info::StreamInfoProbe;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{
    ColorRange, ColorSpace, Frame, FrameData, FrameFlags, FramePlane, PictureType,
};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use tracing::warn;

use crate::huffman::{EntropyReader, HuffTable, PErr, PResult};
use crate::tables;

fn invalid<T>() -> PResult<T> {
    Err(PErr::Invalid)
}

#[derive(Clone, Copy)]
struct Component {
    id: u8,
    h: usize,
    v: usize,
    quant_index: usize,
}

/// Sampling/geometry information needed before allocating a picture.
#[derive(Clone, Copy)]
struct SofInfo {
    #[allow(dead_code)]
    width: usize,
    height: usize,
    components: [Option<Component>; 4],
    #[allow(dead_code)]
    nb_components: usize,
    h_max: usize,
    v_max: usize,
    pixel_format: PixelFormat,
    color_range: ColorRange,
    progressive: bool,
}

#[derive(Clone, Copy)]
struct ScanComponent {
    comp_index: usize,
    dc_index: usize,
    ac_index: usize,
    h: usize,
    v: usize,
    quant_index: usize,
}

/// Spectral selection and successive-approximation parameters from the
/// SOS tail (Ss, Se, Ah, Al). Meaningful only for progressive (SOF2)
/// frames; sequential scans carry the defaults 0, 63, 0, 0.
#[derive(Clone, Copy)]
struct SosProg {
    ss: usize,
    se: usize,
    ah: usize,
    al: usize,
}

/// Map component sampling factors to a pixel format the way FFmpeg's
/// `ff_mjpeg_decode_sof` does for the common cases. FFmpeg keeps chroma
/// planes subsampled (no upsampling) for these factors; only exotic
/// factor combinations go through its `upscale_h`/`upscale_v` paths,
/// which this M1 decoder rejects instead.
fn pixel_format_for(
    components: &[Component],
    cs_itu601: bool,
) -> Option<(PixelFormat, ColorRange)> {
    // Only grayscale and 3-component YUV are supported; reject any other
    // count before indexing the chroma components below.
    if components.len() != 1 && components.len() != 3 {
        return None;
    }
    if components.len() == 1 {
        return Some((PixelFormat::Gray8, ColorRange::Unspecified));
    }
    let h_max = components.iter().map(|c| c.h).max()?;
    let v_max = components.iter().map(|c| c.v).max()?;
    // Chroma must share one sampling factor, a power-of-two submultiple
    // of the luma factor, and luma must be the maximally sampled one.
    if components[0].h != h_max || components[0].v != v_max {
        return None;
    }
    if components[1].h != components[2].h || components[1].v != components[2].v {
        return None;
    }
    let ratio = |max: usize, c: usize| -> Option<u32> {
        if !max.is_multiple_of(c) {
            return None;
        }
        let r = max / c;
        if r.is_power_of_two() {
            Some(r.trailing_zeros())
        } else {
            None
        }
    };
    let hs = ratio(h_max, components[1].h)?;
    let vs = ratio(v_max, components[1].v)?;
    let (jformat, format) = match (hs, vs) {
        (0, 0) => (PixelFormat::Yuvj444p, PixelFormat::Yuv444p),
        (1, 0) => (PixelFormat::Yuvj422p, PixelFormat::Yuv422p),
        (1, 1) => (PixelFormat::Yuvj420p, PixelFormat::Yuv420p),
        (2, 0) => (PixelFormat::Yuv411p, PixelFormat::Yuv411p),
        (0, 1) => (PixelFormat::Yuv440p, PixelFormat::Yuv440p),
        (2, 2) => (PixelFormat::Yuv410p, PixelFormat::Yuv410p),
        _ => return None,
    };
    if cs_itu601 {
        Some((format, ColorRange::Mpeg))
    } else {
        Some((jformat, ColorRange::Jpeg))
    }
}

fn parse_sof(payload: &[u8], cs_itu601: bool, progressive: bool) -> PResult<SofInfo> {
    // Payload after the 2-byte length field: bits, height, width, count.
    if payload.len() < 6 {
        return invalid();
    }
    let bits = payload[0];
    if bits != 8 {
        warn!("mjpeg: unsupported sample precision {bits} (only 8 is supported)");
        return invalid();
    }
    let height = u16::from_be_bytes([payload[1], payload[2]]) as usize;
    let width = u16::from_be_bytes([payload[3], payload[4]]) as usize;
    let nb_components = payload[5] as usize;
    if width == 0 || height == 0 || nb_components == 0 || nb_components > 4 {
        return invalid();
    }
    if payload.len() - 6 != 3 * nb_components {
        return invalid();
    }
    // Reject absurd geometries before allocating plane buffers: the shared
    // oxmpeg-limits dimension ceiling, plus the pixel-count cap this
    // decoder has always enforced.
    if oxmpeg_limits::check_dimensions(width, height).is_err()
        || width.checked_mul(height).is_none_or(|px| px > (1 << 28))
    {
        return invalid();
    }
    let mut components = [None; 4];
    let mut h_max = 1usize;
    let mut v_max = 1usize;
    for i in 0..nb_components {
        let base = 6 + i * 3;
        let sampling = payload[base + 1];
        let comp = Component {
            id: payload[base],
            h: (sampling >> 4) as usize,
            v: (sampling & 0x0F) as usize,
            quant_index: payload[base + 2] as usize,
        };
        if comp.quant_index >= 4 || comp.h == 0 || comp.v == 0 || comp.h > 4 || comp.v > 4 {
            return invalid();
        }
        h_max = h_max.max(comp.h);
        v_max = v_max.max(comp.v);
        components[i] = Some(comp);
    }
    // RGB component IDs decode to GBRP in FFmpeg; Adobe transform 0 is
    // handled at SOS time (decode_sos_header).
    if nb_components == 3
        && components[0].map(|c| c.id) == Some(b'R')
        && components[1].map(|c| c.id) == Some(b'G')
        && components[2].map(|c| c.id) == Some(b'B')
    {
        let color_range = if cs_itu601 {
            ColorRange::Mpeg
        } else {
            ColorRange::Jpeg
        };
        Ok(SofInfo {
            width,
            height,
            components,
            nb_components,
            h_max,
            v_max,
            pixel_format: PixelFormat::Gbrp,
            color_range,
            progressive,
        })
    } else {
        let present: Vec<Component> = components.iter().filter_map(|c| *c).collect();
        let (pixel_format, color_range) =
            pixel_format_for(&present, cs_itu601).ok_or(PErr::Invalid)?;
        Ok(SofInfo {
            width,
            height,
            components,
            nb_components,
            h_max,
            v_max,
            pixel_format,
            color_range,
            progressive,
        })
    }
}

/// Extract (width, height, pixel format) from the first SOF0/SOF1 segment
/// of a JPEG stream. Used by the stream-info probe and by the raw MJPEG
/// demuxer header parser.
pub fn probe_frame_params(data: &[u8]) -> Option<(u32, u32, PixelFormat)> {
    let mut cs_itu601 = false;
    let mut pos = 0usize;
    while pos + 1 < data.len() {
        // Find the next marker, skipping 0xFF fill bytes and 0x00
        // stuffing exactly like `extract_frame` does.
        let mut i = pos;
        while i + 1 < data.len() && !(data[i] == 0xFF && data[i + 1] != 0x00 && data[i + 1] != 0xFF)
        {
            i += 1;
        }
        if i + 1 >= data.len() {
            return None;
        }
        let code = data[i + 1];
        pos = i + 2;
        match code {
            0xD8 | 0x01 | 0xD0..=0xD9 => continue,
            0xDA => return None,
            _ => {}
        }
        if pos + 2 > data.len() {
            return None;
        }
        let seglen = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if seglen < 2 || pos + seglen > data.len() {
            return None;
        }
        let payload = &data[pos + 2..pos + seglen];
        if code == 0xFE && com_is_itu601(payload) {
            cs_itu601 = true;
        }
        if code == 0xC0 || code == 0xC1 || code == 0xC2 {
            let sof = parse_sof(payload, cs_itu601, code == 0xC2).ok()?;
            return Some((sof.width as u32, sof.height as u32, sof.pixel_format));
        }
        pos += seglen;
    }
    None
}

fn com_is_itu601(payload: &[u8]) -> bool {
    // FFmpeg copies the comment, NUL-terminates after trimming a
    // trailing newline, and compares against "CS=ITU601".
    let text = match payload.last() {
        Some(b'\n') => &payload[..payload.len() - 1],
        _ => payload,
    };
    text == b"CS=ITU601"
}

fn default_huffman_tables() -> ([Option<HuffTable>; 4], [Option<HuffTable>; 4]) {
    let dc0 = HuffTable::build(
        &tables::BITS_DC_LUMINANCE[1..].try_into().unwrap(),
        tables::VAL_DC,
    )
    .ok();
    let dc1 = HuffTable::build(
        &tables::BITS_DC_CHROMINANCE[1..].try_into().unwrap(),
        tables::VAL_DC,
    )
    .ok();
    let ac0 = HuffTable::build(
        &tables::BITS_AC_LUMINANCE[1..].try_into().unwrap(),
        tables::VAL_AC_LUMINANCE,
    )
    .ok();
    let ac1 = HuffTable::build(
        &tables::BITS_AC_CHROMINANCE[1..].try_into().unwrap(),
        tables::VAL_AC_CHROMINANCE,
    )
    .ok();
    ([dc0, dc1, None, None], [ac0, ac1, None, None])
}

/// Cap on one picture's working set: padded component planes plus the
/// progressive coefficient and last-nonzero storage. The shared
/// oxmpeg-limits ceiling is 4 GiB for a single decoded buffer, and the
/// progressive working set costs roughly 9 bytes per pixel at its worst,
/// so a quarter of that ceiling still admits large stills while keeping a
/// crafted header from committing gigabytes before a scan is decoded.
const MAX_PICTURE_WORKING_BYTES: u64 = oxmpeg_limits::MAX_ALLOC_BYTES / 4;

/// Charge `bytes` against the picture working-memory budget.
fn charge_picture_budget(budget: &mut u64, bytes: u64) -> PResult<()> {
    *budget = budget.checked_add(bytes).ok_or(PErr::Invalid)?;
    if *budget > MAX_PICTURE_WORKING_BYTES {
        return invalid();
    }
    Ok(())
}

pub struct MjpegDecoder {
    descriptor: CodecDescriptor,
    time_base: Rational,
    quant_matrixes: [[u16; 64]; 4],
    dc_tables: [Option<HuffTable>; 4],
    ac_tables: [Option<HuffTable>; 4],
    restart_interval: u32,
    cs_itu601: bool,
    adobe_transform: i32,
    sample_aspect_ratio: Rational,
    // Current picture (set by SOF, finished at EOI).
    sof: Option<SofInfo>,
    planes: Vec<Vec<u8>>,
    plane_strides: Vec<usize>,
    got_scan: bool,
    // Progressive (SOF2) coefficient blocks awaiting the final IDCT at
    // EOI: per component, row-major over the padded block grid (plane
    // stride / 8 blocks per row), plus each block's highest nonzero
    // zigzag index (FFmpeg's last_nnz).
    coeff_blocks: Vec<Vec<[i16; 64]>>,
    last_nnz: Vec<Vec<u8>>,
    // Input not yet consumed into a finished frame. Packets are whole
    // frames in AVI/raw containers, but fragmentation across packets is
    // handled by reparsing from the buffered start.
    pending: Vec<u8>,
    frames: VecDeque<Frame>,
    draining: bool,
    cur_pts: i64,
    cur_dts: i64,
    cur_duration: i64,
}

impl MjpegDecoder {
    pub fn new(params: &CodecParameters) -> Result<Self> {
        if params.codec_id != CodecId::Mjpeg {
            return Err(Error::InvalidArgument);
        }
        let descriptor = CodecDescriptor {
            id: CodecId::Mjpeg,
            media_type: MediaType::Video,
            name: "mjpeg",
            long_name: "MJPEG (Motion JPEG)",
            properties: CodecProperties::LOSSY,
            profiles: &[],
        };
        let (dc_tables, ac_tables) = default_huffman_tables();
        Ok(Self {
            descriptor,
            time_base: params.time_base,
            quant_matrixes: [[0; 64]; 4],
            dc_tables,
            ac_tables,
            restart_interval: 0,
            cs_itu601: false,
            adobe_transform: -1,
            sample_aspect_ratio: Rational::new(0, 1),
            sof: None,
            planes: Vec::new(),
            plane_strides: Vec::new(),
            got_scan: false,
            coeff_blocks: Vec::new(),
            last_nnz: Vec::new(),
            pending: Vec::new(),
            frames: VecDeque::new(),
            draining: false,
            cur_pts: oxmpeg_core::timestamp::NOPTS_VALUE,
            cur_dts: oxmpeg_core::timestamp::NOPTS_VALUE,
            cur_duration: 0,
        })
    }

    fn reset_picture(&mut self) {
        self.sof = None;
        self.planes.clear();
        self.plane_strides.clear();
        self.got_scan = false;
        self.coeff_blocks.clear();
        self.last_nnz.clear();
    }

    fn alloc_picture(&mut self, sof: SofInfo) -> PResult<()> {
        self.reset_picture();
        let mb_width = sof.width.div_ceil(sof.h_max * 8);
        let mb_height = sof.height.div_ceil(sof.v_max * 8);
        // Header geometry is untrusted: size everything with checked
        // arithmetic, charge it against the working-memory budget, and
        // only then allocate. A picture that does not fit is a decode
        // error, not an allocation.
        let mut budget: u64 = 0;
        let mut geometry = Vec::new();
        for comp in sof.components.iter().filter_map(|c| *c) {
            // Padded block grid: covers both interleaved MCU geometry and
            // non-interleaved scan geometry, whichever is larger.
            let blocks_w =
                (mb_width * comp.h).max(comp_sample_dim(sof.width, comp.h, sof.h_max).div_ceil(8));
            let blocks_h = (mb_height * comp.v)
                .max(comp_sample_dim(sof.height, comp.v, sof.v_max).div_ceil(8));
            let stride = blocks_w.checked_mul(8).ok_or(PErr::Invalid)?;
            let len = stride
                .checked_mul(blocks_h.checked_mul(8).ok_or(PErr::Invalid)?)
                .ok_or(PErr::Invalid)?;
            charge_picture_budget(&mut budget, len as u64)?;
            geometry.push((stride, blocks_h, len));
        }
        let mut coeff_counts = Vec::new();
        if sof.progressive {
            // FFmpeg allocates the interleaved block grid (bw * h_count
            // by bh * v_count) with block_stride = bw * h_count; the
            // plane allocation above uses the same padded grid, so
            // stride / 8 is the block row length here too.
            for &(stride, blocks_h, _) in &geometry {
                let blocks_w = stride / 8;
                let count = blocks_w.checked_mul(blocks_h).ok_or(PErr::Invalid)?;
                // 128 coefficient bytes plus one last_nnz byte per block.
                let bytes = (count as u64).checked_mul(129).ok_or(PErr::Invalid)?;
                charge_picture_budget(&mut budget, bytes)?;
                coeff_counts.push(count);
            }
        }
        let mut planes = Vec::with_capacity(geometry.len());
        let mut strides = Vec::with_capacity(geometry.len());
        for &(stride, _, len) in &geometry {
            let mut plane = Vec::new();
            plane.try_reserve_exact(len).map_err(|_| PErr::Invalid)?;
            plane.resize(len, 0);
            planes.push(plane);
            strides.push(stride);
        }
        if sof.progressive {
            let mut coeff_blocks = Vec::with_capacity(coeff_counts.len());
            let mut last_nnz = Vec::with_capacity(coeff_counts.len());
            for &count in &coeff_counts {
                let mut blocks: Vec<[i16; 64]> = Vec::new();
                blocks.try_reserve_exact(count).map_err(|_| PErr::Invalid)?;
                blocks.resize(count, [0i16; 64]);
                let mut nnz = Vec::new();
                nnz.try_reserve_exact(count).map_err(|_| PErr::Invalid)?;
                nnz.resize(count, 0);
                coeff_blocks.push(blocks);
                last_nnz.push(nnz);
            }
            self.coeff_blocks = coeff_blocks;
            self.last_nnz = last_nnz;
        }
        self.planes = planes;
        self.plane_strides = strides;
        self.sof = Some(sof);
        Ok(())
    }

    /// Final IDCT pass for progressive pictures, mirroring FFmpeg's
    /// mjpeg_idct_scan_progressive_ac: each component's blocks are
    /// transformed from the non-interleaved block grid (the storage
    /// row length is still the padded plane block stride).
    fn idct_progressive_picture(&mut self) {
        let Some(sof) = self.sof else { return };
        for (idx, comp) in sof.components.iter().filter_map(|c| *c).enumerate() {
            let blocks_w = comp_sample_dim(sof.width, comp.h, sof.h_max).div_ceil(8);
            let blocks_h = comp_sample_dim(sof.height, comp.v, sof.v_max).div_ceil(8);
            let stride = self.plane_strides[idx];
            let block_stride = stride / 8;
            for block_y in 0..blocks_h {
                for block_x in 0..blocks_w {
                    let block_idx = block_y * block_stride + block_x;
                    let Some(block) = self.coeff_blocks[idx].get(block_idx).copied() else {
                        continue;
                    };
                    let offset = block_y * 8 * stride + block_x * 8;
                    let plane = &mut self.planes[idx];
                    if offset + 7 * stride + 8 <= plane.len() {
                        crate::idct::idct_put(&block, &mut plane[offset..], stride);
                    }
                }
            }
        }
    }

    fn finish_frame(&mut self) {
        let Some(sof) = self.sof else { return };
        if sof.progressive {
            self.idct_progressive_picture();
        }
        let mut plane_frames = Vec::new();
        for (idx, comp) in sof.components.iter().filter_map(|c| *c).enumerate() {
            let w = comp_sample_dim(sof.width, comp.h, sof.h_max);
            let h = comp_sample_dim(sof.height, comp.v, sof.v_max);
            let stride = self.plane_strides[idx];
            let src = &self.planes[idx];
            let mut data = Vec::with_capacity(w * h);
            for row in 0..h {
                data.extend_from_slice(&src[row * stride..row * stride + w]);
            }
            plane_frames.push(FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: w,
            });
        }
        let mut frame = Frame::new_video(sof.width as u32, sof.height as u32, sof.pixel_format);
        frame.pts = self.cur_pts;
        frame.pkt_dts = self.cur_dts;
        frame.best_effort_timestamp = self.cur_pts;
        frame.duration = self.cur_duration;
        frame.time_base = if self.time_base.den > 0 {
            self.time_base
        } else {
            Rational::new(1, 90000)
        };
        frame.flags |= FrameFlags::KEY;
        if let FrameData::Video(video) = &mut frame.data {
            video.planes = plane_frames;
            video.picture_type = PictureType::I;
            video.color_range = sof.color_range;
            video.color_space = ColorSpace::Bt470bg;
            video.sample_aspect_ratio = self.sample_aspect_ratio;
        }
        self.frames.push_back(frame);
        self.reset_picture();
    }

    fn decode_dqt(&mut self, payload: &[u8]) -> PResult<()> {
        let mut pos = 0usize;
        while pos < payload.len() {
            if payload.len() - pos < 65 {
                return invalid();
            }
            let header = payload[pos];
            let precision = header >> 4;
            if precision > 1 {
                return invalid();
            }
            let index = (header & 0x0F) as usize;
            if index >= 4 {
                return invalid();
            }
            let entry = 1 + 64 * (1 + precision as usize);
            if payload.len() - pos < entry {
                return invalid();
            }
            pos += 1;
            for i in 0..64 {
                let value = if precision == 1 {
                    let v = u16::from_be_bytes([payload[pos], payload[pos + 1]]);
                    pos += 2;
                    v
                } else {
                    let v = payload[pos] as u16;
                    pos += 1;
                    v
                };
                if value == 0 {
                    return invalid();
                }
                self.quant_matrixes[index][i] = value;
            }
        }
        Ok(())
    }

    fn decode_dht(&mut self, payload: &[u8]) -> PResult<()> {
        let mut pos = 0usize;
        while pos < payload.len() {
            if payload.len() - pos < 17 {
                return invalid();
            }
            let header = payload[pos];
            let class = header >> 4;
            let index = (header & 0x0F) as usize;
            if class >= 2 || index >= 4 {
                return invalid();
            }
            let mut bits = [0u8; 16];
            bits.copy_from_slice(&payload[pos + 1..pos + 17]);
            pos += 17;
            let count: usize = bits.iter().map(|&b| b as usize).sum();
            if count > 256 || payload.len() - pos < count {
                return invalid();
            }
            let table = HuffTable::build(&bits, &payload[pos..pos + count])?;
            pos += count;
            if class == 0 {
                self.dc_tables[index] = Some(table);
            } else {
                self.ac_tables[index] = Some(table);
            }
        }
        Ok(())
    }

    fn decode_sos_header(&self, payload: &[u8]) -> PResult<(Vec<ScanComponent>, SosProg)> {
        let sof = self.sof.ok_or(PErr::Invalid)?;
        if payload.is_empty() {
            return invalid();
        }
        let nb = payload[0] as usize;
        if nb == 0 || nb > 4 || payload.len() != 1 + 2 * nb + 3 {
            return invalid();
        }
        let mut scans = Vec::with_capacity(nb);
        for i in 0..nb {
            let id = payload[1 + i * 2];
            let mut comp_index = None;
            for (idx, comp) in sof.components.iter().enumerate() {
                if let Some(c) = comp
                    && c.id == id
                {
                    comp_index = Some(idx);
                    break;
                }
            }
            let comp_index = comp_index.ok_or(PErr::Invalid)?;
            let comp = sof.components[comp_index].ok_or(PErr::Invalid)?;
            let selector = payload[2 + i * 2];
            let dc_index = (selector >> 4) as usize;
            let ac_index = (selector & 0x0F) as usize;
            if dc_index >= 4 || ac_index >= 4 {
                return invalid();
            }
            if self.dc_tables[dc_index].is_none() || self.ac_tables[ac_index].is_none() {
                return invalid();
            }
            scans.push(ScanComponent {
                comp_index,
                dc_index,
                ac_index,
                h: comp.h,
                v: comp.v,
                quant_index: comp.quant_index,
            });
        }
        let ah_al = payload[3 + 2 * nb];
        Ok((
            scans,
            SosProg {
                ss: payload[1 + 2 * nb] as usize,
                se: payload[2 + 2 * nb] as usize,
                ah: (ah_al >> 4) as usize,
                al: (ah_al & 0x0F) as usize,
            },
        ))
    }

    fn decode_block(
        &self,
        reader: &mut EntropyReader<'_>,
        scan: &ScanComponent,
        last_dc: &mut i32,
    ) -> PResult<[i16; 64]> {
        let dc_table = self.dc_tables[scan.dc_index]
            .as_ref()
            .ok_or(PErr::Invalid)?;
        let ac_table = self.ac_tables[scan.ac_index]
            .as_ref()
            .ok_or(PErr::Invalid)?;
        let quant = &self.quant_matrixes[scan.quant_index];
        let mut block = [0i16; 64];
        // DC coefficient: FFmpeg seeds the predictor with `4 << bits`,
        // which folds the +128 level shift into the IDCT input.
        let size = dc_table.decode(reader)? as u32;
        if size > 16 {
            return invalid();
        }
        let diff = reader.get_xbits(size)?;
        let val = diff.wrapping_mul(quant[0] as i32).wrapping_add(*last_dc);
        *last_dc = val;
        block[0] = val.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        // AC coefficients in zigzag scan order.
        let mut k: usize = 1;
        loop {
            if k > 63 {
                break;
            }
            let symbol = ac_table.decode(reader)?;
            if symbol == 0x00 {
                break;
            }
            let run = (symbol >> 4) as usize;
            let size = (symbol & 0x0F) as u32;
            if symbol == 0xF0 {
                k += 16;
                continue;
            }
            k += run;
            if k > 63 {
                return invalid();
            }
            let level = reader.get_xbits(size)?;
            let j = tables::ZIGZAG_DIRECT[k] as usize;
            block[j] = level.wrapping_mul(quant[k] as i32) as i16;
            k += 1;
        }
        Ok(block)
    }

    fn decode_scan(
        &mut self,
        reader: &mut EntropyReader<'_>,
        scans: &[ScanComponent],
        truncated: bool,
    ) -> PResult<()> {
        let sof = self.sof.ok_or(PErr::Invalid)?;
        let mut last_dc = [1024i32; 4];
        let decode_one = |dec: &Self,
                          reader: &mut EntropyReader<'_>,
                          scan: &ScanComponent,
                          last_dc: &mut i32,
                          planes: &mut [Vec<u8>],
                          strides: &[usize],
                          block_x: usize,
                          block_y: usize|
         -> PResult<()> {
            let block = dec.decode_block(reader, scan, last_dc)?;
            let stride = strides[scan.comp_index];
            let offset = block_y * 8 * stride + block_x * 8;
            let plane = &mut planes[scan.comp_index];
            if offset + 7 * stride + 8 <= plane.len() {
                crate::idct::idct_put(&block, &mut plane[offset..], stride);
            }
            Ok(())
        };
        // Take the planes out so the closure above can borrow the decoder
        // immutably; they are put back before returning on every path.
        let mut planes = std::mem::take(&mut self.planes);
        let strides = self.plane_strides.clone();
        let result = (|| {
            if scans.len() > 1 {
                let mb_width = sof.width.div_ceil(sof.h_max * 8);
                let mb_height = sof.height.div_ceil(sof.v_max * 8);
                let mut mcu_index: u32 = 0;
                for mb_y in 0..mb_height {
                    for mb_x in 0..mb_width {
                        if self.restart_interval > 0
                            && mcu_index > 0
                            && mcu_index.is_multiple_of(self.restart_interval)
                        {
                            reader.consume_restart_marker()?;
                            last_dc = [1024; 4];
                        }
                        for (si, scan) in scans.iter().enumerate() {
                            for by in 0..scan.v {
                                for bx in 0..scan.h {
                                    decode_one(
                                        self,
                                        reader,
                                        scan,
                                        &mut last_dc[si],
                                        &mut planes,
                                        &strides,
                                        mb_x * scan.h + bx,
                                        mb_y * scan.v + by,
                                    )?;
                                }
                            }
                        }
                        mcu_index += 1;
                    }
                }
            } else if let Some(scan) = scans.first() {
                let comp_w = comp_sample_dim(sof.width, scan.h, sof.h_max);
                let comp_h = comp_sample_dim(sof.height, scan.v, sof.v_max);
                let blocks_w = comp_w.div_ceil(8);
                let blocks_h = comp_h.div_ceil(8);
                let mut block_index: u32 = 0;
                for block_y in 0..blocks_h {
                    for block_x in 0..blocks_w {
                        if self.restart_interval > 0
                            && block_index > 0
                            && block_index.is_multiple_of(self.restart_interval)
                        {
                            reader.consume_restart_marker()?;
                            last_dc = [1024; 4];
                        }
                        decode_one(
                            self,
                            reader,
                            scan,
                            &mut last_dc[0],
                            &mut planes,
                            &strides,
                            block_x,
                            block_y,
                        )?;
                        block_index += 1;
                    }
                }
            }
            Ok::<(), PErr>(())
        })();
        self.planes = planes;
        match result {
            Ok(()) => Ok(()),
            Err(e) if truncated && matches!(e, PErr::Incomplete | PErr::Invalid) => Ok(()),
            Err(e) => Err(e),
        }
    }

    fn decode_dc_progressive_block(
        dc_table: &HuffTable,
        quant: &[u16; 64],
        reader: &mut EntropyReader<'_>,
        al: usize,
        last_dc: &mut i32,
        block: &mut [i16; 64],
    ) -> PResult<()> {
        *block = [0; 64];
        let size = dc_table.decode(reader)? as u32;
        if size > 16 {
            return invalid();
        }
        let diff = reader.get_xbits(size)?;
        let val = diff
            .wrapping_mul((quant[0] as i32).wrapping_shl(al as u32))
            .wrapping_add(*last_dc);
        *last_dc = val;
        block[0] = val as i16;
        Ok(())
    }

    /// decode block and dequantize - progressive JPEG version
    fn decode_block_progressive(
        &self,
        reader: &mut EntropyReader<'_>,
        scan: &ScanComponent,
        block: &mut [i16; 64],
        last_nnz: &mut u8,
        prog: SosProg,
        eobrun: &mut i32,
    ) -> PResult<()> {
        if *eobrun > 0 {
            *eobrun -= 1;
            return Ok(());
        }
        let ac_table = self.ac_tables[scan.ac_index]
            .as_ref()
            .ok_or(PErr::Invalid)?;
        let quant = &self.quant_matrixes[scan.quant_index];
        let se = prog.se;
        let al = prog.al as u32;
        let mut i = prog.ss;
        loop {
            let code = ac_table.decode(reader)?;
            let run = (code >> 4) as usize;
            let size = (code & 0x0F) as u32;
            if size != 0 {
                i += run;
                let level = reader.get_xbits(size)?;
                if i >= se {
                    if i == se {
                        let j = tables::ZIGZAG_DIRECT[se] as usize;
                        block[j] = level.wrapping_mul((quant[se] as i32).wrapping_shl(al)) as i16;
                        break;
                    }
                    return invalid();
                }
                let j = tables::ZIGZAG_DIRECT[i] as usize;
                block[j] = level.wrapping_mul((quant[i] as i32).wrapping_shl(al)) as i16;
            } else if run == 15 {
                // ZRL: skip 16 zero coefficients.
                i += 15;
                if i >= se {
                    return invalid();
                }
            } else {
                let mut val: i32 = 1 << run;
                if run > 0 {
                    val += reader.get_bits(run as u32)? as i32;
                }
                *eobrun = val - 1;
                break;
            }
            i += 1;
        }
        if i > *last_nnz as usize {
            *last_nnz = i as u8;
        }
        Ok(())
    }

    /// decode block and dequantize - progressive JPEG refinement pass
    fn decode_block_refinement(
        &self,
        reader: &mut EntropyReader<'_>,
        scan: &ScanComponent,
        block: &mut [i16; 64],
        last_nnz: &mut u8,
        prog: SosProg,
        eobrun: &mut i32,
    ) -> PResult<()> {
        let ac_table = self.ac_tables[scan.ac_index]
            .as_ref()
            .ok_or(PErr::Invalid)?;
        let quant = &self.quant_matrixes[scan.quant_index];
        let se = prog.se;
        let al = prog.al as u32;
        let last = se.min(*last_nnz as usize);
        let mut i = prog.ss;
        macro_rules! refine_bit {
            ($j:expr, $i:expr) => {{
                let sign = (block[$j] as i32) >> 15;
                let bit = reader.get_bits(1)? as i32;
                let delta = bit
                    .wrapping_mul(((quant[$i] as i32) ^ sign).wrapping_sub(sign))
                    .wrapping_shl(al);
                block[$j] = (block[$j] as i32).wrapping_add(delta) as i16;
            }};
        }
        macro_rules! zero_run {
            ($run:ident) => {{
                loop {
                    if i > last {
                        i += $run as usize;
                        if i > se {
                            return invalid();
                        }
                        break;
                    }
                    let j = tables::ZIGZAG_DIRECT[i] as usize;
                    if block[j] != 0 {
                        refine_bit!(j, i);
                    } else {
                        let r = $run;
                        $run -= 1;
                        if r == 0 {
                            break;
                        }
                    }
                    i += 1;
                }
            }};
        }
        if *eobrun > 0 {
            *eobrun -= 1;
        } else {
            loop {
                let code = ac_table.decode(reader)?;
                if code & 0x0F != 0 {
                    let mut run = (code >> 4) as i32;
                    let mut val = reader.get_bits(1)? as i32;
                    zero_run!(run);
                    let j = tables::ZIGZAG_DIRECT[i] as usize;
                    val -= 1;
                    let q = (quant[i] as i32).wrapping_shl(al);
                    block[j] = (q ^ val).wrapping_sub(val) as i16;
                    if i == se {
                        if i > *last_nnz as usize {
                            *last_nnz = i as u8;
                        }
                        return Ok(());
                    }
                } else {
                    let code_run = (code >> 4) as i32;
                    if code_run == 15 {
                        let mut run = code_run;
                        zero_run!(run);
                    } else {
                        let mut run_length: i32 = 1 << code_run;
                        if code_run > 0 {
                            run_length += reader.get_bits(code_run as u32)? as i32;
                        }
                        *eobrun = run_length - 1;
                        break;
                    }
                }
                i += 1;
            }
            if i > *last_nnz as usize {
                *last_nnz = i as u8;
            }
        }
        while i <= last {
            let j = tables::ZIGZAG_DIRECT[i] as usize;
            if block[j] != 0 {
                refine_bit!(j, i);
            }
            i += 1;
        }
        Ok(())
    }

    /// Progressive DC scan (Ss == 0): FFmpeg's mjpeg_decode_scan DC
    /// paths. Ah == 0 decodes a fresh DC difference per block; Ah > 0
    /// appends one refinement bit to the stored DC coefficient.
    /// Traversal, restart handling and predictors mirror the
    /// sequential scan, but coefficients are accumulated in place
    /// instead of being IDCT'd immediately.
    fn decode_scan_progressive_dc(
        &mut self,
        reader: &mut EntropyReader<'_>,
        scans: &[ScanComponent],
        ah: usize,
        al: usize,
        truncated: bool,
    ) -> PResult<()> {
        let sof = self.sof.ok_or(PErr::Invalid)?;
        let mut last_dc = [1024i32; 4];
        let mut coeff_blocks = std::mem::take(&mut self.coeff_blocks);
        let strides = self.plane_strides.clone();
        let result = (|| {
            if scans.len() > 1 {
                let mb_width = sof.width.div_ceil(sof.h_max * 8);
                let mb_height = sof.height.div_ceil(sof.v_max * 8);
                let mut mcu_index: u32 = 0;
                for mb_y in 0..mb_height {
                    for mb_x in 0..mb_width {
                        if self.restart_interval > 0
                            && mcu_index > 0
                            && mcu_index.is_multiple_of(self.restart_interval)
                        {
                            reader.consume_restart_marker()?;
                            last_dc = [1024; 4];
                        }
                        for (si, scan) in scans.iter().enumerate() {
                            let block_stride = strides[scan.comp_index] / 8;
                            for by in 0..scan.v {
                                for bx in 0..scan.h {
                                    let block_idx =
                                        (mb_y * scan.v + by) * block_stride + mb_x * scan.h + bx;
                                    let Some(block) =
                                        coeff_blocks[scan.comp_index].get_mut(block_idx)
                                    else {
                                        return invalid();
                                    };
                                    if ah > 0 {
                                        let bit = reader.get_bits(1)? as i32;
                                        let quant0 =
                                            self.quant_matrixes[scan.quant_index][0] as i32;
                                        let delta =
                                            bit.wrapping_mul(quant0).wrapping_shl(al as u32);
                                        block[0] = (block[0] as i32).wrapping_add(delta) as i16;
                                    } else {
                                        let dc_table = self.dc_tables[scan.dc_index]
                                            .as_ref()
                                            .ok_or(PErr::Invalid)?;
                                        let quant = &self.quant_matrixes[scan.quant_index];
                                        Self::decode_dc_progressive_block(
                                            dc_table,
                                            quant,
                                            reader,
                                            al,
                                            &mut last_dc[si],
                                            block,
                                        )?;
                                    }
                                }
                            }
                        }
                        mcu_index += 1;
                    }
                }
            } else if let Some(scan) = scans.first() {
                let comp_w = comp_sample_dim(sof.width, scan.h, sof.h_max);
                let comp_h = comp_sample_dim(sof.height, scan.v, sof.v_max);
                let blocks_w = comp_w.div_ceil(8);
                let blocks_h = comp_h.div_ceil(8);
                let block_stride = strides[scan.comp_index] / 8;
                let mut block_index: u32 = 0;
                for block_y in 0..blocks_h {
                    for block_x in 0..blocks_w {
                        if self.restart_interval > 0
                            && block_index > 0
                            && block_index.is_multiple_of(self.restart_interval)
                        {
                            reader.consume_restart_marker()?;
                            last_dc = [1024; 4];
                        }
                        let block_idx = block_y * block_stride + block_x;
                        let Some(block) = coeff_blocks[scan.comp_index].get_mut(block_idx) else {
                            return invalid();
                        };
                        if ah > 0 {
                            let bit = reader.get_bits(1)? as i32;
                            let quant0 = self.quant_matrixes[scan.quant_index][0] as i32;
                            let delta = bit.wrapping_mul(quant0).wrapping_shl(al as u32);
                            block[0] = (block[0] as i32).wrapping_add(delta) as i16;
                        } else {
                            let dc_table = self.dc_tables[scan.dc_index]
                                .as_ref()
                                .ok_or(PErr::Invalid)?;
                            let quant = &self.quant_matrixes[scan.quant_index];
                            Self::decode_dc_progressive_block(
                                dc_table,
                                quant,
                                reader,
                                al,
                                &mut last_dc[0],
                                block,
                            )?;
                        }
                        block_index += 1;
                    }
                }
            }
            Ok::<(), PErr>(())
        })();
        self.coeff_blocks = coeff_blocks;
        match result {
            Ok(()) => Ok(()),
            Err(e) if truncated && matches!(e, PErr::Incomplete | PErr::Invalid) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Progressive AC scan (Ss >= 1): FFmpeg's
    /// mjpeg_decode_scan_progressive_ac. Single-component scans over
    /// the non-interleaved block grid; restart markers reset EOBRUN.
    fn decode_scan_progressive_ac(
        &mut self,
        reader: &mut EntropyReader<'_>,
        scan: &ScanComponent,
        prog: SosProg,
        truncated: bool,
    ) -> PResult<()> {
        let sof = self.sof.ok_or(PErr::Invalid)?;
        let comp_w = comp_sample_dim(sof.width, scan.h, sof.h_max);
        let comp_h = comp_sample_dim(sof.height, scan.v, sof.v_max);
        let blocks_w = comp_w.div_ceil(8);
        let blocks_h = comp_h.div_ceil(8);
        let block_stride = self.plane_strides[scan.comp_index] / 8;
        let mut coeff_blocks = std::mem::take(&mut self.coeff_blocks);
        let mut last_nnz = std::mem::take(&mut self.last_nnz);
        let mut eobrun: i32 = 0;
        let mut block_index: u32 = 0;
        let result = (|| {
            for block_y in 0..blocks_h {
                for block_x in 0..blocks_w {
                    if self.restart_interval > 0
                        && block_index > 0
                        && block_index.is_multiple_of(self.restart_interval)
                    {
                        reader.consume_restart_marker()?;
                        eobrun = 0;
                    }
                    let block_idx = block_y * block_stride + block_x;
                    let (Some(block), Some(last)) = (
                        coeff_blocks[scan.comp_index].get_mut(block_idx),
                        last_nnz[scan.comp_index].get_mut(block_idx),
                    ) else {
                        return invalid();
                    };
                    if prog.ah > 0 {
                        self.decode_block_refinement(reader, scan, block, last, prog, &mut eobrun)?;
                    } else {
                        self.decode_block_progressive(
                            reader,
                            scan,
                            block,
                            last,
                            prog,
                            &mut eobrun,
                        )?;
                    }
                    block_index += 1;
                }
            }
            Ok::<(), PErr>(())
        })();
        self.coeff_blocks = coeff_blocks;
        self.last_nnz = last_nnz;
        match result {
            Ok(()) => Ok(()),
            Err(e) if truncated && matches!(e, PErr::Incomplete | PErr::Invalid) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Parse one frame from the front of `data`. On success returns the
    /// number of bytes consumed (everything up to and including EOI).
    /// `Incomplete` means more packets are needed to complete the frame.
    fn extract_frame(&mut self, data: &[u8], truncated: bool) -> PResult<usize> {
        let mut pos = 0usize;
        loop {
            // Find the next marker: 0xFF followed by a non-0x00, non-0xFF byte.
            let mut marker_at = None;
            let mut i = pos;
            while i + 1 < data.len() {
                if data[i] == 0xFF {
                    if data[i + 1] == 0xFF {
                        i += 1;
                        continue;
                    }
                    if data[i + 1] != 0x00 {
                        marker_at = Some(i);
                        break;
                    }
                }
                i += 1;
            }
            let Some(marker_at) = marker_at else {
                if truncated && self.got_scan {
                    self.finish_frame();
                    return Ok(data.len());
                }
                return Err(PErr::Incomplete);
            };
            let code = data[marker_at + 1];
            pos = marker_at + 2;
            match code {
                0xD8 => {
                    // SOI
                    self.restart_interval = 0;
                    if self.got_scan {
                        // Previous frame lacked EOI; finish it and leave
                        // this SOI for the next extraction pass.
                        self.finish_frame();
                        return Ok(marker_at);
                    }
                    self.reset_picture();
                }
                0xD9 => {
                    if self.sof.is_some() && self.got_scan {
                        self.finish_frame();
                        return Ok(pos);
                    }
                    // EOI before any scan: ignore, as FFmpeg does.
                }
                0x01 | 0xD0..=0xD7 => {
                    // TEM / stray restart markers outside a scan.
                }
                _ => {
                    if pos + 2 > data.len() {
                        if truncated && self.got_scan {
                            self.finish_frame();
                            return Ok(data.len());
                        }
                        return Err(PErr::Incomplete);
                    }
                    let seglen = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                    if seglen < 2 {
                        return invalid();
                    }
                    if pos + seglen > data.len() {
                        if truncated && self.got_scan {
                            self.finish_frame();
                            return Ok(data.len());
                        }
                        return Err(PErr::Incomplete);
                    }
                    let payload = &data[pos + 2..pos + seglen];
                    match code {
                        0xC0 | 0xC1 => {
                            let sof = parse_sof(payload, self.cs_itu601, false)?;
                            self.alloc_picture(sof)?;
                        }
                        0xC2 => {
                            let sof = parse_sof(payload, self.cs_itu601, true)?;
                            self.alloc_picture(sof)?;
                        }
                        0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF | 0xF7 => {
                            warn!("mjpeg: unsupported coding type marker {code:#04x}");
                            return invalid();
                        }
                        0xC4 => self.decode_dht(payload)?,
                        0xDB => self.decode_dqt(payload)?,
                        0xDD => {
                            if payload.len() < 2 {
                                return invalid();
                            }
                            self.restart_interval =
                                u16::from_be_bytes([payload[0], payload[1]]) as u32;
                        }
                        0xCC => {
                            warn!("mjpeg: arithmetic coding is not supported");
                            return invalid();
                        }
                        0xDA => {
                            let (scans, prog) = self.decode_sos_header(payload)?;
                            let mut reader = EntropyReader::new(data, pos + seglen);
                            let sof = self.sof.ok_or(PErr::Invalid)?;
                            if sof.progressive && prog.ss > 0 {
                                // FFmpeg mjpeg_decode_scan_progressive_ac.
                                if prog.se < prog.ss || prog.se > 63 {
                                    return invalid();
                                }
                                let scan = scans.first().copied().ok_or(PErr::Invalid)?;
                                self.decode_scan_progressive_ac(
                                    &mut reader,
                                    &scan,
                                    prog,
                                    truncated,
                                )?;
                            } else if sof.progressive {
                                // FFmpeg rejects out-of-range spectral selections.
                                if prog.ss > 63 || prog.se > 63 || prog.ss > prog.se {
                                    return invalid();
                                }
                                self.decode_scan_progressive_dc(
                                    &mut reader,
                                    &scans,
                                    prog.ah,
                                    prog.al,
                                    truncated,
                                )?;
                            } else {
                                self.decode_scan(&mut reader, &scans, truncated)?;
                            }
                            self.got_scan = true;
                            pos = reader.pos();
                            if truncated && pos >= data.len() {
                                self.finish_frame();
                                return Ok(data.len());
                            }
                            continue;
                        }
                        0xE0..=0xEF => {
                            self.handle_app(code, payload);
                        }
                        0xFE if com_is_itu601(payload) => {
                            self.cs_itu601 = true;
                        }
                        _ => {}
                    }
                    pos += seglen;
                }
            }
        }
    }

    fn handle_app(&mut self, code: u8, payload: &[u8]) {
        if code == 0xE0 && payload.len() >= 12 && &payload[..5] == b"JFIF\0" {
            // JFIF: version(2), units(1), Xdensity(2), Ydensity(2), ...
            // FFmpeg copies Xdensity/Ydensity into the sample aspect
            // ratio when both are positive.
            let x = u16::from_be_bytes([payload[8], payload[9]]);
            let y = u16::from_be_bytes([payload[10], payload[11]]);
            self.sample_aspect_ratio = if x > 0 && y > 0 {
                Rational::new(x as i32, y as i32)
            } else {
                Rational::new(0, 1)
            };
        } else if code == 0xEE && payload.len() >= 12 && &payload[..5] == b"Adobe" {
            self.adobe_transform = payload[11] as i32;
        }
    }

    fn drain_pending(&mut self, truncated: bool) -> PResult<()> {
        loop {
            if self.pending.is_empty() {
                return Ok(());
            }
            let data = std::mem::take(&mut self.pending);
            match self.extract_frame(&data, truncated) {
                Ok(consumed) => {
                    self.pending = data[consumed.min(data.len())..].to_vec();
                    if consumed == 0 {
                        return Ok(());
                    }
                }
                Err(PErr::Incomplete) => {
                    // The buffered prefix starts at this picture's own SOI.
                    // Drop the partial picture so replaying that SOI is not
                    // mistaken for a successor's start marker: the next
                    // packet re-decodes the picture from scratch instead of
                    // publishing a partial frame.
                    self.reset_picture();
                    self.pending = data;
                    return Ok(());
                }
                Err(e) => {
                    // Drop the corrupt frame so later packets in the same
                    // stream are not poisoned by its prefix; the caller
                    // (e.g. framecrc) continues with the next packet.
                    if truncated {
                        self.pending = data;
                    } else {
                        self.reset_picture();
                    }
                    return Err(e);
                }
            }
        }
    }
}

/// Samples spanned by one component: ceil(dim * comp_factor / max_factor).
/// For the power-of-two sampling ratios this decoder supports this equals
/// FFmpeg's `AV_CEIL_RSHIFT(dim, log2(max/comp))`.
fn comp_sample_dim(dim: usize, comp_factor: usize, max_factor: usize) -> usize {
    // dim and the factors are u16-bounded, so the product cannot overflow.
    (dim * comp_factor).div_ceil(max_factor)
}

impl Decoder for MjpegDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(pkt) => {
                self.cur_pts = pkt.pts;
                self.cur_dts = pkt.dts;
                self.cur_duration = pkt.duration;
                self.pending.extend_from_slice(pkt.data.data());
                self.drain_pending(false).map_err(Error::from)
            }
            None => {
                self.draining = true;
                // Best effort: finish a frame whose tail was truncated,
                // mirroring FFmpeg's EOI emulation at end of stream.
                let _ = self.drain_pending(true);
                if self.got_scan {
                    self.finish_frame();
                }
                self.pending.clear();
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.frames.pop_front() {
            Ok(frame)
        } else if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.frames.clear();
        self.draining = false;
        self.reset_picture();
        self.restart_interval = 0;
        self.cs_itu601 = false;
        self.adobe_transform = -1;
        self.sample_aspect_ratio = Rational::new(0, 1);
        self.quant_matrixes = [[0; 64]; 4];
        let (dc_tables, ac_tables) = default_huffman_tables();
        self.dc_tables = dc_tables;
        self.ac_tables = ac_tables;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.descriptor
    }
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

struct MjpegDecoderFactory;

impl DecoderFactory for MjpegDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Mjpeg,
            name: "mjpeg",
            long_name: "MJPEG (Motion JPEG)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::LOSSY,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(MjpegDecoder::new(&params)?))
    }
}

inventory::submit!(&MjpegDecoderFactory as &dyn DecoderFactory);

struct MjpegStreamInfoProbe;

impl StreamInfoProbe for MjpegStreamInfoProbe {
    fn codec_id(&self) -> CodecId {
        CodecId::Mjpeg
    }

    fn probe(&self, params: &mut CodecParameters, data: &[u8]) -> bool {
        match probe_frame_params(data) {
            Some((width, height, pixel_format)) => {
                let changed = params.width != width
                    || params.height != height
                    || params.pixel_format != pixel_format;
                params.width = width;
                params.height = height;
                params.pixel_format = pixel_format;
                params.bits_per_raw_sample = 8;
                changed
            }
            None => false,
        }
    }
}

inventory::submit!(&MjpegStreamInfoProbe as &dyn StreamInfoProbe);

#[cfg(test)]
mod tests;
