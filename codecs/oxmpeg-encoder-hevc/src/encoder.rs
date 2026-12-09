//! Minimal HEVC/H.265 IDR intra encoder.
//!
//! Every picture is coded as a single IDR_W_RADL slice whose 16x16 CTBs are
//! one unsplit I_PCM coding unit each (H.265 7.3.8.7). PCM samples are stored
//! verbatim, so the encoder is lossless by construction and needs no
//! transform, quantization, prediction or in-loop filter. Output is Annex B
//! (start-code delimited NAL units); the parameter sets are repeated before
//! every IDR picture so each packet is independently decodable.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FramePlane, VideoFrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::bitwriter::BitWriter;
use crate::cabac::{CabacEncoder, PART_MODE_INIT, init_context};
use crate::nal::{NAL_TYPE_IDR_W_RADL, NAL_TYPE_PPS, NAL_TYPE_SPS, NAL_TYPE_VPS, nal_to_annexb};
use crate::params::{CTB_SIZE, EncoderParams};

/// Chroma samples per CTB side for 4:2:0.
const CHROMA_CTB: usize = CTB_SIZE as usize / 2;

/// Slice QP. PCM blocks carry no residual, so the QP only seeds the CABAC
/// context initialization.
const SLICE_QP: i32 = 26;

/// Tightly packed 8-bit 4:2:0 planes of one picture.
struct PackedPlanes {
    luma: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
}

impl PackedPlanes {
    /// Copy the visible area of `video` into packed planes.
    fn from_frame(video: &VideoFrameData) -> Result<Self> {
        if video.format != PixelFormat::Yuv420p {
            return Err(Error::InvalidArgument);
        }
        if video.planes.len() < 3 {
            return Err(Error::InvalidData);
        }
        let chroma_w = video.width.div_ceil(2);
        let chroma_h = video.height.div_ceil(2);
        Ok(Self {
            luma: pack_plane(&video.planes[0], video.width, video.height)?,
            cb: pack_plane(&video.planes[1], chroma_w, chroma_h)?,
            cr: pack_plane(&video.planes[2], chroma_w, chroma_h)?,
        })
    }
}

/// Copy one plane's visible `width` x `height` samples, dropping line padding.
fn pack_plane(plane: &FramePlane, width: u32, height: u32) -> Result<Vec<u8>> {
    let width = width as usize;
    let height = height as usize;
    if width == 0 || height == 0 || plane.linesize < width {
        return Err(Error::InvalidData);
    }
    let src = plane.buffer.data();
    let start = plane.offset;
    let needed = (height - 1) * plane.linesize + width;
    if start + needed > src.len() {
        return Err(Error::InvalidData);
    }
    let mut dst = Vec::with_capacity(width * height);
    for y in 0..height {
        let row = &src[start + y * plane.linesize..start + y * plane.linesize + width];
        dst.extend_from_slice(row);
    }
    Ok(dst)
}

/// HEVC Main-profile intra encoder producing Annex B IDR pictures.
pub struct HevcEncoder {
    params: EncoderParams,
    pending: VecDeque<Frame>,
    draining: bool,
    vps_rbsp: Vec<u8>,
    sps_rbsp: Vec<u8>,
    pps_rbsp: Vec<u8>,
}

impl HevcEncoder {
    pub fn new(builder: &EncoderBuilder) -> Result<Self> {
        if builder.width == 0 || builder.height == 0 {
            return Err(Error::InvalidArgument);
        }
        if !matches!(
            builder.pixel_format,
            PixelFormat::None | PixelFormat::Yuv420p
        ) {
            return Err(Error::InvalidArgument);
        }
        let params = EncoderParams::new(builder.width, builder.height)?;
        Ok(Self {
            vps_rbsp: params.vps_rbsp(),
            sps_rbsp: params.sps_rbsp(),
            pps_rbsp: params.pps_rbsp(),
            params,
            pending: VecDeque::new(),
            draining: false,
        })
    }

    /// Slice header (H.265 7.3.6.1) for the IDR I slice, followed by the
    /// CABAC slice data (7.3.8.1) of PCM CTBs.
    fn slice_rbsp(&self, planes: &PackedPlanes) -> Vec<u8> {
        let ctb_count = self.params.ctb_width * self.params.ctb_height;
        let mut bw = BitWriter::with_capacity(16 + ctb_count as usize * 400);
        // slice_segment_header()
        bw.put_bit(true); // first_slice_segment_in_pic_flag
        bw.put_bit(false); // no_output_of_prior_pics_flag (IRAP)
        bw.put_ue(0); // slice_pic_parameter_set_id
        bw.put_ue(2); // slice_type: I
        bw.put_se(0); // slice_qp_delta
        bw.byte_alignment();

        // slice_segment_data(): one PCM CU per CTB.
        let mut cabac = CabacEncoder::new();
        let mut part_mode_state = init_context(PART_MODE_INIT[0], SLICE_QP);
        let mut ctb = 0u32;
        for ctb_y in 0..self.params.ctb_height {
            for ctb_x in 0..self.params.ctb_width {
                // coding_unit(): part_mode = PART_2Nx2N (bin 1).
                cabac.encode_bin(&mut bw, &mut part_mode_state, true);
                // pcm_flag = 1 terminates the arithmetic codeword.
                cabac.encode_terminate(&mut bw, true);
                bw.byte_align_zero(); // pcm_alignment_zero_bit
                self.put_pcm_samples(&mut bw, planes, ctb_x, ctb_y);
                // The PCM samples were raw bytes; re-arm the engine.
                cabac = CabacEncoder::new();
                ctb += 1;
                // end_of_slice_segment_flag: 1 only at the picture's last CTB.
                cabac.encode_terminate(&mut bw, ctb == ctb_count);
            }
        }
        // rbsp_slice_segment_trailing_bits(): the final terminate-1 flush
        // already wrote the stop bit, so only alignment zeros remain.
        bw.byte_align_zero();
        bw.into_bytes()
    }

    /// `pcm_sample()` (H.265 7.3.8.7): luma block, then Cb and Cr blocks.
    fn put_pcm_samples(&self, bw: &mut BitWriter, planes: &PackedPlanes, ctb_x: u32, ctb_y: u32) {
        let luma_stride = self.params.width as usize;
        let chroma_stride = luma_stride / 2;
        let x0 = ctb_x as usize * CTB_SIZE as usize;
        let y0 = ctb_y as usize * CTB_SIZE as usize;
        for y in 0..CTB_SIZE as usize {
            let row = (y0 + y) * luma_stride + x0;
            for &sample in &planes.luma[row..row + CTB_SIZE as usize] {
                bw.put_bits(u32::from(sample), 8);
            }
        }
        for plane in [&planes.cb, &planes.cr] {
            for y in 0..CHROMA_CTB {
                let row = (y0 / 2 + y) * chroma_stride + x0 / 2;
                for &sample in &plane[row..row + CHROMA_CTB] {
                    bw.put_bits(u32::from(sample), 8);
                }
            }
        }
    }

    fn encode_frame(&mut self, frame: &Frame) -> Result<Packet> {
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.params.width || video.height != self.params.height {
            return Err(Error::InvalidArgument);
        }
        let planes = PackedPlanes::from_frame(video)?;
        let slice_rbsp = self.slice_rbsp(&planes);

        let mut data = Vec::with_capacity(
            self.vps_rbsp.len() + self.sps_rbsp.len() + self.pps_rbsp.len() + slice_rbsp.len() + 64,
        );
        data.extend_from_slice(&nal_to_annexb(NAL_TYPE_VPS, &self.vps_rbsp));
        data.extend_from_slice(&nal_to_annexb(NAL_TYPE_SPS, &self.sps_rbsp));
        data.extend_from_slice(&nal_to_annexb(NAL_TYPE_PPS, &self.pps_rbsp));
        data.extend_from_slice(&nal_to_annexb(NAL_TYPE_IDR_W_RADL, &slice_rbsp));

        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = PacketFlags::KEY;
        Ok(packet)
    }
}

impl Encoder for HevcEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                self.pending.push_back(frame.clone());
                Ok(())
            }
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(frame) = self.pending.pop_front() {
            self.encode_frame(&frame)
        } else if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.draining = false;
    }
}

struct HevcEncoderFactory;

impl EncoderFactory for HevcEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Hevc,
            name: "hevc",
            long_name: "HEVC / H.265 intra encoder",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
            supported_sample_formats: &[],
            supported_pixel_formats: &[PixelFormat::Yuv420p],
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(HevcEncoder::new(&builder)?))
    }
}

inventory::submit!(&HevcEncoderFactory as &dyn EncoderFactory);
