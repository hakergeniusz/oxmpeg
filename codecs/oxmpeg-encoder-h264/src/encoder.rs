//! Minimal H.264/AVC Baseline intra encoder.
//!
//! Every picture is coded as an IDR picture in a single slice. Macroblocks are
//! coded as I_PCM (H.264 7.3.4), which stores the samples verbatim, so the
//! encoder is lossless by construction and needs no transform, quantization,
//! prediction or loop filter. Output is Annex B (start-code delimited NAL
//! units); the parameter sets are repeated before every IDR picture so each
//! packet is independently decodable.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, VideoFrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::bitwriter::BitWriter;
use crate::nal::{NAL_TYPE_IDR, NAL_TYPE_PPS, NAL_TYPE_SPS, nal_to_annexb, nal_to_raw};
use crate::params::EncoderParams;

/// Macroblock type `I_PCM` in an I slice (H.264 Table 7-11).
const MB_TYPE_I_PCM: u32 = 25;

/// Samples per 8x8 chroma block.
const CHROMA_BLOCK: usize = 8;

/// A YUV 4:2:0 picture, padded to whole macroblocks by edge replication.
struct PaddedPlanes {
    luma: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
}

impl PaddedPlanes {
    /// Copy the visible area of `video` into macroblock-padded planes.
    ///
    /// Samples outside the visible area are only needed because the coded
    /// picture is a whole number of macroblocks; they are cropped away by the
    /// decoder, so replicating the last row/column keeps them plausible.
    fn from_frame(video: &VideoFrameData, mb_width: u32, mb_height: u32) -> Result<Self> {
        if video.format != PixelFormat::Yuv420p {
            return Err(Error::InvalidArgument);
        }
        if video.planes.len() < 3 {
            return Err(Error::InvalidData);
        }
        let luma = pad_plane(
            &video.planes[0],
            video.width,
            video.height,
            mb_width as usize * 16,
            mb_height as usize * 16,
        )?;
        let chroma_width = video.width.div_ceil(2);
        let chroma_height = video.height.div_ceil(2);
        let cb = pad_plane(
            &video.planes[1],
            chroma_width,
            chroma_height,
            mb_width as usize * CHROMA_BLOCK,
            mb_height as usize * CHROMA_BLOCK,
        )?;
        let cr = pad_plane(
            &video.planes[2],
            chroma_width,
            chroma_height,
            mb_width as usize * CHROMA_BLOCK,
            mb_height as usize * CHROMA_BLOCK,
        )?;
        Ok(Self { luma, cb, cr })
    }
}

/// Copy one plane's visible area into a padded buffer of `dst_width` x
/// `dst_height`.
fn pad_plane(
    plane: &oxmpeg_core::frame::FramePlane,
    width: u32,
    height: u32,
    dst_width: usize,
    dst_height: usize,
) -> Result<Vec<u8>> {
    let width = width as usize;
    let height = height as usize;
    if width == 0 || height == 0 || width > dst_width || height > dst_height {
        return Err(Error::InvalidData);
    }
    if plane.linesize < width {
        return Err(Error::InvalidData);
    }
    let src = plane.buffer.data();
    let start = plane.offset;
    let needed = (height - 1) * plane.linesize + width;
    if start + needed > src.len() {
        return Err(Error::InvalidData);
    }

    let mut dst = vec![0u8; dst_width * dst_height];
    for y in 0..height {
        let src_row = &src[start + y * plane.linesize..start + y * plane.linesize + width];
        let dst_row = &mut dst[y * dst_width..y * dst_width + width];
        dst_row.copy_from_slice(src_row);
        // Replicate the last visible column into the padding.
        let last = src_row[width - 1];
        dst[y * dst_width + width..(y + 1) * dst_width].fill(last);
    }
    // Replicate the last visible row into the padding.
    for y in height..dst_height {
        let (before, after) = dst.split_at_mut(y * dst_width);
        let last_row = &before[(height - 1) * dst_width..height * dst_width];
        after[..dst_width].copy_from_slice(last_row);
    }
    Ok(dst)
}

/// H.264 Baseline intra encoder producing Annex B IDR pictures.
pub struct H264Encoder {
    params: EncoderParams,
    /// Distinguishes consecutive IDR pictures (H.264 7.4.3).
    idr_pic_id: u32,
    pending: VecDeque<Frame>,
    draining: bool,
    /// Parameter set RBSPs, written once per session.
    sps_rbsp: Vec<u8>,
    pps_rbsp: Vec<u8>,
}

impl H264Encoder {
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
        let sps_rbsp = params.sps_rbsp();
        let pps_rbsp = params.pps_rbsp();
        Ok(Self {
            params,
            idr_pic_id: 0,
            pending: VecDeque::new(),
            draining: false,
            sps_rbsp,
            pps_rbsp,
        })
    }

    /// Slice header for an IDR I slice (H.264 7.3.3), followed by the slice data.
    fn slice_rbsp(&self, planes: &PaddedPlanes) -> Vec<u8> {
        let mut bw = BitWriter::with_capacity(
            16 + (self.params.mb_width * self.params.mb_height) as usize * 384,
        );
        // slice_header()
        bw.put_ue(0); // first_mb_in_slice
        bw.put_ue(7); // slice_type: I, and all slices of the picture have this type
        bw.put_ue(0); // pic_parameter_set_id
        bw.put_bits(0, 4); // frame_num: must be 0 for an IDR picture
        bw.put_ue(self.idr_pic_id); // idr_pic_id
        bw.put_bits(0, 4); // pic_order_cnt_lsb: PicOrderCnt is 0 for IDR
        // dec_ref_pic_marking(), IdrPicFlag = 1
        bw.put_bit(false); // no_output_of_prior_pics_flag
        bw.put_bit(false); // long_term_reference_flag
        bw.put_se(0); // slice_qp_delta
        bw.put_ue(1); // disable_deblocking_filter_idc: filter disabled

        // slice_data(): every macroblock is I_PCM.
        let mb_w = self.params.mb_width as usize;
        let mb_h = self.params.mb_height as usize;
        for mb_y in 0..mb_h {
            for mb_x in 0..mb_w {
                bw.put_ue(MB_TYPE_I_PCM);
                bw.byte_align_zero(); // pcm_alignment_zero_bit
                self.put_pcm_samples(&mut bw, planes, mb_x, mb_y);
            }
        }
        bw.rbsp_trailing_bits();
        bw.into_bytes()
    }

    /// `pcm_sample_luma` (16x16) then `pcm_sample_chroma` (8x8 Cb, 8x8 Cr),
    /// both in raster order (H.264 7.3.4).
    fn put_pcm_samples(&self, bw: &mut BitWriter, planes: &PaddedPlanes, mb_x: usize, mb_y: usize) {
        let luma_stride = self.params.mb_width as usize * 16;
        for y in 0..16 {
            let row = (mb_y * 16 + y) * luma_stride + mb_x * 16;
            for &sample in &planes.luma[row..row + 16] {
                bw.put_bits(u32::from(sample), 8);
            }
        }
        let chroma_stride = self.params.mb_width as usize * CHROMA_BLOCK;
        for chroma in [&planes.cb, &planes.cr] {
            for y in 0..CHROMA_BLOCK {
                let row = (mb_y * CHROMA_BLOCK + y) * chroma_stride + mb_x * CHROMA_BLOCK;
                for &sample in &chroma[row..row + CHROMA_BLOCK] {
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
        let planes = PaddedPlanes::from_frame(video, self.params.mb_width, self.params.mb_height)?;
        let slice_rbsp = self.slice_rbsp(&planes);

        let mut data =
            Vec::with_capacity(self.sps_rbsp.len() + self.pps_rbsp.len() + slice_rbsp.len() + 64);
        data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_SPS, &self.sps_rbsp));
        data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_PPS, &self.pps_rbsp));
        data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_IDR, &slice_rbsp));

        self.idr_pic_id ^= 1;

        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = PacketFlags::KEY;
        Ok(packet)
    }
}

impl Encoder for H264Encoder {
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

    fn extradata(&self) -> Option<Vec<u8>> {
        // avcC decoder configuration record (ISO/IEC 14496-15 5.3.3.1).
        let sps_nal = nal_to_raw(3, NAL_TYPE_SPS, &self.sps_rbsp);
        let pps_nal = nal_to_raw(3, NAL_TYPE_PPS, &self.pps_rbsp);
        let mut out = Vec::with_capacity(11 + sps_nal.len() + pps_nal.len());
        out.push(1); // configurationVersion
        out.push(66); // AVCProfileIndication (Baseline)
        out.push(0); // profile_compatibility
        out.push(self.params.level_idc); // AVCLevelIndication
        out.push(0xFF); // reserved (6) | lengthSizeMinusOne = 3
        out.push(0xE1); // reserved (3) | numOfSequenceParameterSets = 1
        out.extend_from_slice(&(sps_nal.len() as u16).to_be_bytes());
        out.extend_from_slice(&sps_nal);
        out.push(1); // numOfPictureParameterSets
        out.extend_from_slice(&(pps_nal.len() as u16).to_be_bytes());
        out.extend_from_slice(&pps_nal);
        Some(out)
    }
}

struct H264EncoderFactory;

impl EncoderFactory for H264EncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::H264,
            name: "h264",
            long_name: "H.264 / AVC intra encoder",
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
        Ok(Box::new(H264Encoder::new(&builder)?))
    }
}

inventory::submit!(&H264EncoderFactory as &dyn EncoderFactory);
