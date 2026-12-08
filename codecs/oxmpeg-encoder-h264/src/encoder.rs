//! H.264/AVC encoder: single-slice IDR I pictures followed by P pictures
//! that predict from the previous reconstruction, with CAVLC (Baseline) or
//! CABAC (Main profile) entropy coding.
//!
//! The first picture is an IDR I picture; later pictures are P pictures
//! unless the `gop` option asks for periodic IDRs. P macroblocks are coded as
//! P_Skip, P_L0_16x16 or I_16x16 (with an I_PCM fallback), chosen by a
//! rate-distortion comparison. Parameter sets are repeated before every IDR
//! picture so each IDR is independently decodable. Output is Annex B
//! (start-code delimited NAL units).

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
use crate::cabac_syntax::CabacSlice;
use crate::mb::{MbCoder, PcmMode};
use crate::nal::{
    NAL_TYPE_IDR, NAL_TYPE_NON_IDR, NAL_TYPE_PPS, NAL_TYPE_SPS, nal_to_annexb, nal_to_raw,
};
use crate::params::EncoderParams;
use crate::picture::PaddedPlanes;

/// Default quantization parameter.
const DEFAULT_QP: u8 = 26;

/// QP the PPS `pic_init_qp_minus26 = 0` makes the slice QP base.
const SLICE_QP_BASE: i32 = 26;

/// frame_num and pic_order_cnt modulus: the SPS signals
/// `log2_max_frame_num_minus4 = 0` and `log2_max_pic_order_cnt_lsb_minus4 = 0`.
const MAX_FRAME_NUM: u32 = 16;

/// One picture being encoded: the padded source and the reconstructed samples
/// that prediction reads from.
struct Picture {
    source: PaddedPlanes,
    recon: PaddedPlanes,
}

impl Picture {
    fn new(video: &VideoFrameData, mb_width: u32, mb_height: u32) -> Result<Self> {
        let source = PaddedPlanes::from_frame(video, mb_width, mb_height)?;
        let recon = source.clone();
        Ok(Self { source, recon })
    }
}

/// H.264 Baseline encoder producing Annex B IDR and P pictures.
pub struct H264Encoder {
    params: EncoderParams,
    /// Picture quantization parameter.
    qp: u8,
    /// Code every macroblock as I_PCM (lossless, all pictures IDR).
    force_pcm: bool,
    /// Allow the rate-distortion I_PCM fallback for I_16x16 macroblocks.
    pcm_fallback: bool,
    /// Distinguishes consecutive IDR pictures (H.264 7.4.3).
    idr_pic_id: u32,
    /// Distance between IDR pictures; 0 keeps a single IDR at the start.
    gop: u32,
    /// Code slices with CABAC (Main profile) instead of CAVLC.
    cabac: bool,
    /// Pictures encoded so far.
    frame_index: u32,
    /// `frame_num` of the next picture (H.264 7.4.3).
    frame_num: u32,
    /// `pic_order_cnt_lsb` of the next picture.
    poc_lsb: u32,
    /// Reconstruction of the previous picture, the P-slice reference.
    reference: Option<PaddedPlanes>,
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

        let qp = match builder.options.get_i64("qp") {
            Some(qp) => u8::try_from(qp.clamp(0, 51)).map_err(|_| Error::InvalidArgument)?,
            None => DEFAULT_QP,
        };
        let force_pcm = match builder.options.get("intra") {
            Some("pcm") => true,
            Some("i16x16") | None => false,
            Some(_) => return Err(Error::InvalidArgument),
        };
        let pcm_fallback = builder.options.get_bool("pcm_fallback").unwrap_or(true);
        let gop = match builder.options.get_i64("gop") {
            Some(gop) if gop >= 0 => u32::try_from(gop).map_err(|_| Error::InvalidArgument)?,
            Some(_) => return Err(Error::InvalidArgument),
            None => 0,
        };

        let cabac = match builder.options.get("entropy") {
            Some("cavlc") | None => false,
            Some("cabac") => true,
            Some(_) => return Err(Error::InvalidArgument),
        };
        if cabac && force_pcm {
            // I_PCM in CABAC slices is not implemented by this encoder.
            return Err(Error::InvalidArgument);
        }

        let mut params = params;
        params.cabac = cabac;
        let sps_rbsp = params.sps_rbsp();
        let pps_rbsp = params.pps_rbsp();
        Ok(Self {
            params,
            qp,
            force_pcm,
            pcm_fallback,
            cabac,
            idr_pic_id: 0,
            gop,
            frame_index: 0,
            frame_num: 0,
            poc_lsb: 0,
            reference: None,
            pending: VecDeque::new(),
            draining: false,
            sps_rbsp,
            pps_rbsp,
        })
    }

    /// How I_PCM may be used in this session.
    fn pcm_mode(&self) -> PcmMode {
        if self.force_pcm {
            PcmMode::Force
        } else if self.pcm_fallback {
            PcmMode::Fallback
        } else {
            PcmMode::Off
        }
    }

    /// Slice header for an IDR I slice (H.264 7.3.3).
    fn slice_header_idr(&self, bw: &mut BitWriter) {
        bw.put_ue(0); // first_mb_in_slice
        bw.put_ue(7); // slice_type: I, and all slices of the picture have this type
        bw.put_ue(0); // pic_parameter_set_id
        bw.put_bits(0, 4); // frame_num: must be 0 for an IDR picture
        bw.put_ue(self.idr_pic_id); // idr_pic_id
        bw.put_bits(0, 4); // pic_order_cnt_lsb: PicOrderCnt is 0 for IDR
        // dec_ref_pic_marking(), IdrPicFlag = 1
        bw.put_bit(false); // no_output_of_prior_pics_flag
        bw.put_bit(false); // long_term_reference_flag
        bw.put_se(i32::from(self.qp) - SLICE_QP_BASE); // slice_qp_delta
        bw.put_ue(1); // disable_deblocking_filter_idc: filter disabled
    }

    /// Slice header for a non-IDR P slice with one active reference and no
    /// list modification (H.264 7.3.3).
    fn slice_header_p(&self, bw: &mut BitWriter) {
        bw.put_ue(0); // first_mb_in_slice
        bw.put_ue(0); // slice_type: P, and all slices of the picture have this type
        bw.put_ue(0); // pic_parameter_set_id
        bw.put_bits(self.frame_num, 4); // frame_num
        bw.put_bits(self.poc_lsb, 4); // pic_order_cnt_lsb
        bw.put_bit(false); // num_ref_idx_active_override_flag: PPS default (1)
        bw.put_bit(false); // ref_pic_list_modification_flag_l0
        // dec_ref_pic_marking(), IdrPicFlag = 0: sliding window
        bw.put_bit(false); // adaptive_ref_pic_marking_mode_flag
        if self.cabac {
            bw.put_ue(0); // cabac_init_idc: P/B init table 0
        }
        bw.put_se(i32::from(self.qp) - SLICE_QP_BASE); // slice_qp_delta
        bw.put_ue(1); // disable_deblocking_filter_idc: filter disabled
    }

    /// Align the slice header with `cabac_alignment_one_bit` (H.264 7.3.3).
    fn cabac_align(bw: &mut BitWriter) {
        while !bw.is_byte_aligned() {
            bw.put_bit(true);
        }
    }

    /// One IDR I picture: every macroblock is I_16x16 (or I_PCM with CAVLC).
    fn i_slice_rbsp(&self, picture: &mut Picture) -> Vec<u8> {
        let mut bw = BitWriter::with_capacity(
            16 + (self.params.mb_width * self.params.mb_height) as usize * 384,
        );
        self.slice_header_idr(&mut bw);
        let mut coder = MbCoder::new(
            self.params.mb_width as usize,
            self.params.mb_height as usize,
            self.qp,
        );
        if self.cabac {
            Self::cabac_align(&mut bw);
            let mut cabac = CabacSlice::new(
                self.params.mb_width as usize,
                self.params.mb_height as usize,
                self.qp,
                true,
                0,
            );
            let total = self.params.mb_width * self.params.mb_height;
            let mut coded = 0;
            for mb_y in 0..self.params.mb_height as usize {
                for mb_x in 0..self.params.mb_width as usize {
                    coder.encode_mb_cabac(
                        &mut cabac,
                        &picture.source,
                        &mut picture.recon,
                        mb_x,
                        mb_y,
                    );
                    coded += 1;
                    cabac.end_of_slice(coded == total);
                }
            }
            let mut data = bw.into_bytes();
            data.extend(cabac.finish());
            return data;
        }
        let pcm = self.pcm_mode();
        for mb_y in 0..self.params.mb_height as usize {
            for mb_x in 0..self.params.mb_width as usize {
                coder.encode_mb(
                    &mut bw,
                    &picture.source,
                    &mut picture.recon,
                    mb_x,
                    mb_y,
                    pcm,
                );
            }
        }
        bw.rbsp_trailing_bits();
        bw.into_bytes()
    }

    /// One P picture: every macroblock is P_Skip, P_L0_16x16 or intra, with
    /// skip runs coded as `mb_skip_run` (H.264 7.3.4).
    fn p_slice_rbsp(&self, picture: &mut Picture) -> Vec<u8> {
        let mut bw = BitWriter::with_capacity(
            16 + (self.params.mb_width * self.params.mb_height) as usize * 384,
        );
        self.slice_header_p(&mut bw);
        let mut coder = MbCoder::new(
            self.params.mb_width as usize,
            self.params.mb_height as usize,
            self.qp,
        );
        let reference = self
            .reference
            .as_ref()
            .expect("a P picture is only coded after a reference picture");
        if self.cabac {
            Self::cabac_align(&mut bw);
            let mut cabac = CabacSlice::new(
                self.params.mb_width as usize,
                self.params.mb_height as usize,
                self.qp,
                false,
                0,
            );
            let total = self.params.mb_width * self.params.mb_height;
            let mut coded = 0;
            for mb_y in 0..self.params.mb_height as usize {
                for mb_x in 0..self.params.mb_width as usize {
                    coder.encode_p_mb_cabac(
                        &mut cabac,
                        &picture.source,
                        &mut picture.recon,
                        reference,
                        mb_x,
                        mb_y,
                    );
                    coded += 1;
                    cabac.end_of_slice(coded == total);
                }
            }
            let mut data = bw.into_bytes();
            data.extend(cabac.finish());
            return data;
        }
        let pcm = self.pcm_mode();
        let mut skip_run = 0u32;
        for mb_y in 0..self.params.mb_height as usize {
            for mb_x in 0..self.params.mb_width as usize {
                skip_run = coder.encode_p_mb(
                    &mut bw,
                    &picture.source,
                    &mut picture.recon,
                    reference,
                    mb_x,
                    mb_y,
                    pcm,
                    skip_run,
                );
            }
        }
        if skip_run > 0 {
            bw.put_ue(skip_run);
        }
        bw.rbsp_trailing_bits();
        bw.into_bytes()
    }

    fn encode_frame(&mut self, frame: &Frame) -> Result<Packet> {
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.params.width || video.height != self.params.height {
            return Err(Error::InvalidArgument);
        }
        let mut picture = Picture::new(video, self.params.mb_width, self.params.mb_height)?;
        let is_idr = self.force_pcm
            || self.reference.is_none()
            || (self.gop > 0 && self.frame_index.is_multiple_of(self.gop));

        let mut data = Vec::with_capacity(
            self.sps_rbsp.len() + self.pps_rbsp.len() + 64 + picture.source.luma.len() / 8,
        );
        let slice_rbsp = if is_idr {
            data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_SPS, &self.sps_rbsp));
            data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_PPS, &self.pps_rbsp));
            let rbsp = self.i_slice_rbsp(&mut picture);
            self.idr_pic_id ^= 1;
            self.frame_num = 1;
            self.poc_lsb = 2;
            rbsp
        } else {
            let rbsp = self.p_slice_rbsp(&mut picture);
            self.frame_num = (self.frame_num + 1) % MAX_FRAME_NUM;
            self.poc_lsb = (self.poc_lsb + 2) % MAX_FRAME_NUM;
            rbsp
        };
        data.extend_from_slice(&nal_to_annexb(
            2,
            if is_idr {
                NAL_TYPE_IDR
            } else {
                NAL_TYPE_NON_IDR
            },
            &slice_rbsp,
        ));

        self.frame_index += 1;
        self.reference = Some(picture.recon);

        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = if is_idr {
            PacketFlags::KEY
        } else {
            PacketFlags::empty()
        };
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
        out.push(if self.cabac { 77 } else { 66 }); // AVCProfileIndication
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
            long_name: "H.264 / AVC encoder",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::empty(),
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
