//! Baseline intra encoder: single-slice IDR pictures of I_16x16 macroblocks
//! with CAVLC residual coding, plus an I_PCM fallback.
//!
//! The parameter sets are repeated before every IDR picture so each packet is
//! independently decodable. Output is Annex B (start-code delimited NAL units).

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
use crate::mb::{MbCoder, PcmMode};
use crate::nal::{NAL_TYPE_IDR, NAL_TYPE_PPS, NAL_TYPE_SPS, nal_to_annexb, nal_to_raw};
use crate::params::EncoderParams;
use crate::picture::PaddedPlanes;

/// Default quantization parameter for the I_16x16 path.
const DEFAULT_QP: u8 = 26;

/// QP the PPS `pic_init_qp_minus26 = 0` makes the slice QP base.
const SLICE_QP_BASE: i32 = 26;

/// One picture being encoded: the padded source and the reconstructed samples
/// that intra prediction reads from.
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

/// H.264 Baseline intra encoder producing Annex B IDR pictures.
pub struct H264Encoder {
    params: EncoderParams,
    /// Picture quantization parameter (I_16x16 path).
    qp: u8,
    /// Code every macroblock as I_PCM (lossless).
    force_pcm: bool,
    /// Allow the rate-distortion I_PCM fallback for I_16x16 macroblocks.
    pcm_fallback: bool,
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

        let sps_rbsp = params.sps_rbsp();
        let pps_rbsp = params.pps_rbsp();
        Ok(Self {
            params,
            qp,
            force_pcm,
            pcm_fallback,
            idr_pic_id: 0,
            pending: VecDeque::new(),
            draining: false,
            sps_rbsp,
            pps_rbsp,
        })
    }

    /// Slice header for an IDR I slice (H.264 7.3.3), followed by the slice data.
    fn slice_rbsp(&self, picture: &mut Picture) -> Vec<u8> {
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
        bw.put_se(i32::from(self.qp) - SLICE_QP_BASE); // slice_qp_delta
        bw.put_ue(1); // disable_deblocking_filter_idc: filter disabled

        let pcm = if self.force_pcm {
            PcmMode::Force
        } else if self.pcm_fallback {
            PcmMode::Fallback
        } else {
            PcmMode::Off
        };
        let mut coder = MbCoder::new(
            self.params.mb_width as usize,
            self.params.mb_height as usize,
            self.qp,
        );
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

    fn encode_frame(&mut self, frame: &Frame) -> Result<Packet> {
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.params.width || video.height != self.params.height {
            return Err(Error::InvalidArgument);
        }
        let mut picture = Picture::new(video, self.params.mb_width, self.params.mb_height)?;
        let slice_rbsp = self.slice_rbsp(&mut picture);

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
            properties: CodecProperties::INTRA_ONLY,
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
