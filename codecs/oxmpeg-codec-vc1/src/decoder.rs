//! Header-only VC-1 / WMV3 decoder (milestone M1).
//!
//! `send_packet()` parses sequence headers, entry points and frame
//! headers from Annex-B style start codes (Advanced profile / `vc1`
//! codec) or from extradata + raw frame bits (Simple/Main profile /
//! `wmv3` codec). No pixels are produced yet: `receive_frame()` returns
//! `Error::Again` until the macroblock layer (M2+) exists. This mirrors
//! FFmpeg's `vc1_decode_frame()` split in `vc1dec.c` / `vc1.c`, where
//! header parsing precedes MB decoding, and keeps the crate registrable
//! via `inventory` without claiming pixel output.

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;

use crate::BitReader;
use crate::headers::{
    EntryPoint, FrameContext, FrameHeader, SequenceHeader, parse_entry_point, parse_extradata,
    parse_frame_header_adv, parse_frame_header_simple_main, parse_sequence_header,
    parse_wmv3_extradata,
};
use crate::startcode::{
    CODE_ENTRYPOINT, CODE_FIELD, CODE_FRAME, CODE_SEQHDR, split_markers, unescape_buffer,
};

/// Stateful VC-1 context subset for M1 (sequence + entry point + last frame header).
#[derive(Debug, Default)]
pub struct Vc1Decoder {
    seq: Option<SequenceHeader>,
    entry: Option<EntryPoint>,
    last_frame_header: Option<FrameHeader>,
    /// Packets seen, for diagnostics; pixel decoding is M2+.
    packets_parsed: u64,
}

impl Vc1Decoder {
    pub fn new(params: &CodecParameters) -> Result<Self> {
        let mut d = Self::default();
        if !params.extradata.is_empty() {
            // WMV3 extradata is raw sequence-header bits; VC1 (WVC1)
            // extradata is start-code delimited. Sniff the marker.
            if params.extradata.len() >= 3
                && params.extradata[0] == 0
                && params.extradata[1] == 0
                && params.extradata[2] == 1
            {
                let (seq, ep) = parse_extradata(&params.extradata)?;
                d.seq = seq;
                d.entry = ep;
            } else {
                d.seq = Some(parse_wmv3_extradata(&params.extradata)?);
            }
        }
        Ok(d)
    }

    pub fn sequence_header(&self) -> Option<&SequenceHeader> {
        self.seq.as_ref()
    }

    pub fn entry_point(&self) -> Option<&EntryPoint> {
        self.entry.as_ref()
    }

    pub fn last_frame_header(&self) -> Option<&FrameHeader> {
        self.last_frame_header.as_ref()
    }

    pub fn packets_parsed(&self) -> u64 {
        self.packets_parsed
    }

    fn frame_context(&self) -> Result<FrameContext> {
        let seq = self.seq.as_ref().ok_or(Error::InvalidData)?;
        Ok(FrameContext::from_headers(seq, self.entry.as_ref()))
    }

    fn parse_packet(&mut self, data: &[u8]) -> Result<()> {
        self.packets_parsed += 1;
        if data.len() >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 1 {
            // Advanced profile, start-code delimited (vc1dec.c scan loop).
            let segs = split_markers(data);
            for seg in &segs {
                let raw = unescape_buffer(&data[seg.start..seg.end]);
                let mut br = BitReader::new(&raw);
                match seg.code {
                    CODE_SEQHDR => {
                        self.seq = Some(parse_sequence_header(&mut br)?);
                    }
                    CODE_ENTRYPOINT => {
                        let seq = self.seq.clone().ok_or(Error::InvalidData)?;
                        self.entry = Some(parse_entry_point(&mut br, &seq)?);
                    }
                    CODE_FRAME | CODE_FIELD => {
                        let ctx = self.frame_context()?;
                        let fh = parse_frame_header_adv(
                            &mut br,
                            &ctx,
                            false,
                            false,
                            0,
                            crate::headers::FrameCodingMode::Progressive,
                        )?;
                        self.last_frame_header = Some(fh);
                    }
                    _ => {}
                }
            }
            Ok(())
        } else {
            // Simple/Main (WMV3): raw frame bits, sequence already parsed
            // from extradata in new(). VC1 without start codes in WVC1
            // interlaced form is not handled at M1 (see VC1_M0.md).
            let ctx = self.frame_context()?;
            let mut br = BitReader::new(data);
            let fh = parse_frame_header_simple_main(&mut br, &ctx)?;
            self.last_frame_header = Some(fh);
            Ok(())
        }
    }
}

impl Decoder for Vc1Decoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            None => Ok(()),
            Some(p) => self.parse_packet(p.data.data()),
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        // M1: headers only. More input (the MB layer, M2+) is needed
        // before any pixel frame can be produced.
        Err(Error::Again)
    }

    fn flush(&mut self) {
        self.last_frame_header = None;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        static DESC: CodecDescriptor = CodecDescriptor {
            id: CodecId::Vc1,
            media_type: MediaType::Video,
            name: "vc1",
            long_name: "SMPTE VC-1 video (M1 headers only)",
            properties: CodecProperties::LOSSY,
            profiles: &[],
        };
        &DESC
    }
}

struct Vc1DecoderFactory;
struct Wmv3DecoderFactory;

macro_rules! factory {
    ($name:ident, $id:expr, $label:expr) => {
        impl DecoderFactory for $name {
            fn descriptor(&self) -> &DecoderDescriptor {
                static DESC: DecoderDescriptor = DecoderDescriptor {
                    codec_id: $id,
                    name: $label,
                    long_name: $label,
                    media_type: MediaType::Video,
                    capabilities: CodecCapabilities::empty(),
                    properties: CodecProperties::LOSSY,
                    priority: 100,
                };
                &DESC
            }
            fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
                Ok(Box::new(Vc1Decoder::new(&params)?))
            }
        }
        inventory::submit!(&$name as &dyn DecoderFactory);
    };
}

factory!(Vc1DecoderFactory, CodecId::Vc1, "vc1");
factory!(Wmv3DecoderFactory, CodecId::Wmv3, "wmv3");
