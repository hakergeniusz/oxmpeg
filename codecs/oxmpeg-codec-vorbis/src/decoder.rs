//! Native Vorbis I decoder.
//!
//! Ported from FFmpeg `libavcodec/vorbisdec.c` (audio packet decoding,
//! inverse coupling, overlap-add) and `libavutil/float_dsp.c`
//! (`vector_fmul_window`).

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::{
    ChannelLayout, VORBIS_CHANNEL_LAYOUT_OFFSETS, vorbis_channel_layout,
};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketSideDataType};
use oxmpeg_core::sample_format::SampleFormat;

use crate::bitreader::BitReader;
use crate::floor;
use crate::mdct::Imdct;
use crate::residue;
use crate::setup::{self, VorbisSetup};
use crate::tables;

/// Split Xiph-laced extradata into its three headers.
///
/// Equivalent to `avpriv_split_xiph_headers(extradata, size, 30, ...)`.
fn split_xiph_headers(extradata: &[u8]) -> Result<[(&[u8], usize); 3]> {
    let mut out = [(&[][..], 0usize); 3];

    if extradata.len() >= 6 && u16::from_be_bytes([extradata[0], extradata[1]]) as usize == 30 {
        let mut pos = 0usize;
        let mut overall_len = 6usize;
        for slot in out.iter_mut() {
            if pos + 2 > extradata.len() {
                return Err(Error::InvalidData.with_context("vorbis extradata corrupt"));
            }
            let len = u16::from_be_bytes([extradata[pos], extradata[pos + 1]]) as usize;
            pos += 2;
            if pos + len > extradata.len() {
                return Err(Error::InvalidData.with_context("vorbis extradata corrupt"));
            }
            *slot = (&extradata[pos..pos + len], len);
            pos += len;
            overall_len += len;
            if overall_len > extradata.len() {
                return Err(Error::InvalidData.with_context("vorbis extradata corrupt"));
            }
        }
        return Ok(out);
    }

    if extradata.len() >= 3 && extradata[0] == 2 {
        // Xiph lacing.
        let mut pos = 1usize;
        let mut overall_len = 3usize;
        let mut lens = [0usize; 3];
        for len in lens.iter_mut().take(2) {
            loop {
                if pos >= extradata.len() {
                    return Err(Error::InvalidData.with_context("vorbis extradata corrupt"));
                }
                if extradata[pos] != 0xff {
                    break;
                }
                *len += 0xff;
                overall_len += 0xff;
                pos += 1;
            }
            *len += extradata[pos] as usize;
            overall_len += extradata[pos] as usize;
            pos += 1;
            if overall_len > extradata.len() {
                return Err(Error::InvalidData.with_context("vorbis extradata corrupt"));
            }
        }
        lens[2] = extradata.len() - overall_len;
        out[0] = (&extradata[pos..pos + lens[0]], lens[0]);
        out[1] = (&extradata[pos + lens[0]..pos + lens[0] + lens[1]], lens[1]);
        out[2] = (&extradata[pos + lens[0] + lens[1]..], lens[2]);
        return Ok(out);
    }

    Err(Error::InvalidData.with_context("vorbis extradata corrupt"))
}

/// FFmpeg `vector_fmul_window` from `libavutil/float_dsp.c`.
///
/// `dst` has `2 * len` entries, `src0`/`src1` have `len`, and `win` is the
/// full `2 * len` window table.
fn vector_fmul_window(dst: &mut [f32], src0: &[f32], src1: &[f32], win: &[f32], len: usize) {
    for t in 0..len {
        let j = len - 1 - t;
        let s0 = src0[t];
        let s1 = src1[j];
        let wi = win[t];
        let wj = win[2 * len - 1 - t];
        dst[t] = s0 * wj - s1 * wi;
        dst[len + j] = s0 * wi + s1 * wj;
    }
}

/// `vorbis_inverse_coupling` from `libavcodec/vorbisdsp.c`.
///
/// `mag_off` and `ang_off` index the same buffer; when they are equal the
/// C code aliases `mag` and `ang`, and the read/write order below reproduces
/// its result.
fn inverse_coupling(buf: &mut [f32], mag_off: usize, ang_off: usize, len: usize) {
    for i in 0..len {
        let m = buf[mag_off + i];
        let a = buf[ang_off + i];
        if m > 0.0 {
            if a > 0.0 {
                buf[ang_off + i] = m - a;
            } else {
                buf[ang_off + i] = m;
                buf[mag_off + i] = m + a;
            }
        } else if a > 0.0 {
            buf[ang_off + i] = m + a;
        } else {
            buf[ang_off + i] = m;
            buf[mag_off + i] = m - a;
        }
    }
}

/// Native Vorbis I decoder.
pub struct VorbisDecoder {
    descriptor: CodecDescriptor,
    channels: usize,
    sample_rate: u32,
    blocksize: [usize; 2],
    setup: Option<VorbisSetup>,
    mdct: [Option<Imdct>; 2],
    /// Block flag of the previous packet, -1 before the first one.
    previous_window: i32,
    /// Overlap buffer, `channels * blocksize[1] / 4` floats.
    saved: Vec<f32>,
    /// Residue/MDCT buffer, `channels * blocksize[1] / 2` floats.
    channel_residues: Vec<f32>,
    /// Floor/output vectors, `channels * blocksize[1] / 2` floats.
    floor_vecs: Vec<f32>,
    channel_layout: ChannelLayout,
    first_frame: bool,
    skip_remaining: u32,
    queue: VecDeque<Frame>,
    draining: bool,
}

impl VorbisDecoder {
    pub fn new(params: CodecParameters) -> Result<Self> {
        if params.codec_id != CodecId::Vorbis {
            return Err(Error::InvalidData
                .with_context(format!("expected Vorbis, got {}", params.codec_id.name())));
        }
        let descriptor = CodecDescriptor {
            id: CodecId::Vorbis,
            media_type: MediaType::Audio,
            name: "vorbis",
            long_name: "Vorbis",
            properties: CodecProperties::LOSSY,
            profiles: &[],
        };
        let mut decoder = Self {
            descriptor,
            channels: 0,
            sample_rate: 0,
            blocksize: [0, 0],
            setup: None,
            mdct: [None, None],
            previous_window: -1,
            saved: Vec::new(),
            channel_residues: Vec::new(),
            floor_vecs: Vec::new(),
            channel_layout: ChannelLayout::unspec(0),
            first_frame: true,
            skip_remaining: 0,
            queue: VecDeque::new(),
            draining: false,
        };
        if !params.extradata.is_empty() {
            decoder.parse_headers(&params.extradata)?;
        }
        Ok(decoder)
    }

    fn parse_headers(&mut self, extradata: &[u8]) -> Result<()> {
        let headers = split_xiph_headers(extradata)?;
        let id = headers[0].0;
        let setup = headers[2].0;

        let mut br = BitReader::new(id);
        if br.bits(8) != 1 {
            return Err(
                Error::InvalidData.with_context("vorbis: first header is not the id header")
            );
        }
        self.parse_id_packet(&mut br)?;

        let mut br = BitReader::new(setup);
        if br.bits(8) != 5 {
            return Err(
                Error::InvalidData.with_context("vorbis: third header is not the setup header")
            );
        }
        self.parse_setup_packet(&mut br)
    }

    /// Parse an identification header body (after the packet type byte),
    /// resetting all decode state like FFmpeg's `vorbis_free` + id parse.
    fn parse_id_packet(&mut self, br: &mut BitReader<'_>) -> Result<()> {
        let id = setup::parse_id_header(br)?;
        tracing::debug!(
            version = id.version,
            channels = id.channels,
            sample_rate = id.sample_rate,
            bitrate_maximum = id.bitrate_maximum,
            bitrate_nominal = id.bitrate_nominal,
            bitrate_minimum = id.bitrate_minimum,
            blocksize_small = id.blocksize[0],
            blocksize_large = id.blocksize[1],
            "vorbis id header"
        );

        self.channels = id.channels;
        self.sample_rate = id.sample_rate;
        self.blocksize = id.blocksize;
        self.channel_layout = vorbis_channel_layout(id.channels)
            .unwrap_or_else(|| ChannelLayout::unspec(id.channels as i32));
        self.setup = None;
        self.mdct = [None, None];
        self.saved = vec![0.0; id.blocksize[1] / 4 * id.channels];
        self.channel_residues = vec![0.0; id.blocksize[1] / 2 * id.channels];
        self.floor_vecs = vec![0.0; id.blocksize[1] / 2 * id.channels];
        self.previous_window = -1;
        self.first_frame = true;
        self.skip_remaining = 0;

        for bf in 0..2 {
            self.mdct[bf] = Some(Imdct::new(id.blocksize[bf] / 2));
        }
        Ok(())
    }

    /// Parse a setup header body (after the packet type byte).
    fn parse_setup_packet(&mut self, br: &mut BitReader<'_>) -> Result<()> {
        self.setup = Some(setup::parse_setup_header(
            br,
            self.channels,
            &self.blocksize,
        )?);
        Ok(())
    }

    /// Decode one audio packet, returning the number of output samples per
    /// channel (`retlen`).
    fn decode_audio_packet(&mut self, data: &[u8]) -> Result<usize> {
        let channels = self.channels;
        let blocksize = self.blocksize;
        let max_vlen = blocksize[1] / 2;

        let setup = self
            .setup
            .as_mut()
            .ok_or_else(|| Error::InvalidData.with_context("vorbis: no setup header"))?;
        let mut br = BitReader::new(data);

        if br.bit() {
            return Err(Error::InvalidData.with_context("vorbis: not a Vorbis I audio packet"));
        }

        let mode_count = setup.modes.len();
        let mode_number = if mode_count == 1 {
            0
        } else {
            let m = br.bits(setup::ilog((mode_count - 1) as u32) as usize) as usize;
            if m >= mode_count {
                return Err(Error::InvalidData.with_context("vorbis: mode number out of range"));
            }
            m
        };
        let mode = &setup.modes[mode_number];
        let blockflag = mode.blockflag as usize;
        let mapping_idx = mode.mapping as usize;
        let blocksize_cur = blocksize[blockflag];
        let vlen = blocksize_cur / 2;

        let mut previous_window = self.previous_window;
        if blockflag == 1 {
            let code = br.bits(2);
            if previous_window < 0 {
                previous_window = (code >> 1) as i32;
            }
        } else if previous_window < 0 {
            previous_window = 0;
        }

        let channel_residues = &mut self.channel_residues;
        let floor_vecs = &mut self.floor_vecs;
        channel_residues[..channels * vlen].fill(0.0);
        for i in 0..channels {
            floor_vecs[i * max_vlen..i * max_vlen + vlen].fill(0.0);
        }

        // Decode floors.
        let mapping = &setup.mappings[mapping_idx];
        let mut no_residue = [false; 255];
        for i in 0..channels {
            let floor_idx = if mapping.submaps > 1 {
                mapping.submap_floor[mapping.mux[i] as usize] as usize
            } else {
                mapping.submap_floor[0] as usize
            };
            let unused = floor::decode(
                &mut br,
                &mut setup.floors[floor_idx],
                &setup.codebooks,
                blockflag,
                &mut floor_vecs[i * max_vlen..(i + 1) * max_vlen],
            )?;
            no_residue[i] = unused;
        }

        // Nonzero vector propagation for coupled channels.
        for i in (0..mapping.coupling_steps).rev() {
            let mag = mapping.magnitude[i] as usize;
            let ang = mapping.angle[i] as usize;
            if !(no_residue[mag] && no_residue[ang]) {
                no_residue[mag] = false;
                no_residue[ang] = false;
            }
        }

        // Decode residues.
        let mut res_chan = [0u8; 255];
        let mut res_num = 0usize;
        let mut ch_left = channels;
        let mut ch_res_ptr = 0usize;
        let mut do_not_decode = [false; 255];
        for i in 0..mapping.submaps as usize {
            let mut ch = 0usize;
            for j in 0..channels {
                if mapping.submaps == 1 || i == mapping.mux[j] as usize {
                    res_chan[j] = res_num as u8;
                    do_not_decode[ch] = no_residue[j];
                    ch += 1;
                    res_num += 1;
                }
            }
            if ch_left < ch {
                return Err(
                    Error::InvalidData.with_context("vorbis: too many channels in residue decode")
                );
            }
            if ch > 0 {
                let res_idx = mapping.submap_residue[i] as usize;
                residue::decode_residue(
                    &mut br,
                    &mut setup.residues[res_idx],
                    &setup.codebooks,
                    ch,
                    &mut do_not_decode[..ch],
                    &mut channel_residues[ch_res_ptr..],
                    vlen,
                    ch_left,
                )?;
            }
            ch_res_ptr += ch * vlen;
            ch_left -= ch;
        }
        if ch_left > 0 {
            return Err(Error::InvalidData.with_context("vorbis: channel mapping left over"));
        }

        // Inverse coupling.
        for i in (0..mapping.coupling_steps).rev() {
            let mag = res_chan[mapping.magnitude[i] as usize] as usize * blocksize_cur / 2;
            let ang = res_chan[mapping.angle[i] as usize] as usize * blocksize_cur / 2;
            inverse_coupling(channel_residues, mag, ang, vlen);
        }

        // Dot product with the floor curve, then the IMDCT.
        for j in (0..channels).rev() {
            let off = res_chan[j] as usize * blocksize_cur / 2;
            if no_residue[j] {
                channel_residues[off..off + vlen].fill(0.0);
                continue;
            }
            let fv = &mut floor_vecs[j * max_vlen..j * max_vlen + vlen];
            for (f, r) in fv.iter_mut().zip(&channel_residues[off..off + vlen]) {
                *f *= *r;
            }
            self.mdct[blockflag]
                .as_mut()
                .expect("mdct initialised with id header")
                .transform(fv, &mut channel_residues[off..off + vlen]);
        }

        // Overlap-add and save the tail for the next packet.
        let retlen = (blocksize_cur + blocksize[previous_window as usize]) / 4;
        let bs0 = blocksize[0];
        let bs1 = blocksize[1];
        let win = tables::vwin(blocksize[blockflag & previous_window as usize]);
        let saved = &mut self.saved;
        for j in 0..channels {
            let roff = res_chan[j] as usize * blocksize_cur / 2;
            let buf = &channel_residues[roff..roff + vlen];
            let ret = &mut floor_vecs[j * max_vlen..];
            let sv = &mut saved[j * bs1 / 4..(j + 1) * bs1 / 4];
            if blockflag == previous_window as usize {
                vector_fmul_window(
                    &mut ret[..blocksize_cur / 2],
                    sv,
                    buf,
                    win,
                    blocksize_cur / 4,
                );
            } else if blockflag > previous_window as usize {
                vector_fmul_window(&mut ret[..bs0 / 2], sv, buf, win, bs0 / 4);
                let d = (bs1 - bs0) / 4;
                ret[bs0 / 2..bs0 / 2 + d].copy_from_slice(&buf[bs0 / 4..bs0 / 4 + d]);
            } else {
                let d = (bs1 - bs0) / 4;
                ret[..d].copy_from_slice(&sv[..d]);
                vector_fmul_window(&mut ret[d..d + bs0 / 2], &sv[d..], buf, win, bs0 / 4);
            }
            sv[..blocksize_cur / 4].copy_from_slice(&buf[blocksize_cur / 4..blocksize_cur / 2]);
        }
        self.previous_window = blockflag as i32;

        Ok(retlen)
    }

    /// Build the output frame for one decoded packet and apply gapless
    /// trimming the way FFmpeg's `discard_samples` does.
    fn output_frame(
        &mut self,
        packet: &Packet,
        retlen: usize,
        trim_start: u32,
        trim_end: u32,
    ) -> Result<Option<Frame>> {
        let channels = self.channels;
        let max_vlen = self.blocksize[1] / 2;

        let mut skip = self.skip_remaining;
        if self.first_frame {
            self.first_frame = false;
            skip = retlen as u32;
        }
        if trim_start != 0 {
            skip = trim_start;
        }

        if skip as usize >= retlen {
            self.skip_remaining = skip - retlen as u32;
            return Ok(None);
        }
        let start = skip as usize;
        self.skip_remaining = 0;
        let mut count = retlen - start;

        if trim_end > 0 && trim_end as usize <= retlen {
            let discard = (trim_end as usize).min(count);
            if discard == count {
                return Ok(None);
            }
            count -= discard;
        }

        // Channel i of the Vorbis stream is output at offsets[i].
        let offsets: &[u8] = if channels <= 8 {
            VORBIS_CHANNEL_LAYOUT_OFFSETS[channels - 1]
        } else {
            &[]
        };
        let mut decoded_for_output = vec![0usize; channels];
        for (dec, &out_ch) in offsets.iter().enumerate() {
            decoded_for_output[out_ch as usize] = dec;
        }
        if channels > 8 {
            for (ch, dec) in decoded_for_output.iter_mut().enumerate() {
                *dec = ch;
            }
        }

        let mut frame = Frame::new_audio(
            count as u32,
            SampleFormat::Fltp,
            self.sample_rate,
            self.channel_layout.clone(),
        );
        if packet.pts != oxmpeg_core::timestamp::NOPTS_VALUE {
            frame.pts = packet.pts + start as i64;
        }
        frame.duration = count as i64;

        let mut planes = Vec::with_capacity(channels);
        for &dec in &decoded_for_output {
            let samples = &self.floor_vecs[dec * max_vlen + start..dec * max_vlen + start + count];
            let mut bytes = Vec::with_capacity(samples.len() * 4);
            for s in samples {
                bytes.extend_from_slice(&s.to_ne_bytes());
            }
            planes.push(FramePlane {
                buffer: Buffer::from_slice(&bytes),
                offset: 0,
                linesize: samples.len() * 4,
            });
        }
        if let FrameData::Audio(ref mut audio) = frame.data {
            audio.planes = planes;
        }
        Ok(Some(frame))
    }
}

impl Decoder for VorbisDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        let Some(packet) = packet else {
            self.draining = true;
            return Ok(());
        };

        let data = packet.data.data();

        // Header packets may also arrive through the packet path.
        if data.len() > 7 && data[0] == 1 {
            let mut br = BitReader::new(&data[1..]);
            return self.parse_id_packet(&mut br);
        }
        if data.len() > 7 && data[0] == 3 {
            tracing::debug!("vorbis: ignoring comment header packet");
            return Ok(());
        }
        if data.len() > 7 && data[0] == 5 && self.setup.is_none() && !self.saved.is_empty() {
            let mut br = BitReader::new(&data[1..]);
            return self.parse_setup_packet(&mut br);
        }
        if self.setup.is_none() {
            return Err(Error::InvalidData.with_context("vorbis: data packet before headers"));
        }

        // New extradata (codebook change) side data.
        if let Some(sd) = packet
            .side_data
            .iter()
            .find(|sd| sd.data_type == PacketSideDataType::NewExtradata)
        {
            self.parse_headers(&sd.data)?;
        }

        // Gapless trim: SkipSamples side data is (start, end) as u32 LE;
        // demuxers may also set the packet trim fields directly.
        let mut trim_start = packet.trim_start;
        let mut trim_end = packet.trim_end;
        if let Some(sd) = packet
            .side_data
            .iter()
            .find(|sd| sd.data_type == PacketSideDataType::SkipSamples)
            && sd.data.len() >= 8
        {
            let start = u32::from_le_bytes([sd.data[0], sd.data[1], sd.data[2], sd.data[3]]);
            let end = u32::from_le_bytes([sd.data[4], sd.data[5], sd.data[6], sd.data[7]]);
            if start != 0 {
                trim_start = start;
            }
            if end != 0 {
                trim_end = end;
            }
        }

        let retlen = self.decode_audio_packet(data)?;
        if let Some(frame) = self.output_frame(packet, retlen, trim_start, trim_end)? {
            self.queue.push_back(frame);
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.queue.pop_front() {
            return Ok(frame);
        }
        if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.saved.fill(0.0);
        self.previous_window = -1;
        self.first_frame = true;
        self.skip_remaining = 0;
        self.draining = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.descriptor
    }
}

/// Decoder factory (priority 100: native implementation beats the
/// symphonia Vorbis adapter at priority 50).
struct VorbisDecoderFactory;

impl DecoderFactory for VorbisDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Vorbis,
            name: "vorbis",
            long_name: "Vorbis",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::DR1.union(CodecCapabilities::CHANNEL_CONF),
            properties: CodecProperties::LOSSY,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(VorbisDecoder::new(params)?))
    }
}

inventory::submit!(&VorbisDecoderFactory as &dyn DecoderFactory);
