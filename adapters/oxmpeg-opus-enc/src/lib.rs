#![forbid(unsafe_code)]
//! Opus encoder adapter backed by the pure-Rust `rusty-opus` crate
//! (RFC 6716). No upstream source is copied here: the crate provides the
//! codec, and this adapter only converts oxmpeg frame/packet types and
//! registers the encoder.
//!
//! `extradata` is the RFC 7845 `OpusHead` identification header that Ogg and
//! Matroska need to describe an Opus stream. One or two channels are a single
//! Opus stream (channel mapping family 0); 3-8 channels use the multistream
//! wrapper with mapping family 1, i.e. Vorbis channel order (RFC 7845
//! §5.1.1), reordering the native-order input first. The encoder delay it
//! declares (pre-skip) is the codec lookahead in 48 kHz samples: 120 for
//! CELT-only coding (restricted low delay, or 2.5/5 ms frames, which SILK
//! cannot code, and general audio, which is CELT at typical rates), 312 for
//! SILK/hybrid modes, where voice dominates.
//!
//! Below libopus's rate-dependent stereo threshold the single-stream encoder
//! codes mono even for stereo input (opus_encoder.c `stream_channels`): the
//! OpusHead still declares two channels and the decoder duplicates. The
//! adapter mirrors that decision so low-bitrate stereo matches libopus.
//!
//! Options: `application` (voip, audio, lowdelay), `frame_size` (samples, or
//! `auto` for the measured per-channel-size choice), `bitrate`,
//! `complexity`, `cbr`/`vbr`/`bitrate_mode` (cbr, vbr, cvbr; default
//! constrained VBR as in libopus), `dtx`, `fec` and `packet_loss`. The
//! rate-control and robustness options apply to the mono/stereo encoder only;
//! the multistream wrapper exposes just the total bitrate.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder as WEncoder, EncoderBuilder};
use oxmpeg_codec::options::CodecOptions;
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::channel_layout::{
    ChannelLayout as WChannelLayout, ChannelOrder, VORBIS_CHANNEL_LAYOUT_OFFSETS,
    vorbis_channel_layout,
};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame as WFrame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet as WPacket, PacketFlags as WPacketFlags};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::sample_format::SampleFormat as WSample;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use rusty_opus::multistream::{ChannelLayout as MsChannelLayout, OpusMSEncoder};
use rusty_opus::{Application, OpusEncoder};

/// Largest legal Opus packet: 1275 bytes (RFC 6716 §3.2).
pub const MAX_PACKET_SIZE: usize = 1275;

/// Default frame size: 20 ms at 48 kHz.
pub const DEFAULT_FRAME_SIZE: usize = 960;

/// Frame size for `frame_size=auto`: 10 ms for mono, 20 ms otherwise.
///
/// Measured on the RFC 6716 test vectors (64 kbps mono, 128 kbps stereo,
/// decoded with libopus): at 10 ms mono gains 0.5-1.4 dB SNR over 20 ms with
/// the log-spectral distance within +-0.1 dB, while stereo loses ~1 dB SNR at
/// 10 ms. 10 ms also keeps the SILK modes available, unlike 5 ms.
fn auto_frame_size(channels: usize, rate: usize) -> usize {
    if channels == 1 { rate / 100 } else { rate / 50 }
}

fn to_w_error(e: rusty_opus::Error) -> Error {
    Error::Other(format!("rusty-opus: {e}"))
}

fn parse_application(opts: &CodecOptions) -> Result<Application> {
    match opts.get("application").unwrap_or("lowdelay") {
        "voip" => Ok(Application::Voip),
        "audio" => Ok(Application::Audio),
        "lowdelay" | "low-delay" | "restricted-lowdelay" | "restricted_lowdelay" => {
            Ok(Application::RestrictedLowDelay)
        }
        other => Err(Error::Other(format!("opus: unknown application '{other}'"))),
    }
}

/// CBR/VBR selection: an explicit `cbr` option wins, then `bitrate_mode`,
/// then `vbr`. Without any of them the encoder uses constrained VBR, matching
/// libopus's defaults (`use_vbr = 1`, `vbr_constraint = 1`).
///
/// rusty-opus's CELT rate control is always constrained VBR, so `vbr` and
/// `cvbr` select the same path; unconstrained VBR is not exposed by the crate.
fn bitrate_mode(opts: &CodecOptions) -> Result<Option<bool>> {
    if let Some(cbr) = opts.get_bool("cbr") {
        return Ok(Some(cbr));
    }
    if let Some(mode) = opts.get("bitrate_mode") {
        return match mode {
            "cbr" => Ok(Some(true)),
            "vbr" | "cvbr" => Ok(Some(false)),
            other => Err(Error::Other(format!(
                "opus: unknown bitrate_mode '{other}' (expected cbr, vbr or cvbr)"
            ))),
        };
    }
    if let Some(vbr) = opts.get_bool("vbr") {
        return Ok(Some(!vbr));
    }
    Ok(None)
}

/// Frame sizes rusty-opus accepts at `rate` (opus_encoder.c
/// `frame_size_select`): 2.5/5/10/20/40 ms, then multiples of 20 ms.
fn valid_frame_size(rate: usize, frame_size: usize) -> bool {
    [
        rate / 400,
        rate / 200,
        rate / 100,
        rate / 50,
        rate / 25,
        3 * rate / 50,
        4 * rate / 50,
        5 * rate / 50,
        6 * rate / 50,
    ]
    .contains(&frame_size)
}

/// Encoder lookahead in 48 kHz samples, i.e. the RFC 7845 pre-skip: the CELT
/// overlap is Fs/400 and SILK/hybrid coding adds Fs/250.
///
/// SILK cannot code frames shorter than 10 ms, so anything shorter is always
/// CELT-only and carries just the Fs/400 overlap. Declaring the SILK delay
/// there would trim 192 samples of real audio off the start of the stream.
///
/// rusty-opus has no SILK delay buffer, so its measured lookahead is
/// mode-dependent: exactly 120 for CELT-only packets, and ~336-350 for
/// SILK/hybrid (measured by correlating a decoded chirp with its source;
/// libopus measures 311-312 on the same signal). A single pre-skip cannot
/// match both, so pick the mode the application targets: general audio is
/// music (CELT at typical rates), voice is SILK/hybrid, where libopus's 312
/// stays within 28 samples.
fn pre_skip_for(application: Application, frame_size: usize, rate: usize) -> u16 {
    if frame_size < rate / 100 {
        return 120;
    }
    match application {
        // CELT only, and music is CELT at typical rates.
        Application::RestrictedLowDelay | Application::Audio => 120,
        Application::Voip => 312,
    }
}

/// Equivalent 20 ms rate for mode/channel/bandwidth decisions
/// (opus_encoder.c `compute_equiv_rate`), with the mode still unknown as at
/// the stereo decision point. `vbr` is libopus's `use_vbr`, i.e. `!use_cbr`.
fn compute_equiv_rate(
    bitrate: i32,
    channels: usize,
    frame_rate: i32,
    vbr: bool,
    complexity: i32,
    loss: i32,
) -> i32 {
    let mut equiv = bitrate;
    // Overhead from smaller frames.
    if frame_rate > 50 {
        equiv -= (40 * channels as i32 + 20) * (frame_rate - 50);
    }
    // CBR is about an 8% penalty for both SILK and CELT.
    if !vbr {
        equiv -= equiv / 12;
    }
    // Complexity makes about a 10% difference (from 0 to 10) in general.
    equiv = equiv * (90 + complexity) / 100;
    // Mode not known yet: half the SILK loss term.
    if loss > 0 {
        equiv -= equiv * loss / (12 * loss + 20);
    }
    equiv
}

/// Voice probability passed to the channel decision when no signal analysis
/// is available to the adapter (opus_encoder.c `voice_est`).
fn voice_estimate(application: Application) -> i32 {
    match application {
        Application::Voip => 115,
        // C's else branch covers AUDIO and RESTRICTED_LOWDELAY when the
        // analysis has not produced a voice ratio.
        Application::Audio | Application::RestrictedLowDelay => 48,
    }
}

/// Rate-dependent stereo->mono decision (opus_encoder.c `stream_channels`).
///
/// libopus codes a mono stream below an equivalent-rate threshold even when
/// the API stream is stereo; the TOC then says mono while the OpusHead still
/// declares two channels, and the decoder duplicates the channel. `prev` is
/// the previous `stream_channels` (the hysteresis term; the API channel count
/// on the first frame). Returns the number of coded channels.
// One argument per libopus input; grouping them would hide the C mapping.
#[allow(clippy::too_many_arguments)]
fn coded_channels(
    channels: usize,
    bitrate: i32,
    sample_rate: u32,
    frame_size: usize,
    use_cbr: bool,
    complexity: i32,
    loss: i32,
    application: Application,
    prev: usize,
) -> usize {
    if channels != 2 {
        return channels;
    }
    let frame_rate = (sample_rate / frame_size as u32) as i32;
    let equiv_rate = compute_equiv_rate(bitrate, channels, frame_rate, !use_cbr, complexity, loss);
    let voice_est = voice_estimate(application);
    // stereo_music_threshold / stereo_voice_threshold, interpolated by the
    // voice probability, with 1 kbps of hysteresis around the last choice.
    let mut threshold = 17_000 + ((voice_est * voice_est * (19_000 - 17_000)) >> 14);
    if prev == 2 {
        threshold -= 1_000;
    } else {
        threshold += 1_000;
    }
    if equiv_rate > threshold { 2 } else { 1 }
}

/// RFC 7845 §5.1 OpusHead identification header: magic, version, channels,
/// pre-skip, input rate, gain and mapping family. Mapping family 0
/// (mono/stereo) ends there; family 1 (Vorbis surround) appends the stream
/// count, the coupled stream count and the channel mapping table.
fn opus_head(
    channels: u8,
    pre_skip: u16,
    input_rate: u32,
    ms_layout: Option<&MsChannelLayout>,
) -> Vec<u8> {
    let mut head = Vec::with_capacity(21 + channels as usize);
    head.extend_from_slice(b"OpusHead");
    head.push(1); // version
    head.push(channels);
    head.extend_from_slice(&pre_skip.to_le_bytes());
    head.extend_from_slice(&input_rate.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes()); // output gain
    match ms_layout {
        None => head.push(0), // channel mapping family 0
        Some(layout) => {
            head.push(1); // channel mapping family 1: Vorbis order
            head.push(layout.nb_streams as u8);
            head.push(layout.nb_coupled_streams as u8);
            head.extend_from_slice(&layout.mapping);
        }
    }
    head
}

/// Reorder one interleaved frame from the native channel order into Vorbis
/// order, the order mapping family 1 codes channels in.
///
/// `VORBIS_CHANNEL_LAYOUT_OFFSETS` (shared with the Opus decoder adapter)
/// gives, for each native channel of the standard FFmpeg family-1 layout, its
/// Vorbis position; here it is used as the inverse permutation. A frame with
/// an unspecified layout is assumed to be in Vorbis order already.
fn to_vorbis_order(samples: &[f32], layout: &WChannelLayout, channels: usize) -> Result<Vec<f32>> {
    if layout.channels.is_empty() && layout.nb_channels as usize == channels {
        return Ok(samples.to_vec());
    }
    if layout.channels.len() != channels || layout.order == ChannelOrder::Unspec {
        return Err(Error::Other(format!(
            "opus: mapping family 1 needs a channel layout naming all {channels} channels"
        )));
    }
    let native = vorbis_channel_layout(channels).ok_or_else(|| {
        Error::Other(format!(
            "opus: mapping family 1 supports 1-8 channels, got {channels}"
        ))
    })?;
    let offsets = VORBIS_CHANNEL_LAYOUT_OFFSETS[channels - 1];
    let nb_samples = samples.len() / channels;
    let mut out = vec![0.0f32; samples.len()];
    for (c, channel) in layout.channels.iter().enumerate() {
        let native_index = native
            .channels
            .iter()
            .position(|n| n == channel)
            .ok_or_else(|| {
                Error::Other(format!(
                    "opus: channel {channel:?} has no Vorbis mapping family 1 position"
                ))
            })?;
        let vorbis_index = offsets[native_index] as usize;
        for i in 0..nb_samples {
            out[i * channels + vorbis_index] = samples[i * channels + c];
        }
    }
    Ok(out)
}

/// Read one sample of `fmt` from its little-endian bytes as f32 in [-1, 1).
fn read_sample(fmt: WSample, bytes: &[u8]) -> f32 {
    match fmt {
        WSample::U8 | WSample::U8p => (f32::from(bytes[0]) - 128.0) / 128.0,
        WSample::S16 | WSample::S16p => {
            f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32768.0
        }
        WSample::S32 | WSample::S32p => {
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32 / 2_147_483_648.0
        }
        WSample::S64 | WSample::S64p => {
            i64::from_le_bytes(bytes[..8].try_into().unwrap()) as f32 / 9_223_372_036_854_775_808.0
        }
        WSample::Flt | WSample::Fltp => {
            f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        }
        WSample::Dbl | WSample::Dblp => f64::from_le_bytes(bytes[..8].try_into().unwrap()) as f32,
        WSample::None => 0.0,
    }
}

/// Interleave a frame's audio planes into f32 samples, converting from the
/// frame's sample format.
fn interleaved_f32(frame: &WFrame, channels: usize) -> Result<Vec<f32>> {
    let audio = frame.audio().ok_or(Error::InvalidData)?;
    let fmt = audio.format;
    let bytes_per_sample = fmt.bytes_per_sample();
    if bytes_per_sample == 0 {
        return Err(Error::InvalidData);
    }
    let nb_samples = audio.nb_samples as usize;
    let mut out = Vec::with_capacity(nb_samples * channels);
    if fmt.is_planar() {
        if audio.planes.len() < channels {
            return Err(Error::InvalidData);
        }
        for i in 0..nb_samples {
            for plane in audio.planes.iter().take(channels) {
                let data = &plane.buffer.data()[plane.offset..];
                let offset = i * bytes_per_sample;
                let sample = data
                    .get(offset..offset + bytes_per_sample)
                    .ok_or(Error::InvalidData)?;
                out.push(read_sample(fmt, sample));
            }
        }
    } else {
        let plane = audio.planes.first().ok_or(Error::InvalidData)?;
        let data = &plane.buffer.data()[plane.offset..];
        for i in 0..nb_samples * channels {
            let offset = i * bytes_per_sample;
            let sample = data
                .get(offset..offset + bytes_per_sample)
                .ok_or(Error::InvalidData)?;
            out.push(read_sample(fmt, sample));
        }
    }
    Ok(out)
}

/// The underlying encoder topology: one mono/stereo Opus stream, or the
/// multistream wrapper that codes a surround layout as several streams.
enum InnerEncoder {
    // OpusEncoder is ~16 KiB of state; box it so the enum stays small.
    Single(Box<OpusEncoder>),
    Multistream(OpusMSEncoder),
}

struct RustyOpusEncoder {
    inner: InnerEncoder,
    pending: VecDeque<WPacket>,
    /// Channels in the input frames (multistream: total, not per stream).
    channels: usize,
    /// Channels the single-stream encoder codes. Below the libopus
    /// stereo threshold this is 1 even for stereo input: the packets are
    /// mono and the two-channel decoder duplicates the channel.
    enc_channels: usize,
    sample_rate: u32,
    /// Samples per channel in one packet.
    frame_size: usize,
    /// Codec lookahead in samples, declared as the OpusHead pre-skip.
    pre_skip: u16,
    /// Interleaved f32 input in encoder channel order (Vorbis order for
    /// multistream) that does not yet cover a whole frame.
    input: Vec<f32>,
    /// Samples per channel consumed so far, for packet timestamps.
    samples_in: u64,
    /// PTS of the first input frame, added to every packet timestamp.
    pts_offset: Option<i64>,
    time_base: Rational,
    extradata: Vec<u8>,
    /// Reused output buffer for the single-stream encoder.
    scratch: Vec<u8>,
    draining: bool,
}

impl RustyOpusEncoder {
    fn new(b: &EncoderBuilder) -> Result<Self> {
        let sample_rate = if b.sample_rate == 0 {
            48_000
        } else {
            b.sample_rate
        };
        let channels = b.channel_layout.nb_channels.max(1) as usize;
        if channels > 8 {
            return Err(Error::Other(format!(
                "opus: encoder supports 1-8 channels (mapping family 1), got {channels}"
            )));
        }
        let application = parse_application(&b.options)?;
        let frame_size = match b.options.get("frame_size") {
            Some("auto") => auto_frame_size(channels, sample_rate as usize),
            Some(value) => value.parse::<usize>().map_err(|_| {
                Error::Other(format!(
                    "opus: invalid frame size '{value}' (expected samples or auto)"
                ))
            })?,
            None => DEFAULT_FRAME_SIZE,
        };
        if !valid_frame_size(sample_rate as usize, frame_size) {
            return Err(Error::Other(format!(
                "opus: invalid frame size {frame_size} at {sample_rate} Hz"
            )));
        }
        let pre_skip = pre_skip_for(application, frame_size, sample_rate as usize);
        let bitrate = if b.bit_rate > 0 {
            b.bit_rate
        } else {
            b.options.get_i64("bitrate").unwrap_or(64_000)
        };
        let bitrate = i32::try_from(bitrate).map_err(|_| Error::InvalidArgument)?;

        let use_cbr = bitrate_mode(&b.options)?.unwrap_or(false);
        let complexity = b
            .options
            .get_i64("complexity")
            .map_or(9, |v| v.clamp(0, 10) as i32);
        let packet_loss = b
            .options
            .get_i64("packet_loss")
            .map_or(0, |v| v.clamp(0, 100) as i32);
        // libopus codes mono below its stereo threshold even for stereo input;
        // the OpusHead keeps the input channel count (see coded_channels).
        let enc_channels = coded_channels(
            channels,
            bitrate,
            sample_rate,
            frame_size,
            use_cbr,
            complexity,
            packet_loss,
            application,
            channels,
        );

        // Up to two channels is one Opus stream (mapping family 0); more is
        // the multistream wrapper in Vorbis order (family 1).
        let (inner, ms_layout) = if channels <= 2 {
            let mut inner = OpusEncoder::new(sample_rate as i32, enc_channels, application)
                .map_err(to_w_error)?;
            inner.bitrate_bps = bitrate;
            inner.use_cbr = use_cbr;
            if let Some(dtx) = b.options.get_bool("dtx") {
                inner.use_dtx = dtx;
            }
            if let Some(fec) = b.options.get_bool("fec") {
                inner.use_inband_fec = fec;
            }
            if let Some(loss) = b.options.get_i64("packet_loss") {
                inner.packet_loss_perc = loss.clamp(0, 100) as i32;
            }
            if let Some(complexity) = b.options.get_i64("complexity") {
                inner.complexity = complexity.clamp(0, 10) as i32;
            }
            (InnerEncoder::Single(Box::new(inner)), None)
        } else {
            // The multistream wrapper exposes only the total bitrate and the
            // bandwidth; its per-stream encoders are private, so rate-control
            // and robustness options cannot be set. Reject them rather than
            // silently ignoring them.
            for key in ["cbr", "vbr", "bitrate_mode", "dtx", "fec", "packet_loss"] {
                if b.options.get(key).is_some() {
                    return Err(Error::Other(format!(
                        "opus: option '{key}' is not supported with multistream (>2 channels)"
                    )));
                }
            }
            let ms_layout = MsChannelLayout::surround(channels, 1)
                .map_err(|e| Error::Other(format!("opus multistream layout: {e}")))?;
            let mut inner = OpusMSEncoder::new(sample_rate as i32, channels, 1, application)
                .map_err(to_w_error)?;
            inner.set_bitrate(bitrate);
            (InnerEncoder::Multistream(inner), Some(ms_layout))
        };

        Ok(Self {
            inner,
            pending: VecDeque::new(),
            channels,
            enc_channels,
            sample_rate,
            frame_size,
            pre_skip,
            input: Vec::new(),
            samples_in: 0,
            pts_offset: None,
            time_base: b.time_base,
            extradata: opus_head(channels as u8, pre_skip, sample_rate, ms_layout.as_ref()),
            // 64 kbps at 20 ms is ~160 bytes; leave room for high bitrates
            // while still rejecting a runaway encoder.
            scratch: vec![0; 8192],
            draining: false,
        })
    }

    /// Timestamp of the next packet in `time_base` units.
    ///
    /// The packet timeline follows FFmpeg's `audio_frame_queue`: the first
    /// packet starts at `-pre_skip`, because the first decoded samples are the
    /// codec delay that players discard. Muxers that store a granule
    /// including the delay (Ogg) add the pre-skip back.
    fn next_pts(&self) -> i64 {
        self.pts_offset.unwrap_or(0)
            + rescale_q(
                self.samples_in as i64 - i64::from(self.pre_skip),
                Rational::new(1, self.sample_rate as i32),
                self.time_base,
            )
    }

    fn push_packet(&mut self, data: &[u8]) {
        let mut pkt = WPacket::from_slice(data);
        let pts = self.next_pts();
        pkt.pts = pts;
        pkt.dts = pts;
        pkt.duration = rescale_q(
            self.frame_size as i64,
            Rational::new(1, self.sample_rate as i32),
            self.time_base,
        );
        pkt.flags.insert(WPacketFlags::KEY);
        self.pending.push_back(pkt);
        self.samples_in += self.frame_size as u64;
    }

    /// Encode every complete frame buffered in `input`.
    fn encode_ready(&mut self) -> Result<()> {
        let frame_samples = self.frame_size * self.enc_channels;
        while self.input.len() >= frame_samples {
            let data = encode_frame(
                &mut self.inner,
                &mut self.scratch,
                self.frame_size,
                &self.input[..frame_samples],
            )?;
            self.input.drain(..frame_samples);
            self.push_packet(&data);
        }
        Ok(())
    }
}

/// Encode one frame (interleaved, in encoder channel order) with whichever
/// topology is active and return its packet bytes.
fn encode_frame(
    inner: &mut InnerEncoder,
    scratch: &mut [u8],
    frame_size: usize,
    samples: &[f32],
) -> Result<Vec<u8>> {
    match inner {
        InnerEncoder::Single(enc) => {
            let written = enc
                .encode(samples, frame_size, scratch)
                .map_err(to_w_error)?;
            Ok(scratch[..written].to_vec())
        }
        InnerEncoder::Multistream(enc) => enc.encode(samples, frame_size).map_err(to_w_error),
    }
}

impl WEncoder for RustyOpusEncoder {
    fn send_frame(&mut self, frame: Option<&WFrame>) -> Result<()> {
        match frame {
            Some(frame) => {
                if self.pts_offset.is_none() && frame.pts != NOPTS_VALUE {
                    self.pts_offset = Some(frame.pts);
                }
                let layout = frame.audio().map(|a| &a.channel_layout);
                let mut samples = interleaved_f32(frame, self.channels)?;
                if self.enc_channels == 1 && self.channels == 2 {
                    // libopus downmixes stereo to mono at the CELT input stage
                    // (celt_encoder.c compute_mdcts, `(L+R)/2`) when it codes a
                    // mono stream; averaging here is the same by linearity.
                    samples = samples
                        .chunks_exact(2)
                        .map(|p| 0.5 * (p[0] + p[1]))
                        .collect();
                }
                if matches!(self.inner, InnerEncoder::Multistream(_)) {
                    // Mapping family 1 codes channels in Vorbis order; the
                    // frame is in the native order.
                    let layout = layout.ok_or(Error::InvalidData)?;
                    samples = to_vorbis_order(&samples, layout, self.channels)?;
                }
                self.input.extend_from_slice(&samples);
                self.encode_ready()
            }
            None => {
                if !self.draining {
                    self.draining = true;
                    // The codec delays its output by the lookahead declared
                    // as pre-skip: the last input samples only leave the
                    // encoder after that many more samples have been pushed
                    // in. Pad with silence up to the next frame boundary past
                    // `fed + pre_skip` (libopus pads at end of stream too) so
                    // the tail of the input is not lost.
                    let fed = self.samples_in as usize + self.input.len() / self.enc_channels;
                    let end = fed + self.pre_skip as usize;
                    let target = end.div_ceil(self.frame_size) * self.frame_size;
                    // `input` holds encoder-order samples, which is one channel
                    // per sample after a stereo->mono downmix: pad at
                    // `enc_channels`, not at the input channel count.
                    self.input
                        .resize(self.input.len() + (target - fed) * self.enc_channels, 0.0);
                    self.encode_ready()?;
                    // The final packet only carries the tail of the input and
                    // the lookahead flush. End its duration at `input +
                    // pre_skip` (FFmpeg's audio_frame_queue does the same) so
                    // the container's last granule is exact even without a
                    // separately supplied stream duration.
                    if let Some(last) = self.pending.back_mut() {
                        let start = self.samples_in as usize - self.frame_size;
                        if end > start && end < self.samples_in as usize {
                            last.duration = rescale_q(
                                (end - start) as i64,
                                Rational::new(1, self.sample_rate as i32),
                                self.time_base,
                            );
                        }
                    }
                }
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<WPacket> {
        if let Some(pkt) = self.pending.pop_front() {
            return Ok(pkt);
        }
        if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.input.clear();
        self.samples_in = 0;
        self.pts_offset = None;
        self.draining = false;
    }

    fn extradata(&self) -> Option<Vec<u8>> {
        Some(self.extradata.clone())
    }
}

struct RustyOpusEncoderFactory;

impl EncoderFactory for RustyOpusEncoderFactory {
    fn descriptor(&self) -> &oxmpeg_codec::encoder::EncoderDescriptor {
        static DESC: oxmpeg_codec::encoder::EncoderDescriptor =
            oxmpeg_codec::encoder::EncoderDescriptor {
                codec_id: CodecId::Opus,
                name: "opus_rusty",
                long_name: "Opus Audio [pure-Rust rusty-opus encoder]",
                media_type: MediaType::Audio,
                capabilities: CodecCapabilities::empty(),
                properties: CodecProperties::LOSSY,
                supported_sample_formats: &[
                    WSample::U8,
                    WSample::S16,
                    WSample::S32,
                    WSample::S64,
                    WSample::Flt,
                    WSample::Dbl,
                    WSample::U8p,
                    WSample::S16p,
                    WSample::S32p,
                    WSample::S64p,
                    WSample::Fltp,
                    WSample::Dblp,
                ],
                supported_pixel_formats: &[],
                priority: 50,
            };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn WEncoder>> {
        Ok(Box::new(RustyOpusEncoder::new(&builder)?))
    }
}

inventory::submit!(&RustyOpusEncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::channel_layout::ChannelLayout;
    use oxmpeg_core::frame::{FrameData, FramePlane};

    fn builder() -> EncoderBuilder {
        let mut b = EncoderBuilder::new(CodecId::Opus, MediaType::Audio);
        b.sample_rate = 48_000;
        b.channel_layout = ChannelLayout::mono();
        b.time_base = Rational::new(1, 48_000);
        b.bit_rate = 64_000;
        b
    }

    fn audio_frame(samples: &[f32], channels: usize) -> WFrame {
        let layout = if channels == 1 {
            ChannelLayout::mono()
        } else {
            ChannelLayout::stereo()
        };
        let mut frame = WFrame::new_audio(
            (samples.len() / channels) as u32,
            WSample::Flt,
            48_000,
            layout,
        );
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        if let FrameData::Audio(audio) = &mut frame.data {
            audio.planes = vec![FramePlane {
                buffer: Buffer::from_slice(&bytes),
                offset: 0,
                linesize: bytes.len(),
            }];
        }
        frame
    }

    fn sine(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| 0.5 * (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin())
            .collect()
    }

    fn encode_all(enc: &mut RustyOpusEncoder, samples: &[f32]) -> Vec<WPacket> {
        for chunk in samples.chunks(960) {
            enc.send_frame(Some(&audio_frame(chunk, 1))).unwrap();
        }
        enc.send_frame(None).unwrap();
        let mut packets = Vec::new();
        while let Ok(pkt) = enc.receive_packet() {
            packets.push(pkt);
        }
        packets
    }

    /// The identification header must be a complete family-0 OpusHead with
    /// the CELT-only lookahead and the 48 kHz input rate.
    #[test]
    fn extradata_is_rfc7845_opus_head() {
        let enc = RustyOpusEncoder::new(&builder()).unwrap();
        let head = enc.extradata().expect("Opus always has extradata");
        assert_eq!(head.len(), 19);
        assert_eq!(&head[..8], b"OpusHead");
        assert_eq!(head[8], 1); // version
        assert_eq!(head[9], 1); // channels
        assert_eq!(u16::from_le_bytes([head[10], head[11]]), 120); // pre-skip
        assert_eq!(
            u32::from_le_bytes([head[12], head[13], head[14], head[15]]),
            48_000
        );
        assert_eq!(i16::from_le_bytes([head[16], head[17]]), 0); // gain
        assert_eq!(head[18], 0); // mapping family
    }

    /// General audio is music, which rusty-opus codes CELT at typical rates:
    /// the declared delay is the measured CELT lookahead (the MDCT overlap).
    #[test]
    fn audio_application_declares_celt_pre_skip() {
        let b = builder().option("application", "audio");
        let enc = RustyOpusEncoder::new(&b).unwrap();
        let head = enc.extradata().unwrap();
        assert_eq!(u16::from_le_bytes([head[10], head[11]]), 120);
    }

    /// Voice is SILK/hybrid, where libopus's 312 (CELT overlap + SILK delay)
    /// stays closest to rusty-opus's measured ~340.
    #[test]
    fn voip_application_declares_312_pre_skip() {
        let b = builder().option("application", "voip");
        let enc = RustyOpusEncoder::new(&b).unwrap();
        let head = enc.extradata().unwrap();
        assert_eq!(u16::from_le_bytes([head[10], head[11]]), 312);
    }

    /// SILK cannot code frames shorter than 10 ms, so 2.5/5 ms frames are CELT-only
    /// and declare just the 120-sample CELT lookahead even for the applications
    /// that would otherwise use SILK. Longer frames keep the application's
    /// pre-skip: 120 for audio (CELT at typical rates) and lowdelay, 312 for voip.
    #[test]
    fn short_frames_declare_celt_pre_skip() {
        let pre_skip = |opts: &[(&str, &str)]| {
            let b = opts.iter().fold(builder(), |b, (k, v)| b.option(k, v));
            let head = RustyOpusEncoder::new(&b).unwrap().extradata().unwrap();
            u16::from_le_bytes([head[10], head[11]])
        };
        for app in ["audio", "voip"] {
            assert_eq!(
                pre_skip(&[("application", app), ("frame_size", "120")]),
                120
            );
            assert_eq!(
                pre_skip(&[("application", app), ("frame_size", "240")]),
                120
            );
        }
        assert_eq!(
            pre_skip(&[("application", "audio"), ("frame_size", "480")]),
            120
        );
        assert_eq!(
            pre_skip(&[("application", "audio"), ("frame_size", "960")]),
            120
        );
        assert_eq!(
            pre_skip(&[("application", "voip"), ("frame_size", "480")]),
            312
        );
        assert_eq!(
            pre_skip(&[("application", "voip"), ("frame_size", "960")]),
            312
        );
        assert_eq!(
            pre_skip(&[("application", "lowdelay"), ("frame_size", "960")]),
            120
        );
    }

    /// 64 kbps CBR mono 20 ms packets must stay inside the RFC 6716 limit.
    #[test]
    fn packet_size_is_bounded() {
        let mut enc = RustyOpusEncoder::new(&builder()).unwrap();
        let packets = encode_all(&mut enc, &sine(48_000));
        // 50 input frames plus the final frame that flushes the 120-sample
        // CELT lookahead.
        assert_eq!(packets.len(), 51);
        for pkt in &packets {
            assert!(
                pkt.size() <= MAX_PACKET_SIZE,
                "packet of {} bytes exceeds the Opus limit",
                pkt.size()
            );
            assert!(pkt.size() > 0);
        }
        // Timestamps advance by one frame in the 1/48000 time base, starting
        // at -pre-skip (FFmpeg's audio_frame_queue convention).
        assert_eq!(packets[0].pts, -120);
        assert_eq!(packets[1].pts, 840);
        assert_eq!(packets[0].duration, 960);
    }

    /// The drain frame flushes the codec lookahead: exactly one extra packet
    /// even when the input already ends on a frame boundary.
    #[test]
    fn drain_flushes_the_lookahead() {
        let mut enc = RustyOpusEncoder::new(&builder()).unwrap();
        enc.send_frame(Some(&audio_frame(&sine(960), 1))).unwrap();
        assert!(enc.receive_packet().is_ok());
        assert_eq!(enc.receive_packet().unwrap_err(), Error::Again);
        enc.send_frame(None).unwrap();
        assert!(enc.receive_packet().is_ok());
        assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);
    }

    /// A partial final frame is padded and emitted when the stream drains.
    #[test]
    fn partial_frame_is_padded_on_drain() {
        let mut enc = RustyOpusEncoder::new(&builder()).unwrap();
        enc.send_frame(Some(&audio_frame(&sine(1000), 1))).unwrap();
        assert!(enc.receive_packet().is_ok());
        assert_eq!(enc.receive_packet().unwrap_err(), Error::Again);
        enc.send_frame(None).unwrap();
        assert!(enc.receive_packet().is_ok());
        assert_eq!(enc.receive_packet().unwrap_err(), Error::Eof);
    }

    #[test]
    fn invalid_frame_size_is_rejected() {
        let b = builder().option("frame_size", "100");
        assert!(RustyOpusEncoder::new(&b).is_err());
    }

    #[test]
    fn non_numeric_frame_size_is_rejected() {
        let b = builder().option("frame_size", "fast");
        assert!(RustyOpusEncoder::new(&b).is_err());
    }

    /// `frame_size=auto` picks 10 ms for mono and keeps 20 ms otherwise; the
    /// packet duration in the 1/48000 time base exposes the choice.
    #[test]
    fn auto_frame_size_follows_channel_count() {
        let mut enc = RustyOpusEncoder::new(&builder().option("frame_size", "auto")).unwrap();
        enc.send_frame(Some(&audio_frame(&sine(480), 1))).unwrap();
        assert_eq!(enc.receive_packet().unwrap().duration, 480);

        let mut b = builder().option("frame_size", "auto");
        b.channel_layout = ChannelLayout::stereo();
        let mut enc = RustyOpusEncoder::new(&b).unwrap();
        enc.send_frame(Some(&audio_frame(&sine(1920), 2))).unwrap();
        assert_eq!(enc.receive_packet().unwrap().duration, 960);
    }

    #[test]
    fn more_than_eight_channels_is_rejected() {
        let mut b = builder();
        b.channel_layout = ChannelLayout::unspec(9);
        assert!(RustyOpusEncoder::new(&b).is_err());
    }

    /// 5.1 goes through the multistream wrapper with a family-1 OpusHead:
    /// 4 streams, 2 coupled, the standard Vorbis channel mapping.
    #[test]
    fn five_one_extradata_is_mapping_family_1() {
        let mut b = builder();
        b.channel_layout = ChannelLayout::surround_5_1();
        b.bit_rate = 256_000;
        let enc = RustyOpusEncoder::new(&b).unwrap();
        let head = enc.extradata().unwrap();
        assert_eq!(head.len(), 27); // 21 bytes + 6 mapping entries
        assert_eq!(&head[..8], b"OpusHead");
        assert_eq!(head[9], 6); // channels
        assert_eq!(head[18], 1); // mapping family
        assert_eq!(head[19], 4); // streams
        assert_eq!(head[20], 2); // coupled streams
        // Vorbis order FL, FC, FR, BL, BR, LFE.
        assert_eq!(&head[21..], &[0, 4, 1, 2, 3, 5]);
        assert!(matches!(enc.inner, InnerEncoder::Multistream(_)));
    }

    /// Native 5.1 order is FL FR FC LFE BL BR; Vorbis order is
    /// FL FC FR BL BR LFE, so the permutation moves FC to 1, FR to 2,
    /// the backs down by one and LFE to 5.
    #[test]
    fn five_one_input_is_reordered_to_vorbis_order() {
        let layout = ChannelLayout::surround_5_1();
        // One sample per channel, tagged by native channel index.
        let samples = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let out = to_vorbis_order(&samples, &layout, 6).unwrap();
        assert_eq!(out, vec![0.0, 2.0, 1.0, 4.0, 5.0, 3.0]);
    }

    /// The bitrate-mode options pick CBR or VBR; `vbr` and `cvbr` are the
    /// same path in rusty-opus (CELT is always constrained VBR). The default
    /// is VBR, as in libopus.
    #[test]
    fn bitrate_mode_options() {
        let use_cbr = |b: &EncoderBuilder| match RustyOpusEncoder::new(b).unwrap().inner {
            InnerEncoder::Single(enc) => enc.use_cbr,
            InnerEncoder::Multistream(_) => unreachable!(),
        };
        assert!(!use_cbr(&builder()));
        assert!(use_cbr(&builder().option("cbr", "1")));
        assert!(!use_cbr(&builder().option("cbr", "0")));
        assert!(use_cbr(&builder().option("bitrate_mode", "cbr")));
        assert!(!use_cbr(&builder().option("bitrate_mode", "vbr")));
        assert!(!use_cbr(&builder().option("bitrate_mode", "cvbr")));
        assert!(!use_cbr(&builder().option("vbr", "1")));
        assert!(use_cbr(&builder().option("vbr", "0")));
        // An explicit `cbr` wins over `bitrate_mode`.
        assert!(use_cbr(
            &builder().option("cbr", "1").option("bitrate_mode", "vbr")
        ));
        assert!(RustyOpusEncoder::new(&builder().option("bitrate_mode", "nope")).is_err());
    }

    /// The default VBR mode produces variable packet sizes, while an explicit
    /// `cbr=1` keeps them constant (and unchanged by the default switch).
    #[test]
    fn default_vbr_varies_packet_sizes_and_explicit_cbr_does_not() {
        let sizes = |opts: &[(&str, &str)]| {
            let b = opts.iter().fold(builder(), |b, (k, v)| b.option(k, v));
            let mut enc = RustyOpusEncoder::new(&b).unwrap();
            encode_all(&mut enc, &sine(48_000))
                .iter()
                .map(|p| p.size())
                .collect::<Vec<usize>>()
        };
        let vbr = sizes(&[]);
        let cbr = sizes(&[("cbr", "1")]);
        assert!(
            vbr.iter().min() != vbr.iter().max(),
            "default VBR packet sizes should vary"
        );
        assert!(
            cbr.windows(2).all(|w| w[0] == w[1]),
            "explicit CBR packet sizes should stay constant"
        );
    }

    /// DTX and FEC are wired to the single-stream encoder fields; the
    /// multistream wrapper has no such controls and rejects them.
    #[test]
    fn dtx_and_fec_options() {
        let enc = RustyOpusEncoder::new(&builder().option("dtx", "1").option("fec", "1")).unwrap();
        match enc.inner {
            InnerEncoder::Single(e) => {
                assert!(e.use_dtx);
                assert!(e.use_inband_fec);
            }
            InnerEncoder::Multistream(_) => unreachable!(),
        }
        let mut b = builder();
        b.channel_layout = ChannelLayout::surround_5_1();
        assert!(RustyOpusEncoder::new(&b.option("dtx", "1")).is_err());
    }

    /// Stereo input is interleaved channel by channel and survives the
    /// encode path; the TOC stereo bit (bit 2) matches the channel count.
    #[test]
    fn stereo_input_encodes() {
        let mut b = builder();
        b.channel_layout = ChannelLayout::stereo();
        let mut enc = RustyOpusEncoder::new(&b).unwrap();
        let mono = sine(960);
        let stereo: Vec<f32> = mono.iter().flat_map(|&s| [s, -s]).collect();
        enc.send_frame(Some(&audio_frame(&stereo, 2))).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert!(pkt.size() <= MAX_PACKET_SIZE);
        assert_eq!((pkt.data.data()[0] >> 2) & 1, 1, "TOC stereo bit");

        let mut enc = RustyOpusEncoder::new(&builder()).unwrap();
        enc.send_frame(Some(&audio_frame(&mono, 1))).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!((pkt.data.data()[0] >> 2) & 1, 0, "TOC mono bit");
    }

    /// Planar input (the format the Opus decoder emits) is converted too.
    #[test]
    fn planar_float_input_encodes() {
        let mut enc = RustyOpusEncoder::new(&builder()).unwrap();
        let samples = sine(960);
        let mut frame = WFrame::new_audio(960, WSample::Fltp, 48_000, ChannelLayout::mono());
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        if let FrameData::Audio(audio) = &mut frame.data {
            audio.planes = vec![FramePlane {
                buffer: Buffer::from_slice(&bytes),
                offset: 0,
                linesize: bytes.len(),
            }];
        }
        enc.send_frame(Some(&frame)).unwrap();
        assert!(enc.receive_packet().is_ok());
    }

    /// The rate-dependent stereo->mono decision matches libopus: at a very
    /// low bitrate the stream is coded mono while the OpusHead still declares
    /// the two API channels (the decoder duplicates the channel).
    #[test]
    fn low_bitrate_stereo_is_coded_mono() {
        let mut b = builder();
        b.channel_layout = ChannelLayout::stereo();
        b.bit_rate = 6_000;
        let mut enc = RustyOpusEncoder::new(&b).unwrap();
        assert_eq!(enc.enc_channels, 1);
        assert_eq!(
            enc.extradata().unwrap()[9],
            2,
            "OpusHead keeps the API channels"
        );
        let mono = sine(960);
        let stereo: Vec<f32> = mono.iter().flat_map(|&s| [s, -s]).collect();
        enc.send_frame(Some(&audio_frame(&stereo, 2))).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!((pkt.data.data()[0] >> 2) & 1, 0, "TOC mono bit");
    }

    /// A standard stereo bitrate keeps coding both channels.
    #[test]
    fn standard_bitrate_stereo_is_coded_stereo() {
        let mut b = builder();
        b.channel_layout = ChannelLayout::stereo();
        b.bit_rate = 128_000;
        let mut enc = RustyOpusEncoder::new(&b).unwrap();
        assert_eq!(enc.enc_channels, 2);
        let mono = sine(960);
        let stereo: Vec<f32> = mono.iter().flat_map(|&s| [s, -s]).collect();
        enc.send_frame(Some(&audio_frame(&stereo, 2))).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!((pkt.data.data()[0] >> 2) & 1, 1, "TOC stereo bit");
    }

    /// Mono coding averages the two input channels, as libopus's CELT input
    /// stage does; stereo coding keeps them interleaved unchanged.
    #[test]
    fn mono_coding_downmixes_input() {
        let mut b = builder();
        b.channel_layout = ChannelLayout::stereo();
        b.bit_rate = 6_000;
        let mut enc = RustyOpusEncoder::new(&b).unwrap();
        enc.send_frame(Some(&audio_frame(&[1.0, 3.0], 2))).unwrap();
        assert_eq!(enc.input, vec![2.0]);

        b.bit_rate = 128_000;
        let mut enc = RustyOpusEncoder::new(&b).unwrap();
        enc.send_frame(Some(&audio_frame(&[1.0, 3.0], 2))).unwrap();
        assert_eq!(enc.input, vec![1.0, 3.0]);
    }

    /// Threshold table: mono below the libopus stereo threshold and stereo at
    /// the standard bitrates; mono input is never upmixed.
    #[test]
    fn coded_channels_thresholds() {
        let ch = |br: i32| {
            coded_channels(
                2,
                br,
                48_000,
                960,
                true,
                9,
                0,
                Application::RestrictedLowDelay,
                2,
            )
        };
        assert_eq!(ch(4_000), 1);
        assert_eq!(ch(6_000), 1);
        assert_eq!(ch(16_000), 1);
        assert_eq!(ch(20_000), 2);
        assert_eq!(ch(64_000), 2);
        assert_eq!(ch(128_000), 2);
        assert_eq!(
            coded_channels(
                1,
                6_000,
                48_000,
                960,
                true,
                9,
                0,
                Application::RestrictedLowDelay,
                1
            ),
            1
        );
    }
}
