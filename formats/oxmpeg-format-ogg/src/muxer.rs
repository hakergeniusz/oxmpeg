//! Ogg muxer for Vorbis, Opus, FLAC, Speex and Theora.
//!
//! Mirrors FFmpeg's `libavformat/oggenc.c`: each logical bitstream gets its
//! own serial number and page sequence, headers are written first (the first
//! header page carries BOS), and the last page of each bitstream carries EOS
//! and the final granule position.
//!
//! The Oxmpeg `Muxer` trait passes encoded packets with a stream time base but
//! no granule field, so the granule position is derived the same way FFmpeg's
//! `ogg_write_packet_internal()` does it: `granule = pts + duration` rescaled
//! into granule units (the Vorbis stream rate, or 48 kHz for Opus). Packets
//! without a PTS fall back to accumulating decoded durations (`VorbisParser`
//! block sizes / the Opus TOC byte) and then PTS deltas. The Opus pre-skip is
//! added once to the final page granule (see `write_trailer`).
//!
//! Theora granules are keyframe-shifted instead: the high bits count the
//! frames up to the last keyframe and the low `kfgshift` bits count frames
//! since it (libtheora's granule convention, packed by FFmpeg's oggenc).
//!
//! Pages flush when full, when the remaining space is smaller than the next
//! packet, or once the page spans the default `page_duration` of 1 second.
//!
//! FLAC is wrapped with the RFC 5334 mapping: the first header packet carries
//! the FLAC mapping magic, the mapping versions, the header count, the fLaC
//! marker and the STREAMINFO block; the second carries a VORBIS_COMMENT block.
//!
//! Theora streams write the three Xiph headers (identification, comment,
//! setup) exactly as the extradata carries them, so a demux/remux round trip
//! keeps every header packet identical.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_format::demuxer::{Chapter, Stream};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::{debug, trace, warn};

use crate::mapping::{flac_frame_duration, opus_duration};
use crate::page::{MAX_SEGMENTS, PageBuilder, lacing_values};
use crate::vorbis_parser::{VorbisParser, split_xiph_headers};

/// Codecs the Ogg muxer can write header packets for.
pub(crate) enum OggCodec {
    Vorbis,
    Opus,
    Flac,
    Speex,
    Theora(TheoraState),
}

/// Theora granule state (FFmpeg's `OGGStreamContext` fields `kfgshift`,
/// `last_kf_pts` and `vrev`).
pub(crate) struct TheoraState {
    /// Width of the granule's "frames since the last keyframe" field.
    pub(crate) kfgshift: u32,
    /// Version sub-byte of the identification header. Before 3.2.1 the granule
    /// marks the frame start instead of its end.
    pub(crate) vrev: u8,
    /// Frame index of the last keyframe.
    pub(crate) last_kf_pts: i64,
    /// Unpacked timestamp of the previous packet, for the VFR page flush.
    pub(crate) last_timestamp: i64,
    /// The current page holds a keyframe and must be flushed before the next
    /// packet (or by the trailer, which marks it EOS).
    pub(crate) pending_flush: bool,
}

/// Per-stream muxer state. Mirrors FFmpeg's `OGGStreamContext`.
pub(crate) struct StreamState {
    pub(crate) codec: OggCodec,
    pub(crate) time_base: Rational,
    /// Granule position unit (Vorbis stream rate, 48000 for Opus).
    pub(crate) granule_rate: u32,
    pub(crate) serial: u32,
    pub(crate) page: PageBuilder,
    pub(crate) vorbis_parser: Option<VorbisParser>,
    /// Granule position of the current packet, as FFmpeg computes it:
    /// `pts + duration` in granule units, plus `pre_skip` for Opus. Theora
    /// stores the keyframe-shifted granule here.
    pub(crate) granule: u64,
    /// Codec initial padding (Opus pre-skip), in granule units.
    pub(crate) pre_skip: i64,
    /// Granule position where the current page started (FFmpeg's
    /// `page.start_granule`), used for the preferred page duration.
    pub(crate) page_start: Option<i64>,
    pub(crate) last_pts: i64,
    pub(crate) have_pts: bool,
    /// Stream duration in `time_base` units when the header knows it. The
    /// final page granule is capped at `duration + pre_skip`, like FFmpeg's
    /// oggenc, so the padding packet the encoder emits to flush its lookahead
    /// does not stretch the reported stream duration.
    pub(crate) stream_duration: Option<i64>,
    /// Samples per Speex packet (`frame_size * frames_per_packet` from the
    /// Speex identification header), used when a packet carries no duration.
    pub(crate) speex_packet_size: i64,
}

impl StreamState {
    fn new(
        codec: OggCodec,
        time_base: Rational,
        granule_rate: u32,
        serial: u32,
        vorbis_parser: Option<VorbisParser>,
        pre_skip: i64,
        stream_duration: Option<i64>,
    ) -> Self {
        Self {
            codec,
            time_base,
            granule_rate,
            serial,
            page: PageBuilder::new(serial),
            vorbis_parser,
            granule: 0,
            pre_skip,
            page_start: None,
            last_pts: 0,
            have_pts: false,
            stream_duration,
            speex_packet_size: 0,
        }
    }

    /// Number of samples a packet adds to the granule position.
    fn packet_duration(&mut self, data: &[u8], packet_duration: i64) -> i64 {
        match &mut self.codec {
            OggCodec::Vorbis => {
                if let Some(parser) = &mut self.vorbis_parser {
                    let d = parser.frame(data).unwrap_or(0);
                    if d > 0 {
                        return d;
                    }
                }
            }
            OggCodec::Opus => {
                let d = opus_duration(data).unwrap_or(0);
                if d > 0 {
                    return d;
                }
            }
            OggCodec::Flac => {
                // FLAC frames carry their block size in the frame header.
                let d = flac_frame_duration(data);
                if d > 0 {
                    return d;
                }
            }
            OggCodec::Speex => {
                // Speex packets have no self-delimiting duration field; the
                // identification header gives the fixed packet size.
                if self.speex_packet_size > 0 {
                    return self.speex_packet_size;
                }
            }
            OggCodec::Theora(_) => {
                // Theora granules are keyframe-shifted; advance_granule()
                // handles them before reaching this fallback.
            }
        }

        // FFmpeg's oggenc derives a missing duration from the time delta
        // between consecutive packets, expressed in granule units.
        if packet_duration > 0 && self.granule_rate > 0 {
            let rate = Rational::new(1, self.granule_rate as i32);
            let d = rescale_q(packet_duration, self.time_base, rate);
            if d > 0 {
                return d;
            }
        }
        0
    }

    /// Update the granule position for a packet.
    ///
    /// FFmpeg's `ogg_write_packet_internal()` uses
    /// `granule = pkt->pts + pkt->duration` (rescaled into granule units):
    /// the granule counts decoded samples, including the codec delay at the
    /// start, so the Opus pre-skip is *not* added here (measured against
    /// `ffmpeg -c:a libopus`: a 2 s file has data page granules 48000 and
    /// 96000). Only when the packet carries no PTS does it fall back to
    /// accumulating decoded durations. The pre-skip is added once to the
    /// final page granule in `write_trailer`.
    ///
    /// Theora packs a keyframe-shifted granule instead: the high bits hold the
    /// frame index of the last keyframe and the low `kfgshift` bits the frames
    /// since it (FFmpeg's oggenc and libtheora's granule convention).
    fn advance_granule(&mut self, data: &[u8], packet: &Packet) {
        if let OggCodec::Theora(theora) = &mut self.codec {
            let pts = if theora.vrev < 1 {
                packet.pts
            } else {
                packet.pts.wrapping_add(packet.duration)
            };
            if packet.flags.contains(PacketFlags::KEY) {
                theora.last_kf_pts = pts;
            }
            let mut pframe = pts.wrapping_sub(theora.last_kf_pts);
            // A missing keyframe flag must not overflow the pframe field.
            if pframe >= (1i64 << theora.kfgshift) {
                theora.last_kf_pts = theora.last_kf_pts.wrapping_add(pframe);
                pframe = 0;
            }
            let mask = (1u64 << theora.kfgshift) - 1;
            self.granule =
                ((theora.last_kf_pts as u64) << theora.kfgshift) | (pframe as u64 & mask);
            if self.page_start.is_none() {
                self.page_start = Some(packet.pts);
            }
            return;
        }
        if packet.pts != i64::MIN {
            let rate = Rational::new(1, self.granule_rate as i32);
            let end = packet.pts.wrapping_add(packet.duration.max(0));
            let granule = rescale_q(end, self.time_base, rate);
            if self.page_start.is_none() {
                self.page_start = Some(rescale_q(packet.pts, self.time_base, rate));
            }
            if granule >= 0 {
                self.granule = granule as u64;
                self.last_pts = packet.pts;
                self.have_pts = true;
                return;
            }
        }

        let mut samples = self.packet_duration(data, packet.duration);

        if samples <= 0
            && self.have_pts
            && packet.pts != i64::MIN
            && packet.pts > self.last_pts
            && self.granule_rate > 0
        {
            let rate = Rational::new(1, self.granule_rate as i32);
            let delta = rescale_q(packet.pts - self.last_pts, self.time_base, rate);
            if delta > 0 {
                samples = delta;
            }
        }
        if samples > 0 {
            self.granule = self.granule.wrapping_add(samples as u64);
        }
        if packet.pts != i64::MIN {
            self.last_pts = packet.pts;
            self.have_pts = true;
        }
    }

    /// Unpack a Theora granule into its frame index (FFmpeg's
    /// `ogg_granule_to_timestamp()`): `(gp >> shift) + (gp & mask)`. For audio
    /// codecs the granule already is the timestamp.
    fn granule_timestamp(&self, granule: u64) -> i64 {
        match &self.codec {
            OggCodec::Theora(theora) => {
                let mask = (1u64 << theora.kfgshift) - 1;
                ((granule >> theora.kfgshift) + (granule & mask)) as i64
            }
            _ => granule as i64,
        }
    }

    /// FFmpeg's `ogg_key_granule()`: a Theora granule with no frames since
    /// the keyframe marks a keyframe page.
    fn is_key_granule(&self) -> bool {
        match &self.codec {
            OggCodec::Theora(theora) => {
                theora.kfgshift > 0 && self.granule & ((1u64 << theora.kfgshift) - 1) == 0
            }
            _ => false,
        }
    }

    /// FFmpeg's default `page_duration` option is 1 second: flush the
    /// current page once its granule span reaches that.
    fn page_span_exceeded(&self) -> bool {
        let Some(start) = self.page_start else {
            return false;
        };
        let span = self.granule_timestamp(self.granule) - start;
        // Theora granules are frames, whose duration is the stream time base;
        // audio granules are samples at `granule_rate`.
        let granule_time_base = match &self.codec {
            OggCodec::Theora(_) => self.time_base,
            _ => Rational::new(1, self.granule_rate as i32),
        };
        let span_us = rescale_q(span, granule_time_base, Rational::new(1, 1_000_000));
        span_us >= 1_000_000
    }
}

/// Ogg muxer instance.
pub(crate) struct OggMuxer {
    streams: Vec<StreamState>,
    /// Deterministic serial override, used by `set_option("serial", ...)`.
    serial_override: Option<u32>,
    /// Chapters to write into the Vorbis-comment header (FFmpeg's
    /// `AVFormatContext->chapters`, read by `ogg_write_vorbiscomment()`).
    chapters: Vec<Chapter>,
    header_written: bool,
    finished: bool,
}

impl OggMuxer {
    pub(crate) fn new() -> Self {
        Self {
            streams: Vec::new(),
            serial_override: None,
            chapters: Vec::new(),
            header_written: false,
            finished: false,
        }
    }

    /// A deterministic, non-cryptographic serial, as FFmpeg uses a random
    /// 32-bit value from `av_get_random_seed()`.
    fn next_serial() -> u32 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        nanos.rotate_left(13) ^ std::process::id().wrapping_mul(0x9e37_79b9)
    }

    /// Add one packet to a stream's current page, splitting it across pages
    /// when it does not fit. Each piece is one lacing value, exactly as
    /// `ogg_stream_packetin()` writes it.
    fn add_packet(
        io: &mut BufferedIo,
        state: &mut StreamState,
        data: &[u8],
        granule: u64,
    ) -> Result<()> {
        // FFmpeg avoids a continued page when the remaining space is smaller
        // than the whole packet: flush first so the packet starts fresh.
        if !state.page.is_empty() && MAX_SEGMENTS * 255 - state.page.body_len() < data.len() {
            state.page.flush(io, false)?;
            state.page_start = Some(state.granule_timestamp(state.granule));
        }
        let lacing = lacing_values(data.len());
        let mut offset = 0usize;
        for (i, &segment) in lacing.iter().enumerate() {
            if state.page.is_full() {
                // When the page ends in the middle of the packet the next
                // page carries CONT. A page boundary exactly between packets
                // is a normal page with no continuation.
                state.page.flush(io, false)?;
                state.page.set_continued(i > 0);
                state.page_start = Some(state.granule_timestamp(state.granule));
            }
            let len = usize::from(segment);
            state.page.add(&[segment], &data[offset..offset + len])?;
            offset += len;
        }
        debug_assert_eq!(offset, data.len());
        state.page.set_granule(granule);
        Ok(())
    }

    fn write_header_pages(&mut self, io: &mut BufferedIo, headers: &[Vec<u8>]) -> Result<()> {
        let serial = self.streams.last().map_or(0, |s| s.serial);
        // Index-based to avoid holding a mutable borrow of `self.streams`
        // while calling the static helper.
        let idx = self.streams.len() - 1;
        for (i, packet) in headers.iter().enumerate() {
            Self::add_packet(io, &mut self.streams[idx], packet, 0)?;
            if i == 0 || i + 1 == headers.len() {
                // First header alone on the BOS page, remaining headers on a
                // separate page, matching FFmpeg's oggenc header layout.
                self.streams[idx].page.flush(io, false)?;
            }
        }
        debug!(serial, packets = headers.len(), "Ogg headers written");
        Ok(())
    }
}

impl Muxer for OggMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }
        self.streams.clear();
        self.finished = false;

        let base_serial = self.serial_override.unwrap_or_else(Self::next_serial);
        let mut prepared: Vec<(StreamState, Vec<Vec<u8>>)> = Vec::with_capacity(streams.len());
        for (i, stream) in streams.iter().enumerate() {
            let params = &stream.codec_params;
            let mut time_base = stream.time_base;
            let (codec, headers, granule_rate, parser, pre_skip, packet_size) = match params
                .codec_id
            {
                CodecId::Vorbis => {
                    let mut headers = vorbis_headers(&params.extradata)?;
                    if !self.chapters.is_empty() {
                        headers[1] = with_chapter_comments(&headers[1], 7, &self.chapters)?;
                    }
                    let rate = if params.sample_rate > 0 {
                        params.sample_rate
                    } else {
                        let id = &headers[0];
                        u32::from_le_bytes([id[12], id[13], id[14], id[15]])
                    };
                    if rate == 0 {
                        return Err(Error::InvalidData);
                    }
                    let parser = match VorbisParser::new(&params.extradata) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            debug!(?e, "Vorbis granule parser unavailable, using packet timing");
                            None
                        }
                    };
                    (OggCodec::Vorbis, headers, rate, parser, 0, 0)
                }
                CodecId::Opus => {
                    let channels = params.channel_layout.nb_channels.max(1) as u8;
                    let mut headers =
                        opus_headers(&params.extradata, params.sample_rate, channels)?;
                    if !self.chapters.is_empty() {
                        headers[1] = with_chapter_comments(&headers[1], 8, &self.chapters)?;
                    }
                    // FFmpeg adds the codec's initial padding (the OpusHead
                    // pre-skip, rescaled from the input rate to the 48 kHz
                    // granule clock) to every packet's granule position.
                    let pre_skip = headers[0]
                        .get(10..12)
                        .map(|b| u16::from_le_bytes([b[0], b[1]]) as i64)
                        .unwrap_or(0);
                    let sample_rate = if params.sample_rate > 0 {
                        params.sample_rate
                    } else {
                        48_000
                    };
                    let pre_skip = rescale_q(
                        pre_skip,
                        Rational::new(1, sample_rate as i32),
                        Rational::new(1, 48_000),
                    );
                    (OggCodec::Opus, headers, 48_000, None, pre_skip, 0)
                }
                CodecId::Flac => {
                    let (headers, rate) =
                        flac_headers(&params.extradata, &stream.metadata, &self.chapters)?;
                    (OggCodec::Flac, headers, rate, None, 0, 0)
                }
                CodecId::Speex => {
                    let channels = params.channel_layout.nb_channels.max(1) as u8;
                    let (headers, rate, packet_size) = speex_headers(
                        &params.extradata,
                        params.sample_rate,
                        channels,
                        params.bit_rate,
                        &stream.metadata,
                    )?;
                    (OggCodec::Speex, headers, rate, None, 0, packet_size)
                }
                CodecId::Theora => {
                    let theora = theora_headers(&params.extradata, &self.chapters)?;
                    if let Some(tb) = theora.time_base {
                        time_base = tb;
                    }
                    let codec = OggCodec::Theora(TheoraState {
                        kfgshift: theora.kfgshift,
                        vrev: theora.vrev,
                        last_kf_pts: 0,
                        last_timestamp: 0,
                        pending_flush: false,
                    });
                    (codec, theora.packets, 0, None, 0, 0)
                }
                _ => {
                    warn!(codec_id = ?params.codec_id, "unsupported codec for Ogg muxing");
                    return Err(Error::InvalidArgument);
                }
            };

            let mut state = StreamState::new(
                codec,
                time_base,
                granule_rate,
                base_serial.wrapping_add(i as u32),
                parser,
                pre_skip,
                (stream.duration > 0).then_some(stream.duration),
            );
            state.speex_packet_size = packet_size;
            prepared.push((state, headers));
        }

        for (state, headers) in prepared {
            self.streams.push(state);
            // The helper needs the stream in `self.streams` to add packets.
            self.write_header_pages(io, &headers)?;
        }
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::InvalidArgument);
        }
        if self.finished {
            return Err(Error::InvalidArgument);
        }
        let idx = packet.stream_index;
        let state = self.streams.get_mut(idx).ok_or(Error::StreamNotFound)?;
        // A keyframe page is held back so the trailer can still mark it EOS;
        // it is flushed right before the next packet.
        let pending = matches!(&state.codec, OggCodec::Theora(t) if t.pending_flush);
        if pending {
            let previous = match &mut state.codec {
                OggCodec::Theora(theora) => {
                    theora.pending_flush = false;
                    theora.last_timestamp
                }
                _ => 0,
            };
            state.page.flush(io, false)?;
            state.page_start = Some(previous);
        }
        let data = packet.data.data();
        state.advance_granule(data, packet);
        let granule = state.granule;
        // FFmpeg's ogg_buffer_data() starts a fresh page before a Theora
        // keyframe or a VFR jump, then flushes that page right after the
        // packet, so every keyframe carries its own timestamped granule and
        // stays seekable.
        let (flush, timestamp, previous) = match &state.codec {
            OggCodec::Theora(theora) => {
                let timestamp = state.granule_timestamp(granule);
                (
                    state.is_key_granule() || timestamp > theora.last_timestamp + 1,
                    timestamp,
                    theora.last_timestamp,
                )
            }
            _ => (false, 0, 0),
        };
        if flush && !state.page.is_empty() {
            state.page.flush(io, false)?;
            state.page_start = Some(previous);
        }
        Self::add_packet(io, state, data, granule)?;
        if let OggCodec::Theora(theora) = &mut state.codec {
            theora.last_timestamp = timestamp;
            theora.pending_flush = flush;
        }
        if !flush && state.page_span_exceeded() && !state.page.is_empty() {
            state.page.flush(io, false)?;
            state.page_start = Some(state.granule_timestamp(state.granule));
        }
        trace!(
            stream_index = idx,
            size = data.len(),
            granule,
            "Ogg packet written"
        );
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !self.header_written || self.finished {
            return Ok(());
        }
        for state in &mut self.streams {
            // The last page granule is the end of the stream. When the stream
            // duration is known, cap it at `duration + pre-skip`: FFmpeg's
            // oggenc writes exactly that (measured: a 2 s audio-mode Opus file
            // ends with granule 96312 = 96000 + 312), so the padding packet
            // emitted to flush the encoder lookahead is end-trimmed instead of
            // extending the duration by one frame.
            if matches!(state.codec, OggCodec::Opus)
                && let Some(duration) = state.stream_duration
            {
                let end = rescale_q(
                    duration,
                    state.time_base,
                    Rational::new(1, state.granule_rate as i32),
                )
                .saturating_add(state.pre_skip);
                if end >= 0 && (end as u64) < state.granule {
                    state.granule = end as u64;
                }
            }
            // The granule of the last completed packet may have been capped
            // above; the page must carry the final value.
            state.page.set_granule(state.granule);
            state.page.flush(io, true)?;
        }
        self.finished = true;
        io.flush()
    }

    fn set_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
        self.chapters = chapters.to_vec();
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "serial" => {
                self.serial_override =
                    Some(value.parse::<u32>().map_err(|_| Error::InvalidArgument)?);
                Ok(())
            }
            _ => {
                warn!(key, "unknown Ogg muxer option");
                Ok(())
            }
        }
    }
}

/// Append `CHAPTERxxx` entries to a Vorbis-comment packet, mirroring the
/// chapter loop of FFmpeg's `ff_vorbis_comment_write()`
/// (libavformat/vorbis/comment/writer.c).
///
/// `packet` is the complete comment packet and `prefix_len` its codec magic
/// (`\x03vorbis` or `OpusTags`). Existing `CHAPTERxxx` entries are dropped
/// first: the demuxer copies the original comment packet into the extradata,
/// so keeping them would duplicate every chapter on a demux/mux round trip.
fn with_chapter_comments(
    packet: &[u8],
    prefix_len: usize,
    chapters: &[Chapter],
) -> Result<Vec<u8>> {
    let magic = packet.get(..prefix_len).ok_or(Error::InvalidData)?;
    let payload = &packet[prefix_len..];
    if payload.len() < 4 {
        return Err(Error::InvalidData);
    }
    let vendor_len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let mut pos = 4usize;
    if pos + vendor_len + 4 > payload.len() {
        return Err(Error::InvalidData);
    }
    let vendor = &payload[pos..pos + vendor_len];
    pos += vendor_len;
    let count = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;

    let mut entries: Vec<&[u8]> = Vec::new();
    for _ in 0..count {
        if pos + 4 > payload.len() {
            return Err(Error::InvalidData);
        }
        let len = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > payload.len() {
            return Err(Error::InvalidData);
        }
        let entry = &payload[pos..pos + len];
        pos += len;
        if !is_chapter_comment(entry) {
            entries.push(entry);
        }
    }
    // Preserve whatever follows the comment list (the Vorbis framing bit).
    let trailing = &payload[pos..];

    // FFmpeg's writer caps the chapter list at 1000 entries.
    let mut chapter_entries: Vec<Vec<u8>> = Vec::new();
    for (i, chapter) in chapters.iter().take(1000).enumerate() {
        let time = format_chapter_time(chapter);
        chapter_entries.push(format!("CHAPTER{i:03}={time}").into_bytes());
        for (key, value) in chapter.metadata.iter() {
            let key = if key == "title" { "NAME" } else { key };
            chapter_entries.push(format!("CHAPTER{i:03}{key}={value}").into_bytes());
        }
    }

    let mut out = Vec::with_capacity(packet.len() + 64);
    out.extend_from_slice(magic);
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor);
    let total = entries.len() + chapter_entries.len();
    out.extend_from_slice(&(total as u32).to_le_bytes());
    for entry in entries
        .iter()
        .copied()
        .chain(chapter_entries.iter().map(Vec::as_slice))
    {
        out.extend_from_slice(&(entry.len() as u32).to_le_bytes());
        out.extend_from_slice(entry);
    }
    out.extend_from_slice(trailing);
    Ok(out)
}

/// `CHAPTER%03d=%02d:%02d:%02d.%03d` for a chapter start, exactly like
/// FFmpeg's writer: the seconds are rounded while the milliseconds are
/// rescaled and taken modulo 1000 independently, so the two can disagree at a
/// second boundary.
fn format_chapter_time(chapter: &Chapter) -> String {
    let seconds = rescale_q(chapter.start, chapter.time_base, Rational::new(1, 1));
    let h = seconds / 3600;
    let m = (seconds / 60) % 60;
    let ms = rescale_q(chapter.start, chapter.time_base, Rational::new(1, 1000)) % 1000;
    let s = seconds % 60;
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

/// True when the comment is one `ogm_chapter()` would consume: a
/// `CHAPTERxxx` key with at least three digits after the prefix.
fn is_chapter_comment(entry: &[u8]) -> bool {
    let Some(eq) = entry.iter().position(|&b| b == b'=') else {
        return false;
    };
    let key = &entry[..eq];
    if key.len() < 9 || !key[..7].eq_ignore_ascii_case(b"CHAPTER") {
        return false;
    }
    match std::str::from_utf8(&key[7..]) {
        Ok(tail) => crate::mapping::scanf_int(tail, 3).is_some(),
        Err(_) => false,
    }
}
/// Split Xiph-laced Vorbis extradata into its three header packets and
/// validate their leading bytes (FFmpeg's `ff_split_xiph_headers()` /
/// `vorbis_header()` check).
pub(crate) fn vorbis_headers(extradata: &[u8]) -> Result<Vec<Vec<u8>>> {
    let parts = split_xiph_headers(extradata, 30)?;
    let expected: [(u8, &[u8]); 3] = [(1, b"vorbis"), (3, b"vorbis"), (5, b"vorbis")];
    for (part, (packet_type, magic)) in parts.iter().zip(expected.iter()) {
        if part.1 == 0 || part.0.first() != Some(packet_type) || !part.0[1..].starts_with(magic) {
            return Err(Error::InvalidData);
        }
    }
    if parts[0].1 != 30 {
        return Err(Error::InvalidData);
    }
    Ok(parts.iter().map(|p| p.0.to_vec()).collect())
}

/// The muxer-relevant fields of Theora extradata: the three header packets
/// plus the identification header values the granule packing needs.
pub(crate) struct TheoraHeaders {
    pub(crate) packets: Vec<Vec<u8>>,
    /// Width of the granule's "frames since the last keyframe" field.
    pub(crate) kfgshift: u32,
    /// Version sub-byte of the identification header.
    pub(crate) vrev: u8,
    /// Frame-rate time base when the identification header declares one.
    pub(crate) time_base: Option<Rational>,
}

/// Split Xiph-laced Theora extradata into its three header packets.
///
/// The identification header is 42 bytes, the length FFmpeg's oggenc passes to
/// `avpriv_split_xiph_headers()`. The packets are kept verbatim so a demux and
/// remux round trip preserves them byte for byte; chapters are appended to the
/// comment packet when requested.
pub(crate) fn theora_headers(extradata: &[u8], chapters: &[Chapter]) -> Result<TheoraHeaders> {
    let parts = split_xiph_headers(extradata, 42)?;
    let expected: [(u8, &[u8]); 3] = [(0x80, b"theora"), (0x81, b"theora"), (0x82, b"theora")];
    for (part, (packet_type, magic)) in parts.iter().zip(expected.iter()) {
        if part.1 == 0 || part.0.first() != Some(packet_type) || !part.0[1..].starts_with(magic) {
            return Err(Error::InvalidData);
        }
    }
    let id = parts[0].0;
    if id.len() < 42 {
        return Err(Error::InvalidData);
    }
    // The identification header stores the granule shift in the low bits of
    // bytes 40-41 and the frame rate (as a time base denominator/numerator) at
    // offsets 22 and 26; FFmpeg's oggenc reads the same fields.
    let kfgshift = (u32::from(id[40] & 3) << 3) | u32::from(id[41] >> 5);
    let vrev = id[9];
    let den = u32::from_be_bytes([id[22], id[23], id[24], id[25]]);
    let num = u32::from_be_bytes([id[26], id[27], id[28], id[29]]);
    let time_base = if num > 0 && den > 0 {
        Some(Rational::new(num as i32, den as i32))
    } else {
        None
    };
    let mut packets: Vec<Vec<u8>> = parts.iter().map(|p| p.0.to_vec()).collect();
    if !chapters.is_empty() {
        packets[1] = with_chapter_comments(&packets[1], 7, chapters)?;
    }
    Ok(TheoraHeaders {
        packets,
        kfgshift,
        vrev,
        time_base,
    })
}

/// Build the two Opus header packets.
///
/// `extradata` is `OpusHead` (as produced by the Ogg demuxer) optionally
/// followed by `OpusTags`. When it is missing, a minimal mono/stereo head and
/// an empty comment header are synthesized from the stream parameters.
pub(crate) fn opus_headers(
    extradata: &[u8],
    sample_rate: u32,
    channels: u8,
) -> Result<Vec<Vec<u8>>> {
    let head: Vec<u8> = if extradata.starts_with(b"OpusHead") {
        let family = *extradata.get(18).ok_or(Error::InvalidData)?;
        let head_len = if family == 0 {
            19usize
        } else {
            let streams = *extradata.get(19).ok_or(Error::InvalidData)? as usize;
            let coupled = *extradata.get(20).ok_or(Error::InvalidData)? as usize;
            21usize.saturating_add(streams).saturating_add(coupled)
        };
        if extradata.len() < head_len || extradata[8] & 0xf0 != 0 {
            return Err(Error::InvalidData);
        }
        extradata[..head_len].to_vec()
    } else if extradata.is_empty() {
        let mut h = Vec::with_capacity(19);
        h.extend_from_slice(b"OpusHead");
        h.push(1); // version
        h.push(channels.max(1));
        h.extend_from_slice(&0u16.to_le_bytes()); // pre-skip
        let input_rate = if sample_rate > 0 { sample_rate } else { 48_000 };
        h.extend_from_slice(&input_rate.to_le_bytes());
        h.extend_from_slice(&0i16.to_le_bytes()); // gain
        h.push(0); // mapping family
        h
    } else {
        return Err(Error::InvalidData);
    };

    let comments =
        if extradata.len() > head.len() && extradata[head.len()..].starts_with(b"OpusTags") {
            extradata[head.len()..].to_vec()
        } else {
            let mut tags = Vec::new();
            tags.extend_from_slice(b"OpusTags");
            let vendor = b"oxmpeg";
            tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
            tags.extend_from_slice(vendor);
            tags.extend_from_slice(&0u32.to_le_bytes());
            tags
        };

    Ok(vec![head, comments])
}

/// Size of the Ogg Speex identification header (`SpeexHeader`).
const SPEEX_HEADER_SIZE: usize = 80;

/// Build the two Ogg Speex header packets: the 80-byte identification header
/// and a Vorbis-comment metadata packet.
///
/// Mirrors `ogg_build_speex_headers()` in FFmpeg's oggenc.c. `extradata` is the
/// `SpeexHeader` (as the Ogg Speex demuxer stores it); when missing, one is
/// synthesized from the stream parameters. The `extra_headers` field is forced
/// to zero because this muxer writes no extra headers. Returns the packets,
/// the granule clock (the Speex sample rate) and the samples per packet.
pub(crate) fn speex_headers(
    extradata: &[u8],
    sample_rate: u32,
    channels: u8,
    bit_rate: i64,
    metadata: &Metadata,
) -> Result<(Vec<Vec<u8>>, u32, i64)> {
    let mut head: Vec<u8> =
        if extradata.len() >= SPEEX_HEADER_SIZE && extradata.starts_with(b"Speex   ") {
            extradata[..SPEEX_HEADER_SIZE].to_vec()
        } else if extradata.is_empty() {
            let rate = if sample_rate > 0 { sample_rate } else { 8000 };
            let mode = match rate {
                8000 => 0u32,
                16000 => 1,
                _ => 2,
            };
            let frame_size = 160u32 << mode;
            let mut h = Vec::with_capacity(SPEEX_HEADER_SIZE);
            h.extend_from_slice(b"Speex   ");
            let mut version = [0u8; 20];
            version[..5].copy_from_slice(b"1.2.1");
            h.extend_from_slice(&version);
            for v in [
                1i32,
                SPEEX_HEADER_SIZE as i32,
                rate as i32,
                mode as i32,
                4, // bitstream version
                i32::from(channels.max(1)),
                bit_rate.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                frame_size as i32,
                0, // vbr
                1, // frames per packet
                0, // extra headers
                0,
                0,
            ] {
                h.extend_from_slice(&v.to_le_bytes());
            }
            h
        } else {
            return Err(Error::InvalidData);
        };

    let rd32 = |buf: &[u8], off: usize| -> i32 {
        i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };
    let rate = rd32(&head, 36);
    let rate = if rate > 0 {
        rate as u32
    } else if sample_rate > 0 {
        sample_rate
    } else {
        8000
    };
    let frame_size = rd32(&head, 56).max(0) as i64;
    let frames_per_packet = rd32(&head, 64).max(0) as i64;
    let packet_size = frame_size.saturating_mul(frames_per_packet);
    // FFmpeg: AV_WL32(&header[0][68], 0);  // set extra_headers to 0
    head[68..72].copy_from_slice(&0u32.to_le_bytes());

    let mut tags = Vec::new();
    if extradata.len() > SPEEX_HEADER_SIZE {
        // Extradata that already carries the comment packet (head + tags).
        tags.extend_from_slice(&extradata[SPEEX_HEADER_SIZE..]);
    } else {
        let vendor = b"oxmpeg";
        tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
        tags.extend_from_slice(vendor);
        let entries: Vec<(&str, &str)> = metadata.iter().collect();
        tags.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (key, value) in entries {
            let entry = format!("{key}={value}");
            tags.extend_from_slice(&(entry.len() as u32).to_le_bytes());
            tags.extend_from_slice(entry.as_bytes());
        }
    }

    Ok((vec![head, tags], rate, packet_size))
}

/// Build the Ogg FLAC header packets (RFC 5334 mapping).
///
/// `extradata` is the 34-byte STREAMINFO the FLAC demuxer exposes, optionally
/// wrapped in a `fLaC` metadata chain (the raw FLAC muxer accepts both). The
/// first packet is the mapping header: magic, mapping versions, the number of
/// following header packets, the `fLaC` marker and the STREAMINFO block. The
/// second is a VORBIS_COMMENT block carrying the stream tags and chapters.
/// Returns the packets and the granule rate (the STREAMINFO sample rate).
pub(crate) fn flac_headers(
    extradata: &[u8],
    metadata: &Metadata,
    chapters: &[Chapter],
) -> Result<(Vec<Vec<u8>>, u32)> {
    let mut streaminfo: Option<&[u8]> = None;
    let mut comment: Option<&[u8]> = None;
    // Where the FLAC metadata chain starts: after `fLaC` in native FLAC
    // extradata, or after the mapping preamble in an Ogg FLAC header.
    let chain_at = if extradata.starts_with(b"\x7fFLAC") {
        if extradata.get(5) != Some(&1) || extradata.get(9..13) != Some(b"fLaC") {
            return Err(Error::InvalidData);
        }
        Some(13usize)
    } else if extradata.starts_with(b"fLaC") {
        Some(4usize)
    } else {
        None
    };
    if let Some(mut pos) = chain_at {
        loop {
            // A chain copied without its last block (e.g. only the
            // STREAMINFO of a mapping header) ends at the extradata end.
            if pos == extradata.len() {
                break;
            }
            let header = extradata.get(pos..pos + 4).ok_or(Error::InvalidData)?;
            let last = header[0] & 0x80 != 0;
            let kind = header[0] & 0x7f;
            let len = u32::from_be_bytes([0, header[1], header[2], header[3]]) as usize;
            let body = extradata
                .get(pos + 4..pos + 4 + len)
                .ok_or(Error::InvalidData)?;
            match kind {
                0 => streaminfo = Some(body),
                4 => comment = Some(body),
                _ => {}
            }
            pos += 4 + len;
            if last {
                break;
            }
        }
    } else if extradata.len() >= 34 {
        streaminfo = Some(&extradata[..34]);
    }
    let streaminfo = streaminfo.ok_or(Error::InvalidData)?;
    if streaminfo.len() != 34 {
        return Err(Error::InvalidData);
    }
    let samplerate = ((u32::from(streaminfo[10])) << 12)
        | ((u32::from(streaminfo[11])) << 4)
        | (u32::from(streaminfo[12]) >> 4);
    if samplerate == 0 {
        return Err(Error::InvalidData);
    }

    // Reuse the extradata Vorbis comment when there is one; otherwise
    // synthesize it from the stream tags.
    let payload = match comment {
        Some(comment) => comment.to_vec(),
        None => {
            let vendor = b"oxmpeg";
            let entries: Vec<String> = metadata
                .iter()
                .map(|(key, value)| format!("{key}={value}"))
                .collect();
            let mut p = Vec::new();
            p.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
            p.extend_from_slice(vendor);
            p.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for entry in &entries {
                p.extend_from_slice(&(entry.len() as u32).to_le_bytes());
                p.extend_from_slice(entry.as_bytes());
            }
            p
        }
    };
    let payload = with_chapter_comments(&payload, 0, chapters)?;

    let mut head = Vec::with_capacity(51);
    head.extend_from_slice(b"\x7fFLAC");
    head.push(1); // mapping major version
    head.push(0); // mapping minor version
    head.extend_from_slice(&1u16.to_be_bytes()); // one header packet follows
    head.extend_from_slice(b"fLaC");
    head.extend_from_slice(&[0x00, 0x00, 0x00, 34]); // STREAMINFO, not last
    head.extend_from_slice(streaminfo);

    let mut tags = Vec::with_capacity(4 + payload.len());
    tags.push(0x84); // last metadata block, VORBIS_COMMENT
    tags.extend_from_slice(&(payload.len() as u32).to_be_bytes()[1..]);
    tags.extend_from_slice(&payload);

    Ok((vec![head, tags], samplerate))
}

/// Muxer factory registration, following the other format crates.
pub(crate) struct OggMuxerFactory;

impl MuxerFactory for OggMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "ogg",
            long_name: "Ogg",
            extensions: "ogg",
            mime_types: "application/ogg",
            flags: OutputFormatFlags::GLOBALHEADER,
            audio_codec: CodecId::Vorbis,
            video_codec: CodecId::Theora,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(OggMuxer::new()))
    }
}

/// `spx`: the Ogg Speex muxer alias (`ff_spx_muxer` in FFmpeg's oggenc.c).
pub(crate) struct OggSpeexMuxerFactory;

impl MuxerFactory for OggSpeexMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "spx",
            long_name: "Ogg Speex",
            extensions: "spx",
            mime_types: "audio/ogg",
            flags: OutputFormatFlags::GLOBALHEADER,
            audio_codec: CodecId::Speex,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(OggMuxer::new()))
    }
}
