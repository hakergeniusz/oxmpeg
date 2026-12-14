// MP4 muxer implementation.
//
// Two-pass approach: mdat is written first (incrementally), moov is written at
// the end with all sample tables. Requires a seekable output.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_format::demuxer::{Chapter, Stream};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::Muxer;

use crate::atoms::{self, FragSample};

/// Per-track state accumulated during muxing.
pub struct TrackState {
    pub stream_index: usize,
    pub codec_id: CodecId,
    pub media_type: MediaType,
    pub timescale: u32,

    // Video
    pub width: u32,
    pub height: u32,

    // Audio
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub bit_rate: i64,

    pub extradata: Vec<u8>,

    // Sample table data (accumulated during write_packet)
    pub sample_count: u32,
    pub sample_sizes: Vec<u32>,
    pub sample_durations: Vec<u32>,
    pub chunk_offsets: Vec<u64>,
    pub sync_samples: Vec<u32>,
    pub cts_offsets: Vec<i32>,
    pub has_cts: bool,

    pub duration_ts: u64,

    /// Samples trimmed from the start of the track by the edit list
    /// (encoder priming), accumulated from packet trims.
    pub edit_trim_start: u64,
    /// Samples trimmed from the end of the track by the edit list
    /// (encoder padding), accumulated from packet trims.
    pub edit_trim_end: u64,
    // Fragmented output (only used when fragmentation is enabled).
    /// Samples buffered for the fragment currently being built.
    pub frag_samples: Vec<FragSample>,
    /// DTS of the first sample of the track; the `tfdt` base.
    pub start_dts: Option<i64>,
}

impl TrackState {
    /// Media duration left after the edit-list trims.
    pub fn presentation_duration_ts(&self) -> u64 {
        self.duration_ts
            .saturating_sub(self.edit_trim_start)
            .saturating_sub(self.edit_trim_end)
    }

    /// Whether the track needs an edit list for priming/padding trims.
    pub fn has_edit_list(&self) -> bool {
        self.edit_trim_start > 0 || self.edit_trim_end > 0
    }
}

/// Fragmentation knobs, the subset of FFmpeg's `movflags` that changes the
/// file layout. Enabling fragmentation switches the muxer to the streaming
/// layout of `movflags +frag_keyframe+empty_moov`: `ftyp` + `moov` with
/// `mvex` first, then one `moof`+`mdat` per fragment, so no box size ever has
/// to be patched and the output can go to a non-seekable pipe.
#[derive(Clone, Copy, Default)]
pub struct FragmentOptions {
    /// Start a new fragment at every video keyframe.
    pub frag_keyframe: bool,
    /// Start a new fragment at every packet.
    pub frag_every_frame: bool,
    /// Start a new fragment once the pending data reaches this many bytes
    /// (0 = no size limit).
    pub frag_size: u32,
    /// Signal `default-base-is-moof` in tfhd instead of an absolute
    /// `base_data_offset` (`-movflags +default_base_moof`).
    pub default_base_moof: bool,
}

/// Options for controlling MP4 muxer behavior.
#[derive(Default)]
pub struct Mp4MuxerOptions {
    /// Place moov before mdat for progressive playback (equivalent to `-movflags +faststart`).
    pub faststart: bool,
    /// Write fragmented MP4 (`None` = regular two-pass MP4).
    pub fragment: Option<FragmentOptions>,
}

/// MP4 muxer state.
pub struct Mp4Muxer {
    tracks: Vec<TrackState>,
    /// File offset where the mdat box starts (at the size field).
    mdat_pos: u64,
    /// File offset of the 64-bit largesize field in the mdat header.
    mdat_largesize_pos: u64,
    /// Movie-level timescale (typically 1000).
    movie_timescale: u32,
    /// Enable moov-before-mdat relocation.
    faststart: bool,
    /// Chapters to write into moov/udta/chpl.
    chapters: Vec<Chapter>,
    /// Fragmented output options (`None` = regular two-pass MP4).
    fragment: Option<FragmentOptions>,
    /// Sequence number of the next `moof` (mfhd).
    frag_sequence: u32,
}

impl Default for Mp4Muxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp4Muxer {
    pub fn new() -> Self {
        Self {
            tracks: Vec::new(),
            mdat_pos: 0,
            mdat_largesize_pos: 0,
            movie_timescale: 1000,
            faststart: false,
            chapters: Vec::new(),
            fragment: None,
            // FFmpeg's mov->fragments is zero-initialized and written as-is.
            frag_sequence: 0,
        }
    }

    pub fn with_options(options: Mp4MuxerOptions) -> Self {
        Self {
            tracks: Vec::new(),
            mdat_pos: 0,
            mdat_largesize_pos: 0,
            movie_timescale: 1000,
            faststart: options.faststart,
            chapters: Vec::new(),
            fragment: options.fragment,
            frag_sequence: 0,
        }
    }

    fn find_track(&self, stream_index: usize) -> Option<usize> {
        self.tracks
            .iter()
            .position(|t| t.stream_index == stream_index)
    }
}

impl Muxer for Mp4Muxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }

        // Two-pass muxing requires seek to patch mdat size; fragmented
        // output is fully sequential and works on a pipe.
        if self.fragment.is_none() && !io.is_seekable() {
            return Err(Error::Other("MP4 muxer requires seekable output".into()));
        }

        // Validate codecs and initialize track state
        let has_video = streams
            .iter()
            .any(|s| s.codec_params.media_type == MediaType::Video);
        let has_audio = streams
            .iter()
            .any(|s| s.codec_params.media_type == MediaType::Audio);

        for stream in streams {
            let params = &stream.codec_params;

            if !is_supported_codec(params.codec_id) {
                return Err(Error::PatchwelcomeNotImplemented);
            }

            let timescale = compute_timescale(params);

            self.tracks.push(TrackState {
                stream_index: stream.index,
                codec_id: params.codec_id,
                media_type: params.media_type,
                timescale,
                width: params.width,
                height: params.height,
                sample_rate: params.sample_rate,
                channels: params.channel_layout.nb_channels as u16,
                bits_per_sample: params.bits_per_coded_sample as u16,
                bit_rate: params.bit_rate,
                extradata: params.extradata.clone(),
                sample_count: 0,
                sample_sizes: Vec::new(),
                sample_durations: Vec::new(),
                chunk_offsets: Vec::new(),
                sync_samples: Vec::new(),
                cts_offsets: Vec::new(),
                has_cts: false,
                duration_ts: 0,
                edit_trim_start: 0,
                edit_trim_end: 0,
                frag_samples: Vec::new(),
                start_dts: None,
            });
        }

        // Validate extradata requirements
        for track in &self.tracks {
            match track.codec_id {
                CodecId::H264 => {
                    if track.extradata.is_empty() {
                        return Err(Error::InvalidArgument);
                    }
                    if track.extradata[0] != 0x01 {
                        return Err(Error::InvalidData);
                    }
                }
                CodecId::Av1 if track.extradata.is_empty() => {
                    return Err(Error::InvalidArgument);
                }
                CodecId::Hevc if track.extradata.is_empty() => {
                    return Err(Error::InvalidArgument);
                }
                CodecId::Aac if track.extradata.is_empty() => {
                    return Err(Error::InvalidArgument);
                }
                _ => {}
            }
        }

        // Write ftyp
        let ftyp = atoms::write_ftyp(has_video, has_audio);
        io.write_bytes(&ftyp)?;

        if self.fragment.is_some() {
            // Streaming layout: ftyp + moov (with mvex) now, moof+mdat per
            // fragment later. faststart does not apply (movenc.c ignores it
            // for fragmented output too).
            let moov =
                atoms::write_moov_fragmented(&self.tracks, self.movie_timescale, &self.chapters);
            io.write_bytes(&moov)?;
            io.flush()?;
            return Ok(());
        }

        // Write extended mdat header (16 bytes: size=1 + "mdat" + largesize placeholder)
        self.mdat_pos = io.tell()?;
        io.write_u32be(1)?; // size = 1 means "use largesize"
        io.write_bytes(b"mdat")?;
        self.mdat_largesize_pos = io.tell()?;
        io.write_bytes(&0u64.to_be_bytes())?; // largesize placeholder

        io.flush()?;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let track_idx = self
            .find_track(packet.stream_index)
            .ok_or(Error::StreamNotFound)?;

        if self.fragment.is_some() {
            return self.write_packet_fragmented(io, packet, track_idx);
        }

        let offset = io.tell()?;
        let data = packet.data.data();
        io.write_bytes(data)?;

        let track = &mut self.tracks[track_idx];
        track.sample_count += 1;
        track.sample_sizes.push(data.len() as u32);
        track.chunk_offsets.push(offset);

        // Duration: use packet.duration if available, otherwise default to 1
        let duration = if packet.duration > 0 {
            packet.duration as u32
        } else {
            1
        };
        track.sample_durations.push(duration);
        track.duration_ts += duration as u64;

        // Sync samples (keyframes) — 1-indexed
        if packet.flags.contains(PacketFlags::KEY) {
            track.sync_samples.push(track.sample_count);
        }

        // CTS offset (pts - dts)
        let cts_offset = if packet.pts != i64::MIN && packet.dts != i64::MIN {
            (packet.pts - packet.dts) as i32
        } else {
            0
        };
        track.cts_offsets.push(cts_offset);
        if cts_offset != 0 {
            track.has_cts = true;
        }

        // Encoder priming/padding trims become the track's edit list. They
        // are counted in decoded samples, which equal media time units for
        // audio (the track timescale is the sample rate).
        if track.media_type == MediaType::Audio {
            track.edit_trim_start += u64::from(packet.trim_start);
            track.edit_trim_end += u64::from(packet.trim_end);
        }

        Ok(())
    }

    fn set_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
        self.chapters = chapters.to_vec();
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.fragment.is_some() {
            // Flush the last fragment; no mdat size or moov patching here.
            self.flush_fragment(io)?;
            io.flush()?;
            return Ok(());
        }

        io.flush()?;

        let mdat_end = io.tell()?;
        let mdat_size = mdat_end - self.mdat_pos;

        // Patch 64-bit largesize in the extended mdat header
        io.seek(self.mdat_largesize_pos)?;
        io.write_bytes(&mdat_size.to_be_bytes())?;
        io.flush()?;

        if self.faststart {
            // Build moov with adjusted chunk offsets (shifted forward by moov size)
            let moov = self.build_faststart_moov()?;
            let moov_size = moov.len() as u64;

            // Shift mdat data forward by moov_size using backwards chunk copy
            shift_data_forward(io, self.mdat_pos, mdat_size, moov_size)?;

            // Write moov into the gap before mdat
            io.seek(self.mdat_pos)?;
            io.write_bytes(&moov)?;
            io.flush()?;
        } else {
            // Standard layout: moov at end
            io.seek(mdat_end)?;
            let moov = atoms::write_moov(&self.tracks, self.movie_timescale, &self.chapters);
            io.write_bytes(&moov)?;
            io.flush()?;
        }

        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "movflags" => {
                for flag in value.split('+').filter(|flag| !flag.is_empty()) {
                    match flag {
                        "faststart" => self.faststart = true,
                        "frag_keyframe" => self.frag_options().frag_keyframe = true,
                        "frag_every_frame" => self.frag_options().frag_every_frame = true,
                        "default_base_moof" => self.frag_options().default_base_moof = true,
                        // empty_moov is implied by our fragmented layout (the
                        // moov is always written before any sample) and the
                        // remaining FFmpeg flags do not change our box layout.
                        _ => {}
                    }
                }
                Ok(())
            }
            "frag_size" => {
                self.frag_options().frag_size =
                    value.parse().map_err(|_| Error::InvalidArgument)?;
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

impl Mp4Muxer {
    /// Fragmentation options, creating them on first use (enabling
    /// fragmentation).
    fn frag_options(&mut self) -> &mut FragmentOptions {
        self.fragment.get_or_insert_with(FragmentOptions::default)
    }

    /// Fragment path of [`Muxer::write_packet`]: buffer the sample and cut a
    /// fragment at keyframes, exactly like the flush conditions in FFmpeg's
    /// `mov_write_single_packet()`.
    fn write_packet_fragmented(
        &mut self,
        io: &mut BufferedIo,
        packet: &Packet,
        track_idx: usize,
    ) -> Result<()> {
        let options = self.fragment.unwrap_or_default();
        // FFmpeg defaults to frag_keyframe when fragmenting without a trigger.
        let frag_keyframe =
            options.frag_keyframe || (!options.frag_every_frame && options.frag_size == 0);
        let pending_bytes: u64 = self
            .tracks
            .iter()
            .flat_map(|t| t.frag_samples.iter())
            .map(|s| s.data.len() as u64)
            .sum();
        let data_len = packet.data.data().len() as u64;
        let is_key = packet.flags.contains(PacketFlags::KEY);
        let is_video = self.tracks[track_idx].media_type == MediaType::Video;
        let track_pending = !self.tracks[track_idx].frag_samples.is_empty();
        let cut = (frag_keyframe && is_video && track_pending && is_key)
            || options.frag_every_frame
            || (options.frag_size > 0 && pending_bytes + data_len >= options.frag_size as u64);
        if cut {
            self.flush_fragment(io)?;
        }

        let dts = if packet.dts != i64::MIN {
            packet.dts
        } else if packet.pts != i64::MIN {
            packet.pts
        } else {
            0
        };
        let duration = if packet.duration > 0 {
            packet.duration as u32
        } else {
            1
        };
        let cts = if packet.pts != i64::MIN && packet.dts != i64::MIN {
            (packet.pts - packet.dts) as i32
        } else {
            0
        };

        let track = &mut self.tracks[track_idx];
        track.start_dts.get_or_insert(dts);
        track.frag_samples.push(FragSample {
            data: packet.data.data().to_vec(),
            dts,
            duration,
            cts,
            is_key,
        });
        track.duration_ts += duration as u64;
        Ok(())
    }

    /// Write the buffered samples as one `moof`+`mdat` pair and reset the
    /// buffers (`mov_flush_fragment()` in movenc.c).
    fn flush_fragment(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.tracks.iter().all(|t| t.frag_samples.is_empty()) {
            return Ok(());
        }
        let options = self.fragment.unwrap_or_default();
        let moof_start = io.tell()?;

        // First pass: measure the moof with a zero data offset. Every field is
        // fixed-width, so the second pass with the real offsets is the same
        // size (mov_write_moof_tag() also builds the box twice).
        let probe = atoms::write_moof(
            self.frag_sequence,
            &self.tracks,
            moof_start,
            options.default_base_moof,
            0,
        );
        let moof_size = probe.len() as u64;
        let moof = atoms::write_moof(
            self.frag_sequence,
            &self.tracks,
            moof_start,
            options.default_base_moof,
            moof_size,
        );
        debug_assert_eq!(moof.len() as u64, moof_size);

        let payload_size: u64 = self
            .tracks
            .iter()
            .flat_map(|t| t.frag_samples.iter())
            .map(|s| s.data.len() as u64)
            .sum();
        let mdat_size = u32::try_from(payload_size + 8)
            .map_err(|_| Error::Other("fragment mdat too large".into()))?;

        io.write_bytes(&moof)?;
        io.write_u32be(mdat_size)?;
        io.write_bytes(b"mdat")?;
        for track in &mut self.tracks {
            for sample in track.frag_samples.drain(..) {
                io.write_bytes(&sample.data)?;
            }
        }
        self.frag_sequence += 1;
        io.flush()?;
        Ok(())
    }

    /// Build moov with chunk offsets adjusted for faststart relocation.
    ///
    /// Handles stco→co64 size convergence: adding offset bytes may push offsets
    /// past u32::MAX, upgrading stco to co64 and changing moov size. Converges
    /// in at most 2 iterations since co64 is the maximum size.
    fn build_faststart_moov(&mut self) -> Result<Vec<u8>> {
        // Save original chunk offsets
        let original_offsets: Vec<Vec<u64>> = self
            .tracks
            .iter()
            .map(|t| t.chunk_offsets.clone())
            .collect();

        // Iteration 1: trial build to get moov size
        let trial_moov = atoms::write_moov(&self.tracks, self.movie_timescale, &self.chapters);
        let mut moov_size = trial_moov.len() as u64;

        for max_iter in 0..2 {
            // Adjust all chunk offsets by +moov_size
            for (track, orig) in self.tracks.iter_mut().zip(original_offsets.iter()) {
                track.chunk_offsets = orig.iter().map(|&o| o + moov_size).collect();
            }

            let moov = atoms::write_moov(&self.tracks, self.movie_timescale, &self.chapters);
            let new_size = moov.len() as u64;

            if new_size == moov_size || max_iter == 1 {
                return Ok(moov);
            }

            // Size changed (stco upgraded to co64), retry with new size
            moov_size = new_size;
        }

        unreachable!()
    }
}

/// Copy `len` bytes from position `start` to `start + shift`, working backwards
/// in chunks to avoid overwriting unread data.
fn shift_data_forward(io: &mut BufferedIo, start: u64, len: u64, shift: u64) -> Result<()> {
    if len == 0 || shift == 0 {
        return Ok(());
    }

    const CHUNK_SIZE: u64 = 8 * 1024 * 1024; // 8 MiB
    let mut buf = vec![0u8; CHUNK_SIZE as usize];
    let mut remaining = len;

    while remaining > 0 {
        let chunk = remaining.min(CHUNK_SIZE);
        let read_pos = start + remaining - chunk;

        io.seek(read_pos)?;
        io.read_exact(&mut buf[..chunk as usize])?;

        io.seek(read_pos + shift)?;
        io.write_bytes(&buf[..chunk as usize])?;
        io.flush()?;

        remaining -= chunk;
    }

    Ok(())
}

/// Check if a codec is supported by the MP4 muxer.
fn is_supported_codec(codec_id: CodecId) -> bool {
    matches!(
        codec_id,
        CodecId::H264
            | CodecId::Hevc
            | CodecId::Av1
            | CodecId::Prores
            | CodecId::Aac
            | CodecId::PcmS16be
            | CodecId::PcmS16le
            | CodecId::PcmS24be
            | CodecId::PcmS24le
            | CodecId::PcmS32be
            | CodecId::PcmS32le
            | CodecId::PcmF32be
            | CodecId::PcmF32le
            | CodecId::PcmF64be
            | CodecId::PcmF64le
    )
}

/// Compute media timescale for a track from its codec parameters.
fn compute_timescale(params: &oxmpeg_codec::decoder::CodecParameters) -> u32 {
    match params.media_type {
        MediaType::Audio => {
            if params.sample_rate > 0 {
                params.sample_rate
            } else {
                44100 // fallback
            }
        }
        MediaType::Video => {
            // Use the stream time_base denominator if sensible
            if params.time_base.den > 0 {
                params.time_base.den as u32
            } else {
                90000 // fallback (common for MPEG-TS / H.264)
            }
        }
        _ => 1000,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::rational::Rational;
    use oxmpeg_format::demuxer::Demuxer;
    use oxmpeg_format::io::{BufferedIo, FileIo};

    /// Roundtrip test: create a minimal H.264 MP4, verify it has the expected
    /// box structure (ftyp, mdat, moov).
    #[test]
    fn test_mp4_muxer_basic_structure() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_muxer.mp4";

        // Set up a video stream
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25); // 25 fps
        // Minimal avcC extradata (version 1, profile 66 baseline, level 30)
        params.extradata = vec![
            0x01, 0x42, 0xC0, 0x1E, 0xFF,
            0xE1, // configurationVersion, profile, compat, level, NALU len - 1, numSPS
            0x00, 0x04, // SPS length
            0x67, 0x42, 0xC0, 0x1E, // fake SPS
            0x01, // numPPS
            0x00, 0x02, // PPS length
            0x68, 0xCE, // fake PPS
        ];

        let stream = Stream::new(0, params);

        // Create muxer and write
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer
            .write_header(&mut io, &[stream])
            .expect("write_header");

        // Write 3 packets (keyframe, non-key, non-key)
        for i in 0..3 {
            let data = vec![0u8; 100 + i * 10]; // varying sizes
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&data);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).expect("write_packet");
        }

        muxer.write_trailer(&mut io).expect("write_trailer");
        drop(io);

        // Read back and verify box structure
        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();

        // Parse top-level boxes
        let boxes = parse_top_level_boxes(&data);
        let box_types: Vec<&str> = boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(box_types, vec!["ftyp", "mdat", "moov"]);

        // Verify ftyp contains isom brand
        let (_, ftyp_start, ftyp_size) = &boxes[0];
        let ftyp_data = &data[*ftyp_start..*ftyp_start + *ftyp_size];
        assert_eq!(&ftyp_data[8..12], b"isom"); // major brand

        // Verify mdat size accounts for packet data (100 + 110 + 120 = 330 + 16 extended header)
        let (_, _, mdat_size) = &boxes[1];
        assert_eq!(*mdat_size, 330 + 16);

        // Verify moov has mvhd and trak inside
        let (_, moov_start, moov_size) = &boxes[2];
        let moov_data = &data[*moov_start + 8..*moov_start + *moov_size];
        let inner_boxes = parse_top_level_boxes(moov_data);
        let inner_types: Vec<&str> = inner_boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(inner_types, vec!["mvhd", "trak"]);
    }

    /// Verify ffprobe can read the MP4 we produce.
    #[test]
    fn test_mp4_ffprobe_validates() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_ffprobe.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        // Minimal avcC
        params.extradata = vec![
            0x01, 0x42, 0xC0, 0x1E, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x42, 0xC0, 0x1E, 0x01, 0x00,
            0x02, 0x68, 0xCE,
        ];

        let stream = Stream::new(0, params);
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        for i in 0..5 {
            let data = vec![0u8; 200];
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&data);
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        // Run ffprobe on the output
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                tmp_path,
            ])
            .output();

        std::fs::remove_file(tmp_path).ok();

        match output {
            Ok(result) => {
                let stdout = String::from_utf8_lossy(&result.stdout);
                let stderr = String::from_utf8_lossy(&result.stderr);
                assert!(result.status.success(), "ffprobe failed: {}", stderr);
                // Verify it detected the video stream
                assert!(stdout.contains("\"codec_type\": \"video\""));
                assert!(stdout.contains("\"width\": 320"));
                assert!(stdout.contains("\"height\": 240"));
            }
            Err(_) => {
                // ffprobe not available — skip silently
            }
        }
    }

    /// Non-seekable writer that shares its buffer, so a test can inspect the
    /// bytes a pipe would have received.
    #[derive(Clone)]
    struct SharedPipeWriter(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl oxmpeg_format::io::IoContext for SharedPipeWriter {
        fn read(&mut self, _buf: &mut [u8]) -> oxmpeg_core::error::Result<usize> {
            Ok(0)
        }
        fn write(&mut self, buf: &[u8]) -> oxmpeg_core::error::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn seek(&mut self, _pos: std::io::SeekFrom) -> oxmpeg_core::error::Result<u64> {
            Err(Error::Other("not seekable".into()))
        }
        fn tell(&mut self) -> oxmpeg_core::error::Result<u64> {
            Ok(self.0.lock().unwrap().len() as u64)
        }
        fn size(&mut self) -> oxmpeg_core::error::Result<u64> {
            Ok(self.0.lock().unwrap().len() as u64)
        }
        fn is_seekable(&self) -> bool {
            false
        }
    }

    /// Fragment a short H.264 stream into a non-seekable sink and read it back
    /// with the demuxer: ftyp+moov(mvex) then one moof+mdat per keyframe.
    #[test]
    fn test_fragmented_output_non_seekable_roundtrip() {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            fragment: Some(FragmentOptions {
                frag_keyframe: true,
                ..Default::default()
            }),
            ..Default::default()
        });
        let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut io = BufferedIo::new(Box::new(SharedPipeWriter(sink.clone())));

        muxer.write_header(&mut io, &[stream]).unwrap();

        let payloads: Vec<Vec<u8>> = (0..5).map(|i| vec![0xA0 + i as u8; 100 + i * 7]).collect();
        for (i, payload) in payloads.iter().enumerate() {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(payload);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            // Keyframes at 0 and 3 cut fragments of 3 and 2 samples.
            if i == 0 || i == 3 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = sink.lock().unwrap().clone();

        // Sequential layout: no size patching, one moof+mdat per fragment.
        let boxes = parse_top_level_boxes(&data);
        let types: Vec<&str> = boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(types, vec!["ftyp", "moov", "moof", "mdat", "moof", "mdat"]);
        for name in [
            b"mvex", b"trex", b"mfhd", b"traf", b"tfhd", b"tfdt", b"trun",
        ] {
            assert!(
                data.windows(4).any(|w| w == name),
                "missing box {}",
                String::from_utf8_lossy(name)
            );
        }

        // Demux it back: same packets, same PTS/DTS.
        let path = std::env::temp_dir().join("oxmpeg_test_mp4_frag_roundtrip.mp4");
        std::fs::write(&path, &data).expect("write fragmented mp4");
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(path.to_str().unwrap()).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::H264);
        assert!(header.duration > 0, "fragmented duration must be derived");

        let mut got = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            got.push((pkt.dts, pkt.pts, pkt.data.data().to_vec()));
        }
        assert_eq!(got.len(), payloads.len());
        for (i, (dts, pts, data)) in got.iter().enumerate() {
            assert_eq!(*dts, i as i64);
            assert_eq!(*pts, i as i64);
            assert_eq!(data, &payloads[i]);
        }
        std::fs::remove_file(&path).ok();

        // And ffprobe must accept the pipe bytes.
        let probe_path = std::env::temp_dir().join("oxmpeg_test_mp4_frag_probe.mp4");
        std::fs::write(&probe_path, &data).unwrap();
        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                probe_path.to_str().unwrap(),
            ])
            .output();
        std::fs::remove_file(&probe_path).ok();
        if let Ok(result) = output {
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(stdout.contains("\"codec_type\": \"video\""));
            assert!(stdout.contains("\"width\": 320"));
        }
    }

    /// Non-seekable I/O for testing the seekable guard.
    struct NonSeekableIo(Vec<u8>);

    impl oxmpeg_format::io::IoContext for NonSeekableIo {
        fn read(&mut self, _buf: &mut [u8]) -> oxmpeg_core::error::Result<usize> {
            Ok(0)
        }
        fn write(&mut self, buf: &[u8]) -> oxmpeg_core::error::Result<usize> {
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn seek(&mut self, _pos: std::io::SeekFrom) -> oxmpeg_core::error::Result<u64> {
            Err(Error::Other("not seekable".into()))
        }
        fn tell(&mut self) -> oxmpeg_core::error::Result<u64> {
            Ok(self.0.len() as u64)
        }
        fn size(&mut self) -> oxmpeg_core::error::Result<u64> {
            Ok(self.0.len() as u64)
        }
        fn is_seekable(&self) -> bool {
            false
        }
    }

    /// Minimal avcC extradata for tests.
    fn test_avcc() -> Vec<u8> {
        vec![
            0x01, 0x42, 0xC0, 0x1E, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x42, 0xC0, 0x1E, 0x01, 0x00,
            0x02, 0x68, 0xCE,
        ]
    }

    #[test]
    fn test_reject_non_seekable() {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let mut io = BufferedIo::new(Box::new(NonSeekableIo(Vec::new())));
        let err = muxer.write_header(&mut io, &[stream]).unwrap_err();
        assert!(matches!(err, Error::Other(_)));
    }

    #[test]
    fn test_reject_unsupported_codec() {
        let mut params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        let stream = Stream::new(0, params);

        let tmp_path = "/tmp/oxmpeg_test_reject_codec.mp4";
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let err = muxer.write_header(&mut io, &[stream]).unwrap_err();
        std::fs::remove_file(tmp_path).ok();
        assert_eq!(err, Error::PatchwelcomeNotImplemented);
    }

    #[test]
    fn test_reject_missing_extradata() {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        // No extradata
        let stream = Stream::new(0, params);

        let tmp_path = "/tmp/oxmpeg_test_reject_noextra.mp4";
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let err = muxer.write_header(&mut io, &[stream]).unwrap_err();
        std::fs::remove_file(tmp_path).ok();
        assert_eq!(err, Error::InvalidArgument);
    }

    #[test]
    fn test_reject_invalid_avcc() {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        // Annex B start code instead of avcC (version byte != 0x01)
        params.extradata = vec![0x00, 0x00, 0x00, 0x01, 0x67, 0x42];
        let stream = Stream::new(0, params);

        let tmp_path = "/tmp/oxmpeg_test_reject_annexb.mp4";
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        let err = muxer.write_header(&mut io, &[stream]).unwrap_err();
        std::fs::remove_file(tmp_path).ok();
        assert_eq!(err, Error::InvalidData);
    }

    #[test]
    fn test_96khz_audio() {
        let tmp_path = "/tmp/oxmpeg_test_96khz.m4a";

        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 96000;
        params.channel_layout.nb_channels = 2;
        params.bits_per_coded_sample = 16;
        // Minimal AAC AudioSpecificConfig (2 bytes)
        params.extradata = vec![0x11, 0x90]; // AAC-LC 96kHz stereo
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        // Write a packet
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0u8; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1024;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        // If ffprobe is available, verify it can read the file
        let output = std::process::Command::new("ffprobe")
            .args(["-v", "error", "-show_streams", "-of", "json", tmp_path])
            .output();
        std::fs::remove_file(tmp_path).ok();

        if let Ok(result) = output {
            assert!(
                result.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }

    #[test]
    fn test_audio_only_m4a() {
        let tmp_path = "/tmp/oxmpeg_test_m4a_brand.m4a";

        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 44100;
        params.channel_layout.nb_channels = 2;
        params.bits_per_coded_sample = 16;
        params.extradata = vec![0x12, 0x10]; // AAC-LC 44100 stereo
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0u8; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1024;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        // Verify M4A branding in the raw file
        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();

        let boxes = parse_top_level_boxes(&data);
        let (_, ftyp_start, ftyp_size) = &boxes[0];
        let ftyp_data = &data[*ftyp_start..*ftyp_start + *ftyp_size];
        assert_eq!(&ftyp_data[8..12], b"M4A "); // major brand
    }

    #[test]
    fn test_large_duration() {
        // Simulate a track with duration > u32::MAX to trigger version-1 boxes
        let track = TrackState {
            stream_index: 0,
            codec_id: CodecId::Aac,
            media_type: MediaType::Audio,
            timescale: 1000, // match movie_timescale so rescale is 1:1
            width: 0,
            height: 0,
            sample_rate: 44100,
            channels: 2,
            bits_per_sample: 16,
            bit_rate: 128000,
            extradata: vec![0x12, 0x10],
            sample_count: 1,
            sample_sizes: vec![100],
            sample_durations: vec![1024],
            chunk_offsets: vec![100],
            sync_samples: vec![1],
            cts_offsets: vec![0],
            has_cts: false,
            duration_ts: u32::MAX as u64 + 1000, // exceeds u32
            edit_trim_start: 0,
            edit_trim_end: 0,
            frag_samples: Vec::new(),
            start_dts: None,
        };

        let moov = atoms::write_moov(&[track], 1000, &[]);

        // Parse moov → mvhd, check it uses version 1
        let inner = parse_top_level_boxes(&moov[8..]); // skip moov header
        // mvhd is first inner box
        let (ref mvhd_type, mvhd_start, mvhd_size) = inner[0];
        assert_eq!(mvhd_type, "mvhd");
        // version is the first byte after the box header (8 bytes)
        let mvhd_data = &moov[8 + mvhd_start..8 + mvhd_start + mvhd_size];
        let version = mvhd_data[8]; // offset 8 = after size(4) + type(4)
        assert_eq!(version, 1, "mvhd should use version 1 for large durations");

        // Also check trak → tkhd uses version 1
        let (ref trak_type, trak_start, trak_size) = inner[1];
        assert_eq!(trak_type, "trak");
        let trak_data = &moov[8 + trak_start + 8..8 + trak_start + trak_size];
        let trak_inner = parse_top_level_boxes(trak_data);
        let (ref tkhd_type, tkhd_start, _) = trak_inner[0];
        assert_eq!(tkhd_type, "tkhd");
        let tkhd_version = trak_data[tkhd_start + 8];
        assert_eq!(
            tkhd_version, 1,
            "tkhd should use version 1 for large durations"
        );
    }

    #[test]
    fn test_faststart_box_order() {
        let tmp_path = "/tmp/oxmpeg_test_faststart_order.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            faststart: true,
            ..Default::default()
        });
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        for i in 0..3 {
            let data = vec![0xABu8; 100 + i * 10];
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&data);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();

        // Verify box order: ftyp, moov, mdat
        let boxes = parse_top_level_boxes(&data);
        let box_types: Vec<&str> = boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(box_types, vec!["ftyp", "moov", "mdat"]);

        // Verify mdat size: 100 + 110 + 120 = 330 payload + 16 extended header
        let (_, _, mdat_size) = &boxes[2];
        assert_eq!(*mdat_size, 330 + 16);
    }

    #[test]
    fn test_faststart_ffprobe() {
        let tmp_path = "/tmp/oxmpeg_test_faststart_ffprobe.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            faststart: true,
            ..Default::default()
        });
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        for i in 0..5 {
            let data = vec![0u8; 200];
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&data);
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let output = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                tmp_path,
            ])
            .output();

        std::fs::remove_file(tmp_path).ok();

        if let Ok(result) = output {
            let stdout = String::from_utf8_lossy(&result.stdout);
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(result.status.success(), "ffprobe failed: {}", stderr);
            assert!(stdout.contains("\"codec_type\": \"video\""));
            assert!(stdout.contains("\"width\": 320"));
        }
    }

    #[test]
    fn test_faststart_data_integrity() {
        let tmp_path = "/tmp/oxmpeg_test_faststart_integrity.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            faststart: true,
            ..Default::default()
        });
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        // Write packets with known content patterns
        let expected_payloads: Vec<Vec<u8>> = (0..5)
            .map(|i| vec![(i as u8).wrapping_mul(0x37); 100 + i * 50])
            .collect();
        for (i, payload) in expected_payloads.iter().enumerate() {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(payload);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();

        // Find mdat box and extract payload
        let boxes = parse_top_level_boxes(&data);
        let (ref mdat_type, mdat_start, mdat_size) = boxes[2];
        assert_eq!(mdat_type, "mdat");

        // mdat payload starts after extended header (16 bytes)
        let mdat_payload = &data[mdat_start + 16..mdat_start + mdat_size];

        // Verify all packet payloads are intact and contiguous
        let mut offset = 0;
        for payload in &expected_payloads {
            assert_eq!(
                &mdat_payload[offset..offset + payload.len()],
                payload.as_slice(),
                "packet data corrupted after faststart relocation"
            );
            offset += payload.len();
        }
        assert_eq!(offset, mdat_payload.len());
    }

    #[test]
    fn test_default_no_faststart() {
        let tmp_path = "/tmp/oxmpeg_test_default_no_faststart.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        // Default constructor — no faststart
        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));

        muxer.write_header(&mut io, &[stream]).unwrap();

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0u8; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");
        std::fs::remove_file(tmp_path).ok();

        // Verify standard order: ftyp, mdat, moov
        let boxes = parse_top_level_boxes(&data);
        let box_types: Vec<&str> = boxes.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(box_types, vec!["ftyp", "mdat", "moov"]);
    }

    /// Minimal hvcC record (configurationVersion = 1, Main profile, level 30).
    /// Length satisfies the >= 23-byte hvcC detection threshold.
    fn test_hvcc() -> Vec<u8> {
        let mut v = vec![
            0x01, 0x01, 0x60, 0x00, 0x00, 0x00, // config version, profile
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // constraint flags
            0x1e, // level 30
            0xf0, 0x00, 0xfc, 0xfd, 0xf8, 0xf8, // reserved + chroma/bitdepth
            0x00, 0x00, 0x00, // avgFrameRate + frame rate flags
            0x01, // numOfArrays
        ];
        v.resize(32, 0);
        v
    }

    #[test]
    fn test_hevc_hvc1_roundtrip() {
        let tmp_path = "/tmp/oxmpeg_test_hevc_hvc1.mp4";
        let mut params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_hvcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..3 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[i as u8; 64]);
            pkt.stream_index = 0;
            pkt.pts = i as i64;
            pkt.dts = i as i64;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        assert!(
            data.windows(4).any(|w| w == b"hvc1"),
            "missing hvc1 sample entry"
        );
        assert!(data.windows(4).any(|w| w == b"hvcC"), "missing hvcC box");

        // Demux with oxmpeg's MP4 demuxer and verify codec/width/height.
        {
            let mut demuxer = crate::demuxer::Mp4Demuxer::new();
            let file_io = FileIo::open(tmp_path).unwrap();
            let mut io = BufferedIo::new(Box::new(file_io));
            let header = demuxer.read_header(&mut io).unwrap();
            assert_eq!(header.streams.len(), 1);
            assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Hevc);
            assert_eq!(header.streams[0].codec_params.width, 320);
            assert_eq!(header.streams[0].codec_params.height, 240);
            let mut count = 0;
            while demuxer.read_packet(&mut io).is_ok() {
                count += 1;
            }
            assert_eq!(count, 3);
        }
        std::fs::remove_file(tmp_path).ok();
    }

    #[test]
    fn test_chunking_and_ctts() {
        let tmp_path = "/tmp/oxmpeg_test_chunk_ctts.mp4";
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 160;
        params.height = 120;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        // IBBP pattern: dts monotonic, pts jumps around (B-frames => ctts).
        let pts_dts = [(0, 0), (2, 1), (3, 2), (1, 3), (4, 4)];
        for (pts, dts) in pts_dts {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0xABu8; 48]);
            pkt.stream_index = 0;
            pkt.pts = pts;
            pkt.dts = dts;
            pkt.duration = 1;
            if pts == 0 || pts == 4 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        assert!(data.windows(4).any(|w| w == b"ctts"), "missing ctts box");
        assert!(data.windows(4).any(|w| w == b"stss"), "missing stss box");
        // All five 48-byte samples are contiguous -> one chunk of 5 samples.
        let stsc_pos = data.windows(4).position(|w| w == b"stsc").unwrap();
        // stsc box type at stsc_pos, then version/flags(4), entry_count(4),
        // first_chunk(4), samples_per_chunk(4).
        let samples_per_chunk =
            u32::from_be_bytes(data[stsc_pos + 16..stsc_pos + 20].try_into().unwrap());
        assert_eq!(
            samples_per_chunk, 5,
            "contiguous samples should form one chunk"
        );

        // Roundtrip all packets through the demuxer with correct PTS offsets.
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        demuxer.read_header(&mut io).unwrap();
        let mut out = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            out.push((pkt.pts, pkt.dts));
        }
        assert_eq!(out, pts_dts.to_vec());
        std::fs::remove_file(tmp_path).ok();
    }

    #[test]
    fn test_faststart_with_chapters() {
        let tmp_path = "/tmp/oxmpeg_test_faststart_chapters.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 160;
        params.height = 120;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::with_options(Mp4MuxerOptions {
            faststart: true,
            ..Default::default()
        });
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        let mut intro = Chapter::new(0, Rational::new(1, 1000), 0, 500);
        intro.set_title("Intro");
        let mut outro = Chapter::new(1, Rational::new(1, 1000), 500, 1000);
        outro.set_title("Outro");
        muxer.set_chapters(&[intro, outro]).unwrap();

        for i in 0..3 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0u8; 80]);
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1;
            if i == 0 {
                pkt.flags = PacketFlags::KEY;
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        // moov moved in front of mdat and still carries the chapter list.
        let data = std::fs::read(tmp_path).unwrap();
        let top = parse_top_level_boxes(&data);
        let types: Vec<&str> = top.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(types, vec!["ftyp", "moov", "mdat"]);
        assert!(data.windows(4).any(|w| w == b"chpl"));

        // And the relocated file still demuxes the chapters.
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.chapters.len(), 2);
        assert_eq!(header.chapters[0].start, 0);
        assert_eq!(header.chapters[1].start, 5_000_000);
        assert_eq!(header.chapters[1].title(), Some("Outro"));

        std::fs::remove_file(tmp_path).ok();
    }

    #[test]
    fn test_audio_video_two_tracks() {
        let tmp_path = "/tmp/oxmpeg_test_av_tracks.mp4";
        let mut vparams = CodecParameters::new(CodecId::H264, MediaType::Video);
        vparams.width = 160;
        vparams.height = 120;
        vparams.time_base = Rational::new(1, 25);
        vparams.extradata = test_avcc();
        let mut aparams = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        aparams.sample_rate = 44100;
        aparams.channel_layout.nb_channels = 2;
        aparams.extradata = vec![0x12, 0x10];
        let streams = [Stream::new(0, vparams), Stream::new(1, aparams)];

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &streams).unwrap();
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&[0u8; 100]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.duration = 1;
        pkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &pkt).unwrap();
        let mut apkt = Packet::new();
        apkt.data = Buffer::from_slice(&[0u8; 64]);
        apkt.stream_index = 1;
        apkt.pts = 0;
        apkt.dts = 0;
        apkt.duration = 1024;
        apkt.flags = PacketFlags::KEY;
        muxer.write_packet(&mut io, &apkt).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        let trak_count = data.windows(4).filter(|w| *w == b"trak").count();
        assert_eq!(trak_count, 2);
        assert!(data.windows(4).any(|w| w == b"mp4a"));
        assert!(data.windows(4).any(|w| w == b"avc1"));
        std::fs::remove_file(tmp_path).ok();
    }

    /// Locate the first `elst` entry in a muxed file and read the version-0
    /// fields: (segment duration, media time).
    fn find_elst(data: &[u8]) -> Option<(u32, i32)> {
        let pos = data.windows(4).position(|w| w == b"elst")?;
        assert_eq!(data[pos + 4], 0, "expected a version-0 elst");
        let entry_count = u32::from_be_bytes(data[pos + 8..pos + 12].try_into().unwrap());
        assert_eq!(entry_count, 1);
        let duration = u32::from_be_bytes(data[pos + 12..pos + 16].try_into().unwrap());
        let media_time = i32::from_be_bytes(data[pos + 16..pos + 20].try_into().unwrap());
        Some((duration, media_time))
    }

    /// Encoder priming/padding reported on packets must become an edit list
    /// that trims them, and reading the file back must restore the same trims.
    #[test]
    fn test_edit_list_written_for_priming() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_editlist.m4a";

        let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
        params.sample_rate = 48000;
        params.channel_layout.nb_channels = 1;
        params.extradata = vec![0x11, 0x88]; // AAC-LC 48 kHz mono
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();

        for i in 0..3 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0u8; 64]);
            pkt.stream_index = 0;
            pkt.pts = i * 1024;
            pkt.dts = i * 1024;
            pkt.duration = 1024;
            pkt.flags = PacketFlags::KEY;
            if i == 0 {
                pkt.trim_start = 1024; // priming
            }
            if i == 2 {
                pkt.trim_end = 128; // padding
            }
            muxer.write_packet(&mut io, &pkt).unwrap();
        }

        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).expect("read file");

        // 3072 coded samples - 1024 priming - 128 padding = 1920 kept, which
        // is 40 in the 1000-unit movie timescale (rounded up).
        let (duration, media_time) = find_elst(&data).expect("elst written");
        assert_eq!(duration, 40);
        assert_eq!(media_time, 1024);

        // Demuxing maps the edit list back onto the packets.
        let mut demuxer = crate::demuxer::Mp4Demuxer::new();
        let file_io = FileIo::open(tmp_path).unwrap();
        let mut io = BufferedIo::new(Box::new(file_io));
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams[0].duration, 1920);
        let mut trims = Vec::new();
        while let Ok(pkt) = demuxer.read_packet(&mut io) {
            trims.push((pkt.trim_start, pkt.trim_end));
        }
        assert_eq!(trims, vec![(1024, 0), (0, 0), (0, 128)]);

        std::fs::remove_file(tmp_path).ok();
    }

    /// A track without priming/padding gets no edit list.
    #[test]
    fn test_video_only_has_no_edit_list() {
        let tmp_path = "/tmp/oxmpeg_test_mp4_no_editlist.mp4";

        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 320;
        params.height = 240;
        params.time_base = Rational::new(1, 25);
        params.extradata = test_avcc();
        let stream = Stream::new(0, params);

        let mut muxer = Mp4Muxer::new();
        let file_io = FileIo::create(tmp_path).expect("create file");
        let mut io = BufferedIo::new(Box::new(file_io));
        muxer.write_header(&mut io, &[stream]).unwrap();
        for i in 0..3 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&[0u8; 100]);
            pkt.stream_index = 0;
            pkt.pts = i;
            pkt.dts = i;
            pkt.duration = 1;
            pkt.flags = PacketFlags::KEY;
            // Trims are an audio priming concept; a video track must ignore
            // them rather than grow a spurious edit list.
            pkt.trim_start = 1;
            pkt.trim_end = 1;
            muxer.write_packet(&mut io, &pkt).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        drop(io);

        let data = std::fs::read(tmp_path).unwrap();
        assert!(
            !data.windows(4).any(|w| w == b"edts"),
            "video track must not get an edit list"
        );
        std::fs::remove_file(tmp_path).ok();
    }

    /// Parse top-level MP4 boxes from raw data (handles extended size).
    fn parse_top_level_boxes(data: &[u8]) -> Vec<(String, usize, usize)> {
        let mut boxes = Vec::new();
        let mut offset = 0;
        while offset + 8 <= data.len() {
            let size32 = u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap());
            let box_type = String::from_utf8_lossy(&data[offset + 4..offset + 8]).to_string();
            let size = if size32 == 1 {
                // Extended size: 8-byte largesize follows the type field
                if offset + 16 > data.len() {
                    break;
                }
                u64::from_be_bytes(data[offset + 8..offset + 16].try_into().unwrap()) as usize
            } else {
                size32 as usize
            };
            if size < 8 || offset + size > data.len() {
                break;
            }
            boxes.push((box_type, offset, size));
            offset += size;
        }
        boxes
    }
}
