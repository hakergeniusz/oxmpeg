use std::collections::HashMap;

use symphonia::core::codecs::CodecParameters as SymphoniaCodecParameters;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, Track};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::units::Timestamp as SymphoniaTimestamp;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{
    Chapter, Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX,
    ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::id3v2;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

use crate::channel_layout::channels_to_layout;
use crate::codec_map::symphonia_to_oxmpeg;
use crate::error::from_symphonia;
use crate::io_bridge::OxmpegMediaSource;

/// Parse the iTunSMPB metadata tag used by Apple encoders to signal
/// encoder delay and padding for AAC in MP4/M4A containers.
///
/// Format: " 00000000 XXXXXXXX YYYYYYYY ZZZZZZZZZZZZZZZZ"
/// where XXXXXXXX is encoder delay (hex) and YYYYYYYY is padding (hex).
fn parse_itunsmpb(metadata: &Metadata) -> (u32, u32) {
    for (key, value) in metadata.iter() {
        if key.contains("iTunSMPB") {
            let parts: Vec<&str> = value.split_whitespace().collect();
            if parts.len() >= 3 {
                let delay = u32::from_str_radix(parts[1], 16).unwrap_or(0);
                let padding = u32::from_str_radix(parts[2], 16).unwrap_or(0);
                return (delay, padding);
            }
        }
    }
    (0, 0)
}

/// Symphonia demuxer wrapper.
struct SymphoniaDemuxerWrapper {
    reader: Option<Box<dyn FormatReader>>,
    /// Remaining encoder delay samples to trim across packets (from iTunSMPB).
    /// Decremented as trim_start is applied to successive packets.
    remaining_trim_start: u32,
    /// Encoder padding from iTunSMPB (AAC in MP4/M4A).
    /// Not currently applied (would need to know the last packet).
    #[allow(dead_code)]
    aac_priming_end: u32,
    /// Maps symphonia track IDs to oxmpeg stream indices.
    track_id_to_index: HashMap<u32, usize>,
    /// Maps oxmpeg stream indices back to symphonia track IDs for seeking.
    stream_index_to_track_id: Vec<u32>,
}

impl SymphoniaDemuxerWrapper {
    fn new() -> Self {
        Self {
            reader: None,
            remaining_trim_start: 0,
            aac_priming_end: 0,
            track_id_to_index: HashMap::new(),
            stream_index_to_track_id: Vec::new(),
        }
    }
}

/// Convert a symphonia Track to a oxmpeg Stream.
fn track_to_stream(track: &Track, index: usize) -> Stream {
    let audio_params = match &track.codec_params {
        Some(SymphoniaCodecParameters::Audio(params)) => Some(params),
        _ => None,
    };
    let codec_id = audio_params
        .map(|p| symphonia_to_oxmpeg(p.codec))
        .unwrap_or(CodecId::None);
    let mut params = CodecParameters::new(codec_id, MediaType::Audio);

    if let Some(ap) = audio_params {
        if let Some(sr) = ap.sample_rate {
            params.sample_rate = sr;
        }

        if let Some(channels) = ap.channels.as_ref() {
            let count = channels.count();
            params.channel_layout = channels_to_layout(channels, count);
        } else {
            // Container didn't provide channel info. Try codec-specific extradata.
            let ch_count = guess_channels_from_extradata(codec_id, &ap.extra_data);
            if ch_count > 0 {
                params.channel_layout = match ch_count {
                    1 => oxmpeg_core::channel_layout::ChannelLayout::mono(),
                    2 => oxmpeg_core::channel_layout::ChannelLayout::stereo(),
                    6 => oxmpeg_core::channel_layout::ChannelLayout::surround_5_1(),
                    8 => oxmpeg_core::channel_layout::ChannelLayout::surround_7_1(),
                    n => oxmpeg_core::channel_layout::ChannelLayout::unspec(n as i32),
                };
            }
        }

        if let Some(bps) = ap.bits_per_coded_sample {
            params.bits_per_coded_sample = bps;
        }

        if let Some(bps) = ap.bits_per_sample {
            params.bits_per_raw_sample = bps;
        }

        if let Some(extra) = &ap.extra_data {
            params.extradata = extra.to_vec();
        }
    }

    // Determine sample format from codec and bits
    params.sample_format = guess_sample_format(codec_id, params.bits_per_raw_sample);

    let mut stream = Stream::new(index, params);

    // Use symphonia's time base if available
    if let Some(tb) = track.time_base {
        stream.time_base = Rational::new(tb.numer.get() as i32, tb.denom.get() as i32);
    } else if let Some(sr) = audio_params.and_then(|p| p.sample_rate) {
        stream.time_base = Rational::new(1, sr as i32);
    }

    if let Some(n_frames) = track.num_frames {
        stream.nb_frames = n_frames as i64;
        stream.duration = n_frames as i64;
    }

    stream
}

/// Try to determine channel count from codec-specific extradata when the
/// container doesn't provide it.
fn guess_channels_from_extradata(codec_id: CodecId, extra: &Option<Box<[u8]>>) -> usize {
    let Some(data) = extra else { return 0 };
    match codec_id {
        // AAC AudioSpecificConfig: 5 bits audioObjectType + 4 bits frequencyIndex +
        // 4 bits channelConfiguration. The channel config is at bits 9-12.
        CodecId::Aac if data.len() >= 2 => {
            let channel_config = (data[1] >> 3) & 0x0F;
            match channel_config {
                1 => 1, // mono
                2 => 2, // stereo
                3 => 3, // 3.0
                4 => 4, // 4.0
                5 => 5, // 5.0
                6 => 6, // 5.1
                7 => 8, // 7.1
                _ => 0,
            }
        }
        // Opus ID header: byte 9 = channel count (RFC 7845)
        CodecId::Opus if data.len() >= 10 && data.starts_with(b"OpusHead") => data[9] as usize,
        _ => 0,
    }
}

/// Guess the output sample format based on codec and bit depth.
fn guess_sample_format(codec_id: CodecId, bits_per_sample: u32) -> SampleFormat {
    match codec_id {
        CodecId::PcmU8 => SampleFormat::U8,
        CodecId::PcmS16le | CodecId::PcmS16be | CodecId::PcmU16le | CodecId::PcmU16be => {
            SampleFormat::S16
        }
        CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmU24le | CodecId::PcmU24be => {
            SampleFormat::S32
        }
        CodecId::PcmS32le | CodecId::PcmS32be | CodecId::PcmU32le | CodecId::PcmU32be => {
            SampleFormat::S32
        }
        CodecId::PcmF32le | CodecId::PcmF32be => SampleFormat::Flt,
        CodecId::PcmF64le | CodecId::PcmF64be => SampleFormat::Dbl,
        CodecId::Flac | CodecId::Alac | CodecId::WavPack => match bits_per_sample {
            0..=16 => SampleFormat::S16,
            17..=32 => SampleFormat::S32,
            _ => SampleFormat::S32,
        },
        // Lossy codecs generally decode to float
        CodecId::Mp1
        | CodecId::Mp2
        | CodecId::Mp3
        | CodecId::Aac
        | CodecId::Vorbis
        | CodecId::Opus => SampleFormat::Flt,
        CodecId::AdpcmImaWav | CodecId::AdpcmMs => SampleFormat::S16,
        _ => SampleFormat::S32,
    }
}

/// Read the ID3v2 tag (or consecutive tags) at the start of `io` and convert
/// their `CHAP` frames to chapters.
///
/// Mirrors FFmpeg's generic `ff_id3v2_read_dict()` + `ff_id3v2_parse_chapters()`
/// path that runs before a demuxer's `read_header()` for ID3v2-capable
/// formats (MP3, ADTS/AAC, AIFF, ...). The stream position is restored to the
/// start so the wrapped demuxer still sees the tag. Non-seekable input is left
/// untouched.
fn read_id3_chapters(io: &mut BufferedIo) -> Vec<Chapter> {
    if !io.is_seekable() {
        return Vec::new();
    }
    let mut tags = Vec::new();
    let mut offset = 0u64;
    loop {
        if io.seek(offset).is_err() {
            break;
        }
        let mut header = [0u8; id3v2::ID3V2_HEADER_SIZE];
        if io.read_exact(&mut header).is_err() {
            break;
        }
        if &header[0..3] != b"ID3" || header[3] == 0xff || header[4] == 0xff {
            break;
        }
        if header[6..10].iter().any(|&b| b & 0x80 != 0) {
            break;
        }
        let size = id3v2::syncsafe(&header[6..10]) as u64;
        let footer = if header[3] == 4 && header[5] & 0x10 != 0 {
            id3v2::ID3V2_HEADER_SIZE as u64
        } else {
            0
        };
        let total = id3v2::ID3V2_HEADER_SIZE as u64 + size + footer;
        // Do not trust a malformed size field beyond the real file size.
        if total > io.size().unwrap_or(u64::MAX) {
            break;
        }
        let mut tag = vec![0u8; total as usize];
        tag[..id3v2::ID3V2_HEADER_SIZE].copy_from_slice(&header);
        if io.read_exact(&mut tag[id3v2::ID3V2_HEADER_SIZE..]).is_err() {
            break;
        }
        match id3v2::parse_tag(&tag) {
            Ok(Some((parsed, _))) => tags.push(parsed),
            _ => break,
        }
        offset += total;
    }
    let _ = io.seek(0);
    id3v2::chapters(&tags)
}

impl Demuxer for SymphoniaDemuxerWrapper {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // ID3v2 chapters are parsed before the wrapped demuxer consumes the
        // tag, exactly like FFmpeg's generic demuxer path.
        let chapters = read_id3_chapters(io);
        let io_ctx = io.take_inner();
        let source = OxmpegMediaSource::new(io_ctx);
        let mss = MediaSourceStream::new(Box::new(source), Default::default());

        let fmt_opts = FormatOptions::default();
        let meta_opts = MetadataOptions::default();
        let hint = Hint::new();

        let mut reader = symphonia::default::get_probe()
            .probe(&hint, mss, fmt_opts, meta_opts)
            .map_err(from_symphonia)?;

        // Convert tracks to streams
        let mut track_id_to_index = HashMap::new();
        let mut stream_index_to_track_id = Vec::new();
        let streams: Vec<Stream> = reader
            .tracks()
            .iter()
            .enumerate()
            .map(|(i, t)| {
                track_id_to_index.insert(t.id, i);
                stream_index_to_track_id.push(t.id);
                track_to_stream(t, i)
            })
            .collect();

        // Convert metadata
        let metadata = if let Some(rev) = reader.metadata().current() {
            crate::metadata::convert_metadata(rev)
        } else {
            Metadata::new()
        };

        // Parse iTunSMPB for AAC gapless trimming in MP4/M4A containers.
        // Symphonia's gapless mode handles MP3 and OGG natively, but not AAC in MP4.
        let (aac_start, aac_end) = parse_itunsmpb(&metadata);
        self.remaining_trim_start = aac_start;
        self.aac_priming_end = aac_end;

        self.track_id_to_index = track_id_to_index;
        self.stream_index_to_track_id = stream_index_to_track_id;
        self.reader = Some(reader);

        Ok(DemuxerHeader {
            streams,
            metadata,
            duration: 0,
            start_time: 0,
            chapters,
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        let reader = self.reader.as_mut().ok_or(Error::Bug)?;

        match reader.next_packet() {
            Ok(Some(sym_pkt)) => {
                let data = sym_pkt.data.to_vec();
                let mut pkt = Packet::from_slice(&data);
                let track_id = sym_pkt.track_id;
                pkt.stream_index = self
                    .track_id_to_index
                    .get(&track_id)
                    .copied()
                    .unwrap_or(track_id as usize);
                pkt.pts = sym_pkt.pts.get();
                pkt.dts = sym_pkt.dts.get();
                pkt.duration = sym_pkt.dur.get() as i64;
                pkt.flags = PacketFlags::KEY;

                // Copy gapless trim info from symphonia (handles MP3, OGG natively)
                pkt.trim_start = sym_pkt.trim_start.get() as u32;
                pkt.trim_end = sym_pkt.trim_end.get() as u32;

                // Apply AAC priming from iTunSMPB across successive packets.
                // The encoder delay (e.g. 2112 samples) may span multiple AAC
                // frames (1024 samples each), so we spread trim_start across
                // packets until the full delay is consumed.
                if self.remaining_trim_start > 0 && pkt.trim_start == 0 {
                    let packet_dur = pkt.duration.max(0) as u32;
                    let trim = self.remaining_trim_start.min(packet_dur);
                    pkt.trim_start = trim;
                    self.remaining_trim_start -= trim;
                }

                Ok(pkt)
            }
            Ok(None) => Err(Error::Eof),
            Err(symphonia::core::errors::Error::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                Err(Error::Eof)
            }
            Err(e) => Err(from_symphonia(e)),
        }
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        let reader = self.reader.as_mut().ok_or(Error::Bug)?;

        let track_id = self
            .stream_index_to_track_id
            .get(stream_index)
            .copied()
            .unwrap_or(stream_index as u32);

        let seek_to = symphonia::core::formats::SeekTo::Timestamp {
            ts: SymphoniaTimestamp::new(timestamp),
            track_id,
        };

        reader
            .seek(symphonia::core::formats::SeekMode::Accurate, seek_to)
            .map_err(from_symphonia)?;

        Ok(())
    }
}

// --- Factory registration macro ---

macro_rules! register_symphonia_demuxer {
    ($factory_name:ident, $name:expr, $long_name:expr, $extensions:expr, $mime:expr, $probe_fn:expr) => {
        register_symphonia_demuxer_pri!(
            $factory_name,
            $name,
            $long_name,
            $extensions,
            $mime,
            $probe_fn,
            50
        );
    };
}

macro_rules! register_symphonia_demuxer_pri {
    ($factory_name:ident, $name:expr, $long_name:expr, $extensions:expr, $mime:expr, $probe_fn:expr, $pri:expr) => {
        struct $factory_name;

        impl DemuxerFactory for $factory_name {
            fn descriptor(&self) -> &InputFormatDescriptor {
                static DESC: InputFormatDescriptor = InputFormatDescriptor {
                    name: $name,
                    long_name: $long_name,
                    extensions: $extensions,
                    mime_types: $mime,
                    flags: InputFormatFlags::empty(),
                    priority: $pri,
                };
                &DESC
            }

            fn probe(&self, data: &ProbeData<'_>) -> i32 {
                $probe_fn(data)
            }

            fn create(&self) -> Result<Box<dyn Demuxer>> {
                Ok(Box::new(SymphoniaDemuxerWrapper::new()))
            }
        }

        inventory::submit!(&$factory_name as &dyn DemuxerFactory);
    };
}

fn probe_ogg(data: &ProbeData<'_>) -> i32 {
    if data.buf.len() >= 4 && &data.buf[0..4] == b"OggS" {
        90
    } else {
        0
    }
}

fn probe_flac(data: &ProbeData<'_>) -> i32 {
    if data.buf.len() >= 4 && &data.buf[0..4] == b"fLaC" {
        90
    } else {
        0
    }
}

fn probe_mp4(data: &ProbeData<'_>) -> i32 {
    if data.buf.len() < 8 {
        return 0;
    }
    let tag = &data.buf[4..8];
    if tag == b"ftyp" || tag == b"moov" || tag == b"mdat" || tag == b"free" || tag == b"wide" {
        80
    } else {
        0
    }
}

fn probe_mkv(data: &ProbeData<'_>) -> i32 {
    if data.buf.len() >= 4 && data.buf[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        90
    } else {
        0
    }
}

fn probe_aiff(data: &ProbeData<'_>) -> i32 {
    if data.buf.len() >= 12
        && &data.buf[0..4] == b"FORM"
        && (&data.buf[8..12] == b"AIFF" || &data.buf[8..12] == b"AIFC")
    {
        90
    } else {
        0
    }
}

fn probe_caf(data: &ProbeData<'_>) -> i32 {
    if data.buf.len() >= 4 && &data.buf[0..4] == b"caff" {
        90
    } else {
        0
    }
}

fn probe_mp3(data: &ProbeData<'_>) -> i32 {
    if data.buf.len() < 3 {
        return 0;
    }
    // ID3v2 tag
    if &data.buf[0..3] == b"ID3" {
        80
    }
    // MPEG sync word: 0xFF followed by 0xE0+ (sync bits)
    else if data.buf[0] == 0xFF && (data.buf[1] & 0xE0) == 0xE0 {
        50
    } else {
        // Check file extension
        if data
            .filename
            .rsplit('.')
            .next()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp3"))
        {
            30
        } else {
            0
        }
    }
}

fn probe_wav(data: &ProbeData<'_>) -> i32 {
    // FFmpeg requires buf_size > 32 (i.e., at least 33 bytes)
    if data.buf.len() <= 32 {
        return 0;
    }

    let magic = &data.buf[0..4];
    let form = &data.buf[8..12];

    // RIFF or RIFX (big-endian RIFF) + WAVE
    // Since the ACT demuxer has a standard WAV header at the top of
    // its own, the returned score is decreased to avoid a probe
    // conflict between ACT and WAV.
    if (magic == b"RIFF" || magic == b"RIFX") && form == b"WAVE" {
        return PROBE_SCORE_MAX - 1;
    }

    // RF64 or BW64 + WAVE + ds64
    if (magic == b"RF64" || magic == b"BW64")
        && form == b"WAVE"
        && data.buf.len() > 16
        && &data.buf[12..16] == b"ds64"
    {
        return PROBE_SCORE_MAX;
    }

    // Check file extension as fallback
    if data
        .filename
        .rsplit('.')
        .next()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
    {
        return 50; // PROBE_SCORE_EXTENSION
    }

    0
}

// Register per-format demuxer factories
register_symphonia_demuxer!(
    SymphoniaOggDemuxerFactory,
    "ogg_symphonia",
    "OGG (Ogg container) [symphonia]",
    "ogg,oga,ogx,spx,opus",
    "audio/ogg,application/ogg",
    probe_ogg
);

register_symphonia_demuxer!(
    SymphoniaFlacDemuxerFactory,
    "flac_symphonia",
    "FLAC (Free Lossless Audio Codec) [symphonia]",
    "flac",
    "audio/flac,audio/x-flac",
    probe_flac
);

register_symphonia_demuxer!(
    SymphoniaMp4DemuxerFactory,
    "mp4_symphonia",
    "MP4 (MPEG-4 Part 14) [symphonia]",
    "mp4,m4a,m4b,m4v,mov",
    "audio/mp4,video/mp4",
    probe_mp4
);

register_symphonia_demuxer!(
    SymphoniaMkvDemuxerFactory,
    "mkv_symphonia",
    "MKV (Matroska) [symphonia]",
    "mkv,mka,webm",
    "video/x-matroska,audio/x-matroska,video/webm",
    probe_mkv
);

register_symphonia_demuxer!(
    SymphoniaAiffDemuxerFactory,
    "aiff_symphonia",
    "AIFF (Audio Interchange File Format) [symphonia]",
    "aiff,aif,aifc",
    "audio/aiff,audio/x-aiff",
    probe_aiff
);

register_symphonia_demuxer!(
    SymphoniaCafDemuxerFactory,
    "caf_symphonia",
    "CAF (Core Audio Format) [symphonia]",
    "caf",
    "audio/x-caf",
    probe_caf
);

register_symphonia_demuxer!(
    SymphoniaMp3DemuxerFactory,
    "mp3_symphonia",
    "MP3 (MPEG audio layer 3) [symphonia]",
    "mp3",
    "audio/mpeg",
    probe_mp3
);

register_symphonia_demuxer_pri!(
    SymphoniaWavDemuxerFactory,
    "wav",
    "WAV / WAVE [symphonia]",
    "wav,wave",
    "audio/x-wav,audio/wav",
    probe_wav,
    100
);

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use oxmpeg_format::io::IoContext;
    use symphonia::core::errors::Result as SymResult;
    use symphonia::core::formats::{
        FORMAT_ID_NULL, FormatInfo, MediaInfo, SeekMode, SeekTo, SeekedTo, Track,
    };
    use symphonia::core::meta::MetadataLog;
    use symphonia::core::packet::Packet as SymPacket;
    use symphonia::core::units::{Duration, Timestamp};

    struct MemIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let available = self.data.len().saturating_sub(self.pos);
            let n = available.min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::InvalidArgument)
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let new_pos: i64 = match pos {
                SeekFrom::Start(n) => n as i64,
                SeekFrom::Current(n) => self.pos as i64 + n,
                SeekFrom::End(n) => self.data.len() as i64 + n,
            };
            if new_pos < 0 {
                return Err(Error::InvalidArgument);
            }
            self.pos = new_pos as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn test_io() -> BufferedIo {
        BufferedIo::new(Box::new(MemIo {
            data: Vec::new(),
            pos: 0,
        }))
    }

    struct MockFormatReader {
        info: FormatInfo,
        media: MediaInfo,
        tracks: Vec<Track>,
        metadata: MetadataLog,
        packets: VecDeque<SymPacket>,
    }

    impl MockFormatReader {
        fn new(track_ids: &[u32], packets: Vec<SymPacket>) -> Self {
            let tracks = track_ids.iter().map(|&id| Track::new(id)).collect();
            Self {
                info: FormatInfo {
                    format: FORMAT_ID_NULL,
                    short_name: "mock",
                    long_name: "Mock",
                },
                media: MediaInfo::default(),
                tracks,
                metadata: MetadataLog::default(),
                packets: VecDeque::from(packets),
            }
        }
    }

    impl symphonia::core::formats::FormatReader for MockFormatReader {
        fn format_info(&self) -> &FormatInfo {
            &self.info
        }

        fn media_info(&self) -> &MediaInfo {
            &self.media
        }

        fn metadata(&mut self) -> symphonia::core::meta::Metadata<'_> {
            self.metadata.metadata()
        }

        fn seek(&mut self, _mode: SeekMode, to: SeekTo) -> SymResult<SeekedTo> {
            let (track_id, ts) = match to {
                SeekTo::Timestamp { ts, track_id } => (track_id, ts.get()),
                SeekTo::Time { track_id, .. } => (track_id.unwrap_or(0), 0),
            };
            Ok(SeekedTo {
                track_id,
                required_ts: Timestamp::new(ts),
                actual_ts: Timestamp::new(ts),
            })
        }

        fn tracks(&self) -> &[Track] {
            &self.tracks
        }

        fn next_packet(&mut self) -> SymResult<Option<SymPacket>> {
            Ok(self.packets.pop_front())
        }

        fn into_inner<'s>(self: Box<Self>) -> MediaSourceStream<'s>
        where
            Self: 's,
        {
            unreachable!("not used in tests")
        }
    }

    fn make_packet(track_id: u32, pts: i64, dur: u64, data: &[u8]) -> SymPacket {
        SymPacket::new(
            track_id,
            Timestamp::new(pts),
            Duration::new(dur),
            data.to_vec(),
        )
    }

    #[test]
    fn maps_non_contiguous_track_ids_to_stream_indices() {
        // Symphonia track IDs can be non-contiguous (e.g. Matroska track numbers).
        let packets = vec![
            make_packet(10, 100, 10, &[1, 2, 3]),
            make_packet(2, 200, 20, &[4, 5]),
        ];
        let reader = MockFormatReader::new(&[2, 10], packets);
        let mut demuxer = SymphoniaDemuxerWrapper::new();
        demuxer.track_id_to_index.insert(2, 0);
        demuxer.track_id_to_index.insert(10, 1);
        demuxer.stream_index_to_track_id = vec![2, 10];
        demuxer.reader = Some(Box::new(reader));

        let mut io = test_io();
        let pkt0 = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(
            pkt0.stream_index, 1,
            "track_id 10 should map to stream index 1"
        );
        assert_eq!(pkt0.pts, 100);

        let pkt1 = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(
            pkt1.stream_index, 0,
            "track_id 2 should map to stream index 0"
        );
        assert_eq!(pkt1.pts, 200);
    }

    #[test]
    fn seek_records_selected_track_id() {
        struct SeekRecorder {
            inner: MockFormatReader,
            seen: Arc<Mutex<Option<(u32, i64)>>>,
        }

        impl symphonia::core::formats::FormatReader for SeekRecorder {
            fn format_info(&self) -> &FormatInfo {
                self.inner.format_info()
            }
            fn media_info(&self) -> &MediaInfo {
                self.inner.media_info()
            }
            fn metadata(&mut self) -> symphonia::core::meta::Metadata<'_> {
                self.inner.metadata()
            }
            fn seek(&mut self, _mode: SeekMode, to: SeekTo) -> SymResult<SeekedTo> {
                let (track_id, ts) = match to {
                    SeekTo::Timestamp { ts, track_id } => (track_id, ts.get()),
                    SeekTo::Time { track_id, .. } => (track_id.unwrap_or(0), 0),
                };
                *self.seen.lock().unwrap() = Some((track_id, ts));
                Ok(SeekedTo {
                    track_id,
                    required_ts: Timestamp::new(ts),
                    actual_ts: Timestamp::new(ts),
                })
            }
            fn tracks(&self) -> &[Track] {
                self.inner.tracks()
            }
            fn next_packet(&mut self) -> SymResult<Option<SymPacket>> {
                self.inner.next_packet()
            }
            fn into_inner<'s>(self: Box<Self>) -> MediaSourceStream<'s>
            where
                Self: 's,
            {
                unreachable!("not used in tests")
            }
        }

        let seen = Arc::new(Mutex::new(None));
        let reader = SeekRecorder {
            inner: MockFormatReader::new(&[2, 10], vec![]),
            seen: Arc::clone(&seen),
        };
        let mut demuxer = SymphoniaDemuxerWrapper::new();
        demuxer.track_id_to_index.insert(2, 0);
        demuxer.track_id_to_index.insert(10, 1);
        demuxer.stream_index_to_track_id = vec![2, 10];
        demuxer.reader = Some(Box::new(reader));

        let mut io = test_io();
        demuxer
            .seek(&mut io, 1, 48000, SeekFlags::BACKWARD)
            .unwrap();

        assert_eq!(
            *seen.lock().unwrap(),
            Some((10, 48000)),
            "stream index 1 should seek symphonia track_id 10"
        );
    }
}
