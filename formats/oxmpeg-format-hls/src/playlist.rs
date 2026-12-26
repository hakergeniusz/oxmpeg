//! HLS playlist parsing, ported from FFmpeg's `libavformat/hls.c`.
//!
//! A playlist is either a Master Playlist (variant streams plus renditions)
//! or a Media Playlist (an ordered list of segments). Both are line-oriented
//! text: tags start with `#EXT`, and bare lines are URIs whose meaning is
//! decided by the tag that preceded them (`#EXT-X-STREAM-INF` makes the next
//! URI a variant, `#EXTINF` makes it a segment).
//!
//! Every URI is resolved against the playlist URL, like FFmpeg's
//! `ff_make_absolute_url()`, so relative segment names work both for local
//! files and for `http://` playlists.

use oxmpeg_core::error::{Error, Result};

/// FFmpeg's `AV_TIME_BASE`: microseconds per second.
pub const AV_TIME_BASE: i64 = 1_000_000;

/// `#EXT-X-PLAYLIST-TYPE` (FFmpeg's `enum PlaylistType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlaylistType {
    #[default]
    Unspecified,
    Event,
    Vod,
}

/// Encryption method declared by `#EXT-X-KEY` (FFmpeg's `enum KeyType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeyMethod {
    #[default]
    None,
    Aes128,
    SampleAes,
}

/// Active `#EXT-X-KEY` for the segments that follow it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyInfo {
    pub method: KeyMethod,
    /// Absolute URI of the key resource.
    pub uri: String,
    /// Explicit IV from the tag, when present.
    pub iv: Option<[u8; 16]>,
}

/// `#EXT-X-MAP`: the Media Initialization Section of the following segments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InitSection {
    pub url: String,
    pub byterange: Option<(u64, u64)>,
}

/// One media segment of a Media Playlist (FFmpeg's `struct segment`).
#[derive(Debug, Clone)]
pub struct Segment {
    /// Absolute segment URI.
    pub url: String,
    /// `#EXTINF` duration in [`AV_TIME_BASE`] units.
    pub duration: i64,
    /// `#EXT-X-BYTERANGE` as (length, offset).
    pub byterange: Option<(u64, u64)>,
    /// Discontinuity sequence number this segment belongs to.
    pub discontinuity_seq: u64,
    /// Encryption in effect for this segment, or `None`.
    pub key: Option<KeyInfo>,
    /// Media Initialization Section in effect, or `None`.
    pub init_section: Option<InitSection>,
    /// Media sequence number (`#EXT-X-MEDIA-SEQUENCE` plus position).
    pub media_sequence: u64,
}

/// A parsed Media Playlist.
#[derive(Debug, Clone, Default)]
pub struct MediaPlaylist {
    pub segments: Vec<Segment>,
    /// `#EXT-X-TARGETDURATION` in seconds.
    pub target_duration: i64,
    pub media_sequence: u64,
    /// `#EXT-X-ENDLIST` was seen: the segment list is complete.
    pub finished: bool,
    pub playlist_type: PlaylistType,
    /// `#EXT-X-START` `TIME-OFFSET` in seconds.
    pub start_time_offset: Option<f64>,
}

impl MediaPlaylist {
    /// Sum of the `#EXTINF` durations, in [`AV_TIME_BASE`] units.
    pub fn total_duration(&self) -> i64 {
        self.segments
            .iter()
            .fold(0i64, |acc, seg| acc.saturating_add(seg.duration))
    }
}

/// One variant stream of a Master Playlist.
#[derive(Debug, Clone, Default)]
pub struct Variant {
    pub url: String,
    pub bandwidth: u64,
    pub average_bandwidth: u64,
    pub resolution: Option<(u32, u32)>,
    pub codecs: Option<String>,
    pub audio_group: Option<String>,
    pub video_group: Option<String>,
    pub subtitles_group: Option<String>,
}

/// One `#EXT-X-MEDIA` rendition of a Master Playlist.
#[derive(Debug, Clone, Default)]
pub struct Rendition {
    /// `TYPE` (AUDIO, VIDEO, SUBTITLES, CLOSED-CAPTIONS).
    pub media_type: String,
    pub group_id: String,
    pub name: String,
    /// Absolute URI, when the rendition is a separate playlist.
    pub url: Option<String>,
    pub is_default: bool,
}

/// A parsed Master Playlist.
#[derive(Debug, Clone, Default)]
pub struct MasterPlaylist {
    pub variants: Vec<Variant>,
    pub renditions: Vec<Rendition>,
}

impl MasterPlaylist {
    /// The first variant URI, or the first rendition URI when the master
    /// only lists separate media playlists.
    pub fn first_uri(&self) -> Option<&str> {
        self.variants
            .iter()
            .map(|v| v.url.as_str())
            .next()
            .or_else(|| {
                self.renditions
                    .iter()
                    .filter_map(|r| r.url.as_deref())
                    .next()
            })
    }
}

/// Result of parsing one playlist.
#[derive(Debug, Clone)]
pub enum ParsedPlaylist {
    Master(MasterPlaylist),
    Media(MediaPlaylist),
}

/// Parse a playlist, classifying it as master or media.
///
/// Mirrors the single-pass parser in FFmpeg's `parse_playlist()`: the first
/// line must be `#EXTM3U`, every tag updates the parser state, and the next
/// bare URI line is attached according to the pending tag.
pub fn parse_playlist(text: &str, base_url: &str) -> Result<ParsedPlaylist> {
    let mut media = MediaPlaylist::default();
    let mut master = MasterPlaylist::default();

    let mut saw_header = false;
    let mut first_line = true;
    let mut is_variant = false;
    let mut variant_attrs = Attributes::default();
    let mut is_segment = false;
    let mut duration: i64 = 0;
    let mut discontinuity_seq: u64 = 0;
    let mut key: Option<KeyInfo> = None;
    let mut seg_size: i64 = -1;
    let mut seg_offset: i64 = 0;
    let mut init_section: Option<InitSection> = None;
    let mut has_master_tags = false;

    for raw_line in text.lines() {
        let mut line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if first_line {
            line = line.strip_prefix('\u{feff}').unwrap_or(line);
            first_line = false;
        }
        if line.is_empty() {
            continue;
        }
        if !saw_header {
            if line != "#EXTM3U" {
                return Err(
                    Error::InvalidData.with_context("HLS playlist does not start with #EXTM3U")
                );
            }
            saw_header = true;
            continue;
        }

        if let Some(ptr) = line.strip_prefix("#EXT-X-STREAM-INF:") {
            if !media.segments.is_empty() {
                return Err(
                    Error::InvalidData.with_context("master playlist tag inside a media playlist")
                );
            }
            has_master_tags = true;
            is_variant = true;
            variant_attrs = Attributes::parse(ptr);
        } else if let Some(ptr) = line.strip_prefix("#EXT-X-MEDIA:") {
            if !media.segments.is_empty() {
                return Err(
                    Error::InvalidData.with_context("master playlist tag inside a media playlist")
                );
            }
            has_master_tags = true;
            let attrs = Attributes::parse(ptr);
            master.renditions.push(Rendition {
                media_type: attrs.get("TYPE").unwrap_or_default().to_string(),
                group_id: attrs.get("GROUP-ID").unwrap_or_default().to_string(),
                name: attrs.get("NAME").unwrap_or_default().to_string(),
                url: attrs.get("URI").map(|uri| resolve_url(base_url, uri)),
                is_default: attrs
                    .get("DEFAULT")
                    .is_some_and(|v| v.eq_ignore_ascii_case("YES")),
            });
        } else if let Some(ptr) = line.strip_prefix("#EXT-X-KEY:") {
            let attrs = Attributes::parse(ptr);
            let method = match attrs.get("METHOD").unwrap_or_default() {
                "AES-128" => KeyMethod::Aes128,
                "SAMPLE-AES" => KeyMethod::SampleAes,
                _ => KeyMethod::None,
            };
            key = (method != KeyMethod::None).then(|| KeyInfo {
                method,
                uri: attrs
                    .get("URI")
                    .map(|uri| resolve_url(base_url, uri))
                    .unwrap_or_default(),
                iv: attrs.get("IV").and_then(parse_hex_iv),
            });
        } else if let Some(ptr) = line.strip_prefix("#EXT-X-TARGETDURATION:") {
            media.target_duration = ptr.trim().parse().unwrap_or(0);
        } else if let Some(ptr) = line.strip_prefix("#EXT-X-MEDIA-SEQUENCE:") {
            media.media_sequence = ptr.trim().parse().unwrap_or(0);
        } else if let Some(ptr) = line.strip_prefix("#EXT-X-PLAYLIST-TYPE:") {
            media.playlist_type = match ptr.trim() {
                "EVENT" => PlaylistType::Event,
                "VOD" => PlaylistType::Vod,
                _ => PlaylistType::Unspecified,
            };
        } else if let Some(ptr) = line.strip_prefix("#EXT-X-MAP:") {
            let attrs = Attributes::parse(ptr);
            if let Some(uri) = attrs.get("URI") {
                let byterange = attrs
                    .get("BYTERANGE")
                    .and_then(parse_byterange)
                    .map(|(size, offset)| (size, offset.unwrap_or(0)));
                init_section = Some(InitSection {
                    url: resolve_url(base_url, uri),
                    byterange,
                });
            }
        } else if let Some(ptr) = line.strip_prefix("#EXT-X-DISCONTINUITY-SEQUENCE:") {
            discontinuity_seq = ptr.trim().parse().unwrap_or(0);
        } else if line == "#EXT-X-DISCONTINUITY" {
            discontinuity_seq += 1;
        } else if line == "#EXT-X-ENDLIST" {
            media.finished = true;
        } else if let Some(ptr) = line.strip_prefix("#EXT-X-BYTERANGE:") {
            if let Some((size, offset)) = parse_byterange(ptr) {
                seg_size = size as i64;
                if let Some(offset) = offset {
                    seg_offset = offset as i64;
                }
            }
        } else if let Some(ptr) = line.strip_prefix("#EXT-X-START:") {
            let attrs = Attributes::parse(ptr);
            media.start_time_offset = attrs.get("TIME-OFFSET").and_then(|v| v.parse::<f64>().ok());
        } else if let Some(ptr) = line.strip_prefix("#EXTINF:") {
            let value = ptr.split(',').next().unwrap_or_default();
            let seconds: f64 = value.trim().parse().unwrap_or(0.0);
            let micros = seconds * AV_TIME_BASE as f64;
            duration = if micros.is_finite() && (0.0..=i64::MAX as f64).contains(&micros) {
                micros as i64
            } else {
                0
            };
            is_segment = true;
        } else if line.starts_with('#') {
            // Unknown tag or comment: skip.
            continue;
        } else {
            // Bare URI line: meaning depends on the pending tag.
            if is_variant {
                master.variants.push(Variant {
                    url: resolve_url(base_url, line),
                    bandwidth: variant_attrs.parse_u64("BANDWIDTH"),
                    average_bandwidth: variant_attrs.parse_u64("AVERAGE-BANDWIDTH"),
                    resolution: variant_attrs.get("RESOLUTION").and_then(parse_resolution),
                    codecs: variant_attrs.get("CODECS").map(str::to_string),
                    audio_group: variant_attrs.get("AUDIO").map(str::to_string),
                    video_group: variant_attrs.get("VIDEO").map(str::to_string),
                    subtitles_group: variant_attrs.get("SUBTITLES").map(str::to_string),
                });
                is_variant = false;
            }
            if is_segment {
                // FFmpeg: "Cannot get correct #EXTINF value ... set to
                // default value to 1ms."
                if duration < AV_TIME_BASE / 1000 {
                    duration = AV_TIME_BASE / 1000;
                }
                let byterange = if seg_size >= 0 {
                    let range = (seg_size as u64, seg_offset as u64);
                    seg_offset += seg_size;
                    seg_size = -1;
                    Some(range)
                } else {
                    seg_offset = 0;
                    None
                };
                media.segments.push(Segment {
                    url: resolve_url(base_url, line),
                    duration,
                    byterange,
                    discontinuity_seq,
                    key: key.clone(),
                    init_section: init_section.clone(),
                    media_sequence: media.media_sequence + media.segments.len() as u64,
                });
                is_segment = false;
            }
        }
    }

    if !saw_header {
        return Err(Error::InvalidData.with_context("empty HLS playlist"));
    }
    if has_master_tags && !media.segments.is_empty() {
        return Err(
            Error::InvalidData.with_context("playlist mixes master and media playlist tags")
        );
    }

    if !master.variants.is_empty() || (has_master_tags && media.segments.is_empty()) {
        Ok(ParsedPlaylist::Master(master))
    } else {
        Ok(ParsedPlaylist::Media(media))
    }
}

/// One `KEY=VALUE` attribute list (`#EXT-X-...:A=1,B="two, three"`).
#[derive(Debug, Clone, Default)]
struct Attributes(Vec<(String, String)>);

impl Attributes {
    fn parse(input: &str) -> Self {
        let mut parts = Vec::new();
        let mut start = 0;
        let mut in_quotes = false;
        for (i, byte) in input.bytes().enumerate() {
            match byte {
                b'"' => in_quotes = !in_quotes,
                b',' if !in_quotes => {
                    parts.push(&input[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        parts.push(&input[start..]);

        let attrs = parts
            .into_iter()
            .filter_map(|part| {
                let (key, value) = part.split_once('=')?;
                let mut value = value.trim();
                if value.len() >= 2 && value.starts_with('"') && value.ends_with('"') {
                    value = &value[1..value.len() - 1];
                }
                Some((key.trim().to_ascii_uppercase(), value.to_string()))
            })
            .collect();
        Self(attrs)
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn parse_u64(&self, key: &str) -> u64 {
        self.get(key).and_then(|v| v.parse().ok()).unwrap_or(0)
    }
}

/// Parse `#EXT-X-BYTERANGE` (`length[@offset]`).
fn parse_byterange(value: &str) -> Option<(u64, Option<u64>)> {
    let value = value.trim();
    let (size, offset) = match value.split_once('@') {
        Some((size, offset)) => (size, Some(offset)),
        None => (value, None),
    };
    let size = size.trim().parse().ok()?;
    let offset = match offset {
        Some(offset) => Some(offset.trim().parse().ok()?),
        None => None,
    };
    Some((size, offset))
}

fn parse_resolution(value: &str) -> Option<(u32, u32)> {
    let (width, height) = value.split_once(['x', 'X'])?;
    Some((width.parse().ok()?, height.parse().ok()?))
}

fn parse_hex_iv(value: &str) -> Option<[u8; 16]> {
    let hex = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))?;
    if hex.len() != 32 {
        return None;
    }
    let mut iv = [0u8; 16];
    for (i, chunk) in hex.as_bytes().chunks(2).enumerate() {
        iv[i] = u8::from_str_radix(std::str::from_utf8(chunk).ok()?, 16).ok()?;
    }
    Some(iv)
}

/// Resolve `reference` against `base`, mirroring FFmpeg's
/// `ff_make_absolute_url()`: relative references join the base directory,
/// `/path` keeps the base authority, `//host/path` keeps only the scheme, and
/// absolute URLs or local paths pass through.
pub fn resolve_url(base: &str, reference: &str) -> String {
    if reference.is_empty() {
        return base.to_string();
    }
    if has_scheme(reference) {
        return reference.to_string();
    }
    match split_url(base) {
        Some((scheme, authority, path)) => {
            let dir = match path.rfind('/') {
                Some(i) => &path[..=i],
                None => "/",
            };
            if let Some(rest) = reference.strip_prefix("//") {
                return format!("{scheme}://{rest}");
            }
            let joined = if reference.starts_with('/') {
                reference.to_string()
            } else {
                format!("{dir}{reference}")
            };
            format!("{scheme}://{authority}{}", normalize_url_path(&joined))
        }
        None => {
            if reference.starts_with('/') {
                return reference.to_string();
            }
            match std::path::Path::new(base).parent() {
                Some(parent) if !parent.as_os_str().is_empty() => {
                    parent.join(reference).to_string_lossy().into_owned()
                }
                _ => reference.to_string(),
            }
        }
    }
}

/// Whether `url` starts with a URI scheme (`http:`, `file:`, ...).
fn has_scheme(url: &str) -> bool {
    match url.find(':') {
        Some(i) => {
            let scheme = &url[..i];
            !scheme.is_empty()
                && scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        }
        None => false,
    }
}

/// Split `scheme://authority/path` into its three parts.
fn split_url(url: &str) -> Option<(&str, &str, &str)> {
    let pos = url.find("://")?;
    let scheme = &url[..pos];
    let rest = &url[pos + 3..];
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    Some((scheme, authority, path))
}

/// Collapse `.` and `..` segments of the path part, keeping query/fragment.
fn normalize_url_path(path: &str) -> String {
    let (path_part, suffix) = match path.find(['?', '#']) {
        Some(i) => (&path[..i], &path[i..]),
        None => (path, ""),
    };
    let mut components: Vec<&str> = Vec::new();
    for component in path_part.split('/') {
        match component {
            "" | "." => {}
            ".." => {
                components.pop();
            }
            other => components.push(other),
        }
    }
    let mut out = String::from("/");
    out.push_str(&components.join("/"));
    if path_part.ends_with('/') && !out.ends_with('/') {
        out.push('/');
    }
    out.push_str(suffix);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEDIA: &str = "#EXTM3U\n\
        #EXT-X-VERSION:3\n\
        #EXT-X-TARGETDURATION:2\n\
        #EXT-X-MEDIA-SEQUENCE:7\n\
        #EXTINF:2.002,\n\
        seg0.ts\n\
        #EXTINF:1.5,\n\
        #EXT-X-BYTERANGE:1000@500\n\
        seg1.ts\n\
        #EXT-X-DISCONTINUITY\n\
        #EXTINF:1.0,\n\
        http://cdn.example/seg2.ts\n\
        #EXT-X-ENDLIST\n";

    #[test]
    fn parses_a_media_playlist() {
        let ParsedPlaylist::Media(playlist) =
            parse_playlist(MEDIA, "http://h/dir/index.m3u8").unwrap()
        else {
            panic!("expected media playlist");
        };
        assert_eq!(playlist.target_duration, 2);
        assert_eq!(playlist.media_sequence, 7);
        assert!(playlist.finished);
        assert_eq!(playlist.segments.len(), 3);
        assert_eq!(playlist.segments[0].url, "http://h/dir/seg0.ts");
        // FFmpeg truncates `atof("2.002") * AV_TIME_BASE` to an int64.
        assert_eq!(playlist.segments[0].duration, 2_001_999);
        assert_eq!(playlist.segments[0].media_sequence, 7);
        assert_eq!(playlist.segments[1].byterange, Some((1000, 500)));
        assert_eq!(playlist.segments[1].media_sequence, 8);
        assert_eq!(playlist.segments[2].url, "http://cdn.example/seg2.ts");
        assert_eq!(playlist.segments[2].discontinuity_seq, 1);
        assert_eq!(playlist.segments[2].duration, 1_000_000);
    }

    #[test]
    fn byterange_without_offset_continues_the_previous_range() {
        let text = "#EXTM3U\n#EXT-X-TARGETDURATION:1\n\
            #EXTINF:1,\n#EXT-X-BYTERANGE:100@0\ns.ts\n\
            #EXTINF:1,\n#EXT-X-BYTERANGE:50\ns.ts\n";
        let ParsedPlaylist::Media(playlist) = parse_playlist(text, "http://h/i.m3u8").unwrap()
        else {
            panic!("expected media playlist");
        };
        assert_eq!(playlist.segments[0].byterange, Some((100, 0)));
        assert_eq!(playlist.segments[1].byterange, Some((50, 100)));
    }

    #[test]
    fn parses_a_master_playlist_and_picks_the_first_variant() {
        let text = "#EXTM3U\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aud\",NAME=\"English\",DEFAULT=YES,URI=\"audio/en.m3u8\"\n\
            #EXT-X-STREAM-INF:BANDWIDTH=800000,AVERAGE-BANDWIDTH=700000,RESOLUTION=640x360,CODECS=\"avc1.4d401e,mp4a.40.2\",AUDIO=\"aud\"\n\
            low/index.m3u8\n\
            #EXT-X-STREAM-INF:BANDWIDTH=1600000,RESOLUTION=1280x720\n\
            high/index.m3u8\n";
        let ParsedPlaylist::Master(master) = parse_playlist(text, "http://h/master.m3u8").unwrap()
        else {
            panic!("expected master playlist");
        };
        assert_eq!(master.variants.len(), 2);
        assert_eq!(master.variants[0].url, "http://h/low/index.m3u8");
        assert_eq!(master.variants[0].bandwidth, 800_000);
        assert_eq!(master.variants[0].resolution, Some((640, 360)));
        assert_eq!(master.variants[0].audio_group.as_deref(), Some("aud"));
        assert_eq!(master.variants[1].url, "http://h/high/index.m3u8");
        assert_eq!(master.renditions.len(), 1);
        assert_eq!(
            master.renditions[0].url.as_deref(),
            Some("http://h/audio/en.m3u8")
        );
        assert_eq!(master.first_uri(), Some("http://h/low/index.m3u8"));
    }

    #[test]
    fn parses_key_map_and_start_tags() {
        let text = "#EXTM3U\n#EXT-X-TARGETDURATION:1\n\
            #EXT-X-KEY:METHOD=AES-128,URI=\"key.bin\",IV=0x000102030405060708090a0b0c0d0e0f\n\
            #EXT-X-MAP:URI=\"init.mp4\",BYTERANGE=\"720@0\"\n\
            #EXT-X-START:TIME-OFFSET=1.5\n\
            #EXTINF:1,\nseg.m4s\n";
        let ParsedPlaylist::Media(playlist) = parse_playlist(text, "http://h/x/i.m3u8").unwrap()
        else {
            panic!("expected media playlist");
        };
        let key = playlist.segments[0].key.as_ref().unwrap();
        assert_eq!(key.method, KeyMethod::Aes128);
        assert_eq!(key.uri, "http://h/x/key.bin");
        assert_eq!(key.iv.unwrap()[0], 0);
        assert_eq!(key.iv.unwrap()[15], 15);
        let init = playlist.segments[0].init_section.as_ref().unwrap();
        assert_eq!(init.url, "http://h/x/init.mp4");
        assert_eq!(init.byterange, Some((720, 0)));
        assert_eq!(playlist.start_time_offset, Some(1.5));
    }

    #[test]
    fn resolves_relative_urls_like_ffmpeg() {
        assert_eq!(
            resolve_url("http://h:8080/a/b/index.m3u8", "seg.ts"),
            "http://h:8080/a/b/seg.ts"
        );
        assert_eq!(
            resolve_url("http://h/a/index.m3u8", "/abs/seg.ts"),
            "http://h/abs/seg.ts"
        );
        assert_eq!(
            resolve_url("http://h/a/index.m3u8", "//cdn/x.ts"),
            "http://cdn/x.ts"
        );
        assert_eq!(
            resolve_url("http://h/a/index.m3u8", "https://cdn/x.ts"),
            "https://cdn/x.ts"
        );
        assert_eq!(
            resolve_url("http://h/a/index.m3u8", "../b/./seg.ts?sig=1"),
            "http://h/b/seg.ts?sig=1"
        );
        assert_eq!(
            resolve_url("/tmp/hls/index.m3u8", "seg.ts"),
            "/tmp/hls/seg.ts"
        );
    }

    #[test]
    fn rejects_a_playlist_without_the_header() {
        assert!(parse_playlist("#EXTINF:1,\nseg.ts\n", "http://h/i.m3u8").is_err());
    }

    #[test]
    fn short_extinf_is_clamped_like_ffmpeg() {
        let text = "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:0,\nseg.ts\n";
        let ParsedPlaylist::Media(playlist) = parse_playlist(text, "http://h/i.m3u8").unwrap()
        else {
            panic!("expected media playlist");
        };
        assert_eq!(playlist.segments[0].duration, AV_TIME_BASE / 1000);
    }
}
