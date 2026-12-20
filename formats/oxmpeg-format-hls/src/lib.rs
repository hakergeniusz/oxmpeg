#![forbid(unsafe_code)]
//! Apple HTTP Live Streaming (HLS) demuxer.
//!
//! Ported from FFmpeg's `libavformat/hls.c` (RFC 8216): the playlist is
//! parsed into variants or segments, the first variant of a Master Playlist
//! is followed, and each Media Playlist segment is opened in order through the
//! registered protocols and demuxed as one continuous stream.
//!
//! Fibre to the home:
//!  - `playlist.rs` - playlist text parsing, tags and relative URL resolution
//!  - `demuxer.rs` - segment sequencing, stream mapping, timestamp stitching

mod demuxer;
mod playlist;

// Link the MPEG-TS demuxer registration: HLS segments are usually TS and are
// demuxed through the format registry.
use oxmpeg_format_mpegts_demux as _;

pub use demuxer::HlsDemuxer;
pub use playlist::{
    AV_TIME_BASE, InitSection, KeyInfo, KeyMethod, MasterPlaylist, MediaPlaylist, ParsedPlaylist,
    PlaylistType, Rendition, Segment, Variant, parse_playlist, resolve_url,
};
