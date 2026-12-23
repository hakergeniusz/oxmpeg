// iTunes/QuickTime metadata tag mapping shared by the MP4 muxer and demuxer.
//
// The atom -> key names come from mov_read_udta_string() in FFmpeg's mov.c;
// the write order and the atoms written by the muxer come from
// mov_write_ilst_tag() in movenc.c.

/// How an `ilst` tag payload is interpreted on demux.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagKind {
    /// Text or number carried in a `data` box.
    Text,
    /// One-byte integer in the first payload byte
    /// (`mov_metadata_int8_no_padding()`).
    Int8,
    /// Four-byte integer in the last payload byte
    /// (`mov_metadata_int8_bypass_padding()`).
    Int8Bypass,
    /// `trkn`/`disk`: u16 current number at offset 2, total at offset 4
    /// (`mov_metadata_track_or_disc_number()`).
    TrackDisc,
}

/// Metadata key and payload kind for a `udta`/`ilst` tag atom, mirroring the
/// switch in `mov_read_udta_string()`.
pub fn tag_info(atom: &[u8; 4]) -> Option<(&'static str, TagKind)> {
    use TagKind::*;
    Some(match atom {
        b"aART" => ("album_artist", Text),
        b"akID" => ("account_type", Int8),
        b"apID" => ("account_id", Text),
        b"catg" => ("category", Text),
        b"cpil" => ("compilation", Int8),
        b"cprt" => ("copyright", Text),
        b"desc" => ("description", Text),
        b"disk" => ("disc", TrackDisc),
        b"egid" => ("episode_uid", Int8),
        b"hdvd" => ("hd_video", Int8),
        b"keyw" => ("keywords", Text),
        b"ldes" => ("synopsis", Text),
        b"manu" => ("make", Text),
        b"modl" => ("model", Text),
        b"name" => ("name", Text),
        b"pcst" => ("podcast", Int8),
        b"pgap" => ("gapless_playback", Int8),
        b"purd" => ("purchase_date", Text),
        b"rtng" => ("rating", Int8),
        b"soaa" => ("sort_album_artist", Text),
        b"soal" => ("sort_album", Text),
        b"soar" => ("sort_artist", Text),
        b"soco" => ("sort_composer", Text),
        b"sonm" => ("sort_name", Text),
        b"sosn" => ("sort_show", Text),
        b"stik" => ("media_type", Int8),
        b"trkn" => ("track", TrackDisc),
        b"tven" => ("episode_id", Text),
        b"tves" => ("episode_sort", Int8Bypass),
        b"tvnn" => ("network", Text),
        b"tvsh" => ("show", Text),
        b"tvsn" => ("season_number", Int8Bypass),
        b"\xa9ART" | b"\xa9aut" => ("artist", Text),
        b"\xa9PRD" | b"\xa9prd" => ("producer", Text),
        b"\xa9alb" => ("album", Text),
        b"\xa9chp" => ("chapter", Text),
        b"\xa9cmt" | b"\xa9inf" => ("comment", Text),
        b"\xa9com" | b"\xa9wrt" => ("composer", Text),
        b"\xa9cpy" => ("copyright", Text),
        b"\xa9day" => ("date", Text),
        b"\xa9dir" => ("director", Text),
        b"\xa9dis" => ("disclaimer", Text),
        b"\xa9ed1" => ("edit_date", Text),
        b"\xa9enc" | b"\xa9swr" | b"\xa9too" => ("encoder", Text),
        b"\xa9fmt" => ("original_format", Text),
        b"\xa9gen" => ("genre", Text),
        b"\xa9grp" => ("grouping", Text),
        b"\xa9hst" => ("host_computer", Text),
        b"\xa9lyr" => ("lyrics", Text),
        b"\xa9mak" => ("make", Text),
        b"\xa9mod" => ("model", Text),
        b"\xa9nam" => ("title", Text),
        b"\xa9ope" => ("original_artist", Text),
        b"\xa9prf" => ("performers", Text),
        b"\xa9req" => ("playback_requirements", Text),
        b"\xa9src" => ("original_source", Text),
        b"\xa9st3" => ("subtitle", Text),
        b"\xa9trk" => ("track", Text),
        b"\xa9url" => ("URL", Text),
        b"\xa9wrn" => ("warning", Text),
        b"\xa9xyz" => ("location", Text),
        _ => return None,
    })
}

/// Text tags the muxer writes into `ilst`, in movenc.c order.
pub const MUX_TEXT_TAGS: &[(&[u8; 4], &str)] = &[
    (b"\xa9nam", "title"),
    (b"\xa9ART", "artist"),
    (b"aART", "album_artist"),
    (b"\xa9wrt", "composer"),
    (b"\xa9alb", "album"),
    (b"\xa9day", "date"),
    (b"\xa9too", "encoding_tool"),
    (b"\xa9cmt", "comment"),
    (b"\xa9gen", "genre"),
    (b"cprt", "copyright"),
    (b"\xa9grp", "grouping"),
    (b"\xa9lyr", "lyrics"),
    (b"desc", "description"),
    (b"ldes", "synopsis"),
    (b"tvsh", "show"),
    (b"tven", "episode_id"),
    (b"tvnn", "network"),
    (b"keyw", "keywords"),
];

/// One-byte integer tags the muxer writes (`mov_write_int8_metadata(..., 1)`).
pub const MUX_INT8_TAGS: &[(&[u8; 4], &str)] = &[
    (b"stik", "media_type"),
    (b"hdvd", "hd_video"),
    (b"pgap", "gapless_playback"),
    (b"cpil", "compilation"),
];

/// Four-byte integer tags the muxer writes (`mov_write_int8_metadata(..., 4)`).
pub const MUX_INT32_TAGS: &[(&[u8; 4], &str)] =
    &[(b"tves", "episode_sort"), (b"tvsn", "season_number")];
