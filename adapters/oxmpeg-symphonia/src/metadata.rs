use oxmpeg_core::metadata::Metadata;
use symphonia::core::meta::{MetadataRevision, StandardTag};

/// Convert symphonia metadata to oxmpeg Metadata.
pub fn convert_metadata(revision: &MetadataRevision) -> Metadata {
    let mut metadata = Metadata::new();

    for tag in &revision.media.tags {
        let key = tag.std.as_ref().and_then(standard_tag_to_ffmpeg_key);

        if let Some(key) = key {
            metadata.set(key, tag.raw.value.to_string());
        } else if !tag.raw.key.is_empty() {
            metadata.set(&tag.raw.key, tag.raw.value.to_string());
        }
    }

    metadata
}

/// Map symphonia StandardTag to FFmpeg metadata key names.
fn standard_tag_to_ffmpeg_key(key: &StandardTag) -> Option<&'static str> {
    match key {
        StandardTag::Album(_) => Some("album"),
        StandardTag::AlbumArtist(_) => Some("album_artist"),
        StandardTag::Artist(_) => Some("artist"),
        StandardTag::Comment(_) => Some("comment"),
        StandardTag::Composer(_) => Some("composer"),
        StandardTag::Copyright(_) => Some("copyright"),
        StandardTag::RecordingDate(_)
        | StandardTag::ReleaseDate(_)
        | StandardTag::RecordingYear(_)
        | StandardTag::ReleaseYear(_) => Some("date"),
        StandardTag::DiscNumber(_) => Some("disc"),
        StandardTag::DiscTotal(_) => Some("disc"),
        StandardTag::Genre(_) => Some("genre"),
        StandardTag::Language(_) => Some("language"),
        StandardTag::Performer(_) => Some("performer"),
        StandardTag::TrackNumber(_) => Some("track"),
        StandardTag::TrackTitle(_) => Some("title"),
        StandardTag::TrackTotal(_) => Some("track"),
        StandardTag::Encoder(_) => Some("encoder"),
        StandardTag::EncodedBy(_) => Some("encoded_by"),
        StandardTag::Lyrics(_) => Some("lyrics"),
        StandardTag::Bpm(_) => Some("TBPM"),
        StandardTag::Description(_) => Some("description"),
        _ => None,
    }
}
