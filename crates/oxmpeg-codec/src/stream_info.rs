// Codec parameter probing for formats whose header is incomplete.
//
// FFmpeg's avformat_find_stream_info() opens each stream's decoder and feeds
// it packets so that fields missing from the container header (dimensions,
// sample rate, channel count, pixel format) are filled in from the elementary
// stream itself (libavformat/demux.c). The parsers and decoders that do the
// actual inspection live in the codec libraries, so this module keeps the
// same split: the format layer drives the packet loop, and codec crates
// register a probe for the codecs they can inspect, exactly like decoders and
// demuxers register through inventory.

use oxmpeg_core::codec_id::CodecId;

use crate::decoder::CodecParameters;

/// Extracts codec parameters from coded packets.
///
/// Implementations are registered with `inventory` by codec crates.
pub trait StreamInfoProbe: Send + Sync {
    /// Codec this probe inspects.
    fn codec_id(&self) -> CodecId;

    /// Update `params` from one packet payload.
    ///
    /// `params.extradata` is the stream's current extradata and may be used to
    /// interpret the packet framing (e.g. avcC length prefixes). Returns true
    /// when a parameter changed.
    fn probe(&self, params: &mut CodecParameters, data: &[u8]) -> bool;
}

inventory::collect!(&'static dyn StreamInfoProbe);

/// Find the probe registered for `codec_id`.
pub fn find_stream_info_probe(codec_id: CodecId) -> Option<&'static dyn StreamInfoProbe> {
    inventory::iter::<&'static dyn StreamInfoProbe>()
        .find(|probe| probe.codec_id() == codec_id)
        .copied()
}

/// Probe one packet for stream parameters.
///
/// Returns true when a parameter changed. Does nothing when no probe is
/// registered for the packet's codec.
pub fn probe_stream_info(params: &mut CodecParameters, data: &[u8]) -> bool {
    match find_stream_info_probe(params.codec_id) {
        Some(probe) => probe.probe(params, data),
        None => false,
    }
}
