use bitflags::bitflags;

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::packet::Packet;

use oxmpeg_codec::bitstream_filter::{
    BitstreamFilter, create_initialized_bitstream_filter,
    create_initialized_bitstream_filter_with_options,
};
use oxmpeg_codec::decoder::CodecParameters;

use crate::demuxer::{Chapter, Program, Stream};
use crate::io::BufferedIo;

bitflags! {
    /// Output format flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct OutputFormatFlags: u32 {
        const NOFILE        = 1 << 0;
        const NEEDNUMBER    = 1 << 1;
        const GLOBALHEADER  = 1 << 6;
        const NOTIMESTAMPS  = 1 << 7;
        const VARIABLE_FPS  = 1 << 10;
        const NODIMENSIONS  = 1 << 11;
        const NOSTREAMS     = 1 << 12;
        const TS_NONSTRICT  = 1 << 17;
        const TS_NEGATIVE   = 1 << 18;
    }
}

/// Muxer trait — the main abstraction for all muxers.
pub trait Muxer: Send {
    /// Write the file header.
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()>;

    /// Write a single packet.
    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()>;

    /// Write the file trailer (finalize).
    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()>;

    /// Set a muxer-private option, mirroring FFmpeg's `av_opt_set()` on the
    /// muxer's private context (e.g. `movflags=+faststart` for the MP4 muxer,
    /// the `movflags` AVOption declared in `movenc.c`).
    ///
    /// Additive default: a no-op, so every existing muxer compiles unchanged.
    /// Muxers that expose options override this and apply the value before
    /// [`Muxer::write_header`] runs.
    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        let _ = (key, value);
        Ok(())
    }

    /// Set a container-level metadata tag (FFmpeg's `-metadata key=value`,
    /// stored in `AVFormatContext->metadata`).
    ///
    /// Additive default: a no-op, so every existing muxer compiles unchanged.
    /// Muxers that write tags override this and apply the value before
    /// [`Muxer::write_header`] runs.
    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        let _ = (key, value);
        Ok(())
    }

    /// Set the chapters to write (FFmpeg's `AVFormatContext->chapters`, filled
    /// by the `-map_chapters` mapping before `avformat_write_header()`).
    ///
    /// Additive default: a no-op, so every existing muxer compiles unchanged.
    /// Muxers that write chapters override this and store them until the
    /// header or trailer emits them; the Matroska muxer writes them in the
    /// trailer, exactly like FFmpeg's `mkv_write_chapters()`.
    fn set_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
        let _ = chapters;
        Ok(())
    }

    /// Set the URL the output was opened with (FFmpeg's
    /// `AVFormatContext->url`).
    ///
    /// Multi-file muxers derive the location of their child files from it
    /// (the HLS muxer writes segments next to the playlist, and the DASH
    /// muxer writes segments next to the MPD). Additive default: a no-op, so
    /// single-file muxers ignore it.
    fn set_output_url(&mut self, _url: &str) -> Result<()> {
        Ok(())
    }

    /// Set the programs to write (FFmpeg's `AVFormatContext->programs`, filled
    /// from the input programs / stream mapping before
    /// `avformat_write_header()`).
    ///
    /// Additive default: a no-op, so every existing muxer compiles unchanged.
    /// Muxers that emit program information override this. FFmpeg reads
    /// programs at header time, so call it before [`Muxer::write_header`];
    /// the MPEG-TS muxer emits its PSI lazily and therefore also accepts
    /// programs until the first packet is written.
    ///
    /// An empty slice means "no program metadata": the muxer derives its
    /// default program from the output streams, exactly as before.
    fn set_programs(&mut self, programs: &[Program]) -> Result<()> {
        let _ = programs;
        Ok(())
    }

    /// The option key/value pairs currently applied to this muxer. Used for
    /// introspection and validation; FFmpeg exposes the equivalent through
    /// `av_opt_next()` on the muxer's private context.
    ///
    /// Additive default: empty, since the default [`Muxer::set_option`] stores
    /// nothing. Muxers that override `set_option` may override this too.
    fn options(&self) -> &[(String, String)] {
        &[]
    }

    /// Names of the per-stream bitstream filters FFmpeg applies before muxing
    /// (e.g. `h264_mp4toannexb`, `vp9_superframe`, `aac_adtstoasc`).
    ///
    /// Additive default: an empty slice, so every existing muxer compiles
    /// unchanged. Use [`create_bitstream_filters`] to instantiate the chain and
    /// [`apply_filters`] to run packets through it before `write_packet()`.
    fn bitstream_filters(&self) -> &'static [&'static str] {
        &[]
    }

    /// Names and private options of the per-stream bitstream filters FFmpeg
    /// applies before muxing (e.g. IVF attaches `av1_metadata` with
    /// `td=insert`).
    ///
    /// When non-empty, this takes precedence over [`Muxer::bitstream_filters`].
    /// Each entry is `(filter_name, &[(key, value), ...])`, mirroring FFmpeg's
    /// `ff_stream_add_bitstream_filter()` and the option syntax accepted by
    /// `av_bsf_list_parse_str()`.
    ///
    /// Additive default: an empty slice, so muxers that only need name-only
    /// filters keep using [`Muxer::bitstream_filters`].
    fn bitstream_filter_specs(
        &self,
    ) -> &'static [(&'static str, &'static [(&'static str, &'static str)])] {
        &[]
    }
}

/// Instantiate and initialize the bitstream filter chain declared by a muxer
/// for a stream. Mirrors FFmpeg's per-stream BSF list built in
/// `avformat_write_header()` via `av_bsf_list_parse_str()` / `av_bsf_init()`.
pub fn create_bitstream_filters(
    names: &[&str],
    params: &CodecParameters,
) -> Result<Vec<Box<dyn BitstreamFilter>>> {
    names
        .iter()
        .map(|name| create_initialized_bitstream_filter(name, params))
        .collect()
}

/// Instantiate and initialize a bitstream filter chain declared by a muxer,
/// including per-filter private options.
///
/// This mirrors FFmpeg's `ff_stream_add_bitstream_filter(name, args)` / the
/// `name=key=value` syntax parsed by `av_bsf_list_parse_str()`.
pub fn create_bitstream_filters_with_specs(
    specs: &[(&'static str, &'static [(&'static str, &'static str)])],
    params: &CodecParameters,
) -> Result<Vec<Box<dyn BitstreamFilter>>> {
    specs
        .iter()
        .map(|(name, options)| {
            let options: Vec<(String, String)> = options
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            create_initialized_bitstream_filter_with_options(name, params, &options)
        })
        .collect()
}

/// Run a packet through an initialized bitstream filter chain. Each filter may
/// emit zero or more packets; every output is fed to the next filter, and the
/// final packets are ready for [`Muxer::write_packet`].
///
/// An empty output stops the chain early (a filter that buffers or drops the
/// packet produces nothing for this call, matching FFmpeg's `EAGAIN`).
pub fn apply_filters(
    filters: &mut [Box<dyn BitstreamFilter>],
    packet: &Packet,
) -> Result<Vec<Packet>> {
    let mut packets = vec![packet.clone()];
    for filter in filters.iter_mut() {
        let mut next = Vec::new();
        for pkt in &packets {
            next.extend(filter.filter(pkt)?);
        }
        packets = next;
        if packets.is_empty() {
            break;
        }
    }
    Ok(packets)
}

/// Descriptor for an output format.
#[derive(Debug, Clone)]
pub struct OutputFormatDescriptor {
    pub name: &'static str,
    pub long_name: &'static str,
    pub extensions: &'static str,
    pub mime_types: &'static str,
    pub flags: OutputFormatFlags,
    pub audio_codec: CodecId,
    pub video_codec: CodecId,
    /// Default subtitle codec (FFmpeg's `AVOutputFormat.subtitle_codec`).
    pub subtitle_codec: CodecId,
}

#[cfg(test)]
mod tests {
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::error::Error;
    use oxmpeg_core::media_type::MediaType;

    use oxmpeg_codec::bitstream_filter::{BitstreamFilterDescriptor, BitstreamFilterFactory};

    use super::*;

    struct TestMuxer;

    impl Muxer for TestMuxer {
        fn write_header(&mut self, _io: &mut BufferedIo, _streams: &[Stream]) -> Result<()> {
            Ok(())
        }

        fn write_packet(&mut self, _io: &mut BufferedIo, _packet: &Packet) -> Result<()> {
            Ok(())
        }

        fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
            Ok(())
        }
    }

    /// Replace the packet payload with a single tag byte.
    struct TagFilter(u8);

    impl BitstreamFilter for TagFilter {
        fn filter(&mut self, packet: &Packet) -> Result<Vec<Packet>> {
            let mut out = packet.clone();
            out.data = Buffer::from_slice(&[self.0]);
            Ok(vec![out])
        }

        fn flush(&mut self) -> Result<Vec<Packet>> {
            Ok(Vec::new())
        }
    }

    /// Emit nothing, like a filter that buffers the packet for later.
    struct DropFilter;

    impl BitstreamFilter for DropFilter {
        fn filter(&mut self, _packet: &Packet) -> Result<Vec<Packet>> {
            Ok(Vec::new())
        }

        fn flush(&mut self) -> Result<Vec<Packet>> {
            Ok(Vec::new())
        }
    }

    struct TagFactory;

    static TAG_DESC: BitstreamFilterDescriptor = BitstreamFilterDescriptor {
        name: "test_tag_bsf",
        long_name: "test tagging filter",
        codec_id: CodecId::Vp9,
        priority: 1,
    };

    impl BitstreamFilterFactory for TagFactory {
        fn descriptor(&self) -> &BitstreamFilterDescriptor {
            &TAG_DESC
        }

        fn create(&self) -> Result<Box<dyn BitstreamFilter>> {
            Ok(Box::new(TagFilter(7)))
        }
    }

    inventory::submit!(&TagFactory as &'static dyn BitstreamFilterFactory);

    fn vp9_params() -> CodecParameters {
        CodecParameters::new(CodecId::Vp9, MediaType::Video)
    }

    /// Records option/metadata calls so tests can assert values and ordering.
    #[derive(Default)]
    struct RecordingMuxer {
        calls: Vec<String>,
    }

    impl Muxer for RecordingMuxer {
        fn write_header(&mut self, _io: &mut BufferedIo, _streams: &[Stream]) -> Result<()> {
            self.calls.push("header".into());
            Ok(())
        }

        fn write_packet(&mut self, _io: &mut BufferedIo, _packet: &Packet) -> Result<()> {
            Ok(())
        }

        fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
            Ok(())
        }

        fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
            self.calls.push(format!("option:{key}={value}"));
            Ok(())
        }

        fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
            self.calls.push(format!("metadata:{key}={value}"));
            Ok(())
        }
    }

    #[test]
    fn muxer_default_has_no_bitstream_filters() {
        let muxer = TestMuxer;
        assert!(muxer.bitstream_filters().is_empty());
    }

    #[test]
    fn option_and_metadata_hooks_default_to_noop() {
        let mut muxer = TestMuxer;
        assert!(muxer.set_option("movflags", "+faststart").is_ok());
        assert!(muxer.set_metadata("title", "Example").is_ok());
        assert!(muxer.options().is_empty());
    }

    #[test]
    fn muxer_can_override_option_and_metadata_hooks() {
        let mut muxer = RecordingMuxer::default();
        muxer.set_option("movflags", "+faststart").unwrap();
        muxer.set_metadata("title", "Example").unwrap();
        assert_eq!(
            muxer.calls,
            vec!["option:movflags=+faststart", "metadata:title=Example"]
        );
    }

    #[test]
    fn empty_chain_passes_packet_through_unchanged() {
        let packet = Packet::from_slice(&[1, 2, 3]);
        let mut filters: Vec<Box<dyn BitstreamFilter>> = Vec::new();
        let out = apply_filters(&mut filters, &packet).expect("empty filter chain");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), packet.data.data());
    }

    #[test]
    fn apply_filters_feeds_each_output_to_the_next_filter() {
        let packet = Packet::from_slice(&[1, 2, 3]);
        let mut filters: Vec<Box<dyn BitstreamFilter>> =
            vec![Box::new(TagFilter(1)), Box::new(TagFilter(2))];
        let out = apply_filters(&mut filters, &packet).expect("two-stage chain");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data.data(), &[2]);

        // A filter that emits nothing terminates the chain.
        let mut filters: Vec<Box<dyn BitstreamFilter>> =
            vec![Box::new(DropFilter), Box::new(TagFilter(3))];
        assert!(
            apply_filters(&mut filters, &packet)
                .expect("dropping chain")
                .is_empty()
        );
    }

    #[test]
    fn create_bitstream_filters_uses_registry_and_validates_names() {
        let filters = create_bitstream_filters(&["test_tag_bsf"], &vp9_params()).expect("chain");
        assert_eq!(filters.len(), 1);

        assert_eq!(
            create_bitstream_filters(&["no_such_bsf"], &vp9_params()).err(),
            Some(Error::FilterNotFound)
        );
        assert_eq!(
            create_bitstream_filters(
                &["test_tag_bsf"],
                &CodecParameters::new(CodecId::H264, MediaType::Video)
            )
            .err(),
            Some(Error::InvalidArgument)
        );
        assert!(
            create_bitstream_filters(&[], &vp9_params())
                .expect("empty names")
                .is_empty()
        );
    }
}
