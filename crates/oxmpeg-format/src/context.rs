use std::collections::VecDeque;

use oxmpeg_codec::bitstream_filter::BitstreamFilter;
use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_codec::stream_info::{find_stream_info_probe, probe_stream_info};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use tracing::debug;

use crate::demuxer::{
    Chapter, Demuxer, ProbeData, Program, ProgramEvent, SeekFlags, Stream, compute_chapters_end,
};
use crate::io::{BufferedIo, Interrupt};
use crate::muxer::{
    Muxer, apply_filters, create_bitstream_filters, create_bitstream_filters_with_specs,
};
use crate::protocol::{ProtocolFlags, open_url};
use crate::registry;

/// Maximum number of packets read to discover stream parameters.
///
/// FFmpeg's probe loop is bounded by `probesize` (5 MB by default) and by the
/// per-stream analysis duration; a packet cap keeps the work bounded for
/// dense streams too.
const MAX_STREAM_INFO_PACKETS: usize = 32;

/// Default probe size in bytes, matching FFmpeg's `probesize` default.
const STREAM_INFO_PROBESIZE: usize = 5_000_000;

/// Whether `params` already carries the parameters `find_stream_info()`
/// looks for.
///
/// Mirrors FFmpeg's `has_codec_parameters()` (libavformat/demux.c) without the
/// decoder-dependent checks (sample format, frame size), which this
/// implementation has no open decoder to perform.
fn has_codec_parameters(params: &CodecParameters) -> bool {
    if params.codec_id == CodecId::None && params.media_type != MediaType::Data {
        return false;
    }
    match params.media_type {
        MediaType::Audio => params.sample_rate > 0 && params.channel_layout.nb_channels > 0,
        MediaType::Video => params.width > 0,
        _ => true,
    }
}

/// High-level input context — wraps demuxer + I/O for easy demuxing.
pub struct InputContext {
    demuxer: Box<dyn Demuxer>,
    io: BufferedIo,
    /// Name of the demuxer selected by probing, used to annotate errors.
    format_name: &'static str,
    pub streams: Vec<Stream>,
    pub metadata: Metadata,
    pub duration: i64,
    pub start_time: i64,
    /// Chapters declared by the container.
    pub chapters: Vec<Chapter>,
    /// Programs declared by the container.
    pub programs: Vec<Program>,
    /// Packets read while probing, replayed by [`Self::read_packet`].
    buffered_packets: VecDeque<Packet>,
    /// Whether [`Self::find_stream_info`] already ran.
    stream_info_found: bool,
    /// Whether [`Self::close`] already ran, so `read_close` is called once.
    closed: bool,
}

impl InputContext {
    /// Open a file (or URL) and auto-detect the format.
    ///
    /// `-` and `pipe:0` read from stdin; see [`open_url`].
    pub fn open(path: &str) -> Result<Self> {
        Self::open_inner(path, None, &[], None)
    }

    /// Open a file with an interrupt handle installed before probing and
    /// header parsing, mirroring FFmpeg setting
    /// `AVFormatContext::interrupt_callback` before `avformat_open_input()`.
    pub fn open_with_interrupt(path: &str, interrupt: Interrupt) -> Result<Self> {
        Self::open_inner(path, None, &[], Some(interrupt))
    }

    /// Open a file with demuxer-private options (no explicit format), e.g.
    /// `subfps` for the MicroDVD demuxer.
    pub fn open_with_options(path: &str, options: &[(&str, &str)]) -> Result<Self> {
        Self::open_inner(path, None, options, None)
    }

    /// Like [`Self::open_with_options`], with an interrupt handle installed
    /// before probing and header parsing.
    pub fn open_with_options_and_interrupt(
        path: &str,
        options: &[(&str, &str)],
        interrupt: Interrupt,
    ) -> Result<Self> {
        Self::open_inner(path, None, options, Some(interrupt))
    }

    /// Open a file with an explicit demuxer name and private options,
    /// mirroring FFmpeg's `-f <format>` plus the demuxer's AVOptions
    /// (e.g. `pixel_format`, `video_size` and `framerate` for rawvideo).
    ///
    /// With an explicit format no probe data is read, so this also works on
    /// inputs whose first bytes must not be consumed before the header
    /// (including pipes, e.g. rawvideo from stdin via `-` or `pipe:0`).
    pub fn open_with_format(
        path: &str,
        format_name: &str,
        options: &[(&str, &str)],
    ) -> Result<Self> {
        Self::open_inner(path, Some(format_name), options, None)
    }

    /// Like [`Self::open_with_format`], with an interrupt handle installed
    /// before the header is read.
    pub fn open_with_format_and_interrupt(
        path: &str,
        format_name: &str,
        options: &[(&str, &str)],
        interrupt: Interrupt,
    ) -> Result<Self> {
        Self::open_inner(path, Some(format_name), options, Some(interrupt))
    }

    fn open_inner(
        path: &str,
        format_name: Option<&str>,
        options: &[(&str, &str)],
        interrupt: Option<Interrupt>,
    ) -> Result<Self> {
        let source = open_url(path, ProtocolFlags::READ)?;
        let mut io = BufferedIo::new(source);
        io.set_name(path);
        if let Some(interrupt) = interrupt {
            io.set_interrupt(interrupt);
        }

        let factory = match format_name {
            Some(name) => registry::find_demuxer_by_name(name).ok_or_else(|| {
                Error::DemuxerNotFound.with_context(format!("could not find demuxer '{name}'"))
            })?,
            None => {
                // Read probe data (up to 4096 bytes; the file may be smaller and a
                // pipe has no size at all).
                let file_size = io.size().unwrap_or(0);
                let probe_size = if file_size > 0 {
                    file_size.min(4096) as usize
                } else {
                    4096
                };
                let probe_buf = io
                    .read_up_to(probe_size)
                    .map_err(|e| e.with_context(format!("failed to read '{path}'")))?;
                if io.is_seekable() {
                    io.seek(0)
                        .map_err(|e| e.with_context(format!("failed to rewind '{path}'")))?;
                } else {
                    // A pipe cannot be rewound: put the probe bytes back in front of
                    // the buffered data, like FFmpeg probing into the AVIOContext
                    // buffer it later parses from.
                    io.prepend(&probe_buf);
                }

                let probe_data = ProbeData {
                    filename: path,
                    buf: &probe_buf,
                };

                registry::probe(&probe_data).ok_or_else(|| {
                    Error::DemuxerNotFound
                        .with_context(format!("could not detect format of '{path}'"))
                })?
            }
        };

        let format_name = factory.descriptor().name;

        let mut demuxer = factory
            .create()
            .map_err(|e| e.with_context(format!("failed to create {format_name} demuxer")))?;
        // Demuxers that follow references to other resources (HLS, concat)
        // resolve relative paths against the URL the input was opened from.
        demuxer.set_input_url(path);
        for (key, value) in options {
            demuxer.set_option(key, value)?;
        }
        let header = demuxer.read_header(&mut io).map_err(|e| {
            e.with_context(format!("failed to read {format_name} header from '{path}'"))
        })?;

        debug!(
            path,
            format = format_name,
            streams = header.streams.len(),
            "InputContext opened"
        );

        Ok(Self {
            demuxer,
            io,
            format_name,
            streams: header.streams,
            metadata: header.metadata,
            duration: header.duration,
            start_time: header.start_time,
            chapters: header.chapters,
            programs: header.programs,
            buffered_packets: VecDeque::new(),
            stream_info_found: false,
            closed: false,
        })
    }

    /// Name of the demuxer selected for this input (e.g. `"matroska"`).
    pub fn format_name(&self) -> &'static str {
        self.format_name
    }

    /// Close the input: run the demuxer's [`Demuxer::read_close`] once, then
    /// close the I/O context. Mirrors FFmpeg's `avformat_close_input()`.
    ///
    /// Idempotent: later calls after the first do nothing. Further reads
    /// after closing are not supported.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        // Set the flag first so a failing or re-entrant close cannot run the
        // demuxer's read_close twice.
        self.closed = true;
        let demux_result = self.demuxer.read_close(&mut self.io);
        // The I/O context is closed even when the demuxer cleanup failed,
        // like FFmpeg's avformat_close_input(), which ignores read_close's
        // return value and always closes the AVIOContext.
        let io_result = self.io.close();
        demux_result.and(io_result)
    }

    /// Read the next packet.
    pub fn read_packet(&mut self) -> Result<Packet> {
        if let Some(packet) = self.buffered_packets.pop_front() {
            return Ok(packet);
        }
        let res = self.demuxer.read_packet(&mut self.io).map_err(|e| {
            e.with_context_if_failure(format!("{}: failed to read packet", self.format_name))
        });
        self.sync_updated_streams();
        res
    }

    fn sync_updated_streams(&mut self) {
        if let Some(updated) = self.demuxer.updated_streams() {
            for (dst, src) in self.streams.iter_mut().zip(updated.iter()) {
                dst.sample_aspect_ratio = src.sample_aspect_ratio;
            }
        }
    }

    /// EPG events announced by the container, in the order they were seen.
    ///
    /// The demuxer fills this while reading: MPEG-TS parses EIT sections from
    /// PID 0x12, so events discovered after the header (for example during
    /// [`Self::read_packet`]) appear on later calls. Containers without an
    /// EPG return an empty slice.
    pub fn program_events(&self) -> &[ProgramEvent] {
        self.demuxer.program_events()
    }

    /// Whether any stream still lacks parameters that a registered codec
    /// probe could discover.
    ///
    /// Streams whose codec has no probe cannot be improved by reading packets
    /// and are not counted, so a fully described header never triggers extra
    /// reads.
    pub fn needs_stream_info(&self) -> bool {
        self.streams.iter().any(|stream| {
            !has_codec_parameters(&stream.codec_params)
                && find_stream_info_probe(stream.codec_params.codec_id).is_some()
        })
    }

    /// Read probe packets to discover stream parameters the container header
    /// did not provide, then replay them from a packet buffer.
    ///
    /// Mirrors FFmpeg's `avformat_find_stream_info()` (libavformat/demux.c):
    /// codec parameter discovery is delegated to the codec crates'
    /// [`StreamInfoProbe`](oxmpeg_codec::stream_info::StreamInfoProbe)
    /// implementations, and every packet read is buffered, so the demuxer is
    /// never rewound and the packets are returned again by
    /// [`Self::read_packet`]. FFmpeg buffers packets the same way by default
    /// (`AVFMT_FLAG_NOBUFFER` is off), which also makes this work for
    /// non-seekable input.
    ///
    /// No packet is read when every stream already has codec parameters;
    /// chapter end times are still filled, as FFmpeg does at the end of
    /// `avformat_find_stream_info()`.
    pub fn find_stream_info(&mut self) -> Result<()> {
        if self.stream_info_found {
            return Ok(());
        }

        if self.needs_stream_info() {
            let mut read_size = 0usize;
            let mut count = 0usize;
            while count < MAX_STREAM_INFO_PACKETS && read_size < STREAM_INFO_PROBESIZE {
                let packet = match self.demuxer.read_packet(&mut self.io) {
                    Ok(packet) => packet,
                    Err(Error::Eof) => break,
                    Err(err) => {
                        return Err(err.with_context_if_failure(format!(
                            "{}: failed to read packet while probing stream info",
                            self.format_name
                        )));
                    }
                };
                read_size += packet.data.size();
                count += 1;

                if let Some(stream) = self.streams.get_mut(packet.stream_index)
                    && !has_codec_parameters(&stream.codec_params)
                {
                    probe_stream_info(&mut stream.codec_params, packet.data.data());
                }

                self.buffered_packets.push_back(packet);
                if !self.needs_stream_info() {
                    break;
                }
            }
            self.sync_updated_streams();

            self.estimate_duration(read_size);
        }

        compute_chapters_end(&mut self.chapters, self.duration, self.start_time);
        self.stream_info_found = true;
        Ok(())
    }

    /// Fill a missing duration from the timestamps seen while probing.
    ///
    /// Mirrors the role of FFmpeg's `estimate_timings()`: the timestamp span
    /// of the probed packets is scaled by the fraction of the file they cover.
    /// Only runs when the container did not provide a duration.
    fn estimate_duration(&mut self, read_size: usize) {
        if self.duration > 0 || read_size == 0 {
            return;
        }
        let Ok(file_size) = self.io.size() else {
            return;
        };
        if file_size == 0 {
            return;
        }

        let mut first: Option<i64> = None;
        let mut last: Option<i64> = None;
        for packet in &self.buffered_packets {
            if packet.pts == NOPTS_VALUE && packet.dts == NOPTS_VALUE {
                continue;
            }
            let Some(stream) = self.streams.get(packet.stream_index) else {
                continue;
            };
            if stream.time_base.num <= 0 || stream.time_base.den <= 0 {
                continue;
            }
            let ts = if packet.pts != NOPTS_VALUE {
                packet.pts
            } else {
                packet.dts
            };
            let us = rescale_q(ts, stream.time_base, Rational::new(1, 1_000_000));
            first = Some(first.map_or(us, |f| f.min(us)));
            last = Some(last.map_or(us, |l| l.max(us)));
        }

        let (Some(first), Some(last)) = (first, last) else {
            return;
        };
        if last <= first {
            return;
        }
        let span = last - first;
        let estimate =
            (span as i128 * file_size as i128 / read_size as i128).min(i64::MAX as i128) as i64;
        self.duration = estimate.max(span);
    }

    /// Install a cancellation handle for blocking reads on this input.
    /// Reads return [`Error::Interrupted`] once the handle is cancelled.
    pub fn set_interrupt(&mut self, interrupt: Interrupt) {
        self.io.set_interrupt(interrupt);
    }

    /// Seek to a timestamp in the specified stream.
    ///
    /// Discards packets buffered by [`Self::find_stream_info`], like
    /// FFmpeg's `avformat_seek_file()` flushing the packet queue.
    pub fn seek(&mut self, stream_index: usize, timestamp: i64, flags: SeekFlags) -> Result<()> {
        self.buffered_packets.clear();
        self.demuxer
            .seek(&mut self.io, stream_index, timestamp, flags)
            .map_err(|e| {
                e.with_context_if_failure(format!(
                    "{}: failed to seek stream #{stream_index} to {timestamp}",
                    self.format_name
                ))
            })
    }

    /// File size when this input supports byte-based seeking, or `None`.
    ///
    /// Byte seeking needs a seekable source of known size and a demuxer that
    /// implements `SeekFlags::BYTE`; this mirrors the inputs for which
    /// ffplay auto-enables `seek_by_bytes`.
    pub fn byte_seek_size(&mut self) -> Option<u64> {
        if !self.io.is_seekable() {
            return None;
        }
        let size = self.io.size().ok()?;
        (size > 0 && self.demuxer.supports_byte_seek()).then_some(size)
    }

    /// Get a stream by index.
    pub fn stream(&self, index: usize) -> Option<&Stream> {
        self.streams.get(index)
    }

    /// Number of streams.
    pub fn nb_streams(&self) -> usize {
        self.streams.len()
    }
}

impl Drop for InputContext {
    fn drop(&mut self) {
        // FFmpeg runs read_close when the input is closed; dropping the
        // context is the Rust equivalent. Errors are ignored, like
        // avformat_close_input()'s void return.
        let _ = self.close();
    }
}

/// High-level output context — wraps muxer + I/O for easy muxing.
pub struct OutputContext {
    muxer: Box<dyn Muxer>,
    io: BufferedIo,
    /// Per-stream bitstream-filter chains, indexed by muxer stream index.
    /// Mirrors FFmpeg's `AVStream.internal->bsfc` list built from `-bsf`.
    bitstream_filters: Vec<(usize, Vec<Box<dyn BitstreamFilter>>)>,
}

impl OutputContext {
    /// Create an output file with the specified format.
    ///
    /// Equivalent to `create_with_options(path, format_name, streams, &[], &[])`:
    /// no muxer options or metadata are applied.
    pub fn create(path: &str, format_name: &str, streams: &[Stream]) -> Result<Self> {
        Self::create_with_options(path, format_name, streams, &[], &[])
    }

    /// Create an output file, applying muxer options and metadata before the
    /// header is written.
    ///
    /// This is the bridge for CLI flags such as `-movflags +faststart` and
    /// `-metadata key=value`: the pairs are forwarded to the muxer via
    /// [`Muxer::set_option`] / [`Muxer::set_metadata`] before
    /// [`Muxer::write_header`] runs, so the muxer can bake them into the header.
    pub fn create_with_options(
        path: &str,
        format_name: &str,
        streams: &[Stream],
        options: &[(String, String)],
        metadata: &[(String, String)],
    ) -> Result<Self> {
        let factory = registry::find_muxer_by_name(format_name).ok_or(Error::MuxerNotFound)?;
        let mut muxer = factory.create()?;
        muxer.set_output_url(path)?;
        let io = BufferedIo::new(open_url(path, ProtocolFlags::WRITE)?);
        Self::create_with_io_and_chapters(muxer, io, streams, options, metadata, &[], &[])
    }

    /// Create an output file with both muxer options and chapters.
    ///
    /// The CLI needs the two together: `-movflags +frag_keyframe` must reach
    /// the muxer through [`Muxer::set_option`] before `avformat_write_header()`
    /// while `-map_chapters` chapters are already known at the same point.
    pub fn create_with_options_and_chapters(
        path: &str,
        format_name: &str,
        streams: &[Stream],
        options: &[(String, String)],
        chapters: &[Chapter],
    ) -> Result<Self> {
        Self::create_with_options_metadata_and_chapters(
            path,
            format_name,
            streams,
            options,
            &[],
            chapters,
        )
    }

    /// Create an output file with muxer options, container metadata and
    /// chapters already available to the muxer.
    ///
    /// `-metadata key=value` entries without a stream specifier are forwarded
    /// through [`Muxer::set_metadata`] before the header is written (FFmpeg
    /// writes them into `AVFormatContext->metadata`), while chapters come
    /// from `-map_chapters` / the first input that has them.
    pub fn create_with_options_metadata_and_chapters(
        path: &str,
        format_name: &str,
        streams: &[Stream],
        options: &[(String, String)],
        metadata: &[(String, String)],
        chapters: &[Chapter],
    ) -> Result<Self> {
        let factory = registry::find_muxer_by_name(format_name).ok_or(Error::MuxerNotFound)?;
        let muxer = factory.create()?;
        let io = BufferedIo::new(open_url(path, ProtocolFlags::WRITE)?);
        Self::create_with_io_and_chapters(muxer, io, streams, options, metadata, chapters, &[])
    }

    /// Create an output file with chapters already available to the muxer.
    ///
    /// FFmpeg's `avformat_write_header()` reads `AVFormatContext->chapters`,
    /// so muxers that emit chapters in the header (Ogg writes them into the
    /// Vorbis-comment header) must receive them before the header is written.
    /// Trailer-based muxers (Matroska) accept them here as well.
    pub fn create_with_chapters(
        path: &str,
        format_name: &str,
        streams: &[Stream],
        chapters: &[Chapter],
    ) -> Result<Self> {
        let factory = registry::find_muxer_by_name(format_name).ok_or(Error::MuxerNotFound)?;
        let mut muxer = factory.create()?;
        muxer.set_output_url(path)?;
        let io = BufferedIo::new(open_url(path, ProtocolFlags::WRITE)?);
        Self::create_with_io_and_chapters(muxer, io, streams, &[], &[], chapters, &[])
    }

    /// Create an output file with global metadata and chapters applied before
    /// the header is written (FFmpeg's `AVFormatContext->metadata` and
    /// `->chapters` are both read by `avformat_write_header()`).
    ///
    /// Used by the CLI to import metadata from another input
    /// (`-map_metadata`) and by metadata-only muxers such as `ffmetadata`,
    /// which write both in the trailer.
    pub fn create_with_metadata_and_chapters(
        path: &str,
        format_name: &str,
        streams: &[Stream],
        metadata: &[(String, String)],
        chapters: &[Chapter],
    ) -> Result<Self> {
        Self::create_with_options_metadata_and_chapters(
            path,
            format_name,
            streams,
            &[],
            metadata,
            chapters,
        )
    }

    /// Create an output file with programs already available to the muxer.
    ///
    /// FFmpeg's `avformat_write_header()` reads `AVFormatContext->programs`,
    /// so muxers that write program tables in the header (MPEG-TS PAT/PMT)
    /// must receive them before the header is written.
    pub fn create_with_programs(
        path: &str,
        format_name: &str,
        streams: &[Stream],
        programs: &[Program],
    ) -> Result<Self> {
        let factory = registry::find_muxer_by_name(format_name).ok_or(Error::MuxerNotFound)?;
        let mut muxer = factory.create()?;
        muxer.set_output_url(path)?;
        let io = BufferedIo::new(open_url(path, ProtocolFlags::WRITE)?);
        Self::create_with_io_and_chapters(muxer, io, streams, &[], &[], &[], programs)
    }

    /// Shared creation path: push options/metadata/chapters/programs into the
    /// muxer, then write the header. Kept separate so tests can exercise the
    /// ordering without touching the filesystem or the inventory registry.
    fn create_with_io_and_chapters(
        mut muxer: Box<dyn Muxer>,
        mut io: BufferedIo,
        streams: &[Stream],
        options: &[(String, String)],
        metadata: &[(String, String)],
        chapters: &[Chapter],
        programs: &[Program],
    ) -> Result<Self> {
        for (key, value) in options {
            muxer.set_option(key, value)?;
        }
        for (key, value) in metadata {
            muxer.set_metadata(key, value)?;
        }
        if !chapters.is_empty() {
            muxer.set_chapters(chapters)?;
        }
        if !programs.is_empty() {
            muxer.set_programs(programs)?;
        }
        muxer.write_header(&mut io, streams)?;
        let mut ctx = Self {
            muxer,
            io,
            bitstream_filters: Vec::new(),
        };
        // Attach the bitstream filters the muxer declares for its first stream,
        // mirroring FFmpeg's per-stream BSF list built in avformat_write_header()
        // (e.g. ivf_init attaching vp9_superframe for VP9 and av1_metadata with
        // td=insert for AV1).
        if let Some(stream) = streams.first() {
            let specs = ctx.muxer.bitstream_filter_specs();
            if !specs.is_empty() {
                let filters = create_bitstream_filters_with_specs(specs, &stream.codec_params)?;
                ctx.add_bitstream_filters(0, filters);
            } else {
                let names = ctx.muxer.bitstream_filters();
                if !names.is_empty() {
                    let filters = create_bitstream_filters(names, &stream.codec_params)?;
                    ctx.add_bitstream_filters(0, filters);
                }
            }
        }
        Ok(ctx)
    }

    /// Forward a single muxer option to the underlying muxer. Only effective
    /// before the header is written; use [`Self::create_with_options`] to apply
    /// options at creation time.
    pub fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        self.muxer.set_option(key, value)
    }

    /// Forward a single metadata tag to the underlying muxer. Only effective
    /// before the header is written; use [`Self::create_with_options`] to apply
    /// metadata at creation time.
    pub fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        self.muxer.set_metadata(key, value)
    }

    /// Forward chapters to the underlying muxer. Muxers that emit chapters in
    /// their trailer (Matroska) accept them any time before [`Self::finish`];
    /// muxers that need them in the header must receive them before the
    /// header is written (FFmpeg's `avformat_write_header()` reads
    /// `AVFormatContext->chapters`).
    pub fn set_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
        self.muxer.set_chapters(chapters)
    }

    /// Forward programs to the underlying muxer. Must be called before the
    /// header is written for muxers that emit program tables in the header;
    /// the MPEG-TS muxer emits its PSI lazily and accepts them until the first
    /// packet.
    pub fn set_programs(&mut self, programs: &[Program]) -> Result<()> {
        self.muxer.set_programs(programs)
    }

    /// Attach an initialized bitstream-filter chain to a muxer stream.
    ///
    /// Every packet written for `stream_index` is passed through the chain
    /// before it reaches the muxer, mirroring FFmpeg's per-stream BSF list in
    /// `mux.c`. Call it before the first [`Self::write_packet`].
    pub fn add_bitstream_filters(
        &mut self,
        stream_index: usize,
        filters: Vec<Box<dyn BitstreamFilter>>,
    ) {
        self.bitstream_filters.push((stream_index, filters));
    }

    /// Write a single packet, applying the stream's bitstream filters first.
    pub fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if let Some((_, filters)) = self
            .bitstream_filters
            .iter_mut()
            .find(|(index, _)| *index == packet.stream_index)
        {
            for filtered in apply_filters(filters, packet)? {
                self.muxer.write_packet(&mut self.io, &filtered)?;
            }
            Ok(())
        } else {
            self.muxer.write_packet(&mut self.io, packet)
        }
    }

    /// Finalize the output: flush bitstream filters, write the trailer and
    /// flush the I/O.
    pub fn finish(mut self) -> Result<()> {
        for (stream_index, filters) in &mut self.bitstream_filters {
            for filter in filters.iter_mut() {
                for mut packet in filter.flush()? {
                    packet.stream_index = *stream_index;
                    self.muxer.write_packet(&mut self.io, &packet)?;
                }
            }
        }
        self.muxer.write_trailer(&mut self.io)?;
        self.io.flush()
    }
}

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use oxmpeg_codec::stream_info::StreamInfoProbe;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::rational::Rational;

    use crate::demuxer::DemuxerHeader;
    use crate::io::IoContext;

    use super::*;

    /// Minimal seekable in-memory I/O so tests need no filesystem.
    #[derive(Default)]
    struct MemIo {
        buf: Vec<u8>,
        pos: usize,
    }

    impl IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let n = (self.buf.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            if self.pos + buf.len() > self.buf.len() {
                self.buf.resize(self.pos + buf.len(), 0);
            }
            self.buf[self.pos..self.pos + buf.len()].copy_from_slice(buf);
            self.pos += buf.len();
            Ok(buf.len())
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            self.pos = match pos {
                SeekFrom::Start(p) => p as usize,
                SeekFrom::Current(d) => (self.pos as i64 + d) as usize,
                SeekFrom::End(d) => (self.buf.len() as i64 + d) as usize,
            };
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.buf.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    /// Muxer that logs every hook call into shared state so the test can still
    /// inspect it after the muxer has been moved into an `OutputContext`.
    struct RecordingMuxer {
        calls: Arc<Mutex<Vec<String>>>,
    }

    impl Muxer for RecordingMuxer {
        fn write_header(&mut self, _io: &mut BufferedIo, _streams: &[Stream]) -> Result<()> {
            self.calls.lock().unwrap().push("header".into());
            Ok(())
        }

        fn write_packet(&mut self, _io: &mut BufferedIo, packet: &Packet) -> Result<()> {
            self.calls.lock().unwrap().push(format!(
                "packet:{}",
                String::from_utf8_lossy(packet.data.data())
            ));
            Ok(())
        }

        fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
            Ok(())
        }

        fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("option:{key}={value}"));
            Ok(())
        }

        fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("metadata:{key}={value}"));
            Ok(())
        }

        fn set_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("chapters:{}", chapters.len()));
            Ok(())
        }
    }

    fn recording_muxer(calls: &Arc<Mutex<Vec<String>>>) -> Box<dyn Muxer> {
        Box::new(RecordingMuxer {
            calls: Arc::clone(calls),
        })
    }

    #[test]
    fn create_with_io_applies_options_and_metadata_before_header() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let muxer = recording_muxer(&calls);
        let io = BufferedIo::new(Box::new(MemIo::default()));
        let options = vec![("movflags".to_string(), "+faststart".to_string())];
        let metadata = vec![("title".to_string(), "Demo".to_string())];

        let _ctx = OutputContext::create_with_io_and_chapters(
            muxer,
            io,
            &[],
            &options,
            &metadata,
            &[],
            &[],
        )
        .unwrap();

        assert_eq!(
            *calls.lock().unwrap(),
            vec![
                "option:movflags=+faststart",
                "metadata:title=Demo",
                "header"
            ]
        );
    }

    #[test]
    fn create_with_chapters_sets_chapters_before_header() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let muxer = recording_muxer(&calls);
        let io = BufferedIo::new(Box::new(MemIo::default()));
        let chapters = [Chapter::new(1, Rational::new(1, 1000), 0, 1000)];

        let _ctx =
            OutputContext::create_with_io_and_chapters(muxer, io, &[], &[], &[], &chapters, &[])
                .unwrap();

        assert_eq!(*calls.lock().unwrap(), vec!["chapters:1", "header"]);
    }

    #[test]
    fn set_option_and_set_metadata_forward_to_muxer() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let muxer = recording_muxer(&calls);
        let io = BufferedIo::new(Box::new(MemIo::default()));
        let mut ctx = OutputContext {
            muxer,
            io,
            bitstream_filters: Vec::new(),
        };

        ctx.set_option("movflags", "+faststart").unwrap();
        ctx.set_metadata("author", "oxmpeg").unwrap();

        assert_eq!(
            *calls.lock().unwrap(),
            vec!["option:movflags=+faststart", "metadata:author=oxmpeg"]
        );
    }

    /// Test filter that upper-cases the packet payload.
    struct UppercaseFilter;

    impl BitstreamFilter for UppercaseFilter {
        fn filter(&mut self, packet: &Packet) -> Result<Vec<Packet>> {
            let data: Vec<u8> = packet
                .data
                .data()
                .iter()
                .map(u8::to_ascii_uppercase)
                .collect();
            let mut out = packet.clone();
            out.data = Buffer::from_slice(&data);
            Ok(vec![out])
        }

        fn flush(&mut self) -> Result<Vec<Packet>> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn write_packet_applies_attached_bitstream_filters() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let muxer = recording_muxer(&calls);
        let io = BufferedIo::new(Box::new(MemIo::default()));
        let mut ctx = OutputContext {
            muxer,
            io,
            bitstream_filters: Vec::new(),
        };
        ctx.add_bitstream_filters(0, vec![Box::new(UppercaseFilter)]);

        ctx.write_packet(&test_packet(b"abc", 0)).unwrap();
        // Stream 1 has no chain: its packet reaches the muxer unchanged.
        let mut second = test_packet(b"def", 1);
        second.stream_index = 1;
        ctx.write_packet(&second).unwrap();

        assert_eq!(
            *calls.lock().unwrap(),
            vec!["packet:ABC".to_string(), "packet:def".to_string()]
        );
    }

    #[test]
    fn create_with_options_rejects_unknown_format_without_touching_disk() {
        let err = OutputContext::create_with_options(
            "/tmp/oxmpeg_ctx_test_unknown_format.mp4",
            "no_such_format_xyz",
            &[],
            &[],
            &[],
        )
        .err()
        .expect("unknown format must fail");
        assert_eq!(err, Error::MuxerNotFound);
    }

    // -----------------------------------------------------------------------
    // find_stream_info
    // -----------------------------------------------------------------------

    /// Demuxer that hands out a fixed packet list, then EOF.
    struct ProbeDemuxer {
        packets: VecDeque<Packet>,
    }

    impl Demuxer for ProbeDemuxer {
        fn read_header(&mut self, _io: &mut BufferedIo) -> Result<DemuxerHeader> {
            Err(Error::PatchwelcomeNotImplemented)
        }

        fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
            self.packets.pop_front().ok_or(Error::Eof)
        }

        fn seek(
            &mut self,
            _io: &mut BufferedIo,
            _stream_index: usize,
            _timestamp: i64,
            _flags: SeekFlags,
        ) -> Result<()> {
            Ok(())
        }
    }

    /// Probe registered only in this test binary: packets starting with
    /// `SPS` describe a 320x240 stream.
    struct TestProbe;

    impl StreamInfoProbe for TestProbe {
        fn codec_id(&self) -> CodecId {
            CodecId::H264
        }

        fn probe(&self, params: &mut CodecParameters, data: &[u8]) -> bool {
            if !data.starts_with(b"SPS") {
                return false;
            }
            params.width = 320;
            params.height = 240;
            true
        }
    }

    inventory::submit!(&TestProbe as &dyn StreamInfoProbe);

    fn test_packet(data: &[u8], timestamp: i64) -> Packet {
        let mut packet = Packet::new();
        packet.data = Buffer::from_slice(data);
        packet.pts = timestamp;
        packet.dts = timestamp;
        packet
    }

    fn probe_context(packets: Vec<Packet>, codec_params: CodecParameters) -> InputContext {
        InputContext {
            demuxer: Box::new(ProbeDemuxer {
                packets: VecDeque::from(packets),
            }),
            io: BufferedIo::new(Box::new(MemIo::default())),
            format_name: "probe_test",
            streams: vec![Stream::new(0, codec_params)],
            metadata: Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
            buffered_packets: VecDeque::new(),
            stream_info_found: false,
            closed: false,
        }
    }

    #[test]
    fn find_stream_info_probes_and_replays_packets() {
        let params = CodecParameters::new(CodecId::H264, MediaType::Video);
        let mut ctx = probe_context(
            vec![test_packet(b"SPS+slice", 0), test_packet(b"slice2", 1)],
            params,
        );

        assert!(ctx.needs_stream_info());
        ctx.find_stream_info().unwrap();

        assert_eq!(ctx.streams[0].codec_params.width, 320);
        assert_eq!(ctx.streams[0].codec_params.height, 240);
        assert!(!ctx.needs_stream_info());

        // The probed packets are replayed in order before the demuxer is read.
        assert_eq!(ctx.read_packet().unwrap().data.data(), b"SPS+slice");
        assert_eq!(ctx.read_packet().unwrap().data.data(), b"slice2");
        assert_eq!(ctx.read_packet().unwrap_err(), Error::Eof);
    }

    #[test]
    fn find_stream_info_does_not_read_when_header_is_complete() {
        let mut params = CodecParameters::new(CodecId::H264, MediaType::Video);
        params.width = 640;
        params.height = 480;
        let mut ctx = probe_context(vec![test_packet(b"SPS+slice", 0)], params);

        assert!(!ctx.needs_stream_info());
        ctx.find_stream_info().unwrap();
        assert!(ctx.buffered_packets.is_empty());

        // Nothing was consumed: the packet still comes from the demuxer.
        assert_eq!(ctx.read_packet().unwrap().data.data(), b"SPS+slice");
        assert_eq!(ctx.read_packet().unwrap_err(), Error::Eof);
    }

    #[test]
    fn find_stream_info_estimates_missing_duration() {
        let params = CodecParameters::new(CodecId::H264, MediaType::Video);
        let mut ctx = probe_context(
            vec![
                test_packet(b"0123456789", 0),
                test_packet(b"abcdefghij", 25),
            ],
            params,
        );
        ctx.streams[0].time_base = Rational::new(1, 25);
        ctx.io = BufferedIo::new(Box::new(MemIo {
            buf: vec![0; 200],
            pos: 0,
        }));

        ctx.find_stream_info().unwrap();

        // 1 s of packets (25 ticks at 1/25) over 20 bytes, scaled to the
        // 200-byte file.
        assert_eq!(ctx.duration, 10_000_000);
    }

    #[test]
    fn seek_discards_buffered_probe_packets() {
        let params = CodecParameters::new(CodecId::H264, MediaType::Video);
        let mut ctx = probe_context(
            vec![test_packet(b"SPS+slice", 0), test_packet(b"slice2", 1)],
            params,
        );
        ctx.find_stream_info().unwrap();
        // The probe filled the geometry from the first packet, so the loop
        // stopped early; that packet is still buffered for replay.
        assert_eq!(ctx.buffered_packets.len(), 1);

        ctx.seek(0, 0, SeekFlags::BACKWARD).unwrap();
        assert!(ctx.buffered_packets.is_empty());
    }

    /// Demuxer whose packet reads always fail with a fixed error.
    struct FailingDemuxer(Error);

    impl Demuxer for FailingDemuxer {
        fn read_header(&mut self, _io: &mut BufferedIo) -> Result<DemuxerHeader> {
            Err(Error::PatchwelcomeNotImplemented)
        }

        fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
            Err(self.0.clone())
        }

        fn seek(
            &mut self,
            _io: &mut BufferedIo,
            _stream_index: usize,
            _timestamp: i64,
            _flags: SeekFlags,
        ) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn read_packet_error_carries_format_context() {
        let params = CodecParameters::new(CodecId::H264, MediaType::Video);
        let mut ctx = probe_context(Vec::new(), params);
        ctx.demuxer = Box::new(FailingDemuxer(Error::InvalidData));

        let err = ctx.read_packet().unwrap_err();
        assert_eq!(
            err.to_string(),
            "probe_test: failed to read packet: Invalid data found when processing input"
        );
        assert_eq!(err.root_cause(), &Error::InvalidData);
    }

    /// EOF stays matchable by read loops; it must not gain a context layer.
    #[test]
    fn read_packet_keeps_eof_unwrapped() {
        let params = CodecParameters::new(CodecId::H264, MediaType::Video);
        let mut ctx = probe_context(Vec::new(), params);
        assert_eq!(ctx.read_packet().unwrap_err(), Error::Eof);
    }

    #[test]
    fn open_missing_file_names_the_path() {
        let path = "/nonexistent/oxmpeg-context-open-test.mkv";
        let err = InputContext::open(path).err().expect("open must fail");
        let msg = err.to_string();
        assert!(msg.contains(path), "Display should name the path: {msg}");
        assert!(msg.contains("failed to open"), "Display: {msg}");
    }

    // -----------------------------------------------------------------------
    // read_close lifecycle
    // -----------------------------------------------------------------------

    /// Demuxer that records every `read_close` call into shared state.
    struct CloseTrackingDemuxer {
        events: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Demuxer for CloseTrackingDemuxer {
        fn read_header(&mut self, _io: &mut BufferedIo) -> Result<DemuxerHeader> {
            Err(Error::PatchwelcomeNotImplemented)
        }

        fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
            Err(Error::Eof)
        }

        fn seek(
            &mut self,
            _io: &mut BufferedIo,
            _stream_index: usize,
            _timestamp: i64,
            _flags: SeekFlags,
        ) -> Result<()> {
            Ok(())
        }

        fn read_close(&mut self, _io: &mut BufferedIo) -> Result<()> {
            self.events.lock().unwrap().push("demuxer read_close");
            Ok(())
        }
    }

    /// In-memory I/O that records its `close` call in the same log.
    struct CloseRecordingIo {
        events: Arc<Mutex<Vec<&'static str>>>,
    }

    impl IoContext for CloseRecordingIo {
        fn read(&mut self, _buf: &mut [u8]) -> Result<usize> {
            Ok(0)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            Ok(buf.len())
        }

        fn seek(&mut self, _pos: SeekFrom) -> Result<u64> {
            Ok(0)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(0)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(0)
        }

        fn is_seekable(&self) -> bool {
            false
        }

        fn close(&mut self) -> Result<()> {
            self.events.lock().unwrap().push("io close");
            Ok(())
        }
    }

    fn close_tracking_context(events: &Arc<Mutex<Vec<&'static str>>>) -> InputContext {
        InputContext {
            demuxer: Box::new(CloseTrackingDemuxer {
                events: Arc::clone(events),
            }),
            io: BufferedIo::new(Box::new(CloseRecordingIo {
                events: Arc::clone(events),
            })),
            streams: Vec::new(),
            metadata: Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
            buffered_packets: VecDeque::new(),
            stream_info_found: false,
            closed: false,
            format_name: "probe_test",
        }
    }

    /// Dropping the input runs the demuxer's read_close once, then closes I/O.
    #[test]
    fn read_close_runs_exactly_once_on_drop() {
        let events = Arc::new(Mutex::new(Vec::new()));
        {
            let _ctx = close_tracking_context(&events);
        }
        assert_eq!(
            *events.lock().unwrap(),
            vec!["demuxer read_close", "io close"]
        );
    }

    /// An explicit close runs the hooks once; further close calls and the
    /// later drop are no-ops.
    #[test]
    fn read_close_is_idempotent_across_close_and_drop() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut ctx = close_tracking_context(&events);

        ctx.close().unwrap();
        ctx.close().unwrap();
        drop(ctx);

        assert_eq!(
            *events.lock().unwrap(),
            vec!["demuxer read_close", "io close"]
        );
    }
}
