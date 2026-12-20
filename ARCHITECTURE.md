# Architecture

High-level map of the oxmpeg workspace: how the crates stack, what the core
traits are, and how data flows from an input file to an output file. For
codec-level detail see `H264.md`, `HEVC_GAPS.md`, `VP9_GAPS.md`; for measured
conformance numbers see `STATUS.md`.

oxmpeg is a pure-Rust rewrite of FFmpeg. There is no bindgen, no c2rust and no
FFI: every crate is `#![forbid(unsafe_code)]` at the framework level, and the
FFmpeg C source under `./FFmpeg/` is the behavioural reference for bit-exact
parity.

## Layer model

```
oxmpeg-core                     fundamental types (no multimedia logic)
  |
  +-- oxmpeg-codec              codec framework: Decoder / Encoder / BitstreamFilter
  +-- oxmpeg-format             container framework: Demuxer / Muxer / Input+OutputContext
  +-- oxmpeg-filter             filter framework: Filter / FilterFactory
  +-- oxmpeg-resample           audio resampling
  +-- oxmpeg-scale              pixel format conversion
        |
        v
implementations                 one crate per codec / format / filter / adapter
  codecs/    formats/    filters/    adapters/
        |
        v
bins/oxmpeg-cli, bins/oxmpeg-play
crates/oxmpeg                   facade crate (feature-gated re-exports)
```

Each layer depends only on the layers above it. `oxmpeg-core` has no
dependency on any other workspace crate; the framework crates depend on
`oxmpeg-core`; implementation crates depend on the framework crate for their
kind; binaries depend on whichever implementation crates they link.

### Crates

| Crate | Role |
|---|---|
| `crates/oxmpeg-core` | Shared types: `Frame`, `Packet`, `Buffer`, `Rational`, `CodecId`, `PixelFormat`, `SampleFormat`, `Metadata`, `Error`. |
| `crates/oxmpeg-codec` | Codec framework: `Decoder`, `Encoder`, `BitstreamFilter`, `CodecParameters`, registries. |
| `crates/oxmpeg-format` | Container framework: `Demuxer`, `Muxer`, `InputContext`, `OutputContext`, I/O and protocols. |
| `crates/oxmpeg-filter` | Filter framework: `Filter` trait, `FilterDescriptor`, `FilterFactory` registry, graph plumbing. |
| `crates/oxmpeg-resample` | Audio resampler. |
| `crates/oxmpeg-scale` | Pixel-format conversion. |
| `crates/oxmpeg-limits` | Size/count limits shared by the decoders. |
| `crates/oxmpeg` | Facade: re-exports the framework API, with implementation crates behind feature flags. |
| `bins/oxmpeg-cli` | `ffmpeg`/`ffprobe`-equivalent command line tool. |
| `bins/oxmpeg-play` | Minimal player (decode + display/audio). |

Implementations are grouped by directory:

- `codecs/oxmpeg-codec-<name>` - decoders, encoders (`oxmpeg-encoder-<name>`) and
  bitstream filters (`oxmpeg-bsf-<name>`)
- `formats/oxmpeg-format-<name>` - demuxers and muxers
- `filters/oxmpeg-filter-<name>` - individual filters plus the filter graph
- `adapters/oxmpeg-<name>` - implementations backed by an external pure-Rust
  crate (Symphonia, rav1d/rav1e, oxideav-*, rusty_h264, vorbis-enc, opus, ...),
  or hardware (NVENC, Vulkan video)

## Core types (`oxmpeg-core`)

`crates/oxmpeg-core/src/lib.rs` re-exports the key types at the crate root:

- `Frame` - decoded audio/video/subtitle data plus `FrameSideData`
- `Packet` - compressed data plus timestamps, flags and `PacketSideData`
- `Buffer` - the byte buffer behind packets and planes
- `Rational` - FFmpeg-compatible `AVRational` (`num`/`den: i32`)
- `CodecId`, `MediaType`, `PixelFormat`, `SampleFormat`, `ChannelLayout`
- `Metadata` - ordered key/value pairs (see below)
- `Error` / `Result`
- `NOPTS_VALUE`, `TIME_BASE`, `TIME_BASE_Q`

## Codec framework (`oxmpeg-codec`)

The central traits live in `crates/oxmpeg-codec/src/`:

`decoder.rs` - the send/receive model:

```rust
pub trait Decoder: Send {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()>;
    fn receive_frame(&mut self) -> Result<Frame>;
    fn flush(&mut self);
    fn descriptor(&self) -> &CodecDescriptor;
}
```

`receive_frame` returns `Error::Again` when more input is needed and `Error::Eof`
after draining. `DecoderBuilder::open()` looks the decoder up in the registry.

`encoder.rs` - the mirror image:

```rust
pub trait Encoder: Send {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()>;
    fn receive_packet(&mut self) -> Result<Packet>;
    fn flush(&mut self);
    fn extradata(&self) -> Option<Vec<u8>> { None }
}
```

`bitstream_filter.rs` - FFmpeg's `AVBSFContext` collapsed to one call:

```rust
pub trait BitstreamFilter: Send {
    fn filter(&mut self, packet: &Packet) -> Result<Vec<Packet>>;
    fn flush(&mut self) -> Result<Vec<Packet>>;
    fn set_parameters(&mut self, _params: &CodecParameters) -> Result<()> { Ok(()) }
}
```

`registry.rs` holds the factory traits `DecoderFactory` and `EncoderFactory`,
each with a `descriptor()` and a `create()`. Selection is by `CodecId`, highest
`priority` first (native implementations use 100, adapters 50), or by name.

## Format framework (`oxmpeg-format`)

`demuxer.rs`:

```rust
pub trait Demuxer: Send {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader>;
    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet>;
    fn seek(&mut self, io: &mut BufferedIo, stream_index: usize,
            timestamp: i64, flags: SeekFlags) -> Result<()>;
    fn supports_byte_seek(&self) -> bool { false }
    fn read_close(&mut self, _io: &mut BufferedIo) -> Result<()> { Ok(()) }
    fn set_option(&mut self, key: &str, value: &str) -> Result<()> { Ok(()) }
}
```

`DemuxerHeader` carries `streams: Vec<Stream>`, `metadata`, `duration`,
`start_time`, `chapters: Vec<Chapter>` and `programs: Vec<Program>`. A `Stream`
bundles `CodecParameters`, its `time_base`, duration, metadata and a `discard`
level.

`muxer.rs`:

```rust
pub trait Muxer: Send {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()>;
    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()>;
    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()>;
    // default no-ops: set_option, set_metadata, set_chapters, set_programs,
    // options(), bitstream_filters()
}
```

`bitstream_filters()` lets a muxer declare the per-stream filters FFmpeg would
apply before writing (e.g. `h264_mp4toannexb`); `create_bitstream_filters` and
`apply_filters` in the same module instantiate and run the chain.

`registry.rs` defines `DemuxerFactory` (with `probe(&ProbeData) -> i32`) and
`MuxerFactory`. Probing picks the highest score, ties broken by `priority`;
`PROBE_SCORE_MAX` is a definite match and `PROBE_SCORE_EXTENSION` a
filename-extension guess. Format names are matched case-insensitively and may
be comma-separated aliases (`mov,mp4,m4a,3gp,3g2,mj2`).

## Filter framework (`oxmpeg-filter`)

`crates/oxmpeg-filter/src/lib.rs`:

```rust
pub trait Filter: Send {
    fn descriptor(&self) -> &FilterDescriptor;
    fn activate(&mut self) -> Result<()>;
    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>>;
    fn query_formats(&self, _cfg: &mut FormatsConfig) -> Result<()> { Ok(()) }
    fn transform_geometry(&self, input: FilterGeometry) -> FilterGeometry { input }
    fn flush(&mut self) -> Result<Vec<Frame>> { Ok(Vec::new()) }
}
```

`filter_frame` may return zero frames (drop), one (1:1) or many (fps,
duplication). `registry.rs` defines `FilterFactory` with
`create()` / `create_with_options()`; `filters/oxmpeg-filter-graph` contains
the graph that connects them.

## Registration via `inventory`

Every implementation crate links itself into the framework with
`inventory::submit!`, and each framework crate declares the matching
`inventory::collect!`:

| Framework | Collected type | Submit site |
|---|---|---|
| codec | `&'static dyn DecoderFactory` | `codecs/.../src/*.rs` |
| codec | `&'static dyn EncoderFactory` | `codecs/oxmpeg-encoder-*` |
| codec | `&'static dyn BitstreamFilterFactory` | `codecs/oxmpeg-bsf-*` |
| format | `&'static dyn DemuxerFactory` | `formats/...` |
| format | `&'static dyn MuxerFactory` | `formats/...` |
| filter | `&'static dyn FilterFactory` | `filters/...` |

Because registration happens at link time, a binary only gets a codec or
format if the corresponding crate is actually linked. That is why the facade
and the binaries carry `use oxmpeg_codec_<name> as _;` lines: they force the
crate into the link so its `inventory::submit!` entries are present.

## Data flow

Decoding input:

1. `InputContext::open(path)` opens the URL (`open_url`), wraps it in
   `BufferedIo`, reads up to 4096 probe bytes, and asks
   `registry::probe()` for a demuxer (or uses `open_with_format` to skip
   probing).
2. `Demuxer::read_header` produces a `DemuxerHeader`; `InputContext` stores
   its streams, metadata, duration, start time, chapters and programs.
3. `find_stream_info()` reads probe packets to fill in missing codec
   parameters (via `StreamInfoProbe`) and replays them later.
4. `read_packet()` returns `Packet`s (buffered probe packets first).
5. `DecoderBuilder::new(stream.codec_params.clone()).open()` builds a decoder;
   `send_packet` / `receive_frame` produce `Frame`s.

Transforming and writing output:

6. Frames are filtered through the `Filter` graph (format conversion,
   cropping, scaling, fps, ...).
7. `EncoderBuilder` opens an encoder; `send_frame` / `receive_packet` produce
   encoded `Packet`s.
8. `OutputContext::create_with_options(...)` selects a muxer, applies muxer
   options/metadata/chapters/programs, then `write_header`.
9. `write_packet()` writes packets (after any muxer-declared bitstream
   filters); `finish()` writes the trailer and flushes.

```mermaid
flowchart LR
    subgraph Input
        url[URL / file] --> io[BufferedIo]
        io --> probe[probe + Demuxer]
        probe --> hdr[DemuxerHeader:<br/>streams, metadata,<br/>chapters, programs]
        probe --> pkts[Packet stream]
    end
    hdr --> dec[Decoder<br/>send_packet / receive_frame]
    pkts --> dec
    dec --> frames[Frame stream]
    frames --> filt[Filter graph]
    filt --> enc[Encoder<br/>send_frame / receive_packet]
    enc --> outpkts[Packet stream]
    outpkts --> bsf[Bitstream filters]
    bsf --> mux[Muxer + OutputContext]
    mux --> out[URL / file]
```

## The facade crate (`oxmpeg`)

`crates/oxmpeg` is the single entry point for library users. It:

- re-exports the framework API (`oxmpeg_core`, `oxmpeg_codec`, `oxmpeg_format`,
  `oxmpeg_filter`, `oxmpeg_resample`, `oxmpeg_scale` types);
- makes each implementation crate an **optional dependency** behind a feature
  (`h264`, `pcm`, `wav`, `mp4`, `symphonia`, `png`, ...);
- activates those features with `use oxmpeg_<crate> as _;` so `inventory`
  registrations are linked in;
- provides a `full` feature that turns on the wide set of formats, filters and
  bitstream filters used by the CLI/tests.

`default = ["h264", "pcm", "wav", "h264-format", "mp4", "symphonia", "png"]`.
AV1 via rav1d is deliberately not in the facade because it depends on a
git-only crate; depend on `oxmpeg-rav1d` directly instead.

## Wiring a new codec or format

The facade and workspace are the part people forget; the full checklists live
in `CONTRIBUTING.md` ("Adding a new codec", "Adding a new format"). In short:

For a codec:

1. Create `codecs/oxmpeg-codec-<name>/` (or `scripts/new_crate.sh codec ...`).
2. Implement `Decoder` (and `Encoder` if applicable).
3. Implement a `DecoderFactory` and `inventory::submit!` it.
4. Add the crate to `[workspace] members` and `[workspace.dependencies]` in the
   root `Cargo.toml`.
5. Add an optional dependency + feature in `crates/oxmpeg/Cargo.toml`, and add
   it to `full` if it should ship there.
6. Add `use oxmpeg_codec_<name> as _;` in `oxmpeg-cli` and `oxmpeg-fate`.
7. Add FATE tests and a `STATUS.md` row.

For a format: same steps with `Demuxer`/`Muxer` and `DemuxerFactory`/`MuxerFactory`
(plus `probe()` for the demuxer), under `formats/`.

## Conventions

### Time base and `Rational`

- `Rational { num: i32, den: i32 }` mirrors `AVRational`, with FFmpeg's
  rounding behaviour (`Rounding::{Zero, Inf, Down, Up, NearInf}`).
- Stream timestamps are in each stream's `time_base`; the internal/global time
  base is `TIME_BASE = 1_000_000` (`TIME_BASE_Q = 1/1000000`), matching
  FFmpeg's `AV_TIME_BASE`. `InputContext::duration` and `start_time` use it.
- Convert between bases with `rescale_q(value, from, to)` (exact, FFmpeg
  semantics) rather than doing the arithmetic by hand.
- Unknown timestamps are `NOPTS_VALUE`.

### `PacketSideData`

`Packet` carries `side_data: Vec<PacketSideData>`, where
`PacketSideData { data_type: PacketSideDataType, data: Vec<u8> }`. The enum
mirrors FFmpeg's `AV_PKT_DATA_*` (display matrix, HDR metadata, ICC profile,
EXIF, ...). Side data is opaque bytes keyed by type; consumers interpret it.
Frames have an analogous `FrameSideData` / `FrameSideDataType`.

### `Metadata`

`Metadata` is an ordered vector of `(String, String)` pairs, not a hash map.
Ordering is deterministic, which FATE parity relies on when muxers write tags
in a fixed sequence. Lookup, `set` and `remove` are case-insensitive; `set`
replaces an existing key in place or appends a new pair.

### Buffers and padding

`Buffer` allocations keep FFmpeg's 64-byte SIMD padding
(`INPUT_BUFFER_PADDING_SIZE`) so bitstream readers can over-read safely.

## FFmpeg mapping

| FFmpeg | oxmpeg |
|---|---|
| `libavutil` | `oxmpeg-core` |
| `libavcodec` | `oxmpeg-codec` + `codecs/*` |
| `libavformat` | `oxmpeg-format` + `formats/*` |
| `libavfilter` | `oxmpeg-filter` + `filters/*` |
| `libswresample` | `oxmpeg-resample` |
| `libswscale` | `oxmpeg-scale` |
| `ffmpeg` / `ffprobe` | `oxmpeg-cli` |
| `ffplay` | `oxmpeg-play` |
