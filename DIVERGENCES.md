# Oxmpeg vs FFmpeg: Behavioral Divergences

This document tracks known differences between oxmpeg and FFmpeg's behavior.
These are not bugs — they are architectural choices or consequences of using
symphonia as the audio backend instead of reimplementing FFmpeg's code.

## Channel Detection

### AAC channel configuration

**FFmpeg**: The MOV/MP4 demuxer parses the `esds` atom and calls
`avpriv_mpeg4audio_get_config2()` to extract channel count from the
AudioSpecificConfig *before* the decoder opens. Channels are known at
demuxer level.

**Oxmpeg**: Symphonia's MP4 demuxer sometimes reports `channels: None`.
We use two fallbacks:
1. Parse AudioSpecificConfig bits 9-12 in `guess_channels_from_extradata()`
2. Detect from `AudioBufferRef::spec().channels` after the first decode

**Impact**: The first decoded Frame may have `nb_channels=0` if neither
fallback fires before decode. In practice, the extradata fallback catches
all common cases.

### Opus channel configuration

**FFmpeg**: The Ogg/MKV demuxer reads the Opus ID header (RFC 7845) and
sets channel count at demux time.

**Oxmpeg**: Symphonia's demuxer may not expose channel count for Opus tracks
in MKV containers. We extract it from the Opus ID header in extradata
(byte 9) or default to stereo.

### Mono representation

**FFmpeg**: Mono is represented as `FrontCenter` (FC) in all contexts.

**Oxmpeg**: Symphonia reports mono as `FRONT_LEFT` with count=1 for formats
that lack explicit channel mapping (e.g., basic WAV without
WAVEFORMATEXTENSIBLE). We special-case this in `channels_to_layout()` to
return `ChannelLayout::mono()` (FC), matching FFmpeg.

## Packet Boundaries

### PCM packet sizing

**FFmpeg**: Uses `ff_pcm_default_packet_size` which computes
`bitrate / 8 / 10 / block_align`, rounded down to a power of 2, then
multiplied by `block_align`.

**Oxmpeg**: Symphonia uses its own packet sizing logic. Packet boundaries
differ from FFmpeg, so framecrc output is not line-for-line identical.
However, the total decoded audio data is byte-identical.

### MP3 gapless trimming

**FFmpeg**: Trims encoder delay (priming samples) and padding based on
the LAME/Xing header or iTunes gapless metadata. Output sample count
matches the original audio duration.

**Oxmpeg**: Symphonia's gapless mode (`enable_gapless: true`) trims
encoder delay via LAME/Xing headers. Sample count difference vs FFmpeg
is now bounded by ~1-3 MP3 frames. SNR exceeds 120 dB.

### AAC priming samples

**FFmpeg**: Trims the standard 2048-sample AAC encoder delay using
`initial_padding` from the container's `edit list` or `iTunSMPB` metadata.

**Oxmpeg**: Parses `iTunSMPB` metadata from M4A containers to determine
encoder delay and padding, then trims via `trim_start`/`trim_end` on
packets. Symphonia's MP4 demuxer does not natively support gapless, so
this is handled in the oxmpeg adapter layer. Sample count difference vs
FFmpeg is bounded by ~5 AAC frames. For raw ADTS AAC (no container) the
only priming signal is FAAC's version string in the first frame's fill
element; the decoder trims one AAC frame for it exactly like FFmpeg's
`decode_fill` (`avci->skip_samples = 1024`).

### CAF skip-samples side data

**FFmpeg**: The CAF demuxer attaches `AV_PKT_DATA_SKIP_SAMPLES` for
packet-table priming and remainder. It rescales skip/discard counts with
`trim_samples()` (AAC implicit-SBR time base) and, for ALAC/FLAC/Opus,
derives coded samples via `ff_mov_packet_samples()` when trimming the
remainder.

**Oxmpeg**: The CAF demuxer emits `SkipSamples` side data for constant-frame
packets (the case LPCM uses) with raw frame counts. `trim_samples()` rescaling
and ALAC/FLAC/Opus coded-sample remainder trimming are not implemented yet;
the demuxer currently maps only `lpcm`/`alaw`/`ulaw` CAF tags to codec IDs.

## Decoder Implementation Differences

### Opus decoder quality

**FFmpeg**: Uses libopus (C reference implementation) via FFI, or its own
internal decoder. The two do not produce identical output: the native
decoder upsamples SILK with libswresample, whose low-pass response and
delay differ from libopus's resampler.

**Oxmpeg**: Uses the `rusty-opus` crate (1.2.1), a pure-Rust
implementation of RFC 6716. Measured 2026-12-07 against libopus
(`libopus.so`, float decoder, packet-by-packet) on the RFC vectors,
16-bit PCM SNR:
- SILK mode: bit-exact on `silk-lbrr-mono.mka`, `testvector02.mka`,
  `testvector03.mka` and `testvector04.mka`
- CELT mode: 99-106 dB
- Hybrid mode: 101-108 dB
- All 12 vectors: at least 98 dB

These figures are the quantization floor of the 16-bit WAV output, not
decoder error. Comparing the float (f32) outputs directly gives 136-161 dB
whole-file, a worst non-silent 20 ms frame above 110 dB, and a maximum
sample error of about 1e-7.

The previous `opus-decoder` 0.1.1 crate measured 78-87 dB on CELT and
43-58 dB on hybrid. Its hybrid CELT synthesis diverged in the high band
even though the range decoder consumed exactly the same bits as libopus
(verified by comparing `ec_tell` and the final range per packet).

Measured on `fate-suite/opus/silk-lbrr-mono.mka`: against FFmpeg's native
decoder the file still measures 9.80 dB PCM SNR, but against libopus it is
bit-exact. The 9.80 dB is FFmpeg's own resampler difference, not a SILK
defect: FFmpeg converts the SILK internal rate with libswresample
(`filter_size` 8 for NB plus 4 samples of initial silence), and its native
output needs a +4 sample alignment against libopus with a -6.5 dB tilt above
8 kHz. The earlier pre-skip fix (reading bytes 10..12 of OpusHead because
Symphonia ignores Matroska CodecDelay) took the file from -4.05 dB to
9.79 dB and is still required.

The WebM demuxer now reads BlockGroup blocks and their DiscardPadding, so
the final packet is no longer dropped: `silk-lbrr-mono.mka` decodes to
43278 samples (was 42888), matching FFmpeg's count, with the 570-sample
tail trimmed.

### Vorbis floating-point precision

**FFmpeg**: Internal Vorbis decoder compiled with platform-specific float
instruction scheduling.

**Oxmpeg**: Symphonia's Vorbis decoder is pure Rust. Produces ~140 dB SNR
vs FFmpeg — only the last bit of IEEE 754 mantissa differs. Functionally
bitexact.

### Lossy codec output format

**FFmpeg**: Lossy codecs (MP3, AAC, Vorbis) typically output `fltp`
(float planar) format.

**Oxmpeg**: All audio output is interleaved (packed). Symphonia decodes to
planar buffers internally, but `audio_buffer_to_frame()` interleaves them
into a single packed plane. This matches FFmpeg's behavior after
`aresample` or when the output format is explicitly set to packed.

## I/O Architecture

### Demuxer I/O ownership

**FFmpeg**: The demuxer borrows the I/O context (`AVIOContext`) — it never
owns it. The `AVFormatContext` manages the I/O lifecycle.

**Oxmpeg**: Symphonia's `FormatReader` owns its I/O source. We transfer
ownership via `BufferedIo::take_inner()`, replacing the inner `IoContext`
with a dead stub. After `read_header()`, the `BufferedIo` parameter to
`read_packet()` and `seek()` is ignored — all I/O goes through symphonia's
internal reader.

### Write buffering

**FFmpeg**: `AVIOContext` has unified read/write buffering with separate
read and write positions.

**Oxmpeg**: `BufferedIo` has independent `read_buf` and `write_buf`. Read
buffering is invalidated on seek/flush. Write buffering flushes on seek
or explicit `flush()` call. The two buffers are never active simultaneously
in practice (a given `BufferedIo` is used for either reading or writing).
`BufferedIo::seek()` also flushes pending writes first and, on a non-seekable
sink, can only seek within the read buffer. FFmpeg's `avio_seek()` can
reposition inside the pending write buffer without flushing, so its muxers
may patch a size field that has not been written out yet; the Wave64 muxer
sidesteps that by writing chunks with known sizes directly (`w64.rs`).

## Probe and Registry

### Priority-based codec/format selection

**FFmpeg**: Uses a single flat list of codecs/formats. When multiple
implementations exist (e.g., internal vs external libopus), build-time
configuration controls which is linked.

**Oxmpeg**: Uses runtime priority-based selection. Multiple implementations
can coexist (e.g., native PCM at priority 100, symphonia PCM at priority
100). `find_decoder()` picks the highest priority; `probe()` uses priority
as a tie-breaker when probe scores are equal.

### Probe score values

**FFmpeg**: WAV probe returns `AVPROBE_SCORE_MAX - 1` (99) for RIFF+WAVE,
`AVPROBE_SCORE_MAX` (100) for RF64/BW64.

**Oxmpeg**: Same scores. The symphonia WAV demuxer replicates FFmpeg's exact
probe scoring including the ACT demuxer conflict avoidance.

## WAV / RIFF Containers

### RIFX muxing

**FFmpeg**: The WAV demuxer accepts RIFX (big-endian RIFF), but the WAV muxer
rejects big-endian PCM codecs ("Codec pcm_s16be not supported in WAVE
format"), so FFmpeg cannot produce RIFX.

**Oxmpeg**: The WAV muxer writes RIFX when the stream codec is a big-endian
PCM variant (`pcm_s16be`, `pcm_s24be`, `pcm_s32be`, `pcm_f32be`,
`pcm_f64be`): big-endian magic, chunk sizes and fmt fields. RIFX cannot be
combined with the RF64 options because the ds64 extension is defined for
RIFF only. RIFF output for little-endian codecs is unchanged and remains
byte-identical to FFmpeg.

## Timestamp Handling

### Negative timestamps

**FFmpeg**: Timestamps can be negative. `int64_t` is used throughout.
`NOPTS_VALUE` is `INT64_MIN`.

**Oxmpeg**: Same convention (`i64`, `NOPTS_VALUE = i64::MIN`). However,
when passing timestamps to symphonia, we cast `i64` to `u64` which wraps
negative values. This could cause issues for files with negative DTS, but
is safe for typical audio files.

## Ogg Chained Links

### Multistream chained Ogg files

**FFmpeg**: when a new link's BOS page carries an unknown serial,
`ogg_replace_stream()` only supports files with a single logical stream and
otherwise reports "Changing stream parameters in multistream ogg" and stops
demuxing (`AVERROR_PATCHWELCOME`). Single-stream links are replaced in place
and their timestamps continue through `av_read_frame()`.

**Oxmpeg**: each BOS page of a new link is mapped onto the existing stream
slot with the same codec, so a chained file whose links share their stream
layout is demuxed to the end while the stream list from `read_header()` stays
valid. Timestamps continue across the link boundary: when a link restarts its
granule timeline at zero, its packets are shifted by the previous link's
duration. A link whose codec cannot be mapped onto an open stream is rejected,
as in FFmpeg.

**Impact**: multistream chained files return all packets instead of stopping
at the second link. Single-stream chained files stay bit-exact with FFmpeg.

## Exp-Golomb Overflow Behavior

### Signed exp-Golomb at extreme ue values

**FFmpeg**: `get_se_golomb_long` computes `((buf >> 1) ^ sign) + 1` where
the `+ 1` overflows `int` for ue = 0xFFFFFFFF. C signed overflow is UB,
but FFmpeg relies on wrapping (compiled with `-fwrapv`).

**Oxmpeg**: Same formula in `get_se_golomb`. In Rust debug mode, the `+ 1`
would panic on i32 overflow. In release mode it wraps. This is unreachable
in practice — H.264 syntax elements constrain ue to ~100,000 max.

**Impact**: None for valid bitstreams. Debug-mode decode of a deliberately
corrupted stream could panic instead of producing garbage.

## H.264 Decoder

### Bitexact status

50/52 FATE CAVLC vectors are BITEXACT against the FFmpeg framecrc reference.
The two remaining FATE CAVLC vectors (FM2_SVA_B and FM2_SVA_C) use FMO
(Flexible Macroblock Ordering): Oxmpeg decodes them to bit-exact frames
matching the JM 19.0 reference output (FM2_SVA_C matches its ITU golden hash;
FM2_SVA_B has no ITU hash in the manifest). JVT vectors are 204/204 vs ITU
(135/135 JVT-AVC_V1 + 69/69 JVT-FR-EXT); the H.264 four-suite combined score
is 281/283 vs FFmpeg. The reference FFmpeg build does not support FMO and
emits zero frames for those two. See `H264.md` and `H264_FMO_NOTES.md`.

### CAVLC level decoding

**FFmpeg**: Uses pre-computed `cavlc_level_tab` lookup tables for fast level
decoding. Small levels (fitting in a 16-bit peek) take a direct lookup path;
large levels fall back to prefix/suffix parsing.

**Oxmpeg**: Uses direct prefix/suffix parsing for all levels (no lookup table
acceleration). Produces identical coefficient values to FFmpeg for all tested
content.

**Impact**: None for single-slice files (bitexact verified). Multi-slice files
may still have a subtle desync — under investigation.

### Dequantization approach

**FFmpeg**: Pre-computes a dequantization table:
`dequant4_coeff[list][qp][pos] = init[qp%6][class(pos)] * scalingMatrix[pos] << (qp/6 + 2)`.
This embeds a 64x normalization factor that is compensated by the IDCT's `>>6`.
The dequantized coefficient stored as `int16_t` overflows for typical QP values.
FFmpeg's C template code (`h264idct_template.c`) has this overflow — verified
by compiling a standalone C test that reproduces wrong pixel values from the
overflow. FFmpeg works in practice because the dequant normalization is fused
inline in `decode_residual` as `(level * qmul + 32) >> 6`, producing smaller
intermediate values that fit in int16.

**Oxmpeg**: Uses `dequant_4x4_flat()` which applies the spec-equivalent formula
without the intermediate 64x factor:
`level * DEQUANT4_COEFF_INIT[qp%6][pos_class] << (qp/6)`.
For the default flat-16 scaling matrix (Baseline/Main profile), this produces
identical final pixel values because `scalingMatrix=16` cancels with the
normalization: `16 * 2^(-4) = 1`. The DC Hadamard paths output i32 values
to avoid overflow, which are either fed through the IDCT (for blocks with AC)
or applied directly to pixels with `(dc + 32) >> 6` rounding (for DC-only blocks).

**Impact**: Bitexact. Non-default scaling matrices (High profile) will require
a per-position flat dequant variant.

### H.264 raw bitstream demuxer AU grouping

**FFmpeg**: The H.264 raw demuxer (`h264dec.c`) uses a full H.264 parser
(`h264_parser.c`) to detect access unit boundaries, tracking frame_num,
pic_order_cnt, and field_pic_flag changes.

**Oxmpeg**: Uses a simplified AU boundary detection: AUD NALs, SPS/PPS/SEI NALs
before slices, and `first_mb_in_slice == 0` (detected by checking if the first
exp-golomb bit is '1'). This is correct for conformance test files but may
mis-group NALs in streams with unusual NAL ordering.

**Impact**: Works correctly for FATE test files. May need parser-based grouping
for real-world streams.

### framecrc video decode mode

**FFmpeg**: The framecrc muxer checksums either raw packet data (`-c copy`) or
decoded frame data (when transcoding). For video conformance tests, FFmpeg
decodes the video and checksums the raw YUV output.

**Oxmpeg**: The framecrc tool auto-detects video streams and uses decode mode
(matching FFmpeg's decode behavior). Audio streams use packet passthrough mode
(matching FFmpeg's `-c copy`). The output format matches FFmpeg's header lines
(`#codec_id 0: rawvideo`, `#dimensions 0: WxH`, `#sar 0: N/D`).

### Error concealment (damaged streams)

**FFmpeg**: `ff_er_frame_end()` marks undecoded/errored MBs, guesses motion
vectors from the neighbors (`guess_mv`), reconstructs each concealed MB through
the normal inter path against `ref_list[0][0]`, falls back to intra DC
prediction when no reference exists, and applies its own block filter.

**Oxmpeg**: Fills undecoded MBs by copying the co-located MB of the first L0
(or L1) reference with a zero motion vector, or with a DC fill from decoded
neighbors when there is no usable reference. Field pictures are skipped,
matching FFmpeg. There is no MV guessing and no ER block filter.

**Impact**: On damaged test streams the concealed output is not bit-identical
to FFmpeg's, but measured luma PSNR against the pristine decode is equal or
higher on every tested vector.

## Adler-32 Checksum

**FFmpeg**: Initializes Adler-32 with `s1=0, s2=0` (non-standard, differs
from RFC 1950's `s1=1`).

**Oxmpeg**: Matches FFmpeg's non-standard init using
`adler2::Adler32::from_checksum(0)` in the framecrc tool. The standard
Adler-32 (`adler2::Adler32::new()`) is used elsewhere.

## H.264 Spec Deviations (verified, deliberate)

These are places where the implementation deliberately follows FFmpeg's behavior
rather than the literal spec text. Verified via full spec compliance audit.

### Output reordering uses FFmpeg's delayed_pics algorithm

**Spec (C.4)**: DPB bumping process — output the picture with smallest
PicOrderCnt when the DPB is full.

**Oxmpeg/FFmpeg**: Uses a separate `delayed_pics` buffer with dynamically
computed reorder depth based on `last_pocs` heuristic. Non-reference pictures
skip DPB storage entirely and are routed directly through `delayed_pics`.

**Impact**: None for conforming bitstreams. The heuristic matches FFmpeg's
output order exactly (goal is FFmpeg parity, not spec-literal HRD conformance).

### Block indexing uses raster-scan instead of z-scan

**Spec**: 4x4 sub-block indices use z-scan (zigzag within each 8x8 partition):
0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15.

**Oxmpeg/FFmpeg**: Uses raster-scan (row-major) internally. All lookups,
neighbor context, and colocated MV storage use raster indices consistently,
so the mapping is correct end-to-end.

### PPS `more_rbsp_data` uses FFmpeg heuristic

**Spec**: `more_rbsp_data()` checks for trailing RBSP bits.

**Oxmpeg/FFmpeg**: For profiles 66, 77, 88 with constraint_set flags set,
high-profile PPS extensions are not parsed regardless of remaining data.

### MMCO-5 MaxLongTermFrameIdx not tracked separately

**Spec (8.2.5.4.5)**: MMCO-5 sets MaxLongTermFrameIdx to "no long-term
frame indices", preventing subsequent MMCO-6 from assigning long-term indices.

**Oxmpeg**: Does not track MaxLongTermFrameIdx as a separate variable. MMCO-5
clears all long-term refs, but a subsequent MMCO-6 in the same MMCO command
sequence could assign a long-term index without the spec's guard check.

**Impact**: None for conforming bitstreams (the encoder must send MMCO-4 to
re-enable long-term indices after MMCO-5).

### DPB emergency eviction uses raw frame_num

**Spec (8.2.5.3)**: Sliding window removes the short-term ref with smallest
FrameNumWrap (which accounts for wrap-around).

**Oxmpeg**: The main `sliding_window_mark` path uses FrameNumWrap correctly.
The emergency fallback `Dpb::remove_oldest_short_term` (used only for
`fill_frame_num_gap` and DPB overflow) uses raw `frame_num` instead of
FrameNumWrap. For gap fill, frame_nums are sequential within one wrap cycle
so the comparison is equivalent.

### CAVLC level_prefix upper bound

**Spec (Table 9-6 note)**: level_prefix should not exceed 15 for
Baseline/Main profiles.

**Oxmpeg**: Allows level_prefix up to 28, handling the extended suffix
computation for High profile 10-bit content. More permissive than the
spec's Baseline/Main conformance constraint, but correct for all profiles.

### Spatial direct directZeroPredictionFlag

**Spec (8.4.1.2.2)**: Tracks `directZeroPredictionFlag` as an explicit
variable that controls MV suppression when colZeroFlag is set.

**Oxmpeg**: Does not track the flag as a named variable. The equivalent
behavior (set both refs to 0 and zero-out MVs when both neighbor refs
are unavailable) is implemented inline in the spatial direct code path.

## ID3v2 chapter metadata

### End time for chapters without one

**FFmpeg**: `write_chapter()` in `libavformat/id3v2/writer.c` rescales
`AVChapter::end` unconditionally. For a chapter without an end time
(`AV_NOPTS_VALUE`, e.g. one read from an MP4 `chpl` box) the result is an
implementation-defined huge unsigned value in the `CHAP` frame.

**Oxmpeg**: `Id3v2Writer::write_chapter()` now rescales `Chapter::end`
unconditionally like FFmpeg. When `Chapter::end` is `NOPTS_VALUE` the result is
the same implementation-defined large unsigned value, written as u32 into the
`CHAP` frame. Previously Oxmpeg fell back to the chapter start; that deviation
is removed (`fix/id3v2-chapter-end`).

**Impact**: Chapters are now written identically to FFmpeg whether or not they
carry an end time.

## Matroska/WebM demuxer

### Chapter language metadata

**FFmpeg**: The Matroska demuxer parses `ChapLanguage` and `ChapCountry` as
`EBML_NONE` and has no `ChapLanguageIETF` entry, so demuxed chapters carry no
language metadata.

**Oxmpeg**: The WebM demuxer stores `ChapLanguage` and `ChapLanguageIETF` on
the chapter as `language` metadata, preferring the BCP 47 IETF tag when both
are present.

**Impact**: Chapters demuxed from MKV may expose a `language` metadata key that
FFmpeg does not. Titles, times and IDs are unchanged.

## MJPEG/JPEG decoder (M1 scope, progressive added)

### Unsupported coding types

**FFmpeg**: Decodes progressive (SOF2), lossless (SOF3), JPEG-LS (SOF55),
arithmetic-coded, 9-16-bit sample, and 4-component (CMYK/YUVA) JPEGs.

**Oxmpeg**: The decoder (`oxmpeg-codec-mjpeg`) handles 8-bit SOF0/SOF1
sequential Huffman and SOF2 progressive Huffman (multiple scans with
spectral selection and successive approximation, DRI/RSTn restart
markers), grayscale and 3-component YUV 4:4:4/4:2:2/4:2:0/4:1:1/4:4:0/
4:1:0 by generic power-of-two sampling checks, and rejects the other
coding types with an error. Streams using them are dropped by callers
that treat decode errors as non-fatal (the framecrc tool does this,
matching FFmpeg's own CLI policy).

**Impact**: JPEG-LS, lossless and arithmetic-coded images do not decode
yet. Sequential and progressive streams are bit-exact against FFmpeg
(simple IDCT): no pixel differences were measured on the validation
sets (see the M1 and progressive reports).

### Exotic sampling factors and RGB component IDs

**FFmpeg**: Maps unusual per-component sampling factors onto the nearest
pixel format and chroma-upscales (`upscale_h`/`upscale_v` in
`ff_mjpeg_decode_sof`), and decodes `R`/`G`/`B` component IDs (or Adobe
transform 0) as planar RGB.

**Oxmpeg**: Only power-of-two chroma subsampling relative to a maximally
sampled first component is accepted; RGB component IDs are accepted.
Chroma planes are kept subsampled for the standard formats, exactly like
FFmpeg.

**Impact**: Cameras writing non-standard sampling grids (e.g. 2x2 luma
with 2x1 chroma) are rejected instead of upscaled. RGB component IDs and Adobe transform 0 are accepted as planar RGB. 4:1:1 and 4:4:0 use the
repository's `yuv411p`/`yuv440p` formats (there is no `yuvj411p`/`yuvj440p`
variant in `PixelFormat`); the JPEG color range is still reported.

## MXF

### Seeking fallbacks

**FFmpeg**: `mxf_read_seek()` falls back to a rudimentary byte seek based on
`AVFormatContext.bit_rate` when the file has no IndexTable, and can resume a
partially read clip-wrapped KLV from any partition it scanned.

**Oxmpeg**: The IndexTable path is ported, but the byte-seek fallback returns
`PatchwelcomeNotImplemented` because the demuxer has no bit-rate estimate.
Clip-wrapped continuation only works for the first essence partition seen
during the forward header scan.

**Impact**: Seeking works for index-bearing files (the common case) within
the first essence partition; index-less files fail to seek instead of
seeking approximately.

DIV_EOF_9
## PGS bitmap subtitle decoder

**FFmpeg**: `libavcodec/pgssubdec.c` emits an `AVSubtitle` with up to two
paletted (`AV_PIX_FMT_PAL8`) rectangles per object, each carrying its own
256-entry palette, x/y placement and `end_display_time = UINT32_MAX` (PGS
has no explicit end time; the next display set replaces or clears it).

**Oxmpeg**: `oxmpeg-codec-pgs` (`pgssub`, priority 100) follows the same
segment state machine, palette mathematics and RLE quirks, but the
`Decoder` trait returns video `Frame`s, so it composites the rectangles
source-over onto a transparent RGBA canvas of the PCS dimensions. The
placement is encoded in the composite; `Frame::duration` is 0 (unknown)
because PGS carries no end timestamp. `oxmpeg-format-sup-demux` registers
the `sup` demuxer from `libavformat/supdec.c` and emits one raw-segment
packet per `.sup` record.

**Safety divergences**: the decoder rejects truncated palette entries and
malformed short PCS/WDS bodies that FFmpeg would read past the segment
end into packet padding or the next segment; it caps canvas/object axes at
8192 (FFmpeg only validates against the PCS dimensions and `max_pixels`).
Whole `PG`-framed packets are also accepted directly as a superset of the
raw-segment packet form. Segment errors are logged and ignored by default
and propagate only with the `err_recognition` option's `AV_EF_EXPLODE`
bit (8), matching FFmpeg's default `decode()` behavior.
## ASF (WMV/WMA) demuxer

### Language codes

**FFmpeg**: Converts the RFC 1766 primary language tag to ISO 639-2/B with
`ff_convert_lang_to()` (e.g. `en` -> `eng`).

**Oxmpeg**: Fixed (`fix/asf-language-iso639`): converts the RFC 1766 primary
tag to ISO 639-2/B via `rfc1766_to_iso639_2` (e.g. `en` -> `eng`), and leaves
`language` unset when no equivalent exists, matching FFmpeg's `if (iso6392)`
guard.

### Attached pictures and ID3 tags in metadata

**FFmpeg**: `WM/Picture` byte arrays become attached-picture streams and
`ID3` byte arrays are parsed as ID3v2 tags (`ff_asf_handle_byte_array()`).

**Oxmpeg**: Byte-array metadata values are skipped; only text and numeric
tags are kept.

### Missing pts

**FFmpeg**: The ASF demuxer returns packets with only a dts for most
streams; `compute_pkt_fields()` in avformat fills in `pts = dts` afterwards.

**Oxmpeg**: There is no post-processing layer, so the demuxer itself fills
a missing pts from the dts before returning the packet. The packets a
caller sees are the same.

### Year metadata

**FFmpeg**: `ff_asf_metadata_conv` in `libavformat/asf.c` keeps the native
`Year` content-description key and does not map it to the generic `date`
key (the `{ "Year", "date" }` mapping is a commented-out TODO).

**Oxmpeg**: Copies `Year` verbatim to `date` in addition to keeping `Year`
(`formats/oxmpeg-format-asf-demux/src/tags.rs`), so callers can read the
year through the generic key. `WM/Year` is not mapped.

## ASF (WMV/WMA) muxer

### Language list and extended stream properties

**FFmpeg**: Writes a Language List Object inside the Header Extension and one
Extended Stream Properties Object per stream when any stream carries a
language tag.

**Oxmpeg**: Not written; the Header Extension Object is empty. Stream
language metadata is dropped on muxing.

### Aspect ratio metadata

**FFmpeg**: Writes `AspectRatioX`/`AspectRatioY` metadata entries for video
streams with a sample aspect ratio.

**Oxmpeg**: `Stream` has no sample-aspect-ratio field, so nothing is written.

### Chapters (ASF marker object)

**FFmpeg**: Chapters become an ASF Marker Object in the header.

**Oxmpeg**: `set_chapters()` is not implemented by the ASF muxer; chapters are
ignored.

### Non-seekable output

**FFmpeg**: The `asf` muxer leaves the placeholder sizes in the header and
appends an end-of-stream chunk; the `asf_stream` muxer wraps packets in
streaming chunks.

**Oxmpeg**: The header is only rewritten when the output is seekable; on a
pipe the placeholder sizes stay and the broadcast flag is set. The
`asf_stream` variant and its chunk wrapper are not provided.

### Creation time

**FFmpeg**: Uses the `creation_time` metadata tag when present.

**Oxmpeg (ASF muxer)**: Matches FFmpeg for the common cases: ISO-8601 and Unix
timestamp `creation_time` metadata are converted to Windows FILETIME; absent or
unparseable values fall back to the Unix epoch.

**Oxmpeg (MP4 demuxer/muxer)**: Reads `creation_time` from `mvhd`/`mdhd` and
exposes it as ISO-8601 metadata (`TAG:creation_time=...`) like FFmpeg. The muxer
writes `creation_time` metadata (ISO-8601 or Unix-seconds integer) into
`mvhd`/`tkhd`/`mdhd` as 1904-epoch seconds (`QUICKTIME_EPOCH_OFFSET`,
2,082,844,800). A missing or unparseable value falls back to zero. `tkhd`
creation time is not surfaced as metadata on demux (matches FFmpeg, which reads
it only from `mvhd`/`mdhd`).

## Theora decoder (keyframe milestone)

**FFmpeg**: `libavcodec/vp3.c` decodes VP3/VP4/Theora, including inter frames,
and outputs the coded frame with crop metadata (`frame->crop_*` set from the
identification header's visible area and offsets).

**Oxmpeg**: `oxmpeg-codec-theora` ports the Theora keyframe (intra) path from
`vp3.c`/`vp3dsp.c`. Inter frames are detected and skipped as unsupported
instead of being decoded incorrectly. The output frame is cropped to the
visible area, so `Frame` dimensions are the visible dimensions rather than the
coded (macroblock-aligned) ones. Pre-alpha3 bitstreams (`version < 0x030200`),
which use the old flipped frame layout, are rejected.

**Safety divergences**: a zero run that would touch `num_coded_frags[64]`
(one past the per-plane array in C, i.e. undefined behaviour) is clamped to the
block end; a loop filter limit above 127 (C `av_assert0` aborts) is clamped to
127; an invalid Huffman code returns `InvalidData` instead of reading garbage.
