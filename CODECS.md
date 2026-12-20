# Codec and container support index

One-page index of what Oxmpeg supports, combining the measured numbers in
[STATUS.md](STATUS.md) with the per-family notes in [H264.md](H264.md),
[HEVC_GAPS.md](HEVC_GAPS.md), [VP9_GAPS.md](VP9_GAPS.md),
[DIVERGENCES.md](DIVERGENCES.md) and each crate's `lib.rs` scope comment.

## How to read this

- **Full tree**: the Decode/Encode columns describe every crate under
  `codecs/`, `formats/` and `adapters/`, whether or not the CLI links it.
- **CLI registry**: the generated matrix in the
  [README](README.md#support-matrix) lists only what the shipped
  `oxmpeg-cli` binary registers (`-formats`, `-decoders`, `-encoders`;
  regenerate with `python3 scripts/gen_support_matrix.py`). It can lag the
  tree, so the live registry output is authoritative for the CLI.
- Parity numbers are bit-exact framecrc matches against FFmpeg unless the row
  says otherwise (JVT rows are ITU-reference MD5 matches, some audio rows are
  SNR). **"no data"** means no measured number is documented, not that the
  codec works or fails.
- "native" = pure-Rust port in this repo; "adapter" = third-party Rust crate
  behind the Oxmpeg trait (symphonia, oxideav, rusty-opus, rav1d, rav1e).

## Video codecs

| Codec | Decode | Encode | Notes |
|---|---|---|---|
| H.264/AVC | **281/283** over four suites: CAVLC 50/52, CABAC 27/27, JVT-AVC_V1 135/135, JVT-FR-EXT 69/69; the 2 misses are FMO vectors FFmpeg cannot decode | native: I/P/B, sub-partitions, CAVLC+CABAC, in-loop deblock, rate control incl. two-pass, CRF/VBV, PAFF field pictures | native; [H264.md](H264.md), [H264_FMO_NOTES.md](H264_FMO_NOTES.md), [H264_HIGHDEPTH_GAPS.md](H264_HIGHDEPTH_GAPS.md), [PAFF_RESEARCH.md](PAFF_RESEARCH.md) |
| HEVC/H.265 | native **222/227** (97.8%) with `-reinit_filter 0 -noautorotate -an`; the 5 left are reference limitations | native: intra/P/B, deblock, SAO, rate control, weighted prediction, hierarchical B QP allocation | native `hevc` registers at priority 100, the `hevc_oxideav` adapter at 110 wins by default; [HEVC_GAPS.md](HEVC_GAPS.md), [HEVC_MERGE_TRIAGE.md](HEVC_MERGE_TRIAGE.md) |
| VP9 | **226/226** bit-exact (0 FAIL, 0 zero-frame, 0 error), 8/10/12-bit and 4:2:0/4:2:2/4:4:0/4:4:4 | native through M6 probability adaptation and GOLDEN refs; BD-rate -4.80% (adaptation), -1.17% (GOLDEN g4) on ba1_176 | native; [VP9_GAPS.md](VP9_GAPS.md), [VP9_NNZ_GAPS.md](VP9_NNZ_GAPS.md) |
| VP8 | native decoder; no data | native encoder (crate docs describe keyframe and P-frame coding; the README footnote still says keyframes-only) | no status doc; smoke test `fate_codec_vp8.rs` |
| AV1 | rav1d adapter; FATE **4/4** | rav1e adapter; the native encoder crate is M1 only (one keyframe, uniform mid-grey, no residual) | the 30-clip corpus pass is branch-only (`agent/av1-dec-corpus`), not in main |
| MPEG-1/2 video | native; bitexact for frame pictures, B frames, complementary field pictures and 4:2:2; `mpeg2_field_encoding.ts` **31/31** | - | `codecs/oxmpeg-codec-mpeg12/README.md`, shared blocks in `oxmpeg-codec-mpegvideo` |
| MPEG-4 Part 2 | oxideav adapter; no data | oxideav adapter; no data | `mpeg4_oxideav` |
| VC-1/WMV3 | native, progressive I/BI/P pictures; B pictures, interlaced, slices, intrax8 are unsupported (no frame produced); no data | - | `codecs/oxmpeg-codec-vc1/VC1_M0.md` |
| MJPEG/JPEG | native baseline + progressive; no data | native baseline (M1, marked † in the matrix) | optimal Huffman tables on encode |
| PNG | native, **17/17** decode bit-exact vs ffmpeg framemd5 | native encoder with per-row filter heuristic, **17/17** CLI roundtrip | README marks decode †: M1 gaps (APNG after the first image, most colour metadata) |
| GIF | native decoder (linked by the CLI, absent from the committed matrix) | branch only (`agent/gif-m1`), not in main | - |
| WebP | native still + animated decoder; no data | native lossless still encoder (VP8L transforms, colour cache) + muxer | lossy/animated encode not implemented |
| JPEG XL | header parser only (M1 slice), no full decode | - | not in the README matrix |
| ProRes | oxideav adapter; no data | oxideav adapter; no data | `prores_oxideav` |
| FFV1 | oxideav adapter (lossless); no data | oxideav adapter; no data | `ffv1_oxideav` |

## Audio codecs

| Codec | Decode | Encode | Notes |
|---|---|---|---|
| AAC | native AAC-LC/HE-AAC/PS, SNR 139.2-139.4 dB (LC), 135.2 dB (HE), 145.3 dB (PS) vs FFmpeg fixtures; symphonia and oxideav adapters | native AAC-LC encoder (stereo PNS gated on inter-channel coherence); oxideav adapter | residual is float rounding, see `codecs/oxmpeg-codec-aac/README.md` |
| AC-3 / E-AC-3 | oxideav adapter; no data | oxideav adapter; no data | raw ac3/eac3 demux+mux; E-AC-3 dependent-substream merge in the parser |
| FLAC | native decoder + symphonia adapter; no data | native encoder M1: fixed/LPC subframes, no exhaustive search | FATE `fate_codec_flac_native.rs` |
| MP1/MP2/MP3 | symphonia adapter; no data | native MP2 (`mp2_native`) and MP3 (`mp3_native`: MPEG-1 CBR, long blocks, mono/stereo) | `mp3_native` is linked by the CLI but missing from the committed README matrix - regenerate it |
| Opus | rusty-opus adapter; SILK RFC vectors bit-exact with libopus, CELT/hybrid f32 136-161 dB SNR | rusty-opus adapter: CBR/VBR/CVBR, FEC, DTX, mapping-family-1 multistream (3-8 ch) | resampler notes in [DIVERGENCES.md](DIVERGENCES.md) |
| Vorbis | native decoder + symphonia adapter; no data | vorbis-enc (aoTuV) adapter; no data | FATE decode and encode tests |
| WavPack | symphonia adapter; no data | - | - |
| ALAC | symphonia adapter; no data | - | - |
| TTA | native decoder; no data | - | tta demux format |
| PCM | native + symphonia, every integer/float format listed in the matrix | same | - |
| ADPCM IMA/MS | symphonia adapter; no data | - | - |

## Subtitle codecs

| Codec | Decode | Encode | Notes |
|---|---|---|---|
| mov_text (3GPP timed text) | native | native | MP4 mux/demux; SRT roundtrip byte-identical, FFmpeg mov_text demux exact text/timestamps; ASS positioning and karaoke styling are not represented |
| PGS | native decoder + oxideav sub-image adapter; no data | oxideav sub-image adapter | sup demux; Matroska PGS mapping |
| DVD/VobSub | native dvdsub decoder; no data | - | - |
| DVB bitmap subtitles | oxideav sub-image adapter; no data | oxideav sub-image adapter | `dvbsub_oxideav` |
| SRT | oxideav subtitle adapter | oxideav adapter + native raw SRT muxer | CLI maps/transcodes (`-map 0:s`, PR #57) |
| WebVTT | oxideav subtitle adapter | oxideav adapter + native raw WebVTT muxer | text subtitle demux from the source pipeline is branch-only |
| ASS/SSA | oxideav subtitle adapter | oxideav adapter + native raw ASS muxer | - |

## Containers

| Container | Demux | Mux | Notes |
|---|---|---|---|
| MP4/MOV | yes | yes | mov_text subtitles; fragmented MP4 output is branch-only (`agent/mp4frag-rebase`) |
| Matroska | adapter (`mkv_symphonia`) | native | H.264/HEVC/subtitle track mapping |
| WebM | yes | yes | Matroska subset |
| MPEG-TS | yes | yes | - |
| Ogg | yes | yes | - |
| FLV | yes | yes | - |
| AVI | yes | - | an `oxmpeg-format-avi-mux` crate exists in the tree but the CLI does not link it |
| WAV | yes | yes | W64 and RF64 mux modes |
| FLAC | yes | yes | - |
| AIFF/AIFF-C | yes | yes | - |
| AC-3/E-AC-3 | yes | yes | - |
| ADTS | - | yes | raw AAC demux (`aac`) |
| MP2/MP3 | mp3 yes | mp3 yes, mp2 yes | - |
| IVF | yes | yes | - |
| MXF | yes | - | OP1a/OP-Atom |
| Raw video | H.264/HEVC/MJPEG demux only; rawvideo demux+mux | - | - |
| PNG/WebP image | yes | yes | - |
| Subtitle | SRT yes | SRT yes, ASS and WebVTT yes | - |
| CAF | native demux crate linked by the CLI | - | the committed README matrix currently lists only `caf_symphonia` |

Sources: the documents linked above plus the generated README matrix. For
per-codec detail read the linked doc instead of expanding this page; for
FFmpeg behavioural differences see [DIVERGENCES.md](DIVERGENCES.md).
