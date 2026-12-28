# Changelog

All notable changes to Oxmpeg (formerly Wedeo) are recorded here. Entries are
grouped by subsystem in the style of FFmpeg's changelog, one line per item, with
the pull request number (`#NNN`) or commit hash for each item. Earlier releases
(v0.1.x, v0.2.0, v0.2.1) predate this file; see the git tags.

## v0.3.0 - 2026-12-14

Backfilled from the `v0.2.1..v0.3.0` history (152 commits). The tag was cut on
2026-12-14; this entry was written afterwards, since no CHANGELOG existed at
release time.

### Codecs / decoders

- H.264: 4:4:4 decode support (`3f49ce80`), FMO slice groups (`f38b54f8`), SP/SI slices per H.264 8.5.2 (`5a216a54`)
- H.264: PAFF/MBAFF field decoding aligned with FFmpeg - field POC ordering, per-field reference marking, deblock deferral, CABAC field-MB contexts and direct-mode reference views (`949f8107`, `d4ed4c40`, `d1970286`, `d2290ff5`, `033ddbb2`)
- H.264: interior fast paths for high-bit-depth motion compensation (`dffa7ce1`); CABAC init states pinned against FFmpeg ground truth (`62877bf3`)
- HEVC: auxiliary alpha layer decoded into YUVA420P output (`c25aa62d`); pictures output with display-order PTS (`32c48b40`)
- HEVC: tile, RASL and parameter-set handling mirrored from FFmpeg (`8180dc0b`, `d3f14419`), per-slice-segment RPL kept (`1cc3f42b`), large tile grids parsed (`0053956b`)
- HEVC: damaged-picture and per-CTB filtering behaviour, deblock boundaries across tiles/slices and SPS-based cropping (`8151f35a`, `fd6bdc8a`)
- HEVC: 9/10/12-bit mono and 10/12-bit 4:2:2/4:4:4 format mapping (`0053956b`, `cc3c6883`); faster IDCT kernels (`fbcbcc80`)
- AAC: native AAC-LC decoder and ADTS demuxer (`96cfab37`), HE-AAC SBR (`90ea00a2`), parametric stereo for HE-AAC v2 (`8c005084`), FFT-based IMDCT (`619f9783`), corrected QMF numerics (`812594b5`)
- Opus: bit-exact SILK/CELT/hybrid via rusty-opus (`093c66d3`), decoding fixed at 48 kHz regardless of container rate (`d0aa2a75`), multistream surround (`10a2f8c1`)
- WebM: BlockGroup blocks and DiscardPadding (`88d914a7`); MP4: mid-stream sample-description changes (`5d9a6fc1`)
- FATE: keep decoding after a corrupt packet (`14cf8a6a`)

### Codecs / encoders

- H.264: Baseline intra encoder with I_PCM IDR (`b0b3e73e`), I_16x16 CAVLC (`a22f396e`), I_4x4/I_8x8 modes (`95635a63`), P pictures with motion-compensated prediction (`eea054c4`), P_8x8 and RD sub-partitions (`ee2b5021`, `de455964`), P_16x8/P_8x16 (`ce1fe60b`)
- H.264: CABAC entropy coding (`c3f4fdd9`, extended to I_4x4/I_8x8/P_8x8 in `fd6dc01a`), in-loop deblocking (`8b538e0e`), bitrate rate control and raw YUV CLI encoding (`bcafc41f`)
- H.264: B slices with direct mode (`8ff16d51`), B sub-partitions/L1/temporal direct (`1168d23b`), multiple reference frames per list (`6b69e622`), mixed B lists and weighted bipred (`60799ed1`)
- H.264: MBAFF parameter sets and pair syntax (`767e02af`), field-coded intra pairs (`0128d544`), field-coded inter pairs (`c5025d30`); SATD-based motion search (`dbd22f6f`)
- HEVC: IDR intra encoder with I_PCM pictures (`ccf44afd`), transform-coded intra (`953932e4`), P-slice inter coding (`b42b3ef1`), in-loop deblocking (`3a9ac55a`), SAO (`e578c6a9`), rate control (`796e257b`)
- HEVC: B slices (`bf96317b`), B QP offset in rate control (`57124734`), multiple B references with ref_idx (`79f5f48d`), joint bi-predicted MV refinement (`527c53d6`), transform-tree splits (`7a85f002`)
- VP9: keyframe bitstream scaffolding (M0, `79a28570`), intra residual coding (M1, `b4c1ea77`), partition search and full intra modes (M2, `7e4a8f53`), real RD decisions (`368ff9e1`), loop filter and per-block RD transform-size search (`695d0c6b`)
- AAC: AAC-LC encoder (M1, `4c555d2a`), stereo CPE/M-S/psy/twoloop (`1204122c`), TNS (`fcaf8f5c`), PNS (`70d331f3`), intensity stereo (`4d6c8d67`), FFT-based forward MDCT (`47129e4c`), outer rate-control retry loop (`efc39acc`), clipping avoidance (`b3e8e57d`)
- Opus encoder adapter via rusty-opus (M0, `6f2e5fc3`)

### Formats

- Chapter metadata across formats (`cab1c721`), with MP4 (`b3378d97`), Ogg (`a2ad9b3a`) and ID3 CHAP/CTOC (`c5da3472`) support
- Matroska/WebM subtitle track muxing (`cf76afbe`) and HDMV PGS subtitle mapping (`3f1a1c19`)
- MPEG-TS: SDT metadata parsing and dedicated PCR PIDs (`fe188d57`), program tables written by the muxer (`55864917`)
- MP3: Xing/Info VBR header (`845fd53d`); stream info probed when the header is incomplete (`d05bc0cf`)

### Filters

- Geometry transforms for crop and pad (`7369e50d`), geometry negotiation with auto-inserted scale (`b722d97f`), format conversion insertion during graph configuration (`3ec6b0f3`)
- CLI: filter graphs configured with automatic conversion (`28e3f85c`), `-filter_complex` wired into pipeline construction (`ec7d25bf`)

### Core / IO

- Interruptible reads and writes (`8dd9dd75`)
- PGS subtitle codec id (`1d63edc5`)

### CLI / player

- Correct subtitle codec classification in the CLI (`7dbc6755`)
- Player: chapter and paused seeks (`4aabdf53`), seek reimplemented with serial flushing (`bd39f621`)

### Build / CI

- Restore the Ubuntu archive when apt packages are missing (`b69bfa4a`)
- Pin suite binaries per run to stop cross-agent measurement corruption (`1e787649`)
- Route large temporary artifacts away from the system temp dir (`25b298f3`)
- Bump serde_json to 1.0.157 for recent advisories (`92e10e86`)

### Docs

- Measured status, conformance and performance documents refreshed (`aff605af`, `05e4f6fe`, `10dfc740`, `71be9d3f`, `b0f021b8`, `285d5a35`)
- H.264 encoder reference audit recorded in `CREDITS.md` (`416e04c9`); Opus decoder figures and crate references corrected (`c1156c71`)

## v0.4.0 - 2026-12-20

Work merged into `main` after the v0.3.0 tag.

### Codecs / decoders

- Native DVD/VobSub subtitle decoder (`dvdsub`) (#97)
- AC-3: E-AC-3 dependent substreams merged (#58)
- Opus: libopus stereo-to-mono decision mirrored at low rates (#88)
- HEVC: faster inter motion compensation and SAO CTB filtering (#17), faster intra prediction (`8d8e610c`, `d6ffec54`), non-CTB sizes coded via `conf_win` cropping (`3d5e4fb5`)
- rav1d adapter: every AV1 bit depth/layout mapped, chroma dimensions rounded up, unbounded timestamp fallback removed (#48)
- Vorbis adapter: output trimmed to the final granulepos (#76)
- Symphonia adapter ported to the 0.6 crate split (#69)
- AAC: configuration-0 PCE carried in ASC, ADTS and element order (`52f60c44`), mono/stereo fallbacks kept (`f479656b`)
- MJPEG: progressive (SOF2) JPEG decoding (#24), with progressive allocation and replay state bounded (`82284ced`)
- JPEG XL M1 codestream and container header parser (`af24da7b`); VC-1 M1 sequence, entry-point and frame-header parsing (`a92af893`)

### Codecs / encoders

- H.264: PAFF field-picture encoding (M5 I pairs, M6 P field references) (#12); Main profile and field-aware VUI signalled for PAFF (#71)
- H.264: constant-quality CRF mode and VBV constraint (#26); two-pass and streaming two-pass rate control (`9516c990`, `aa9787fa`); MBAFF B pictures (`ca0a2927`), RD adaptive MBAFF pair decision (`8f57bc89`)
- H.264: hi-depth chroma bilinear kernel unrolled 2-wide (#101)
- HEVC: hierarchical B QP allocation and anchor prioritisation (#10); SAO-aware weighted prediction (#52); weighted prediction (`dad8b6b2`); RD lambda corrected to the measured SSE-domain scale (#99)
- VP9: M5 inter frames (`aace07af`); M6 probability adaptation and golden reference (#55); `golden_interval = 0` disables GOLDEN (#86)
- VP8: keyframe-only native encoder (#74)
- AAC: multichannel encoding with PCE (#13); measured PNS/IS/TNS defaults (#53); stereo PNS gated on inter-channel coherence (#14); tuned psy and rate parameters (`280ca7f1`)
- MP3/MP2: native MP2 encoder and raw MP2 muxer (#20)
- Opus: stereo, audio mode and Ogg output (M1, `24ce0a1b`); multistream and VBR options (M2, #54)
- MJPEG: per-image optimal Huffman tables in the encoder (#19)
- WebP: VP8L lossless encoder with transforms and colour cache (#16, `59c5a138`); VP8 encoder wired into lossy WebP encoding (#91)

### Formats

- MP4: fragmented output for non-seekable streams (#9); mov_text/tx3g subtitle mux and demux (#11); edit lists for codec priming (`7be53f44`); short source tolerated during faststart relocation (#73); tx3g extradata and subtitle timing bounded (`4378a4a7`, `40e9a5e3`)
- Matroska/WebM seeking (#21); H.264/HEVC and other Matroska tracks exposed (`0b12bd5d`)
- AVI muxer (`1b029a3b`); MXF OP1a/OP-Atom demuxer (`aaa1a764`)
- FLAC native demuxer/muxer (`8497e3c8`); Wave64 demux and RF64 mux (`4eab4276`); MP3 demuxer (`2229d97f`); AC-3 raw demuxer/muxer (`1f4e6598`); AIFF/AIFF-C demuxer/muxer (`431d803c`)
- Raw video demuxer/muxer (#18); PNG decoder/encoder and format support (#27)
- Animated WebP decoder and demuxer (#50); WebP still-image decoder (`bd7a96fe`)
- Raw SRT/WebVTT/ASS subtitle muxers (`f62b9c67`); Matroska subtitle roundtrip gate (`ca8221cc`)
- VP9 superframe merge/split bitstream filter (`adfc424b`)
- IO: real seekability reported for FileIo handles (#75); HTTP protocol (`44e5d265`); TCP protocol (`707744d5`); pipe protocol and stdin/stdout (`d27241c2`); demuxer read_close lifecycle (`71d2c5c0`)
- Core: structured error context (`ebf64474`)

### Filters / CLI

- CLI: subtitle stream mapping and transcoding (#57); mov_text subtitle codec and CLI transcode path (#78)
- CLI: VC-1 and WMV3 classified as video (`7877c989`); duplicated OutputContext creation removed (`3cbf0779`)

### Adapters / hardware

- NVDEC: H.264 decode with YUV plane download (#72); NVDEC capability probe (`c9fa293a`)
- Vulkan video capability probe adapter, feature-gated (#49)

### Player

- Complete HEVC decoder linked and selection pinned (#68); tracing subscriber installed in main (`23af9fb1`); supported wgpu present mode selected (`abc2771e`)

### Build / CI

- Nextest slow-timeout raised for encoder suites (#8); ffmpeg installed in the Test job (#7); FFmpeg 9.1 required for interop assertions (#70)
- Dependabot grouping and limits tuned (#59), Symphonia kept out of grouped cargo updates (#64), actions-deps group bumped (#63)
- Deny/JVT/apt flake handling hardened (#81); FATE sample fetch timeout raised to 30 minutes (`562bad7d`), JVT vector download timeout raised (`28e62ecb`)
- FATE gates added for PGS, mov_text, VP8 encode and NVDEC adapters (#85); 1080p decode benchmark hardened with a per-run load/steal gate (#84)
- Test scratch directories isolated per process (#92, #93, #95)

### Docs

- PR-based merging adopted (#5); CodeRabbit review configuration added (#6)
- Status and codec documents refreshed (#47, #82, #83); stale CLAUDE.md references replaced with AGENTS.md (#28)
- AVI mux ffprobe allowlist entry retired (#89); TMPDIR kept on local disk (#90); required checks and known flakes documented (#56)
- H.264 decode benchmark added to the README (#51); B-picture QP offset tradeoff recorded (#77); HEVC thread dependence of the two damaged streams recorded (#100)

## v0.5.0 - 2026-12-23

297 commits since v0.4.0. Release assets (each with a `.sha256` sidecar):
Windows x86_64 installer (`-setup.exe`) and portable ZIP; Linux x86_64 AppImage,
`.deb`, `.rpm`, Arch Linux `.pkg.tar.zst`, tar.gz (x86_64 and aarch64), and
static musl tar.gz (x86_64). macOS, Windows ARM64, Flatpak and Snap builds were
not included in this release.

### Codecs / decoders

- Theora: native decoder with the keyframe intra path
- AAC: coupling channel elements (CCE), PNS state kept across flush, multichannel SBR (HE-AAC 5.1)
- WavPack lossless decoder, TTA (True Audio), Speex narrowband, DVB subtitles and CEA-708 captions
- PNG/WebP: animated PNG (APNG), adaptive row filters, EXIF/text metadata, ICC profiles and ALPH filtering
- TIFF baseline decoder; BMP decoder; HDMV PGS stream mapping in MPEG-TS
- H.264: wider SEI parsing, MBAFF B-picture implicit weights, undecoded-macroblock concealment, slice-boundary deblocking
- HEVC: scaling lists, tile and slice coverage, CTB-row wavefront filtering, faster SAO
- VP9 exact RD block search; VP8 GOLDEN/ALTREF references and keyframe scaling hints
- FLAC: SEEKTABLE seeking, 33-bit side values, M1 LPC order cap removed

### Codecs / encoders

- H.264: rolling intra refresh, hierarchical B pictures (`b_pyramid`), B-picture weighted prediction, multi-reference P search, bounded `mb_qp_delta`
- HEVC: slice segmentation, CABAC-context-priced RD decisions, half/quarter-pel SATD refinement
- AV1: partition tree across all superblocks with CDF adaptation (M3)
- Speex narrowband encoder; FLAC stereo channel assignment; MP3 joint stereo

### Formats

- ASF (WMV/WMA) demuxer and muxer; WavPack muxer; MPEG-PS demuxer
- HLS input demuxer plus HLS muxer; MPEG-DASH muxer with MPEG-TS segments
- Matroska: attachments, tags, laced blocks, live unknown-size output
- MP4: `colr`, iTunes/QuickTime metadata, `sdtp`, `sidx`, fragmented edit lists, `ctts`/`stss` alignment
- WAV: DISP and inst chunks, IMA/MS ADPCM, Wave64 size fields; AVI: `vprp`, OpenDML multi-RIFF in and out, audio frame regrouping
- Concat demuxer, ffmetadata, MicroDVD/SCC/EBU STL subtitle demuxers
- HTTP: cookies, custom headers, user agent, verified HTTPS with explicit opt-out

### Filters / CLI

- New `hue`, `eq`, `colorspace`, `fade` and `setpts`/`asetpts` filters
- `-filter_complex_script` and `-filter_script` CLI support
- ffprobe-style probe output, `-map_metadata`/`-map_chapters`, `-benchmark`, `-to`, `-ss` before input, `-f` format forcing, stream metadata specifiers
- Bitmap subtitle frames written as PNG image sequences
- Player: chapter navigation with titles and subtitle display options

### Docs / infra

- Architecture document, consolidated codec/format support index, per-crate READMEs, test coverage report
- Security and review policies; rustdoc warning cleanup; FATE temp-dir isolation
