// JPEG XL support for Oxmpeg - milestone plan (M0 scoping, M1 implemented)
//
// Status: M0 + M1 parser + M2a entropy foundation + M2b modular still
// decoding implemented in codecs/oxmpeg-codec-jpegxl. VarDCT pixel
// decoding does not exist yet (clean Unsupported).
// Reference tree used for all FFmpeg citations: /var/cache/zstd5/ffmpeg-src-w61
// (the ./FFmpeg submodule directory in the main worktree is empty in this
// environment). Oracle tools: cjxl/djxl v0.13.0 and system ffmpeg with
// libjxl encoders/decoders (libjxl, libjxl_anim).
//
// ## 1. Inventory (verified 2026-12-14, base ebf6447)
//
// - Oxmpeg tree: no JPEG XL support. No CodecId variant, no codec crate, no
//   demuxer. The only hit for "jxl" in the Rust tree is the string
//   "image/jxl" in formats/oxmpeg-format-ogg/src/mapping.rs (Ogg skeleton
//   mapping), which does not imply any decoding capability.
// - FFmpeg (w61) reference implementation status:
//   - libavcodec/jpegxl.h - common enums: frame encoding (VarDCT=0,
//     Modular=1), frame type (Regular/LF/ReferenceOnly/SkipProgressive),
//     blend modes, extra channel types, colour space (RGB/Gray/XYB),
//     white point, primaries, transfer characteristics. Signatures:
//     codestream 0xFF0A (LE 0x0aff), container 12-byte box
//     0000000c 4a584c20 0d0a870a (LE64 0x204c584a0c000000).
//   - libavcodec/jpegxl_parse.{c,h} - NATIVE header parser only:
//     ff_jpegxl_parse_codestream_header (image header) and
//     ff_jpegxl_collect_codestream_header (ISOBMFF jxlc/jxlp assembly,
//     incl. largesize and size-0 boxes, jxlp last-box high bit).
//   - libavcodec/jpegxl_parser.c - native AVCodecParser: frame header
//     parsing incl. entropy_decoder_init/read_symbol used for (a) skipping
//     an entropy-coded ICC profile and (b) permuted-TOC decoding. That
//     entropy machinery (prefix codes + ANS, hybrid-Uint config, LZ77
//     window) exists in FFmpeg ONLY as bitstream plumbing for the parser;
//     it decodes no pixels.
//   - libavcodec/libjxldec.c / libjxlenc.c / libjxl.{c,h} - the actual
//     decoder/encoder are wrappers around libjxl (FFI). FFmpeg ships NO
//     native JPEG XL pixel decoder. Mimicking that is not an option here:
//     oxmpeg policy is pure Rust, no FFI except optional hardware adapters
//     after the software path is finished. A libjxl-linked decoder would
//     be a last-resort adapter, explicitly not the shipped path.
//   - libavformat/img2dec.c jpegxl_probe: container signature, or FF0A plus
//     successful ff_jpegxl_parse_codestream_header(validate=5).
//   - libavformat/jpegxl_anim_dec.c: separate jpegxl_anim demuxer with
//     AV_CODEC_ID_JPEGXL_ANIM (269), because a still-image pipe demuxer
//     cannot frame-split animations; the whole file is one packet and the
//     animation header bit offset drives timestamps (timebase from the
//     image header animation bundle: den U32(100,1000,1,1), num
//     U32(1,1001,1,1)).
//   - libavformat/isom tags: FFmpeg's movie/mp4 code has NO jxlc/jxlp box
//     handling; JXL container support lives only in jpegxl_parse.c and the
//     anim demuxer. (Do not look for it in isom.c.)
//   - Codec IDs (verified by compiling against /usr/include/libavcodec/
//     codec_id.h): AV_CODEC_ID_JPEGXL = 255, AV_CODEC_ID_JPEGXL_ANIM = 269,
//     AV_CODEC_ID_WEBP = 170 (not claimed by this slice; a parallel WebP
//     effort owns that slot). Note oxmpeg's existing discriminants deviate
//     from current FFmpeg for a few codecs (Vp9 167 vs FFmpeg 166, Av1 225
//     vs 222), so 255 was checked to be free in oxmpeg's table and to match
//     current FFmpeg.
//   - FATE coverage in FFmpeg for JXL is parser/demuxer level only
//     (tests/fate/jxl.mak: anim-demux framecrc -c copy, parser tests
//     small-ext-box / multiframe-permuted-toc / parse-empty-box) because
//     pixel decoding is libjxl's job there.
//
// ## 2. Codestream structure (from the FFmpeg parsers + spec constants)
//
// Bare codestream:
//   signature FF0A
//   ImageHeader (bit-packed, LSB-first):
//     SizeHeader: 1 bit small/large. Small: (u5+1)<<3 height, ratio u3
//       (1, 12/10, 4/3, 3/2, 16/9, 5/4, 2, manual), manual width (u5+1)<<3.
//       Large: 1+U32(0,0,0,0; 9,13,18,30) for height/width. Validate:
//       dims <= 1<<18 and (w>>4)*(h>>4) <= 1<<20 (FFmpeg probe limits).
//     all_default u1; if 0, extra_fields u1.
//     Extra fields: orientation u3 (>3 swaps display w/h), optional
//       intrinsic SizeHeader, optional PreviewHeader (validate <=4096),
//       optional AnimationHeader (tb den/num U32s, loop count U32, timecodes u1).
//     If !all_default: BitDepth (float: mantissa U32 + exp u4; int:
//       U32(8,10,12,1;0,0,0,6)), modular_16bit_buffers must be 1,
//       num_extra_channels U32(0,1,2,1;0,0,4,12) <= 4, per-channel
//       ExtraChannelInfo (default_alpha u1 or enum type, bit depth,
//       dim_shift, name, alpha_associated, spot-colour RGBA16, CFA pattern),
//       xyb_encoded u1, colour encoding bundle (all_default u1;
//       have_icc u1; csp Enum; if !icc: white point Enum (+custom xy),
//       primaries Enum (+custom xy x6) unless Gray, transfer (gamma u24-bit
//       or Enum), rendering intent Enum), tone mapping (49 bits when
//       extra_fields and not default), extensions (U64 mask + U64 lengths).
//     Default transform bundle (opsin inverse matrix / weights, skipped).
//     Zero padding to byte boundary when no ICC follows.
//   [ICC profile, entropy-coded, brsize = U64, ANS/prefix-coded bytes]
//   Frame(s): FrameHeader, TOC, group data.
//     FrameHeader prefix (parsed in M1): all_default u1; frame_type u2,
//       encoding u1 (0 VarDCT, 1 Modular), flags U64 (noise/patches/
//       splines/use_lf/...), [do_yCbCr u1 if !xyb, jpeg upsampling u6],
//       upsampling U32(1,2,4,8), extra-channel upsampling 2 bits each,
//       modular group_size_shift u2 or VarDCT xqm/bqm u6,
//       num_passes U32(1,2,3,4;0,0,0,3) (+downsampling tables),
//       LF: lf_level u2 or crop flag; crop x0/y0 signed U32s, w/h U32s,
//       blend mode per colour+extra channel, [duration U32, timecodes 32b],
//       is_last u1, save_as_ref u2, save_before_ct u1, name.
//       Restoration filter (restd/gab/custom), EPF (custom sharpness/
//       weight/sigma), extensions x2.
//     TOC: permuted flag u1 -> if set, entropy decoder reads permutation;
//       else sequential. Then per-group byte sizes U32(0,1024,17408,
//       4211712; 10,14,22,30), byte-aligned.
//     Payload per group: ANS/prefix entropy-coded coefficients (VarDCT:
//       quantized DCT coefficients in XYB; modular: ANS-coded channel
//       values with predictors + palette/transforms), then reconstruction
//       (IDCT / modular predictors, upsampling, colour conversion Opsin/
//       XYB -> linear sRGB-ish, alpha unpremultiply, 8/16/float output,
//       gamma/ICC via CICP or embedded profile).
//
// ISOBMFF container: signature box (see above), ftyp (brand "jxl "),
//   then either one jxlc box (whole codestream) or a sequence of jxlp
//   boxes (BE32 index, high bit = last, payload = codestream chunk), plus
//   free/skip/JUMB (jumb, incl. Exif/XMP/ICC supers) boxes that the
//   codestream collector ignores. Size field 1 = 64-bit largesize,
//   0 = to end of file.
//
// Colour management: CICP-like bundle in the image header (primaries /
//   white point / transfer / rendering intent enums = the nclx fields),
//   or an embedded ICC profile (have_icc) that is itself entropy-coded
//   with the same ANS machinery plus a varlen output-size prefix.
//   FFmpeg's parser maps (wp=D65, primaries, trc) onto BT.709/P3/BT.2020
//   and transfer enums (see populate_fields in jpegxl_parser.c).
//
// Entropy coding (the M2 wall): hybrid-Uint tokens (config: split exponent,
//   msb/lsb in token), distributions as either simple/flat prefix codes or
//   full prefix-code tables or ANS frequency tables (4096 total), optional
//   LZ77 over a 1<<20 symbol window, contexts clustered via cluster map.
//   FFmpeg's jpegxl_parser.c implements read_prefix_symbol / read_ans_symbol
//   / decode_hybrid_varlen_uint / entropy_decoder_init (~600 lines incl.
//   table building) purely to skip ICC profiles and permuted TOCs.
//
// ## 3. Oracle workflow and samples
//
// Reference outputs are produced ONLY with external tools; oxmpeg code must
// never link libjxl. Workflow for every later milestone:
//
//   cjxl INPUT OUTPUT --container=0|1 --modular=0|1 --distance=D
//        --alpha_distance=D --effort=7      (encode test corpus inputs)
//   djxl FILE.jxl REF.ppm|pgm|pam            (pixel reference)
//   ffmpeg -i FILE.jxl -f framemd5 -         (frame hash reference)
//   ffmpeg -i SRC -i REF -filter_complex psnr -f null -   (PSNR baseline)
//
// M0 corpus is generated under /var/cache/zstd5/jxl-m0/{src,samples,ref}
// (machine-local, not committed as binaries): PPM/PGM/PAM sources
// (rgb64x48 gradient, gray32x24, rgba64x48 PAM, rgb16x16 two-colour) encoded
// with cjxl v0.13.0 as: modular lossless (bare + container), VarDCT lossy
// d=1.0 (bare + container, gray + RGB + RGBA), gray modular lossless, plus
// two SYNTHETIC repackagings of the bare modular file (split into jxlp
// boxes with a free box interleaved, and a largesize jxlc box) - both
// verified to decode pixel-identically under djxl.
// Baselines recorded: ref/*.framemd5.txt, ref/PSNR.txt (lossy RGB avg
// 26.27 dB, gray 52.58 dB, RGBA 27.52 dB; lossless = inf), samples.json /
// samples/REGISTRY.md with exact cjxl arguments and sha256 of every file.
//
// For later milestones add, at minimum: a >1-group image (e.g. 512x512 or
// larger, plus upsampling 2x/4x and a reference-only/LF progressive file),
// an ICC-profile file (cjxl --icc_pathname or a Display-P3-encoded PNG
// input), an animated file (cjxl on APNG/GIF), a float/HDR file (PFM), a
// JPEG-reconstruction file (lossless JPEG input), and the FFmpeg FATE JXL
// samples (belgium, lenna-256, newton, icos4d, orange, l, concat-empty-box
// if obtainable). Pixel parity gate: framemd5 of oxmpeg output must equal
// the djxl/ffmpeg framemd5 for lossless files; for lossy files the gate is
// bit-exact framemd5 once the decoder claims parity, and PSNR >= the
// recorded baseline until then. No milestone may be declared done on
// header-only tests.
//
// ## 4. Milestones
//
// M1 - container + codestream/image header + frame header prefix (DONE here)
//   Scope: codecs/oxmpeg-codec-jpegxl parser (this slice), CodecId::JpegXl.
//   Effort: days. Risk: low (direct port of FFmpeg's two header parsers).
//   Gate: header fields match ffprobe/djxl for the M0 corpus; truncated and
//   mutated inputs never panic; cargo test/fmt/clippy green.
//
// M2a - entropy foundation (ANS + prefix + hybrid Uint + LZ77 window) (DONE)
//   Landed in entropy.rs + vlc.rs: distribution bundles (simple, flat and
//   complex histograms, cluster maps incl. nested bundles and MTF, canonical
//   prefix codes, ANS alias tables), rANS symbol decoding with the LZ77
//   window, and both FFmpeg consumers wired in frame.rs/lib.rs: the
//   permuted TOC and the entropy-coded ICC profile. Every M0/M2a sample now
//   parses to the last frame and consumes its codestream exactly.
//   Effort: 1-2 weeks with heavy unit tests. Risk: medium-high (table
//   building bugs are silent; needs symbol-level differential tests against
//   FFmpeg's parser on permuted-TOC and ICC files).
//
// M2b - modular lossless stills (DONE for the supported subset below)
//   Landed in modular.rs on the M2a entropy layer: DC-global stream
//   (global MA tree + histograms, DC-quant prologue), DC and AC modular
//   groups (incl. permuted TOC section order and multi-pass brackets),
//   MA-tree context modelling with all spec predictors incl. the
//   weighted predictor, RCT (incl. YCoCg form), palette (explicit,
//   implicit cube and delta entries, delta predictors incl. weighted),
//   and squeeze (explicit and default parameters). Output: interleaved
//   integer samples for single regular frames, upsampling 1, non-XYB
//   non-YCbCr colour, integer bit depth up to 16, Gray/RGB(+alpha).
//   Gate: bit-exact vs djxl on every modular corpus sample (small,
//   RGBA, container/jxlp/largesize variants, ICC-carrying, and the
//   512x512 multi-group files in both TOC orders), verified as
//   framemd5 equality (MD5 of the interleaved payload).
//   Remainder (clean Unsupported, entry point for later work): VarDCT
//   frames (M3), XYB-encoded modular frames and XYB-to-RGB conversion,
//   YCbCr colour transform with chroma subsampling, frame upsampling
//   and extra-channel upsampling, float samples, associated alpha,
//   patches/splines/noise/LF-frame flags, cropped/partial frames and
//   multi-frame/animation input, decoder registry wiring.
//   Effort: 2-4 weeks for small/single-group, more for full modular
//   (MA predictors, palette, ICC/XYB cases). Risk: high.
//
// M3 - VarDCT lossy stills
//   Scope: LF global DC, AC group decoding (DCT quantisation tables,
//   coefficient contexts, chromatic subsampling patterns), inverse DCT
//   8x8 (and the other DCT sizes), patches/splines/noise (can defer:
//   reject files whose flags require them), upsampling, XYB->RGB opsin
//   inverse, EPF. Bit-exact gate is hard; PSNR gate first, framemd5 when
//   claiming parity.
//   Effort: 4-8+ weeks. Risk: highest (float/int rounding parity, DCT
//   coefficient layout, LF upsampling filters are all tables from the spec).
//
// M4 - colour management, animation, metadata
//   Scope: embedded ICC (decode with M2a machinery, then CMS conversion -
//   needs an ICC engine decision: applying CICP enums maps to existing
//   oxmpeg color primaries/transfer; full ICC is a separate project),
//   float16/float32 samples, animation demux (jpegxl_anim equivalent:
//   one packet, frame durations -> timestamps, blend modes, canvas
//   resets, reference frames), JPEG reconstruction boxes (JUMB/jbrd),
//   Exif/XMP boxes exposure.
//   Effort: 3-6 weeks incremental. Risk: medium (animation frame
//   compositing state), high for ICC if full fidelity is required.
//
// Honest total for a full native decoder (M2a+M2b+M3+M4 to bit-exact
// framemd5 parity on the broad corpus): roughly 3-6 engineer-months for a
// strong Rust/FFmpeg porter, dominated by M2b-M3. The header layer (M1) is
// under 5% of that. Anyone quoting less is skipping entropy or parity.
