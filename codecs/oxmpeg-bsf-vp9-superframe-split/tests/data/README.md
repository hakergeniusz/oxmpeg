# VP9 superframe fixtures

Generated with libvpx (via `vpxenc`) and the system FFmpeg, whose
`vp9_superframe` / `vp9_superframe_split` BSFs are the reference C code.

1. Encode a 60-frame 64x64 mandelbrot clip with alt-ref frames enabled
   (two-pass, `--lag-in-frames=25 --auto-alt-ref=1`). libvpx packs each
   alt-ref (invisible) frame and the following visible frame into one
   superframe, so the WebM output already carries superframes.
2. Demux the WebM to IVF, split the superframes by their index to obtain the
   naked frame sequence `x` (65 frames, 5 invisible), and write it back as
   `naked.ivf`.
3. `ffmpeg -i naked.ivf -c copy -f ivf merged.ivf`: the IVF muxer inserts
   FFmpeg's `vp9_superframe` BSF, producing the reference merge output
   `M(x)` (60 packets, 5 superframes).
4. `ffmpeg -i merged.ivf -c copy -bsf:v vp9_superframe_split -f framecrc -`
   reproduces `x` packet by packet (size + Adler-32).
5. Both `x` and `M(x)` decode to the same 60 frames with FFmpeg.

`merged.bin` is `M(x)` (the splitter input) and `split.bin` is `x` (the
expected splitter output). The `.bin` files are length-prefixed packet lists:
u32 big-endian packet count, then for each packet a u32 big-endian size
followed by the payload.
