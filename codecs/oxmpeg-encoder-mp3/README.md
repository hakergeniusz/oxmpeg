# oxmpeg-encoder-mp3

Native pure-Rust MP3 (MPEG audio layer III) encoder, the Layer III companion of
`oxmpeg-encoder-mp2` (issue #36).

The polyphase analysis filterbank is shared with the Layer II encoder
(`oxmpeg_encoder_mp2::filterbank`, FFmpeg `libavcodec/mpegaudioenc.c`); the
Layer III-specific parts live here: the 18-point MDCT hybrid filterbank, the
Huffman code tables (FFmpeg `mpegaudiodec_common.c`), scalefactor bands, side
info and main-data writing.

## What works

- MPEG-1 Layer III frames at 44.1, 48 and 32 kHz, mono and stereo, CBR
  (every MPEG-1 Layer III bitrate; 128 kbit/s when none is requested).
- Correct four-byte frame headers (sync, MPEG-1, Layer III, no CRC, bitrate,
  sample rate, padding bit, channel mode) and MPEG-1 side info
  (32 bytes stereo, 17 mono).
- Polyphase analysis + 18-point MDCT per granule, long blocks.
- Joint stereo: an intensity-stereo region above 8 kHz (per-band panning
  positions; the right channel is rebuilt from the left one) with a
  least-squares fit test, and M/S as the fallback for frames where intensity
  does not fit.  `mode_extension` carries the choice; the two are never
  combined in one frame.
- Huffman coding with the standard Layer III tables (all 15 code tables plus
  the quad tables), chosen per unit by cost; canonical code assignment matches
  `ff_vlc_init_from_lengths`.
- Per-scalefactor-band scalefactors from a minimal psychoacoustic model (band
  energy relative to the loudest band) and a global gain binary-searched to
  spend the frame budget.
- Self-contained frames: `main_data_begin` is 0, no bit reservoir.
- The output decodes without errors with the system `ffmpeg` (`-f null -`)
  and with oxmpeg's MP3 demuxer + symphonia decoder; frame count, duration
  and packet PTS are checked by the tests.

## Gaps (next milestones)

- **Spectral reconstruction is not yet faithful.** The stream is syntactically
  valid and every unit's Huffman payload is consumed exactly (verified with a
  reference parser), but the decoded waveform does not yet match the source
  sample-for-sample; the analysis-to-decoder MDCT normalization needs to be
  matched exactly against the reference IMDCT. `Mpa3Encoder::set_mdct_gain`
  is the tuning hook for that work.
- No short blocks / window switching (block_type 2, mixed blocks).
- The joint-stereo decisions are heuristic: no masking model weighs the
  M/S or intensity error against the saved bits, and the 8 kHz intensity
  floor is a fixed constant tuned at 128 kbit/s.
- No bit reservoir (`main_data_begin` is always 0), so each frame is limited
  to its own main data.
- MPEG-2 / MPEG-2.5 LSF (22.05/24/16 kHz and below) are rejected.
- The psychoacoustic model is a first cut: no spreading function, no masking
  threshold, no ATH; scalefactors only shift bands by up to 14 gain units.
- No `scfsi` sharing between granules, no preflag.
- Not bit-identical with FFmpeg's (LAME-backed) MP3 encoder; parity was not a
  goal for this milestone.

## Layout

- `src/mpa3.rs` - frame encoder: header, side info, quantization, bit budget.
- `src/mdct.rs` - 18-point MDCT with the long-block sine window.
- `src/huffman.rs` - encoder-side canonical Huffman codes and writers.
- `src/huffman_tables.rs` - generated from the FFmpeg reference tables.
- `src/tables.rs` - band widths, bitrate table, `table_select` data, quads.
- `src/bitwriter.rs` - MSB-first bit writer.

## Testing

```
cargo test -p oxmpeg-encoder-mp3
```

The integration tests encode fixtures, assert the frame headers, demux the
result through `oxmpeg-format-mp3-demux`, decode with symphonia and (when
available) the `ffmpeg` CLI, and compare sample counts and durations.
