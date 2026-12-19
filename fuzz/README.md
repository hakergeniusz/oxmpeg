# Demuxer fuzzing

[cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) targets for the container
demuxers. Each target feeds arbitrary bytes through a seekable in-memory cursor
into one demuxer and drains packets until the demuxer returns an error. The
demuxer must never panic, abort or hang on malformed input: a bad file is
supposed to come back as `Err`.

## Targets

| Target | Demuxer | Format |
|---|---|---|
| `demux_ebml` | `oxmpeg_format_webm::WebmDemuxer` | Matroska / WebM (EBML) |
| `demux_mp4` | `oxmpeg_format_mp4::demuxer::Mp4Demuxer` | MP4 / MOV box parser |
| `demux_ogg` | `oxmpeg_format_ogg::OggDemuxer` | Ogg pages |

`demux_mp4` takes a structured input (`Mp4Input`: bytes plus a seek toggle) via
the `arbitrary` derive; the other two take a raw `&[u8]`.

## Layout

```
fuzz/
  Cargo.toml          own workspace (kept out of the oxmpeg workspace)
  fuzz_targets/*.rs   one libFuzzer entry point per target
  src/lib.rs          shared harnesses + stable-toolchain smoke test
  corpus/<target>/    committed seed corpus (small real files)
```

## Prerequisites

```sh
cargo install cargo-fuzz
rustup toolchain install nightly
```

libFuzzer needs nightly for sanitizer coverage.

## Run

```sh
cd fuzz
cargo +nightly fuzz run demux_ebml
cargo +nightly fuzz run demux_mp4
cargo +nightly fuzz run demux_ogg

# brief run
cargo +nightly fuzz run demux_ebml -- -max_total_time=60
```

The seed corpus is `fuzz/corpus/<target>/`; libFuzzer adds newly discovered
inputs there as well. Crashes land in `fuzz/artifacts/<target>/`.

## Reproduce and minimize a crash

```sh
cargo +nightly fuzz run demux_ebml artifacts/demux_ebml/crash-<hash>
cargo +nightly fuzz tmin demux_ebml artifacts/demux_ebml/crash-<hash>
```

Then add the minimized input to `corpus/demux_ebml/` as a regression seed.

## Without nightly / cargo-fuzz

`cargo test --manifest-path fuzz/Cargo.toml --lib` runs the smoke test on a
stable toolchain: it replays every committed seed and a deterministic batch of
mutations through all three harnesses, so panics in the harness/demuxer wiring
still fail CI locally. It does not replace coverage-guided fuzzing.

## Corpus

Seeds are the smallest real samples available: the committed `oxmpeg-play`
subtitle fixtures, small FATE samples, and short generated Ogg files. Keep
seeds small; a few kilobytes is enough to reach the interesting parsers.
