//! Shared harnesses for the oxmpeg demuxer fuzz targets.
//!
//! Every harness feeds arbitrary bytes through a seekable in-memory cursor
//! into one demuxer. Malformed input is expected to surface as `Err`; the
//! harness stops there. A panic, abort, hang or unbounded allocation is a bug
//! and is what the targets are looking for.
//!
//! The crate is also the `cargo test` entry point on stable toolchains:
//! the smoke test at the bottom replays the seed corpus and deterministic
//! mutations through the same harnesses without libFuzzer, so the harness
//! logic can be validated without a nightly compiler.

#![forbid(unsafe_code)]

use std::io::{Cursor, Read, Seek, SeekFrom, Write};

use oxmpeg_core::error::Result;
use oxmpeg_format::demuxer::{Demuxer, SeekFlags};
use oxmpeg_format::io::{BufferedIo, IoContext};

/// Upper bound on the bytes handed to one demuxer call (1 MiB). Larger
/// inputs only slow the fuzzer down; real seeds are far smaller.
const MAX_INPUT: usize = 1 << 20;

/// Upper bound on packets read per input. A demuxer that keeps returning
/// packets without consuming input would otherwise spin forever.
const MAX_PACKETS: usize = 4096;

/// Seekable in-memory I/O context over the fuzz input.
struct MemIo {
    cursor: Cursor<Vec<u8>>,
}

impl MemIo {
    fn new(data: &[u8]) -> Self {
        Self {
            cursor: Cursor::new(data.to_vec()),
        }
    }
}

impl IoContext for MemIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        Ok(self.cursor.read(buf)?)
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        Ok(self.cursor.write(buf)?)
    }

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        Ok(self.cursor.seek(pos)?)
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.cursor.stream_position()?)
    }

    fn size(&mut self) -> Result<u64> {
        Ok(self.cursor.get_ref().len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }
}

/// Drive one demuxer over `data`: parse the header, then drain packets.
///
/// When `seek` is set, the first packet's timestamp is used to exercise the
/// demuxer's seek path too. Every error simply ends the run; only panics and
/// non-termination are failures.
fn run(demuxer: &mut dyn Demuxer, data: &[u8], seek: bool) {
    let data = &data[..data.len().min(MAX_INPUT)];
    let mut io = BufferedIo::new(Box::new(MemIo::new(data)));

    if demuxer.read_header(&mut io).is_err() {
        return;
    }

    let mut seeked = false;
    for _ in 0..MAX_PACKETS {
        let packet = match demuxer.read_packet(&mut io) {
            Ok(packet) => packet,
            Err(_) => return,
        };
        if seek && !seeked {
            seeked = true;
            let target = packet.pts.saturating_add(1);
            let _ = demuxer.seek(&mut io, packet.stream_index, target, SeekFlags::empty());
        }
    }
}

/// Feed `data` to the WebM/Matroska (EBML) demuxer.
pub fn demux_ebml(data: &[u8], seek: bool) {
    let mut demuxer = oxmpeg_format_webm::WebmDemuxer::new();
    run(&mut demuxer, data, seek);
}

/// Feed `data` to the MP4/MOV demuxer.
pub fn demux_mp4(data: &[u8], seek: bool) {
    let mut demuxer = oxmpeg_format_mp4::demuxer::Mp4Demuxer::new();
    run(&mut demuxer, data, seek);
}

/// Feed `data` to the Ogg demuxer.
pub fn demux_ogg(data: &[u8], seek: bool) {
    let mut demuxer = oxmpeg_format_ogg::OggDemuxer::new();
    run(&mut demuxer, data, seek);
}

/// Structured input for the MP4 target: raw bytes plus a seek toggle.
#[derive(Debug, arbitrary::Arbitrary)]
pub struct Mp4Input<'a> {
    /// Bytes handed to the demuxer.
    pub data: &'a [u8],
    /// Whether to exercise the seek path after the first packet.
    pub seek: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64 PRNG, so a failing smoke run reproduces.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    fn corpus(target: &str) -> Vec<Vec<u8>> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("corpus")
            .join(target);
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return Vec::new();
        };
        let mut files: Vec<Vec<u8>> = entries
            .filter_map(|entry| {
                let path = entry.ok()?.path();
                path.is_file().then(|| std::fs::read(path).ok())?
            })
            .collect();
        files.sort();
        files
    }

    /// Apply a few random mutations to `seed`.
    fn mutate(rng: &mut Rng, seed: &[u8]) -> Vec<u8> {
        let mut out = seed.to_vec();
        if out.is_empty() {
            out.push(rng.next() as u8);
        }
        for _ in 0..(rng.next() % 4 + 1) {
            match rng.next() % 5 {
                0 => {
                    let i = (rng.next() as usize) % out.len();
                    out[i] ^= 1 << (rng.next() % 8);
                }
                1 => {
                    let i = (rng.next() as usize) % out.len();
                    out[i] = rng.next() as u8;
                }
                2 => {
                    let i = (rng.next() as usize) % out.len();
                    out.truncate(i.max(1));
                }
                3 => {
                    let i = (rng.next() as usize) % (out.len() + 1);
                    out.insert(i, rng.next() as u8);
                }
                _ => {
                    let i = (rng.next() as usize) % out.len();
                    let j = (rng.next() as usize) % out.len();
                    out.swap(i, j);
                }
            }
        }
        out
    }

    /// Replay every seed and a batch of mutations through each harness.
    /// Any panic inside a demuxer fails this test, which is the whole point.
    #[test]
    fn harnesses_survive_seeds_and_mutations() {
        const MUTATIONS: usize = 5000;
        let targets: [(&str, fn(&[u8], bool)); 3] = [
            ("demux_ebml", demux_ebml),
            ("demux_mp4", demux_mp4),
            ("demux_ogg", demux_ogg),
        ];
        let mut rng = Rng(0x5eed_1234_abcd_ef01);

        for (name, harness) in targets {
            let seeds = corpus(name);
            for seed in &seeds {
                harness(seed, true);
            }
            for i in 0..MUTATIONS {
                let base = if seeds.is_empty() {
                    let len = (rng.next() as usize) % 512;
                    (0..len).map(|_| rng.next() as u8).collect()
                } else {
                    seeds[(rng.next() as usize) % seeds.len()].clone()
                };
                let input = mutate(&mut rng, &base);
                harness(&input, i % 2 == 0);
            }
            // Pure random bytes reach the header parsers without needing a
            // valid container prefix.
            for _ in 0..MUTATIONS / 5 {
                let len = (rng.next() as usize) % 2048;
                let input: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
                harness(&input, false);
            }
        }
    }
}
