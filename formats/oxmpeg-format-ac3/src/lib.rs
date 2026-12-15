#![forbid(unsafe_code)]
//! Raw AC-3 / E-AC-3 demuxer and muxer.
//!
//! - [`demux`]: splits a raw `.ac3`/`.eac3` byte stream into complete
//!   syncframes using the frame size coded in each header, and probes the
//!   stream like FFmpeg's `ac3_eac3_probe()`.
//! - [`mux`]: passthrough writer, FFmpeg's `ff_raw_write_packet()`.
//! - [`header`]: the AC-3 / E-AC-3 syncframe header parser and tables
//!   shared by both, ported from libavcodec/ac3_parser.c and ac3tab.c.
//!
//! Reference: FFmpeg `libavformat/ac3dec.c`, `libavformat/rawenc.c`,
//! `libavcodec/ac3_parser.c`.

pub mod demux;
pub mod header;
pub mod mux;

pub use demux::{Ac3Demuxer, probe};
pub use header::{
    AC3_HEADER_SIZE, AC3_SYNC_WORD, Ac3Header, Ac3ParseError, channel_layout, crc16_ansi,
    find_sync, parse_header,
};
pub use mux::Ac3Muxer;

#[cfg(test)]
mod tests {
    use oxmpeg_format::registry;

    #[test]
    fn registers_both_demuxers_and_muxers() {
        for name in ["ac3", "eac3"] {
            assert!(
                registry::find_demuxer_by_name(name).is_some(),
                "missing {name} demuxer"
            );
            assert!(
                registry::find_muxer_by_name(name).is_some(),
                "missing {name} muxer"
            );
        }
    }

    #[test]
    fn extension_guessing_finds_the_muxers() {
        assert_eq!(
            registry::guess_muxer_by_extension("ac3")
                .unwrap()
                .descriptor()
                .name,
            "ac3"
        );
        for ext in ["eac3", "ec3"] {
            assert_eq!(
                registry::guess_muxer_by_extension(ext)
                    .unwrap()
                    .descriptor()
                    .name,
                "eac3"
            );
        }
    }
}
