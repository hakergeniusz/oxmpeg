#![forbid(unsafe_code)]
//! Raw subtitle demuxers: SubRip (SRT), WebVTT, ASS/SSA, TTML, EBU STL,
//! MicroDVD and SCC.
//!
//! Translated from FFmpeg's `libavformat/srtdec.c`,
//! `libavformat/webvttdec.c` and `libavformat/assdec.c`, with the shared text
//! reader and subtitle queue from `libavformat/subtitles.c`.
//!
//! The TTML demuxer parses the XML document (`<tt><body><div><p>`) per the
//! W3C TTML specification, since FFmpeg ships only a TTML muxer. Each
//! paragraph becomes one plain-text packet with its resolved timing.
//!
//! The EBU STL demuxer parses the binary EBU Tech 3264 exchange format (GSI
//! block plus TTI blocks); FFmpeg's `stldec.c` is the unrelated Spruce text
//! format, so there is no C demuxer to translate.
//!
//! Text subtitle files are small, so each demuxer parses the whole input in
//! `read_header()`: it fills an in-memory queue with one packet per subtitle
//! event and serves them from `read_packet()`. Stream time bases follow
//! FFmpeg: milliseconds for SubRip and WebVTT (`avpriv_set_pts_info(st, 64,
//! 1, 1000)`) and centiseconds for ASS (`avpriv_set_pts_info(st, 64, 1,
//! 100)`).
//!
//! MicroDVD (`libavformat/microdvddec.c`) and SCC (`libavformat/sccdec.c`)
//! follow the same "parse the whole file in read_header, serve a queue"
//! pattern. Both convert their payload to plain text inside the demuxer -
//! MicroDVD frame text to lines, EIA-608 caption pairs to characters - so
//! they can be exposed as SubRip text: oxmpeg has no MicroDVD or EIA-608
//! decoder yet, and the existing text subtitle decoders can then consume
//! the packets.
//!
//! Every demuxer registers itself through `inventory`; link the crate (or
//! reference it as `_`) to get the `srt`, `webvtt`, `ass`, `ttml`, `stl`,
//! `microdvd` and `scc` input formats. The oxmpeg CLI links this crate so
//! `-i in.srt` opens a SubRip file, and the SRT decoder
//! (`oxmpeg-subtitle-oxideav`) turns the packets into cue frames.
//!
//! The crate also carries the CEA-708 (DTVCC) caption decoder used for
//! digital-television caption data: [`Cea708Decoder`] turns `cc_data()`
//! triplets into timed text cues.

mod ass;
mod cea608;
mod cea708;
mod microdvd;
mod queue;
mod scc;
mod srt;
mod stl;
mod text;
mod ttml;
mod webvtt;

pub use ass::AssDemuxer;
pub use cea708::{CaptionCue, Cea708Decoder, DEFAULT_SERVICE};
pub use microdvd::MicroDvdDemuxer;
pub use scc::SccDemuxer;
pub use srt::SrtDemuxer;
pub use stl::StlDemuxer;
pub use ttml::TtmlDemuxer;
pub use webvtt::WebVttDemuxer;

use oxmpeg_core::rational::Rational;

/// Time base of the SubRip and WebVTT demuxers: milliseconds.
pub const MS_TIME_BASE: Rational = Rational::new(1, 1000);

/// Time base of the ASS demuxer: centiseconds.
pub const CS_TIME_BASE: Rational = Rational::new(1, 100);

#[cfg(test)]
pub(crate) mod test_support {
    use std::io::SeekFrom;

    use oxmpeg_core::error::{Error, Result};
    use oxmpeg_format::io::IoContext;

    /// In-memory, read-only I/O context for demuxer tests.
    pub struct MemoryIo {
        pub data: Vec<u8>,
        pub pos: usize,
    }

    impl IoContext for MemoryIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let n = (self.data.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::InvalidData)
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let new_pos = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => self.data.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = new_pos.max(0) as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    #[test]
    fn decodes_utf16_and_strips_boms() {
        use crate::text::decode_file;
        assert_eq!(decode_file(b"hello"), "hello");
        assert_eq!(decode_file(b"\xEF\xBB\xBFhello"), "hello");
        assert_eq!(decode_file(&[0xFF, 0xFE, b'h', 0, b'i', 0]), "hi");
        assert_eq!(decode_file(&[0xFE, 0xFF, 0, b'h', 0, b'i']), "hi");
        // Unpaired surrogate -> replacement character.
        assert_eq!(decode_file(&[0xFF, 0xFE, 0x3D, 0xD8]), "\u{FFFD}");
    }
}
