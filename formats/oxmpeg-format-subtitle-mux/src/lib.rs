#![forbid(unsafe_code)]
//! Raw subtitle muxers: SubRip (SRT), WebVTT, ASS/SSA, MicroDVD and TTML.
//!
//! Translated from FFmpeg's `libavformat/srtenc.c`, `libavformat/webvttenc.c`,
//! `libavformat/assenc.c` and `libavformat/ttmlenc.c`. The MicroDVD writer is
//! the inverse of FFmpeg's decode-only `libavcodec/microdvddec.c`, since FFmpeg
//! has no MicroDVD encoder. Each muxer takes text subtitle packets (a text
//! payload plus pts/duration) and writes the plain text format. The TTML muxer
//! additionally escapes the payload as XML and turns line breaks into `<br/>`.
//!
//! Packet timestamps arrive in the stream time base. FFmpeg's muxing core
//! rescales them after `write_header()` calls `avpriv_set_pts_info()`, so the
//! muxers here do the same rescale themselves: milliseconds for SubRip and
//! WebVTT, centiseconds for ASS, and frame numbers (from the stream frame
//! rate, the `subfps` option or the 23.976 default) for MicroDVD.
//!
//! Every muxer registers itself through `inventory`; callers reach them
//! through [`OutputContext`](oxmpeg_format::context::OutputContext) with the
//! format names `srt`, `webvtt`, `ass`, `microdvd` or `ttml`.

mod ass;
mod microdvd;
mod srt;
mod ttml;
mod webvtt;

pub use ass::AssMuxer;
pub use microdvd::{DEFAULT_FRAME_RATE, MicroDvdMuxer};
pub use srt::SrtMuxer;
pub use ttml::TtmlMuxer;
pub use webvtt::WebVttMuxer;

use oxmpeg_core::packet::{Packet, PacketSideData, PacketSideDataType};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;

/// Time base of the SubRip and WebVTT muxers: milliseconds.
pub const MS_TIME_BASE: Rational = Rational::new(1, 1000);

/// Time base of the ASS muxer: centiseconds.
pub const CS_TIME_BASE: Rational = Rational::new(1, 100);

/// Rescale a timestamp like `av_packet_rescale_ts()`: `AV_NOPTS_VALUE` and an
/// unknown source time base pass through unchanged.
pub(crate) fn rescale_ts(ts: i64, src: Rational, dst: Rational) -> i64 {
    if ts == NOPTS_VALUE || src.num == 0 || src.den == 0 {
        ts
    } else {
        rescale_q(ts, src, dst)
    }
}

/// Rescale a packet duration like `av_packet_rescale_ts()`: only positive
/// durations are rescaled.
pub(crate) fn rescale_duration(duration: i64, src: Rational, dst: Rational) -> i64 {
    if duration > 0 {
        rescale_ts(duration, src, dst)
    } else {
        duration
    }
}

/// First side data entry of `kind`, mirroring `av_packet_get_side_data()`.
pub(crate) fn side_data(packet: &Packet, kind: PacketSideDataType) -> Option<&PacketSideData> {
    packet.side_data.iter().find(|sd| sd.data_type == kind)
}

/// Read one little-endian `int` at `offset` of a side data blob.
pub(crate) fn read_i32(data: &[u8], offset: usize) -> i32 {
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(&data[offset..offset + 4]);
    i32::from_le_bytes(bytes)
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::error::Result;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::packet::Packet;
    use oxmpeg_core::rational::Rational;
    use oxmpeg_format::demuxer::Stream;
    use oxmpeg_format::io::{BufferedIo, IoContext};
    use oxmpeg_format::muxer::Muxer;

    /// In-memory output so tests can inspect the exact muxed bytes.
    pub struct MemoryIo {
        shared: Arc<Mutex<Vec<u8>>>,
        pos: usize,
    }

    impl MemoryIo {
        /// Create the I/O context plus a handle to the bytes written to it.
        pub fn new() -> (Self, Arc<Mutex<Vec<u8>>>) {
            let shared = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    shared: Arc::clone(&shared),
                    pos: 0,
                },
                shared,
            )
        }
    }

    impl IoContext for MemoryIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let shared = self.shared.lock().unwrap();
            let remaining = shared.len().saturating_sub(self.pos);
            let n = buf.len().min(remaining);
            buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let mut shared = self.shared.lock().unwrap();
            let end = self.pos + buf.len();
            if end > shared.len() {
                shared.resize(end, 0);
            }
            shared[self.pos..end].copy_from_slice(buf);
            self.pos = end;
            Ok(buf.len())
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let shared = self.shared.lock().unwrap();
            let new_pos = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => shared.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = new_pos.max(0) as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.shared.lock().unwrap().len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    /// A single subtitle stream with the given time base and extradata.
    pub fn subtitle_stream(codec_id: CodecId, time_base: Rational, extradata: &[u8]) -> Stream {
        let mut params = CodecParameters::new(codec_id, MediaType::Subtitle);
        params.extradata = extradata.to_vec();
        let mut stream = Stream::new(0, params);
        stream.time_base = time_base;
        stream
    }

    /// A packet carrying subtitle text at `pts` with `duration`.
    pub fn subtitle_packet(text: &[u8], pts: i64, duration: i64) -> Packet {
        let mut packet = Packet::from_slice(text);
        packet.pts = pts;
        packet.dts = pts;
        packet.duration = duration;
        packet
    }

    /// Run a muxer to completion and return everything it wrote.
    pub fn mux(muxer: &mut dyn Muxer, streams: &[Stream], packets: &[Packet]) -> Vec<u8> {
        let (io, shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        muxer.write_header(&mut io, streams).unwrap();
        for packet in packets {
            muxer.write_packet(&mut io, packet).unwrap();
        }
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        shared.lock().unwrap().clone()
    }
}
