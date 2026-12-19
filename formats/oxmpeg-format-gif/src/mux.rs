//! GIF muxer (FFmpeg `libavformat/gif.c`).
//!
//! The GIF encoder produces one packet per frame: the first packet
//! starts with the GIF header + global color table, later packets
//! start with a Graphic Control Extension + image descriptor.
//! This muxer delays each packet by one frame so the previous
//! frame's GCE delay can be rewritten from the next packet's pts
//! difference, converted from the stream time base to centiseconds
//! (1/100, the base FFmpeg's `gif_init` pins with
//! `avpriv_set_pts_info`), writes a NETSCAPE2.0 loop extension
//! after the header when looping is enabled, and appends the
//! `0x3B` trailer at the end.

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::Muxer;

const GIF_TRAILER: u8 = 0x3b;
const GIF_EXTENSION_INTRODUCER: u8 = 0x21;
const GIF_GCE_EXT_LABEL: u8 = 0xf9;
const GIF_APP_EXT_LABEL: u8 = 0xff;

/// GIF muxer state (FFmpeg `GIFContext` in `libavformat/gif.c`).
#[derive(Default)]
pub struct GifMuxer {
    /// Loop count written to the NETSCAPE2.0 extension:
    /// -1 = no loop extension, 0 = loop forever (the FFmpeg
    /// `loop` option default is 0).
    loop_count: i64,
    have_end: bool,
    written_any: bool,
    prev: Option<Packet>,
    /// Time base of the first stream as set at `write_header`.
    /// Packet pts/duration arrive in these units; delays are
    /// computed in centiseconds (1/100), the base FFmpeg's GIF
    /// muxer pins with `avpriv_set_pts_info` in `gif_init`. An
    /// invalid (0/1) or default (1/1) base is treated as
    /// centiseconds: `GifEncoder` emits centisecond values when no
    /// explicit time base was configured, and `EncoderBuilder`'s
    /// 1/1 default then mirrors the demuxer's 1/100 values 1:1.
    time_base: Rational,
    /// Last delay written (centiseconds). FFmpeg keeps
    /// `GIFContext.duration` across packets and reuses it when a
    /// packet carries neither a usable pts difference nor a
    /// duration (`gif_get_delay`).
    last_delay_cs: i64,
    options: Vec<(String, String)>,
}

impl GifMuxer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Offset (from `data` start) of the GCE delay field, mirroring
    /// FFmpeg `gif_parse_packet`: scan extensions until the GCE,
    /// the delay is 2 bytes after the GCE block header
    /// (`21 F9 04 flags delay_lo delay_hi`).
    fn delay_pos(data: &[u8]) -> Option<usize> {
        let mut i = 0usize;
        // Skip any leading header? Callers pass the part starting at
        // the first extension (after the LSD/global palette), so
        // scan extension introducers directly.
        while i < data.len() {
            if data[i] != GIF_EXTENSION_INTRODUCER {
                return None;
            }
            let label = *data.get(i + 1)?;
            if label == GIF_GCE_EXT_LABEL {
                // i: 0x21, i+1: 0xf9, i+2: block size, i+3: flags,
                // i+4..i+6: delay. The two delay bytes must be
                // present: `rewrite_delay` indexes them (FFmpeg's
                // call sites guard with `delay_pos < size - 2` and
                // a truncated GCE can arrive from the demuxer when
                // it retains the prefix at EOF).
                if *data.get(i + 2)? == 4 {
                    let pos = i + 4;
                    if pos + 2 <= data.len() {
                        return Some(pos);
                    }
                    return None;
                }
                return None;
            }
            // Skip this extension's sub-blocks.
            let mut j = i + 2;
            loop {
                let size = *data.get(j)? as usize;
                j += 1;
                if size == 0 {
                    break;
                }
                j += size;
                if j > data.len() {
                    return None;
                }
            }
            i = j;
        }
        None
    }

    fn write_delayed(
        &mut self,
        io: &mut BufferedIo,
        pkt: &Packet,
        new_pkt: Option<&Packet>,
    ) -> Result<()> {
        let data = pkt.data.data();
        if data.is_empty() {
            return Err(Error::InvalidArgument);
        }
        self.have_end = data.last() == Some(&GIF_TRAILER);
        if !self.written_any {
            // First packet: write header (signature + LSD +
            // global color table when present), then the optional
            // NETSCAPE loop extension, then the rest with its GCE
            // delay rewritten.
            if data.len() < 13 {
                return Err(Error::InvalidArgument);
            }
            let mut off = 13usize;
            if data[10] & 0x80 != 0 {
                off += 3 * (1usize << ((data[10] & 0x07) + 1));
            }
            // FFmpeg `gif_write_packet`: `pkt->size < off + 2` is
            // rejected before anything is written, and the packet
            // is re-checked after the application-extension
            // advance so a truncated packet cannot push `off`
            // past the end.
            if data.len() < off + 2 {
                return Err(Error::InvalidArgument);
            }
            io.write_bytes(&data[..off])?;
            // Skip a leading application extension in the packet
            // itself (the encoder does not emit one; kept for
            // parity with FFmpeg's muxer).
            if data[off..].starts_with(&[GIF_EXTENSION_INTRODUCER, GIF_APP_EXT_LABEL]) {
                off += 19;
            }
            if data.len() <= off {
                return Err(Error::InvalidArgument);
            }
            if self.loop_count >= 0 {
                io.write_u8(GIF_EXTENSION_INTRODUCER)?;
                io.write_u8(GIF_APP_EXT_LABEL)?;
                io.write_u8(0x0b)?;
                io.write_bytes(b"NETSCAPE2.0")?;
                io.write_u8(0x03)?;
                io.write_u8(0x01)?;
                io.write_u16le(self.loop_count.min(u16::MAX as i64) as u16)?;
                io.write_u8(0x00)?;
            }
            let delay = self.delay_for(pkt, new_pkt);
            io.write_bytes(&Self::rewrite_delay(&data[off..], delay))?;
            self.written_any = true;
        } else {
            let delay = self.delay_for(pkt, new_pkt);
            io.write_bytes(&Self::rewrite_delay(data, delay))?;
        }
        Ok(())
    }

    /// Delay in centiseconds for the packet being written, mirroring
    /// FFmpeg `gif_get_delay`: the next packet's pts difference wins,
    /// then the packet duration. FFmpeg also clips the difference to
    /// `u16` at this point; the negative side is clamped here too
    /// (FFmpeg's `av_clip_uint16` maps it to 0). Timestamps are in
    /// the stream time base and are converted to 1/100.
    fn delay_for(&mut self, prev: &Packet, new_pkt: Option<&Packet>) -> i64 {
        let tb = self.time_base;
        let computed = if let Some(new) = new_pkt {
            if new.pts != NOPTS_VALUE && prev.pts != NOPTS_VALUE {
                // FFmpeg uses the raw pts difference without
                // checking the previous pts; a NOPTS previous pts
                // would overflow there, so fall back to the
                // duration instead.
                Some(rescale_q(new.pts - prev.pts, tb, Rational::new(1, 100)))
            } else {
                None
            }
        } else {
            None
        };
        let delay = computed
            .or_else(|| {
                if prev.duration > 0 {
                    Some(rescale_q(prev.duration, tb, Rational::new(1, 100)))
                } else {
                    None
                }
            })
            .unwrap_or(self.last_delay_cs);
        let clipped = delay.clamp(0, u16::MAX as i64);
        self.last_delay_cs = clipped;
        clipped
    }

    /// Rewrite the GCE delay field to `delay_cs` (centiseconds).
    /// FFmpeg rewrites only when at least one byte follows the two
    /// delay bytes (`delay_pos < size - 2`); otherwise the packet
    /// bytes pass through unchanged.
    fn rewrite_delay(data: &[u8], delay_cs: i64) -> Vec<u8> {
        let Some(pos) = Self::delay_pos(data) else {
            return data.to_vec();
        };
        if pos + 3 > data.len() {
            return data.to_vec();
        }
        let mut out = data.to_vec();
        let d = delay_cs.clamp(0, u16::MAX as i64) as u16;
        out[pos] = d as u8;
        out[pos + 1] = (d >> 8) as u8;
        out
    }
}

impl Muxer for GifMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }
        // FFmpeg's GIF muxer pins the stream to 1/100 in `gif_init`
        // (`avpriv_set_pts_info`) and reads delays as centiseconds.
        // Packet timestamps arrive in the stream time base, so keep
        // it and convert in `delay_for`. The `EncoderBuilder`
        // default (1/1) and an unset base (0/1) are treated as
        // "already centiseconds": `GifEncoder` emits centisecond
        // values when no explicit time base was configured, which
        // keeps native-encoder packets bit-identical to before.
        let tb = streams[0].time_base;
        self.time_base = if tb.num > 0 && tb.den > 0 && (tb.num != 1 || tb.den != 1) {
            tb
        } else {
            Rational::new(1, 100)
        };
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if let Some(prev) = self.prev.take() {
            self.write_delayed(io, &prev, Some(packet))?;
        }
        self.prev = Some(packet.clone());
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        let Some(prev) = self.prev.take() else {
            return Err(Error::InvalidArgument);
        };
        self.write_delayed(io, &prev, None)?;
        if !self.have_end {
            io.write_u8(GIF_TRAILER)?;
        }
        io.flush()?;
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "loop" => {
                self.loop_count = value.parse::<i64>().map_err(|_| Error::InvalidArgument)?;
                self.options.retain(|(k, _)| k != key);
                self.options.push((key.to_string(), value.to_string()));
                Ok(())
            }
            _ => Err(Error::OptionNotFound),
        }
    }

    fn options(&self) -> &[(String, String)] {
        &self.options
    }
}

#[cfg(test)]
mod mux_tests {
    use super::*;

    #[test]
    fn delay_pos_finds_gce_after_app_extension() {
        // App extension (19 bytes) then GCE.
        let mut data = vec![0x21, 0xff, 0x0b];
        data.extend_from_slice(b"NETSCAPE2.0");
        data.extend_from_slice(&[3, 1, 0, 0, 0]);
        data.extend_from_slice(&[0x21, 0xf9, 4, 0, 5, 0, 0, 0]);
        assert_eq!(GifMuxer::delay_pos(&data), Some(23));
    }

    #[test]
    fn delay_pos_requires_the_delay_bytes() {
        // A GCE truncated after the block size (the demuxer retains
        // the prefix when the body hits EOF) must not yield a
        // position `rewrite_delay` would index out of bounds.
        assert_eq!(GifMuxer::delay_pos(&[0x21, 0xf9, 0x04]), None);
        assert_eq!(GifMuxer::delay_pos(&[0x21, 0xf9, 0x04, 0, 5]), None);
        // Exactly the two delay bytes is enough.
        assert_eq!(GifMuxer::delay_pos(&[0x21, 0xf9, 0x04, 0, 5, 0]), Some(4));
    }

    #[test]
    fn rewrite_delay_passes_truncated_gce_through() {
        let pkt = Packet::from_slice(&[0x21, 0xf9, 0x04]);
        let out = GifMuxer::rewrite_delay(&[0x21, 0xf9, 0x04], 5);
        assert_eq!(out, pkt.data.data());
    }
}
