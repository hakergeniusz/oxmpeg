//! GIF muxer (FFmpeg `libavformat/gif.c`).
//!
//! The GIF encoder produces one packet per frame: the first packet
//! starts with the GIF header + global color table, later packets
//! start with a Graphic Control Extension + image descriptor.
//! This muxer delays each packet by one frame so the previous
//! frame's GCE delay can be rewritten from the packets' pts
//! difference (time base 1/100), writes a NETSCAPE2.0 loop
//! extension after the header when looping is enabled, and
//! appends the `0x3B` trailer at the end.

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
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
                // i+4..i+6: delay.
                if *data.get(i + 2)? == 4 {
                    return Some(i + 4);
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
            if data.len() < off {
                return Err(Error::InvalidArgument);
            }
            io.write_bytes(&data[..off])?;
            // Skip a leading application extension in the packet
            // itself (the encoder does not emit one; kept for
            // parity with FFmpeg's muxer).
            if data[off..].starts_with(&[GIF_EXTENSION_INTRODUCER, GIF_APP_EXT_LABEL]) {
                off += 19;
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
            io.write_bytes(&Self::rewrite_delay(&data[off..], pkt, new_pkt))?;
            self.written_any = true;
        } else {
            io.write_bytes(&Self::rewrite_delay(data, pkt, new_pkt))?;
        }
        Ok(())
    }

    fn rewrite_delay(data: &[u8], pkt: &Packet, new_pkt: Option<&Packet>) -> Vec<u8> {
        let _ = new_pkt;
        // FFmpeg recomputes the delay from pts differences in
        // `gif_get_delay`; here the packet already carries its
        // duration (set by the encoder from the frame pts/duration
        // in 1/100 units), so rewrite the GCE delay field from the
        // packet duration when a GCE is present. Duration 0 keeps
        // the encoder's field untouched.
        if pkt.duration <= 0 {
            return data.to_vec();
        }
        match Self::delay_pos(data) {
            Some(pos) => {
                let mut out = data.to_vec();
                let d = pkt.duration.min(u16::MAX as i64) as u16;
                out[pos] = d as u8;
                out[pos + 1] = (d >> 8) as u8;
                out
            }
            None => data.to_vec(),
        }
    }
}

impl Muxer for GifMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::StreamNotFound);
        }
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
}
