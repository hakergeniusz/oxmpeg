//! Xing/Info VBR header generation, following FFmpeg's `libavformat/mp3enc.c`
//! (`mp3_write_xing`, `mp3_xing_add_frame`, `mp3_update_xing`) and the MPEG
//! audio header helpers of `libavcodec/mpegaudiodecheader.c`.
//!
//! FFmpeg reserves the Xing frame right after the ID3v2 tag, streams the audio
//! after it, and rewrites the frame at trailer time with the final frame count,
//! byte size, seek TOC, LAME extension and CRCs. Everything here mirrors that
//! layout byte for byte.

use oxmpeg_core::error::{Error, Result};
use tracing::warn;

/// Entries in the seek table used to build the Xing TOC (`XING_NUM_BAGS`).
const XING_NUM_BAGS: usize = 400;
/// Entries in the Xing table of contents (`XING_TOC_SIZE`).
const XING_TOC_SIZE: usize = 100;
/// Size of the Xing tag plus the LAME extension, starting at the tag
/// (`XING_SIZE`).
const XING_SIZE: usize = 156;

const XING_FLAG_FRAMES: u32 = 0x01;
const XING_FLAG_BYTES: u32 = 0x02;
const XING_FLAG_TOC: u32 = 0x04;
const XING_FLAG_VBR_SCALE: u32 = 0x08;

/// MPEG audio channel mode values (`MPA_STEREO` / `MPA_MONO`).
const MPA_STEREO: u32 = 0;
const MPA_MONO: u32 = 3;

/// `ff_mpa_freq_tab`.
const MPA_FREQ_TAB: [u32; 3] = [44100, 48000, 32000];

/// `ff_mpa_bitrate_tab[lsf][layer - 1][bitrate_index]`, in kbit/s.
const MPA_BITRATE_TAB: [[[u16; 15]; 3]; 2] = [
    [
        [
            0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448,
        ],
        [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
        ],
        [
            0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ],
    ],
    [
        [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256,
        ],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ],
];

/// Offset of the Xing tag inside the frame (`xing_offtbl`), indexed by
/// `[lsf == 1][nb_channels == 1]`.
const XING_OFF_TBL: [[usize; 2]; 2] = [[32, 17], [17, 9]];

/// MPEG audio frame header fields, mirroring FFmpeg's `MPADecodeHeader2`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MpaHeader {
    pub frame_size: u32,
    pub bit_rate: u32,
    pub sample_rate: u32,
    pub sample_rate_index: u32,
    pub layer: u32,
    pub nb_channels: u32,
    pub lsf: u32,
    pub error_protection: u32,
    pub bitrate_index: u32,
    pub padding: u32,
    pub private_bit: u32,
    pub mode: u32,
    pub mode_ext: u32,
    pub copyright: u32,
    pub original: u32,
    pub emphasis: u32,
}

/// `ff_mpa_check_header`.
fn mpa_check_header(header: u32) -> bool {
    if (header & 0xffe0_0000) != 0xffe0_0000 {
        return false;
    }
    // Version check.
    if (header & (3 << 19)) == 1 << 19 {
        return false;
    }
    // Layer check.
    if (header & (3 << 17)) == 0 {
        return false;
    }
    // Bit rate.
    if (header & (0xf << 12)) == 0xf << 12 {
        return false;
    }
    // Frequency.
    if (header & (3 << 10)) == 3 << 10 {
        return false;
    }
    true
}

/// `ff_mpegaudio_decode_header`: parse a 32-bit MPEG audio frame header.
///
/// Returns `None` for an invalid header. A header with bitrate index 0 is
/// valid but has no frame size (`frame_size == 0`), matching FFmpeg's return
/// value 1.
pub(crate) fn mpa_decode_header(header: u32) -> Option<MpaHeader> {
    if !mpa_check_header(header) {
        return None;
    }
    let mut h = MpaHeader::default();
    let mpeg25 = if header & (1 << 20) != 0 {
        h.lsf = u32::from(header & (1 << 19) == 0);
        0
    } else {
        h.lsf = 1;
        1
    };
    h.layer = 4 - ((header >> 17) & 3);
    // Extract frequency.
    let mut sample_rate_index = ((header >> 10) & 3) as usize;
    if sample_rate_index >= MPA_FREQ_TAB.len() {
        sample_rate_index = 0;
    }
    let sample_rate = MPA_FREQ_TAB[sample_rate_index] >> (h.lsf + mpeg25);
    h.sample_rate_index = sample_rate_index as u32 + 3 * (h.lsf + mpeg25);
    h.error_protection = ((header >> 16) & 1) ^ 1;
    h.sample_rate = sample_rate;
    h.bitrate_index = (header >> 12) & 0xf;
    h.padding = (header >> 9) & 1;
    h.private_bit = (header >> 8) & 1;
    h.mode = (header >> 6) & 3;
    h.mode_ext = (header >> 4) & 3;
    h.copyright = (header >> 3) & 1;
    h.original = (header >> 2) & 1;
    h.emphasis = header & 3;
    h.nb_channels = if h.mode == MPA_MONO { 1 } else { 2 };

    if h.bitrate_index != 0 {
        let base = u32::from(
            MPA_BITRATE_TAB[h.lsf as usize][(h.layer - 1) as usize][h.bitrate_index as usize],
        );
        h.bit_rate = base * 1000;
        h.frame_size = match h.layer {
            1 => {
                let frame_size = base * 12000 / sample_rate;
                (frame_size + h.padding) * 4
            }
            2 => base * 144000 / sample_rate + h.padding,
            _ => base * 144000 / (sample_rate << h.lsf) + h.padding,
        };
    }
    Some(h)
}

/// `ff_mpa_encode_header`.
fn mpa_encode_header(h: &MpaHeader) -> u32 {
    let version = if h.sample_rate_index < 6 {
        3 - h.sample_rate_index / 3
    } else {
        0
    };
    0xffe << 20
        | version << 19
        | (4 - h.layer) << 17
        | (1 - h.error_protection) << 16
        | h.bitrate_index << 12
        | (h.sample_rate_index % 3) << 10
        | h.padding << 9
        | h.private_bit << 8
        | h.mode << 6
        | h.mode_ext << 4
        | h.copyright << 3
        | h.original << 2
        | h.emphasis
}

/// CRC-16/ANSI-LE (reflected polynomial 0xA001, zero initial value), the
/// `AV_CRC_16_ANSI_LE` table used for the Xing music and tag CRCs.
const CRC16_ANSI_LE_TABLE: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u16;
        let mut j = 0;
        while j < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xA001
            } else {
                crc >> 1
            };
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc16_ansi_le(mut crc: u16, data: &[u8]) -> u16 {
    for &byte in data {
        crc = CRC16_ANSI_LE_TABLE[((crc ^ u16::from(byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    crc
}

/// State of the Xing/Info frame: the reserved frame bytes plus the statistics
/// FFmpeg keeps in `MP3Context`.
#[derive(Debug)]
pub(crate) struct XingState {
    /// Whole Xing frame (an MPEG audio frame whose payload is the Xing tag and
    /// the LAME extension).
    pub frame: Vec<u8>,
    /// Offset of the frame in the output, once reserved.
    pub frame_offset: u64,
    /// Whether the placeholder frame has been written to the output.
    pub reserved: bool,
    /// Offset of the Xing tag inside the frame.
    xing_offset: usize,
    /// Header of the placeholder frame (`mp3->xing_header`).
    header: MpaHeader,
    frames: i32,
    size: i32,
    want: u32,
    seen: u32,
    pos: usize,
    bag: [u64; XING_NUM_BAGS],
    initial_bitrate: u32,
    has_variable_bitrate: bool,
    first_frame: Option<MpaHeader>,
    delay: i64,
    padding: i64,
    audio_crc: u16,
    audio_size: u32,
}

impl XingState {
    /// Build the placeholder Xing frame (`mp3_write_xing`).
    ///
    /// Returns `None` when no Xing header can be written: an unsupported
    /// sample rate or channel count, or no bitrate that fits the tag in a
    /// frame. FFmpeg logs and continues muxing without the header in that case.
    pub(crate) fn new(
        sample_rate: u32,
        channels: i32,
        bit_rate: i64,
        layer: u32,
        encoder: Option<&str>,
    ) -> Option<Self> {
        let mut ver = 0u32;
        let mut srate_idx = 0usize;
        let mut supported = false;
        for (i, &base_freq) in MPA_FREQ_TAB.iter().enumerate() {
            if sample_rate == base_freq {
                ver = 0x3; // MPEG 1
            } else if sample_rate == base_freq / 2 {
                ver = 0x2; // MPEG 2
            } else if sample_rate == base_freq / 4 {
                ver = 0x0; // MPEG 2.5
            } else {
                continue;
            }
            srate_idx = i;
            supported = true;
            break;
        }
        if !supported {
            warn!("Unsupported sample rate, not writing Xing header.");
            return None;
        }

        let channels = match channels {
            1 => MPA_MONO,
            2 => MPA_STEREO,
            _ => {
                warn!("Unsupported number of channels, not writing Xing header.");
                return None;
            }
        };

        // Dummy MPEG audio header.
        let mut header = 0xffu32 << 24;
        header |= (0x7 << 5 | ver << 3 | (4 - layer) << 1 | 0x1) << 16;
        header |= (srate_idx as u32) << 10;
        header |= channels << 6;

        let mut best_bitrate_idx = 1u32;
        let mut best_bitrate_error = u64::MAX;
        for bitrate_idx in 1..15u32 {
            let bit_rate_kbps = i64::from(
                MPA_BITRATE_TAB[usize::from(ver != 3)][(layer - 1) as usize][bitrate_idx as usize],
            ) * 1000;
            let error = (bit_rate_kbps - bit_rate).unsigned_abs();
            if error < best_bitrate_error {
                best_bitrate_error = error;
                best_bitrate_idx = bitrate_idx;
            }
        }

        let mut bitrate_idx = best_bitrate_idx;
        let xing_header;
        loop {
            let mask = bitrate_idx << 12;
            if bitrate_idx == 15 {
                return None;
            }
            header |= mask;

            let decoded = mpa_decode_header(header)?;
            let xing_offset = XING_OFF_TBL[usize::from(decoded.lsf == 1)]
                [usize::from(decoded.nb_channels == 1)]
                + 4;
            let bytes_needed = xing_offset + XING_SIZE;
            if bytes_needed <= decoded.frame_size as usize {
                xing_header = decoded;
                break;
            }
            header &= !mask;
            bitrate_idx += 1;
        }

        let xing_offset = XING_OFF_TBL[usize::from(xing_header.lsf == 1)]
            [usize::from(xing_header.nb_channels == 1)]
            + 4;
        let frame_size = xing_header.frame_size as usize;
        let mut frame = vec![0u8; frame_size];
        frame[..4].copy_from_slice(&header.to_be_bytes());
        let o = xing_offset;
        frame[o..o + 4].copy_from_slice(b"Xing");
        frame[o + 4..o + 8].copy_from_slice(
            &(XING_FLAG_FRAMES | XING_FLAG_BYTES | XING_FLAG_TOC | XING_FLAG_VBR_SCALE)
                .to_be_bytes(),
        );
        // Frames and bytes stay zero until the trailer. The initial TOC is a
        // linear ramp; the trailer replaces it with the measured one.
        for i in 0..XING_TOC_SIZE {
            frame[o + 16 + i] = (255 * i / XING_TOC_SIZE) as u8;
        }
        // VBR quality: written because some (broken) tools expect it.
        let encoder_str = encoder_string(encoder);
        frame[o + 120..o + 129].copy_from_slice(&encoder_str);
        // The rest of the LAME extension stays zero: tag revision / VBR
        // method, lowpass, ReplayGain, encoding flags, ABR bitrate, encoder
        // delay/padding, mp3gain, preset, music length/CRC and tag CRC.

        Some(Self {
            frame,
            frame_offset: 0,
            reserved: false,
            xing_offset,
            header: xing_header,
            frames: 0,
            size: xing_header.frame_size as i32,
            want: 1,
            seen: 0,
            pos: 0,
            bag: [0; XING_NUM_BAGS],
            initial_bitrate: 0,
            has_variable_bitrate: false,
            first_frame: None,
            delay: 0,
            padding: 0,
            audio_crc: 0,
            audio_size: xing_header.frame_size,
        })
    }

    /// Feed the parsed header of an audio packet (`mp3_write_audio_packet`).
    ///
    /// Returns an error when the first audio frame does not match the layer,
    /// sample rate or channel count the Xing frame was built for, exactly like
    /// FFmpeg's `AVERROR_INVALIDDATA`.
    pub(crate) fn observe_header(&mut self, header: &MpaHeader) -> Result<()> {
        if self.initial_bitrate == 0 {
            self.initial_bitrate = header.bit_rate;
        }
        if header.bit_rate == 0 || self.initial_bitrate != header.bit_rate {
            self.has_variable_bitrate = true;
        }
        if self.first_frame.is_none() {
            let expected = &self.header;
            if header.layer != expected.layer
                || header.sample_rate != expected.sample_rate
                || header.nb_channels != expected.nb_channels
            {
                return Err(Error::InvalidData);
            }
            self.first_frame = Some(*header);
        }
        Ok(())
    }

    /// Count one audio packet and fold it into the TOC bags, the size and the
    /// music CRC (`mp3_xing_add_frame` plus the accounting in
    /// `mp3_write_audio_packet`).
    pub(crate) fn add_packet(&mut self, data: &[u8]) {
        self.frames = self.frames.wrapping_add(1);
        self.seen += 1;
        self.size = self.size.wrapping_add(data.len() as i32);

        if self.want == self.seen {
            self.bag[self.pos] = self.size as i64 as u64;
            self.pos += 1;
            if self.pos == XING_NUM_BAGS {
                // Shrink the table to half size by throwing away each second
                // bag, and double the amount of frames per bag.
                let mut i = 1;
                while i < XING_NUM_BAGS {
                    self.bag[i >> 1] = self.bag[i];
                    i += 2;
                }
                self.want = self.want.wrapping_mul(2);
                self.pos = XING_NUM_BAGS / 2;
            }
            self.seen = 0;
        }

        self.audio_size = self.audio_size.wrapping_add(data.len() as u32);
        self.audio_crc = crc16_ansi_le(self.audio_crc, data);
    }

    /// Apply `AV_PKT_DATA_SKIP_SAMPLES` (encoder delay and trailing padding).
    pub(crate) fn set_skip_samples(&mut self, skip_samples: u32, discard_padding: u32) {
        self.padding = if discard_padding != 0 {
            self.padding + i64::from(discard_padding)
        } else {
            0
        };
        if self.delay == 0 {
            self.delay = (i64::from(skip_samples) - 528 - 1).max(0);
        }
    }

    /// No skip-samples side data on this packet: reset the accumulated padding.
    pub(crate) fn clear_padding(&mut self) {
        self.padding = 0;
    }

    /// Fill in the final fields (`mp3_update_xing`).
    pub(crate) fn finalize(&mut self) {
        let o = self.xing_offset;

        // Replace "Xing" with "Info" for CBR files.
        if !self.has_variable_bitrate {
            self.frame[o..o + 4].copy_from_slice(b"Info");
        }

        if let Some(first) = self.first_frame {
            let mut header = first;
            header.error_protection = self.header.error_protection;
            header.bitrate_index = self.header.bitrate_index;
            header.padding = self.header.padding;
            self.frame[..4].copy_from_slice(&mpa_encode_header(&header).to_be_bytes());
        }

        self.frame[o + 8..o + 12].copy_from_slice(&(self.frames as u32).to_be_bytes());
        self.frame[o + 12..o + 16].copy_from_slice(&(self.size as u32).to_be_bytes());

        // TOC: byte position of each decile as a fraction of the stream.
        self.frame[o + 16] = 0; // first TOC entry has to be zero.
        let size = self.size as i64 as u64;
        for i in 1..XING_TOC_SIZE {
            let j = i * self.pos / XING_TOC_SIZE;
            let seek_point = (256u64.wrapping_mul(self.bag[j]) / size) as i32;
            self.frame[o + 16 + i] = seek_point.min(255) as u8;
        }

        // Encoder delay/padding. FFmpeg adds one frame of decoder delay to a
        // non-zero padding, and clamps both to 12 bits.
        if self.padding != 0 {
            self.padding += 528 + 1;
        }
        if self.delay >= 1 << 12 {
            self.delay = (1 << 12) - 1;
            warn!("Too many samples of initial padding.");
        }
        if self.padding >= 1 << 12 {
            self.padding = (1 << 12) - 1;
            warn!("Too many samples of trailing padding.");
        }
        let delay_padding = ((self.delay as u32) << 12) + self.padding as u32;
        let dp = delay_padding.to_be_bytes();
        self.frame[o + 141..o + 144].copy_from_slice(&dp[1..4]);

        self.frame[o + XING_SIZE - 8..o + XING_SIZE - 4]
            .copy_from_slice(&self.audio_size.to_be_bytes());
        self.frame[o + XING_SIZE - 4..o + XING_SIZE - 2]
            .copy_from_slice(&self.audio_crc.to_be_bytes());
        // FFmpeg hashes 190 bytes unconditionally, which over-reads the frame
        // when the Xing frame is shorter than that; clamp to the bytes we own.
        let crc_len = 190.min(self.frame.len());
        let tag_crc = crc16_ansi_le(0, &self.frame[..crc_len]);
        self.frame[o + XING_SIZE - 2..o + XING_SIZE].copy_from_slice(&tag_crc.to_be_bytes());
    }
}

/// The 9-byte encoder short version string written in the LAME extension.
fn encoder_string(encoder: Option<&str>) -> [u8; 9] {
    let mut out = [0u8; 9];
    match encoder {
        Some(enc) => {
            if enc.len() > out.len() && enc == "Lavc libmp3lame" {
                out.copy_from_slice(b"Lavf lame");
            } else {
                let bytes = enc.as_bytes();
                let len = bytes.len().min(out.len());
                out[..len].copy_from_slice(&bytes[..len]);
            }
        }
        None => out[..4].copy_from_slice(b"Lavf"),
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_known_mpeg1_headers() {
        // 0xfffb9064: MPEG1 layer III, 128 kbit/s, 44100 Hz, joint stereo.
        let h = mpa_decode_header(0xfffb_9064).expect("valid header");
        assert_eq!(h.layer, 3);
        assert_eq!(h.sample_rate, 44100);
        assert_eq!(h.bit_rate, 128000);
        assert_eq!(h.frame_size, 417);
        assert_eq!(h.nb_channels, 2);
        assert_eq!(h.lsf, 0);
        assert_eq!(h.mode, 1); // joint stereo

        // 0xfffb90c4: MPEG1 layer III, 128 kbit/s, 44100 Hz, mono.
        let h = mpa_decode_header(0xfffb_90c4).expect("valid header");
        assert_eq!(h.frame_size, 417);
        assert_eq!(h.nb_channels, 1);
        assert_eq!(h.mode, MPA_MONO);
    }

    #[test]
    fn decodes_mpeg2_header() {
        // 0xfff38064: MPEG2 layer III, 64 kbit/s, 22050 Hz, stereo.
        let h = mpa_decode_header(0xfff3_8064).expect("valid header");
        assert_eq!(h.lsf, 1);
        assert_eq!(h.sample_rate, 22050);
        assert_eq!(h.frame_size, 208);
    }

    #[test]
    fn rejects_invalid_headers() {
        assert!(mpa_decode_header(0).is_none());
        assert!(mpa_decode_header(0xfffb_f064).is_none()); // bitrate 15
        assert!(mpa_decode_header(0xfffb_9c64).is_none()); // sample rate 3
        assert!(mpa_decode_header(0xffe9_9064).is_none()); // version 1 reserved
        assert!(mpa_decode_header(0xfff9_9064).is_none()); // layer 0
    }

    #[test]
    fn encodes_back_the_decoded_header() {
        for word in [0xfffb_9064u32, 0xfffb_40c4, 0xfff3_8064] {
            let h = mpa_decode_header(word).unwrap();
            assert_eq!(mpa_encode_header(&h), word);
        }
    }

    #[test]
    fn crc_matches_the_ansi_le_reference() {
        // CRC-16/ARC check value.
        assert_eq!(crc16_ansi_le(0, b"123456789"), 0xbb3d);
    }

    #[test]
    fn xing_frame_layout_matches_ffmpeg() {
        let xing = XingState::new(44100, 2, 128000, 3, None).expect("xing written");
        assert_eq!(xing.xing_offset, 36);
        assert_eq!(xing.frame.len(), 417);
        assert_eq!(&xing.frame[36..40], b"Xing");
        assert_eq!(&xing.frame[40..44], &0x0fu32.to_be_bytes());
        assert_eq!(&xing.frame[156..165], b"Lavf\0\0\0\0\0");
    }

    #[test]
    fn mono_xing_uses_the_mono_offset() {
        let xing = XingState::new(44100, 1, 128000, 3, None).expect("xing written");
        assert_eq!(xing.xing_offset, 21);
        assert_eq!(&xing.frame[21..25], b"Xing");
    }
}
