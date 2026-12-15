//! MPEG audio frame header parsing.
//!
//! Translated from FFmpeg's `libavcodec/mpegaudiodecheader.c` and the
//! `ff_mpa_freq_tab` / `ff_mpa_bitrate_tab` tables of
//! `libavcodec/mpegaudiodata.c`.

/// Bits of a frame header that identify the stream (`MP3_MASK`).
pub const MP3_MASK: u32 = 0xFFFE_0CCF;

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

/// `MPA_MONO`.
const MPA_MONO: u32 = 3;

/// MPEG audio frame header fields, mirroring FFmpeg's `MPADecodeHeader2`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MpaHeader {
    pub frame_size: u32,
    pub bit_rate: u32,
    pub sample_rate: u32,
    pub sample_rate_index: u32,
    pub layer: u32,
    pub nb_channels: u32,
    pub mode: u32,
    pub mode_ext: u32,
    pub lsf: u32,
    pub bitrate_index: u32,
    pub padding: u32,
}

/// `ff_mpa_check_header`: fast header check for resync.
pub fn check_header(header: u32) -> bool {
    // header
    if (header & 0xffe0_0000) != 0xffe0_0000 {
        return false;
    }
    // version check
    if (header & (3 << 19)) == 1 << 19 {
        return false;
    }
    // layer check
    if (header & (3 << 17)) == 0 {
        return false;
    }
    // bit rate
    if (header & (0xf << 12)) == 0xf << 12 {
        return false;
    }
    // frequency
    if (header & (3 << 10)) == 3 << 10 {
        return false;
    }
    true
}

/// `ff_mpegaudio_decode_header`: parse a 32-bit MPEG audio frame header.
///
/// Returns `None` for an invalid header. A header with bitrate index 0 is
/// valid but has no frame size (`frame_size == 0`), matching FFmpeg's return
/// value 1 for free format.
pub fn decode_header(header: u32) -> Option<MpaHeader> {
    if !check_header(header) {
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
    // extract frequency
    let mut sample_rate_index = ((header >> 10) & 3) as usize;
    if sample_rate_index >= MPA_FREQ_TAB.len() {
        sample_rate_index = 0;
    }
    let sample_rate = MPA_FREQ_TAB[sample_rate_index] >> (h.lsf + mpeg25);
    h.sample_rate_index = sample_rate_index as u32 + 3 * (h.lsf + mpeg25);
    h.sample_rate = sample_rate;
    h.bitrate_index = (header >> 12) & 0xf;
    h.padding = (header >> 9) & 1;
    h.mode = (header >> 6) & 3;
    h.mode_ext = (header >> 4) & 3;
    h.nb_channels = if h.mode == MPA_MONO { 1 } else { 2 };

    if h.bitrate_index != 0 {
        let mut frame_size = u32::from(
            MPA_BITRATE_TAB[h.lsf as usize][(h.layer - 1) as usize][h.bitrate_index as usize],
        );
        h.bit_rate = frame_size * 1000;
        match h.layer {
            1 => {
                frame_size = (frame_size * 12000) / sample_rate;
                frame_size = (frame_size + h.padding) * 4;
            }
            2 => {
                frame_size = (frame_size * 144000) / sample_rate;
                frame_size += h.padding;
            }
            _ => {
                frame_size = (frame_size * 144000) / (sample_rate << h.lsf);
                frame_size += h.padding;
            }
        }
        h.frame_size = frame_size;
    }
    Some(h)
}

/// Samples per frame for a header (`ff_mpa_decode_header`).
pub fn samples_per_frame(layer: u32, lsf: u32) -> u32 {
    match layer {
        1 => 384,
        2 => 1152,
        _ => {
            if lsf != 0 {
                576
            } else {
                1152
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mpeg1_layer3_header() {
        // MPEG1 Layer III, 128 kbit/s, 44100 Hz, stereo, no padding.
        let h = decode_header(0xFFFB_9000).unwrap();
        assert_eq!(h.layer, 3);
        assert_eq!(h.lsf, 0);
        assert_eq!(h.sample_rate, 44100);
        assert_eq!(h.bit_rate, 128000);
        assert_eq!(h.nb_channels, 2);
        assert_eq!(h.frame_size, 417);
        assert_eq!(h.padding, 0);
        assert_eq!(samples_per_frame(h.layer, h.lsf), 1152);

        // The padding bit adds one byte to the frame.
        let padded = decode_header(0xFFFB_9200).unwrap();
        assert_eq!(padded.padding, 1);
        assert_eq!(padded.frame_size, 418);
    }

    #[test]
    fn parses_mpeg2_layer3_header() {
        // MPEG2 Layer III, 64 kbit/s, 22050 Hz, mono.
        let h = decode_header(0xFFF3_90C0).unwrap();
        assert_eq!(h.layer, 3);
        assert_eq!(h.lsf, 1);
        assert_eq!(h.sample_rate, 22050);
        assert_eq!(h.nb_channels, 1);
        assert_eq!(h.frame_size, 261);
        assert_eq!(samples_per_frame(h.layer, h.lsf), 576);
    }

    #[test]
    fn parses_layer1_and_layer2_sizes() {
        // MPEG1 Layer I, 288 kbit/s, 44100 Hz: (288*12000/44100+0)*4 = 312.
        let h = decode_header(0xFFFF_9000).unwrap();
        assert_eq!(h.layer, 1);
        assert_eq!(h.frame_size, 312);
        assert_eq!(samples_per_frame(h.layer, h.lsf), 384);

        // MPEG1 Layer II, 160 kbit/s, 44100 Hz: 160*144000/44100 = 522.
        let h = decode_header(0xFFFD_9000).unwrap();
        assert_eq!(h.layer, 2);
        assert_eq!(h.frame_size, 522);
        assert_eq!(samples_per_frame(h.layer, h.lsf), 1152);
    }

    #[test]
    fn rejects_invalid_headers() {
        // Bad sync.
        assert!(decode_header(0x0000_0000).is_none());
        // Reserved MPEG version.
        assert!(decode_header(0xFFEB_9000).is_none());
        // Layer 0 is reserved.
        assert!(decode_header(0xFFF9_9000).is_none());
        // Bitrate index 15 is forbidden.
        assert!(decode_header(0xFFFB_F000).is_none());
        // Sample rate index 3 is reserved.
        assert!(decode_header(0xFFFB_9C00).is_none());
        // Bitrate index 0 parses but is free format (no frame size).
        let free = decode_header(0xFFFB_0000).unwrap();
        assert_eq!(free.frame_size, 0);
    }
}
