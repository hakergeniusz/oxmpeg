//! ADTS frame header parsing, ported from FFmpeg `libavcodec/adts_header.c`.

use crate::bitreader::BitReader;
use crate::windows::MPEG4_SAMPLE_RATES;

/// Size of the fixed ADTS header (`AV_AAC_ADTS_HEADER_SIZE`).
pub const ADTS_HEADER_SIZE: usize = 7;

/// Parsed ADTS header (`AACADTSHeaderInfo`).
///
/// All fields are kept for parity with the C struct; only the ones the
/// decoder needs are read.
#[derive(Debug, Clone, Copy, Default)]
#[allow(dead_code)]
pub struct AdtsHeader {
    pub sample_rate: u32,
    pub samples: u32,
    pub bit_rate: u32,
    pub crc_absent: bool,
    pub object_type: u8,
    pub sampling_index: u8,
    pub chan_config: u8,
    pub num_aac_frames: u8,
    pub frame_length: usize,
}

/// Parse the ADTS frame header up to the end of the variable header (first
/// 54 bits). Returns the header, leaving the reader positioned after it.
///
/// Mirrors `ff_adts_header_parse()`: the caller is responsible for skipping
/// the 16-bit CRC when `crc_absent` is false.
pub fn parse_adts_header(br: &mut BitReader<'_>) -> Option<AdtsHeader> {
    if br.get_bits(12) != 0xfff {
        return None; // AAC_PARSE_ERROR_SYNC
    }
    br.skip_bits(1); // id
    br.skip_bits(2); // layer
    let crc_absent = br.get_bit(); // protection_absent
    let aot = br.get_bits(2); // profile_objecttype
    let sr = br.get_bits(4) as usize; // sample_frequency_index
    let sample_rate = *MPEG4_SAMPLE_RATES.get(sr)?;
    if sample_rate == 0 {
        return None; // AAC_PARSE_ERROR_SAMPLE_RATE
    }
    br.skip_bits(1); // private_bit
    let ch = br.get_bits(3); // channel_configuration
    br.skip_bits(1); // original/copy
    br.skip_bits(1); // home
    br.skip_bits(1); // copyright_identification_bit
    br.skip_bits(1); // copyright_identification_start
    let size = br.get_bits(13) as usize; // aac_frame_length
    if size < ADTS_HEADER_SIZE {
        return None; // AAC_PARSE_ERROR_FRAME_SIZE
    }
    br.skip_bits(11); // adts_buffer_fullness
    let rdb = br.get_bits(2); // number_of_raw_data_blocks_in_frame

    Some(AdtsHeader {
        sample_rate,
        samples: (rdb + 1) * 1024,
        bit_rate: (size as u32 * 8 * sample_rate) / ((rdb + 1) * 1024),
        crc_absent,
        object_type: (aot + 1) as u8,
        sampling_index: sr as u8,
        chan_config: ch as u8,
        num_aac_frames: (rdb + 1) as u8,
        frame_length: size,
    })
}

/// Parse an ADTS header from a byte slice (the first 7 bytes are enough).
pub fn parse_adts_header_buf(data: &[u8]) -> Option<AdtsHeader> {
    let mut br = BitReader::new(data);
    parse_adts_header(&mut br)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adts_header(profile: u32, sr_index: u32, chan: u32, payload_len: usize) -> Vec<u8> {
        let mut bits = String::new();
        bits.push_str("111111111111"); // syncword
        bits.push('0'); // id: MPEG-4
        bits.push_str("00"); // layer
        bits.push('1'); // protection_absent
        bits.push_str(&format!("{profile:02b}"));
        bits.push_str(&format!("{sr_index:04b}"));
        bits.push('0'); // private
        bits.push_str(&format!("{chan:03b}"));
        bits.push_str("0000");
        bits.push_str(&format!("{:013b}", 7 + payload_len));
        bits.push_str("11111111111");
        bits.push_str("00");
        assert_eq!(bits.len(), 56);
        (0..7)
            .map(|i| u8::from_str_radix(&bits[i * 8..i * 8 + 8], 2).unwrap())
            .collect()
    }

    #[test]
    fn parses_lc_44100_stereo() {
        let hdr = adts_header(1, 4, 2, 100);
        let mut br = BitReader::new(&hdr);
        let info = parse_adts_header(&mut br).unwrap();
        assert_eq!(info.object_type, 2);
        assert_eq!(info.sampling_index, 4);
        assert_eq!(info.sample_rate, 44100);
        assert_eq!(info.chan_config, 2);
        assert_eq!(info.frame_length, 107);
        assert_eq!(info.num_aac_frames, 1);
        assert!(info.crc_absent);
        assert_eq!(br.bits_count(), 56);
    }

    #[test]
    fn rejects_bad_sync_and_rate() {
        let mut hdr = adts_header(1, 4, 2, 10);
        hdr[0] = 0;
        assert!(parse_adts_header(&mut BitReader::new(&hdr)).is_none());
        let hdr = adts_header(1, 13, 2, 10); // reserved rate index
        assert!(parse_adts_header(&mut BitReader::new(&hdr)).is_none());
    }
}
