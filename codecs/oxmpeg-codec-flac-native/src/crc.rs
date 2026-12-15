//! CRCs used by the FLAC frame header and frame footer.
//!
//! FFmpeg uses `AV_CRC_8_ATM` (polynomial 0x07, non-reflected, init 0, xorout 0)
//! for the frame header and `AV_CRC_16_ANSI` (polynomial 0x8005) for the frame
//! footer.  The footer is only checked when `AV_EF_CRCCHECK` is set, which is
//! not the default, so only CRC-8 is mandatory for bit-exact decoding.

/// CRC-8/ATM (`AV_CRC_8_ATM`), polynomial x^8 + x^2 + x + 1.
pub fn crc8_atm(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// CRC-16/ANSI (`AV_CRC_16_ANSI`), polynomial x^16 + x^15 + x^2 + 1
/// (0x8005), non-reflected, init 0, no final xor.
///
/// The FLAC frame footer stores this CRC big-endian over the whole frame, so
/// `crc16_ansi(frame_with_footer) == 0` for an intact frame.
pub fn crc16_ansi(data: &[u8]) -> u16 {
    data.iter().fold(0u16, |crc, &byte| crc16_update(crc, byte))
}

/// Feed one byte into a running CRC-16/ANSI, for incremental frame scanning.
pub fn crc16_update(crc: u16, byte: u8) -> u16 {
    let mut crc = crc ^ ((byte as u16) << 8);
    for _ in 0..8 {
        crc = if crc & 0x8000 != 0 {
            (crc << 1) ^ 0x8005
        } else {
            crc << 1
        };
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc8_appended_yields_zero() {
        // CRC-8 has the property CRC(m || CRC(m)) == 0 with no xorout.
        let msg = b"\xff\xf8\x69\x02\x00\x00\x9a\x00";
        let c = crc8_atm(msg);
        let mut with_crc = msg.to_vec();
        with_crc.push(c);
        assert_eq!(crc8_atm(&with_crc), 0);
    }

    #[test]
    fn crc16_check_value() {
        // CRC-16/UMTS (a.k.a. BUYPASS) check value for "123456789".
        assert_eq!(crc16_ansi(b"123456789"), 0xfee8);
    }

    #[test]
    fn crc16_appended_yields_zero() {
        let msg = b"the quick brown fox";
        let c = crc16_ansi(msg);
        let mut with_crc = msg.to_vec();
        with_crc.extend_from_slice(&c.to_be_bytes());
        assert_eq!(crc16_ansi(&with_crc), 0);
    }
}
