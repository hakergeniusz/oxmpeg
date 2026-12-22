//! PMT descriptor parsers.
//!
//! FFmpeg's `pmt_cb()` in `mpegts.c` only interprets a handful of
//! descriptors (registration, ISO 639 language, AC-3, ...). The ATSC A/65
//! `caption_service_descriptor()` (tag 0x86) is not parsed there even though
//! ATSC broadcasts use it to announce CEA-608/708 caption services, so it is
//! implemented here from ATSC A/65:2013 Table 6.26.

/// One caption service announced by an ATSC A/65
/// `caption_service_descriptor()` (tag 0x86).
///
/// A descriptor carries one entry per CEA-708 digital service or CEA-608
/// data stream present in the program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptionService {
    /// Three-character ISO 639.2/B language code. ATSC A/65 gives it no
    /// meaning for CEA-608 services (`digital_cc == false`).
    pub language: String,
    /// `digital_cc`: true for a CEA-708 (DTVCC) service, false for 608.
    pub digital_cc: bool,
    /// `caption_service_number` (1..=63) for a 708 service, or
    /// `line21_field` for a 608 stream.
    pub cc_number: u8,
    /// `easy_reader` flag (only meaningful for 708 services).
    pub easy_reader: bool,
    /// `wide_aspect_ratio` flag: true is 16:9, false is 4:3 (708 only).
    pub wide_aspect_ratio: bool,
}

impl std::fmt::Display for CaptionService {
    /// Compact `key=value` form stored in stream metadata.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "language={},digital_cc={},cc_number={},easy_reader={},wide_aspect_ratio={}",
            self.language,
            u8::from(self.digital_cc),
            self.cc_number,
            u8::from(self.easy_reader),
            u8::from(self.wide_aspect_ratio)
        )
    }
}

/// Decode a 3-byte ISO 639 language code, replacing non-printable bytes.
pub(crate) fn language_code(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|&b| {
            if b.is_ascii_graphic() {
                char::from(b)
            } else {
                '?'
            }
        })
        .collect()
}

/// Parse the payload of an ATSC A/65 `caption_service_descriptor()`, i.e. the
/// bytes after `descriptor_tag` and `descriptor_length`.
///
/// Each service is six bytes: a 24-bit language, the `digital_cc` bit with
/// either a 6-bit `caption_service_number` (708) or a 5-bit reserved field
/// plus `line21_field` (608), then `easy_reader`, `wide_aspect_ratio` and 14
/// reserved bits. A truncated descriptor yields the services that fit
/// completely; the reserved bits are not validated.
pub fn parse_caption_service_descriptor(payload: &[u8]) -> Vec<CaptionService> {
    let Some(&first) = payload.first() else {
        return Vec::new();
    };
    let number_of_services = first & 0x1f;
    let mut services = Vec::with_capacity(usize::from(number_of_services));
    let mut p = 1usize;
    for _ in 0..number_of_services {
        let Some(entry) = payload.get(p..p + 6) else {
            break;
        };
        let digital_cc = entry[3] & 0x80 != 0;
        services.push(CaptionService {
            language: language_code(&entry[..3]),
            digital_cc,
            cc_number: if digital_cc {
                entry[3] & 0x3f
            } else {
                entry[3] & 0x01
            },
            easy_reader: entry[4] & 0x80 != 0,
            wide_aspect_ratio: entry[4] & 0x40 != 0,
            // entry[5] and the low bits of entry[4] are reserved.
        });
        p += 6;
    }
    services
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One service entry: language, then the two bytes after it.
    fn service(language: &[u8; 3], flags: u8, easy_wide: bool) -> [u8; 6] {
        [
            language[0],
            language[1],
            language[2],
            flags,
            if easy_wide { 0xff } else { 0x3f },
            0xff,
        ]
    }

    #[test]
    fn parses_608_and_708_services() {
        let mut payload = vec![2]; // number_of_services, reserved bits clear
        // 608 service on line21 field 1: digital_cc = 0, reserved = 1,
        // reserved = 11111, line21_field = 1.
        payload.extend_from_slice(&service(b"eng", 0x7f, false));
        // 708 service number 2, easy reader, 16:9.
        payload.extend_from_slice(&service(b"spa", 0x82, true));
        let services = parse_caption_service_descriptor(&payload);
        assert_eq!(
            services,
            vec![
                CaptionService {
                    language: "eng".into(),
                    digital_cc: false,
                    cc_number: 1,
                    easy_reader: false,
                    wide_aspect_ratio: false,
                },
                CaptionService {
                    language: "spa".into(),
                    digital_cc: true,
                    cc_number: 2,
                    easy_reader: true,
                    wide_aspect_ratio: true,
                },
            ]
        );
    }

    #[test]
    fn number_of_services_is_five_bits() {
        // The reserved bits above number_of_services are ignored.
        let mut payload = vec![0xe1];
        payload.extend_from_slice(&service(b"eng", 0x81, false));
        let services = parse_caption_service_descriptor(&payload);
        assert_eq!(services.len(), 1);
        assert_eq!(services[0].cc_number, 1);
    }

    #[test]
    fn truncated_descriptor_keeps_complete_services() {
        let mut payload = vec![3];
        payload.extend_from_slice(&service(b"eng", 0x81, false));
        payload.extend_from_slice(b"fr"); // second service cut short
        let services = parse_caption_service_descriptor(&payload);
        assert_eq!(services.len(), 1);
        assert_eq!(services[0].language, "eng");
    }

    #[test]
    fn empty_or_zero_services() {
        assert!(parse_caption_service_descriptor(&[]).is_empty());
        assert!(parse_caption_service_descriptor(&[0]).is_empty());
    }

    #[test]
    fn metadata_value_is_key_value_form() {
        let service = CaptionService {
            language: "eng".into(),
            digital_cc: true,
            cc_number: 1,
            easy_reader: true,
            wide_aspect_ratio: false,
        };
        assert_eq!(
            service.to_string(),
            "language=eng,digital_cc=1,cc_number=1,easy_reader=1,wide_aspect_ratio=0"
        );
    }

    #[test]
    fn non_printable_language_bytes_are_replaced() {
        let mut payload = vec![1];
        payload.extend_from_slice(&service(&[b'e', 0x00, b'g'], 0x81, false));
        let services = parse_caption_service_descriptor(&payload);
        assert_eq!(services[0].language, "e?g");
    }
}
