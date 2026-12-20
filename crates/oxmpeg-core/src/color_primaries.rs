use std::fmt;

/// Color primaries, matching FFmpeg's AVColorPrimaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum ColorPrimaries {
    Reserved0 = 0,
    Bt709 = 1,
    #[default]
    Unspecified = 2,
    Reserved = 3,
    Bt470m = 4,
    Bt470bg = 5,
    Smpte170m = 6,
    Smpte240m = 7,
    Film = 8,
    Bt2020 = 9,
    Smpte428 = 10,
    Smpte431 = 11,
    Smpte432 = 12,
    Ebu3213 = 22,
}

impl ColorPrimaries {
    /// The ISO/IEC 23091-2 code point stored in a container (e.g. the MP4
    /// `colr` box). The enum discriminants are the code points.
    pub fn code_point(self) -> u16 {
        self as i32 as u16
    }

    /// Map a container code point back to the enum. Unknown and reserved
    /// code points map to [`ColorPrimaries::Unspecified`], matching
    /// FFmpeg's demuxer normalization; code points that name a reserved
    /// value keep their reserved variant.
    pub fn from_code_point(value: u16) -> Self {
        match value as i32 {
            0 => Self::Reserved0,
            1 => Self::Bt709,
            2 => Self::Unspecified,
            3 => Self::Reserved,
            4 => Self::Bt470m,
            5 => Self::Bt470bg,
            6 => Self::Smpte170m,
            7 => Self::Smpte240m,
            8 => Self::Film,
            9 => Self::Bt2020,
            10 => Self::Smpte428,
            11 => Self::Smpte431,
            12 => Self::Smpte432,
            22 => Self::Ebu3213,
            _ => Self::Unspecified,
        }
    }

    /// Parse the FFmpeg-compatible string name (case-insensitive).
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.to_ascii_lowercase().as_str() {
            "reserved" => Self::Reserved,
            "bt709" => Self::Bt709,
            "unknown" | "unspecified" => Self::Unspecified,
            "bt470m" => Self::Bt470m,
            "bt470bg" => Self::Bt470bg,
            "smpte170m" => Self::Smpte170m,
            "smpte240m" => Self::Smpte240m,
            "film" => Self::Film,
            "bt2020" => Self::Bt2020,
            "smpte428" => Self::Smpte428,
            "smpte431" => Self::Smpte431,
            "smpte432" => Self::Smpte432,
            "ebu3213" => Self::Ebu3213,
            _ => return None,
        })
    }

    /// Returns the FFmpeg-compatible string name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Reserved0 => "reserved",
            Self::Bt709 => "bt709",
            Self::Unspecified => "unknown",
            Self::Reserved => "reserved",
            Self::Bt470m => "bt470m",
            Self::Bt470bg => "bt470bg",
            Self::Smpte170m => "smpte170m",
            Self::Smpte240m => "smpte240m",
            Self::Film => "film",
            Self::Bt2020 => "bt2020",
            Self::Smpte428 => "smpte428",
            Self::Smpte431 => "smpte431",
            Self::Smpte432 => "smpte432",
            Self::Ebu3213 => "ebu3213",
        }
    }
}

impl fmt::Display for ColorPrimaries {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_is_unspecified() {
        assert_eq!(ColorPrimaries::default(), ColorPrimaries::Unspecified);
    }

    #[test]
    fn test_repr_values() {
        assert_eq!(ColorPrimaries::Reserved0 as i32, 0);
        assert_eq!(ColorPrimaries::Bt709 as i32, 1);
        assert_eq!(ColorPrimaries::Bt2020 as i32, 9);
        assert_eq!(ColorPrimaries::Ebu3213 as i32, 22);
    }

    #[test]
    fn test_display() {
        assert_eq!(format!("{}", ColorPrimaries::Bt709), "bt709");
        assert_eq!(format!("{}", ColorPrimaries::Unspecified), "unknown");
        assert_eq!(format!("{}", ColorPrimaries::Smpte170m), "smpte170m");
    }

    #[test]
    fn test_code_point_roundtrip() {
        for value in [
            ColorPrimaries::Bt709,
            ColorPrimaries::Bt470bg,
            ColorPrimaries::Smpte170m,
            ColorPrimaries::Bt2020,
            ColorPrimaries::Ebu3213,
        ] {
            assert_eq!(ColorPrimaries::from_code_point(value.code_point()), value);
        }
        // Unknown code points carry no information.
        assert_eq!(
            ColorPrimaries::from_code_point(999),
            ColorPrimaries::Unspecified
        );
    }

    #[test]
    fn test_from_name() {
        assert_eq!(
            ColorPrimaries::from_name("BT709"),
            Some(ColorPrimaries::Bt709)
        );
        assert_eq!(
            ColorPrimaries::from_name("bt2020"),
            Some(ColorPrimaries::Bt2020)
        );
        assert_eq!(ColorPrimaries::from_name("nope"), None);
    }
}
