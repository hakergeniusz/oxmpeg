//! SMPTE timecode helpers, mirroring `libavutil/timecode.c`.
//!
//! The MP4 muxer turns a `timecode` metadata string into a QuickTime `tmcd`
//! track and the demuxer turns the track's frame number back into the same
//! string, so both sides share this arithmetic.

use oxmpeg_core::rational::Rational;

/// Timecode flags stored in the `tmcd` sample entry (`MOV_TIMECODE_FLAG_*`).
pub(crate) const TIMECODE_FLAG_DROPFRAME: u32 = 1;
pub(crate) const TIMECODE_FLAG_24HOURSMAX: u32 = 2;

/// Frame rate rounded to an integer (`fps_from_frame_rate()` in timecode.c).
pub(crate) fn fps_from_rate(rate: Rational) -> i64 {
    if rate.num <= 0 || rate.den <= 0 {
        return 0;
    }
    (i64::from(rate.num) + i64::from(rate.den) / 2) / i64::from(rate.den)
}

/// A parsed SMPTE timecode (`AVTimecode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Timecode {
    /// Start frame number, drop-frame adjusted: the value stored in the
    /// `tmcd` sample.
    pub start: i64,
    /// Integer frame rate the string was parsed at.
    pub fps: i64,
    /// Whether the string used a drop-frame separator (`;` or `.`).
    pub drop: bool,
}

/// Parse `hh:mm:ss[:;.]ff` at `rate` (`av_timecode_init_from_string()`).
/// Returns `None` where FFmpeg would reject the timecode.
pub(crate) fn parse(value: &str, rate: Rational) -> Option<Timecode> {
    let fps = fps_from_rate(rate);
    if fps <= 0 {
        return None;
    }
    // The last separator before the frame count selects drop-frame
    // (`flags = c != ':'`).
    let sep_pos = value.rfind([':', ';', '.'])?;
    let drop = value.as_bytes()[sep_pos] != b':';
    let ff: i64 = value[sep_pos + 1..].trim().parse().ok()?;
    let mut hms = value[..sep_pos].split(':');
    let hh: i64 = hms.next()?.trim().parse().ok()?;
    let mm: i64 = hms.next()?.trim().parse().ok()?;
    let ss: i64 = hms.next()?.trim().parse().ok()?;
    if hms.next().is_some() {
        return None;
    }

    // Use checked arithmetic to avoid wrapping overflow (matching FFmpeg's
    // av_timecode_init which validates before computing).
    let hh3600 = hh.checked_mul(3600)?;
    let mm60 = mm.checked_mul(60)?;
    let ss_val = ss; // ss is already parsed
    let sum_hhmmss = hh3600.checked_add(mm60)?.checked_add(ss_val)?;
    let mut start = sum_hhmmss.checked_mul(fps)?.checked_add(ff)?;
    if drop {
        // Drop-frame only exists for multiples of 30 fps (check_timecode()).
        if fps % 30 != 0 {
            return None;
        }
        let tmins = 60i64.checked_mul(hh)?.checked_add(mm)?;
        // drop_frames = fps / 30 * 2; frames_per_10mins = fps / 30 * 17982
        let drop_frames = fps / 30 * 2;
        // start -= drop_frames * (tmins - tmins / 10) computed per the NTSC adjustment
        let subtrahend = drop_frames
            .checked_mul(tmins)?
            .checked_sub(drop_frames * (tmins / 10))?;
        start = start.checked_sub(subtrahend)?;
    }
    Some(Timecode { start, fps, drop })
}

/// Convert a real frame count to drop-frame numbering
/// (`av_timecode_adjust_ntsc_framenum2()`).
pub(crate) fn adjust_ntsc_framenum(framenum: i64, fps: i64) -> i64 {
    if fps <= 0 || fps % 30 != 0 {
        return framenum;
    }
    let drop_frames = fps / 30 * 2;
    let frames_per_10mins = fps / 30 * 17982;
    let d = framenum / frames_per_10mins;
    let m = framenum % frames_per_10mins;
    framenum + 9 * drop_frames * d + drop_frames * ((m - drop_frames) / (frames_per_10mins / 10))
}

/// Format a frame number as `hh:mm:ss[:;]ff` (`av_timecode_make_string()`).
///
/// `flags` are the tmcd sample entry flags: drop-frame and 24-hour rollover.
/// The caller adds any timecode start to `framenum` first.
pub(crate) fn make_string(framenum: i64, fps: i64, flags: u32) -> String {
    if fps <= 0 {
        return String::new();
    }
    let drop = flags & TIMECODE_FLAG_DROPFRAME != 0;
    let framenum = if drop {
        adjust_ntsc_framenum(framenum, fps)
    } else {
        framenum
    };
    let ff = framenum % fps;
    let ss = framenum / fps % 60;
    let mm = framenum / (fps * 60) % 60;
    let mut hh = framenum / (fps * 3600);
    if flags & TIMECODE_FLAG_24HOURSMAX != 0 {
        hh %= 24;
    }
    let ff_len = match fps {
        f if f > 10000 => 5,
        f if f > 1000 => 4,
        f if f > 100 => 3,
        f if f > 10 => 2,
        _ => 1,
    };
    format!(
        "{hh:02}:{mm:02}:{ss:02}{}{ff:0width$}",
        if drop { ';' } else { ':' },
        width = ff_len as usize,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_format_roundtrip() {
        let rate = Rational::new(25, 1);
        let tc = parse("01:02:03:04", rate).unwrap();
        assert_eq!(tc.fps, 25);
        assert!(!tc.drop);
        assert_eq!(tc.start, (3600 + 120 + 3) * 25 + 4);
        assert_eq!(make_string(tc.start, tc.fps, 0), "01:02:03:04");
    }

    #[test]
    fn dropframe_roundtrip() {
        let rate = Rational::new(30000, 1001);
        let tc = parse("01:02:03;04", rate).unwrap();
        assert_eq!(tc.fps, 30);
        assert!(tc.drop);
        assert_eq!(
            make_string(tc.start, tc.fps, TIMECODE_FLAG_DROPFRAME),
            "01:02:03;04"
        );
    }

    #[test]
    fn rejects_bad_timecodes() {
        let rate = Rational::new(25, 1);
        assert!(parse("01:02:03", rate).is_none());
        assert!(parse("a:b:c:d", rate).is_none());
        assert!(parse("01:02:03:04:05", rate).is_none());
        // Drop-frame needs a multiple-of-30 rate.
        assert!(parse("01:02:03;04", rate).is_none());
        assert!(parse("01:02:03:04", Rational::new(0, 1)).is_none());
    }

    #[test]
    fn ntsc_adjustment_skips_dropped_numbers() {
        // At 29.97 the numbering skips frames ;00 and ;01 of every minute
        // except each tenth minute: 10 real minutes are exactly 18000
        // displayed frames.
        assert_eq!(adjust_ntsc_framenum(17982, 30), 18000);
        // Just past the first minute, two numbers have been skipped.
        assert_eq!(adjust_ntsc_framenum(1800, 30), 1802);
        assert_eq!(adjust_ntsc_framenum(10, 30), 10);
    }
}
