//! Parser for the concat demuxer script (the `ffconcat` playlist).
//!
//! Translated from `concat_parse_script()` in libavformat/concatdec.c.
//! Supported directives:
//!
//! - `ffconcat version 1.0` (optional version line)
//! - `file 'name'` (quotes optional; `\` escapes the next character)
//! - `duration 1.5`, `inpoint 10`, `outpoint 20` (seconds, `HH:MM:SS.mmm`,
//!   `MM:SS` or `S+[.m...][s|ms|us]`, applying to the preceding `file`)
//! - `#` comments and blank lines
//!
//! Durations are stored in microseconds, matching FFmpeg's AV_TIME_BASE.

use oxmpeg_core::error::{Error, Result};

/// One `file` entry of the playlist with its per-file directives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConcatFileSpec {
    /// File name exactly as written in the script (not yet resolved).
    pub url: String,
    /// `duration` directive, in microseconds.
    pub duration: Option<i64>,
    /// `inpoint` directive, in microseconds.
    pub inpoint: Option<i64>,
    /// `outpoint` directive, in microseconds.
    pub outpoint: Option<i64>,
}

/// Parse a concat script.
///
/// `safe` mirrors the demuxer's `safe` option: when set, file names may only
/// contain `A-Za-z0-9_-`, `.` and `/` path separators (FFmpeg's
/// `safe_filename()`).
pub fn parse_script(script: &str, safe: bool) -> Result<Vec<ConcatFileSpec>> {
    let mut files: Vec<ConcatFileSpec> = Vec::new();

    for (line_no, line) in script.lines().enumerate() {
        let line_no = line_no + 1;
        let mut cursor = line;
        let keyword = get_keyword(&mut cursor);
        if keyword.is_empty() || keyword.starts_with('#') {
            continue;
        }

        match keyword {
            "ffconcat" => {
                let version = get_keyword(&mut cursor);
                let value = get_keyword(&mut cursor);
                if version != "version" || value != "1.0" {
                    return Err(invalid(
                        line_no,
                        format!("invalid version '{version} {value}'"),
                    ));
                }
            }
            "file" => {
                let url = get_token(&mut cursor);
                if url.is_empty() {
                    return Err(invalid(line_no, "string required".to_string()));
                }
                if safe && !safe_filename(&url) {
                    return Err(Error::InvalidArgument.with_context(format!(
                        "concat: line {line_no}: unsafe file name '{url}'"
                    )));
                }
                files.push(ConcatFileSpec {
                    url,
                    ..ConcatFileSpec::default()
                });
            }
            "duration" | "inpoint" | "outpoint" => {
                let file = files
                    .last_mut()
                    .ok_or_else(|| invalid(line_no, format!("{keyword} without file")))?;
                let value = get_keyword(&mut cursor);
                let time = parse_time(value)
                    .ok_or_else(|| invalid(line_no, format!("invalid duration '{value}'")))?;
                match keyword {
                    "duration" => file.duration = Some(time),
                    "inpoint" => file.inpoint = Some(time),
                    _ => file.outpoint = Some(time),
                }
            }
            other => {
                return Err(invalid(line_no, format!("unknown keyword '{other}'")));
            }
        }
    }

    Ok(files)
}

fn invalid(line: usize, message: String) -> Error {
    Error::InvalidData.with_context(format!("concat: line {line}: {message}"))
}

/// Port of FFmpeg's `safe_filename()` (libavformat/concatdec.c): every path
/// component must start with an alphanumeric character and contain only
/// `A-Za-z0-9_-` plus `.` characters.
fn safe_filename(filename: &str) -> bool {
    let mut start = 0usize;
    for (i, c) in filename.char_indices() {
        let ok = c.is_ascii_alphanumeric() || c == '_' || c == '-';
        if ok {
            continue;
        }
        if i == start {
            return false;
        }
        match c {
            '/' => start = i + 1,
            '.' => {}
            _ => return false,
        }
    }
    true
}

/// The whitespace set FFmpeg uses for its script tokens
/// (`SPACE_CHARS = " \t\n\v\f\r"`).
fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r')
}

/// `get_keyword()`: skip spaces, return the next space-delimited word and
/// advance the cursor past the spaces following it.
fn get_keyword<'a>(cursor: &mut &'a str) -> &'a str {
    *cursor = cursor.trim_start_matches(is_space);
    let end = cursor.find(is_space).unwrap_or(cursor.len());
    let keyword = &cursor[..end];
    *cursor = cursor[end..].trim_start_matches(is_space);
    keyword
}

/// `av_get_token()`: read a token up to unquoted whitespace, honoring single
/// quotes and backslash escapes. Trailing whitespace is trimmed from the
/// result.
fn get_token(cursor: &mut &str) -> String {
    let chars: Vec<char> = cursor.chars().collect();
    let mut pos = 0usize;
    while pos < chars.len() && is_space(chars[pos]) {
        pos += 1;
    }

    let mut out = String::new();
    while pos < chars.len() && !is_space(chars[pos]) {
        let c = chars[pos];
        pos += 1;
        match c {
            '\\' => {
                if pos < chars.len() {
                    out.push(chars[pos]);
                    pos += 1;
                }
            }
            '\'' => {
                while pos < chars.len() && chars[pos] != '\'' {
                    if chars[pos] == '\\' && pos + 1 < chars.len() {
                        pos += 1;
                    }
                    out.push(chars[pos]);
                    pos += 1;
                }
                if pos < chars.len() {
                    pos += 1; // closing quote
                }
            }
            _ => out.push(c),
        }
    }
    while out.ends_with(is_space) {
        out.pop();
    }

    let byte_pos: usize = chars[..pos].iter().map(|c| c.len_utf8()).sum();
    *cursor = &cursor[byte_pos..];
    out
}

/// Port of the duration branch of FFmpeg's `av_parse_time()`: accepts
/// `[-]HH:MM:SS[.m...]`, `[-]MM:SS[.m...]` and `[-]S+[.m...][s|ms|us]`,
/// returning microseconds.
pub fn parse_time(timestr: &str) -> Option<i64> {
    let (negative, p) = match timestr.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, timestr),
    };
    if p.is_empty() {
        return None;
    }

    let (mut t, mut q) = if let Some((seconds, rest)) = parse_clock(p) {
        (seconds, rest)
    } else {
        let digits = p.find(|c: char| !c.is_ascii_digit()).unwrap_or(p.len());
        if digits == 0 {
            return None;
        }
        (p[..digits].parse::<i64>().ok()?, &p[digits..])
    };

    let mut microseconds = 0i64;
    let mut suffix = 1_000_000i64;

    if let Some(rest) = q.strip_prefix('.') {
        let mut n = 100_000i64;
        let mut consumed = 0usize;
        for c in rest.chars() {
            if !c.is_ascii_digit() {
                break;
            }
            if n >= 1 {
                microseconds += n * i64::from(c as u8 - b'0');
                n /= 10;
            }
            consumed += c.len_utf8();
        }
        q = &rest[consumed..];
    }

    if let Some(rest) = q.strip_prefix("ms") {
        suffix = 1000;
        microseconds /= 1000;
        q = rest;
    } else if let Some(rest) = q.strip_prefix("us") {
        suffix = 1;
        microseconds = 0;
        q = rest;
    } else if let Some(rest) = q.strip_prefix('s') {
        q = rest;
    }

    if !q.is_empty() {
        return None;
    }

    t = t.checked_mul(suffix)?.checked_add(microseconds)?;
    if negative { t.checked_neg() } else { Some(t) }
}

/// Parse `HH:MM:SS` or `MM:SS` (the seconds part may carry a fraction),
/// returning the whole seconds and the remaining text after them.
fn parse_clock(p: &str) -> Option<(i64, &str)> {
    let mut parts = p.splitn(3, ':');
    let first = parts.next()?;
    let second = parts.next()?;
    let third = parts.next();

    let (hours, minutes, seconds) = match third {
        Some(third) => (
            first.parse::<i64>().ok()?,
            second.parse::<i64>().ok()?,
            third,
        ),
        None => (0, first.parse::<i64>().ok()?, second),
    };

    let digits = seconds
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(seconds.len());
    if digits == 0 {
        return None;
    }
    let secs = seconds[..digits].parse::<i64>().ok()?;
    Some((hours * 3600 + minutes * 60 + secs, &seconds[digits..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_files_and_per_file_directives() {
        let script = "\
ffconcat version 1.0
# a comment
file 'a.wav'
duration 1.5
file b.wav
inpoint 0:00:01
outpoint 2s
";
        let files = parse_script(script, true).unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].url, "a.wav");
        assert_eq!(files[0].duration, Some(1_500_000));
        assert_eq!(files[1].url, "b.wav");
        assert_eq!(files[1].inpoint, Some(1_000_000));
        assert_eq!(files[1].outpoint, Some(2_000_000));
    }

    #[test]
    fn quoted_names_keep_spaces_and_escapes() {
        let files = parse_script("file 'a b.wav'\nfile c\\'d.wav\n", false).unwrap();
        assert_eq!(files[0].url, "a b.wav");
        assert_eq!(files[1].url, "c'd.wav");
        // Safe mode refuses the same names: spaces and quotes are not in
        // FFmpeg's allowed character set.
        assert!(parse_script("file 'a b.wav'\n", true).is_err());
        assert!(parse_script("file c\\'d.wav\n", true).is_err());
    }

    #[test]
    fn rejects_unsafe_names_in_safe_mode() {
        assert!(parse_script("file /etc/passwd\n", true).is_err());
        assert!(parse_script("file /etc/passwd\n", false).is_ok());
        // A leading dot is rejected for every path component, including "..".
        assert!(parse_script("file ../a.wav\n", true).is_err());
        assert!(parse_script("file a/../b.wav\n", true).is_err());
        assert!(parse_script("file sub/a.wav\n", true).is_ok());
        assert!(parse_script("file a-b_c.1.wav\n", true).is_ok());
    }

    #[test]
    fn rejects_unknown_keywords_and_orphan_directives() {
        assert!(parse_script("bogus x\n", true).is_err());
        assert!(parse_script("duration 3\n", true).is_err());
        assert!(parse_script("file a.wav\ninpoint nope\n", true).is_err());
        assert!(parse_script("ffconcat version 2.0\n", true).is_err());
    }

    #[test]
    fn ignores_trailing_text_after_directive_arguments() {
        let files = parse_script(
            "file 'a.wav' # not part of the name\nduration 2 # s\n",
            true,
        )
        .unwrap();
        assert_eq!(files[0].url, "a.wav");
        assert_eq!(files[0].duration, Some(2_000_000));
    }

    #[test]
    fn parses_ffmpeg_time_syntax() {
        assert_eq!(parse_time("1.5"), Some(1_500_000));
        assert_eq!(parse_time("2s"), Some(2_000_000));
        assert_eq!(parse_time("250ms"), Some(250_000));
        assert_eq!(parse_time("42us"), Some(42));
        assert_eq!(parse_time("1:02"), Some(62_000_000));
        assert_eq!(parse_time("1:02:03.5"), Some(3_723_500_000));
        assert_eq!(parse_time("-1.25"), Some(-1_250_000));
        assert_eq!(parse_time("abc"), None);
        assert_eq!(parse_time("1x"), None);
        assert_eq!(parse_time(""), None);
    }
}
