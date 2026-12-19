//! HTTP/1.1 read-only protocol for `http://` URLs.
//!
//! Ported from FFmpeg's `libavformat/http.c` for the subset oxmpeg needs:
//! a plain GET request, byte-range seeking by reconnecting with a new
//! `Range` header, chunked transfer decoding, bounded reconnects after a
//! dropped or truncated response, and cooperative cancellation through
//! [`Interrupt`].
//!
//! HTTPS is deliberately not handled here: the workspace dependency tree has
//! no TLS crate, so `https://` URLs are rejected by [`crate::protocol::open_url`]
//! with an explicit error instead of silently failing. Wiring in a TLS backend
//! (for example rustls) is the only missing piece for HTTPS.

use std::io::{BufReader, Read, SeekFrom, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use oxmpeg_core::error::{Error, Result};

use crate::io::{Interrupt, IoContext};
use crate::protocol::{Protocol, ProtocolFlags};

/// Socket poll timeout. A timeout is not an error: it gives a blocked
/// transfer a chance to observe [`Interrupt`] and is then retried.
const POLL_TIMEOUT: Duration = Duration::from_millis(200);
/// Connect timeout for one resolved address.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Maximum accepted length of one response header line.
const MAX_LINE: usize = 8192;
/// Redirects followed before giving up (FFmpeg's `max_redirects` default is 8).
const MAX_REDIRECTS: usize = 8;
/// Consecutive reconnects after a dropped or truncated response before the
/// read reports the error. Each attempt resumes with `Range` at the current
/// position, so retried bytes are never duplicated. FFmpeg's
/// `reconnect_max_retries` is unlimited by default but bounded by its delay
/// budget; oxmpeg has no options surface, so the bound is a constant.
const MAX_RECONNECTS: u32 = 4;
/// Base delay before a reconnect; doubled per consecutive failure. Kept short
/// because a reconnect is a resume, not a fresh start.
const RECONNECT_DELAY: Duration = Duration::from_millis(20);

/// Return [`Error::Interrupted`] if the caller cancelled the transfer.
fn check_interrupt(interrupt: &Option<Interrupt>) -> Result<()> {
    match interrupt {
        Some(handle) if handle.is_cancelled() => Err(Error::Interrupted),
        _ => Ok(()),
    }
}

/// Errors that only mean "poll again": socket timeouts while waiting for data.
fn is_poll_timeout(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
    )
}

/// Errors that a reconnect at the current position can recover from: a
/// dropped connection or a body that ended before its declared length.
fn is_transient(error: &Error) -> bool {
    match error {
        Error::Eof => true,
        Error::Io(kind) => matches!(
            kind,
            std::io::ErrorKind::ConnectionReset
                | std::io::ErrorKind::ConnectionAborted
                | std::io::ErrorKind::BrokenPipe
                | std::io::ErrorKind::UnexpectedEof
                | std::io::ErrorKind::NotConnected
                | std::io::ErrorKind::TimedOut
                | std::io::ErrorKind::WouldBlock
        ),
        _ => false,
    }
}

/// A parsed `http://` URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpUrl {
    pub host: String,
    pub port: u16,
    /// Path plus query string, always starting with `/`.
    pub path: String,
    /// Value for the `Host` header (`host[:port]`, without userinfo).
    pub authority: String,
}

impl HttpUrl {
    /// Parse an absolute `http://` URL.
    pub fn parse(url: &str) -> Result<Self> {
        if !url
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        {
            return Err(Error::ProtocolNotFound);
        }
        let rest = &url[7..];

        let (authority, mut path) = match rest.find(['/', '?', '#']) {
            Some(i) => (&rest[..i], rest[i..].to_string()),
            None => (rest, "/".to_string()),
        };
        if path.starts_with('?') {
            path.insert(0, '/');
        }
        if let Some(i) = path.find('#') {
            path.truncate(i);
        }
        if path.is_empty() {
            path.push('/');
        }

        if authority.contains('@') {
            return Err(Error::Other(
                "HTTP URL userinfo (user:password@) is not supported".into(),
            ));
        }
        if authority.is_empty() {
            return Err(Error::InvalidArgument);
        }

        let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
            let end = bracketed.find(']').ok_or(Error::InvalidArgument)?;
            let host = &bracketed[..end];
            let port = match &bracketed[end + 1..] {
                "" => 80,
                p => p
                    .strip_prefix(':')
                    .and_then(|p| p.parse::<u16>().ok())
                    .ok_or(Error::InvalidArgument)?,
            };
            (host.to_string(), port)
        } else if let Some((host, port)) = authority.rsplit_once(':') {
            if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) {
                let port = port.parse::<u16>().map_err(|_| Error::InvalidArgument)?;
                (host.to_string(), port)
            } else {
                (authority.to_string(), 80)
            }
        } else {
            (authority.to_string(), 80)
        };
        if host.is_empty() {
            return Err(Error::InvalidArgument);
        }

        Ok(Self {
            host,
            port,
            path: escape_path(&path),
            authority: authority.to_string(),
        })
    }
}

/// Percent-escape bytes that cannot appear on an HTTP request line, mirroring
/// FFmpeg's `bprint_escaped_path()` intent. Valid `%XX` escapes pass through.
fn escape_path(path: &str) -> String {
    let bytes = path.as_bytes();
    let mut out = String::with_capacity(path.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        let valid_escape = b == b'%'
            && i + 2 < bytes.len()
            && bytes[i + 1].is_ascii_hexdigit()
            && bytes[i + 2].is_ascii_hexdigit();
        if valid_escape {
            out.push('%');
            i += 1;
        } else if b <= b' ' || b >= 0x7f || matches!(b, b'"' | b'%' | b'<' | b'>' | b'\\') {
            out.push_str(&format!("%{b:02X}"));
            i += 1;
        } else {
            // ASCII is valid UTF-8 on its own; non-ASCII bytes are escaped above.
            out.push(char::from(b));
            i += 1;
        }
    }
    out
}

/// One parsed HTTP response head.
#[derive(Debug, Default)]
struct ResponseHead {
    code: u16,
    reason: String,
    content_length: Option<u64>,
    /// First byte position of a `Content-Range` reply.
    range_start: Option<u64>,
    /// One past the last byte of a `Content-Range` reply.
    range_end: Option<u64>,
    /// Complete resource size from `Content-Range`, `None` for `*`.
    range_total: Option<u64>,
    accept_ranges: bool,
    chunked: bool,
    location: Option<String>,
}

/// An open HTTP response body.
#[derive(Debug)]
struct HttpConn {
    reader: BufReader<TcpStream>,
    /// Remaining body bytes for identity transfer; `None` = until EOF.
    remaining: Option<u64>,
    /// Absolute resource position one past the last byte this response
    /// carries, when the head declared it (`Content-Range` end or
    /// `Content-Length`). A body that ends earlier was truncated.
    end: Option<u64>,
    chunked: bool,
    chunk_remaining: u64,
    /// The body has been fully consumed.
    eof: bool,
}

/// Read-only HTTP I/O context.
///
/// Reads stream the response body, `seek` reconnects with `Range: bytes=N-`
/// (falling back to reading and discarding when a server ignores the range),
/// and `size` reports the resource length once a response declared it.
#[derive(Debug)]
pub struct HttpIo {
    url: HttpUrl,
    conn: Option<HttpConn>,
    /// Logical position in the resource.
    pos: u64,
    /// Complete resource size when a response declared it.
    size: Option<u64>,
    /// The server honoured a byte range, so seeks are cheap.
    ranges: bool,
    /// No more data will arrive from the current position.
    at_eof: bool,
    interrupt: Option<Interrupt>,
}

impl HttpIo {
    /// Connect to `url` and send the first GET request.
    pub fn open(url: &str) -> Result<Self> {
        let url = HttpUrl::parse(url)?;
        let mut io = Self {
            url,
            conn: None,
            pos: 0,
            size: None,
            ranges: false,
            at_eof: false,
            interrupt: None,
        };
        io.connect_at(0)?;
        Ok(io)
    }

    /// Open a connection positioned at `offset` and consume the response head.
    fn connect_at(&mut self, offset: u64) -> Result<()> {
        self.conn = None;
        self.at_eof = false;

        let mut redirects = 0;
        loop {
            let (reader, head) = self.send_request(offset)?;

            if matches!(head.code, 301 | 302 | 303 | 307 | 308) {
                let Some(location) = head.location else {
                    return Err(Error::InvalidData);
                };
                if redirects >= MAX_REDIRECTS {
                    return Err(Error::InvalidData);
                }
                redirects += 1;
                self.url = resolve_location(&self.url, &location)?;
                continue;
            }

            if head.code == 416 {
                // Requested Range Not Satisfiable: the resource ends at or
                // before `offset`. FFmpeg treats this as EOF (http_end_of_resource).
                if let Some(total) = head.range_total {
                    self.size = Some(total);
                }
                if self.size.is_none_or(|size| offset >= size) {
                    self.pos = offset;
                    self.at_eof = true;
                    self.conn = None;
                    return Ok(());
                }
                return Err(Error::Other(format!("HTTP 416 for byte {offset}")));
            }

            if head.code != 200 && head.code != 206 {
                return Err(Error::Other(format!("HTTP {} {}", head.code, head.reason)));
            }

            if head.code == 206 {
                if let Some(start) = head.range_start
                    && start != offset
                {
                    return Err(Error::InvalidData);
                }
                self.ranges = true;
            }
            self.ranges |= head.accept_ranges;

            if let Some(total) = head.range_total {
                self.size = Some(total);
            } else if head.code == 200
                && !head.chunked
                && let Some(length) = head.content_length
            {
                self.size = Some(length);
            }

            let starts_at = if head.code == 206 {
                head.range_start.unwrap_or(offset)
            } else {
                0
            };
            // `Content-Range` is authoritative for where the body ends;
            // otherwise an identity body ends after `Content-Length` bytes.
            // A chunked reply stays decodable without either.
            let end = head.range_end.or_else(|| {
                if head.chunked {
                    None
                } else {
                    head.content_length
                        .map(|length| starts_at.saturating_add(length))
                }
            });
            let remaining = if head.chunked {
                None
            } else {
                end.map(|end| end.saturating_sub(starts_at))
            };
            self.conn = Some(HttpConn {
                reader,
                remaining,
                end,
                chunked: head.chunked,
                chunk_remaining: 0,
                eof: false,
            });
            // A server that ignores the Range header answers 200 with the
            // body from byte 0; discard the prefix so the connection lands
            // exactly on `offset`.
            if starts_at < offset {
                self.discard(offset - starts_at)?;
            } else if starts_at > offset {
                return Err(Error::InvalidData);
            }
            self.pos = offset;
            return Ok(());
        }
    }

    /// Resolve, connect and send one GET, returning the response head.
    fn send_request(&self, offset: u64) -> Result<(BufReader<TcpStream>, ResponseHead)> {
        let addrs = (self.url.host.as_str(), self.url.port)
            .to_socket_addrs()
            .map_err(Error::from)?;

        let mut last_error: Option<std::io::Error> = None;
        let mut stream = None;
        for addr in addrs {
            check_interrupt(&self.interrupt)?;
            match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
                Ok(s) => {
                    stream = Some(s);
                    break;
                }
                Err(e) => last_error = Some(e),
            }
        }
        let stream = stream.ok_or_else(|| {
            Error::from(
                last_error.unwrap_or(std::io::Error::from(std::io::ErrorKind::AddrNotAvailable)),
            )
        })?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(POLL_TIMEOUT))?;
        stream.set_write_timeout(Some(POLL_TIMEOUT))?;

        let request = format!(
            "GET {} HTTP/1.1\r\n\
             Host: {}\r\n\
             User-Agent: oxmpeg\r\n\
             Accept: */*\r\n\
             Range: bytes={offset}-\r\n\
             Connection: close\r\n\
             \r\n",
            self.url.path, self.url.authority
        );
        let mut stream = stream;
        self.write_all(&mut stream, request.as_bytes())?;

        let mut reader = BufReader::new(stream);
        let head = read_response_head(&mut reader, &self.interrupt)?;
        Ok((reader, head))
    }

    /// Write the whole request, observing timeouts and cancellation.
    fn write_all(&self, stream: &mut TcpStream, mut data: &[u8]) -> Result<()> {
        while !data.is_empty() {
            check_interrupt(&self.interrupt)?;
            match stream.write(data) {
                Ok(0) => return Err(Error::Io(std::io::ErrorKind::WriteZero)),
                Ok(n) => data = &data[n..],
                Err(e) if is_poll_timeout(&e) => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    /// Read identity-coded body bytes, bounded by the response length.
    fn read_identity(&mut self, buf: &mut [u8]) -> Result<usize> {
        let Self {
            conn, interrupt, ..
        } = self;
        let conn = conn.as_mut().ok_or(Error::Eof)?;
        if conn.eof {
            return Ok(0);
        }
        let limit = match conn.remaining {
            Some(remaining) => (remaining.min(buf.len() as u64)) as usize,
            None => buf.len(),
        };
        if limit == 0 {
            conn.eof = true;
            return Ok(0);
        }
        let n = read_retry(&mut conn.reader, interrupt, &mut buf[..limit])?;
        if n == 0 {
            conn.eof = true;
            return Ok(0);
        }
        if let Some(remaining) = &mut conn.remaining {
            *remaining -= n as u64;
        }
        Ok(n)
    }

    /// Read chunked body bytes, decoding the chunk framing.
    fn read_chunked(&mut self, buf: &mut [u8]) -> Result<usize> {
        let Self {
            conn, interrupt, ..
        } = self;
        let conn = conn.as_mut().ok_or(Error::Eof)?;
        if conn.eof {
            return Ok(0);
        }
        if conn.chunk_remaining == 0 {
            // Skip CRLF after the previous chunk and any empty lines.
            let line = loop {
                let line = read_line_retry(&mut conn.reader, interrupt)?;
                if !line.is_empty() {
                    break line;
                }
            };
            let size_str = line.split(|b| *b == b';').next().unwrap_or(&line);
            let size = std::str::from_utf8(size_str)
                .ok()
                .and_then(|s| u64::from_str_radix(s.trim(), 16).ok())
                .ok_or(Error::InvalidData)?;
            if size == 0 {
                // Trailer section ends with an empty line.
                loop {
                    if read_line_retry(&mut conn.reader, interrupt)?.is_empty() {
                        break;
                    }
                }
                conn.eof = true;
                return Ok(0);
            }
            conn.chunk_remaining = size;
        }
        let limit = (conn.chunk_remaining.min(buf.len() as u64)) as usize;
        let n = read_retry(&mut conn.reader, interrupt, &mut buf[..limit])?;
        if n == 0 {
            return Err(Error::Eof);
        }
        conn.chunk_remaining -= n as u64;
        Ok(n)
    }

    /// Discard `len` bytes from the current body.
    fn discard(&mut self, mut len: u64) -> Result<()> {
        let mut scratch = [0u8; 8192];
        while len > 0 {
            let want = len.min(scratch.len() as u64) as usize;
            let n = self.read_body(&mut scratch[..want])?;
            if n == 0 {
                return Err(Error::Eof);
            }
            len -= n as u64;
        }
        Ok(())
    }

    /// Read from the current body regardless of transfer coding.
    fn read_body(&mut self, buf: &mut [u8]) -> Result<usize> {
        let chunked = self.conn.as_ref().is_some_and(|c| c.chunked);
        if chunked {
            self.read_chunked(buf)
        } else {
            self.read_identity(buf)
        }
    }

    /// Sleep before reconnect attempt `attempt`, staying interruptible.
    fn backoff(&self, attempt: u32) -> Result<()> {
        let delay = RECONNECT_DELAY.saturating_mul(1 << attempt.saturating_sub(1).min(4));
        let deadline = Instant::now() + delay;
        while let Some(left) = deadline.checked_duration_since(Instant::now()) {
            check_interrupt(&self.interrupt)?;
            std::thread::sleep(left.min(Duration::from_millis(5)));
        }
        Ok(())
    }
}

/// Read from a socket, retrying poll timeouts until data, EOF or cancel.
fn read_retry(
    reader: &mut BufReader<TcpStream>,
    interrupt: &Option<Interrupt>,
    buf: &mut [u8],
) -> Result<usize> {
    loop {
        check_interrupt(interrupt)?;
        match reader.read(buf) {
            Ok(n) => return Ok(n),
            Err(e) if is_poll_timeout(&e) => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

/// Read a line of the chunked framing, retrying poll timeouts.
fn read_line_retry(
    reader: &mut BufReader<TcpStream>,
    interrupt: &Option<Interrupt>,
) -> Result<Vec<u8>> {
    let mut line = Vec::new();
    loop {
        check_interrupt(interrupt)?;
        let mut byte = [0u8; 1];
        match reader.read(&mut byte) {
            Ok(0) => return Err(Error::Eof),
            Ok(_) => {
                if byte[0] == b'\n' {
                    if line.ends_with(b"\r") {
                        line.pop();
                    }
                    return Ok(line);
                }
                if line.len() >= MAX_LINE {
                    return Err(Error::InvalidData);
                }
                line.push(byte[0]);
            }
            Err(e) if is_poll_timeout(&e) => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

/// Follow one HTTP response, skipping interim 1xx replies.
fn read_response_head(
    reader: &mut BufReader<TcpStream>,
    interrupt: &Option<Interrupt>,
) -> Result<ResponseHead> {
    loop {
        let line = read_header_line(reader, interrupt)?;
        let mut parts = line.split_whitespace();
        let version = parts.next().unwrap_or("");
        if !version.starts_with("HTTP/") {
            return Err(Error::InvalidData);
        }
        let code: u16 = parts
            .next()
            .and_then(|c| c.parse().ok())
            .ok_or(Error::InvalidData)?;
        if !(100..600).contains(&code) {
            return Err(Error::InvalidData);
        }
        let reason = parts.collect::<Vec<_>>().join(" ");

        let mut head = ResponseHead {
            code,
            reason,
            ..Default::default()
        };
        loop {
            let line = read_header_line(reader, interrupt)?;
            if line.is_empty() {
                break;
            }
            let Some((name, value)) = line.split_once(':') else {
                continue;
            };
            let value = value.trim();
            if name.eq_ignore_ascii_case("Content-Length") {
                head.content_length = value.parse().ok();
            } else if name.eq_ignore_ascii_case("Content-Range") {
                parse_content_range(value, &mut head)?;
            } else if name.eq_ignore_ascii_case("Accept-Ranges") {
                head.accept_ranges = value.eq_ignore_ascii_case("bytes");
            } else if name.eq_ignore_ascii_case("Transfer-Encoding") {
                head.chunked = value.to_ascii_lowercase().contains("chunked");
            } else if name.eq_ignore_ascii_case("Location") {
                head.location = Some(value.to_string());
            }
        }

        if (100..200).contains(&head.code) {
            continue;
        }
        return Ok(head);
    }
}

/// Read one CRLF-terminated header line, observing cancellation.
fn read_header_line(
    reader: &mut BufReader<TcpStream>,
    interrupt: &Option<Interrupt>,
) -> Result<String> {
    let mut line = Vec::new();
    loop {
        check_interrupt(interrupt)?;
        let mut byte = [0u8; 1];
        match reader.read(&mut byte) {
            Ok(0) => return Err(Error::Eof),
            Ok(_) => {
                if byte[0] == b'\n' {
                    if line.ends_with(b"\r") {
                        line.pop();
                    }
                    return Ok(String::from_utf8_lossy(&line).into_owned());
                }
                if line.len() >= MAX_LINE {
                    return Err(Error::InvalidData);
                }
                line.push(byte[0]);
            }
            Err(e) if is_poll_timeout(&e) => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

/// Parse `Content-Range: bytes start-end/total` (`*` total means unknown).
fn parse_content_range(value: &str, head: &mut ResponseHead) -> Result<()> {
    let Some(rest) = value
        .strip_prefix("bytes ")
        .or_else(|| value.strip_prefix("bytes="))
    else {
        return Ok(());
    };
    let (range, total) = match rest.split_once('/') {
        Some((range, total)) => (range, Some(total)),
        None => (rest, None),
    };
    if range != "*" {
        let (start, end) = range.split_once('-').ok_or(Error::InvalidData)?;
        if let Ok(start) = start.trim().parse::<u64>() {
            head.range_start = Some(start);
            if let Ok(end) = end.trim().parse::<u64>() {
                if end < start {
                    head.range_start = None;
                    return Err(Error::InvalidData);
                }
                head.range_end = Some(end + 1);
            }
        }
    }
    if let Some(total) = total
        && total != "*"
    {
        head.range_total = Some(total.parse().map_err(|_| Error::InvalidData)?);
    }
    Ok(())
}

/// Resolve a `Location` header against the URL it arrived from.
fn resolve_location(base: &HttpUrl, location: &str) -> Result<HttpUrl> {
    if location
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
    {
        return HttpUrl::parse(location);
    }
    let (path, query) = match location.split_once('?') {
        Some((path, query)) => (path, Some(query)),
        None => (location, None),
    };
    let path = if path.is_empty() {
        base.path.split('?').next().unwrap_or("/").to_string()
    } else if path.starts_with('/') {
        path.to_string()
    } else {
        match base.path.rfind('/') {
            Some(slash) => format!("{}{}", &base.path[..=slash], path),
            None => format!("/{path}"),
        }
    };
    let path = match query {
        Some(query) => format!("{path}?{query}"),
        None => path,
    };
    let authority = &base.authority;
    HttpUrl::parse(&format!("http://{authority}{path}"))
}

impl IoContext for HttpIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        // Consecutive failed attempts without progress; reset by any read
        // that returns data.
        let mut attempts = 0u32;
        loop {
            check_interrupt(&self.interrupt)?;
            if self.at_eof {
                return Ok(0);
            }
            if self.conn.is_none() {
                if self.size.is_some_and(|size| self.pos >= size) {
                    self.at_eof = true;
                    return Ok(0);
                }
                match self.connect_at(self.pos) {
                    Ok(()) => continue,
                    Err(Error::Interrupted) => return Err(Error::Interrupted),
                    Err(e) if attempts < MAX_RECONNECTS && is_transient(&e) => {
                        attempts += 1;
                        self.backoff(attempts)?;
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
            let end = self.conn.as_ref().and_then(|conn| conn.end);
            match self.read_body(buf) {
                Ok(0) => {
                    self.conn = None;
                    // A body that stops before its declared end is a dropped
                    // connection, not EOF: resume with a Range request.
                    let truncated = end.is_some_and(|end| self.pos < end)
                        || self.size.is_some_and(|size| self.pos < size);
                    if !truncated {
                        self.at_eof = true;
                        return Ok(0);
                    }
                    if attempts >= MAX_RECONNECTS {
                        // Report truncation as an error, never as clean EOF:
                        // the response promised bytes that never arrived.
                        return Err(Error::Io(std::io::ErrorKind::UnexpectedEof));
                    }
                    attempts += 1;
                    self.backoff(attempts)?;
                }
                Ok(n) => {
                    self.pos += n as u64;
                    return Ok(n);
                }
                Err(Error::Interrupted) => return Err(Error::Interrupted),
                Err(e) => {
                    self.conn = None;
                    if attempts >= MAX_RECONNECTS || !is_transient(&e) {
                        return Err(e);
                    }
                    attempts += 1;
                    self.backoff(attempts)?;
                }
            }
        }
    }

    fn write(&mut self, _buf: &[u8]) -> Result<usize> {
        Err(Error::Other("HTTP protocol is read-only".into()))
    }

    fn seek(&mut self, target: SeekFrom) -> Result<u64> {
        let target = match target {
            SeekFrom::Start(n) => n as i64,
            SeekFrom::Current(d) => self.pos as i64 + d,
            SeekFrom::End(d) => {
                let size = self
                    .size
                    .ok_or_else(|| Error::Other("HTTP resource size is unknown".into()))?;
                size as i64 + d
            }
        };
        if target < 0 {
            return Err(Error::InvalidArgument);
        }
        let target = target as u64;

        check_interrupt(&self.interrupt)?;
        if target == self.pos && self.conn.is_some() {
            return Ok(target);
        }
        if let Some(size) = self.size
            && target >= size
        {
            self.conn = None;
            self.pos = target;
            self.at_eof = true;
            return Ok(target);
        }
        if !self.ranges {
            // Without byte ranges a seek costs one reconnect from the start
            // plus a discard pass, exactly like reading the prefix again.
            // An exhausted body cannot be discarded from, so reopen it too.
            let conn_exhausted = self.conn.as_ref().is_none_or(|conn| conn.eof);
            if target < self.pos || conn_exhausted {
                self.connect_at(0)?;
            }
            if self.at_eof {
                return Ok(target);
            }
            if target > self.pos {
                self.discard(target - self.pos)?;
            }
            self.pos = target;
            return Ok(target);
        }

        // connect_at reconnects with `Range: bytes=target-` and, when the
        // server ignores it, discards the body prefix up to `target`.
        self.connect_at(target)?;
        Ok(target)
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos)
    }

    fn size(&mut self) -> Result<u64> {
        self.size
            .ok_or_else(|| Error::Other("HTTP resource size is unknown".into()))
    }

    fn is_seekable(&self) -> bool {
        self.ranges
    }

    fn set_interrupt(&mut self, interrupt: Interrupt) {
        self.interrupt = Some(interrupt);
    }
}

/// Protocol handler for the `http` scheme.
pub struct HttpProtocol;

impl Protocol for HttpProtocol {
    fn name(&self) -> &'static str {
        "http"
    }

    fn open(&self, url: &str, flags: ProtocolFlags) -> Result<Box<dyn IoContext>> {
        if flags.write {
            return Err(Error::Other("HTTP protocol is read-only".into()));
        }
        Ok(Box::new(HttpIo::open(url)?))
    }
}

inventory::submit!(&HttpProtocol as &dyn Protocol);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::net::{SocketAddr, TcpListener};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread::{self, JoinHandle};

    use super::*;
    use crate::io::BufferedIo;

    /// One parsed request from the test server.
    #[derive(Debug)]
    struct ServerRequest {
        path: String,
        range: Option<u64>,
    }

    /// Minimal single-purpose HTTP server used by the tests below.
    struct TestServer {
        addr: SocketAddr,
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl TestServer {
        fn start(handler: impl Fn(&ServerRequest, &mut TcpStream) + Send + Sync + 'static) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            listener.set_nonblocking(true).unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_thread = Arc::clone(&stop);
            let handler = Arc::new(handler);
            let thread = thread::spawn(move || {
                while !stop_thread.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
                            stream.set_write_timeout(Some(Duration::from_secs(5))).ok();
                            if let Some(request) = read_request(&mut stream) {
                                handler(&request, &mut stream);
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(1));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                addr,
                stop,
                thread: Some(thread),
            }
        }

        fn url(&self, path: &str) -> String {
            format!("http://{}{}", self.addr, path)
        }
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    /// Read one CRLF-terminated line from the test connection.
    fn read_http_line(stream: &mut TcpStream) -> Option<Vec<u8>> {
        let mut line = Vec::new();
        let mut byte = [0u8; 1];
        loop {
            match stream.read(&mut byte) {
                Ok(0) => return None,
                Ok(_) if byte[0] == b'\n' => break,
                Ok(_) => line.push(byte[0]),
                Err(_) => return None,
            }
        }
        if line.ends_with(b"\r") {
            line.pop();
        }
        Some(line)
    }

    fn read_request(stream: &mut TcpStream) -> Option<ServerRequest> {
        let request_line = read_http_line(stream)?;
        let request_line = String::from_utf8_lossy(&request_line);
        let path = request_line.split_whitespace().nth(1)?.to_string();
        let mut range = None;
        while let Some(header) = read_http_line(stream) {
            if header.is_empty() {
                break;
            }
            let header = String::from_utf8_lossy(&header);
            if let Some((name, value)) = header.split_once(':')
                && name.eq_ignore_ascii_case("range")
                && let Some(bytes) = value.trim().strip_prefix("bytes=")
            {
                range = bytes.split('-').next().and_then(|n| n.parse().ok());
            }
        }
        Some(ServerRequest { path, range })
    }

    fn write_response(
        stream: &mut TcpStream,
        status: &str,
        headers: &[(&str, String)],
        body: &[u8],
    ) {
        let mut head = format!("HTTP/1.1 {status}\r\n");
        for (name, value) in headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        stream.write_all(head.as_bytes()).unwrap();
        stream.write_all(body).unwrap();
        stream.flush().unwrap();
    }

    /// Reply like a range-capable server.
    fn serve_range(request: &ServerRequest, stream: &mut TcpStream, data: &[u8]) {
        let start = request.range.unwrap_or(0).min(data.len() as u64) as usize;
        let body = &data[start..];
        write_response(
            stream,
            "206 Partial Content",
            &[
                ("Content-Length", body.len().to_string()),
                (
                    "Content-Range",
                    format!(
                        "bytes {}-{}/{}",
                        start,
                        data.len().saturating_sub(1),
                        data.len()
                    ),
                ),
                ("Accept-Ranges", "bytes".to_string()),
                ("Connection", "close".to_string()),
            ],
            body,
        );
    }

    #[test]
    fn parses_http_urls() {
        let url = HttpUrl::parse("http://127.0.0.1:8080/dir/file.wav?x=1#frag").unwrap();
        assert_eq!(url.host, "127.0.0.1");
        assert_eq!(url.port, 8080);
        assert_eq!(url.path, "/dir/file.wav?x=1");
        assert_eq!(url.authority, "127.0.0.1:8080");

        let url = HttpUrl::parse("http://example.com").unwrap();
        assert_eq!(url.port, 80);
        assert_eq!(url.path, "/");

        let url = HttpUrl::parse("http://[::1]:9000/x").unwrap();
        assert_eq!(url.host, "::1");
        assert_eq!(url.port, 9000);

        assert!(HttpUrl::parse("https://example.com/x").is_err());
        assert!(HttpUrl::parse("http:///x").is_err());
    }

    #[test]
    fn reads_body_and_reports_size() {
        let data = b"0123456789abcdef".to_vec();
        let expected = data.clone();
        let server = TestServer::start(move |_req, stream| {
            write_response(
                stream,
                "200 OK",
                &[
                    ("Content-Length", expected.len().to_string()),
                    ("Connection", "close".to_string()),
                ],
                &expected,
            );
        });

        let mut io = HttpIo::open(&server.url("/file")).unwrap();
        assert_eq!(io.size().unwrap(), 16);
        assert!(!io.is_seekable());

        let mut out = Vec::new();
        let mut buf = [0u8; 5];
        loop {
            let n = io.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        assert_eq!(out, data);
        assert_eq!(io.tell().unwrap(), 16);
    }

    #[test]
    fn decodes_chunked_body() {
        let server = TestServer::start(|_req, stream| {
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                )
                .unwrap();
            for chunk in [&b"hello "[..], b"chunked ", b"world"] {
                stream
                    .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                    .unwrap();
                stream.write_all(chunk).unwrap();
                stream.write_all(b"\r\n").unwrap();
            }
            stream.write_all(b"0\r\n\r\n").unwrap();
        });

        let mut io = HttpIo::open(&server.url("/chunked")).unwrap();
        let mut out = Vec::new();
        let mut buf = [0u8; 4];
        loop {
            let n = io.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        assert_eq!(out, b"hello chunked world");
        assert!(io.size().is_err());
    }

    #[test]
    fn seeks_with_range_requests() {
        let data: Vec<u8> = (0..=255u8).cycle().take(100_000).collect();
        let served = data.clone();
        let server = TestServer::start(move |req, stream| serve_range(req, stream, &served));

        let mut io = BufferedIo::new(Box::new(HttpIo::open(&server.url("/media")).unwrap()));
        assert!(io.is_seekable());
        assert_eq!(io.size().unwrap(), 100_000);

        // Forward seek.
        io.seek(50_000).unwrap();
        let bytes = io.read_bytes(32).unwrap();
        assert_eq!(bytes, data[50_000..50_032]);

        // Backward seek.
        io.seek(10).unwrap();
        let bytes = io.read_bytes(32).unwrap();
        assert_eq!(bytes, data[10..42]);

        // Seeking past the end does not reconnect and reads EOF.
        io.seek(100_001).unwrap();
        assert!(io.read_bytes(1).is_err());
    }

    #[test]
    fn seeks_on_non_range_server_by_discarding() {
        let data: Vec<u8> = (0..10_000u32).map(|i| i as u8).collect();
        let served = data.clone();
        let server = TestServer::start(move |_req, stream| {
            write_response(
                stream,
                "200 OK",
                &[
                    ("Content-Length", served.len().to_string()),
                    ("Connection", "close".to_string()),
                ],
                &served,
            );
        });

        let mut io = BufferedIo::new(Box::new(HttpIo::open(&server.url("/no-range")).unwrap()));
        assert!(!io.is_seekable());
        // Probe-style rewind to 0 works by reconnecting even without ranges.
        io.seek(0).unwrap();
        let bytes = io.read_bytes(100).unwrap();
        assert_eq!(bytes, data[..100]);
        // A forward seek reconnects and discards the prefix.
        io.seek(500).unwrap();
        let bytes = io.read_bytes(32).unwrap();
        assert_eq!(bytes, data[500..532]);
        // A backward seek reconnects from 0 and discards again.
        io.seek(10).unwrap();
        let bytes = io.read_bytes(32).unwrap();
        assert_eq!(bytes, data[10..42]);
    }

    /// Read one [`HttpIo`] to EOF and return everything it delivered.
    fn read_to_end(io: &mut HttpIo) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = [0u8; 512];
        loop {
            let n = io.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        out
    }

    #[test]
    fn reconnects_after_truncated_body() {
        let data: Vec<u8> = (0..=255u8).cycle().take(8192).collect();
        let served = data.clone();
        let requests = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&requests);
        let server = TestServer::start(move |req, stream| {
            if count.fetch_add(1, Ordering::SeqCst) == 0 {
                // First reply declares the full length but closes after a
                // prefix, like a dropped connection.
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            served.len()
                        )
                        .as_bytes(),
                    )
                    .unwrap();
                stream.write_all(&served[..1000]).unwrap();
                stream.flush().unwrap();
            } else {
                serve_range(req, stream, &served);
            }
        });

        let mut io = HttpIo::open(&server.url("/flaky")).unwrap();
        assert_eq!(read_to_end(&mut io), data);
        assert!(requests.load(Ordering::SeqCst) >= 2);
    }

    #[test]
    fn reconnects_after_truncated_chunked_body() {
        let data: Vec<u8> = (0..=255u8).cycle().take(4000).collect();
        let served = data.clone();
        let requests = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&requests);
        let server = TestServer::start(move |req, stream| {
            if count.fetch_add(1, Ordering::SeqCst) == 0 {
                stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                    )
                    .unwrap();
                for chunk in served[..2000].chunks(500) {
                    stream
                        .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                        .unwrap();
                    stream.write_all(chunk).unwrap();
                    stream.write_all(b"\r\n").unwrap();
                }
                stream.flush().unwrap();
                // Close without the terminating zero chunk.
            } else {
                serve_range(req, stream, &served);
            }
        });

        let mut io = HttpIo::open(&server.url("/chunk-flaky")).unwrap();
        assert_eq!(read_to_end(&mut io), data);
        assert!(requests.load(Ordering::SeqCst) >= 2);
    }

    #[test]
    fn exhausted_reconnects_report_truncation() {
        // Every reply declares a body but delivers nothing from it.
        let server = TestServer::start(|_req, stream| {
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4096\r\nConnection: close\r\n\r\n")
                .unwrap();
            stream.flush().unwrap();
        });
        let mut io = HttpIo::open(&server.url("/empty")).unwrap();
        let mut buf = [0u8; 64];
        let err = loop {
            match io.read(&mut buf) {
                Ok(0) => panic!("truncated body reported as EOF"),
                Ok(_) => continue,
                Err(e) => break e,
            }
        };
        assert_eq!(err, Error::Io(std::io::ErrorKind::UnexpectedEof));
    }

    #[test]
    fn reconnects_when_range_reply_ends_early() {
        // A server that caps every range reply: the client must resume at the
        // end of each partial body instead of reporting EOF.
        const CAP: usize = 700;
        let data: Vec<u8> = (0..=255u8).cycle().take(5000).collect();
        let served = data.clone();
        let server = TestServer::start(move |req, stream| {
            let start = (req.range.unwrap_or(0) as usize).min(served.len());
            let end = (start + CAP).min(served.len());
            let body = &served[start..end];
            write_response(
                stream,
                "206 Partial Content",
                &[
                    ("Content-Length", body.len().to_string()),
                    (
                        "Content-Range",
                        format!("bytes {}-{}/{}", start, end - 1, served.len()),
                    ),
                    ("Accept-Ranges", "bytes".to_string()),
                    ("Connection", "close".to_string()),
                ],
                body,
            );
        });

        let mut io = HttpIo::open(&server.url("/capped")).unwrap();
        assert_eq!(io.size().unwrap(), 5000);
        assert_eq!(read_to_end(&mut io), data);
    }

    #[test]
    fn interrupt_aborts_blocked_read() {
        let server = TestServer::start(|_req, stream| {
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
                .unwrap();
            stream.write_all(&[0u8; 8]).unwrap();
            stream.flush().unwrap();
            thread::sleep(Duration::from_secs(3));
        });

        let interrupt = Interrupt::new();
        let mut io = HttpIo::open(&server.url("/slow")).unwrap();
        io.set_interrupt(interrupt.clone());

        let canceller = interrupt.clone();
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(100));
            canceller.cancel();
        });

        let start = std::time::Instant::now();
        let mut buf = [0u8; 64];
        let mut result = Ok(0);
        // The first read may still return the 8 buffered bytes; the next one blocks.
        for _ in 0..3 {
            result = io.read(&mut buf);
            if result.is_err() {
                break;
            }
        }
        let elapsed = start.elapsed();
        handle.join().unwrap();
        assert_eq!(result.unwrap_err(), Error::Interrupted);
        assert!(elapsed < Duration::from_secs(2), "took {elapsed:?}");
    }

    #[test]
    fn http_error_status_is_reported() {
        let server = TestServer::start(|_req, stream| {
            write_response(
                stream,
                "404 Not Found",
                &[("Content-Length", "0".to_string())],
                b"",
            );
        });
        let err = HttpIo::open(&server.url("/missing")).unwrap_err();
        match err {
            Error::Other(message) => assert!(message.contains("404"), "{message}"),
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn redirects_are_followed() {
        let data = b"redirected".to_vec();
        let served = data.clone();
        let server = TestServer::start(move |req, stream| {
            if req.path == "/moved" {
                write_response(
                    stream,
                    "302 Found",
                    &[
                        ("Location", "/target".to_string()),
                        ("Content-Length", "0".to_string()),
                    ],
                    b"",
                );
            } else {
                write_response(
                    stream,
                    "200 OK",
                    &[
                        ("Content-Length", served.len().to_string()),
                        ("Connection", "close".to_string()),
                    ],
                    &served,
                );
            }
        });

        let mut io = HttpIo::open(&server.url("/moved")).unwrap();
        let mut buf = Vec::new();
        let mut chunk = [0u8; 16];
        loop {
            let n = io.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        assert_eq!(buf, data);
    }

    #[test]
    fn seek_from_end_uses_size() {
        let data = b"0123456789".to_vec();
        let served = data.clone();
        let server = TestServer::start(move |req, stream| serve_range(req, stream, &served));
        let mut io = HttpIo::open(&server.url("/small")).unwrap();
        assert_eq!(io.seek(SeekFrom::End(-4)).unwrap(), 6);
        let mut buf = [0u8; 4];
        let n = io.read(&mut buf).unwrap();
        assert_eq!(&buf[..n], b"6789");
    }
}
