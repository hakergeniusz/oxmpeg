//! HTTP/1.1 and HTTPS read-only protocol for `http://` and `https://` URLs.
//!
//! Ported from FFmpeg's `libavformat/http.c` and `libavformat/tls.c` for the
//! subset oxmpeg needs: a plain GET request, byte-range seeking by reconnecting
//! with a new `Range` header, chunked transfer decoding, bounded reconnects
//! after a dropped or truncated response, and cooperative cancellation through
//! [`Interrupt`]. Custom request headers, a `Cookie` header and a `User-Agent`
//! override are configured through [`HttpOptions`]; `Set-Cookie` values seen in
//! responses are echoed back for the rest of the session (FFmpeg's `headers`,
//! `cookies` and `user_agent` options).
//!
//! HTTPS runs the same HTTP framing over a rustls client. Certificate chain
//! and hostname verification are ON by default (FFmpeg's `tls_verify`,
//! default 1). Verification can be turned off only explicitly, mirroring
//! FFmpeg's `tls_verify=0`, through [`HttpOptions::insecure`]; a custom CA
//! bundle replaces the system trust store through [`HttpOptions::ca_file`]
//! (FFmpeg's `ca_file`/`cafile`). Redirects from `https://` down to `http://`
//! are refused so a redirect cannot silently drop TLS.
//!
//! An HTTP proxy can be configured through the `http_proxy=` URL query
//! parameter, [`HttpOptions::with_proxy`], or the `http_proxy`/`https_proxy`
//! environment variables, with `no_proxy` bypassing it. Plain `http://`
//! requests are forwarded to the proxy as absolute URIs; `https://` requests
//! open a `CONNECT` tunnel through it and run TLS end to end.

use std::io::{BufReader, Read, SeekFrom, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use oxmpeg_core::error::{Error, Result};
use rustls::pki_types::pem::PemObject;

use crate::clock::Deadline;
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
/// Overall budget for one TLS handshake. Socket polls are short so an
/// [`Interrupt`] is observed promptly; this bounds a peer that never finishes.
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
/// `User-Agent` sent when no override is configured (FFmpeg sends `Lavf/...`).
const DEFAULT_USER_AGENT: &str = "oxmpeg";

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

/// URL scheme of an HTTP resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    Http,
    Https,
}

impl Scheme {
    /// Port used when the URL does not spell one out.
    fn default_port(self) -> u16 {
        match self {
            Self::Http => 80,
            Self::Https => 443,
        }
    }

    /// Scheme name as it appears in a URL.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Https => "https",
        }
    }
}

/// Options for opening an HTTP(S) URL, mirroring FFmpeg's `http`/`tls`
/// options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpOptions {
    /// Verify the peer certificate chain and hostname (FFmpeg's
    /// `tls_verify`/`verify`, default 1).
    pub tls_verify: bool,
    /// PEM CA bundle to trust instead of the system store (FFmpeg's
    /// `ca_file`/`cafile`). Ignored when `tls_verify` is false.
    pub ca_file: Option<PathBuf>,
    /// Value of the `Cookie` request header (FFmpeg's `cookies`).
    pub cookies: Option<String>,
    /// Extra request headers, one `Name: value` per line separated by CRLF
    /// (FFmpeg's `headers`). A header here replaces the built-in default with
    /// the same name.
    pub headers: Option<String>,
    /// Value of the `User-Agent` request header (FFmpeg's `user_agent`).
    pub user_agent: Option<String>,
    /// HTTP proxy URL (FFmpeg's `http_proxy` option), for example
    /// `http://127.0.0.1:3128`. When unset, the `http_proxy`/`https_proxy`
    /// environment variables apply. A `http_proxy=` URL query parameter
    /// overrides this field.
    pub http_proxy: Option<String>,
    /// Hosts that bypass the proxy, comma or space separated, with the same
    /// pattern syntax as the `no_proxy` environment variable. When unset, the
    /// environment variable applies.
    pub no_proxy: Option<String>,
}

impl Default for HttpOptions {
    fn default() -> Self {
        Self {
            tls_verify: true,
            ca_file: None,
            cookies: None,
            headers: None,
            user_agent: None,
            http_proxy: None,
            no_proxy: None,
        }
    }
}

impl HttpOptions {
    /// Disable certificate verification (FFmpeg's `tls_verify=0`).
    ///
    /// Only for self-signed servers; the connection is then vulnerable to
    /// anyone who can intercept it.
    pub fn insecure() -> Self {
        Self {
            tls_verify: false,
            ..Self::default()
        }
    }

    /// Trust `ca_file` instead of the system trust store (FFmpeg's
    /// `ca_file`).
    pub fn with_ca_file(mut self, ca_file: impl Into<PathBuf>) -> Self {
        self.ca_file = Some(ca_file.into());
        self
    }

    /// Send `cookies` as the `Cookie` request header (FFmpeg's `cookies`).
    pub fn with_cookies(mut self, cookies: impl Into<String>) -> Self {
        self.cookies = Some(cookies.into());
        self
    }

    /// Add custom request headers, CRLF-separated (FFmpeg's `headers`).
    pub fn with_headers(mut self, headers: impl Into<String>) -> Self {
        self.headers = Some(headers.into());
        self
    }

    /// Override the `User-Agent` request header (FFmpeg's `user_agent`).
    pub fn with_user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = Some(user_agent.into());
        self
    }

    /// Send requests through `proxy` (FFmpeg's `http_proxy`).
    pub fn with_proxy(mut self, proxy: impl Into<String>) -> Self {
        self.http_proxy = Some(proxy.into());
        self
    }

    /// Bypass the proxy for the hosts in `no_proxy` (the `no_proxy`
    /// environment variable syntax).
    pub fn with_no_proxy(mut self, no_proxy: impl Into<String>) -> Self {
        self.no_proxy = Some(no_proxy.into());
        self
    }
}

/// A parsed `http://` or `https://` URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpUrl {
    pub scheme: Scheme,
    pub host: String,
    pub port: u16,
    /// Path plus query string, always starting with `/`.
    pub path: String,
    /// Value for the `Host` header (`host[:port]`, without userinfo).
    pub authority: String,
}

impl HttpUrl {
    /// Parse an absolute `http://` or `https://` URL.
    pub fn parse(url: &str) -> Result<Self> {
        let (scheme, rest) = if url
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        {
            (Scheme::Http, &url[7..])
        } else if url
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
        {
            (Scheme::Https, &url[8..])
        } else {
            return Err(Error::ProtocolNotFound);
        };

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
                "" => scheme.default_port(),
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
                (authority.to_string(), scheme.default_port())
            }
        } else {
            (authority.to_string(), scheme.default_port())
        };
        if host.is_empty() {
            return Err(Error::InvalidArgument);
        }
        // A Host header is built from these bytes; refuse controls and
        // whitespace so a crafted URL cannot split the request (FFmpeg checks
        // the hostname for CR/LF in http.c).
        if host.bytes().any(|b| b <= b' ' || b == 0x7f) {
            return Err(Error::InvalidArgument);
        }

        Ok(Self {
            scheme,
            host,
            port,
            path: escape_path(&path),
            authority: authority.to_string(),
        })
    }

    /// `host:port` with IPv6 literals bracketed, for absolute request URIs
    /// and `CONNECT` targets.
    fn host_port(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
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

/// Session cookie store: pairs from the `cookies` option plus cookies
/// captured from `Set-Cookie` responses, sent as one `Cookie` header.
///
/// FFmpeg models this as a newline-delimited `Set-Cookie` string plus an
/// `AVDictionary`; a single ordered list of pairs gives the same behavior for
/// the session-scoped, single-host case oxmpeg needs.
#[derive(Debug, Default)]
struct CookieJar {
    /// `(name, value)` in send order; a repeated name updates in place.
    entries: Vec<(String, String)>,
}

impl CookieJar {
    /// Start from a `Cookie` header value (`a=b; c=d`).
    fn from_header(header: Option<&str>) -> Self {
        let mut jar = Self::default();
        if let Some(header) = header {
            for pair in header.split(';') {
                if let Some((name, value)) = pair.trim().split_once('=') {
                    let name = name.trim();
                    if !name.is_empty() {
                        jar.set(name, value.trim());
                    }
                }
            }
        }
        jar
    }

    /// Insert or replace one cookie.
    fn set(&mut self, name: &str, value: &str) {
        if let Some(entry) = self.entries.iter_mut().find(|(n, _)| n == name) {
            entry.1 = value.to_string();
        } else {
            self.entries.push((name.to_string(), value.to_string()));
        }
    }

    /// Capture the `name=value` pair of one `Set-Cookie` header value.
    ///
    /// Attributes (`Path`, `Domain`, `Expires`, `Secure`, ...) are ignored:
    /// the jar is session-scoped and only ever sent back to the host that set
    /// it, so there is no cross-site exposure to guard against.
    fn store_set_cookie(&mut self, set_cookie: &str) {
        let pair = set_cookie.split(';').next().unwrap_or("").trim();
        if let Some((name, value)) = pair.split_once('=') {
            let name = name.trim();
            if !name.is_empty() {
                self.set(name, value.trim());
            }
        }
    }

    /// Render the `Cookie` header value, or `None` when the jar is empty.
    fn header_value(&self) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }
        Some(
            self.entries
                .iter()
                .map(|(name, value)| format!("{name}={value}"))
                .collect::<Vec<_>>()
                .join("; "),
        )
    }
}

/// Reject CR/LF in a header value: it would end the line early and let the
/// rest of the value inject extra headers.
fn check_header_value(value: &str) -> Result<()> {
    if value.bytes().any(|b| b == b'\r' || b == b'\n') {
        return Err(Error::InvalidArgument);
    }
    Ok(())
}

/// Split the `headers` option into validated `(name, value)` lines.
///
/// FFmpeg treats the string as CRLF-separated and appends a final CRLF when it
/// is missing; lone LF separators and a trailing terminator are accepted here
/// too. Every non-empty line must be `Name: value`, the name must be a plain
/// header token, and the value may not contain CR or LF.
fn parse_custom_headers(headers: Option<&str>) -> Result<Vec<(String, String)>> {
    let Some(headers) = headers else {
        return Ok(Vec::new());
    };
    let mut parsed = Vec::new();
    for line in headers.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        let (name, value) = line.split_once(':').ok_or(Error::InvalidArgument)?;
        let name = name.trim();
        if name.is_empty() || name.bytes().any(|b| b <= b' ' || b == 0x7f || b == b':') {
            return Err(Error::InvalidArgument);
        }
        let value = value.trim();
        check_header_value(value)?;
        parsed.push((name.to_string(), value.to_string()));
    }
    Ok(parsed)
}

/// Decode `%XX` escapes in a query parameter value.
fn percent_decode(value: &str) -> String {
    fn hex(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            b'A'..=b'F' => Some(byte - b'A' + 10),
            _ => None,
        }
    }
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(high), Some(low)) = (hex(bytes[i + 1]), hex(bytes[i + 2]))
        {
            out.push(high << 4 | low);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Remove a `http_proxy=` parameter from the URL query and return its value.
///
/// Mirrors FFmpeg's options-in-URL convention: the parameter configures the
/// protocol, so it is not forwarded to the server. Other query parameters are
/// preserved in order.
fn take_http_proxy_query(url: &mut HttpUrl) -> Option<String> {
    let (path, query) = url.path.split_once('?')?;
    let mut proxy = None;
    let mut kept = Vec::new();
    for param in query.split('&') {
        match param.split_once('=') {
            Some(("http_proxy", value)) => proxy = Some(percent_decode(value)),
            _ => kept.push(param),
        }
    }
    let proxy = proxy?;
    url.path = if kept.is_empty() {
        path.to_string()
    } else {
        format!("{path}?{}", kept.join("&"))
    };
    Some(proxy)
}

/// HTTP proxy endpoint chosen for one connection.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ProxyTarget {
    host: String,
    port: u16,
}

/// Proxy-related environment variables, snapshotted per connection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ProxyEnv {
    http_proxy: Option<String>,
    https_proxy: Option<String>,
    no_proxy: Option<String>,
}

impl ProxyEnv {
    /// Read the process environment. Lowercase names win over uppercase and
    /// an empty value counts as unset.
    fn from_process() -> Self {
        Self {
            http_proxy: env_value("http_proxy").or_else(|| env_value("HTTP_PROXY")),
            https_proxy: env_value("https_proxy").or_else(|| env_value("HTTPS_PROXY")),
            no_proxy: env_value("no_proxy").or_else(|| env_value("NO_PROXY")),
        }
    }
}

fn env_value(name: &str) -> Option<String> {
    std::env::var_os(name)
        .and_then(|value| value.into_string().ok())
        .filter(|value| !value.trim().is_empty())
}

/// Resolve the proxy for `url`.
///
/// The `http_proxy` option (set directly or by the URL query parameter) wins
/// over the environment. `https` targets consult `https_proxy` first and
/// fall back to `http_proxy`, matching FFmpeg, which tunnels HTTPS through
/// the plain `http_proxy` variable. `no_proxy` matching bypasses whichever
/// proxy was selected, and only `http://` proxy URLs are used.
fn select_proxy(
    url: &HttpUrl,
    option_proxy: Option<&str>,
    option_no_proxy: Option<&str>,
    env: &ProxyEnv,
) -> Result<Option<ProxyTarget>> {
    let proxy = match option_proxy {
        Some(proxy) => proxy,
        None => match url.scheme {
            Scheme::Http => env.http_proxy.as_deref().unwrap_or(""),
            Scheme::Https => env
                .https_proxy
                .as_deref()
                .or(env.http_proxy.as_deref())
                .unwrap_or(""),
        },
    };
    let no_proxy = option_no_proxy.or(env.no_proxy.as_deref());
    if host_matches_no_proxy(no_proxy, &url.host) {
        return Ok(None);
    }
    parse_proxy(proxy)
}

/// Parse a proxy URL. Only `http://` proxies are used (FFmpeg ignores any
/// other scheme) and an empty URL disables the proxy.
fn parse_proxy(proxy: &str) -> Result<Option<ProxyTarget>> {
    let proxy = proxy.trim();
    if proxy.is_empty() {
        return Ok(None);
    }
    let is_http = proxy
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"));
    if !is_http {
        return Ok(None);
    }
    let url = HttpUrl::parse(proxy)?;
    Ok(Some(ProxyTarget {
        host: url.host,
        port: url.port,
    }))
}

/// Whether `host` matches a `no_proxy` list (FFmpeg's
/// `ff_http_match_no_proxy`).
///
/// Entries are separated by commas or spaces, `*` matches every host, and a
/// leading `*.` or `.` makes an entry match the domain and all its
/// subdomains.
fn host_matches_no_proxy(no_proxy: Option<&str>, host: &str) -> bool {
    let Some(no_proxy) = no_proxy else {
        return false;
    };
    no_proxy
        .split([',', ' '])
        .map(str::trim)
        .filter(|pattern| !pattern.is_empty())
        .any(|pattern| host_matches_pattern(host, pattern))
}

fn host_matches_pattern(host: &str, pattern: &str) -> bool {
    if pattern == "*" {
        return true;
    }
    let pattern = pattern
        .strip_prefix("*.")
        .or_else(|| pattern.strip_prefix('.'))
        .unwrap_or(pattern);
    let pattern = pattern.strip_suffix('.').unwrap_or(pattern);
    if pattern.is_empty() || host.len() < pattern.len() {
        return false;
    }
    let start = host.len() - pattern.len();
    let Some(suffix) = host.get(start..) else {
        return false;
    };
    suffix.eq_ignore_ascii_case(pattern) && (start == 0 || host.as_bytes()[start - 1] == b'.')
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
    /// `Set-Cookie` header values, in arrival order.
    set_cookie: Vec<String>,
}

/// One HTTP connection: plain TCP, or TLS layered over TCP.
enum HttpStream {
    Plain(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
}

impl Read for HttpStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.read(buf),
            Self::Tls(stream) => stream.read(buf),
        }
    }
}

impl Write for HttpStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.write(buf),
            Self::Tls(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(stream) => stream.flush(),
            Self::Tls(stream) => stream.flush(),
        }
    }
}

impl std::fmt::Debug for HttpStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plain(stream) => f.debug_tuple("Plain").field(stream).finish(),
            Self::Tls(_) => f.write_str("Tls(..)"),
        }
    }
}

/// rustls crypto provider used for every HTTPS connection.
///
/// rustls 0.23.48 deprecated ring's provider because ring has no
/// post-quantum key exchange; aws-lc-rs would need a cmake-driven C build for
/// a forward-looking property, so ring stays until that changes.
#[expect(deprecated)]
fn crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Build the TLS client configuration for `options`.
///
/// Verification is the default: roots come from `ca_file` when set and from
/// the platform store otherwise. Disabling it is the only path that installs
/// the accept-anything verifier.
fn tls_client_config(options: &HttpOptions) -> Result<Arc<rustls::ClientConfig>> {
    let provider = crypto_provider();
    let builder = rustls::ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| Error::Other(format!("TLS configuration failed: {e}")))?;
    let config = if options.tls_verify {
        builder
            .with_root_certificates(load_roots(options.ca_file.as_deref())?)
            .with_no_client_auth()
    } else {
        builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(AcceptAnyCertificate { provider }))
            .with_no_client_auth()
    };
    Ok(Arc::new(config))
}

/// Load trust anchors from `ca_file`, or the platform store when it is unset.
fn load_roots(ca_file: Option<&Path>) -> Result<rustls::RootCertStore> {
    let mut roots = rustls::RootCertStore::empty();
    match ca_file {
        Some(path) => {
            let data = std::fs::read(path).map_err(|e| {
                Error::from(e).with_context(format!("failed to read CA file '{}'", path.display()))
            })?;
            let mut count = 0usize;
            // rustls-pki-types has the PEM parser; rustls-pemfile is
            // unmaintained (RUSTSEC-2025-0134).
            for cert in rustls::pki_types::CertificateDer::pem_slice_iter(&data) {
                let cert = cert.map_err(|e| {
                    Error::Other(format!("invalid CA file '{}': {e}", path.display()))
                })?;
                roots.add(cert).map_err(|e| {
                    Error::Other(format!(
                        "invalid CA certificate in '{}': {e}",
                        path.display()
                    ))
                })?;
                count += 1;
            }
            if count == 0 {
                return Err(Error::Other(format!(
                    "no CA certificates found in '{}'",
                    path.display()
                )));
            }
        }
        None => {
            let native = rustls_native_certs::load_native_certs();
            for cert in native.certs {
                let _ = roots.add(cert);
            }
        }
    }
    Ok(roots)
}

/// Certificate verifier used only when the caller explicitly disables
/// verification (FFmpeg's `tls_verify=0`). It still checks the handshake
/// signature so the connection is bound to the presented key.
#[derive(Debug)]
struct AcceptAnyCertificate {
    provider: Arc<rustls::crypto::CryptoProvider>,
}

impl rustls::client::danger::ServerCertVerifier for AcceptAnyCertificate {
    fn verify_server_cert(
        &self,
        _end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> std::result::Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> std::result::Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> std::result::Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// An open HTTP response body.
#[derive(Debug)]
struct HttpConn {
    reader: BufReader<HttpStream>,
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
    /// TLS, trust and request-header options, fixed for the lifetime of the
    /// connection.
    options: HttpOptions,
    /// Cookies sent with every request; updated from `Set-Cookie` responses.
    cookies: CookieJar,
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
    /// Connect to `url` with default options (TLS verification on).
    pub fn open(url: &str) -> Result<Self> {
        Self::open_with_options(url, HttpOptions::default())
    }

    /// Connect to `url`, honoring `options`.
    ///
    /// A `http_proxy=` parameter in the URL query overrides
    /// [`HttpOptions::http_proxy`] and is removed from the request path.
    pub fn open_with_options(url: &str, mut options: HttpOptions) -> Result<Self> {
        let mut url = HttpUrl::parse(url)?;
        if let Some(proxy) = take_http_proxy_query(&mut url) {
            options.http_proxy = Some(proxy);
        }
        let cookies = CookieJar::from_header(options.cookies.as_deref());
        let mut io = Self {
            url,
            options,
            cookies,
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

    /// Resolve, connect (directly or through a proxy), negotiate TLS when the
    /// URL is `https`, and send one GET, returning the response head.
    ///
    /// Cookies from any `Set-Cookie` in the reply are stored in the session
    /// jar, so the next request (a redirect, a seek or a reconnect) echoes
    /// them back.
    fn send_request(&mut self, offset: u64) -> Result<(BufReader<HttpStream>, ResponseHead)> {
        let proxy = self.proxy_target()?;
        let mut stream = match (&proxy, self.url.scheme) {
            (Some(proxy), Scheme::Http) => {
                HttpStream::Plain(self.connect_tcp(&proxy.host, proxy.port)?)
            }
            (Some(proxy), Scheme::Https) => {
                let mut tcp = self.connect_tcp(&proxy.host, proxy.port)?;
                self.connect_tunnel(&mut tcp)?;
                HttpStream::Tls(Box::new(self.tls_handshake(tcp)?))
            }
            (None, Scheme::Http) => {
                HttpStream::Plain(self.connect_tcp(&self.url.host, self.url.port)?)
            }
            (None, Scheme::Https) => {
                let tcp = self.connect_tcp(&self.url.host, self.url.port)?;
                HttpStream::Tls(Box::new(self.tls_handshake(tcp)?))
            }
        };

        // A plain-HTTP request through a proxy carries the absolute URI
        // (FFmpeg's http_open_cnx_internal reassembles it); direct requests
        // and CONNECT tunnels use the origin-form path.
        let target = if proxy.is_some() && self.url.scheme == Scheme::Http {
            format!("http://{}{}", self.url.host_port(), self.url.path)
        } else {
            self.url.path.clone()
        };

        let request = self.build_request(offset, &target)?;
        self.write_all(&mut stream, request.as_bytes())?;

        let mut reader = BufReader::new(stream);
        let head = read_response_head(&mut reader, &self.interrupt)?;
        for cookie in &head.set_cookie {
            self.cookies.store_set_cookie(cookie);
        }
        Ok((reader, head))
    }

    /// Assemble the GET request, applying the `headers`, `cookies` and
    /// `user_agent` options.
    ///
    /// Custom headers replace the built-in default of the same name, like
    /// FFmpeg's `has_header` checks, and are appended last.
    fn build_request(&self, offset: u64, target: &str) -> Result<String> {
        let custom = parse_custom_headers(self.options.headers.as_deref())?;
        let overrides = |name: &str| custom.iter().any(|(n, _)| n.eq_ignore_ascii_case(name));

        let mut request = format!("GET {target} HTTP/1.1\r\n");
        if !overrides("User-Agent") {
            let agent = self
                .options
                .user_agent
                .as_deref()
                .unwrap_or(DEFAULT_USER_AGENT);
            check_header_value(agent)?;
            request.push_str(&format!("User-Agent: {agent}\r\n"));
        }
        if !overrides("Accept") {
            request.push_str("Accept: */*\r\n");
        }
        if !overrides("Range") {
            request.push_str(&format!("Range: bytes={offset}-\r\n"));
        }
        if !overrides("Connection") {
            request.push_str("Connection: close\r\n");
        }
        if !overrides("Host") {
            request.push_str(&format!("Host: {}\r\n", self.url.authority));
        }
        if !overrides("Cookie")
            && let Some(cookies) = self.cookies.header_value()
        {
            check_header_value(&cookies)?;
            request.push_str(&format!("Cookie: {cookies}\r\n"));
        }
        for (name, value) in &custom {
            request.push_str(&format!("{name}: {value}\r\n"));
        }
        request.push_str("\r\n");
        Ok(request)
    }

    /// Proxy for the current URL, from options, URL query, or environment.
    fn proxy_target(&self) -> Result<Option<ProxyTarget>> {
        let env = ProxyEnv::from_process();
        select_proxy(
            &self.url,
            self.options.http_proxy.as_deref(),
            self.options.no_proxy.as_deref(),
            &env,
        )
    }

    /// Resolve `host:port` and connect to the first reachable address.
    fn connect_tcp(&self, host: &str, port: u16) -> Result<TcpStream> {
        let addrs = (host, port).to_socket_addrs().map_err(Error::from)?;
        let mut last_error: Option<std::io::Error> = None;
        for addr in addrs {
            check_interrupt(&self.interrupt)?;
            match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
                Ok(stream) => {
                    stream.set_nodelay(true)?;
                    stream.set_read_timeout(Some(POLL_TIMEOUT))?;
                    stream.set_write_timeout(Some(POLL_TIMEOUT))?;
                    return Ok(stream);
                }
                Err(e) => last_error = Some(e),
            }
        }
        Err(Error::from(last_error.unwrap_or_else(|| {
            std::io::Error::from(std::io::ErrorKind::AddrNotAvailable)
        })))
    }

    /// Ask the proxy to open a tunnel to this URL's host with `CONNECT` and
    /// consume its reply head, leaving the socket ready for TLS.
    ///
    /// The CONNECT reply has no body, and the TLS client speaks first, so no
    /// tunnel bytes can be buffered together with the head.
    fn connect_tunnel(&self, tcp: &mut TcpStream) -> Result<()> {
        let target = self.url.host_port();
        let request = format!(
            "CONNECT {target} HTTP/1.1\r\n\
             Host: {target}\r\n\
             Connection: close\r\n\
             \r\n"
        );
        self.write_all(tcp, request.as_bytes())?;

        let line = read_header_line(tcp, &self.interrupt)?;
        let mut parts = line.split_whitespace();
        let version = parts.next().unwrap_or("");
        if !version.starts_with("HTTP/") {
            return Err(Error::InvalidData);
        }
        let code: u16 = parts
            .next()
            .and_then(|code| code.parse().ok())
            .ok_or(Error::InvalidData)?;
        let reason = parts.collect::<Vec<_>>().join(" ");
        loop {
            if read_header_line(tcp, &self.interrupt)?.is_empty() {
                break;
            }
        }
        if !(200..300).contains(&code) {
            return Err(Error::Other(format!(
                "HTTP proxy CONNECT failed: {code} {reason}"
            )));
        }
        Ok(())
    }

    /// Wrap `tcp` in TLS for the URL host and complete the handshake.
    ///
    /// The host is both the SNI name and the name the certificate is checked
    /// against (rustls omits SNI for IP literals per RFC 6066 but still checks
    /// the certificate's IP address SAN). With verification disabled the
    /// handshake only checks that the peer proves possession of its key.
    fn tls_handshake(
        &self,
        tcp: TcpStream,
    ) -> Result<rustls::StreamOwned<rustls::ClientConnection, TcpStream>> {
        let config = tls_client_config(&self.options)?;
        let server_name = rustls::pki_types::ServerName::try_from(self.url.host.clone())
            .map_err(|_| Error::Other(format!("invalid TLS server name '{}'", self.url.host)))?;
        let conn = rustls::ClientConnection::new(config, server_name)
            .map_err(|e| Error::Other(format!("TLS setup failed: {e}")))?;
        let mut stream = rustls::StreamOwned::new(conn, tcp);
        let deadline = Deadline::after(TLS_HANDSHAKE_TIMEOUT);
        while stream.conn.is_handshaking() {
            check_interrupt(&self.interrupt)?;
            if deadline.expired() {
                return Err(Error::Io(std::io::ErrorKind::TimedOut));
            }
            match stream.conn.complete_io(&mut stream.sock) {
                Ok(_) => {}
                Err(e) if is_poll_timeout(&e) => continue,
                Err(e) => {
                    return Err(Error::Other(format!(
                        "TLS handshake with {} failed: {e}",
                        self.url.host
                    )));
                }
            }
        }
        Ok(stream)
    }

    /// Write the whole request, observing timeouts and cancellation.
    fn write_all(&self, stream: &mut impl Write, mut data: &[u8]) -> Result<()> {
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
        let deadline = Deadline::after(delay);
        while let Some(left) = deadline.remaining() {
            check_interrupt(&self.interrupt)?;
            std::thread::sleep(left.min(Duration::from_millis(5)));
        }
        Ok(())
    }
}

/// Read from a socket, retrying poll timeouts until data, EOF or cancel.
fn read_retry(
    reader: &mut BufReader<HttpStream>,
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
    reader: &mut BufReader<HttpStream>,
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
    reader: &mut BufReader<HttpStream>,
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
            } else if name.eq_ignore_ascii_case("Set-Cookie") {
                head.set_cookie.push(value.to_string());
            }
        }

        if (100..200).contains(&head.code) {
            continue;
        }
        return Ok(head);
    }
}

/// Read one CRLF-terminated header line, observing cancellation.
fn read_header_line(reader: &mut impl Read, interrupt: &Option<Interrupt>) -> Result<String> {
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
///
/// An absolute `http://` or `https://` location replaces the URL; a
/// scheme-relative `//host/path` keeps the current scheme; anything else is a
/// path relative to the current one. A redirect from `https://` down to plain
/// `http://` is refused: following it would silently drop TLS for the rest of
/// the transfer.
fn resolve_location(base: &HttpUrl, location: &str) -> Result<HttpUrl> {
    let is_http = location
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"));
    let is_https = location
        .get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case("https://"));
    if is_http || is_https {
        if base.scheme == Scheme::Https && is_http {
            return Err(Error::Other(
                "refusing redirect from https:// to http://".into(),
            ));
        }
        return HttpUrl::parse(location);
    }
    if let Some(rest) = location.strip_prefix("//") {
        return HttpUrl::parse(&format!("{}://{rest}", base.scheme.as_str()));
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
    HttpUrl::parse(&format!("{}://{authority}{path}", base.scheme.as_str()))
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

/// Open an HTTP(S) URL read-only, with default TLS options.
fn open_http(url: &str, flags: ProtocolFlags) -> Result<Box<dyn IoContext>> {
    if flags.write {
        return Err(Error::Other("HTTP protocol is read-only".into()));
    }
    Ok(Box::new(HttpIo::open(url)?))
}

/// Protocol handler for the `http` scheme.
pub struct HttpProtocol;

impl Protocol for HttpProtocol {
    fn name(&self) -> &'static str {
        "http"
    }

    fn open(&self, url: &str, flags: ProtocolFlags) -> Result<Box<dyn IoContext>> {
        open_http(url, flags)
    }
}

inventory::submit!(&HttpProtocol as &dyn Protocol);

/// Protocol handler for the `https` scheme (HTTP over TLS).
pub struct HttpsProtocol;

impl Protocol for HttpsProtocol {
    fn name(&self) -> &'static str {
        "https"
    }

    fn open(&self, url: &str, flags: ProtocolFlags) -> Result<Box<dyn IoContext>> {
        open_http(url, flags)
    }
}

inventory::submit!(&HttpsProtocol as &dyn Protocol);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;
    use std::net::{SocketAddr, TcpListener};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};

    use super::*;
    use crate::io::BufferedIo;

    /// One parsed request from the test server.
    #[derive(Debug)]
    struct ServerRequest {
        method: String,
        path: String,
        range: Option<u64>,
        headers: Vec<(String, String)>,
    }

    impl ServerRequest {
        /// All values of header `name`, case-insensitively.
        fn header_values(&self, name: &str) -> Vec<&str> {
            self.headers
                .iter()
                .filter(|(n, _)| n.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
                .collect()
        }

        /// First value of header `name`, case-insensitively.
        fn header(&self, name: &str) -> Option<&str> {
            self.header_values(name).into_iter().next()
        }
    }

    /// Minimal single-purpose HTTP server used by the tests below.
    struct TestServer {
        addr: SocketAddr,
        stop: Arc<AtomicBool>,
        connections: Arc<AtomicUsize>,
        thread: Option<JoinHandle<()>>,
    }

    impl TestServer {
        fn start(handler: impl Fn(&ServerRequest, &mut TcpStream) + Send + Sync + 'static) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            listener.set_nonblocking(true).unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_thread = Arc::clone(&stop);
            let connections = Arc::new(AtomicUsize::new(0));
            let connection_count = Arc::clone(&connections);
            let handler = Arc::new(handler);
            let thread = thread::spawn(move || {
                while !stop_thread.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            connection_count.fetch_add(1, Ordering::SeqCst);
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
                connections,
                thread: Some(thread),
            }
        }

        fn url(&self, path: &str) -> String {
            format!("http://{}{}", self.addr, path)
        }

        /// Connections accepted so far.
        fn connections(&self) -> usize {
            self.connections.load(Ordering::SeqCst)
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

    /// Self-signed certificate plus key for the HTTPS test server.
    struct TestCertificate {
        cert: rustls::pki_types::CertificateDer<'static>,
        key: rustls::pki_types::PrivateKeyDer<'static>,
        /// PEM encoding, for the `ca_file` tests.
        pem: String,
    }

    /// Generate a self-signed certificate valid for `names`.
    fn test_certificate(names: &[&str]) -> TestCertificate {
        let params = rcgen::CertificateParams::new(
            names
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let key = rcgen::KeyPair::generate().unwrap();
        let cert = params.self_signed(&key).unwrap();
        TestCertificate {
            cert: cert.der().clone(),
            key: rustls::pki_types::PrivateKeyDer::Pkcs8(key.serialize_der().into()),
            pem: cert.pem(),
        }
    }

    /// Server config presenting `cert`.
    fn tls_server_config(cert: &TestCertificate) -> Arc<rustls::ServerConfig> {
        let config = rustls::ServerConfig::builder_with_provider(crypto_provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert.cert.clone()], cert.key.clone_key())
            .unwrap();
        Arc::new(config)
    }

    /// Minimal HTTPS server used by the TLS tests.
    struct TlsTestServer {
        addr: SocketAddr,
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl TlsTestServer {
        fn start(
            config: Arc<rustls::ServerConfig>,
            handler: impl Fn(
                &ServerRequest,
                &mut rustls::StreamOwned<rustls::ServerConnection, TcpStream>,
            ) + Send
            + Sync
            + 'static,
        ) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            listener.set_nonblocking(true).unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_thread = Arc::clone(&stop);
            let handler = Arc::new(handler);
            let thread = thread::spawn(move || {
                while !stop_thread.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((tcp, _)) => {
                            tcp.set_read_timeout(Some(Duration::from_secs(5))).ok();
                            tcp.set_write_timeout(Some(Duration::from_secs(5))).ok();
                            let Ok(conn) = rustls::ServerConnection::new(Arc::clone(&config))
                            else {
                                continue;
                            };
                            let mut stream = rustls::StreamOwned::new(conn, tcp);
                            if let Some(request) = read_request(&mut stream) {
                                handler(&request, &mut stream);
                            }
                            stream.conn.send_close_notify();
                            let _ = stream.flush();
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

        /// URL for `path`; the certificate must cover `localhost`.
        fn url(&self, path: &str) -> String {
            format!("https://localhost:{}{path}", self.addr.port())
        }
    }

    impl Drop for TlsTestServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    /// PEM CA file that removes itself at the end of the test.
    struct TempCaFile(PathBuf);

    impl TempCaFile {
        fn new(name: &str, pem: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "oxmpeg-https-test-{}-{name}.pem",
                std::process::id()
            ));
            std::fs::write(&path, pem).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempCaFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Read one CRLF-terminated line from the test connection.
    fn read_http_line(stream: &mut impl Read) -> Option<Vec<u8>> {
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

    fn read_request(stream: &mut impl Read) -> Option<ServerRequest> {
        let request_line = read_http_line(stream)?;
        let request_line = String::from_utf8_lossy(&request_line);
        let mut words = request_line.split_whitespace();
        let method = words.next()?.to_string();
        let path = words.next()?.to_string();
        let mut range = None;
        let mut headers = Vec::new();
        while let Some(header) = read_http_line(stream) {
            if header.is_empty() {
                break;
            }
            let header = String::from_utf8_lossy(&header);
            let Some((name, value)) = header.split_once(':') else {
                continue;
            };
            let (name, value) = (name.trim().to_string(), value.trim().to_string());
            if name.eq_ignore_ascii_case("range")
                && let Some(bytes) = value.strip_prefix("bytes=")
            {
                range = bytes.split('-').next().and_then(|n| n.parse().ok());
            }
            headers.push((name, value));
        }
        Some(ServerRequest {
            method,
            path,
            range,
            headers,
        })
    }

    fn write_response(
        stream: &mut impl Write,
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
    fn serve_range(request: &ServerRequest, stream: &mut impl Write, data: &[u8]) {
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

        let url = HttpUrl::parse("https://example.com/x").unwrap();
        assert_eq!(url.scheme, Scheme::Https);
        assert_eq!(url.port, 443);
        assert_eq!(url.path, "/x");

        assert!(HttpUrl::parse("ftp://example.com/x").is_err());
        assert!(HttpUrl::parse("http:///x").is_err());
        // A host with whitespace or controls would split the request line.
        assert!(HttpUrl::parse("http://exa mple.com/x").is_err());
        assert!(HttpUrl::parse("http://example.com\r\nX: y/x").is_err());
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

    /// Forward one proxied plain-HTTP request to its absolute-URI target and
    /// relay the reply, recording the request target the proxy saw.
    fn serve_forwarding_proxy(
        request: &ServerRequest,
        client: &mut TcpStream,
        seen: &Arc<Mutex<Vec<String>>>,
    ) {
        seen.lock().unwrap().push(request.path.clone());
        let target = HttpUrl::parse(&request.path).unwrap();
        let mut upstream = TcpStream::connect((target.host.as_str(), target.port)).unwrap();
        let range = request
            .range
            .map(|start| format!("Range: bytes={start}-\r\n"))
            .unwrap_or_default();
        write!(
            upstream,
            "GET {} HTTP/1.1\r\nHost: {}\r\n{range}Connection: close\r\n\r\n",
            target.path, target.authority
        )
        .unwrap();
        std::io::copy(&mut upstream, client).unwrap();
    }

    #[test]
    fn proxy_forwards_plain_http() {
        const DATA: &[u8] = b"served through the proxy";
        let origin = TestServer::start(|request, stream| serve_range(request, stream, DATA));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let proxy_seen = Arc::clone(&seen);
        let proxy = TestServer::start(move |request, stream| {
            serve_forwarding_proxy(request, stream, &proxy_seen)
        });

        // An explicit empty no_proxy keeps a no_proxy environment variable
        // from bypassing the proxy for the loopback servers.
        let mut io = HttpIo::open_with_options(
            &origin.url("/data"),
            HttpOptions::default()
                .with_proxy(proxy.url(""))
                .with_no_proxy(""),
        )
        .unwrap();
        assert_eq!(read_to_end(&mut io), DATA);

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0], format!("http://{}/data", origin.addr));
        assert_eq!(proxy.connections(), 1);
        assert_eq!(origin.connections(), 1);
    }

    #[test]
    fn proxy_tunnels_https_with_connect() {
        const DATA: &[u8] = b"tls through the tunnel";
        let cert = test_certificate(&["localhost"]);
        let origin = TlsTestServer::start(tls_server_config(&cert), |request, stream| {
            serve_range(request, stream, DATA)
        });
        let seen = Arc::new(Mutex::new(Vec::new()));
        let proxy_seen = Arc::clone(&seen);
        let proxy = TestServer::start(move |request, client| {
            proxy_seen
                .lock()
                .unwrap()
                .push(format!("{} {}", request.method, request.path));
            assert_eq!(request.method, "CONNECT");
            let mut upstream = TcpStream::connect(request.path.as_str()).unwrap();
            client
                .write_all(b"HTTP/1.1 200 Connection established\r\n\r\n")
                .unwrap();
            let mut client_reader = client.try_clone().unwrap();
            let mut upstream_writer = upstream.try_clone().unwrap();
            let pump = thread::spawn(move || {
                let _ = std::io::copy(&mut client_reader, &mut upstream_writer);
            });
            let _ = std::io::copy(&mut upstream, client);
            let _ = client.shutdown(std::net::Shutdown::Both);
            let _ = pump.join();
        });

        // A CA file instead of `insecure` proves TLS verification runs end to
        // end inside the tunnel.
        let ca = TempCaFile::new("proxy-tunnel", &cert.pem);
        let mut io = HttpIo::open_with_options(
            &origin.url("/secret"),
            HttpOptions::default()
                .with_ca_file(ca.path())
                .with_proxy(proxy.url(""))
                .with_no_proxy(""),
        )
        .unwrap();
        assert_eq!(read_to_end(&mut io), DATA);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0], format!("CONNECT localhost:{}", origin.addr.port()));
    }

    #[test]
    fn proxy_connect_rejection_is_reported() {
        let proxy = TestServer::start(|_request, stream| {
            stream
                .write_all(b"HTTP/1.1 407 Proxy Authentication Required\r\n\r\n")
                .unwrap();
        });
        let err = HttpIo::open_with_options(
            "https://origin.test/x",
            HttpOptions::insecure().with_proxy(proxy.url("")),
        )
        .unwrap_err();
        assert!(err.to_string().contains("407"), "{err}");
    }

    #[test]
    fn no_proxy_bypasses_the_proxy() {
        const DATA: &[u8] = b"direct, not proxied";
        let origin = TestServer::start(|request, stream| serve_range(request, stream, DATA));
        // Any connection here would make the request fail: the handler
        // answers nothing.
        let proxy = TestServer::start(|_request, _stream| {});
        let options = HttpOptions::default()
            .with_proxy(proxy.url(""))
            .with_no_proxy("127.0.0.1");
        let mut io = HttpIo::open_with_options(&origin.url("/direct"), options).unwrap();
        assert_eq!(read_to_end(&mut io), DATA);
        assert_eq!(proxy.connections(), 0);
    }

    #[test]
    fn url_query_selects_proxy_and_strips_parameter() {
        const DATA: &[u8] = b"query proxy";
        let origin_paths = Arc::new(Mutex::new(Vec::new()));
        let origin_paths_thread = Arc::clone(&origin_paths);
        let origin = TestServer::start(move |request, stream| {
            origin_paths_thread
                .lock()
                .unwrap()
                .push(request.path.clone());
            serve_range(request, stream, DATA)
        });
        let proxy_seen = Arc::new(Mutex::new(Vec::new()));
        let proxy_seen_thread = Arc::clone(&proxy_seen);
        let proxy = TestServer::start(move |request, stream| {
            serve_forwarding_proxy(request, stream, &proxy_seen_thread)
        });

        // Percent-encoded proxy URL proves query values are decoded.
        let encoded_proxy = proxy.url("").replace(':', "%3A");
        let url = origin.url(&format!("/data?x=1&http_proxy={encoded_proxy}"));
        let mut io =
            HttpIo::open_with_options(&url, HttpOptions::default().with_no_proxy("")).unwrap();
        assert_eq!(read_to_end(&mut io), DATA);

        let origin_paths = origin_paths.lock().unwrap();
        assert_eq!(origin_paths.len(), 1);
        assert_eq!(origin_paths[0], "/data?x=1");
        assert_eq!(proxy_seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn proxy_query_parameter_is_parsed_and_removed() {
        let mut url =
            HttpUrl::parse("http://origin.test/a?x=1&http_proxy=http%3A%2F%2Fproxy.test%3A99&y=2")
                .unwrap();
        assert_eq!(
            take_http_proxy_query(&mut url).as_deref(),
            Some("http://proxy.test:99")
        );
        assert_eq!(url.path, "/a?x=1&y=2");

        let mut url =
            HttpUrl::parse("http://origin.test/a?http_proxy=http://proxy.test:99").unwrap();
        assert_eq!(
            take_http_proxy_query(&mut url).as_deref(),
            Some("http://proxy.test:99")
        );
        assert_eq!(url.path, "/a");

        let mut url = HttpUrl::parse("http://origin.test/a?x=1").unwrap();
        assert_eq!(take_http_proxy_query(&mut url), None);
        assert_eq!(url.path, "/a?x=1");
    }

    #[test]
    fn proxy_selection_uses_scheme_env_and_no_proxy() {
        let env = ProxyEnv {
            http_proxy: Some("http://proxy.test:8080".into()),
            https_proxy: Some("http://tls-proxy.test:8443".into()),
            no_proxy: Some("example.com, .internal".into()),
        };
        let http = HttpUrl::parse("http://origin.test/file").unwrap();
        let proxy = select_proxy(&http, None, None, &env).unwrap().unwrap();
        assert_eq!(
            proxy,
            ProxyTarget {
                host: "proxy.test".into(),
                port: 8080
            }
        );

        let https = HttpUrl::parse("https://origin.test/file").unwrap();
        assert_eq!(
            select_proxy(&https, None, None, &env)
                .unwrap()
                .unwrap()
                .port,
            8443
        );
        // https falls back to http_proxy like FFmpeg when https_proxy is unset.
        let fallback = ProxyEnv {
            https_proxy: None,
            ..env.clone()
        };
        assert_eq!(
            select_proxy(&https, None, None, &fallback)
                .unwrap()
                .unwrap()
                .port,
            8080
        );

        // no_proxy bypasses both the environment and an explicit proxy.
        let bypass = HttpUrl::parse("http://sub.example.com/file").unwrap();
        assert!(select_proxy(&bypass, None, None, &env).unwrap().is_none());
        assert!(
            select_proxy(&bypass, Some("http://proxy.test:1"), None, &env)
                .unwrap()
                .is_none()
        );
        // An explicit no_proxy overrides the environment list.
        assert!(
            select_proxy(&bypass, None, Some("other.test"), &env)
                .unwrap()
                .is_some()
        );

        // An explicit option wins over the environment.
        assert_eq!(
            select_proxy(&http, Some("http://explicit.test:9"), None, &env)
                .unwrap()
                .unwrap()
                .port,
            9
        );

        // Non-http proxy URLs are ignored (FFmpeg only accepts http://).
        let socks = ProxyEnv {
            http_proxy: Some("socks5://proxy.test:1080".into()),
            ..Default::default()
        };
        assert!(select_proxy(&http, None, None, &socks).unwrap().is_none());
    }

    #[test]
    fn no_proxy_patterns_match_domains() {
        assert!(host_matches_no_proxy(Some("*"), "anything.test"));
        assert!(host_matches_no_proxy(Some("example.com"), "example.com"));
        assert!(host_matches_no_proxy(
            Some("example.com"),
            "sub.example.com"
        ));
        assert!(host_matches_no_proxy(
            Some(".example.com"),
            "deep.sub.example.com"
        ));
        assert!(host_matches_no_proxy(Some("*.example.com"), "example.com"));
        assert!(host_matches_no_proxy(Some("a.test b.test"), "b.test"));
        assert!(host_matches_no_proxy(Some("127.0.0.1"), "127.0.0.1"));
        assert!(!host_matches_no_proxy(
            Some("example.com"),
            "notexample.com"
        ));
        assert!(!host_matches_no_proxy(Some("example.com"), "example.org"));
        assert!(!host_matches_no_proxy(None, "example.com"));
    }

    #[test]
    fn set_cookie_is_echoed_on_redirect() {
        let seen = Arc::new(std::sync::Mutex::new(None));
        let recorded = Arc::clone(&seen);
        let server = TestServer::start(move |req, stream| {
            if req.path == "/start" {
                write_response(
                    stream,
                    "302 Found",
                    &[
                        ("Location", "/protected".to_string()),
                        ("Set-Cookie", "session=abc123; Path=/".to_string()),
                        ("Content-Length", "0".to_string()),
                    ],
                    b"",
                );
            } else {
                *recorded.lock().unwrap() = req.header("Cookie").map(str::to_string);
                write_response(
                    stream,
                    "200 OK",
                    &[
                        ("Content-Length", "2".to_string()),
                        ("Connection", "close".to_string()),
                    ],
                    b"ok",
                );
            }
        });

        let mut io = HttpIo::open(&server.url("/start")).unwrap();
        assert_eq!(read_to_end(&mut io), b"ok");
        assert_eq!(
            seen.lock().unwrap().as_deref(),
            Some("session=abc123"),
            "the redirected request must echo the captured Set-Cookie"
        );
    }

    #[test]
    fn cookies_option_is_sent() {
        let seen = Arc::new(std::sync::Mutex::new(None));
        let recorded = Arc::clone(&seen);
        let server = TestServer::start(move |req, stream| {
            *recorded.lock().unwrap() = req.header("Cookie").map(str::to_string);
            write_response(
                stream,
                "200 OK",
                &[
                    ("Content-Length", "0".to_string()),
                    ("Connection", "close".to_string()),
                ],
                b"",
            );
        });

        let options = HttpOptions::default().with_cookies("a=1; b=2");
        let mut io = HttpIo::open_with_options(&server.url("/x"), options).unwrap();
        assert_eq!(read_to_end(&mut io), b"");
        assert_eq!(seen.lock().unwrap().as_deref(), Some("a=1; b=2"));
    }

    #[test]
    fn custom_headers_are_sent_and_override_defaults() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = Arc::clone(&seen);
        let server = TestServer::start(move |req, stream| {
            *recorded.lock().unwrap() = req.headers.clone();
            write_response(
                stream,
                "200 OK",
                &[
                    ("Content-Length", "0".to_string()),
                    ("Connection", "close".to_string()),
                ],
                b"",
            );
        });

        let options = HttpOptions::default()
            .with_headers("X-Test: one\r\nX-Other: two\r\nUser-Agent: custom-agent")
            .with_user_agent("ignored-agent");
        let mut io = HttpIo::open_with_options(&server.url("/headers"), options).unwrap();
        assert_eq!(read_to_end(&mut io), b"");

        let headers = seen.lock().unwrap();
        let values = |name: &str| -> Vec<String> {
            headers
                .iter()
                .filter(|(n, _)| n.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.clone())
                .collect()
        };
        assert_eq!(values("X-Test"), ["one"]);
        assert_eq!(values("X-Other"), ["two"]);
        // The custom User-Agent replaces the built-in one instead of
        // duplicating it, like FFmpeg's has_header() checks.
        assert_eq!(values("User-Agent"), ["custom-agent"]);
    }

    #[test]
    fn user_agent_option_overrides_default() {
        let seen = Arc::new(std::sync::Mutex::new(None));
        let recorded = Arc::clone(&seen);
        let server = TestServer::start(move |req, stream| {
            *recorded.lock().unwrap() = req.header("User-Agent").map(str::to_string);
            write_response(
                stream,
                "200 OK",
                &[
                    ("Content-Length", "0".to_string()),
                    ("Connection", "close".to_string()),
                ],
                b"",
            );
        });

        let options = HttpOptions::default().with_user_agent("oxmpeg-test/1.0");
        let mut io = HttpIo::open_with_options(&server.url("/ua"), options).unwrap();
        assert_eq!(read_to_end(&mut io), b"");
        assert_eq!(seen.lock().unwrap().as_deref(), Some("oxmpeg-test/1.0"));
    }

    #[test]
    fn rejects_header_injection() {
        let server = TestServer::start(|_req, stream| {
            write_response(
                stream,
                "200 OK",
                &[("Content-Length", "0".to_string())],
                b"",
            );
        });
        let url = server.url("/x");
        let cases = [
            HttpOptions::default().with_cookies("a=b\r\nX-Evil: 1"),
            HttpOptions::default().with_cookies("a=b\rc"),
            HttpOptions::default().with_cookies("a=b\nc"),
            HttpOptions::default().with_headers("X-Test: a\rb"),
            HttpOptions::default().with_headers("X-Test: a\r\nNo Colon"),
            HttpOptions::default().with_headers(": empty-name"),
            HttpOptions::default().with_user_agent("ua\r\nX-Evil: 1"),
            HttpOptions::default().with_user_agent("ua\nX-Evil: 1"),
        ];
        for options in cases {
            let err = HttpIo::open_with_options(&url, options).unwrap_err();
            assert_eq!(err, Error::InvalidArgument);
        }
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

    /// Reply `body` to one HTTPS request.
    fn serve_secret(
        stream: &mut rustls::StreamOwned<rustls::ServerConnection, TcpStream>,
        body: &[u8],
    ) {
        write_response(
            stream,
            "200 OK",
            &[
                ("Content-Length", body.len().to_string()),
                ("Connection", "close".to_string()),
            ],
            body,
        );
    }

    /// A self-signed certificate is rejected without an explicit opt-out:
    /// verification is the default, not an option.
    #[test]
    fn https_rejects_untrusted_certificate_by_default() {
        let cert = test_certificate(&["localhost"]);
        let server = TlsTestServer::start(tls_server_config(&cert), |_req, stream| {
            serve_secret(stream, b"secret");
        });

        let err = HttpIo::open(&server.url("/x")).unwrap_err();
        assert!(
            err.to_string().contains("TLS handshake"),
            "expected a certificate failure, got: {err}"
        );
    }

    /// The explicit `tls_verify=0` equivalent accepts the same certificate.
    #[test]
    fn https_insecure_option_accepts_self_signed_certificate() {
        let cert = test_certificate(&["localhost"]);
        let server = TlsTestServer::start(tls_server_config(&cert), |_req, stream| {
            serve_secret(stream, b"secret");
        });

        let mut io = HttpIo::open_with_options(&server.url("/x"), HttpOptions::insecure()).unwrap();
        assert_eq!(read_to_end(&mut io), b"secret");
    }

    /// `ca_file` replaces the system store, so the same self-signed
    /// certificate is trusted when it is supplied explicitly.
    #[test]
    fn https_ca_file_trusts_self_signed_certificate() {
        let cert = test_certificate(&["localhost"]);
        let ca = TempCaFile::new("trusted", &cert.pem);
        let server = TlsTestServer::start(tls_server_config(&cert), |_req, stream| {
            serve_secret(stream, b"secret");
        });

        let options = HttpOptions::default().with_ca_file(ca.path());
        let mut io = HttpIo::open_with_options(&server.url("/x"), options).unwrap();
        assert_eq!(read_to_end(&mut io), b"secret");
    }

    /// Trusting the CA does not skip the hostname check: a certificate for
    /// another name is still rejected.
    #[test]
    fn https_ca_file_still_enforces_hostname() {
        let cert = test_certificate(&["wrong.example"]);
        let ca = TempCaFile::new("mismatch", &cert.pem);
        let server = TlsTestServer::start(tls_server_config(&cert), |_req, stream| {
            serve_secret(stream, b"secret");
        });

        let options = HttpOptions::default().with_ca_file(ca.path());
        let err = HttpIo::open_with_options(&server.url("/x"), options).unwrap_err();
        assert!(
            err.to_string().contains("TLS handshake"),
            "expected a hostname failure, got: {err}"
        );
    }

    /// An HTTPS response cannot redirect down to plain HTTP.
    #[test]
    fn https_redirect_to_http_is_refused() {
        let cert = test_certificate(&["localhost"]);
        let server = TlsTestServer::start(tls_server_config(&cert), |_req, stream| {
            write_response(
                stream,
                "302 Found",
                &[
                    ("Location", "http://127.0.0.1:1/target".to_string()),
                    ("Content-Length", "0".to_string()),
                ],
                b"",
            );
        });

        let err =
            HttpIo::open_with_options(&server.url("/x"), HttpOptions::insecure()).unwrap_err();
        assert!(
            matches!(&err, Error::Other(message) if message.contains("redirect from https:// to http://")),
            "unexpected error: {err:?}"
        );
    }

    /// SNI carries the DNS host name so virtual hosts can pick a certificate.
    #[test]
    fn https_sends_sni_for_dns_names() {
        let cert = test_certificate(&["localhost"]);
        let signing_key =
            rustls::crypto::ring::sign::any_supported_type(&cert.key.clone_key()).unwrap();
        let certified = Arc::new(rustls::sign::CertifiedKey::new(
            vec![cert.cert.clone()],
            signing_key,
        ));
        let seen = Arc::new(std::sync::Mutex::new(None));
        let resolver = Arc::new(RecordingResolver {
            key: certified,
            seen: Arc::clone(&seen),
        });
        let config = rustls::ServerConfig::builder_with_provider(crypto_provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_cert_resolver(resolver);

        let server = TlsTestServer::start(Arc::new(config), |_req, stream| {
            serve_secret(stream, b"secret");
        });
        let mut io = HttpIo::open_with_options(&server.url("/x"), HttpOptions::insecure()).unwrap();
        assert_eq!(read_to_end(&mut io), b"secret");
        assert_eq!(seen.lock().unwrap().as_deref(), Some("localhost"));
    }

    /// Resolver that serves one key and records the SNI name of each
    /// ClientHello.
    #[derive(Debug)]
    struct RecordingResolver {
        key: Arc<rustls::sign::CertifiedKey>,
        seen: Arc<std::sync::Mutex<Option<String>>>,
    }

    impl rustls::server::ResolvesServerCert for RecordingResolver {
        fn resolve(
            &self,
            hello: rustls::server::ClientHello<'_>,
        ) -> Option<Arc<rustls::sign::CertifiedKey>> {
            *self.seen.lock().unwrap() = hello.server_name().map(str::to_string);
            Some(Arc::clone(&self.key))
        }
    }
}
