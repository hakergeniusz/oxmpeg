//! TCP protocol, equivalent to FFmpeg's `tcp` protocol
//! (libavformat/tcp.c).
//!
//! `tcp://host:port` connects to a server; `tcp://host:port?listen=1`
//! binds locally and waits for a single client, full duplex in both
//! directions. Query options mirror FFmpeg's `ff_parse_opts_from_query_string`:
//! `listen`, `timeout` (socket read/write and connect timeout in
//! microseconds), `listen_timeout` (accept timeout in milliseconds) and
//! `tcp_nodelay`.
//!
//! Like FFmpeg (`h->is_streamed = 1`), the stream is not seekable and has no
//! known size. Blocking transfers wake up every [`POLL_INTERVAL`] to observe
//! [`Interrupt`], so a cancelled read returns [`Error::Interrupted`] promptly.
//! The interrupt handle is installed after [`Protocol::open`] returns, so
//! connecting and accepting are bounded by the timeout options instead,
//! mirroring FFmpeg's `open_timeout` and `listen_timeout`.

use std::io::{Read, SeekFrom, Write};
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::time::Duration;

use oxmpeg_core::error::{Error, Result};

use crate::clock::Deadline;
use crate::io::{Interrupt, IoContext};
use crate::protocol::{Protocol, ProtocolFlags};

/// Default timeout for connecting, matching FFmpeg's 5 s `open_timeout`.
const DEFAULT_OPEN_TIMEOUT: Duration = Duration::from_secs(5);
/// How long a blocked transfer waits before checking [`Interrupt`] and the
/// read/write deadline again.
const POLL_INTERVAL: Duration = Duration::from_millis(200);
/// How often a blocked accept checks for a pending client or a timeout.
const ACCEPT_INTERVAL: Duration = Duration::from_millis(10);

/// Parsed `tcp://host:port` URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TcpUrl {
    /// Host name or address; empty means the wildcard address when listening
    /// and loopback when connecting, like `getaddrinfo(NULL, ...)` in FFmpeg.
    pub host: String,
    pub port: u16,
}

/// Options accepted in the query string of a TCP URL.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TcpOptions {
    /// `listen=1`: bind locally and accept one client instead of connecting.
    pub listen: bool,
    /// `timeout`: read/write timeout (and connect timeout) in microseconds.
    pub rw_timeout: Option<Duration>,
    /// `listen_timeout`: how long to wait for a client in listen mode, in
    /// milliseconds. `None` waits forever, like FFmpeg's default of -1.
    pub listen_timeout: Option<Duration>,
    /// `tcp_nodelay`: disable Nagle's algorithm.
    pub tcp_nodelay: bool,
}

/// Parse a `tcp://` URL into its address and query options.
pub fn parse_tcp_url(url: &str) -> Result<(TcpUrl, TcpOptions)> {
    let rest = url.strip_prefix("tcp://").ok_or(Error::ProtocolNotFound)?;
    let (authority, query) = match rest.split_once('?') {
        Some((authority, query)) => (authority, query),
        None => (rest, ""),
    };
    // FFmpeg's av_url_split stops the authority at the path and drops
    // userinfo; the path itself is unused by the tcp protocol.
    let authority = authority.split('/').next().unwrap_or("");
    let authority = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    let (host, port) = split_host_port(authority)?;
    Ok((TcpUrl { host, port }, parse_options(query)?))
}

/// Split `host:port` (with `[v6]:port` brackets) and validate the port.
fn split_host_port(authority: &str) -> Result<(String, u16)> {
    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let end = bracketed.find(']').ok_or(Error::InvalidArgument)?;
        let port = bracketed[end + 1..]
            .strip_prefix(':')
            .ok_or(Error::InvalidArgument)?;
        (&bracketed[..end], port)
    } else {
        authority.rsplit_once(':').ok_or(Error::InvalidArgument)?
    };
    let port: u16 = port.parse().map_err(|_| Error::InvalidArgument)?;
    // FFmpeg reports "Port missing in uri" for port <= 0.
    if port == 0 {
        return Err(Error::InvalidArgument);
    }
    Ok((host.to_string(), port))
}

/// Parse `key=value&...` options. Unknown or unsupported names are rejected
/// rather than silently ignored, like `ff_parse_opts_from_query_string`.
fn parse_options(query: &str) -> Result<TcpOptions> {
    let mut options = TcpOptions::default();
    for pair in query.split('&').filter(|pair| !pair.is_empty()) {
        let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
        match name {
            "listen" => {
                options.listen = match value.parse::<i64>().map_err(|_| Error::InvalidArgument)? {
                    0 => false,
                    1 => true,
                    2 => {
                        return Err(Error::Other(
                            "tcp listen=2 (multi-client) is not supported".into(),
                        ));
                    }
                    _ => return Err(Error::InvalidArgument),
                };
            }
            "timeout" => options.rw_timeout = parse_timeout(value, 1)?,
            "listen_timeout" => options.listen_timeout = parse_timeout(value, 1_000)?,
            "tcp_nodelay" => {
                options.tcp_nodelay =
                    value.parse::<i64>().map_err(|_| Error::InvalidArgument)? != 0;
            }
            other => {
                return Err(Error::Other(format!(
                    "tcp option '{other}' is not supported"
                )));
            }
        }
    }
    Ok(options)
}

/// Parse a timeout value in `unit` microseconds: -1 (FFmpeg's default) means
/// no timeout, smaller values are invalid.
///
/// FFmpeg declares both `timeout` and `listen_timeout` as `AV_OPT_TYPE_INT`,
/// so values above `INT_MAX` are rejected exactly like `av_opt_set_int`.
fn parse_timeout(value: &str, unit: u32) -> Result<Option<Duration>> {
    let amount: i64 = value.parse().map_err(|_| Error::InvalidArgument)?;
    match amount {
        -1 => Ok(None),
        amount if (0..=i64::from(i32::MAX)).contains(&amount) => {
            // Capped at INT_MAX above, so the product fits easily; checked
            // anyway so the conversion can never wrap.
            let micros = (amount as u64)
                .checked_mul(u64::from(unit))
                .ok_or(Error::InvalidArgument)?;
            Ok(Some(Duration::from_micros(micros)))
        }
        _ => Err(Error::InvalidArgument),
    }
}

/// TCP I/O context (FFmpeg's `TCPContext`).
#[derive(Debug)]
pub struct TcpIo {
    stream: TcpStream,
    /// Bytes transferred so far; a TCP stream has no meaningful position.
    pos: u64,
    interrupt: Option<Interrupt>,
    /// Socket read/write timeout from `?timeout=`.
    rw_timeout: Option<Duration>,
}

impl TcpIo {
    /// Open `url`: connect, or listen and accept when `listen=1`.
    pub fn open(url: &str) -> Result<Self> {
        let (url, options) = parse_tcp_url(url)?;
        let stream = if options.listen {
            listen(&url.host, url.port, &options)?
        } else {
            connect(&url.host, url.port, &options)?
        };
        if options.tcp_nodelay {
            stream.set_nodelay(true)?;
        }
        // Wake up at least every POLL_INTERVAL so Interrupt is observed, and
        // no later than the configured timeout so its deadline is honored.
        let poll_timeout = options
            .rw_timeout
            .unwrap_or(POLL_INTERVAL)
            .clamp(Duration::from_millis(1), POLL_INTERVAL);
        stream.set_read_timeout(Some(poll_timeout))?;
        stream.set_write_timeout(Some(poll_timeout))?;
        Ok(Self {
            stream,
            pos: 0,
            interrupt: None,
            rw_timeout: options.rw_timeout,
        })
    }

    /// Return [`Error::Interrupted`] when the caller cancelled the transfer.
    fn check_interrupted(&self) -> Result<()> {
        match &self.interrupt {
            Some(interrupt) if interrupt.is_cancelled() => Err(Error::Interrupted),
            _ => Ok(()),
        }
    }

    /// Deadline for one read/write operation, from `?timeout=`.
    fn deadline(&self) -> Deadline {
        self.rw_timeout.map_or(Deadline::NEVER, Deadline::after)
    }
}

/// Errors that only mean "poll again": socket timeouts while waiting.
fn is_poll_timeout(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
    )
}

impl IoContext for TcpIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let deadline = self.deadline();
        loop {
            self.check_interrupted()?;
            match self.stream.read(buf) {
                Ok(n) => {
                    self.pos += n as u64;
                    return Ok(n);
                }
                Err(error) if is_poll_timeout(&error) => {
                    if deadline.expired() {
                        return Err(Error::Io(std::io::ErrorKind::TimedOut));
                    }
                }
                // A signal interrupted the syscall; retry like recv(2) callers.
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error.into()),
            }
        }
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let deadline = self.deadline();
        loop {
            self.check_interrupted()?;
            match self.stream.write(buf) {
                Ok(n) => {
                    self.pos += n as u64;
                    return Ok(n);
                }
                Err(error) if is_poll_timeout(&error) => {
                    if deadline.expired() {
                        return Err(Error::Io(std::io::ErrorKind::TimedOut));
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error.into()),
            }
        }
    }

    fn seek(&mut self, _pos: SeekFrom) -> Result<u64> {
        // FFmpeg's tcp protocol has no url_seek; avio_seek only moves inside
        // the AVIOContext buffer, which BufferedIo handles itself.
        Err(Error::Other("tcp is not seekable".into()))
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos)
    }

    fn size(&mut self) -> Result<u64> {
        // Unknown: avio_size() fails on a non-seekable protocol.
        Ok(0)
    }

    fn is_seekable(&self) -> bool {
        false
    }

    fn set_interrupt(&mut self, interrupt: Interrupt) {
        self.interrupt = Some(interrupt);
    }
}

/// Resolve and connect, trying every address in turn like FFmpeg's
/// `ff_connect_parallel`.
fn connect(host: &str, port: u16, options: &TcpOptions) -> Result<TcpStream> {
    let addrs = resolve(host, port, false)?;
    // FFmpeg's `timeout` option overrides the 5 s open timeout too.
    let timeout = options
        .rw_timeout
        .unwrap_or(DEFAULT_OPEN_TIMEOUT)
        .max(Duration::from_millis(1));
    let mut last_error = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => return Ok(stream),
            Err(error) => last_error = Some(error),
        }
    }
    Err(last_error
        .unwrap_or_else(|| std::io::Error::from(std::io::ErrorKind::AddrNotAvailable))
        .into())
}

/// Bind and accept one client. The listener is non-blocking so the accept
/// loop can honor `listen_timeout`.
fn listen(host: &str, port: u16, options: &TcpOptions) -> Result<TcpStream> {
    let addrs = resolve(host, port, true)?;
    let mut listener = None;
    let mut last_error = None;
    for addr in addrs {
        match TcpListener::bind(addr) {
            Ok(bound) => {
                listener = Some(bound);
                break;
            }
            Err(error) => last_error = Some(error),
        }
    }
    let listener = listener.ok_or_else(|| {
        Error::from(
            last_error.unwrap_or_else(|| std::io::Error::from(std::io::ErrorKind::AddrInUse)),
        )
    })?;
    listener.set_nonblocking(true)?;
    let deadline = options
        .listen_timeout
        .map_or(Deadline::NEVER, Deadline::after);
    loop {
        match listener.accept() {
            Ok((stream, _peer)) => {
                stream.set_nonblocking(false)?;
                return Ok(stream);
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                if deadline.expired() {
                    return Err(Error::Io(std::io::ErrorKind::TimedOut));
                }
                std::thread::sleep(ACCEPT_INTERVAL);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error.into()),
        }
    }
}

/// Resolve `host:port`; an empty host means loopback for connecting and the
/// wildcard address for listening, matching `getaddrinfo(NULL, ...)` with and
/// without `AI_PASSIVE`.
fn resolve(host: &str, port: u16, passive: bool) -> Result<Vec<SocketAddr>> {
    if host.is_empty() {
        return Ok(if passive {
            vec![
                SocketAddr::new(Ipv4Addr::UNSPECIFIED.into(), port),
                SocketAddr::new(Ipv6Addr::UNSPECIFIED.into(), port),
            ]
        } else {
            vec![
                SocketAddr::new(Ipv4Addr::LOCALHOST.into(), port),
                SocketAddr::new(Ipv6Addr::LOCALHOST.into(), port),
            ]
        });
    }
    Ok((host, port).to_socket_addrs()?.collect())
}

/// Protocol handler for `tcp://` URLs.
pub struct TcpProtocol;

impl Protocol for TcpProtocol {
    fn name(&self) -> &'static str {
        "tcp"
    }

    fn open(&self, url: &str, _flags: ProtocolFlags) -> Result<Box<dyn IoContext>> {
        Ok(Box::new(TcpIo::open(url)?))
    }
}

inventory::submit!(&TcpProtocol as &dyn Protocol);

#[cfg(test)]
mod tests {
    use std::net::Shutdown;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Instant;

    use super::*;
    use crate::protocol::open_url;

    /// Bind an ephemeral loopback port.
    fn bound_listener() -> TcpListener {
        TcpListener::bind("127.0.0.1:0").unwrap()
    }

    /// An ephemeral port that is free right now.
    fn free_port() -> u16 {
        bound_listener().local_addr().unwrap().port()
    }

    #[test]
    fn parses_tcp_urls() {
        let (url, options) = parse_tcp_url("tcp://127.0.0.1:8080").unwrap();
        assert_eq!(url.host, "127.0.0.1");
        assert_eq!(url.port, 8080);
        assert_eq!(options, TcpOptions::default());

        let (url, options) =
            parse_tcp_url("tcp://[::1]:9000/path?listen=1&timeout=1500000&tcp_nodelay=1").unwrap();
        assert_eq!(url.host, "::1");
        assert_eq!(url.port, 9000);
        assert!(options.listen);
        assert_eq!(options.rw_timeout, Some(Duration::from_millis(1500)));
        assert!(options.tcp_nodelay);

        let (url, _) = parse_tcp_url("tcp://example.com:1234").unwrap();
        assert_eq!(url.host, "example.com");
    }

    #[test]
    fn rejects_bad_tcp_urls() {
        for url in [
            "tcp://127.0.0.1",
            "tcp://127.0.0.1:0",
            "tcp://127.0.0.1:70000",
            "tcp://127.0.0.1:port",
            "tcp://[::1:80",
            "udp://127.0.0.1:80",
        ] {
            assert!(parse_tcp_url(url).is_err(), "{url} should be rejected");
        }
        assert_eq!(
            parse_tcp_url("tcp://127.0.0.1:80?listen=2").unwrap_err(),
            Error::Other("tcp listen=2 (multi-client) is not supported".into())
        );
        assert!(parse_tcp_url("tcp://127.0.0.1:80?local_port=9").is_err());
    }

    #[test]
    fn parses_timeouts_like_ffmpeg_options() {
        assert_eq!(parse_timeout("-1", 1).unwrap(), None);
        assert_eq!(parse_timeout("0", 1).unwrap(), Some(Duration::ZERO));
        assert_eq!(
            parse_timeout("1500000", 1).unwrap(),
            Some(Duration::from_millis(1500))
        );
        // listen_timeout is in milliseconds, timeout in microseconds.
        assert_eq!(
            parse_timeout("50", 1_000).unwrap(),
            Some(Duration::from_millis(50))
        );

        // AV_OPT_TYPE_INT caps both options at INT_MAX.
        let max = i64::from(i32::MAX);
        assert_eq!(
            parse_timeout(&max.to_string(), 1).unwrap(),
            Some(Duration::from_micros(max as u64))
        );
        assert_eq!(
            parse_timeout(&max.to_string(), 1_000).unwrap(),
            Some(Duration::from_micros(max as u64 * 1_000))
        );

        // Out of range, negative, or unparsable values are rejected, never
        // wrapped: i64::MAX * 1000 used to overflow the microsecond product.
        for bad in ["-2", "2147483648", "9223372036854775807", "abc", ""] {
            assert_eq!(
                parse_timeout(bad, 1_000).unwrap_err(),
                Error::InvalidArgument,
                "{bad} should be rejected"
            );
        }
    }

    #[test]
    fn reads_served_bytes_to_eof() {
        let listener = bound_listener();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.write_all(b"hello over tcp").unwrap();
            stream.shutdown(Shutdown::Write).unwrap();
        });

        let mut io = open_url(&format!("tcp://{addr}"), ProtocolFlags::READ).unwrap();
        assert!(!io.is_seekable());
        assert_eq!(io.size().unwrap(), 0);

        let mut received = Vec::new();
        let mut buf = [0u8; 5];
        loop {
            let n = io.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            received.extend_from_slice(&buf[..n]);
        }
        assert_eq!(received, b"hello over tcp");
        assert_eq!(io.tell().unwrap(), 14);
        assert!(io.seek(SeekFrom::Start(0)).is_err());
        server.join().unwrap();
    }

    #[test]
    fn writes_to_a_connected_server() {
        let listener = bound_listener();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut received = Vec::new();
            let mut buf = [0u8; 16];
            loop {
                match stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => received.extend_from_slice(&buf[..n]),
                    Err(error) => panic!("server read failed: {error}"),
                }
            }
            received
        });

        let mut io = open_url(&format!("tcp://{addr}"), ProtocolFlags::WRITE).unwrap();
        io.write(b"ping from oxmpeg").unwrap();
        drop(io);
        assert_eq!(server.join().unwrap(), b"ping from oxmpeg");
    }

    #[test]
    fn blocked_read_is_interrupted_promptly() {
        let listener = bound_listener();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            // Hold the connection open without sending anything.
            thread::sleep(Duration::from_secs(3));
            drop(stream);
        });

        let mut io = open_url(&format!("tcp://{addr}"), ProtocolFlags::READ).unwrap();
        let interrupt = Interrupt::new();
        io.set_interrupt(interrupt.clone());
        let canceller = interrupt.clone();
        let cancel = thread::spawn(move || {
            thread::sleep(Duration::from_millis(100));
            canceller.cancel();
        });

        let start = Instant::now();
        let error = io.read(&mut [0u8; 8]).unwrap_err();
        let elapsed = start.elapsed();
        assert_eq!(error, Error::Interrupted);
        assert!(
            elapsed < Duration::from_secs(2),
            "read took {elapsed:?}, expected prompt cancellation"
        );
        cancel.join().unwrap();
        server.join().unwrap();
    }

    #[test]
    fn read_timeout_expires() {
        let listener = bound_listener();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            thread::sleep(Duration::from_secs(3));
            drop(stream);
        });

        let mut io =
            open_url(&format!("tcp://{addr}?timeout=100000"), ProtocolFlags::READ).unwrap();
        let start = Instant::now();
        let error = io.read(&mut [0u8; 8]).unwrap_err();
        assert_eq!(error, Error::Io(std::io::ErrorKind::TimedOut));
        assert!(start.elapsed() < Duration::from_secs(2));
        server.join().unwrap();
    }

    #[test]
    fn listen_accepts_a_client() {
        let port = free_port();
        let url = format!("tcp://127.0.0.1:{port}?listen=1");
        let (tx, rx) = mpsc::channel();
        let accept = thread::spawn(move || {
            tx.send(open_url(&url, ProtocolFlags::READ)).unwrap();
        });

        // The accept thread binds inside open(), so retry until it listens.
        let mut client = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            match TcpStream::connect(("127.0.0.1", port)) {
                Ok(stream) => {
                    client = Some(stream);
                    break;
                }
                Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(error) => panic!("connect failed: {error}"),
            }
        }
        let mut client = client.expect("listener did not come up");
        let mut io = rx.recv_timeout(Duration::from_secs(10)).unwrap().unwrap();

        client.write_all(b"from client").unwrap();
        let mut buf = [0u8; 11];
        let mut filled = 0;
        while filled < buf.len() {
            filled += io.read(&mut buf[filled..]).unwrap();
        }
        assert_eq!(&buf, b"from client");

        io.write(b"from server").unwrap();
        let mut reply = [0u8; 11];
        client.read_exact(&mut reply).unwrap();
        assert_eq!(&reply, b"from server");

        accept.join().unwrap();
    }

    #[test]
    fn listen_timeout_expires() {
        let port = free_port();
        let start = Instant::now();
        let error = TcpIo::open(&format!(
            "tcp://127.0.0.1:{port}?listen=1&listen_timeout=50"
        ))
        .unwrap_err();
        assert_eq!(error, Error::Io(std::io::ErrorKind::TimedOut));
        assert!(start.elapsed() < Duration::from_secs(2));
    }
}
