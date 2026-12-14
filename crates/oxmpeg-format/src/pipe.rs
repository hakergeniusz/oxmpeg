//! Pipe / stdio protocol, equivalent to FFmpeg's `pipe` protocol
//! (libavformat/file.c: `pipe_open`).
//!
//! `pipe:` uses stdin (fd 0) for reading and stdout (fd 1) for writing;
//! `pipe:N` selects descriptor N. A bare `-` is normalized to `pipe:` by
//! [`open_url`](crate::protocol::open_url), like fftools does before opening a
//! file (`fftools/ffmpeg_opt.c` maps `-` to `pipe:`).
//!
//! Only descriptors 0 (stdin, readable), 1 (stdout, writable) and 2 (stderr,
//! writable) are reachable from safe Rust; any other descriptor is rejected.

use std::io::{Read, SeekFrom, Write};

use oxmpeg_core::error::{Error, Result};

use crate::io::{Interrupt, IoContext};
use crate::protocol::{Protocol, ProtocolFlags};

/// Standard input descriptor.
pub const STDIN_FD: u32 = 0;
/// Standard output descriptor.
pub const STDOUT_FD: u32 = 1;
/// Standard error descriptor.
pub const STDERR_FD: u32 = 2;

/// Parse a `pipe:` URL into the descriptor to use.
///
/// Mirrors FFmpeg's `pipe_open()`: an empty descriptor part means stdout for
/// write access and stdin for read access; otherwise the number after
/// `pipe:` names the descriptor.
pub fn parse_pipe_fd(url: &str, flags: ProtocolFlags) -> Result<u32> {
    let rest = url.strip_prefix("pipe:").ok_or(Error::ProtocolNotFound)?;
    if rest.is_empty() {
        return Ok(if flags.write { STDOUT_FD } else { STDIN_FD });
    }
    let fd: u32 = rest.parse().map_err(|_| Error::InvalidArgument)?;
    match fd {
        STDIN_FD | STDOUT_FD | STDERR_FD => Ok(fd),
        _ => Err(Error::Other(format!(
            "pipe:{fd}: only file descriptors 0, 1 and 2 can be accessed from safe Rust"
        ))),
    }
}

/// I/O context over a standard stream (FFmpeg's pipe protocol).
///
/// The stream is non-seekable and has no size; [`IoContext::tell`] reports the
/// number of bytes transferred so far, which is all a pipe can know.
pub struct PipeIo {
    fd: u32,
    /// Bytes transferred so far.
    pos: u64,
    interrupt: Option<Interrupt>,
}

impl PipeIo {
    /// Create a pipe context for descriptor `fd` (0, 1 or 2).
    pub fn new(fd: u32) -> Self {
        Self {
            fd,
            pos: 0,
            interrupt: None,
        }
    }

    /// The descriptor backing this context.
    pub fn fd(&self) -> u32 {
        self.fd
    }

    fn check_interrupted(&self) -> Result<()> {
        match &self.interrupt {
            Some(interrupt) if interrupt.is_cancelled() => Err(Error::Interrupted),
            _ => Ok(()),
        }
    }
}

impl IoContext for PipeIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        self.check_interrupted()?;
        match self.fd {
            STDIN_FD => {
                let n = std::io::stdin().lock().read(buf)?;
                self.pos += n as u64;
                Ok(n)
            }
            fd => Err(Error::Other(format!("pipe:{fd} is not readable"))),
        }
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        self.check_interrupted()?;
        match self.fd {
            STDOUT_FD => {
                let mut out = std::io::stdout().lock();
                let n = out.write(buf)?;
                out.flush()?;
                self.pos += n as u64;
                Ok(n)
            }
            STDERR_FD => {
                let mut err = std::io::stderr().lock();
                let n = err.write(buf)?;
                err.flush()?;
                self.pos += n as u64;
                Ok(n)
            }
            fd => Err(Error::Other(format!("pipe:{fd} is not writable"))),
        }
    }

    fn seek(&mut self, _pos: SeekFrom) -> Result<u64> {
        // FFmpeg's pipe protocol exposes no seek function at all. avio_seek()
        // still supports buffered and forward seeks, which BufferedIo does.
        Err(Error::Other("pipe is not seekable".into()))
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos)
    }

    fn size(&mut self) -> Result<u64> {
        // A pipe has no size; 0 mirrors fstat(2) on a FIFO.
        Ok(0)
    }

    fn is_seekable(&self) -> bool {
        false
    }

    fn set_interrupt(&mut self, interrupt: Interrupt) {
        self.interrupt = Some(interrupt);
    }
}

/// Protocol handler for `pipe:` URLs.
pub struct PipeProtocol;

impl Protocol for PipeProtocol {
    fn name(&self) -> &'static str {
        "pipe"
    }

    fn open(&self, url: &str, flags: ProtocolFlags) -> Result<Box<dyn IoContext>> {
        Ok(Box::new(PipeIo::new(parse_pipe_fd(url, flags)?)))
    }
}

inventory::submit!(&PipeProtocol as &dyn Protocol);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_pipe_picks_descriptor_from_access_flags() {
        assert_eq!(parse_pipe_fd("pipe:", ProtocolFlags::READ).unwrap(), 0);
        assert_eq!(parse_pipe_fd("pipe:", ProtocolFlags::WRITE).unwrap(), 1);
        assert_eq!(
            parse_pipe_fd("pipe:", ProtocolFlags::READ_WRITE).unwrap(),
            1
        );
    }

    #[test]
    fn explicit_descriptors_are_parsed() {
        assert_eq!(parse_pipe_fd("pipe:0", ProtocolFlags::READ).unwrap(), 0);
        assert_eq!(parse_pipe_fd("pipe:1", ProtocolFlags::WRITE).unwrap(), 1);
        assert_eq!(parse_pipe_fd("pipe:2", ProtocolFlags::WRITE).unwrap(), 2);
    }

    #[test]
    fn invalid_descriptors_are_rejected() {
        assert_eq!(
            parse_pipe_fd("pipe:abc", ProtocolFlags::READ).unwrap_err(),
            Error::InvalidArgument
        );
        assert_eq!(
            parse_pipe_fd("pipe:10ab", ProtocolFlags::READ).unwrap_err(),
            Error::InvalidArgument
        );
        assert!(matches!(
            parse_pipe_fd("pipe:7", ProtocolFlags::READ),
            Err(Error::Other(_))
        ));
        assert_eq!(
            parse_pipe_fd("file.wav", ProtocolFlags::READ).unwrap_err(),
            Error::ProtocolNotFound
        );
    }

    #[test]
    fn pipe_is_non_seekable_with_unknown_size() {
        let mut io = PipeIo::new(STDIN_FD);
        assert!(!io.is_seekable());
        assert_eq!(io.size().unwrap(), 0);
        assert_eq!(io.tell().unwrap(), 0);
        assert!(io.seek(SeekFrom::Start(0)).is_err());
    }

    #[test]
    fn read_direction_is_enforced_by_descriptor() {
        let mut out = PipeIo::new(STDOUT_FD);
        let mut buf = [0u8; 1];
        assert!(matches!(out.read(&mut buf), Err(Error::Other(_))));
    }
}
