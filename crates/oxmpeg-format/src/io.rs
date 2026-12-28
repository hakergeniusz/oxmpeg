use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use oxmpeg_core::error::{Error, Result};

/// Cooperative cancellation handle for blocking I/O, modeled after FFmpeg's
/// `AVIOInterruptCB` (libavformat/avio.h).
///
/// Clones share one flag. An application (for example a CLI signal handler)
/// cancels it from another thread or a signal handler, and I/O implementations
/// that poll it return [`Error::Interrupted`] instead of blocking forever.
#[derive(Clone, Debug, Default)]
pub struct Interrupt {
    flag: Arc<AtomicBool>,
}

impl Interrupt {
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Every clone of this handle observes it.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    /// Clear a previous cancellation so the handle can be reused.
    pub fn reset(&self) {
        self.flag.store(false, Ordering::SeqCst);
    }

    /// The shared flag, so external code (for example an OS signal handler)
    /// can set it directly.
    pub fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }
}

/// Low-level I/O context trait. Implementations provide raw byte-level access
/// to a data source (file, network, pipe, etc.).
pub trait IoContext: Send + Sync {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize>;
    fn write(&mut self, buf: &[u8]) -> Result<usize>;
    fn seek(&mut self, pos: SeekFrom) -> Result<u64>;
    fn tell(&mut self) -> Result<u64>;
    fn size(&mut self) -> Result<u64>;
    fn is_seekable(&self) -> bool;

    /// Install a cancellation handle for blocking transfers.
    ///
    /// Implementations that can block (sockets, pipes, devices) should poll
    /// [`Interrupt::is_cancelled`] and return [`Error::Interrupted`] once it
    /// is set. The default is a no-op so existing implementations stay valid;
    /// [`BufferedIo`] still checks the handle between transfers.
    fn set_interrupt(&mut self, _interrupt: Interrupt) {}

    /// Release the underlying source (FFmpeg's `avio_closep()`).
    ///
    /// Called by [`BufferedIo::close`] after the demuxer's `read_close`.
    /// The default is a no-op: RAII sources (files, memory) release their
    /// handle in `Drop`. Protocol-style sources (sockets, pipes) can
    /// override it to shut down, so a reader blocked elsewhere returns.
    ///
    /// Must tolerate repeated calls: closing an already closed source is a
    /// no-op.
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

/// File-based I/O context.
///
/// The position is tracked here instead of asking the file descriptor, so
/// `tell()` works on non-seekable files such as a pipe: `lseek()` fails with
/// ESPIPE there, exactly like FFmpeg's `AVIOContext` which keeps `pos` in
/// memory.
pub struct FileIo {
    file: std::fs::File,
    /// Whether the handle actually supports seeking, probed at open time.
    seekable: bool,
    /// Position of the next byte read or written.
    pos: u64,
}

impl FileIo {
    pub fn open(path: &str) -> Result<Self> {
        let mut file = std::fs::File::open(path)
            .map_err(|e| Error::from(e).with_context(format!("failed to open '{path}'")))?;
        let seekable = file.stream_position().is_ok();
        Ok(Self {
            file,
            seekable,
            pos: 0,
        })
    }

    pub fn create(path: &str) -> Result<Self> {
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|e| Error::from(e).with_context(format!("failed to create '{path}'")))?;
        let seekable = file.stream_position().is_ok();
        Ok(Self {
            file,
            seekable,
            pos: 0,
        })
    }
}

impl IoContext for FileIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let n = self.file.read(buf)?;
        self.pos += n as u64;
        Ok(n)
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        let n = self.file.write(buf)?;
        self.pos += n as u64;
        Ok(n)
    }

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        self.pos = self.file.seek(pos)?;
        Ok(self.pos)
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos)
    }

    fn size(&mut self) -> Result<u64> {
        let metadata = self.file.metadata()?;
        Ok(metadata.len())
    }

    fn is_seekable(&self) -> bool {
        self.seekable
    }
}

/// Dead I/O stub — all operations return errors.
/// Used after `take_inner()` transfers ownership of the real I/O context.
struct DeadIo;

impl IoContext for DeadIo {
    fn read(&mut self, _buf: &mut [u8]) -> Result<usize> {
        Err(Error::Other("I/O context has been taken".into()))
    }
    fn write(&mut self, _buf: &[u8]) -> Result<usize> {
        Err(Error::Other("I/O context has been taken".into()))
    }
    fn seek(&mut self, _pos: SeekFrom) -> Result<u64> {
        Err(Error::Other("I/O context has been taken".into()))
    }
    fn tell(&mut self) -> Result<u64> {
        Err(Error::Other("I/O context has been taken".into()))
    }
    fn size(&mut self) -> Result<u64> {
        Err(Error::Other("I/O context has been taken".into()))
    }
    fn is_seekable(&self) -> bool {
        false
    }
}

/// Buffered I/O wrapper providing typed read/write operations.
/// Wraps an `IoContext` and adds convenience methods for reading
/// integers in specific byte orders.
pub struct BufferedIo {
    inner: Box<dyn IoContext>,
    /// Cancellation handle checked before every transfer (FFmpeg's
    /// `AVIOContext::interrupt_callback`).
    interrupt: Option<Interrupt>,
    /// URL or path this input was opened from (FFmpeg's
    /// `AVIOContext::filename` / `AVFormatContext::url`).
    name: Option<String>,
    read_buf: Vec<u8>,
    read_pos: usize,
    read_len: usize,
    write_buf: Vec<u8>,
    write_pos: usize,
}

impl BufferedIo {
    const DEFAULT_BUF_SIZE: usize = 32768;

    pub fn new(inner: Box<dyn IoContext>) -> Self {
        Self {
            inner,
            interrupt: None,
            name: None,
            read_buf: vec![0u8; Self::DEFAULT_BUF_SIZE],
            read_pos: 0,
            read_len: 0,
            write_buf: vec![0u8; Self::DEFAULT_BUF_SIZE],
            write_pos: 0,
        }
    }

    /// Set the URL or path this input was opened from (FFmpeg stores the
    /// same string as `AVFormatContext::url`).
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = Some(name.into());
    }

    /// URL or path this input was opened from, when known.
    ///
    /// Demuxers that open other resources relative to their input (the
    /// concat demuxer resolves its playlist entries against the script's
    /// location) use this like FFmpeg's `AVFormatContext::url`.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Install a cancellation handle. It is also forwarded to the underlying
    /// [`IoContext`] so blocking implementations can abort mid-transfer.
    /// Once cancelled, reads and writes return [`Error::Interrupted`].
    pub fn set_interrupt(&mut self, interrupt: Interrupt) {
        self.inner.set_interrupt(interrupt.clone());
        self.interrupt = Some(interrupt);
    }

    /// Return [`Error::Interrupted`] if cancellation was requested.
    fn check_interrupted(&self) -> Result<()> {
        match &self.interrupt {
            Some(interrupt) if interrupt.is_cancelled() => Err(Error::Interrupted),
            _ => Ok(()),
        }
    }

    /// Transfer ownership of the inner IoContext out of this BufferedIo.
    /// After this call, the BufferedIo is backed by a dead stub — all
    /// subsequent I/O operations will return errors.
    pub fn take_inner(&mut self) -> Box<dyn IoContext> {
        self.read_pos = 0;
        self.read_len = 0;
        self.write_pos = 0;
        std::mem::replace(&mut self.inner, Box::new(DeadIo))
    }

    /// Read exactly `buf.len()` bytes into `buf`.
    pub fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        let mut filled = 0;
        while filled < buf.len() {
            if self.read_pos >= self.read_len {
                self.fill_buffer()?;
                if self.read_len == 0 {
                    return Err(Error::Eof);
                }
            }
            let available = self.read_len - self.read_pos;
            let to_copy = available.min(buf.len() - filled);
            buf[filled..filled + to_copy]
                .copy_from_slice(&self.read_buf[self.read_pos..self.read_pos + to_copy]);
            self.read_pos += to_copy;
            filled += to_copy;
        }
        Ok(())
    }

    /// Read a single byte.
    pub fn read_u8(&mut self) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.read_exact(&mut buf)?;
        Ok(buf[0])
    }

    /// Read a little-endian u16.
    pub fn read_u16le(&mut self) -> Result<u16> {
        let mut buf = [0u8; 2];
        self.read_exact(&mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    /// Read a big-endian u16.
    pub fn read_u16be(&mut self) -> Result<u16> {
        let mut buf = [0u8; 2];
        self.read_exact(&mut buf)?;
        Ok(u16::from_be_bytes(buf))
    }

    /// Read a little-endian u32.
    pub fn read_u32le(&mut self) -> Result<u32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    /// Read a big-endian u32.
    pub fn read_u32be(&mut self) -> Result<u32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_be_bytes(buf))
    }

    /// Read a big-endian i32 (FFmpeg's `avio_rb32`).
    pub fn read_i32be(&mut self) -> Result<i32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(i32::from_be_bytes(buf))
    }

    /// Read a little-endian i32.
    pub fn read_i32le(&mut self) -> Result<i32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(i32::from_le_bytes(buf))
    }

    /// Read a little-endian u64.
    pub fn read_u64le(&mut self) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    /// Read a big-endian u64.
    pub fn read_u64be(&mut self) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(u64::from_be_bytes(buf))
    }

    /// Read raw bytes of specified length.
    pub fn read_bytes(&mut self, len: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        self.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Read up to `len` bytes, returning whatever is available.
    /// Returns empty Vec only at true EOF. Matches FFmpeg's `av_get_packet()`
    /// behavior of returning partial data when less than `len` bytes remain.
    pub fn read_up_to(&mut self, len: usize) -> Result<Vec<u8>> {
        let mut buf = Vec::with_capacity(len);
        while buf.len() < len {
            if self.read_pos >= self.read_len {
                self.fill_buffer()?;
                if self.read_len == 0 {
                    break; // EOF
                }
            }
            let available = self.read_len - self.read_pos;
            let to_copy = available.min(len - buf.len());
            buf.extend_from_slice(&self.read_buf[self.read_pos..self.read_pos + to_copy]);
            self.read_pos += to_copy;
        }
        Ok(buf)
    }

    /// Skip `n` bytes forward.
    pub fn skip(&mut self, n: u64) -> Result<()> {
        if self.inner.is_seekable() {
            // Use seek if possible
            let buffered_remaining = (self.read_len - self.read_pos) as u64;
            if n <= buffered_remaining {
                self.read_pos += n as usize;
                return Ok(());
            }
            let skip_from_io = n - buffered_remaining;
            self.read_pos = 0;
            self.read_len = 0;
            self.inner.seek(SeekFrom::Current(skip_from_io as i64))?;
        } else {
            // Read and discard
            let mut remaining = n;
            let buf_len = self.read_buf.len();
            let mut discard = vec![0u8; buf_len];
            while remaining > 0 {
                let to_skip = remaining.min(buf_len as u64) as usize;
                self.read_exact(&mut discard[..to_skip])?;
                remaining -= to_skip as u64;
            }
        }
        Ok(())
    }

    /// Push bytes back so they are returned by the next reads.
    ///
    /// Used after probing a non-seekable source (a pipe): the probe bytes were
    /// already consumed from the source, so they are re-inserted in front of
    /// the buffered data instead of rewinding.
    pub fn prepend(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        // Compact the unread part of the buffer to the front first.
        if self.read_pos > 0 {
            self.read_buf.copy_within(self.read_pos..self.read_len, 0);
            self.read_len -= self.read_pos;
            self.read_pos = 0;
        }
        let mut buf = Vec::with_capacity(data.len() + self.read_len);
        buf.extend_from_slice(data);
        buf.extend_from_slice(&self.read_buf[..self.read_len]);
        self.read_buf = buf;
        self.read_len = self.read_buf.len();
    }

    /// Seek to an absolute position.
    ///
    /// On non-seekable sources this mirrors FFmpeg's `avio_seek()`: a target
    /// that is already buffered just moves the read cursor, and a target ahead
    /// of the current position is reached by reading and discarding data.
    /// Anything else fails, because the source cannot be rewound.
    pub fn seek(&mut self, pos: u64) -> Result<u64> {
        self.flush_write()?;
        if !self.inner.is_seekable() {
            if let Ok(current) = self.tell() {
                let buffer_start = current.saturating_sub(self.read_pos as u64);
                let buffer_end = buffer_start + self.read_len as u64;
                if pos >= buffer_start && pos <= buffer_end {
                    self.read_pos = (pos - buffer_start) as usize;
                    return Ok(pos);
                }
                if pos > buffer_end {
                    self.skip(pos - current)?;
                    return Ok(pos);
                }
            }
            return Err(Error::Other(
                "cannot seek backwards past the buffer on a non-seekable source".into(),
            ));
        }
        self.read_pos = 0;
        self.read_len = 0;
        self.inner.seek(SeekFrom::Start(pos))
    }

    /// Get current position.
    pub fn tell(&mut self) -> Result<u64> {
        let io_pos = self.inner.tell()?;
        let read_offset = (self.read_len - self.read_pos) as u64;
        let write_offset = self.write_pos as u64;
        Ok(io_pos.saturating_sub(read_offset) + write_offset)
    }

    /// Get the total size of the underlying source.
    pub fn size(&mut self) -> Result<u64> {
        self.inner.size()
    }

    /// Whether the underlying I/O is seekable.
    pub fn is_seekable(&self) -> bool {
        self.inner.is_seekable()
    }

    // --- Write methods ---

    /// Write a single byte.
    pub fn write_u8(&mut self, v: u8) -> Result<()> {
        self.write_all(&[v])
    }

    /// Write a little-endian u16.
    pub fn write_u16le(&mut self, v: u16) -> Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    /// Write a big-endian u16.
    pub fn write_u16be(&mut self, v: u16) -> Result<()> {
        self.write_all(&v.to_be_bytes())
    }

    /// Write a little-endian u32.
    pub fn write_u32le(&mut self, v: u32) -> Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    /// Write a big-endian u32.
    pub fn write_u32be(&mut self, v: u32) -> Result<()> {
        self.write_all(&v.to_be_bytes())
    }

    /// Write a little-endian u64.
    pub fn write_u64le(&mut self, v: u64) -> Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    /// Write raw bytes.
    pub fn write_bytes(&mut self, data: &[u8]) -> Result<()> {
        self.write_all(data)
    }

    /// Write all bytes from the buffer.
    pub fn write_all(&mut self, data: &[u8]) -> Result<()> {
        let mut offset = 0;
        while offset < data.len() {
            let space = self.write_buf.len() - self.write_pos;
            let to_copy = space.min(data.len() - offset);
            self.write_buf[self.write_pos..self.write_pos + to_copy]
                .copy_from_slice(&data[offset..offset + to_copy]);
            self.write_pos += to_copy;
            offset += to_copy;
            if self.write_pos >= self.write_buf.len() {
                self.flush_write()?;
            }
        }
        Ok(())
    }

    /// Flush buffered write data to the underlying IoContext.
    pub fn flush(&mut self) -> Result<()> {
        self.flush_write()
    }

    /// Close the underlying I/O context (FFmpeg's `avio_closep()`): discard
    /// the read buffer, flush buffered writes, then release the source
    /// through [`IoContext::close`]. Both steps run even if one fails; the
    /// first error is returned.
    pub fn close(&mut self) -> Result<()> {
        self.read_pos = 0;
        self.read_len = 0;
        let flush_result = self.flush_write();
        let close_result = self.inner.close();
        flush_result.and(close_result)
    }

    fn flush_write(&mut self) -> Result<()> {
        if self.write_pos > 0 {
            let mut written = 0;
            while written < self.write_pos {
                self.check_interrupted()?;
                let n = self.inner.write(&self.write_buf[written..self.write_pos])?;
                if n == 0 {
                    return Err(Error::Io(std::io::ErrorKind::WriteZero));
                }
                written += n;
            }
            self.write_pos = 0;
        }
        Ok(())
    }

    fn fill_buffer(&mut self) -> Result<()> {
        self.check_interrupted()?;
        let n = self.inner.read(&mut self.read_buf)?;
        self.read_pos = 0;
        self.read_len = n;
        Ok(())
    }
}

/// Read a 4-byte ASCII tag (e.g., "RIFF", "WAVE").
pub fn read_tag(io: &mut BufferedIo) -> Result<[u8; 4]> {
    let mut tag = [0u8; 4];
    io.read_exact(&mut tag)?;
    Ok(tag)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;

    /// I/O source that blocks until it is released or interrupted, like a
    /// pipe with a delayed writer or a FUSE-backed file. It only observes
    /// cancellation through the handle installed via [`IoContext::set_interrupt`].
    struct BlockingIo {
        interrupt: Option<Interrupt>,
        released: Arc<AtomicBool>,
        reads: Arc<AtomicUsize>,
        writes: Arc<AtomicUsize>,
    }

    impl BlockingIo {
        fn new() -> Self {
            Self {
                interrupt: None,
                released: Arc::new(AtomicBool::new(false)),
                reads: Arc::new(AtomicUsize::new(0)),
                writes: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn wait(&self) -> Result<()> {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(interrupt) = &self.interrupt
                    && interrupt.is_cancelled()
                {
                    return Err(Error::Interrupted);
                }
                if self.released.load(Ordering::SeqCst) {
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    return Err(Error::Again);
                }
                thread::sleep(Duration::from_millis(1));
            }
        }

        fn release_after(delay: Duration, released: &Arc<AtomicBool>) -> thread::JoinHandle<()> {
            let released = Arc::clone(released);
            thread::spawn(move || {
                thread::sleep(delay);
                released.store(true, Ordering::SeqCst);
            })
        }
    }

    impl IoContext for BlockingIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            self.wait()?;
            buf[0] = 0x42;
            Ok(1)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            self.writes.fetch_add(1, Ordering::SeqCst);
            self.wait()?;
            Ok(buf.len())
        }

        fn seek(&mut self, _pos: SeekFrom) -> Result<u64> {
            Err(Error::Again)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(0)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(0)
        }

        fn is_seekable(&self) -> bool {
            false
        }

        fn set_interrupt(&mut self, interrupt: Interrupt) {
            self.interrupt = Some(interrupt);
        }
    }

    /// A blocked read returns [`Error::Interrupted`] promptly when the
    /// handle is cancelled from another thread.
    #[test]
    fn cancelled_read_returns_promptly() {
        let interrupt = Interrupt::new();
        let mut io = BufferedIo::new(Box::new(BlockingIo::new()));
        io.set_interrupt(interrupt.clone());

        let canceller = interrupt.clone();
        let thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(100));
            canceller.cancel();
        });

        let start = Instant::now();
        let err = io.read_exact(&mut [0u8; 1]).unwrap_err();
        let elapsed = start.elapsed();
        thread.join().unwrap();

        assert_eq!(err, Error::Interrupted);
        assert!(
            elapsed < Duration::from_secs(2),
            "read took {elapsed:?}, expected prompt cancellation"
        );
    }

    /// Without an interrupt handle the same read stays blocked until the
    /// source produces data.
    #[test]
    fn read_without_interrupt_blocks_until_released() {
        let source = BlockingIo::new();
        let released = Arc::clone(&source.released);
        let mut io = BufferedIo::new(Box::new(source));
        let releaser = BlockingIo::release_after(Duration::from_millis(150), &released);

        let start = Instant::now();
        io.read_exact(&mut [0u8; 1]).unwrap();
        let elapsed = start.elapsed();
        releaser.join().unwrap();

        assert!(
            elapsed >= Duration::from_millis(100),
            "read returned after {elapsed:?}, expected it to block"
        );
    }

    /// A handle that is already cancelled aborts before the source is touched.
    #[test]
    fn already_cancelled_read_never_reaches_the_source() {
        let interrupt = Interrupt::new();
        interrupt.cancel();
        let source = BlockingIo::new();
        let reads = Arc::clone(&source.reads);
        let mut io = BufferedIo::new(Box::new(source));
        io.set_interrupt(interrupt);

        assert_eq!(
            io.read_exact(&mut [0u8; 1]).unwrap_err(),
            Error::Interrupted
        );
        assert_eq!(reads.load(Ordering::SeqCst), 0);
    }

    /// Minimal non-seekable source over a byte vector (a pipe-like stream).
    struct StreamIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl StreamIo {
        fn new(data: &[u8]) -> Self {
            Self {
                data: data.to_vec(),
                pos: 0,
            }
        }
    }

    impl IoContext for StreamIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let n = (self.data.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::Again)
        }

        fn seek(&mut self, _pos: SeekFrom) -> Result<u64> {
            Err(Error::Again)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(0)
        }

        fn is_seekable(&self) -> bool {
            false
        }
    }

    /// Prepended bytes are returned before the rest of the buffered stream.
    #[test]
    fn prepend_replays_bytes_after_a_probe() {
        let mut io = BufferedIo::new(Box::new(StreamIo::new(b"abcdef")));
        let probe = io.read_up_to(4).unwrap();
        assert_eq!(probe, b"abcd");
        io.prepend(&probe);

        let mut rest = Vec::new();
        while let Ok(byte) = io.read_u8() {
            rest.push(byte);
        }
        assert_eq!(rest, b"abcdef");
    }

    /// A seek inside the buffered window works on a non-seekable source, like
    /// avio_seek(); far backward seeks fail, forward seeks read and discard.
    #[test]
    fn non_seekable_seek_uses_the_buffer() {
        let data: Vec<u8> = (0..40_000u32).map(|i| i as u8).collect();
        let mut io = BufferedIo::new(Box::new(StreamIo::new(&data)));
        // More than one buffer fill, so the buffered window no longer starts at 0.
        assert_eq!(io.read_up_to(33_000).unwrap().len(), 33_000);

        // Back inside the buffer.
        io.seek(32_900).unwrap();
        assert_eq!(io.read_u8().unwrap(), data[32_900]);

        // Forward: skip ahead without touching the source's seek.
        io.seek(35_000).unwrap();
        assert_eq!(io.read_u8().unwrap(), data[35_000]);

        // Backwards past the buffered window is impossible on a pipe.
        assert!(io.seek(0).is_err());
    }

    /// A blocked write is aborted by the same handle.
    #[test]
    fn cancelled_write_returns_promptly() {
        let interrupt = Interrupt::new();
        let mut io = BufferedIo::new(Box::new(BlockingIo::new()));
        io.set_interrupt(interrupt.clone());
        io.write_u8(1).unwrap(); // buffered, no transfer yet

        let canceller = interrupt.clone();
        let thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(100));
            canceller.cancel();
        });

        let start = Instant::now();
        let err = io.flush().unwrap_err();
        let elapsed = start.elapsed();
        thread.join().unwrap();

        assert_eq!(err, Error::Interrupted);
        assert!(
            elapsed < Duration::from_secs(2),
            "write took {elapsed:?}, expected prompt cancellation"
        );
    }

    /// A missing input names the path it tried to open, and the underlying
    /// I/O cause stays reachable.
    #[test]
    fn open_missing_file_reports_path_and_cause() {
        let path = "/nonexistent/oxmpeg-error-context-test.mkv";
        let Err(err) = FileIo::open(path) else {
            panic!("opening a missing file must fail");
        };
        let msg = err.to_string();
        assert!(msg.contains(path), "Display should name the path: {msg}");
        assert!(msg.contains("failed to open"), "Display: {msg}");
        assert!(
            matches!(err.root_cause(), Error::Io(_)),
            "cause should be the I/O error: {err:?}"
        );
    }

    /// Seekability is a property of the handle, not of the fact that the path
    /// went through `FileIo`: a regular file seeks, a FIFO does not.
    #[test]
    fn file_io_reports_real_seekability() {
        let dir = std::env::temp_dir().join(format!("oxmpeg-fileio-seek-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let regular = dir.join("regular.bin");
        let io = FileIo::create(regular.to_str().unwrap()).unwrap();
        assert!(io.is_seekable(), "a regular file is seekable");
        drop(io);

        #[cfg(unix)]
        {
            // Named pipes answer ESPIPE to lseek; std has no mkfifo.
            let fifo = dir.join("pipe.fifo");
            if let Ok(status) = std::process::Command::new("mkfifo").arg(&fifo).status()
                && status.success()
            {
                let io = FileIo::create(fifo.to_str().unwrap()).unwrap();
                assert!(!io.is_seekable(), "a FIFO cannot seek");
            }
            // Filesystems without FIFO support simply skip the check.
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The input name is metadata on the I/O context, like FFmpeg's
    /// `AVFormatContext::url`: demuxers that open nested resources read it.
    #[test]
    fn buffered_io_carries_the_opened_name() {
        let mut io = BufferedIo::new(Box::new(FileIo::create("/dev/null").unwrap()));
        assert_eq!(io.name(), None);
        io.set_name("list.txt");
        assert_eq!(io.name(), Some("list.txt"));
    }
}
