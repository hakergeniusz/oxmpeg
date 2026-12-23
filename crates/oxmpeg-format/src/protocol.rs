use oxmpeg_core::error::Result;

use crate::io::{FileIo, IoContext};

/// Protocol trait for URL-based I/O.
pub trait Protocol: Send + Sync {
    fn name(&self) -> &'static str;
    fn open(&self, url: &str, flags: ProtocolFlags) -> Result<Box<dyn IoContext>>;
}

/// Protocol open flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProtocolFlags {
    pub read: bool,
    pub write: bool,
}

impl ProtocolFlags {
    pub const READ: Self = Self {
        read: true,
        write: false,
    };
    pub const WRITE: Self = Self {
        read: false,
        write: true,
    };
    pub const READ_WRITE: Self = Self {
        read: true,
        write: true,
    };
}

inventory::collect!(&'static dyn Protocol);

/// Find the registered protocol named by a URL's scheme (`pipe:0` -> `pipe`).
///
/// Mirrors FFmpeg's `url_find_protocol()`: the scheme is everything before the
/// first `:`, and a URL without a registered scheme falls back to the file
/// protocol.
fn find_protocol(url: &str) -> Option<&'static dyn Protocol> {
    let colon = url.find(':')?;
    let scheme = &url[..colon];
    if scheme.is_empty() {
        return None;
    }
    inventory::iter::<&'static dyn Protocol>()
        .copied()
        .find(|proto| proto.name() == scheme)
}

/// Name of the registered protocol for a URL's scheme, if any.
///
/// Mirrors FFmpeg's `avio_find_protocol_name()`: `"tcp://host"` has the
/// protocol `"tcp"`, while a plain path like `"in.wav"` has none.
pub fn find_protocol_name(url: &str) -> Option<&'static str> {
    find_protocol(url).map(|proto| proto.name())
}

/// Open a URL using the registered protocol handlers.
///
/// `-` is the conventional stdin/stdout name and is normalized to `pipe:` like
/// FFmpeg's command line tools do before opening, so the pipe protocol picks
/// the descriptor from the access flags (stdin for reading, stdout for
/// writing). Plain paths keep going through the file protocol. `http://` and
/// `https://` go through the HTTP protocol; HTTPS verifies the server
/// certificate and hostname by default.
pub fn open_url(url: &str, flags: ProtocolFlags) -> Result<Box<dyn IoContext>> {
    let url = if url == "-" { "pipe:" } else { url };

    if let Some(proto) = find_protocol(url) {
        return proto.open(url, flags);
    }

    // Default: try as file path
    if flags.write {
        Ok(Box::new(FileIo::create(url)?))
    } else {
        Ok(Box::new(FileIo::open(url)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheme_lookup_finds_registered_protocols() {
        assert_eq!(find_protocol("pipe:0").map(|p| p.name()), Some("pipe"));
        assert_eq!(find_protocol("pipe:").map(|p| p.name()), Some("pipe"));
        assert!(find_protocol("in.wav").is_none());
        assert!(find_protocol("-").is_none());
    }

    #[test]
    fn protocol_name_is_the_url_scheme() {
        assert_eq!(find_protocol_name("pipe:0"), Some("pipe"));
        assert_eq!(find_protocol_name("tcp://127.0.0.1:1234"), Some("tcp"));
        assert_eq!(find_protocol_name("in.wav"), None);
        assert_eq!(find_protocol_name("/tmp/in.wav"), None);
    }

    #[test]
    fn dash_opens_the_standard_streams() {
        let input = open_url("-", ProtocolFlags::READ).unwrap();
        assert!(!input.is_seekable());

        let output = open_url("-", ProtocolFlags::WRITE).unwrap();
        assert!(!output.is_seekable());
    }

    #[test]
    fn plain_paths_still_open_files() {
        let path = std::env::temp_dir().join(format!(
            "oxmpeg-protocol-test-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("t")
        ));
        std::fs::write(&path, b"payload").unwrap();
        let mut io = open_url(path.to_str().unwrap(), ProtocolFlags::READ).unwrap();
        assert!(io.is_seekable());
        let mut buf = [0u8; 7];
        let mut filled = 0;
        while filled < buf.len() {
            let n = io.read(&mut buf[filled..]).unwrap();
            assert!(n > 0);
            filled += n;
        }
        assert_eq!(&buf, b"payload");
        std::fs::remove_file(&path).unwrap();
    }
}
