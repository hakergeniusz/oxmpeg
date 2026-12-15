use std::fmt;

/// Oxmpeg error type, modeled after FFmpeg's AVERROR codes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// End of file / stream.
    Eof,
    /// Resource temporarily unavailable (try again).
    Again,
    /// Invalid data found when processing input.
    InvalidData,
    /// Decoder not found.
    DecoderNotFound,
    /// Encoder not found.
    EncoderNotFound,
    /// Demuxer not found.
    DemuxerNotFound,
    /// Muxer not found.
    MuxerNotFound,
    /// Filter not found.
    FilterNotFound,
    /// Protocol not found.
    ProtocolNotFound,
    /// Stream not found.
    StreamNotFound,
    /// Bug detected (should not happen, indicates a bug in oxmpeg).
    Bug,
    /// Option not found.
    OptionNotFound,
    /// Not yet implemented.
    PatchwelcomeNotImplemented,
    /// Exit requested.
    Exit,
    /// A blocking operation was aborted by an interrupt/cancel request
    /// (FFmpeg's `AVERROR_EXIT`).
    Interrupted,
    /// Invalid argument.
    InvalidArgument,
    /// Out of memory.
    OutOfMemory,
    /// I/O error with message.
    Io(std::io::ErrorKind),
    /// Other error with message.
    Other(String),
    /// An error annotated with the call site that produced it.
    ///
    /// The context names the failed operation and its target (path, format,
    /// codec, stream); the wrapped error keeps the original cause. `Display`
    /// prints the whole chain, outermost first, and
    /// [`Error::root_cause`] returns the innermost error.
    Context {
        /// Description of the failed operation and its target.
        context: String,
        /// The underlying error.
        source: Box<Error>,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Eof => write!(f, "End of file"),
            Error::Again => write!(f, "Resource temporarily unavailable"),
            Error::InvalidData => write!(f, "Invalid data found when processing input"),
            Error::DecoderNotFound => write!(f, "Decoder not found"),
            Error::EncoderNotFound => write!(f, "Encoder not found"),
            Error::DemuxerNotFound => write!(f, "Demuxer not found"),
            Error::MuxerNotFound => write!(f, "Muxer not found"),
            Error::FilterNotFound => write!(f, "Filter not found"),
            Error::ProtocolNotFound => write!(f, "Protocol not found"),
            Error::StreamNotFound => write!(f, "Stream not found"),
            Error::Bug => write!(f, "Internal bug"),
            Error::OptionNotFound => write!(f, "Option not found"),
            Error::PatchwelcomeNotImplemented => write!(f, "Not yet implemented"),
            Error::Exit => write!(f, "Exit requested"),
            Error::Interrupted => write!(f, "Interrupted"),
            Error::InvalidArgument => write!(f, "Invalid argument"),
            Error::OutOfMemory => write!(f, "Out of memory"),
            Error::Io(kind) => write!(f, "I/O error: {kind}"),
            Error::Other(msg) => write!(f, "{msg}"),
            Error::Context { context, source } => write!(f, "{context}: {source}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Context { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

impl Error {
    /// Wrap this error with a description of the operation that failed.
    ///
    /// Mirrors how FFmpeg call sites log a message such as
    /// `"Could not open file %s"` next to an `AVERROR` return: the base error
    /// keeps its meaning and `Display` text, and the context names the target.
    #[must_use]
    pub fn with_context(self, context: impl Into<String>) -> Self {
        Error::Context {
            context: context.into(),
            source: Box::new(self),
        }
    }

    /// Attach context unless this is a control-flow signal.
    ///
    /// `Eof`, `Again` and `Interrupted` are matched on by callers (read loops
    /// break on EOF, drain loops stop on `Again`), so wrapping them would
    /// break that matching. Use this on paths that can return them.
    #[must_use]
    pub fn with_context_if_failure(self, context: impl Into<String>) -> Self {
        if self.is_control_flow() {
            self
        } else {
            self.with_context(context)
        }
    }

    /// Whether this error is a control-flow signal rather than a failure.
    pub fn is_control_flow(&self) -> bool {
        matches!(self, Error::Eof | Error::Again | Error::Interrupted)
    }

    /// The innermost error, with every context layer stripped.
    pub fn root_cause(&self) -> &Error {
        match self {
            Error::Context { source, .. } => source.root_cause(),
            other => other,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        match e.kind() {
            std::io::ErrorKind::UnexpectedEof => Error::Eof,
            std::io::ErrorKind::WouldBlock => Error::Again,
            std::io::ErrorKind::Interrupted => Error::Interrupted,
            std::io::ErrorKind::InvalidData => Error::InvalidData,
            std::io::ErrorKind::InvalidInput => Error::InvalidArgument,
            std::io::ErrorKind::OutOfMemory => Error::OutOfMemory,
            kind => Error::Io(kind),
        }
    }
}

/// Convenience type alias for oxmpeg results.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_appears_in_display() {
        let err = Error::InvalidData.with_context("decoding h264 frame 12");
        assert_eq!(
            err.to_string(),
            "decoding h264 frame 12: Invalid data found when processing input"
        );
    }

    #[test]
    fn context_layers_print_outermost_first() {
        let err = Error::Other("bad slice".into())
            .with_context("decoder 'h264'")
            .with_context("stream #2");
        assert_eq!(err.to_string(), "stream #2: decoder 'h264': bad slice");
    }

    #[test]
    fn from_io_conversion_is_preserved_through_context() {
        let io = std::io::Error::new(std::io::ErrorKind::NotFound, "no such file");
        let err = Error::from(io).with_context("failed to open 'missing.mkv'");
        assert_eq!(err.root_cause(), &Error::Io(std::io::ErrorKind::NotFound));
        assert_eq!(
            err.to_string(),
            "failed to open 'missing.mkv': I/O error: entity not found"
        );
    }

    #[test]
    fn control_flow_signals_are_not_wrapped() {
        for err in [Error::Eof, Error::Again, Error::Interrupted] {
            assert_eq!(err.clone().with_context_if_failure("ctx"), err);
        }
        assert_eq!(
            Error::InvalidData.with_context_if_failure("ctx"),
            Error::InvalidData.with_context("ctx")
        );
    }

    #[test]
    fn source_chain_exposes_the_inner_error() {
        use std::error::Error as _;
        let err = Error::Other("inner".into()).with_context("outer");
        assert_eq!(err.source().unwrap().to_string(), "inner");
        assert_eq!(err.root_cause(), &Error::Other("inner".into()));
        assert!(err.root_cause().source().is_none());
    }
}
