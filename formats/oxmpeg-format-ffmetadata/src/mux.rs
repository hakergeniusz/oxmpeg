//! FFmpeg metadata text muxer, translated from `libavformat/ffmetaenc.c`.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::{Chapter, Stream};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

use crate::{ID_CHAPTER, ID_STREAM, ID_STRING};

/// FFmpeg metadata text muxer.
///
/// Like FFmpeg's `ff_ffmetadata_muxer` (`AVFMT_NOSTREAMS`), it needs no
/// packets: the header writes `;FFMETADATA1` and the trailer writes the global
/// tags, the `[STREAM]` sections of the streams handed to
/// [`Muxer::write_header`] and the `[CHAPTER]` sections from
/// [`Muxer::set_chapters`].
#[derive(Default)]
pub struct FfMetadataMuxer {
    metadata: Metadata,
    stream_metadata: Vec<Metadata>,
    chapters: Vec<Chapter>,
}

impl FfMetadataMuxer {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Muxer for FfMetadataMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        io.write_all(ID_STRING)?;
        io.write_u8(b'1')?; // version
        io.write_u8(b'\n')?;
        self.stream_metadata = streams.iter().map(|s| s.metadata.clone()).collect();
        Ok(())
    }

    fn write_packet(&mut self, _io: &mut BufferedIo, _packet: &Packet) -> Result<()> {
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        write_tags(io, &self.metadata)?;

        for metadata in &self.stream_metadata {
            io.write_all(ID_STREAM)?;
            io.write_u8(b'\n')?;
            write_tags(io, metadata)?;
        }

        for chapter in &self.chapters {
            io.write_all(ID_CHAPTER)?;
            io.write_u8(b'\n')?;
            io.write_all(
                format!(
                    "TIMEBASE={}/{}\nSTART={}\nEND={}\n",
                    chapter.time_base.num, chapter.time_base.den, chapter.start, chapter.end
                )
                .as_bytes(),
            )?;
            write_tags(io, &chapter.metadata)?;
        }

        Ok(())
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        self.metadata.set(key, value);
        Ok(())
    }

    fn set_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
        self.chapters = chapters.to_vec();
        Ok(())
    }
}

/// Port of `write_escape_str()`: a backslash before `#`, `;`, `=`, `\` and
/// newlines.
fn write_escaped(io: &mut BufferedIo, text: &str) -> Result<()> {
    for byte in text.bytes() {
        if matches!(byte, b'#' | b';' | b'=' | b'\\' | b'\n') {
            io.write_u8(b'\\')?;
        }
        io.write_u8(byte)?;
    }
    Ok(())
}

/// Port of `write_tags()`: one escaped `key=value` line per entry, in
/// insertion order.
fn write_tags(io: &mut BufferedIo, metadata: &Metadata) -> Result<()> {
    for (key, value) in metadata.iter() {
        write_escaped(io, key)?;
        io.write_u8(b'=')?;
        write_escaped(io, value)?;
        io.write_u8(b'\n')?;
    }
    Ok(())
}

struct FfMetadataMuxerFactory;

impl MuxerFactory for FfMetadataMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "ffmetadata",
            long_name: "FFmpeg metadata in text",
            extensions: "ffmeta",
            mime_types: "",
            flags: OutputFormatFlags::NOTIMESTAMPS.union(OutputFormatFlags::NOSTREAMS),
            audio_codec: CodecId::None,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(FfMetadataMuxer::new()))
    }
}

inventory::submit!(&FfMetadataMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::rational::Rational;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    /// In-memory output so tests can inspect the exact muxed bytes.
    struct MemoryIo {
        shared: Arc<Mutex<Vec<u8>>>,
        pos: usize,
    }

    impl MemoryIo {
        fn new() -> (Self, Arc<Mutex<Vec<u8>>>) {
            let shared = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    shared: Arc::clone(&shared),
                    pos: 0,
                },
                shared,
            )
        }
    }

    impl IoContext for MemoryIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let shared = self.shared.lock().unwrap();
            let remaining = shared.len().saturating_sub(self.pos);
            let n = buf.len().min(remaining);
            buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let mut shared = self.shared.lock().unwrap();
            let end = self.pos + buf.len();
            if end > shared.len() {
                shared.resize(end, 0);
            }
            shared[self.pos..end].copy_from_slice(buf);
            self.pos = end;
            Ok(buf.len())
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let shared = self.shared.lock().unwrap();
            let new_pos = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => shared.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = new_pos.max(0) as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.shared.lock().unwrap().len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn stream(metadata: &[(&str, &str)]) -> Stream {
        let params = oxmpeg_codec::decoder::CodecParameters::new(
            CodecId::Ffmetadata,
            oxmpeg_core::media_type::MediaType::Data,
        );
        let mut stream = Stream::new(0, params);
        for (key, value) in metadata {
            stream.metadata.set(*key, *value);
        }
        stream
    }

    fn run(muxer: &mut FfMetadataMuxer, streams: &[Stream]) -> String {
        let (io, shared) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(io));
        muxer.write_header(&mut io, streams).unwrap();
        muxer.write_trailer(&mut io).unwrap();
        io.flush().unwrap();
        let bytes = shared.lock().unwrap().clone();
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn writes_header_tags_streams_and_chapters() {
        let mut muxer = FfMetadataMuxer::new();
        muxer.set_metadata("title", "My movie").unwrap();
        muxer.set_metadata("comment", "a; b#c=d\\e").unwrap();
        let mut chapter = Chapter::new(0, Rational::new(1, 1000), 0, 1500);
        chapter.set_title("Intro");
        muxer.set_chapters(&[chapter]).unwrap();

        let text = run(&mut muxer, &[stream(&[("language", "eng")])]);
        assert_eq!(
            text,
            ";FFMETADATA1\n\
             title=My movie\n\
             comment=a\\; b\\#c\\=d\\\\e\n\
             [STREAM]\n\
             language=eng\n\
             [CHAPTER]\n\
             TIMEBASE=1/1000\n\
             START=0\n\
             END=1500\n\
             title=Intro\n"
        );
    }

    #[test]
    fn escapes_newlines_in_values() {
        let mut muxer = FfMetadataMuxer::new();
        muxer.set_metadata("comment", "line1\nline2").unwrap();
        let text = run(&mut muxer, &[]);
        assert_eq!(text, ";FFMETADATA1\ncomment=line1\\\nline2\n");
    }

    #[test]
    fn writes_nopts_chapter_end_verbatim() {
        let mut muxer = FfMetadataMuxer::new();
        muxer
            .set_chapters(&[Chapter::new(
                3,
                Rational::new(1, 1_000_000_000),
                5,
                oxmpeg_core::timestamp::NOPTS_VALUE,
            )])
            .unwrap();
        let text = run(&mut muxer, &[]);
        assert_eq!(
            text,
            format!(
                ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000000000\nSTART=5\nEND={}\n",
                oxmpeg_core::timestamp::NOPTS_VALUE
            )
        );
    }
}
