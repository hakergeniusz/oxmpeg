//! Roundtrip gate for the ffmetadata demuxer and muxer: a metadata text is
//! parsed into global/stream/chapter metadata, written back out and parsed
//! again, and the two parses must agree.

use std::io::SeekFrom;

use oxmpeg_core::error::Result;
use oxmpeg_format::demuxer::{Demuxer, DemuxerHeader};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format_ffmetadata::{FfMetadataDemuxer, FfMetadataMuxer};

/// In-memory read/write I/O shared by the demuxer and muxer under test.
#[derive(Default)]
struct MemIo {
    data: Vec<u8>,
    pos: usize,
}

impl MemIo {
    fn reader(data: &[u8]) -> BufferedIo {
        BufferedIo::new(Box::new(Self {
            data: data.to_vec(),
            pos: 0,
        }))
    }

    fn writer() -> BufferedIo {
        BufferedIo::new(Box::new(Self::default()))
    }
}

impl IoContext for MemIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let n = (self.data.len() - self.pos).min(buf.len());
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        let end = self.pos + buf.len();
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[self.pos..end].copy_from_slice(buf);
        self.pos = end;
        Ok(buf.len())
    }

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        let new_pos = match pos {
            SeekFrom::Start(p) => p as i64,
            SeekFrom::End(off) => self.data.len() as i64 + off,
            SeekFrom::Current(off) => self.pos as i64 + off,
        };
        self.pos = new_pos.max(0) as usize;
        Ok(self.pos as u64)
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos as u64)
    }

    fn size(&mut self) -> Result<u64> {
        Ok(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }
}

fn parse(text: &str) -> DemuxerHeader {
    let mut io = MemIo::reader(text.as_bytes());
    FfMetadataDemuxer::new().read_header(&mut io).unwrap()
}

fn write(header: &DemuxerHeader) -> String {
    let mut muxer = FfMetadataMuxer::new();
    for (key, value) in header.metadata.iter() {
        muxer.set_metadata(key, value).unwrap();
    }
    muxer.set_chapters(&header.chapters).unwrap();
    let mut io = MemIo::writer();
    muxer.write_header(&mut io, &header.streams).unwrap();
    muxer.write_trailer(&mut io).unwrap();
    io.flush().unwrap();
    // Read the bytes back out of the same in-memory context.
    let size = io.size().unwrap();
    io.seek(0).unwrap();
    String::from_utf8(io.read_bytes(size as usize).unwrap()).unwrap()
}

const SAMPLE: &str = "\
;FFMETADATA1
title=My movie
comment=one=two;three#four\\\\five
multi=first\\
second
[STREAM]
language=eng
handler_name=VideoHandler
[STREAM]
language=fra
[CHAPTER]
TIMEBASE=1/1000
START=0
END=1500
title=Intro
[CHAPTER]
TIMEBASE=1/1000
START=1500
END=3000
title=Main
";

#[test]
fn roundtrip_preserves_metadata_chapters_and_streams() {
    let first = parse(SAMPLE);
    let text = write(&first);
    let second = parse(&text);

    let tags = |header: &DemuxerHeader| -> Vec<(String, String)> {
        header
            .metadata
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    };
    assert_eq!(tags(&first), tags(&second));
    assert_eq!(
        first.metadata.get("comment"),
        Some("one=two;three#four\\five")
    );

    assert_eq!(first.streams.len(), second.streams.len());
    for (a, b) in first.streams.iter().zip(&second.streams) {
        let a: Vec<_> = a.metadata.iter().collect();
        let b: Vec<_> = b.metadata.iter().collect();
        assert_eq!(a, b);
    }

    assert_eq!(first.chapters.len(), second.chapters.len());
    for (a, b) in first.chapters.iter().zip(&second.chapters) {
        assert_eq!(a.time_base, b.time_base);
        assert_eq!(a.start, b.start);
        assert_eq!(a.end, b.end);
        assert_eq!(a.title(), b.title());
    }
}

#[test]
fn muxed_text_is_what_ffmpeg_writes() {
    // Cross-checked against: ffmpeg -i in.mkv -f ffmetadata out.txt
    // (tags in dictionary order, chapters in container order).
    let header = parse(SAMPLE);
    let text = write(&header);
    assert!(text.starts_with(";FFMETADATA1\n"));
    assert!(text.contains("[STREAM]\nlanguage=eng\n"));
    assert!(text.contains("[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1500\ntitle=Intro\n"));
}
