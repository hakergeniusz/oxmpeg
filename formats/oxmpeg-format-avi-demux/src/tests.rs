use super::*;
use oxmpeg_core::error::Error;
use oxmpeg_format::demuxer::SeekFlags;
use oxmpeg_format::io::{BufferedIo, Interrupt, IoContext};
use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct MockSeekState {
    seek_pos: Option<u64>,
}

struct MockIoContext {
    state: Arc<Mutex<MockSeekState>>,
}
impl MockIoContext {
    fn new() -> Self {
        Self {
            state: Arc::default(),
        }
    }
    fn state(&self) -> Arc<Mutex<MockSeekState>> {
        Arc::clone(&self.state)
    }
}
impl IoContext for MockIoContext {
    fn read(&mut self, _buf: &mut [u8]) -> Result<usize> {
        Ok(0)
    }

    fn write(&mut self, _buf: &[u8]) -> Result<usize> {
        Ok(0)
    }

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        match pos {
            SeekFrom::Start(offset) => {
                let mut s = self.state.lock().unwrap();
                s.seek_pos = Some(offset);
                Ok(offset)
            }
            _ => Err(Error::Other("unsupported seek".to_string())),
        }
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.state.lock().unwrap().seek_pos.unwrap_or(0))
    }

    fn size(&mut self) -> Result<u64> {
        Ok(0)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn set_interrupt(&mut self, _: Interrupt) {}
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

#[test]
fn test_seek_forward() {
    let mut demuxer = crate::AviDemuxer::new();
    demuxer.streams_state.push(crate::AviStreamState::new());
    {
        let ast = &mut demuxer.streams_state[0];
        ast.sample_size = 1;
        ast.index.push(crate::IndexEntry {
            pos: 1000,
            timestamp: 500,
            size: 200,
            flags: 0,
        });
    }
    demuxer.index_loaded = true;

    let mock = MockIoContext::new();
    let state = mock.state();
    let mut io = BufferedIo::new(Box::new(mock));

    demuxer.seek(&mut io, 0, 500, SeekFlags::empty()).unwrap();

    assert_eq!(demuxer.stream_index, 0);
    let ast = &mut demuxer.streams_state[0];
    assert_eq!(ast.packet_size, 200);
    assert_eq!(ast.remaining, 200);
    assert_eq!(ast.frame_offset, 500);
    assert_eq!(state.lock().unwrap().seek_pos, Some(1000));
}

#[test]
fn test_seek_backward() {
    let mut demuxer = crate::AviDemuxer::new();
    demuxer.streams_state.push(crate::AviStreamState::new());
    {
        let ast = &mut demuxer.streams_state[0];
        ast.sample_size = 1;
        ast.index.push(crate::IndexEntry {
            pos: 2000,
            timestamp: 1000,
            size: 300,
            flags: 0,
        });
    }
    demuxer.index_loaded = true;

    let mock = MockIoContext::new();
    let state = mock.state();
    let mut io = BufferedIo::new(Box::new(mock));

    demuxer.seek(&mut io, 0, 1000, SeekFlags::BACKWARD).unwrap();

    assert_eq!(demuxer.stream_index, 0);
    let ast = &mut demuxer.streams_state[0];
    assert_eq!(ast.packet_size, 300);
    assert_eq!(ast.remaining, 300);
    assert_eq!(ast.frame_offset, 1000);
    assert_eq!(state.lock().unwrap().seek_pos, Some(2000));
}

#[test]
fn test_seek_zero() {
    let mut demuxer = crate::AviDemuxer::new();
    demuxer.streams_state.push(crate::AviStreamState::new());
    {
        let ast = &mut demuxer.streams_state[0];
        ast.sample_size = 1;
        ast.index.push(crate::IndexEntry {
            pos: 0,
            timestamp: 0,
            size: 100,
            flags: 0,
        });
    }
    demuxer.index_loaded = true;

    let mock = MockIoContext::new();
    let state = mock.state();
    let mut io = BufferedIo::new(Box::new(mock));

    demuxer.seek(&mut io, 0, 0, SeekFlags::empty()).unwrap();

    assert_eq!(demuxer.stream_index, 0);
    let ast = &mut demuxer.streams_state[0];
    assert_eq!(ast.packet_size, 100);
    assert_eq!(ast.remaining, 100);
    assert_eq!(ast.frame_offset, 0);
    assert_eq!(state.lock().unwrap().seek_pos, Some(0));
}
