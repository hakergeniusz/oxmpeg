//! Shared packet queue for the text subtitle demuxers.
//!
//! Mirrors `FFDemuxSubtitlesQueue` from FFmpeg's `libavformat/subtitles.c`:
//! events are collected while parsing the header, then sorted by
//! `(pts, position)`, missing durations are filled from the next event, and
//! exact duplicates are dropped unless the caller keeps them (ASS sets
//! `keep_duplicates = 1`).

use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData};

/// One parsed subtitle event, pre-finalization.
#[derive(Clone)]
pub(crate) struct RawEvent {
    /// Byte offset of the event in the (decoded) input, used as a sort key.
    pub pos: i64,
    pub pts: i64,
    pub duration: i64,
    pub data: Vec<u8>,
    pub side_data: Vec<PacketSideData>,
}

/// A queue of parsed packets ready to be served one by one.
pub(crate) struct SubtitleQueue {
    packets: Vec<Packet>,
    index: usize,
}

impl SubtitleQueue {
    /// An empty queue, for demuxers that fill it in `read_header()`.
    pub(crate) fn empty() -> Self {
        Self {
            packets: Vec::new(),
            index: 0,
        }
    }

    /// Build the queue from raw events: set missing durations, sort by
    /// `(pts, pos)` and optionally drop exact duplicates
    /// (`ff_subtitles_queue_finalize()`).
    pub(crate) fn from_events(mut events: Vec<RawEvent>, keep_duplicates: bool) -> Self {
        events.sort_by(|a, b| a.pts.cmp(&b.pts).then(a.pos.cmp(&b.pos)));

        // Fill missing durations from the next event. FFmpeg guards the
        // subtraction with an unsigned comparison, which effectively skips
        // negative differences; after the sort the next pts is never lower.
        for i in 0..events.len() {
            if events[i].duration < 0 && i + 1 < events.len() && events[i + 1].pts >= events[i].pts
            {
                events[i].duration = events[i + 1].pts - events[i].pts;
            }
        }

        if !keep_duplicates {
            // drop_dups(): keep the first event of each exact duplicate run.
            let mut deduped: Vec<RawEvent> = Vec::with_capacity(events.len());
            for event in events {
                let is_dup = deduped.last().is_some_and(|last| {
                    last.pts == event.pts
                        && last.duration == event.duration
                        && c_string(&last.data) == c_string(&event.data)
                });
                if !is_dup {
                    deduped.push(event);
                }
            }
            events = deduped;
        }

        let packets = events
            .into_iter()
            .map(|event| {
                let mut packet = Packet::from_slice(&event.data);
                packet.pts = event.pts;
                packet.dts = event.pts;
                packet.duration = event.duration;
                packet.pos = event.pos;
                packet.stream_index = 0;
                packet.flags = PacketFlags::KEY;
                packet.side_data = event.side_data;
                packet
            })
            .collect();
        Self { packets, index: 0 }
    }

    /// Pop the next packet, or `None` when the queue is exhausted.
    pub(crate) fn next_packet(&mut self) -> Option<Packet> {
        let packet = self.packets.get(self.index)?;
        self.index += 1;
        Some(packet.clone())
    }

    /// Seek by timestamp, a simplification of `ff_subtitles_queue_seek()`
    /// for the single-stream case (the trait has no min/max window).
    ///
    /// `backward` selects the last packet with `pts <= ts` (FFmpeg's
    /// `AVSEEK_FLAG_BACKWARD`), otherwise the first packet with `pts >= ts`.
    /// `frame` treats `ts` as a packet index.
    pub(crate) fn seek(&mut self, ts: i64, backward: bool, frame: bool) -> bool {
        if frame {
            if ts < 0 || ts as usize >= self.packets.len() {
                return false;
            }
            self.index = ts as usize;
            return true;
        }
        let idx = if backward {
            self.packets
                .partition_point(|p| p.pts <= ts)
                .saturating_sub(1)
        } else {
            self.packets.partition_point(|p| p.pts < ts)
        };
        self.index = idx;
        true
    }
}

/// C `strcmp()` view of packet data: compare up to the first NUL.
fn c_string(data: &[u8]) -> &[u8] {
    match data.iter().position(|&b| b == 0) {
        Some(nul) => &data[..nul],
        None => data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(pos: i64, pts: i64, duration: i64, data: &[u8]) -> RawEvent {
        RawEvent {
            pos,
            pts,
            duration,
            data: data.to_vec(),
            side_data: Vec::new(),
        }
    }

    fn drain(queue: &mut SubtitleQueue) -> Vec<(i64, i64, Vec<u8>)> {
        let mut out = Vec::new();
        while let Some(p) = queue.next_packet() {
            out.push((p.pts, p.duration, p.data.data().to_vec()));
        }
        out
    }

    #[test]
    fn sorts_by_pts_then_pos_and_fills_durations() {
        let mut q = SubtitleQueue::from_events(
            vec![
                event(10, 2000, -1, b"b"),
                event(30, 1000, -1, b"a"),
                event(20, 1000, 500, b"a2"),
            ],
            false,
        );
        assert_eq!(
            drain(&mut q),
            vec![
                (1000, 500, b"a2".to_vec()),
                (1000, 1000, b"a".to_vec()),
                (2000, -1, b"b".to_vec()),
            ]
        );
    }

    #[test]
    fn drops_exact_duplicates_unless_kept() {
        let events = vec![
            event(1, 100, 200, b"same"),
            event(2, 100, 200, b"same"),
            event(3, 100, 200, b"other"),
        ];
        let mut q = SubtitleQueue::from_events(events.clone(), false);
        assert_eq!(drain(&mut q).len(), 2);
        let mut q = SubtitleQueue::from_events(events, true);
        assert_eq!(drain(&mut q).len(), 3);
    }

    #[test]
    fn seek_by_timestamp_and_frame() {
        let mut q = SubtitleQueue::from_events(
            vec![
                event(1, 0, 100, b"a"),
                event(2, 100, 100, b"b"),
                event(3, 300, 100, b"c"),
            ],
            false,
        );
        assert!(q.seek(150, true, false));
        assert_eq!(q.next_packet().unwrap().pts, 100);
        assert!(q.seek(150, false, false));
        assert_eq!(q.next_packet().unwrap().pts, 300);
        assert!(q.seek(2, false, true));
        assert_eq!(q.next_packet().unwrap().pts, 300);
        assert!(!q.seek(7, false, true));
    }
}
