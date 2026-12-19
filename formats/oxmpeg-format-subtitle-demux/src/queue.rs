//! Shared subtitle event queue, mirroring `FFDemuxSubtitlesQueue` from
//! FFmpeg's `libavformat/subtitles.c`.
//!
//! Demuxers collect [`RawEvent`]s while parsing the header; the queue then
//! sorts them by `(pts, position)`, fills missing durations from the next
//! event and drops exact duplicates, exactly like
//! `ff_subtitles_queue_finalize()`.

use oxmpeg_core::packet::{Packet, PacketFlags};

/// One parsed subtitle event, before finalization.
pub(crate) struct RawEvent {
    /// Byte offset of the event in the input; the sort tie-breaker.
    pub pos: i64,
    pub pts: i64,
    /// `-1` when the format did not carry an end time.
    pub duration: i64,
    pub data: Vec<u8>,
}

/// A finalized list of packets served one by one.
pub(crate) struct SubtitleQueue {
    packets: Vec<Packet>,
    index: usize,
}

impl SubtitleQueue {
    pub(crate) fn empty() -> Self {
        Self {
            packets: Vec::new(),
            index: 0,
        }
    }

    /// Build the queue from raw events (`ff_subtitles_queue_finalize()`).
    pub(crate) fn from_events(mut events: Vec<RawEvent>, keep_duplicates: bool) -> Self {
        // qsort() by pts, then by byte position.
        events.sort_by(|a, b| a.pts.cmp(&b.pts).then(a.pos.cmp(&b.pos)));

        // Fill missing durations from the next event. The C guard
        // `next->pts - (uint64_t)cur->pts <= INT64_MAX` effectively skips
        // negative distances.
        for i in 0..events.len() {
            if events[i].duration < 0 && i + 1 < events.len() && events[i + 1].pts >= events[i].pts
            {
                events[i].duration = events[i + 1].pts - events[i].pts;
            }
        }

        if !keep_duplicates {
            // drop_dups(): keep the first event of each duplicate run.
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
                packet.stream_index = 0;
                packet.pts = event.pts;
                packet.dts = event.pts;
                packet.duration = event.duration;
                packet.pos = event.pos;
                packet.flags = PacketFlags::KEY;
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

    /// Move to the first packet that is not entirely before `ts`
    /// (a simplification of `ff_subtitles_queue_seek()` for one stream).
    pub(crate) fn seek(&mut self, ts: i64) -> bool {
        if self.packets.is_empty() {
            return false;
        }
        self.index = self
            .packets
            .iter()
            .position(|packet| packet.pts + packet.duration.max(0) > ts)
            .unwrap_or(self.packets.len());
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
        }
    }

    fn drain(queue: &mut SubtitleQueue) -> Vec<(i64, i64, Vec<u8>)> {
        let mut out = Vec::new();
        while let Some(packet) = queue.next_packet() {
            out.push((packet.pts, packet.duration, packet.data.data().to_vec()));
        }
        out
    }

    #[test]
    fn sorts_by_pts_then_pos_and_fills_durations() {
        let mut queue = SubtitleQueue::from_events(
            vec![
                event(10, 2000, -1, b"b"),
                event(30, 1000, -1, b"a"),
                event(20, 1000, 500, b"a2"),
            ],
            false,
        );
        assert_eq!(
            drain(&mut queue),
            vec![
                (1000, 500, b"a2".to_vec()),
                (1000, 1000, b"a".to_vec()),
                (2000, -1, b"b".to_vec()),
            ]
        );
    }

    #[test]
    fn drops_exact_duplicates_unless_kept() {
        let events = || {
            vec![
                event(1, 100, 200, b"same"),
                event(2, 100, 200, b"same"),
                event(3, 100, 200, b"other"),
            ]
        };
        let mut queue = SubtitleQueue::from_events(events(), false);
        assert_eq!(drain(&mut queue).len(), 2);
        let mut queue = SubtitleQueue::from_events(events(), true);
        assert_eq!(drain(&mut queue).len(), 3);
    }

    #[test]
    fn seeks_to_the_first_overlapping_packet() {
        let mut queue = SubtitleQueue::from_events(
            vec![
                event(1, 0, 100, b"a"),
                event(2, 100, 100, b"b"),
                event(3, 300, 100, b"c"),
            ],
            false,
        );
        // 150 ms falls inside b (100..200), so b is the first candidate.
        assert!(queue.seek(150));
        assert_eq!(queue.next_packet().unwrap().pts, 100);
        // 350 ms falls inside c (300..400).
        assert!(queue.seek(350));
        assert_eq!(queue.next_packet().unwrap().pts, 300);
        // Past the end nothing overlaps.
        assert!(queue.seek(500));
        assert!(queue.next_packet().is_none());
    }
}
