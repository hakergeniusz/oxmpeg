#![forbid(unsafe_code)]
//! MPEG-2 Transport Stream (aka DVB) demuxer.
//!
//! Ported from FFmpeg's `libavformat/mpegts.c` (with `mpegts.h`) with the same
//! architecture: 188-byte packet synchronisation, PSI section reassembly for
//! PAT/PMT/SDT/EIT, PID-to-stream mapping, and a PES assembly state machine
//! carrying PTS/DTS.
//!
//! Fibre to the home:
//!  - `constants.rs` - FFmpeg's TS constants copied verbatim
//!  - `section.rs` - PSI section reassembly and CRC
//!  - `eit.rs` - DVB Event Information Table (EPG) parsing
//!  - `pes.rs` - PES assembly and timestamp parsing
//!  - this file - TS packet handling, PAT/PMT/SDT/EIT callbacks, `Demuxer` trait

mod constants;
mod eit;
mod pes;
mod section;

use std::collections::{HashMap, HashSet, VecDeque};

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    Program, ProgramEvent, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{debug, trace, warn};

use constants::{
    SYNC_BYTE, TS_DVHS_PACKET_SIZE, TS_FEC_PACKET_SIZE, TS_PACKET_SIZE, descriptor, stream_type,
};
use eit::parse_eit_section;
use pes::PesContext;
use section::{SectionFilter, SectionKind, Table, TableAssembler, parse_section_header};

/// FFmpeg's `MpegTSContext::max_packet_size` default (204800).
const MAX_PACKET_SIZE: usize = 204800;
/// Number of TS packets to scan in `read_header()` looking for PAT/PMT.
const HEADER_SCAN_PACKETS: u64 = 20000;
/// `PROBE_PACKET_MAX_BUF` in FFmpeg `mpegts.c`.
const PROBE_PACKET_MAX_BUF: usize = 8192;
/// The 33-bit 90 kHz PCR base wraps every 2^33 ticks (about 26.5 hours).
const PCR_MODULUS: i64 = 1 << 33;
/// Packets read while looking for a PCR anchor.
const PCR_SCAN_PACKETS: u64 = 8192;
/// Largest backward window probed for the PCR near EOF.
const PCR_BACKWARD_MAX_WINDOW: u64 = 8 << 20;
/// Seconds of data scanned before the PCR estimate to absorb the mux delay
/// between PCR and PTS.
const PCR_SEEK_MARGIN: f64 = 3.0;

/// `MpegTSContext` in FFmpeg `mpegts.c`, reduced to the state required by
/// the synchronous `Demuxer` trait.
struct MpegTsDemuxer {
    /// Raw packet size, including FEC if present.
    raw_packet_size: usize,
    streams: Vec<Stream>,
    /// Elementary PID -> stream index.
    pid_to_stream: HashMap<u16, usize>,
    /// Stream index -> elementary PID.
    stream_to_pid: Vec<u16>,
    /// PMT PIDs advertised by the PAT.
    pmt_pids: Vec<u16>,
    /// Programs declared by the PAT, enriched by their PMT.
    programs: Vec<Program>,
    /// EPG events parsed from EIT sections, one per service/event id.
    program_events: Vec<ProgramEvent>,
    pes: HashMap<u16, PesContext>,
    sections: HashMap<u16, SectionFilter>,
    /// Multi-section PAT/PMT tables being reassembled, per PSI PID.
    tables: HashMap<u16, TableAssembler>,
    pending_packets: VecDeque<Packet>,
    last_cc: [i8; constants::NB_PID_MAX],
    /// PCR PID advertised by the PMT (`0x1fff` means none). `-1` accepts a
    /// PCR on any PID, like FFmpeg's `pcr_pid == -1` filter rule.
    pcr_pid: i32,
    header_read: bool,
    last_pos: u64,
}

impl MpegTsDemuxer {
    fn new() -> Self {
        Self {
            raw_packet_size: TS_PACKET_SIZE,
            streams: Vec::new(),
            pid_to_stream: HashMap::new(),
            stream_to_pid: Vec::new(),
            pmt_pids: Vec::new(),
            programs: Vec::new(),
            program_events: Vec::new(),
            pes: HashMap::new(),
            sections: HashMap::new(),
            tables: HashMap::new(),
            pending_packets: VecDeque::new(),
            last_cc: [-1; constants::NB_PID_MAX],
            pcr_pid: -1,
            header_read: false,
            last_pos: 0,
        }
    }

    /// Read one raw TS packet (skipping FEC/DVHS trailers), resynchronising on
    /// `SYNC_BYTE` if the stream is misaligned. Returns the packet and its
    /// byte offset in the stream.
    fn read_ts_packet(&self, io: &mut BufferedIo) -> Result<Option<(Vec<u8>, u64)>> {
        let size = self.raw_packet_size;
        let data = io.read_up_to(size)?;
        if data.len() < size {
            // FFmpeg's read_packet() returns AVERROR_EOF on a short read.
            return Ok(None);
        }
        let end = io.tell()?;
        let pos = end.saturating_sub(size as u64);
        if data[0] == SYNC_BYTE {
            return Ok(Some((data, pos)));
        }

        // mpegts_resync(): look for the next sync byte.
        for _ in 0..constants::MAX_RESYNC_SIZE {
            let byte = match io.read_u8() {
                Ok(b) => b,
                Err(Error::Eof) => return Ok(None),
                Err(e) => return Err(e),
            };
            if byte == SYNC_BYTE {
                let mut packet = Vec::with_capacity(size);
                packet.push(byte);
                let rest = io.read_up_to(size - 1)?;
                if rest.len() < size - 1 {
                    return Ok(None);
                }
                packet.extend_from_slice(&rest);
                let end = io.tell()?;
                return Ok(Some((packet, end.saturating_sub(size as u64))));
            }
        }
        Err(Error::InvalidData)
    }

    /// `handle_packet()` in FFmpeg `mpegts.c`. `header_scan` is true while
    /// reading the initial scan: PES payloads are discarded there (FFmpeg has
    /// `ts->pkt == NULL` while scanning), but PSI sections are processed.
    fn handle_packet(&mut self, packet: &[u8], pos: u64, header_scan: bool) -> Result<()> {
        if packet.len() < TS_PACKET_SIZE {
            return Ok(());
        }
        let pid = ((u16::from(packet[1]) & 0x1f) << 8) | u16::from(packet[2]);
        let is_start = packet[1] & 0x40 != 0;
        let afc = (packet[3] >> 4) & 3;
        if afc == 0 {
            /* reserved value */
            return Ok(());
        }
        let has_adaptation = afc & 2 != 0;
        let has_payload = afc & 1 != 0;
        let is_discontinuity = has_adaptation
            && packet.get(4).copied().unwrap_or(0) != 0
            && packet.get(5).copied().unwrap_or(0) & 0x80 != 0;

        /* continuity check (currently not used except to mark corrupt) */
        let cc = i32::from(packet[3] & 0x0f);
        let last = i32::from(self.last_cc[pid as usize]);
        let expected_cc = if has_payload { (last + 1) & 0x0f } else { last };
        let cc_ok = pid == constants::NULL_PID || is_discontinuity || last < 0 || expected_cc == cc;
        self.last_cc[pid as usize] = cc as i8;
        if (!cc_ok || packet[1] & 0x80 != 0)
            && let Some(pes) = self.pes.get_mut(&pid)
        {
            pes.flags |= oxmpeg_core::packet::PacketFlags::CORRUPT;
        }

        let mut p = 4usize;
        if has_adaptation {
            if p >= packet.len() {
                return Ok(());
            }
            let af_len = packet[p] as usize;
            p += af_len + 1;
        }
        if p >= TS_PACKET_SIZE || !has_payload {
            return Ok(());
        }
        let payload = &packet[p..TS_PACKET_SIZE];
        let pes_pos = pos as i64 - self.raw_packet_size as i64;

        if self.sections.contains_key(&pid) {
            let mut sections = Vec::new();
            {
                let filter = self.sections.get_mut(&pid).unwrap();
                if is_start {
                    /* pointer field present */
                    let len = *payload.first().unwrap_or(&0) as usize;
                    if len > payload.len() - 1 {
                        return Ok(());
                    }
                    if len > 0 && cc_ok {
                        sections.extend(filter.write_data(&payload[1..1 + len], false));
                    }
                    if payload.len() > 1 + len && cc_ok {
                        sections.extend(filter.write_data(&payload[1 + len..], true));
                    }
                } else if cc_ok {
                    sections.extend(filter.write_data(payload, false));
                }
            }
            for section in sections {
                self.dispatch_section(pid, section);
            }
        } else if !header_scan && let Some(pes) = self.pes.get_mut(&pid) {
            for pkt in pes.push_data(payload, is_start, pes_pos, MAX_PACKET_SIZE) {
                self.pending_packets.push_back(pkt);
            }
        }
        Ok(())
    }

    /// Route a complete PSI section to the PAT, PMT or SDT callback.
    ///
    /// Like FFmpeg's `pat_cb()`/`pmt_cb()`/`sdt_cb()`, the table id and
    /// `current_next_indicator` are checked before `skip_identical()`. PAT and
    /// PMT sections are not applied on their own: they are first reassembled
    /// into a complete table (ISO/IEC 13818-1 2.4.4) so a table split over
    /// several sections is handled as a whole and a version change is
    /// noticed.
    fn dispatch_section(&mut self, pid: u16, section: Vec<u8>) {
        let Some(h) = parse_section_header(&section) else {
            return;
        };
        let Some(filter) = self.sections.get_mut(&pid) else {
            return;
        };
        let kind = filter.kind;
        // EIT spans a range of table ids (0x4e..=0x6f) and validates its own
        // header in handle_eit(), so only the single-tid kinds are gated here.
        let expected_tid = match kind {
            SectionKind::Pat => Some(constants::PAT_TID),
            SectionKind::Pmt => Some(constants::PMT_TID),
            SectionKind::Sdt => Some(constants::SDT_TID),
            SectionKind::Eit => None,
        };
        if let Some(tid) = expected_tid
            && (h.tid != tid || h.current_next == 0)
        {
            return;
        }
        let Some(tail) = section
            .len()
            .checked_sub(4)
            .and_then(|i| section.get(i..i + 4))
        else {
            return;
        };
        let crc = u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]);
        if filter.skip_identical(h.version, crc) {
            return;
        }
        match kind {
            SectionKind::Pat | SectionKind::Pmt => {
                let Some(table) = self.tables.entry(pid).or_default().push(&h, &section) else {
                    return;
                };
                match kind {
                    SectionKind::Pat => self.handle_pat_table(&table),
                    SectionKind::Pmt => self.handle_pmt_table(&table),
                    SectionKind::Sdt | SectionKind::Eit => {
                        debug!(?kind, pid, "unexpected reassembled PSI table kind");
                    }
                }
            }
            SectionKind::Sdt => self.handle_sdt(&h, &section),
            SectionKind::Eit => self.handle_eit(&h, &section),
        }
    }

    /// Forget PSI state after a seek: FFmpeg's `handle_packets()` resets the
    /// last section version of every filter and the continuity counters, and
    /// a partially reassembled multi-section table is no longer trustworthy.
    fn reset_psi(&mut self) {
        for filter in self.sections.values_mut() {
            filter.reset();
        }
        for table in self.tables.values_mut() {
            table.reset();
        }
        self.last_cc = [-1; constants::NB_PID_MAX];
    }

    /// The program with the given service id, created on first sight like
    /// FFmpeg's `av_new_program()`. The PAT and the SDT both report services
    /// by id and may arrive in either order.
    fn program_mut(&mut self, sid: u16) -> &mut Program {
        if let Some(idx) = self.programs.iter().position(|p| p.id == u32::from(sid)) {
            return &mut self.programs[idx];
        }
        self.programs.push(Program {
            id: u32::from(sid),
            program_num: 0,
            pmt_pid: 0,
            pcr_pid: 0,
            stream_indices: Vec::new(),
            metadata: Metadata::new(),
        });
        self.programs.last_mut().unwrap()
    }

    /// `pat_cb()` in FFmpeg `mpegts.c`, applied once per complete PAT table.
    ///
    /// All sections of a multi-section table contribute program entries. A
    /// `version_number` change is authoritative: the PMT PID list is rebuilt
    /// and programs the new version no longer advertises lose their stream
    /// indices (FFmpeg's `clear_avprogram()`), so a remapped service does not
    /// keep the old PMT's streams.
    fn handle_pat_table(&mut self, table: &Table) {
        let Some(h) = parse_section_header(&table.sections[0]) else {
            return;
        };
        if h.tid != constants::PAT_TID || h.current_next == 0 {
            return;
        }
        let mut entries: Vec<(u16, u16)> = Vec::new();
        for section in &table.sections {
            let end = section.len() - 4;
            let mut p = 8usize;
            while p + 4 <= end {
                let sid = u16::from_be_bytes([section[p], section[p + 1]]);
                let pmt_pid = u16::from_be_bytes([section[p + 2], section[p + 3]]) & 0x1fff;
                p += 4;
                if pmt_pid <= 0x000f || pmt_pid == constants::NULL_PID {
                    warn!(sid, pmt_pid, "Ignoring invalid PAT entry");
                    continue;
                }
                if sid == 0x0000 {
                    /* NIT info */
                    continue;
                }
                entries.push((sid, pmt_pid));
            }
        }

        if table.version_changed {
            let new_pmt_pids: HashSet<u16> = entries.iter().map(|&(_, pid)| pid).collect();
            let stale_pmt_pids: HashSet<u16> = self
                .pmt_pids
                .iter()
                .copied()
                .filter(|pid| !new_pmt_pids.contains(pid))
                .collect();
            // Drop PMT filters/tables for PIDs no longer advertised by the PAT.
            self.sections.retain(|pid, filter| {
                !(filter.kind == SectionKind::Pmt && stale_pmt_pids.contains(pid))
            });
            self.tables.retain(|pid, _| !stale_pmt_pids.contains(pid));
            self.pmt_pids.clear();
            for program in &mut self.programs {
                if !entries.iter().any(|&(sid, _)| u32::from(sid) == program.id) {
                    program.stream_indices.clear();
                }
            }
        }

        for (sid, pmt_pid) in entries {
            trace!(sid, pmt_pid, "PAT entry");
            // FFmpeg's av_new_program(): one AVProgram per PAT program number.
            let program = self.program_mut(sid);
            program.program_num = u32::from(sid);
            program.pmt_pid = pmt_pid;
            self.sections
                .entry(pmt_pid)
                .or_insert_with(|| SectionFilter::new(SectionKind::Pmt, true));
            if !self.pmt_pids.contains(&pmt_pid) {
                self.pmt_pids.push(pmt_pid);
            }
        }
    }

    /// `pmt_cb()` in FFmpeg `mpegts.c`, applied once per complete PMT table.
    ///
    /// Section 0 carries the PCR PID and the program descriptors; the
    /// elementary stream loop may span every section. A `version_number`
    /// change drops the program's previous stream list first (FFmpeg's
    /// `clear_program()`), so removed streams do not linger in the program.
    fn handle_pmt_table(&mut self, table: &Table) {
        let Some(h) = parse_section_header(&table.sections[0]) else {
            return;
        };
        if h.tid != constants::PMT_TID || h.current_next == 0 {
            return;
        }
        let Some((pcr_pid, prog_reg_desc)) = pmt_program_info(&table.sections[0]) else {
            return;
        };
        // FFmpeg's update_av_program_info() + clear_avprogram() +
        // clear_program(): the program was created by the PAT, and every PMT
        // application rebuilds its stream list from scratch. Reassembling the
        // whole table first keeps the list complete for multi-section PMTs.
        if let Some(program) = self.programs.iter_mut().find(|pr| pr.id == u32::from(h.id)) {
            program.pcr_pid = pcr_pid;
            program.stream_indices.clear();
        }
        // 0x1fff means "no PCR in this program"; keep the previous PID then.
        if pcr_pid != constants::NULL_PID {
            self.pcr_pid = i32::from(pcr_pid);
        }
        for section in &table.sections {
            for (stream_type, es_pid, es_reg_desc, language, desc_codec) in pmt_es_entries(section)
            {
                let (mut codec_id, mut media_type) =
                    stream_type_to_codec(stream_type, prog_reg_desc, es_reg_desc);
                // FFmpeg's ff_parse_mpeg2_descriptor() fills the codec from the
                // descriptor table only while the stream type left it unknown.
                if codec_id == CodecId::None
                    && let Some((desc_codec_id, desc_media_type)) = desc_codec
                {
                    codec_id = desc_codec_id;
                    media_type = desc_media_type;
                }
                if codec_id == CodecId::None {
                    trace!(stream_type, es_pid, "skipping unknown stream type");
                    continue;
                }

                // Re-visiting a PMT (the header scan and then normal playback
                // both read it) must not duplicate streams.
                let stream_index = if let Some(&idx) = self.pid_to_stream.get(&es_pid) {
                    idx
                } else {
                    let mut params = CodecParameters::new(codec_id, media_type);
                    params.codec_tag = u32::from(stream_type);
                    params.time_base = Rational::new(1, 90000);
                    if media_type == MediaType::Video {
                        params.pixel_format = PixelFormat::Yuv420p;
                    }
                    let mut stream = Stream::new(self.streams.len(), params);
                    stream.time_base = Rational::new(1, 90000);
                    if let Some(lang) = language {
                        stream.metadata.set("language", lang);
                    }
                    let idx = self.streams.len();
                    self.streams.push(stream);
                    self.pid_to_stream.insert(es_pid, idx);
                    self.stream_to_pid.push(es_pid);
                    self.pes.insert(es_pid, PesContext::new(Some(idx)));
                    debug!(es_pid, idx, ?codec_id, "new MPEG-TS stream");
                    idx
                };
                // A PMT version change can update the stream type of an existing PID.
                if let Some(stream) = self.streams.get_mut(stream_index) {
                    stream.codec_params.codec_id = codec_id;
                    stream.codec_params.media_type = media_type;
                }
                // FFmpeg's av_program_add_stream_index().
                if let Some(program) = self.programs.iter_mut().find(|pr| pr.id == u32::from(h.id))
                    && !program.stream_indices.contains(&stream_index)
                {
                    program.stream_indices.push(stream_index);
                }
            }
        }
    }

    /// `sdt_cb()` in FFmpeg `mpegts.c`: the service descriptor of each SDT
    /// entry names a service; store it on the matching program.
    fn handle_sdt(&mut self, h: &section::SectionHeader, section: &[u8]) {
        if h.tid != constants::SDT_TID || h.current_next == 0 {
            return;
        }
        let end = section.len() - 4;
        let mut p = 8usize;
        // original_network_id + reserved_future_use byte.
        if p + 3 > end {
            return;
        }
        p += 3;
        while p + 5 <= end {
            let sid = u16::from_be_bytes([section[p], section[p + 1]]);
            p += 2;
            p += 1; // reserved bits + running_status + free_ca_mode
            let desc_list_len = u16::from_be_bytes([section[p], section[p + 1]]) as usize & 0x0fff;
            p += 2;
            // FFmpeg breaks out of the service loop when the descriptor
            // list overruns the section.
            let Some(desc_list_end) = p.checked_add(desc_list_len).filter(|&e| e <= end) else {
                break;
            };
            while p + 2 <= desc_list_end {
                let tag = section[p];
                let len = section[p + 1] as usize;
                p += 2;
                if p + len > desc_list_end {
                    break;
                }
                if tag == descriptor::SERVICE {
                    let mut dp = p;
                    let desc_end = p + len;
                    let mut service_type = 0u8;
                    if dp < desc_end {
                        service_type = section[dp];
                        dp += 1;
                    }
                    let provider = getstr8(section, &mut dp, desc_end);
                    let name = getstr8(section, &mut dp, desc_end);
                    if let Some(name) = name {
                        let program = self.program_mut(sid);
                        program.metadata.set("service_name", name);
                        if let Some(provider) = provider {
                            program.metadata.set("service_provider", provider);
                        }
                        program
                            .metadata
                            .set("service_type", service_type.to_string());
                    }
                }
                p += len;
            }
            p = desc_list_end;
        }
    }

    /// `eit_cb()` in FFmpeg `mpegts.c`, extended to parse the events FFmpeg
    /// forwards as EPG data. Table ids 0x4E..=0x6F cover present/following
    /// and schedule, for the actual transport stream and for others.
    fn handle_eit(&mut self, h: &section::SectionHeader, section: &[u8]) {
        if !(constants::EIT_TID..=constants::OEITS_END_TID).contains(&h.tid) || h.current_next == 0
        {
            return;
        }
        for event in parse_eit_section(section) {
            self.absorb_event(event);
        }
    }

    /// Keep one event per (service id, event id): present/following and
    /// schedule sections repeat the same events, and their descriptors may
    /// arrive split. A different start time replaces the old entry, otherwise
    /// the newly known fields are merged in.
    fn absorb_event(&mut self, event: ProgramEvent) {
        let Some(existing) = self
            .program_events
            .iter_mut()
            .find(|e| e.service_id == event.service_id && e.event_id == event.event_id)
        else {
            trace!(
                service_id = event.service_id,
                event_id = event.event_id,
                "EIT event"
            );
            self.program_events.push(event);
            return;
        };
        if existing.start_time != event.start_time {
            *existing = event;
            return;
        }
        existing.running_status = event.running_status;
        if event.duration != 0 {
            existing.duration = event.duration;
        }
        if event.title.is_some() {
            existing.title = event.title;
        }
        if event.description.is_some() {
            existing.description = event.description;
        }
        if event.extended_description.is_some() {
            existing.extended_description = event.extended_description;
        }
        if event.content_genre.is_some() {
            existing.content_genre = event.content_genre;
        }
    }

    /// Flush partial PES payloads after a seek (FFmpeg `handle_packets()`).
    fn flush_pes(&mut self) {
        for pes in self.pes.values_mut() {
            pes.flush();
        }
    }

    /// Whether `packet` carries the PCR of the program clock selected by the
    /// PMT. With no PMT-declared PCR PID, any PCR is accepted, like FFmpeg's
    /// `pcr_pid == -1` filter rule.
    fn is_pcr_pid(&self, packet: &[u8]) -> bool {
        if self.pcr_pid < 0 {
            return true;
        }
        let pid = ((u16::from(packet[1]) & 0x1f) << 8) | u16::from(packet[2]);
        i32::from(pid) == self.pcr_pid
    }

    /// Scan TS packets forward from `pos` for the first PCR on the PCR PID.
    /// Returns the packet's byte position and the 90 kHz PCR base.
    fn find_pcr_forward(
        &self,
        io: &mut BufferedIo,
        pos: u64,
        end: u64,
        max_packets: u64,
    ) -> Result<Option<(u64, i64)>> {
        io.seek(pos)?;
        for _ in 0..max_packets {
            let Some((packet, packet_pos)) = self.read_ts_packet(io)? else {
                return Ok(None);
            };
            if packet_pos >= end {
                return Ok(None);
            }
            if self.is_pcr_pid(&packet)
                && let Some(pcr) = parse_pcr(&packet)
            {
                return Ok(Some((packet_pos, pcr)));
            }
        }
        Ok(None)
    }

    /// Scan backward from EOF in doubling windows for the last PCR.
    fn find_pcr_backward(&self, io: &mut BufferedIo, size: u64) -> Result<Option<(u64, i64)>> {
        let mut window = 1u64 << 17;
        loop {
            let start = size.saturating_sub(window);
            io.seek(start)?;
            let mut last = None;
            while let Some((packet, packet_pos)) = self.read_ts_packet(io)? {
                if packet_pos >= size {
                    break;
                }
                if self.is_pcr_pid(&packet)
                    && let Some(pcr) = parse_pcr(&packet)
                {
                    last = Some((packet_pos, pcr));
                }
            }
            if last.is_some() || start == 0 || window >= PCR_BACKWARD_MAX_WINDOW {
                return Ok(last);
            }
            window *= 2;
        }
    }

    /// Estimate the byte position of `target` (90 kHz) from the PCR-to-byte
    /// ratio between the first and the last PCR of the stream, refining the
    /// position by interpolation. This is the fast jump behind FFmpeg's
    /// `mpegts_get_pcr()` timestamp probe used by `ff_seek_frame_binary()`,
    /// without its binary search: the caller scans PES headers from here.
    fn pcr_estimate(&self, io: &mut BufferedIo, target: i64) -> Result<PcrEstimate> {
        let none = PcrEstimate {
            pos: 0,
            bytes_per_tick: 0.0,
        };
        let size = io.size().unwrap_or(0);
        if size == 0 {
            return Ok(none);
        }
        let raw = self.raw_packet_size as u64;
        let Some((pos_lo, pcr_lo)) = self.find_pcr_forward(io, 0, size, PCR_SCAN_PACKETS)? else {
            return Ok(none);
        };
        // Before the first PCR there is nothing to interpolate against.
        if target <= pcr_lo {
            return Ok(none);
        }
        let Some((pos_hi, pcr_hi_raw)) = self.find_pcr_backward(io, size)? else {
            return Ok(PcrEstimate {
                pos: pos_lo,
                bytes_per_tick: 0.0,
            });
        };
        if pos_hi <= pos_lo {
            return Ok(PcrEstimate {
                pos: pos_lo,
                bytes_per_tick: 0.0,
            });
        }
        let mut lo = (pos_lo, pcr_lo);
        let mut hi = (pos_hi, unwrap_pcr(pcr_hi_raw, pcr_lo));
        if hi.1 <= lo.1 {
            return Ok(PcrEstimate {
                pos: lo.0,
                bytes_per_tick: 0.0,
            });
        }
        // Past the last PCR: anchor on it, the PES scan will run to EOF.
        if target >= hi.1 {
            return Ok(PcrEstimate {
                pos: hi.0,
                bytes_per_tick: (hi.0 - lo.0) as f64 / (hi.1 - lo.1) as f64,
            });
        }
        for _ in 0..8 {
            if hi.0 <= lo.0 + raw || hi.1 <= lo.1 {
                break;
            }
            let want = (target - lo.1) as i128;
            let span_pos = (hi.0 - lo.0) as i128;
            let span_pcr = (hi.1 - lo.1) as i128;
            let mut pos = (lo.0 as i128 + want * span_pos / span_pcr) as u64;
            pos = pos.clamp(lo.0 + raw, hi.0);
            pos -= pos % raw;
            if pos <= lo.0 {
                pos = lo.0 + raw;
            }
            let Some((probe_pos, probe_raw)) =
                self.find_pcr_forward(io, pos, hi.0, PCR_SCAN_PACKETS)?
            else {
                break;
            };
            // Unwrap against the middle of the bracket so a PCR wrap between
            // lo and hi maps onto one monotonic epoch.
            let probe = unwrap_pcr(probe_raw, lo.1 + (hi.1 - lo.1) / 2);
            trace!(
                probe_pos,
                probe,
                lo_pos = lo.0,
                lo_pcr = lo.1,
                hi_pos = hi.0,
                hi_pcr = hi.1,
                "PCR seek probe"
            );
            if probe <= target {
                if probe <= lo.1 {
                    break;
                }
                lo = (probe_pos, probe);
            } else {
                if probe >= hi.1 {
                    break;
                }
                hi = (probe_pos, probe);
            }
            if hi.0 - lo.0 <= raw * 256 {
                break;
            }
        }
        Ok(PcrEstimate {
            pos: lo.0,
            bytes_per_tick: if hi.1 > lo.1 {
                (hi.0 - lo.0) as f64 / (hi.1 - lo.1) as f64
            } else {
                0.0
            },
        })
    }

    /// Scan the PES packets of `stream_index` from `start` and pick a landing
    /// position for `target` (90 kHz): the last PES start at or before the
    /// target when it is within a second, otherwise the first one at or after.
    fn scan_for_pes(
        &self,
        io: &mut BufferedIo,
        stream_index: usize,
        target: i64,
        start: u64,
    ) -> Result<Option<(u64, i64)>> {
        let pid = self.stream_to_pid[stream_index];
        io.seek(start)?;
        let mut scanner = PesContext::new(Some(stream_index));
        let mut before: Option<(u64, i64)> = None;
        while let Some((packet, packet_pos)) = self.read_ts_packet(io)? {
            let packet_pid = ((u16::from(packet[1]) & 0x1f) << 8) | u16::from(packet[2]);
            if packet_pid != pid {
                continue;
            }
            let afc = (packet[3] >> 4) & 3;
            if afc & 1 == 0 {
                continue;
            }
            let mut p = 4usize;
            if afc & 2 != 0 {
                p += packet.get(4).copied().unwrap_or(0) as usize + 1;
            }
            if p >= TS_PACKET_SIZE {
                continue;
            }
            let is_start = packet[1] & 0x40 != 0;
            for pkt in scanner.push_data(
                &packet[p..TS_PACKET_SIZE],
                is_start,
                packet_pos as i64,
                MAX_PACKET_SIZE,
            ) {
                if pkt.pts == oxmpeg_core::timestamp::NOPTS_VALUE {
                    continue;
                }
                let pos = pkt.pos.max(0) as u64;
                if pkt.pts >= target {
                    // Overshooting by more than a second means the PES just
                    // before the target is the safer landing (PCR trails PTS
                    // by the mux delay, so the estimate can start late).
                    if let Some((before_pos, before_pts)) = before
                        && pkt.pts - target > 90000
                        && target - before_pts <= 90000
                    {
                        return Ok(Some((before_pos, before_pts)));
                    }
                    return Ok(Some((pos, pkt.pts)));
                }
                before = Some((pos, pkt.pts));
            }
        }
        Ok(before)
    }

    /// Reset parser state after an arbitrary seek, mirroring FFmpeg's
    /// `handle_packets()` seek detection: PES buffers are flushed, continuity
    /// counters restart, and PSI filters forget their last section version so
    /// repeated tables are processed again.
    fn reset_after_seek(&mut self, io: &mut BufferedIo) -> Result<()> {
        self.flush_pes();
        self.pending_packets.clear();
        self.reset_psi();
        self.last_pos = io.tell()?;
        Ok(())
    }
}

/// Byte-position estimate for a timestamp seek, derived from the PCR clock.
struct PcrEstimate {
    /// Byte position of a PCR at or before the target timestamp.
    pos: u64,
    /// Measured bytes per 90 kHz tick around the target (0 when unknown).
    bytes_per_tick: f64,
}

/// `parse_pcr()` in FFmpeg `mpegts.c`: the 33-bit 90 kHz PCR base carried by
/// the adaptation field, or `None` when the packet has no PCR.
fn parse_pcr(packet: &[u8]) -> Option<i64> {
    let afc = (packet[3] >> 4) & 3;
    if afc & 2 == 0 {
        return None;
    }
    let af_len = *packet.get(4)? as usize;
    if af_len < 7 {
        return None;
    }
    let flags = *packet.get(5)?;
    if flags & 0x10 == 0 {
        return None;
    }
    Some(
        (i64::from(packet[6]) << 25)
            | (i64::from(packet[7]) << 17)
            | (i64::from(packet[8]) << 9)
            | (i64::from(packet[9]) << 1)
            | (i64::from(packet[10]) >> 7),
    )
}

/// Map a 33-bit PCR onto the epoch nearest `reference`, so one PCR wrap
/// between two probe points still yields monotonic values.
fn unwrap_pcr(pcr: i64, reference: i64) -> i64 {
    let mut v = pcr;
    while v < reference - PCR_MODULUS / 2 {
        v += PCR_MODULUS;
    }
    while v > reference + PCR_MODULUS / 2 {
        v -= PCR_MODULUS;
    }
    v
}

/// `getstr8()` in FFmpeg `mpegts.c`: read one length-prefixed DVB string.
/// `p` advances past the string; `None` means the length overruns `end`.
fn getstr8(section: &[u8], p: &mut usize, end: usize) -> Option<String> {
    let len = *section.get(*p)? as usize;
    *p += 1;
    if len > end.checked_sub(*p)? {
        return None;
    }
    let bytes = &section[*p..*p + len];
    *p += len;
    Some(decode_dvb_string(bytes))
}

/// Decode a DVB string to UTF-8. `0x15` marks UTF-8 and
/// `0x10 0x00 0x0n` selects ISO-8859-n; DVB's default is ISO-6937. Only the
/// UTF-8 marker is decoded exactly; the single-byte encodings are mapped
/// byte-for-byte (identical to ASCII and exact for ISO-8859-1/15).
fn decode_dvb_string(bytes: &[u8]) -> String {
    match bytes {
        [0x15, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        [0x10, 0x00, n, rest @ ..] if (0x01..=0x0f).contains(n) => {
            rest.iter().map(|&b| char::from(b)).collect()
        }
        _ => bytes.iter().map(|&b| char::from(b)).collect(),
    }
}

/// Program-level fields of a PMT section: `(PCR PID, program registration
/// descriptor)`. `section` includes the trailing CRC.
fn pmt_program_info(section: &[u8]) -> Option<(u16, u32)> {
    let end = section.len().checked_sub(4)?;
    let mut p = 8usize;
    if p + 2 > end {
        return None;
    }
    let pcr_pid = u16::from_be_bytes([section[p], section[p + 1]]) & 0x1fff;
    p += 2;
    if p + 2 > end {
        return None;
    }
    let program_info_length = u16::from_be_bytes([section[p], section[p + 1]]) as usize & 0xfff;
    p += 2;
    let program_desc_end = (p + program_info_length).min(end);
    let mut prog_reg_desc = 0u32;
    while p + 2 <= program_desc_end {
        let tag = section[p];
        let len = section[p + 1] as usize;
        p += 2;
        if p + len > program_desc_end {
            break;
        }
        if tag == descriptor::REGISTRATION && len >= 4 {
            prog_reg_desc = u32::from_le_bytes(section[p..p + 4].try_into().unwrap());
        }
        p += len;
    }
    Some((pcr_pid, prog_reg_desc))
}

/// One entry of a PMT elementary stream loop: `(stream_type, ES PID, ES
/// registration descriptor, language, descriptor-derived codec)`.
type PmtEsEntry = (u8, u16, u32, Option<String>, Option<(CodecId, MediaType)>);

/// The elementary stream loop of one PMT section, as `(stream_type, ES PID,
/// ES registration descriptor, language)`. Every PMT section repeats the
/// PCR PID and program descriptor fields; they are skipped here because only
/// section 0 carries meaningful values (`pmt_program_info`).
fn pmt_es_entries(section: &[u8]) -> Vec<PmtEsEntry> {
    let Some(end) = section.len().checked_sub(4) else {
        return Vec::new();
    };
    let mut p = 8usize;
    if p + 2 > end {
        return Vec::new();
    }
    p += 2; // PCR PID
    if p + 2 > end {
        return Vec::new();
    }
    let program_info_length = u16::from_be_bytes([section[p], section[p + 1]]) as usize & 0xfff;
    p += 2;
    p = (p + program_info_length).min(end);

    let mut entries = Vec::new();
    while p + 5 <= end {
        let stream_type = section[p];
        let es_pid = u16::from_be_bytes([section[p + 1], section[p + 2]]) & 0x1fff;
        let es_info_len = u16::from_be_bytes([section[p + 3], section[p + 4]]) as usize & 0xfff;
        p += 5;
        let desc_end = (p + es_info_len).min(end);
        let mut es_reg_desc = 0u32;
        let mut language = None;
        let mut desc_codec = None;
        let mut dp = p;
        while dp + 2 <= desc_end {
            let tag = section[dp];
            let len = section[dp + 1] as usize;
            dp += 2;
            if dp + len > desc_end {
                break;
            }
            if tag == descriptor::REGISTRATION && len >= 4 {
                es_reg_desc = u32::from_le_bytes(section[dp..dp + 4].try_into().unwrap());
            } else if tag == descriptor::ISO_639_LANGUAGE && len >= 3 {
                language = Some(
                    section[dp..dp + 3]
                        .iter()
                        .map(|&b| if b.is_ascii_graphic() { b as char } else { '?' })
                        .collect::<String>(),
                );
            } else if let Some(codec) = descriptor_codec(tag) {
                desc_codec = Some(codec);
            }
            dp += len;
        }
        p = desc_end;
        entries.push((stream_type, es_pid, es_reg_desc, language, desc_codec));
    }
    entries
}

/// `mpegts_find_stream_type()` / `mpegts_set_stream_info()` in FFmpeg
/// `mpegts.c`, extended with AV1 signalled via a registration descriptor
/// (DVB "AV01" on a private-data stream).
fn stream_type_to_codec(
    stream_type: u8,
    prog_reg_desc: u32,
    es_reg_desc: u32,
) -> (CodecId, MediaType) {
    let reg_desc = if es_reg_desc != 0 {
        es_reg_desc
    } else {
        prog_reg_desc
    };
    // FFmpeg's REGD_types[] in `mpegts.c`, matched with AV_RL32 (little endian).
    let av1_reg = u32::from_le_bytes(*b"AV01");
    let opus_reg = u32::from_le_bytes(*b"Opus");
    let ac3_reg = u32::from_le_bytes(*b"AC-3");
    // `mpegts_set_stream_info()` consults HDMV_types[] only when the
    // *program* registration descriptor is "HDMV" or "HDPR".
    let is_hdmv = prog_reg_desc == u32::from_le_bytes(*b"HDMV")
        || prog_reg_desc == u32::from_le_bytes(*b"HDPR");
    match stream_type {
        stream_type::VIDEO_MPEG1 | stream_type::VIDEO_MPEG2 => {
            (CodecId::Mpeg2video, MediaType::Video)
        }
        stream_type::AUDIO_MPEG1 | stream_type::AUDIO_MPEG2 => (CodecId::Mp3, MediaType::Audio),
        stream_type::AUDIO_AAC
        | stream_type::AUDIO_MPEG4
        | stream_type::AUDIO_AAC_LATM
        | stream_type::HLS_SE_AUDIO_AAC => (CodecId::Aac, MediaType::Audio),
        stream_type::VIDEO_H264 | stream_type::VIDEO_MVC | stream_type::HLS_SE_VIDEO_H264 => {
            (CodecId::H264, MediaType::Video)
        }
        stream_type::VIDEO_HEVC => (CodecId::Hevc, MediaType::Video),
        stream_type::VIDEO_MPEG4 => (CodecId::Mpeg4, MediaType::Video),
        stream_type::ATSC_AUDIO_AC3 | stream_type::HLS_SE_AUDIO_AC3 => {
            (CodecId::Ac3, MediaType::Audio)
        }
        stream_type::ATSC_AUDIO_EAC3 | stream_type::HLS_SE_AUDIO_EAC3 => {
            (CodecId::Eac3, MediaType::Audio)
        }
        stream_type::PRIVATE_DATA if reg_desc == av1_reg => (CodecId::Av1, MediaType::Video),
        stream_type::PRIVATE_DATA if reg_desc == opus_reg => (CodecId::Opus, MediaType::Audio),
        stream_type::PRIVATE_DATA if reg_desc == ac3_reg => (CodecId::Ac3, MediaType::Audio),
        stream_type::BLURAY_SUBTITLE_PGS if is_hdmv => (CodecId::SubPgs, MediaType::Subtitle),
        stream_type::BLURAY_SUBTITLE_TEXT if is_hdmv => (CodecId::SubHdmvText, MediaType::Subtitle),
        _ => (CodecId::None, MediaType::Data),
    }
}

/// Codec announced by an elementary-stream descriptor: FFmpeg's `DESC_types[]`
/// in `mpegts.c` (DVB AC-3 0x6a, enhanced AC-3 0x7a), plus the ATSC AC-3 audio
/// descriptor (0x81, ATSC A/65), which FFmpeg's TS demuxer does not map.
fn descriptor_codec(tag: u8) -> Option<(CodecId, MediaType)> {
    match tag {
        descriptor::AC3 | descriptor::ATSC_AC3 => Some((CodecId::Ac3, MediaType::Audio)),
        descriptor::ENHANCED_AC3 => Some((CodecId::Eac3, MediaType::Audio)),
        _ => None,
    }
}

/// `analyze()` in FFmpeg `mpegts.c`: score how many `SYNC_BYTE`s fall on a
/// given packet-size stride.
fn analyze(buf: &[u8], packet_size: usize, probe: bool) -> i32 {
    let mut stat = vec![0i32; packet_size];
    let mut stat_all = 0i32;
    for i in 0..buf.len().saturating_sub(3) {
        if buf[i] != SYNC_BYTE {
            continue;
        }
        let pid = u16::from_be_bytes([buf[i + 1], buf[i + 2]]) & 0x1fff;
        let asc = buf[i + 3] & 0x30;
        if !probe || pid == constants::NULL_PID || asc != 0 {
            let x = i % packet_size;
            stat[x] += 1;
            stat_all += 1;
        }
    }
    let best = stat.iter().copied().max().unwrap_or(0);
    best - (stat_all - 10 * best).max(0) / 10
}

/// `get_packet_size()` in FFmpeg `mpegts.c` (simplified: score the probe
/// buffer once instead of incrementally).
fn detect_packet_size(buf: &[u8]) -> usize {
    let mut best_size = TS_PACKET_SIZE;
    let mut best_score = i32::MIN;
    for size in [TS_PACKET_SIZE, TS_DVHS_PACKET_SIZE, TS_FEC_PACKET_SIZE] {
        let score = analyze(buf, size, false);
        if score > best_score {
            best_score = score;
            best_size = size;
        }
    }
    if best_score <= 0 {
        TS_PACKET_SIZE
    } else {
        best_size
    }
}

impl Demuxer for MpegTsDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let pos = io.tell()?;
        let size = io.size().unwrap_or(0);
        let probe_len = if size > 0 {
            (size as usize).min(PROBE_PACKET_MAX_BUF * 2)
        } else {
            PROBE_PACKET_MAX_BUF
        };
        let probe = io.read_bytes(probe_len)?;
        self.raw_packet_size = detect_packet_size(&probe);
        // FFmpeg's seek_back(): on a pipe the seek fails and the scan just
        // continues from the probe end.
        seek_back(io, pos);

        trace!(raw_packet_size = self.raw_packet_size, "TS packet size");

        /* first do a scan to get all the services */
        self.sections.insert(
            constants::PAT_PID,
            SectionFilter::new(SectionKind::Pat, true),
        );
        self.sections.insert(
            constants::SDT_PID,
            SectionFilter::new(SectionKind::Sdt, true),
        );
        self.sections.insert(
            constants::EIT_PID,
            SectionFilter::new(SectionKind::Eit, true),
        );

        let max_packets = if size > 0 {
            (size / self.raw_packet_size as u64).min(HEADER_SCAN_PACKETS)
        } else {
            HEADER_SCAN_PACKETS
        };
        let mut scanned = 0u64;
        while scanned < max_packets {
            let Some((packet, packet_pos)) = self.read_ts_packet(io)? else {
                break;
            };
            scanned += 1;
            self.handle_packet(&packet, packet_pos, true)?;
        }
        debug!(
            scanned,
            streams = self.streams.len(),
            "MPEG-TS header scan done"
        );

        seek_back(io, pos);
        self.last_pos = pos;
        self.header_read = true;

        Ok(DemuxerHeader {
            streams: self.streams.clone(),
            metadata: Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: self.programs.clone(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        if let Some(pkt) = self.pending_packets.pop_front() {
            return Ok(pkt);
        }

        if io.tell()? != self.last_pos {
            trace!("seek detected, flushing PES buffers");
            self.flush_pes();
            self.reset_psi();
        }

        loop {
            let (packet, packet_pos) = match self.read_ts_packet(io)? {
                Some(v) => v,
                None => {
                    /* flush pes data left, in stream order (FFmpeg walks PIDs) */
                    for i in 0..self.stream_to_pid.len() {
                        let pid = self.stream_to_pid[i];
                        if let Some(pes) = self.pes.get_mut(&pid)
                            && let Some(pkt) = pes.flush_packet()
                        {
                            self.pending_packets.push_back(pkt);
                        }
                    }
                    self.last_pos = io.tell()?;
                    return self.pending_packets.pop_front().ok_or(Error::Eof);
                }
            };
            self.handle_packet(&packet, packet_pos, false)?;
            self.last_pos = io.tell()?;
            if let Some(pkt) = self.pending_packets.pop_front() {
                return Ok(pkt);
            }
        }
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        // A seek rewinds the byte stream, which a pipe cannot do.
        if !io.is_seekable() {
            return Err(Error::InvalidData);
        }
        if flags.contains(SeekFlags::BYTE) {
            let raw = self.raw_packet_size as u64;
            let pos = (timestamp as u64) - (timestamp as u64) % raw;
            seek_back(io, pos);
            return self.reset_after_seek(io);
        }

        if self.stream_to_pid.get(stream_index).is_none() {
            return Err(Error::StreamNotFound);
        }

        // Jump most of the way with the PCR-to-byte ratio, then scan PES
        // headers for the exact packet. PCR trails PTS by the mux delay, so
        // start scanning a few seconds of bytes before the PCR estimate.
        let estimate = self.pcr_estimate(io, timestamp)?;
        let margin = (PCR_SEEK_MARGIN * 90000.0 * estimate.bytes_per_tick) as u64;
        let mut scan_start = estimate.pos.saturating_sub(margin);
        let mut landing = None;
        for attempt in 0..3 {
            match self.scan_for_pes(io, stream_index, timestamp, scan_start)? {
                Some((_, pts))
                    if pts - timestamp > 2 * 90000
                        && scan_start > 0
                        && estimate.bytes_per_tick > 0.0
                        && attempt < 2 =>
                {
                    // The PCR-to-PTS offset was larger than the margin: back
                    // off by the overshoot (plus a second) and rescan.
                    let back = ((pts - timestamp + 90000) as f64 * estimate.bytes_per_tick) as u64;
                    scan_start = scan_start.saturating_sub(back);
                }
                Some((pos, _)) => {
                    landing = Some(pos);
                    break;
                }
                None => break,
            }
        }
        let pos = landing.unwrap_or(scan_start);
        trace!(
            pos,
            scan_start,
            pcr_estimate = estimate.pos,
            "PES seek landing"
        );
        seek_back(io, pos);
        self.reset_after_seek(io)
    }

    /// MPEG-TS can seek by byte offset: the transport stream is a sequence of
    /// fixed-size packets, so a byte position is aligned down to a packet
    /// boundary and the PES state is flushed (FFmpeg's mpegts demuxer does the
    /// same under `AVSEEK_FLAG_BYTE`).
    fn supports_byte_seek(&self) -> bool {
        true
    }

    /// EIT events parsed so far, exposed on [`InputContext`] as
    /// `program_events()`. The list grows as EIT sections arrive, so it is
    /// live during playback, not just after the header scan.
    ///
    /// [`InputContext`]: oxmpeg_format::context::InputContext
    fn program_events(&self) -> &[ProgramEvent] {
        &self.program_events
    }

    /// `mpegts_read_close()`: `mpegts_free()` releases the PID filters, which
    /// here means the PES assembly buffers and the PSI section reassembly
    /// state. Queued packets and PMT PIDs are dropped as well; the demuxer is
    /// unusable afterwards, like FFmpeg's freed `MpegTSContext`.
    fn read_close(&mut self, _io: &mut BufferedIo) -> Result<()> {
        self.flush_pes();
        self.pes.clear();
        self.sections.clear();
        self.tables.clear();
        self.pending_packets.clear();
        self.pmt_pids.clear();
        self.header_read = false;
        Ok(())
    }
}

/// FFmpeg's `seek_back()`: attempt to seek even on non-seekable sources.
fn seek_back(io: &mut BufferedIo, pos: u64) {
    if let Err(e) = io.seek(pos) {
        warn!(error = %e, "Unable to seek back to the start");
    }
}

struct MpegTsDemuxerFactory;

impl DemuxerFactory for MpegTsDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "mpegts",
            long_name: "MPEG-TS (MPEG-2 Transport Stream)",
            extensions: "ts,m2ts,mts",
            mime_types: "video/mp2t",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        if buf.len() < TS_PACKET_SIZE * 3 {
            return 0;
        }
        // FFmpeg's mpegts_probe(): analyze at 188, 192 and 204 byte strides.
        let mut score = analyze(buf, TS_PACKET_SIZE, true);
        score = score.max(analyze(buf, TS_DVHS_PACKET_SIZE, true));
        score = score.max(analyze(buf, TS_FEC_PACKET_SIZE, true));
        if score <= 6 {
            return 0;
        }
        // A definite match: several sync bytes aligned on a TS stride. Native
        // implementations use 100 so we win probe tie-breaks.
        PROBE_SCORE_MAX
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(MpegTsDemuxer::new()))
    }
}

inventory::submit!(&MpegTsDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;

    use oxmpeg_format::io::BufferedIo;

    use super::*;

    /// Minimal in-memory `IoContext` for unit tests.
    struct MemIo {
        data: Vec<u8>,
        pos: u64,
    }

    impl oxmpeg_format::io::IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let remaining = self.data.len().saturating_sub(self.pos as usize);
            let n = remaining.min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos as usize..self.pos as usize + n]);
            self.pos += n as u64;
            Ok(n)
        }
        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            self.data.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            self.pos = match pos {
                SeekFrom::Start(p) => p,
                SeekFrom::Current(d) => (self.pos as i64 + d).max(0) as u64,
                SeekFrom::End(d) => (self.data.len() as i64 + d).max(0) as u64,
            };
            Ok(self.pos)
        }
        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos)
        }
        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }
        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn mem_io(data: Vec<u8>) -> BufferedIo {
        BufferedIo::new(Box::new(MemIo { data, pos: 0 }))
    }

    /// Build one 188-byte TS packet with a payload.
    fn ts_packet(pid: u16, pusi: bool, cc: u8, payload: &[u8]) -> Vec<u8> {
        assert!(payload.len() <= TS_PACKET_SIZE - 4);
        let mut pkt = vec![0xffu8; TS_PACKET_SIZE]; // adaptation stuffing
        pkt[0] = SYNC_BYTE;
        pkt[1] = (if pusi { 0x40 } else { 0 }) | ((pid >> 8) as u8 & 0x1f);
        pkt[2] = pid as u8;
        pkt[3] = 0x10 | (cc & 0x0f); // payload only
        pkt[4..4 + payload.len()].copy_from_slice(payload);
        pkt
    }

    /// Build a section with CRC so `check_crc` succeeds.
    fn section(tid: u8, id: u16, body: &[u8]) -> Vec<u8> {
        let mut s = Vec::new();
        s.push(tid);
        let len = 5 + body.len() + 4; // section_syntax bytes + body + CRC
        s.push(0xb0 | ((len >> 8) as u8 & 0x0f));
        s.push(len as u8);
        s.extend_from_slice(&id.to_be_bytes());
        s.extend_from_slice(&[0xc1, 0x00, 0x00]); // version 0, current_next, sec 0/0
        s.extend_from_slice(body);
        let mut crc = 0xffff_ffffu32;
        for &byte in &s {
            crc ^= u32::from(byte) << 24;
            for _ in 0..8 {
                crc = if crc & 0x8000_0000 != 0 {
                    (crc << 1) ^ 0x04c1_1db7
                } else {
                    crc << 1
                };
            }
        }
        s.extend_from_slice(&crc.to_be_bytes());
        s
    }

    fn pat(pmt_pid: u16) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&1u16.to_be_bytes()); // program_number
        body.extend_from_slice(&(0xe000u16 | pmt_pid).to_be_bytes());
        section(constants::PAT_TID, 1, &body)
    }

    fn pmt(entries: &[(u8, u16)]) -> Vec<u8> {
        let with_desc: Vec<(u8, u16, &[u8])> = entries
            .iter()
            .map(|&(st, pid)| (st, pid, &[][..]))
            .collect();
        pmt_with_desc(&with_desc)
    }

    /// A PMT whose ES entries each carry an ES_info descriptor list.
    fn pmt_with_desc(entries: &[(u8, u16, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&(0xe000u16 | 0x100).to_be_bytes()); // PCR PID
        body.extend_from_slice(&0xf000u16.to_be_bytes()); // program_info_length
        for &(st, pid, desc) in entries {
            body.push(st);
            body.extend_from_slice(&(0xe000u16 | pid).to_be_bytes());
            body.extend_from_slice(&(0xf000u16 | desc.len() as u16).to_be_bytes());
            body.extend_from_slice(desc);
        }
        section(constants::PMT_TID, 1, &body)
    }

    /// Build a section with an explicit version and section numbering.
    fn section_full(
        tid: u8,
        id: u16,
        version: u8,
        sec_num: u8,
        last_sec_num: u8,
        body: &[u8],
    ) -> Vec<u8> {
        let mut s = Vec::new();
        s.push(tid);
        let len = 5 + body.len() + 4; // section_syntax bytes + body + CRC
        s.push(0xb0 | ((len >> 8) as u8 & 0x0f));
        s.push(len as u8);
        s.extend_from_slice(&id.to_be_bytes());
        s.extend_from_slice(&[0xc1 | (version << 1), sec_num, last_sec_num]);
        s.extend_from_slice(body);
        let crc = section::crc32(&s);
        s.extend_from_slice(&crc.to_be_bytes());
        s
    }

    /// One PAT section advertising `(program_number, PMT PID)` entries.
    fn pat_section(programs: &[(u16, u16)], version: u8, sec_num: u8, last_sec_num: u8) -> Vec<u8> {
        let mut body = Vec::new();
        for &(sid, pmt_pid) in programs {
            body.extend_from_slice(&sid.to_be_bytes());
            body.extend_from_slice(&(0xe000u16 | pmt_pid).to_be_bytes());
        }
        section_full(constants::PAT_TID, 1, version, sec_num, last_sec_num, &body)
    }

    /// One PMT section for `program_number` carrying `entries`.
    fn pmt_section(
        program_number: u16,
        entries: &[(u8, u16)],
        version: u8,
        sec_num: u8,
        last_sec_num: u8,
    ) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&(0xe000u16 | 0x100).to_be_bytes()); // PCR PID
        body.extend_from_slice(&0xf000u16.to_be_bytes()); // program_info_length
        for &(st, pid) in entries {
            body.push(st);
            body.extend_from_slice(&(0xe000u16 | pid).to_be_bytes());
            body.extend_from_slice(&0xf000u16.to_be_bytes()); // ES_info_length
        }
        section_full(
            constants::PMT_TID,
            program_number,
            version,
            sec_num,
            last_sec_num,
            &body,
        )
    }

    /// PMT whose stream entries carry raw ES descriptors.
    fn pmt_with_es_info(entries: &[(u8, u16, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&(0xe000u16 | 0x100).to_be_bytes()); // PCR PID
        body.extend_from_slice(&0xf000u16.to_be_bytes()); // program_info_length
        for &(st, pid, desc) in entries {
            body.push(st);
            body.extend_from_slice(&(0xe000u16 | pid).to_be_bytes());
            body.extend_from_slice(&(0xf000u16 | desc.len() as u16).to_be_bytes());
            body.extend_from_slice(desc);
        }
        section(constants::PMT_TID, 1, &body)
    }

    /// PMT with a program-level registration descriptor.
    fn pmt_with_registration(entries: &[(u8, u16)], registration: &[u8; 4]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&(0xe000u16 | 0x100).to_be_bytes()); // PCR PID
        let desc = [
            constants::descriptor::REGISTRATION,
            4,
            registration[0],
            registration[1],
            registration[2],
            registration[3],
        ];
        body.extend_from_slice(&(0xf000u16 | desc.len() as u16).to_be_bytes());
        body.extend_from_slice(&desc);
        for &(st, pid) in entries {
            body.push(st);
            body.extend_from_slice(&(0xe000u16 | pid).to_be_bytes());
            body.extend_from_slice(&0xf000u16.to_be_bytes()); // ES_info_length
        }
        section(constants::PMT_TID, 1, &body)
    }

    /// Demux a PAT plus the given PMT and return the parsed header.
    fn header_for_pmt(pmt_section: &[u8]) -> DemuxerHeader {
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section(constants::PAT_PID, &pat(0x1000)));
        data.extend_from_slice(&ts_with_section(0x1000, pmt_section));
        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        demuxer.read_header(&mut io).unwrap()
    }

    fn pes(stream_id: u8, pts: i64, payload: &[u8]) -> Vec<u8> {
        let mut p = vec![0, 0, 1, stream_id];
        let total = 8 + payload.len();
        p.extend_from_slice(&(total as u16).to_be_bytes());
        p.extend_from_slice(&[0x80, 0x80, 0x05]);
        let v = pts as u64;
        p.extend_from_slice(&[
            0x21 | ((v >> 29) & 0x0e) as u8,
            ((v >> 22) & 0xff) as u8,
            ((v >> 14) & 0xff) as u8 | 0x01,
            ((v >> 7) & 0xff) as u8,
            ((v & 0x7f) as u8) << 1 | 0x01,
        ]);
        p.extend_from_slice(payload);
        p
    }

    fn ts_with_section(pid: u16, sec: &[u8]) -> Vec<u8> {
        ts_with_section_cc(pid, sec, 0)
    }

    /// Like `ts_with_section` with an explicit continuity counter: consecutive
    /// packets on one PID must increment it or the demuxer drops them.
    fn ts_with_section_cc(pid: u16, sec: &[u8], cc: u8) -> Vec<u8> {
        let mut payload = vec![0u8]; // pointer_field
        payload.extend_from_slice(sec);
        ts_packet(pid, true, cc, &payload)
    }

    /// Length-prefixed ASCII DVB string.
    fn str8(s: &str) -> Vec<u8> {
        let mut out = vec![s.len() as u8];
        out.extend_from_slice(s.as_bytes());
        out
    }

    /// Length-prefixed UTF-8 DVB string (the 0x15 marker).
    fn utf8_str8(s: &str) -> Vec<u8> {
        let mut out = vec![s.len() as u8 + 1, 0x15];
        out.extend_from_slice(s.as_bytes());
        out
    }

    /// One SDT section with a single service descriptor.
    fn sdt(sid: u16, service_type: u8, provider: &[u8], name: &[u8]) -> Vec<u8> {
        let mut desc = vec![constants::descriptor::SERVICE];
        let mut payload = vec![service_type];
        payload.extend_from_slice(provider);
        payload.extend_from_slice(name);
        desc.push(payload.len() as u8);
        desc.extend_from_slice(&payload);

        let mut body = Vec::new();
        body.extend_from_slice(&1u16.to_be_bytes()); // original_network_id
        body.push(0xff); // reserved_future_use
        body.extend_from_slice(&sid.to_be_bytes());
        body.push(0xfc); // no EIT schedule, running_status = 4
        body.extend_from_slice(&(0x8000u16 | desc.len() as u16).to_be_bytes());
        body.extend_from_slice(&desc);
        section(constants::SDT_TID, 1, &body)
    }

    fn synthetic_stream() -> Vec<u8> {
        let mut data = Vec::new();
        // PAT, PMT with H264 (0x1b) on 0x100 and MP3 (0x03) on 0x101.
        data.extend_from_slice(&ts_with_section(constants::PAT_PID, &pat(0x1000)));
        data.extend_from_slice(&ts_with_section(
            0x1000,
            &pmt(&[(0x1b, 0x100), (0x03, 0x101)]),
        ));
        // One H264 PES split into two TS packets and one MP3 PES.
        // 14 header bytes + 270 payload bytes = 284; first TS packet carries
        // exactly 184 payload bytes (no stuffing), second carries 100.
        let mut long_payload = vec![0x55u8; 254];
        long_payload.extend_from_slice(b"h264 frame data!");
        let h264_data = pes(0xe0, 90000, &long_payload);
        let (a, b) = h264_data.split_at(184);
        data.extend_from_slice(&ts_packet(0x100, true, 0, a));
        data.extend_from_slice(&ts_packet(0x100, false, 1, b));
        data.extend_from_slice(&ts_packet(0x101, true, 0, &pes(0xc0, 90000, b"mp3 audio")));
        // Repeat the PAT a few times so probe() sees a strong TS signature.
        for cc in 1..8u8 {
            data.extend_from_slice(&ts_with_section(constants::PAT_PID, &pat(0x1000)));
            let _ = cc;
        }
        data
    }

    #[test]
    fn probe_detects_ts() {
        let data = synthetic_stream();
        let factory = MpegTsDemuxerFactory;
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "x.ts",
                buf: &data
            }),
            PROBE_SCORE_MAX
        );
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "x.ts",
                buf: b"not a transport stream at all"
            }),
            0
        );
    }

    #[test]
    fn parses_pat_pmt_and_pes() {
        let mut io = mem_io(synthetic_stream());
        let mut demuxer = MpegTsDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 2);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::H264);
        assert_eq!(header.streams[0].codec_params.media_type, MediaType::Video);
        assert_eq!(header.streams[1].codec_params.codec_id, CodecId::Mp3);
        assert_eq!(header.streams[1].codec_params.media_type, MediaType::Audio);
        assert_eq!(header.streams[0].time_base, Rational::new(1, 90000));

        let mut packets = Vec::new();
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(pkt) => packets.push(pkt),
                Err(Error::Eof) => break,
                Err(e) => panic!("unexpected error: {e}"),
            }
        }
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].stream_index, 0);
        let mut expected = vec![0x55u8; 254];
        expected.extend_from_slice(b"h264 frame data!");
        assert_eq!(packets[0].data.data(), expected);
        assert_eq!(packets[0].pts, 90000);
        assert_eq!(packets[0].dts, 90000);
        assert_eq!(packets[1].stream_index, 1);
        assert_eq!(packets[1].data.data(), b"mp3 audio");
    }

    /// A PAT split over two sections: both programs are demuxed, their PMT
    /// filters opened, and a two-section PMT contributes streams from every
    /// section to one program.
    #[test]
    fn multi_section_pat_and_pmt_are_reassembled() {
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section_cc(
            constants::PAT_PID,
            &pat_section(&[(1, 0x1000)], 0, 0, 1),
            0,
        ));
        data.extend_from_slice(&ts_with_section_cc(
            constants::PAT_PID,
            &pat_section(&[(2, 0x1010)], 0, 1, 1),
            1,
        ));
        // PMT for program 1 split over two sections: video in section 0,
        // audio in section 1.
        data.extend_from_slice(&ts_with_section_cc(
            0x1000,
            &pmt_section(1, &[(0x1b, 0x100)], 0, 0, 1),
            0,
        ));
        data.extend_from_slice(&ts_with_section_cc(
            0x1000,
            &pmt_section(1, &[(0x03, 0x101)], 0, 1, 1),
            1,
        ));
        // Program 2 has a single-section PMT.
        data.extend_from_slice(&ts_with_section_cc(
            0x1010,
            &pmt_section(2, &[(0x0f, 0x102)], 0, 0, 0),
            0,
        ));

        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();

        let mut pids: Vec<u16> = demuxer.pid_to_stream.keys().copied().collect();
        pids.sort_unstable();
        assert_eq!(pids, vec![0x100, 0x101, 0x102]);
        let p1 = header.programs.iter().find(|p| p.id == 1).unwrap();
        assert_eq!(p1.pmt_pid, 0x1000);
        assert_eq!(p1.stream_indices.len(), 2);
        let p2 = header.programs.iter().find(|p| p.id == 2).unwrap();
        assert_eq!(p2.pmt_pid, 0x1010);
        assert_eq!(p2.stream_indices.len(), 1);
    }

    /// A multi-section table is only applied once every section arrived: a
    /// lone section 0 of a two-section PAT must not create program 1.
    #[test]
    fn incomplete_multi_section_table_is_not_applied() {
        let data = ts_with_section_cc(constants::PAT_PID, &pat_section(&[(1, 0x1000)], 0, 0, 1), 0);
        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert!(header.programs.is_empty());
        assert!(!demuxer.sections.contains_key(&0x1000));
    }

    /// Sections whose CRC does not check out are dropped before any PAT/PMT
    /// parsing: a corrupt PAT opens no PMT filter, a corrupt PMT no stream.
    #[test]
    fn corrupt_crc_sections_are_rejected() {
        let mut bad_pat = pat(0x1000);
        let last = bad_pat.len() - 1;
        bad_pat[last] ^= 0xff;
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section(constants::PAT_PID, &bad_pat));
        data.extend_from_slice(&ts_with_section(0x1000, &pmt(&[(0x1b, 0x100)])));
        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert!(header.programs.is_empty());
        assert!(header.streams.is_empty());
        assert!(!demuxer.sections.contains_key(&0x1000));

        let mut bad_pmt = pmt(&[(0x1b, 0x100)]);
        let last = bad_pmt.len() - 1;
        bad_pmt[last] ^= 0xff;
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section(constants::PAT_PID, &pat(0x1000)));
        data.extend_from_slice(&ts_with_section(0x1000, &bad_pmt));
        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert!(header.streams.is_empty());
    }

    /// A PAT version_number change is re-parsed: the program follows the new
    /// PMT PID and its stream list is rebuilt from the new PMT.
    #[test]
    fn pat_version_change_reparses_programs() {
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section_cc(constants::PAT_PID, &pat(0x1000), 0));
        data.extend_from_slice(&ts_with_section_cc(0x1000, &pmt(&[(0x1b, 0x100)]), 0));
        // Version 1 remaps program 1 to PMT PID 0x1010 with an AAC stream.
        data.extend_from_slice(&ts_with_section_cc(
            constants::PAT_PID,
            &pat_section(&[(1, 0x1010)], 1, 0, 0),
            1,
        ));
        data.extend_from_slice(&ts_with_section_cc(
            0x1010,
            &pmt_section(1, &[(0x0f, 0x102)], 1, 0, 0),
            0,
        ));
        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        let p = header.programs.iter().find(|p| p.id == 1).unwrap();
        assert_eq!(p.pmt_pid, 0x1010);
        assert_eq!(p.stream_indices.len(), 1);
        let idx = p.stream_indices[0];
        assert_eq!(demuxer.stream_to_pid[idx], 0x102);
    }

    /// A PAT version bump that drops a program also drops the stale PMT PID's
    /// filter and reassembly state.
    #[test]
    fn pat_version_change_drops_stale_pmt_pid() {
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section_cc(
            constants::PAT_PID,
            &pat_section(&[(1, 0x1000), (2, 0x1010)], 0, 0, 0),
            0,
        ));
        data.extend_from_slice(&ts_with_section_cc(
            0x1000,
            &pmt_section(1, &[(0x1b, 0x100)], 0, 0, 0),
            0,
        ));
        data.extend_from_slice(&ts_with_section_cc(
            0x1010,
            &pmt_section(2, &[(0x0f, 0x101)], 0, 0, 0),
            0,
        ));
        // Version 1 drops program 2 (and its PMT PID 0x1010).
        data.extend_from_slice(&ts_with_section_cc(
            constants::PAT_PID,
            &pat_section(&[(1, 0x1000)], 1, 0, 0),
            1,
        ));

        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        demuxer.read_header(&mut io).unwrap();

        assert!(demuxer.sections.contains_key(&0x1000));
        assert!(!demuxer.sections.contains_key(&0x1010));
        assert!(!demuxer.tables.contains_key(&0x1010));
        assert!(demuxer.pmt_pids.contains(&0x1000));
        assert!(!demuxer.pmt_pids.contains(&0x1010));
        let p1 = demuxer.programs.iter().find(|p| p.id == 1).unwrap();
        assert_eq!(p1.pmt_pid, 0x1000);
        let p2 = demuxer.programs.iter().find(|p| p.id == 2).unwrap();
        assert!(p2.stream_indices.is_empty());
    }

    #[test]
    fn decodes_then_closes_cleanly() {
        let mut io = mem_io(synthetic_stream());
        let mut demuxer = MpegTsDemuxer::new();
        demuxer.read_header(&mut io).unwrap();
        let packet = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(packet.stream_index, 0);

        // mpegts_read_close(): the PID filters (PES and section state) are
        // released, and a second close is a no-op.
        demuxer.read_close(&mut io).unwrap();
        assert!(demuxer.pes.is_empty());
        assert!(demuxer.sections.is_empty());
        assert!(demuxer.pending_packets.is_empty());
        demuxer.read_close(&mut io).unwrap();

        // A closed demuxer refuses further reads instead of touching the
        // released state.
        assert_eq!(
            demuxer.read_packet(&mut io).unwrap_err(),
            Error::InvalidData
        );
    }

    #[test]
    fn detects_204_byte_packets() {
        let mut data = Vec::new();
        let sec = pat(0x1000);
        for _ in 0..8 {
            let mut pkt = ts_with_section(0, &sec);
            pkt.extend_from_slice(&[0xff; 16]); // FEC bytes
            data.extend_from_slice(&pkt);
        }
        assert_eq!(detect_packet_size(&data), TS_FEC_PACKET_SIZE);

        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 0); // only PAT, no PMT
        assert_eq!(demuxer.raw_packet_size, TS_FEC_PACKET_SIZE);
    }

    #[test]
    fn parses_sdt_service_metadata() {
        // The muxer writes SDT before PAT; the SDT may also arrive after it.
        for sdt_first in [true, false] {
            let mut data = Vec::new();
            let sdt_pkt = ts_with_section(
                constants::SDT_PID,
                &sdt(1, 1, &str8("ProviderX"), &utf8_str8("Haber Türk")),
            );
            let pat_pkt = ts_with_section(constants::PAT_PID, &pat(0x1000));
            let pmt_pkt = ts_with_section(0x1000, &pmt(&[(0x1b, 0x100)]));
            for pkt in if sdt_first {
                [sdt_pkt, pat_pkt, pmt_pkt]
            } else {
                [pat_pkt, pmt_pkt, sdt_pkt]
            } {
                data.extend_from_slice(&pkt);
            }

            let mut io = mem_io(data);
            let mut demuxer = MpegTsDemuxer::new();
            let header = demuxer.read_header(&mut io).unwrap();
            assert_eq!(header.programs.len(), 1, "sdt_first = {sdt_first}");
            let p = &header.programs[0];
            assert_eq!(p.id, 1);
            assert_eq!(p.program_num, 1);
            assert_eq!(p.pmt_pid, 0x1000);
            assert_eq!(p.metadata.get("service_name"), Some("Haber Türk"));
            assert_eq!(p.metadata.get("service_provider"), Some("ProviderX"));
            assert_eq!(p.metadata.get("service_type"), Some("1"));
        }
    }

    #[test]
    fn sdt_creates_programs_unknown_to_the_pat() {
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section(constants::PAT_PID, &pat(0x1000)));
        data.extend_from_slice(&ts_with_section(
            constants::SDT_PID,
            &sdt(7, 2, &str8("P"), &str8("Radio")),
        ));
        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        let radio = header.programs.iter().find(|p| p.id == 7).unwrap();
        assert_eq!(radio.program_num, 0, "the PAT never mentioned service 7");
        assert_eq!(radio.metadata.get("service_name"), Some("Radio"));
        assert_eq!(radio.metadata.get("service_type"), Some("2"));
    }

    /// One EIT event entry: id, UTC start (MJD + BCD hh:mm:ss), BCD duration,
    /// running status and descriptor bytes.
    fn eit_event(
        event_id: u16,
        mjd: u16,
        hms: [u8; 3],
        dur: [u8; 3],
        running_status: u8,
        desc: &[u8],
    ) -> Vec<u8> {
        let mut e = Vec::new();
        e.extend_from_slice(&event_id.to_be_bytes());
        e.extend_from_slice(&mjd.to_be_bytes());
        e.extend_from_slice(&hms);
        e.extend_from_slice(&dur);
        e.push((running_status << 5) | ((desc.len() >> 8) as u8 & 0x0f));
        e.push(desc.len() as u8);
        e.extend_from_slice(desc);
        e
    }

    /// One EIT section (present/following, actual TS) for `service_id`.
    fn eit(service_id: u16, events: &[Vec<u8>]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&1u16.to_be_bytes()); // transport_stream_id
        body.extend_from_slice(&1u16.to_be_bytes()); // original_network_id
        body.push(0); // segment_last_section_number
        body.push(constants::EIT_TID); // last_table_id
        for event in events {
            body.extend_from_slice(event);
        }
        section(constants::EIT_TID, service_id, &body)
    }

    /// A short event descriptor (0x4D).
    fn short_event_desc(lang: &[u8; 3], name: &str, text: &str) -> Vec<u8> {
        let mut payload = lang.to_vec();
        payload.extend_from_slice(&str8(name));
        payload.extend_from_slice(&str8(text));
        let mut d = vec![constants::descriptor::SHORT_EVENT, payload.len() as u8];
        d.extend_from_slice(&payload);
        d
    }

    /// An extended event descriptor (0x4E) with no item list.
    fn extended_event_desc(number: u8, last: u8, lang: &[u8; 3], text: &str) -> Vec<u8> {
        let mut payload = vec![(number << 4) | last];
        payload.extend_from_slice(lang);
        payload.push(0); // length_of_items
        payload.extend_from_slice(&str8(text));
        let mut d = vec![constants::descriptor::EXTENDED_EVENT, payload.len() as u8];
        d.extend_from_slice(&payload);
        d
    }

    /// A content descriptor (0x54) from 2-byte genre entries.
    fn content_desc(entries: &[u8]) -> Vec<u8> {
        let mut d = vec![constants::descriptor::CONTENT, entries.len() as u8];
        d.extend_from_slice(entries);
        d
    }

    #[test]
    fn parses_eit_events() {
        let mut desc1 = short_event_desc(b"eng", "Evening News", "The evening bulletin.");
        desc1.extend_from_slice(&content_desc(&[0x21, 0x00]));
        let mut desc2 = short_event_desc(b"eng", "Late Movie", "A film.");
        desc2.extend_from_slice(&extended_event_desc(0, 0, b"eng", "Director: Someone."));
        let events = [
            // 2026-12-22 20:15:00 UTC, one hour, running.
            eit_event(
                100,
                61396,
                [0x20, 0x15, 0x00],
                [0x01, 0x00, 0x00],
                4,
                &desc1,
            ),
            // Same day 22:45:30 UTC, 30 minutes, not running.
            eit_event(
                101,
                61396,
                [0x22, 0x45, 0x30],
                [0x00, 0x30, 0x00],
                1,
                &desc2,
            ),
        ];
        let eit_section = eit(1, &events);
        let mut eit_payload = vec![0u8]; // pointer_field
        eit_payload.extend_from_slice(&eit_section);

        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section(constants::PAT_PID, &pat(0x1000)));
        data.extend_from_slice(&ts_packet(constants::EIT_PID, true, 0, &eit_payload));
        // A repeated identical section is skipped, not duplicated.
        data.extend_from_slice(&ts_packet(constants::EIT_PID, true, 1, &eit_payload));

        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        demuxer.read_header(&mut io).unwrap();

        let parsed = demuxer.program_events();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].service_id, 1);
        assert_eq!(parsed[0].event_id, 100);
        assert_eq!(parsed[0].start_time, Some(1_797_970_500));
        assert_eq!(parsed[0].duration, 3600);
        assert_eq!(parsed[0].running_status, 4);
        assert_eq!(parsed[0].title.as_deref(), Some("Evening News"));
        assert_eq!(
            parsed[0].description.as_deref(),
            Some("The evening bulletin.")
        );
        assert_eq!(parsed[0].content_genre, Some(0x21));
        assert_eq!(parsed[0].extended_description, None);

        assert_eq!(parsed[1].event_id, 101);
        assert_eq!(
            parsed[1].start_time,
            Some(1_797_970_500 + 2 * 3600 + 30 * 60 + 30)
        );
        assert_eq!(parsed[1].duration, 1800);
        assert_eq!(parsed[1].running_status, 1);
        assert_eq!(parsed[1].title.as_deref(), Some("Late Movie"));
        assert_eq!(
            parsed[1].extended_description.as_deref(),
            Some("Director: Someone.")
        );
    }

    #[test]
    fn rejects_eit_with_bad_crc() {
        let events = [eit_event(
            100,
            61396,
            [0x20, 0x15, 0x00],
            [0x01, 0x00, 0x00],
            4,
            &short_event_desc(b"eng", "Evening News", "Text."),
        )];
        let mut bad = eit(1, &events);
        bad[16] ^= 0xff; // inside the event, CRC no longer matches
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section(constants::PAT_PID, &pat(0x1000)));
        data.extend_from_slice(&ts_with_section(constants::EIT_PID, &bad));

        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        demuxer.read_header(&mut io).unwrap();
        assert!(demuxer.program_events().is_empty());
    }

    #[test]
    fn decodes_dvb_strings() {
        assert_eq!(decode_dvb_string(b"plain"), "plain");
        assert_eq!(decode_dvb_string(&[0x15, 0xc3, 0xbc]), "ü");
        // ISO-8859-1 selector: 0xfc is ü.
        assert_eq!(decode_dvb_string(&[0x10, 0x00, 0x01, 0xfc]), "ü");
        // Default ISO-6937: ASCII passes through, high bytes map one-to-one.
        assert_eq!(decode_dvb_string(&[b'a', 0xe9]), "aé");
    }

    #[test]
    fn maps_ac3_stream_types() {
        for (st, want) in [
            (stream_type::ATSC_AUDIO_AC3, CodecId::Ac3),
            (stream_type::ATSC_AUDIO_EAC3, CodecId::Eac3),
            (stream_type::HLS_SE_AUDIO_AC3, CodecId::Ac3),
            (stream_type::HLS_SE_AUDIO_EAC3, CodecId::Eac3),
        ] {
            assert_eq!(
                stream_type_to_codec(st, 0, 0),
                (want, MediaType::Audio),
                "stream type {st:#04x}"
            );
        }
    }

    #[test]
    fn ac3_descriptors_map_private_streams() {
        // DVB AC-3 descriptor (0x6a) with component_type_flag set: the codec
        // comes from the descriptor tag, the payload only drives disposition.
        let desc = [constants::descriptor::AC3, 3, 0x80, 0x02, 0x00];
        let header = header_for_pmt(&pmt_with_desc(&[(0x06, 0x101, &desc)]));
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Ac3);
        assert_eq!(header.streams[0].codec_params.media_type, MediaType::Audio);

        // ATSC AC-3 audio descriptor (0x81).
        let desc = [constants::descriptor::ATSC_AC3, 0];
        let header = header_for_pmt(&pmt_with_desc(&[(0x06, 0x102, &desc)]));
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Ac3);
        assert_eq!(header.streams[0].codec_params.media_type, MediaType::Audio);
    }

    #[test]
    fn enhanced_ac3_descriptor_maps_private_stream() {
        let desc = [constants::descriptor::ENHANCED_AC3, 1, 0];
        let header = header_for_pmt(&pmt_with_desc(&[(0x06, 0x101, &desc)]));
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Eac3);
        assert_eq!(header.streams[0].codec_params.media_type, MediaType::Audio);
    }

    #[test]
    fn ac3_descriptor_does_not_override_known_stream_type() {
        // FFmpeg maps descriptors only while the codec is still unknown: an
        // H.264 stream carrying an AC-3 descriptor stays H.264.
        let desc = [constants::descriptor::AC3, 1, 0];
        let header = header_for_pmt(&pmt_with_desc(&[(0x1b, 0x103, &desc)]));
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::H264);
        assert_eq!(header.streams[0].codec_params.media_type, MediaType::Video);
    }

    #[test]
    fn av1_registration_descriptor() {
        assert_eq!(
            stream_type_to_codec(stream_type::PRIVATE_DATA, u32::from_le_bytes(*b"AV01"), 0).0,
            CodecId::Av1
        );
        assert_eq!(
            stream_type_to_codec(stream_type::VIDEO_H264, 0, 0).0,
            CodecId::H264
        );
        assert_eq!(
            stream_type_to_codec(stream_type::AUDIO_AAC, 0, 0).0,
            CodecId::Aac
        );
    }

    #[test]
    fn av1_registration_descriptor_creates_stream() {
        // A DVB AV1 stream: private data (0x06) plus an "AV01" registration
        // descriptor in the PMT ES info.
        let av1_desc = [
            constants::descriptor::REGISTRATION,
            4,
            b'A',
            b'V',
            b'0',
            b'1',
        ];
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section(constants::PAT_PID, &pat(0x1000)));
        data.extend_from_slice(&ts_with_section(
            0x1000,
            &pmt_with_es_info(&[(constants::stream_type::PRIVATE_DATA, 0x100, &av1_desc)]),
        ));
        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Av1);
        assert_eq!(header.streams[0].codec_params.media_type, MediaType::Video);
    }

    #[test]
    fn maps_hdmv_subtitle_stream_types() {
        // HDMV_types[] is only consulted when the *program* registration
        // descriptor is "HDMV" or "HDPR" (mpegts_set_stream_info()).
        assert_eq!(
            stream_type_to_codec(
                stream_type::BLURAY_SUBTITLE_PGS,
                u32::from_le_bytes(*b"HDMV"),
                0
            ),
            (CodecId::SubPgs, MediaType::Subtitle)
        );
        assert_eq!(
            stream_type_to_codec(
                stream_type::BLURAY_SUBTITLE_TEXT,
                u32::from_le_bytes(*b"HDPR"),
                0
            ),
            (CodecId::SubHdmvText, MediaType::Subtitle)
        );
        // Without the HDMV registration the types stay unknown.
        assert_eq!(
            stream_type_to_codec(stream_type::BLURAY_SUBTITLE_PGS, 0, 0),
            (CodecId::None, MediaType::Data)
        );
    }

    #[test]
    fn parses_pmt_with_hdmv_pgs_subtitle() {
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section(constants::PAT_PID, &pat(0x1000)));
        data.extend_from_slice(&ts_with_section(
            0x1000,
            &pmt_with_registration(
                &[
                    (stream_type::BLURAY_SUBTITLE_PGS, 0x120),
                    (stream_type::BLURAY_SUBTITLE_TEXT, 0x121),
                ],
                b"HDMV",
            ),
        ));
        let mut io = mem_io(data);
        let mut demuxer = MpegTsDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        assert_eq!(header.streams.len(), 2);
        let pgs = &header.streams[0].codec_params;
        assert_eq!(pgs.codec_id, CodecId::SubPgs);
        assert_eq!(pgs.media_type, MediaType::Subtitle);
        assert_eq!(pgs.codec_tag, u32::from(stream_type::BLURAY_SUBTITLE_PGS));
        let text = &header.streams[1].codec_params;
        assert_eq!(text.codec_id, CodecId::SubHdmvText);
        assert_eq!(text.media_type, MediaType::Subtitle);
    }

    #[test]
    fn seeks_by_timestamp_and_byte() {
        let mut io = mem_io(synthetic_stream());
        let mut demuxer = MpegTsDemuxer::new();
        demuxer.read_header(&mut io).unwrap();

        demuxer.seek(&mut io, 0, 90000, SeekFlags::empty()).unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.stream_index, 0);
        assert_eq!(pkt.pts, 90000);
        assert_eq!(pkt.data.data().len(), 270);

        demuxer.seek(&mut io, 0, 0, SeekFlags::BYTE).unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.stream_index, 0);
        assert_eq!(pkt.pts, 90000);
    }

    /// One TS packet with an adaptation field carrying a PCR plus a PES
    /// payload.
    fn ts_packet_with_pcr(pid: u16, pcr: i64, cc: u8, payload: &[u8]) -> Vec<u8> {
        assert!(payload.len() <= TS_PACKET_SIZE - 12);
        let mut pkt = vec![0xffu8; TS_PACKET_SIZE];
        pkt[0] = SYNC_BYTE;
        pkt[1] = 0x40 | ((pid >> 8) as u8 & 0x1f); // PUSI
        pkt[2] = pid as u8;
        pkt[3] = 0x30 | (cc & 0x0f); // adaptation + payload
        pkt[4] = 7; // adaptation_field_length: flags + 6 PCR bytes
        pkt[5] = 0x10; // PCR_flag
        pkt[6] = (pcr >> 25) as u8;
        pkt[7] = (pcr >> 17) as u8;
        pkt[8] = (pcr >> 9) as u8;
        pkt[9] = (pcr >> 1) as u8;
        pkt[10] = (((pcr & 1) as u8) << 7) | 0x7e;
        pkt[11] = 0x00;
        pkt[12..12 + payload.len()].copy_from_slice(payload);
        pkt
    }

    /// A PAT/PMT plus `frames` video packets, each carrying a PCR and a PES
    /// frame whose PTS advances by 9000 (0.1 s at 90 kHz). The PCR trails the
    /// PTS by 3600 ticks, like a mux delay.
    fn pcr_stream(frames: i64, first_pts: i64) -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(&ts_with_section(constants::PAT_PID, &pat(0x1000)));
        data.extend_from_slice(&ts_with_section(0x1000, &pmt(&[(0x02, 0x100)])));
        for i in 0..frames {
            let pts = first_pts + i * 9000;
            let pcr = (pts - 3600).rem_euclid(PCR_MODULUS);
            let payload = [(i % 256) as u8; 8];
            data.extend_from_slice(&ts_packet_with_pcr(
                0x100,
                pcr,
                (i % 16) as u8,
                &pes(0xe0, pts, &payload),
            ));
        }
        data
    }

    #[test]
    fn pcr_guided_seek_lands_on_target_pes() {
        let mut io = mem_io(pcr_stream(400, 90000));
        let mut demuxer = MpegTsDemuxer::new();
        demuxer.read_header(&mut io).unwrap();
        assert_eq!(demuxer.pcr_pid, 0x100);

        // Frame 200 has PTS 90000 + 200 * 9000 = 1_890_000.
        demuxer
            .seek(&mut io, 0, 1_890_000, SeekFlags::empty())
            .unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, 1_890_000);
        assert_eq!(pkt.data.data(), &[200u8; 8][..]);

        // Reading continues from the landing point without a gap.
        let next = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(next.pts, 1_890_000 + 9000);

        // A target between two frames lands on the first frame after it.
        demuxer
            .seek(&mut io, 0, 1_890_001, SeekFlags::empty())
            .unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, 1_899_000);
    }

    #[test]
    fn unwraps_pcr_across_one_wrap() {
        // A PCR just after the wrap maps back onto the reference's epoch.
        assert_eq!(unwrap_pcr(1000, PCR_MODULUS - 1000), PCR_MODULUS + 1000);
        assert_eq!(unwrap_pcr(PCR_MODULUS - 1000, 1000), -1000);
        // Within one epoch the value is unchanged.
        assert_eq!(unwrap_pcr(5000, 4000), 5000);
    }

    /// In-memory non-seekable input (a pipe): reads advance, seeks fail.
    struct PipeIo {
        data: Vec<u8>,
        pos: u64,
    }

    impl oxmpeg_format::io::IoContext for PipeIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let remaining = self.data.len().saturating_sub(self.pos as usize);
            let n = remaining.min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos as usize..self.pos as usize + n]);
            self.pos += n as u64;
            Ok(n)
        }
        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::Other("pipe is not writable".into()))
        }
        fn seek(&mut self, _pos: SeekFrom) -> Result<u64> {
            Err(Error::Other("pipe is not seekable".into()))
        }
        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos)
        }
        fn size(&mut self) -> Result<u64> {
            Ok(0)
        }
        fn is_seekable(&self) -> bool {
            false
        }
    }

    #[test]
    fn seek_rejects_non_seekable_input() {
        // Enough data for the 8 KiB probe read; the header scan then runs
        // forward from the probe end and still finds the repeated PAT/PMT.
        let mut data = Vec::new();
        while data.len() < PROBE_PACKET_MAX_BUF * 2 {
            data.extend_from_slice(&synthetic_stream());
        }
        let mut io = BufferedIo::new(Box::new(PipeIo { data, pos: 0 }));
        let mut demuxer = MpegTsDemuxer::new();
        demuxer.read_header(&mut io).unwrap();

        assert_eq!(
            demuxer
                .seek(&mut io, 0, 90000, SeekFlags::empty())
                .unwrap_err(),
            Error::InvalidData
        );
        assert_eq!(
            demuxer.seek(&mut io, 0, 0, SeekFlags::BYTE).unwrap_err(),
            Error::InvalidData
        );
    }

    #[test]
    fn registration_and_probe_are_linked() {
        let factory = oxmpeg_format::registry::find_demuxer_by_name("mpegts").unwrap();
        assert_eq!(factory.descriptor().name, "mpegts");
        assert_eq!(factory.descriptor().extensions, "ts,m2ts,mts");
        assert!(factory.create().is_ok());
    }

    #[test]
    fn detect_packet_size_defaults_to_188() {
        assert_eq!(detect_packet_size(b"garbage data"), TS_PACKET_SIZE);
    }
}
