//! Synthetic MXF builder tests. The builder mirrors the structure FFmpeg's
//! mxf muxer emits (partition packs, primer, header metadata sets, body
//! partitions with system items, essence KLVs, footer partition with an
//! index table segment, random index pack) at a tiny scale.

use super::*;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::registry::find_demuxer_by_name;

const OP1A_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x01, 0x09, 0x00,
];
const OPATOM_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0d, 0x01, 0x02, 0x01, 0x10, 0x03, 0x00, 0x00,
];
const DATA_DEF_VIDEO: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x01, 0x03, 0x02, 0x02, 0x01, 0x00, 0x00, 0x00,
];
const DATA_DEF_AUDIO: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x01, 0x03, 0x02, 0x02, 0x02, 0x00, 0x00, 0x00,
];
const PACKAGE_UL: [u8; 16] = [
    0x06, 0x0a, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x01, 0x0d, 0x00, 0x13, 0x82, 0x51, 0x8d,
];
const MPEG2_CODEC_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x01, 0x02, 0x02, 0x01, 0x01, 0x11, 0x00,
];
const MPEG2_CONTAINER_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x04, 0x60, 0x01,
];
const H264_CODEC_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0a, 0x04, 0x01, 0x02, 0x02, 0x01, 0x31, 0x11, 0x01,
];
const H264_CONTAINER_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x10, 0x60, 0x01,
];
const BWF_CONTAINER_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x06, 0x01, 0x00,
];
const VIDEO_TRACK_NUMBER: [u8; 4] = [0x15, 0x01, 0x05, 0x00];
const AUDIO_TRACK_NUMBER: [u8; 4] = [0x16, 0x01, 0x03, 0x00];

fn uid(n: u32) -> [u8; 16] {
    let mut u = [0u8; 16];
    u[0] = 0xa5;
    u[12] = (n >> 24) as u8;
    u[13] = (n >> 16) as u8;
    u[14] = (n >> 8) as u8;
    u[15] = n as u8;
    u
}

fn ber_len(len: usize) -> Vec<u8> {
    if len < 128 {
        vec![len as u8]
    } else {
        let mut bytes = Vec::new();
        let mut v = len;
        while v > 0 {
            bytes.push(v as u8);
            v >>= 8;
        }
        bytes.reverse();
        let mut out = vec![0x80 | bytes.len() as u8];
        out.extend_from_slice(&bytes);
        out
    }
}

fn klv(key: &[u8; 16], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + payload.len() + 4);
    out.extend_from_slice(key);
    out.extend_from_slice(&ber_len(payload.len()));
    out.extend_from_slice(payload);
    out
}

fn local(tag: u16, value: &[u8]) -> Vec<u8> {
    assert!(value.len() <= u16::MAX as usize);
    let mut out = Vec::new();
    out.extend_from_slice(&tag.to_be_bytes());
    out.extend_from_slice(&(value.len() as u16).to_be_bytes());
    out.extend_from_slice(value);
    out
}

fn u32b(v: u32) -> Vec<u8> {
    v.to_be_bytes().to_vec()
}
fn u64b(v: u64) -> Vec<u8> {
    v.to_be_bytes().to_vec()
}
fn rat(num: u32, den: u32) -> Vec<u8> {
    let mut v = u32b(num);
    v.extend_from_slice(&u32b(den));
    v
}
fn utf16b(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for u in s.encode_utf16().chain(std::iter::once(0)) {
        out.extend_from_slice(&u.to_be_bytes());
    }
    out
}
fn ref_array(refs: &[[u8; 16]]) -> Vec<u8> {
    let mut out = u32b(refs.len() as u32);
    out.extend_from_slice(&u32b(16));
    for r in refs {
        out.extend_from_slice(r);
    }
    out
}
fn umid(ul: &[u8; 16], id: &[u8; 16]) -> Vec<u8> {
    let mut out = ul.to_vec();
    out.extend_from_slice(id);
    out
}

fn set_key(suffix: u8) -> [u8; 16] {
    [
        0x06, 0x0e, 0x2b, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x01, 0x01, 0x01, 0x01, suffix,
        0x00,
    ]
}

const INDEX_SET_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x10, 0x01, 0x00,
];
const FILL_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x10, 0x01, 0x00, 0x00, 0x00,
];
const SYSTEM_ITEM_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x04, 0x01, 0x01, 0x00,
];

fn set_klv(key: [u8; 16], instance: [u8; 16], locals: &[Vec<u8>]) -> Vec<u8> {
    let mut payload = local(0x3c0a, &instance);
    for l in locals {
        payload.extend_from_slice(l);
    }
    klv(&key, &payload)
}

fn essence_key(track_number: [u8; 4]) -> [u8; 16] {
    let mut k = [0u8; 16];
    k[..12].copy_from_slice(&ESSENCE_PREFIX);
    k[12..].copy_from_slice(&track_number);
    k
}

struct Builder {
    buf: Vec<u8>,
    footer_field_positions: Vec<usize>,
}

impl Builder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            footer_field_positions: Vec::new(),
        }
    }
    fn partition(
        &mut self,
        typ: u8,
        body_sid: u32,
        index_sid: u32,
        op: &[u8; 16],
        ec_ul: &[u8; 16],
    ) -> u64 {
        let offset = self.buf.len() as u64;
        let mut payload = Vec::new();
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&u32b(512));
        payload.extend_from_slice(&u64b(offset)); // ThisPartition
        payload.extend_from_slice(&u64b(0)); // PreviousPartition
        self.footer_field_positions.push(self.buf.len() + 17 + 24);
        payload.extend_from_slice(&u64b(0)); // FooterPartition, patched later
        payload.extend_from_slice(&u64b(0)); // HeaderByteCount
        payload.extend_from_slice(&u64b(0)); // IndexByteCount
        payload.extend_from_slice(&u32b(index_sid));
        payload.extend_from_slice(&u64b(0)); // BodyOffset
        payload.extend_from_slice(&u32b(body_sid));
        payload.extend_from_slice(op);
        payload.extend_from_slice(&u32b(1));
        payload.extend_from_slice(ec_ul);
        assert!(payload.len() < 128);
        let mut key = HEADER_PARTITION_PREFIX.to_vec();
        key.extend_from_slice(&[typ, 0x04, 0x00]);
        let mut key16 = [0u8; 16];
        key16.copy_from_slice(&key);
        let bytes = klv(&key16, &payload);
        self.buf.extend_from_slice(&bytes);
        offset
    }
    fn append(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }
    fn patch_footers(&mut self, footer: u64) {
        for pos in &self.footer_field_positions {
            self.buf[*pos..*pos + 8].copy_from_slice(&footer.to_be_bytes());
        }
    }
}

struct Cfg {
    op_atom: bool,
    h264: bool,
    video_frames: Vec<Vec<u8>>,
    audio_chunks: Vec<Vec<u8>>,
    no_index: bool,
}

fn seq_klv(instance: [u8; 16], data_def: &[u8; 16], duration: u64, refs: &[[u8; 16]]) -> Vec<u8> {
    set_klv(
        set_key(0x0f),
        instance,
        &[
            local(0x0201, data_def),
            local(0x0202, &u64b(duration)),
            local(0x1001, &ref_array(refs)),
        ],
    )
}

fn track_klv(
    instance: [u8; 16],
    track_id: u32,
    track_number: [u8; 4],
    edit_rate: (u32, u32),
    seq_ref: [u8; 16],
) -> Vec<u8> {
    set_klv(
        set_key(0x3b),
        instance,
        &[
            local(0x4801, &u32b(track_id)),
            local(0x4804, &track_number),
            local(0x4b01, &rat(edit_rate.0, edit_rate.1)),
            local(0x4b02, &u64b(0)),
            local(0x4803, &seq_ref),
        ],
    )
}

fn clip_klv(
    instance: [u8; 16],
    data_def: &[u8; 16],
    duration: u64,
    source_umid_value: Vec<u8>,
    source_track_id: u32,
) -> Vec<u8> {
    set_klv(
        set_key(0x11),
        instance,
        &[
            local(0x0201, data_def),
            local(0x0202, &u64b(duration)),
            local(0x1201, &u64b(0)),
            local(0x1101, &source_umid_value),
            local(0x1102, &u32b(source_track_id)),
        ],
    )
}

fn build_mxf(cfg: &Cfg) -> Vec<u8> {
    let op_ul = if cfg.op_atom { &OPATOM_UL } else { &OP1A_UL };
    let material_umid_id = uid(0x100);
    let source_umid_id = uid(0x101);
    let audio_edit: (u32, u32) = if cfg.op_atom { (48000, 1) } else { (25, 1) };
    let audio_duration: u64 = if cfg.op_atom {
        48000
    } else {
        cfg.video_frames.len() as u64
    };
    let video_source_track_id = 2u32;
    let audio_source_track_id = if cfg.op_atom { 2 } else { 3 };

    let mut b = Builder::new();
    b.partition(2, 0, 0, op_ul, &MPEG2_CONTAINER_UL);
    b.append(&klv(&FILL_KEY, &[0u8; 32]));

    // Primer pack with two entries (one dynamic tag).
    let mut primer = u32b(2);
    primer.extend_from_slice(&u32b(18));
    primer.extend_from_slice(&0x8001u16.to_be_bytes());
    primer.extend_from_slice(&uid(0x999));
    primer.extend_from_slice(&0x3c0au16.to_be_bytes());
    primer.extend_from_slice(&uid(0x998));
    b.append(&klv(&PRIMER_KEY, &primer));

    // Preface.
    b.append(&set_klv(set_key(0x2f), uid(0xb0), &[local(0x3b09, op_ul)]));
    // Identification.
    let mut ver = Vec::new();
    for p in [1u16, 2, 3, 4, 5] {
        ver.extend_from_slice(&p.to_be_bytes());
    }
    b.append(&set_klv(
        set_key(0x30),
        uid(0xb1),
        &[
            local(0x3c01, &utf16b("OxmpegTest")),
            local(0x3c02, &utf16b("MXF Muxer Test")),
            local(0x3c03, &ver),
            local(0x3c04, &utf16b("1.2.3")),
            local(0x3c08, &utf16b("test-platform")),
            local(0x3c05, &uid(0xabc)),
            local(0x3c09, &uid(0xdef)),
            local(0x3c06, &u64b(0)),
        ],
    ));
    // ContentStorage.
    b.append(&set_klv(
        set_key(0x18),
        uid(0xb2),
        &[
            local(0x1901, &ref_array(&[uid(0x1), uid(0x2)])),
            local(0x1902, &ref_array(&[uid(0x10)])),
        ],
    ));

    // Timecode material track.
    let tc_seq = uid(0x60);
    let tc_comp = uid(0x4);
    b.append(&track_klv(uid(0x9), 1, [0; 4], (25, 1), tc_seq));
    b.append(&seq_klv(tc_seq, &DATA_DEF_VIDEO, 25, &[tc_comp]));
    b.append(&set_klv(
        set_key(0x14),
        tc_comp,
        &[
            local(0x1501, &u64b(0)),
            local(0x1502, &25u16.to_be_bytes()),
            local(0x1503, &[0u8]),
        ],
    ));

    // Material video track (OP1a only).
    if !cfg.op_atom {
        b.append(&track_klv(uid(0x91), 2, [0; 4], (25, 1), uid(0x61)));
    }
    // Material audio track.
    let audio_material_track_instance = uid(0x92);
    let audio_material_track_id = if cfg.op_atom { 2 } else { 3 };
    b.append(&track_klv(
        audio_material_track_instance,
        audio_material_track_id,
        [0; 4],
        audio_edit,
        uid(0x62),
    ));

    // Material package (tracks listed above).
    let mp_tracks: Vec<[u8; 16]> = if cfg.op_atom {
        vec![uid(0x9), uid(0x92)]
    } else {
        vec![uid(0x9), uid(0x91), uid(0x92)]
    };
    b.append(&set_klv(
        set_key(0x36),
        uid(0x1),
        &[
            local(0x4401, &umid(&PACKAGE_UL, &material_umid_id)),
            local(0x4403, &ref_array(&mp_tracks)),
        ],
    ));

    // Material sequences and clips.
    if !cfg.op_atom {
        b.append(&seq_klv(
            uid(0x61),
            &DATA_DEF_VIDEO,
            cfg.video_frames.len() as u64,
            &[uid(0x3)],
        ));
        b.append(&clip_klv(
            uid(0x3),
            &DATA_DEF_VIDEO,
            cfg.video_frames.len() as u64,
            umid(&PACKAGE_UL, &source_umid_id),
            video_source_track_id,
        ));
    }
    b.append(&seq_klv(
        uid(0x62),
        &DATA_DEF_AUDIO,
        audio_duration,
        &[uid(0x33)],
    ));
    b.append(&clip_klv(
        uid(0x33),
        &DATA_DEF_AUDIO,
        audio_duration,
        umid(&PACKAGE_UL, &source_umid_id),
        audio_source_track_id,
    ));

    // Descriptors.
    let (video_codec_ul, video_container_ul) = if cfg.h264 {
        (&H264_CODEC_UL, &H264_CONTAINER_UL)
    } else {
        (&MPEG2_CODEC_UL, &MPEG2_CONTAINER_UL)
    };
    let mut desc_refs: Vec<[u8; 16]> = Vec::new();
    if !cfg.op_atom {
        desc_refs.push(uid(0xe));
        b.append(&set_klv(
            set_key(0x28),
            uid(0xe),
            &[
                local(0x3006, &u32b(video_source_track_id)),
                local(0x3004, video_container_ul),
                local(0x3201, video_codec_ul),
                local(0x3203, &u32b(128)),
                local(0x3202, &u32b(96)),
                local(0x320c, &[0u8]),
                local(0x320e, &rat(4, 3)),
                local(0x3301, &u32b(8)),
            ],
        ));
    }
    desc_refs.push(uid(0xee));
    b.append(&set_klv(
        set_key(0x48),
        uid(0xee),
        &[
            local(0x3006, &u32b(audio_source_track_id)),
            local(0x3004, &BWF_CONTAINER_UL),
            local(0x3d03, &rat(48000, 1)),
            local(0x3d07, &u32b(1)),
            local(0x3d01, &u32b(16)),
        ],
    ));
    b.append(&set_klv(
        set_key(0x44),
        uid(0x7),
        &[local(0x3f01, &ref_array(&desc_refs))],
    ));

    // Source sequences (with dummy clips) and source tracks.
    if !cfg.op_atom {
        b.append(&seq_klv(
            uid(0x63),
            &DATA_DEF_VIDEO,
            cfg.video_frames.len() as u64,
            &[uid(0x34)],
        ));
        b.append(&clip_klv(
            uid(0x34),
            &DATA_DEF_VIDEO,
            cfg.video_frames.len() as u64,
            vec![0u8; 32],
            0,
        ));
        b.append(&track_klv(
            uid(0x93),
            video_source_track_id,
            VIDEO_TRACK_NUMBER,
            (25, 1),
            uid(0x63),
        ));
    }
    b.append(&seq_klv(
        uid(0x64),
        &DATA_DEF_AUDIO,
        audio_duration,
        &[uid(0x35)],
    ));
    b.append(&clip_klv(
        uid(0x35),
        &DATA_DEF_AUDIO,
        audio_duration,
        vec![0u8; 32],
        0,
    ));
    b.append(&track_klv(
        uid(0x94),
        audio_source_track_id,
        AUDIO_TRACK_NUMBER,
        audio_edit,
        uid(0x64),
    ));

    // Source package.
    let sp_tracks: Vec<[u8; 16]> = if cfg.op_atom {
        vec![uid(0x94)]
    } else {
        vec![uid(0x93), uid(0x94)]
    };
    b.append(&set_klv(
        set_key(0x37),
        uid(0x2),
        &[
            local(0x4401, &umid(&PACKAGE_UL, &source_umid_id)),
            local(0x4403, &ref_array(&sp_tracks)),
            local(0x4701, &uid(0x7)),
        ],
    ));

    // EssenceContainerData.
    b.append(&set_klv(
        set_key(0x23),
        uid(0x10),
        &[
            local(0x2701, &umid(&PACKAGE_UL, &source_umid_id)),
            local(0x3f07, &u32b(1)),
            local(0x3f06, &u32b(2)),
        ],
    ));

    // Body partition, system item, essence.
    let body_offset = b.partition(3, 1, 2, op_ul, &BWF_CONTAINER_UL);
    b.append(&klv(&SYSTEM_ITEM_KEY, &[7u8; 8]));
    if cfg.op_atom {
        b.append(&klv(&essence_key(AUDIO_TRACK_NUMBER), &cfg.audio_chunks[0]));
    } else {
        for (i, frame) in cfg.video_frames.iter().enumerate() {
            b.append(&klv(&essence_key(VIDEO_TRACK_NUMBER), frame));
            b.append(&klv(&essence_key(AUDIO_TRACK_NUMBER), &cfg.audio_chunks[i]));
        }
    }

    // Footer partition with index segment.
    let footer_offset = b.partition(4, 1, 2, op_ul, &BWF_CONTAINER_UL);
    if !cfg.no_index {
        if cfg.op_atom {
            b.append(&set_klv(
                INDEX_SET_KEY,
                uid(0xf),
                &[
                    local(0x3f0b, &rat(48000, 1)),
                    local(0x3f0c, &u64b(0)),
                    local(0x3f0d, &u64b(0)),
                    local(0x3f05, &u32b(2)),
                    local(0x3f06, &u32b(2)),
                    local(0x3f07, &u32b(1)),
                ],
            ));
        } else {
            // FFmpeg's own example pattern: bucket-sorting these temporal
            // offsets yields pts [0, 3, 1, 2] in decode order, first_dts -1.
            let temporal_flags: [(i8, u8); 4] = [(0, 0x00), (1, 0x10), (1, 0x20), (-2, 0x20)];
            let mut entries = u32b(4);
            entries.extend_from_slice(&u32b(15));
            for (temporal, flags) in temporal_flags {
                entries.push(temporal as u8);
                entries.push(0);
                entries.push(flags);
                entries.extend_from_slice(&u64b(0));
                entries.extend_from_slice(&[0u8; 4]);
            }
            b.append(&set_klv(
                INDEX_SET_KEY,
                uid(0xf),
                &[
                    local(0x3f0b, &rat(25, 1)),
                    local(0x3f0c, &u64b(0)),
                    local(0x3f0d, &u64b(4)),
                    local(0x3f05, &u32b(0)),
                    local(0x3f06, &u32b(2)),
                    local(0x3f07, &u32b(1)),
                    local(0x3f0a, &entries),
                ],
            ));
        }
    }
    b.patch_footers(footer_offset);

    // Random index pack: two entries + footer offset + total length.
    if !cfg.no_index {
        let mut rip = u32b(1);
        rip.extend_from_slice(&u64b(body_offset));
        rip.extend_from_slice(&u32b(1));
        rip.extend_from_slice(&u64b(footer_offset));
        rip.extend_from_slice(&u64b(footer_offset));
        rip.extend_from_slice(&u32b(53));
        b.append(&klv(&RIP_KEY, &rip));
    }
    b.buf
}

fn tmp_path(name: &str) -> String {
    // Test processes run in parallel and share one TMPDIR (nextest runs each
    // test in its own process, and several checkouts can run on one machine).
    // A fixed file name lets one process truncate a file another process is
    // still reading, so scope the names to this process.
    std::env::temp_dir()
        .join(format!("oxmpeg-mxf-{}-{name}", std::process::id()))
        .to_string_lossy()
        .into_owned()
}

fn open_synthetic(name: &str, cfg: &Cfg) -> InputContext {
    let data = build_mxf(cfg);
    let path = tmp_path(name);
    std::fs::write(&path, &data).unwrap();
    InputContext::open(&path).unwrap()
}

fn read_all_packets(input: &mut InputContext) -> Vec<Packet> {
    let mut out = Vec::new();
    loop {
        match input.read_packet() {
            Ok(p) => out.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet failed: {e:?}"),
        }
    }
    out
}

fn op1a_cfg() -> Cfg {
    Cfg {
        op_atom: false,
        h264: false,
        video_frames: vec![
            b"frame0-video-data".to_vec(),
            b"f1".to_vec(),
            b"frame-two!!".to_vec(),
            b"last-frame".to_vec(),
        ],
        audio_chunks: vec![
            vec![0u8, 1, 2, 3],
            vec![4u8, 5, 6, 7],
            vec![8u8, 9, 10, 11],
            vec![12u8, 13, 14, 15],
        ],
        no_index: false,
    }
}

#[test]
fn demuxer_is_registered() {
    let factory = find_demuxer_by_name("mxf").expect("mxf demuxer not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "mxf");
    assert_eq!(desc.extensions, "mxf");
    assert_eq!(desc.mime_types, "application/mxf");
    assert!(factory.create().is_ok());
}

#[test]
fn probe_detects_header_partition() {
    let factory = find_demuxer_by_name("mxf").unwrap();
    let mut buf = HEADER_PARTITION_PREFIX.to_vec();
    buf.extend_from_slice(&[2, 4]);
    buf.extend_from_slice(&[0u8; 32]);
    let data = ProbeData {
        filename: "x.mxf",
        buf: &buf,
    };
    assert_eq!(factory.probe(&data), PROBE_SCORE_MAX);

    let mut shifted = vec![0u8; 5];
    shifted.extend_from_slice(&buf);
    let data = ProbeData {
        filename: "x.mxf",
        buf: &shifted,
    };
    assert_eq!(factory.probe(&data), PROBE_SCORE_MAX - 1);

    let data = ProbeData {
        filename: "x.mxf",
        buf: b"not an mxf file at all......",
    };
    assert_eq!(factory.probe(&data), 0);
    let data = ProbeData {
        filename: "x.mxf",
        buf: b"\x06\x0e",
    };
    assert_eq!(factory.probe(&data), 0);
}

#[test]
fn parses_synthetic_op1a_header() {
    let cfg = op1a_cfg();
    let input = open_synthetic("oxmpeg_mxf_unit_op1a.mxf", &cfg);
    assert_eq!(input.nb_streams(), 2);

    let v = input.stream(0).unwrap();
    assert_eq!(v.codec_params.codec_id, CodecId::Mpeg2video);
    assert_eq!(v.codec_params.media_type, MediaType::Video);
    assert_eq!(v.codec_params.width, 128);
    assert_eq!(v.codec_params.height, 96);
    assert_eq!(v.time_base, Rational::new(1, 25));
    assert_eq!(v.nb_frames, 4);

    let a = input.stream(1).unwrap();
    assert_eq!(a.codec_params.codec_id, CodecId::PcmS16le);
    assert_eq!(a.codec_params.media_type, MediaType::Audio);
    assert_eq!(a.codec_params.sample_rate, 48000);
    assert_eq!(a.codec_params.channel_layout.nb_channels, 1);
    assert_eq!(a.time_base, Rational::new(1, 48000));

    assert_eq!(input.metadata.get("company_name"), Some("OxmpegTest"));
    assert_eq!(input.metadata.get("product_name"), Some("MXF Muxer Test"));
    assert_eq!(
        input.metadata.get("operational_pattern_ul"),
        Some("060e2b34.04010101.0d010201.01010900")
    );
    assert_eq!(input.metadata.get("timecode"), Some("00:00:00:00"));
    assert_eq!(
        input.metadata.get("material_package_umid"),
        Some(format_umid(&PACKAGE_UL, &uid(0x100)).as_str())
    );
    assert_eq!(input.duration, 160_000);
}

#[test]
fn op1a_packets_match_essence_and_index_pts() {
    let cfg = op1a_cfg();
    let mut input = open_synthetic("oxmpeg_mxf_unit_op1a_pkts.mxf", &cfg);
    let pkts = read_all_packets(&mut input);
    assert_eq!(pkts.len(), 8);

    // Video packets carry index-derived pts/dts (see builder temporal
    // offsets [(0,..),(1,..),(1,..),(-2,..)] -> pts [0,3,1,2],
    // first_dts = -max(temporal) = -1).
    let expected_video: [(i64, i64, bool); 4] =
        [(0, -1, true), (3, 0, false), (1, 1, false), (2, 2, false)];
    let mut vi = 0usize;
    let mut ai = 0usize;
    for pkt in pkts.iter() {
        if pkt.stream_index == 0 {
            assert_eq!(
                pkt.data.data(),
                cfg.video_frames[vi].as_slice(),
                "video payload {vi}"
            );
            assert_eq!(
                (pkt.pts, pkt.dts),
                (expected_video[vi].0, expected_video[vi].1)
            );
            assert_eq!(pkt.flags.contains(PacketFlags::KEY), expected_video[vi].2);
            assert_eq!(pkt.duration, 1);
            vi += 1;
        } else {
            assert_eq!(pkt.stream_index, 1);
            assert_eq!(
                pkt.data.data(),
                cfg.audio_chunks[ai].as_slice(),
                "audio payload {ai}"
            );
            assert_eq!(pkt.pts, (ai * 2) as i64);
            assert_eq!(pkt.duration, 2);
            ai += 1;
        }
    }
    assert_eq!((vi, ai), (4, 4));
}

#[test]
fn opatom_clip_wrapped_pcm_is_split() {
    let payload: Vec<u8> = (0..9600u32).map(|i| (i % 251) as u8).collect();
    let cfg = Cfg {
        op_atom: true,
        h264: false,
        video_frames: Vec::new(),
        audio_chunks: vec![payload.clone()],
        no_index: false,
    };
    let mut input = open_synthetic("oxmpeg_mxf_unit_opatom.mxf", &cfg);
    assert_eq!(input.nb_streams(), 1);
    let a = input.stream(0).unwrap();
    assert_eq!(a.codec_params.codec_id, CodecId::PcmS16le);
    assert_eq!(a.codec_params.sample_rate, 48000);

    let pkts = read_all_packets(&mut input);
    assert_eq!(pkts.len(), 3);
    let sizes: Vec<usize> = pkts.iter().map(|p| p.data.data().len()).collect();
    assert_eq!(sizes, vec![3840, 3840, 1920]);
    let pts: Vec<i64> = pkts.iter().map(|p| p.pts).collect();
    assert_eq!(pts, vec![0, 1920, 3840]);
    let durations: Vec<i64> = pkts.iter().map(|p| p.duration).collect();
    assert_eq!(durations, vec![1920, 1920, 960]);
    let joined: Vec<u8> = pkts.iter().flat_map(|p| p.data.data().to_vec()).collect();
    assert_eq!(joined, payload);
}

#[test]
fn h264_essence_codec_ul_maps_to_h264() {
    let mut cfg = op1a_cfg();
    cfg.h264 = true;
    let input = open_synthetic("oxmpeg_mxf_unit_h264.mxf", &cfg);
    let v = input.stream(0).unwrap();
    assert_eq!(v.codec_params.codec_id, CodecId::H264);
    assert_eq!(v.codec_params.width, 128);
    assert_eq!(v.codec_params.height, 96);
}

#[test]
fn aac_and_pcm_codec_uls_map() {
    let aac_legacy: [u8; 16] = [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x02, 0x02, 0x02, 0x03, 0x03, 0x01,
        0x00,
    ];
    assert_eq!(lookup_codec_ul(&aac_legacy), CodecId::Aac);
    let aac_381: [u8; 16] = [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0d, 0x04, 0x02, 0x02, 0x02, 0x04, 0x04, 0x00,
        0x00,
    ];
    assert_eq!(lookup_codec_ul(&aac_381), CodecId::Aac);
    let pcm: [u8; 16] = [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x01, 0x00, 0x00, 0x00,
        0x00,
    ];
    assert_eq!(lookup_codec_ul(&pcm), CodecId::PcmS16le);
    assert_eq!(
        data_definition_media_type(&DATA_DEF_VIDEO),
        MediaType::Video
    );
    assert_eq!(
        data_definition_media_type(&DATA_DEF_AUDIO),
        MediaType::Audio
    );
    // JPEG 2000 container: wrapping indicator byte 14, 2 = clip-wrapped.
    let mut j2k: [u8; 16] = [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x07, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x0c, 0x02,
        0x00,
    ];
    assert_eq!(wrapping_kind(&j2k, false), Wrapping::Clip);
    j2k[14] = 1;
    assert_eq!(wrapping_kind(&j2k, false), Wrapping::Frame);
    assert_eq!(wrapping_kind(&j2k, true), Wrapping::Clip);
}

#[test]
fn rejects_mxf_without_essence() {
    let mut b = Builder::new();
    b.partition(2, 0, 0, &OP1A_UL, &MPEG2_CONTAINER_UL);
    let mut primer = u32b(0);
    primer.extend_from_slice(&u32b(18));
    b.append(&klv(&PRIMER_KEY, &primer));
    let path = tmp_path("oxmpeg_mxf_unit_no_essence.mxf");
    std::fs::write(&path, &b.buf).unwrap();
    assert!(InputContext::open(&path).is_err());
}

fn find_program(name: &str) -> Option<String> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths).find_map(|dir| {
            let p = dir.join(name);
            p.is_file().then(|| p.to_string_lossy().into_owned())
        })
    })
}

/// Generates a multi-track MXF (video + two PCM audio tracks) with ffmpeg and
/// compares the packet list of every stream against ffprobe -show_packets:
/// one stream per essence track, SID-based essence distribution and a separate
/// edit-unit counter per track.
#[test]
fn ffmpeg_generated_multitrack_packets_match_ffprobe() {
    let (Some(ffmpeg), Some(ffprobe)) = (find_program("ffmpeg"), find_program("ffprobe")) else {
        eprintln!("SKIP: ffmpeg/ffprobe not available");
        return;
    };
    let path = tmp_path("oxmpeg_mxf_multitrack.mxf");
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000",
            "-map",
            "0",
            "-map",
            "1",
            "-map",
            "2",
            "-t",
            "1",
            "-c:v",
            "mpeg2video",
            "-c:a",
            "pcm_s16le",
            "-f",
            "mxf",
            path.as_str(),
        ])
        .status()
        .unwrap();
    if !status.success() {
        eprintln!("SKIP: ffmpeg could not write a multi-track MXF");
        return;
    }
    let out = std::process::Command::new(&ffprobe)
        .args([
            "-hide_banner",
            "-show_packets",
            "-show_entries",
            "packet=stream_index,pts,size",
            "-of",
            "csv",
            path.as_str(),
        ])
        .output()
        .unwrap();
    // CSV packet rows are `packet,<stream_index>,<pts>,<size>`; the field
    // order is ffprobe's fixed packet order, not the requested one.
    let expected: Vec<(usize, i64, usize)> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let mut f = line.split(',');
            if f.next()? != "packet" {
                return None;
            }
            let stream = f.next()?.parse().ok()?;
            let pts = f.next()?.parse().ok()?;
            let size = f.next()?.parse().ok()?;
            Some((stream, pts, size))
        })
        .collect();
    assert!(!expected.is_empty(), "ffprobe returned no packets");

    let mut input = InputContext::open(&path).unwrap();
    assert_eq!(input.nb_streams(), 3, "one stream per essence track");
    let pkts = read_all_packets(&mut input);
    let ours: Vec<(usize, i64, usize)> = pkts
        .iter()
        .map(|p| (p.stream_index, p.pts, p.data.size()))
        .collect();
    assert_eq!(ours, expected);
}

#[test]
fn timecode_and_timestamp_formatting() {
    assert_eq!(
        format_timecode(0, 25, false).as_deref(),
        Some("00:00:00:00")
    );
    assert_eq!(
        format_timecode(1800, 30, true).as_deref(),
        Some("00:01:00;02")
    );
    // 2024-01-02 03:04:05.120 encoded as an MXF timestamp.
    let ts: u64 = (2024u64 << 48)
        | (1u64 << 40)
        | (2u64 << 32)
        | (3u64 << 24)
        | (4u64 << 16)
        | (5u64 << 8)
        | 30;
    assert_eq!(
        mxf_timestamp_to_iso(ts).as_deref(),
        Some("2024-01-02T03:04:05.120000Z")
    );
    assert_eq!(mxf_timestamp_to_iso(0), None);
}

#[test]
fn fate_sony_xavc_packets_and_seek_match_ffprobe() {
    // The single MXF sample in the local FATE suite. Reference packet list:
    //   ffprobe -show_packets \
    //       -show_entries packet=stream_index,pts,dts,duration,size,pos \
    //       -of csv h264/SonyXAVC_LongGOP_green_pixelation_early_Frames.MXF
    // Timestamps are in each stream's time base.
    let Some(path) = std::env::var_os("FATE_SUITE").map(|d| {
        std::path::PathBuf::from(d).join("h264/SonyXAVC_LongGOP_green_pixelation_early_Frames.MXF")
    }) else {
        eprintln!("SKIP: no FATE_SUITE");
        return;
    };
    if !path.exists() {
        eprintln!("SKIP: sample missing");
        return;
    }
    let expected: &[(usize, i64, i64, i64, usize, i64)] = &[
        (0, 2, -1, 1, 553248, 1049088),
        (1, 0, 0, 1920, 5760, 1602560),
        (2, 0, 0, 1920, 5760, 1608704),
        (3, 0, 0, 1920, 5760, 1614848),
        (4, 0, 0, 1920, 5760, 1620992),
        (5, 0, 0, 1, 150, 1627136),
        (0, 0, 0, 1, 119985, 1628672),
        (1, 1920, 1920, 1920, 5760, 1748992),
        (2, 1920, 1920, 1920, 5760, 1755136),
        (3, 1920, 1920, 1920, 5760, 1761280),
        (4, 1920, 1920, 1920, 5760, 1767424),
        (5, 1, 1, 1, 150, 1773568),
        (0, 1, 1, 1, 98815, 1775104),
        (1, 3840, 3840, 1920, 5760, 1874432),
        (2, 3840, 3840, 1920, 5760, 1880576),
        (3, 3840, 3840, 1920, 5760, 1886720),
        (4, 3840, 3840, 1920, 5760, 1892864),
        (5, 2, 2, 1, 150, 1899008),
        (0, 5, 2, 1, 257022, 1900544),
        (1, 5760, 5760, 1920, 5760, 2158080),
        (2, 5760, 5760, 1920, 5760, 2164224),
        (3, 5760, 5760, 1920, 5760, 2170368),
        (4, 5760, 5760, 1920, 5760, 2176512),
        (5, 3, 3, 1, 150, 2182656),
        (0, 3, 3, 1, 123833, 2184192),
        (1, 7680, 7680, 1920, 5760, 2308096),
        (2, 7680, 7680, 1920, 5760, 2314240),
        (3, 7680, 7680, 1920, 5760, 2320384),
        (4, 7680, 7680, 1920, 5760, 2326528),
        (5, 4, 4, 1, 150, 2332672),
        (0, 4, 4, 1, 117099, 2334208),
        (1, 9600, 9600, 1920, 5760, 2451456),
        (2, 9600, 9600, 1920, 5760, 2457600),
        (3, 9600, 9600, 1920, 5760, 2463744),
        (4, 9600, 9600, 1920, 5760, 2469888),
        (5, 5, 5, 1, 150, 2476032),
        (0, 8, 5, 1, 82412, 2477568),
    ];

    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    assert_eq!(input.nb_streams(), 6);
    let pkts = read_all_packets(&mut input);
    assert_eq!(pkts.len(), expected.len());
    for (i, (pkt, exp)) in pkts.iter().zip(expected).enumerate() {
        assert_eq!(
            (
                pkt.stream_index,
                pkt.pts,
                pkt.dts,
                pkt.duration,
                pkt.data.size(),
                pkt.pos
            ),
            *exp,
            "packet {i}"
        );
    }

    // A target past the 7 frames present in this truncated sample seeks past
    // EOF: ffprobe -read_intervals 2%+0.4 prints no packets.
    input.seek(0, 50, SeekFlags::BACKWARD).unwrap();
    assert!(matches!(input.read_packet(), Err(Error::Eof)));

    // Seeking back into the file restores the counters and read position.
    // ffprobe -read_intervals 0.2%+0.2 seeks to edit unit 5 with
    // AVSEEK_FLAG_BACKWARD; the index maps that back to the first keyframe
    // (edit unit 0), so FFmpeg re-reads from the essence start. Its CSV output
    // is `expected` without the final packet, which ffprobe drops as corrupt
    // at the EOF of this truncated sample.
    input.seek(0, 5, SeekFlags::BACKWARD).unwrap();
    let after_seek = read_all_packets(&mut input);
    let fields = |p: &Packet| {
        (
            p.stream_index,
            p.pts,
            p.dts,
            p.duration,
            p.data.size(),
            p.pos,
        )
    };
    assert_eq!(after_seek.len(), expected.len());
    for (i, (pkt, exp)) in after_seek.iter().zip(expected).enumerate() {
        assert_eq!(fields(pkt), *exp, "packet {i} after seek");
    }

    // Seeking on an audio stream goes through the same index table, with the
    // timestamp first rescaled from samples to edit units.
    input.seek(1, 4800, SeekFlags::BACKWARD).unwrap();
    let first = input.read_packet().unwrap();
    assert_eq!((first.stream_index, first.pts, first.pos), (0, 2, 1049088));
}

#[test]
fn seek_indexless_no_bitrate_returns_invalid_data() {
    let mut demux = MxfDemuxer::new();
    demux.header_read = true;
    demux.bit_rate = 0;
    demux.file_size = 64;
    demux.tracks.push(TrackState {
        active: true,
        track_number: VIDEO_TRACK_NUMBER,
        body_sid: 1,
        index_sid: 0,
        edit_rate: Rational::new(25, 1),
        wrapping: Wrapping::Frame,
        intra_only: false,
        media_type: MediaType::Video,
        codec_id: CodecId::Mpeg2video,
        sample_rate: 0,
        counter: 0,
        ptses: None,
        edit_units_per_packet: 1,
        bytes_per_unit: 0,
        original_duration: 4,
        stream_time_base: Rational::new(1, 25),
    });
    // No segments, no bit_rate => FFmpeg returns AVERROR_INVALIDDATA.
    let path = tmp_path("oxmpeg_mxf_noindex_nobitrate.mxf");
    std::fs::write(&path, vec![0u8; 64]).unwrap();
    let mut io = BufferedIo::new(Box::new(oxmpeg_format::io::FileIo::open(&path).unwrap()));
    let err = demux
        .seek_with_index(&mut io, 0, 0, SeekFlags::BACKWARD)
        .unwrap_err();
    assert!(matches!(err, Error::InvalidData));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn seek_indexless_uses_bitrate_byte_fallback() {
    // Build an OP1a-like file but omit the IndexTableSegment.
    let mut cfg = op1a_cfg();
    cfg.no_index = true;
    let mut input = open_synthetic("oxmpeg_mxf_unit_noindex_seek.mxf", &cfg);
    assert_eq!(input.nb_streams(), 2);

    // Read one packet to prove the file is demuxable.
    let first = input.read_packet().unwrap();
    assert_eq!(first.stream_index, 0);

    // No index segments means the old code returned PatchwelcomeNotImplemented.
    // The bit_rate fallback should seek (approx byte position) and succeed.
    // timestamp 0 in 1/25 stream timebase => 0 seconds => seekpos 0.
    input.seek(0, 0, SeekFlags::BACKWARD).unwrap();
    let after = input.read_packet().unwrap();
    assert_eq!(after.stream_index, 0);
    assert_eq!(after.pos, first.pos);
    // Counter update must match FFmpeg's common post-seek loop: for a video
    // stream at edit-unit 0 the sample counter is 0, so the first packet's
    // timestamp matches the initial read.
    assert_eq!(after.pts, first.pts);
    assert_eq!(after.dts, first.dts);

    // A later timestamp maps to a non-negative byte position; seek must still
    // succeed rather than failing (FFmpeg does not clamp to file_size).
    input.seek(0, 2, SeekFlags::BACKWARD).unwrap();
    let pkt = input.read_packet().unwrap();
    // We landed somewhere valid in the file; packet must belong to a known stream.
    assert!(pkt.stream_index < 2);
}

#[test]
fn seek_indexless_bitrate_byte_seek_position() {
    // Directly validates FFmpeg's formula:
    // seconds = av_rescale_q(sample_time, st->time_base, {1,1})
    // seekpos = (bit_rate * seconds) >> 3
    // FFmpeg does not clamp to file_size; the seek target is passed through.
    let mut demux = MxfDemuxer::new();
    demux.header_read = true;
    demux.bit_rate = 8_000_000; // 8 Mb/s
    demux.file_size = 10_000_000;
    demux.tracks.push(TrackState {
        active: true,
        track_number: VIDEO_TRACK_NUMBER,
        body_sid: 1,
        index_sid: 0,
        edit_rate: Rational::new(25, 1),
        wrapping: Wrapping::Frame,
        intra_only: false,
        media_type: MediaType::Video,
        codec_id: CodecId::Mpeg2video,
        sample_rate: 0,
        counter: 99,
        ptses: None,
        edit_units_per_packet: 1,
        bytes_per_unit: 0,
        original_duration: 100,
        stream_time_base: Rational::new(1, 25),
    });

    let path = tmp_path("oxmpeg_mxf_noindex_bytepos.mxf");
    std::fs::write(&path, vec![0u8; 4_000_000]).unwrap();
    let mut io = BufferedIo::new(Box::new(oxmpeg_format::io::FileIo::open(&path).unwrap()));

    // timestamp 50 in 1/25 timebase => 2 seconds; seekpos = (8_000_000 * 2) >> 3 = 2_000_000
    demux
        .seek_with_index(&mut io, 0, 50, SeekFlags::BACKWARD)
        .unwrap();
    assert_eq!(io.tell().unwrap(), 2_000_000);
    // Post-seek counter update (FFmpeg common loop): video track_edit_unit is
    // the seek sample_time (edit units). For 1/25 tb, timestamp 50 == 50 edit
    // units and sample_count for video == edit_unit.
    assert_eq!(demux.tracks[0].counter, 50);

    // Negative timestamp clamps to 0 seconds => seekpos 0.
    demux
        .seek_with_index(&mut io, 0, -10, SeekFlags::BACKWARD)
        .unwrap();
    assert_eq!(io.tell().unwrap(), 0);
    assert_eq!(demux.tracks[0].counter, 0);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn seek_indexless_audio_converts_to_edit_units_before_byte_seek() {
    // FFmpeg converts audio sample_time (st->time_base) to edit units before
    // the no-index branch, then computes seconds from edit units and updates
    // all track counters via the common post-seek loop.
    let mut demux = MxfDemuxer::new();
    demux.header_read = true;
    demux.bit_rate = 8_000_000; // 8 Mb/s
    demux.file_size = 10_000_000;
    demux.tracks.push(TrackState {
        active: true,
        track_number: AUDIO_TRACK_NUMBER,
        body_sid: 1,
        index_sid: 0,
        edit_rate: Rational::new(25, 1),
        wrapping: Wrapping::Frame,
        intra_only: false,
        media_type: MediaType::Audio,
        codec_id: CodecId::PcmS16le,
        sample_rate: 48000,
        counter: 0,
        ptses: None,
        edit_units_per_packet: 1,
        bytes_per_unit: 0,
        original_duration: 250,
        stream_time_base: Rational::new(1, 48000),
    });

    let path = tmp_path("oxmpeg_mxf_noindex_audio_seek.mxf");
    std::fs::write(&path, vec![0u8; 4_000_000]).unwrap();
    let mut io = BufferedIo::new(Box::new(oxmpeg_format::io::FileIo::open(&path).unwrap()));

    // 48000 samples @ 1/48000 = 1 second. Converted to edit units: 25.
    // seconds = 1, seekpos = (8_000_000 * 1) >> 3 = 1_000_000.
    demux
        .seek_with_index(&mut io, 0, 48_000, SeekFlags::BACKWARD)
        .unwrap();
    assert_eq!(io.tell().unwrap(), 1_000_000);
    // Counter update uses edit units: compute_sample_count(audio, 25) = 48000.
    assert_eq!(demux.tracks[0].counter, 48_000);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn timestamp_seek_forward_backward_zero() {
    let Some(path) = std::env::var_os("FATE_SUITE").map(|d| {
        std::path::PathBuf::from(d).join("h264/SonyXAVC_LongGOP_green_pixelation_early_Frames.MXF")
    }) else {
        eprintln!("SKIP: no FATE_SUITE");
        return;
    };
    if !path.exists() {
        eprintln!("SKIP: sample missing");
        return;
    }
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    // seek to 0
    input.seek(0, 0, SeekFlags::BACKWARD).unwrap();
    let p0 = input.read_packet().unwrap();
    assert_eq!(p0.stream_index, 0);

    // seek forward timestamp 3840 (edit units)
    input.seek(0, 3840, SeekFlags::BACKWARD).unwrap();
    let pf = input.read_packet().unwrap();
    assert_eq!(pf.pts, 2); // maps back to keyframe edit unit 0? at least no panic

    // seek back to 0
    input.seek(0, 0, SeekFlags::BACKWARD).unwrap();
    let p0b = input.read_packet().unwrap();
    assert_eq!(p0b.stream_index, 0);
}
