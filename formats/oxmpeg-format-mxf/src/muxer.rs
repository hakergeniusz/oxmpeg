#![forbid(unsafe_code)]
//! Minimal OP1a MXF muxer for PCM audio, following the OP1a layout of
//! FFmpeg's `libavformat/mxfenc.c` (LGPL-2.1-or-later).
//!
//! Layout written:
//!
//! - header partition (open at first, rewritten closed at trailer time when
//!   the output is seekable), followed by a primer pack and the header
//!   metadata sets (Preface, Identification, ContentStorage, MaterialPackage,
//!   SourcePackage, one Track/Sequence/SourceClip chain per package,
//!   WaveAudioDescriptor and EssenceContainerData);
//! - one body partition carrying the PCM essence elements as BWF (SMPTE
//!   ST 382) KLVs;
//! - footer partition and random index pack.
//!
//! Scope: exactly one audio stream, PCM signed little-endian 16/24/32-bit,
//! written into the BWF essence container. The EditRate of every track is the
//! sampling rate (like FFmpeg's OPAtom audio edit rate), so any sample rate
//! works and one input packet is one essence element.
//!
//! Not written (deliberately, documented gaps): index table segments, system
//! items (timecode track), run-in, OPAtom or D-10 mappings, multiple essence
//! containers or streams, AES3 packing, encrypted or compressed essence. The
//! header partition stays open if the output cannot seek.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::trace;

/// KAG size in bytes. Essence KLVs and partition packs start on KAG
/// boundaries, padded with fill KLVs (FFmpeg's `KAG_SIZE`).
const KAG_SIZE: u64 = 512;
/// BodySID / IndexSID of the single body partition. No index is written, so
/// IndexSID is 0 everywhere and EssenceContainerData only declares the BodySID.
const BODY_SID: u32 = 1;
/// TrackID of the single audio track (FFmpeg uses `st->index + 2`; the
/// timecode track consumes 1).
const AUDIO_TRACK_ID: u32 = 2;
/// Offset of `HeaderByteCount` inside a partition pack: 16-byte key,
/// 4-byte BER length, 8 bytes of version/KAG, then ThisPartition,
/// PreviousPartition and FooterPartition.
const PARTITION_HEADER_BYTE_COUNT_FIELD: usize = 52;
/// Offset of `FooterPartition` inside a partition pack.
const PARTITION_FOOTER_FIELD: u64 = 44;

// ---------------------------------------------------------------------------
// Keys and ULs (mxfenc.c, mxf.c)
// ---------------------------------------------------------------------------

const OP1A_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x01, 0x09, 0x00,
];
const DATA_DEF_AUDIO: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x01, 0x03, 0x02, 0x02, 0x02, 0x00, 0x00, 0x00,
];
/// BWF essence container (ST 382), the plain-PCM mapping the demuxer knows.
const BWF_CONTAINER_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x06, 0x01, 0x00,
];
const PCM_CODEC_UL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x02, 0x02, 0x01, 0x00, 0x00, 0x00, 0x00,
];
/// BWF essence element key; bytes 12..16 are the source track number.
const AES3_ELEMENT_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x16, 0x01, 0x01, 0x00,
];
const PRIMER_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x05, 0x01, 0x00,
];
const RIP_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x11, 0x01, 0x00,
];
const FILL_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x10, 0x01, 0x00, 0x00, 0x00,
];

fn partition_key(kind: u8, status: u8) -> [u8; 16] {
    [
        0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, kind, status,
        0x00,
    ]
}

/// Header metadata set key: `06 0e 2b 34 02 53 01 01 0d 01 01 01 01 01 xx yy 00`.
fn set_key(suffix24: u32) -> [u8; 16] {
    let mut key = [
        0x06, 0x0e, 0x2b, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00,
        0x00,
    ];
    key[13] = (suffix24 >> 16) as u8;
    key[14] = (suffix24 >> 8) as u8;
    key[15] = suffix24 as u8;
    key
}

// Metadata set type numbers (`enum MXFMetadataSetType` in mxf.h), used as the
// middle of the instance UUIDs.
const KIND_MATERIAL_PACKAGE: u16 = 1;
const KIND_SOURCE_PACKAGE: u16 = 2;
const KIND_SOURCE_CLIP: u16 = 3;
const KIND_SEQUENCE: u16 = 6;
const KIND_TRACK: u16 = 9;
const KIND_PREFACE: u16 = 11;
const KIND_IDENTIFICATION: u16 = 12;
const KIND_CONTENT_STORAGE: u16 = 13;
const KIND_SUB_DESCRIPTOR: u16 = 14;
const KIND_ESSENCE_CONTAINER_DATA: u16 = 16;

/// Deterministic instance UUID base (FFmpeg randomizes this unless
/// `-bitexact`; a fixed base keeps the output reproducible).
const UUID_BASE: [u8; 10] = *b"Oxmpeg-MXF";

fn uuid(kind: u16, instance: u32) -> [u8; 16] {
    let mut u = [0u8; 16];
    u[..10].copy_from_slice(&UUID_BASE);
    u[10..12].copy_from_slice(&kind.to_be_bytes());
    u[12..16].copy_from_slice(&instance.to_be_bytes());
    u
}

/// UMID: 13-byte UMID UL, 3-byte instance number, 15-byte material number and
/// the package type byte (mxf_write_umid()).
fn umid(instance: u8) -> Vec<u8> {
    const UMID_UL: [u8; 13] = [
        0x06, 0x0a, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x01, 0x0d, 0x00, 0x13,
    ];
    const MATERIAL_ID: [u8; 15] = *b"Oxmpeg-MXF-MAT\0";
    let mut out = UMID_UL.to_vec();
    out.extend_from_slice(&[0, 0, 0]);
    out.extend_from_slice(&MATERIAL_ID);
    out.push(instance);
    out
}

/// Local tag -> property UID for every tag this muxer writes
/// (mxf_local_tag_batch in mxfenc.c).
const LOCAL_TAG_ULS: &[(u16, [u8; 16])] = &[
    (
        0x3c0a,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x15, 0x02, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3b02,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x10, 0x02, 0x04,
            0x00, 0x00,
        ],
    ),
    (
        0x3b05,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x01, 0x05, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3b07,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x01, 0x04, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3b06,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x06, 0x04,
            0x00, 0x00,
        ],
    ),
    (
        0x3b03,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x02, 0x01,
            0x00, 0x00,
        ],
    ),
    (
        0x3b09,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x02, 0x02, 0x03, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3b0a,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x02, 0x02, 0x10, 0x02, 0x01,
            0x00, 0x00,
        ],
    ),
    (
        0x3b0b,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x02, 0x02, 0x10, 0x02, 0x02,
            0x00, 0x00,
        ],
    ),
    (
        0x3c09,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x01, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3c01,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x02, 0x01,
            0x00, 0x00,
        ],
    ),
    (
        0x3c02,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x03, 0x01,
            0x00, 0x00,
        ],
    ),
    (
        0x3c03,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x04, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3c04,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x05, 0x01,
            0x00, 0x00,
        ],
    ),
    (
        0x3c05,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x07, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3c06,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x10, 0x02, 0x03,
            0x00, 0x00,
        ],
    ),
    (
        0x3c07,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x0a, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3c08,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x20, 0x07, 0x01, 0x06, 0x01,
            0x00, 0x00,
        ],
    ),
    (
        0x1901,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x05, 0x01,
            0x00, 0x00,
        ],
    ),
    (
        0x1902,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x05, 0x02,
            0x00, 0x00,
        ],
    ),
    (
        0x2701,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x06, 0x01, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3f07,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x04, 0x01, 0x03, 0x04, 0x04, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3f06,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x04, 0x01, 0x03, 0x04, 0x05, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x4401,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x15, 0x10, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x4405,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x10, 0x01, 0x03,
            0x00, 0x00,
        ],
    ),
    (
        0x4404,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x10, 0x02, 0x05,
            0x00, 0x00,
        ],
    ),
    (
        0x4403,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x06, 0x05,
            0x00, 0x00,
        ],
    ),
    (
        0x4701,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x02, 0x03,
            0x00, 0x00,
        ],
    ),
    (
        0x4801,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x01, 0x07, 0x01, 0x01, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x4804,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x01, 0x04, 0x01, 0x03, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x4b01,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x05, 0x30, 0x04, 0x05, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x4b02,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x03, 0x01, 0x03,
            0x00, 0x00,
        ],
    ),
    (
        0x4803,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x02, 0x04,
            0x00, 0x00,
        ],
    ),
    (
        0x0201,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x07, 0x01, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x0202,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x02, 0x01, 0x01, 0x03,
            0x00, 0x00,
        ],
    ),
    (
        0x1001,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x06, 0x09,
            0x00, 0x00,
        ],
    ),
    (
        0x1201,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x01, 0x03, 0x01, 0x04,
            0x00, 0x00,
        ],
    ),
    (
        0x1101,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x03, 0x01, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x1102,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x03, 0x02, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3006,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x06, 0x01, 0x01, 0x03, 0x05, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3001,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x06, 0x01, 0x01, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3004,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x06, 0x01, 0x01, 0x04, 0x01, 0x02,
            0x00, 0x00,
        ],
    ),
    (
        0x3d02,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x04, 0x04, 0x02, 0x03, 0x01, 0x04, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3d03,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x03, 0x01, 0x01, 0x01,
            0x00, 0x00,
        ],
    ),
    (
        0x3d07,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x01, 0x01, 0x04, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3d01,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x04, 0x04, 0x02, 0x03, 0x03, 0x04, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3d06,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x02, 0x04, 0x02, 0x00, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3d0a,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x03, 0x02, 0x01, 0x00,
            0x00, 0x00,
        ],
    ),
    (
        0x3d09,
        [
            0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x03, 0x03, 0x05, 0x00,
            0x00, 0x00,
        ],
    ),
];

// ---------------------------------------------------------------------------
// KLV helpers
// ---------------------------------------------------------------------------

fn ber_shortest(len: usize) -> Vec<u8> {
    if len < 128 {
        return vec![len as u8];
    }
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

fn push_klv(out: &mut Vec<u8>, key: &[u8; 16], payload: &[u8], ber4: bool) {
    out.extend_from_slice(key);
    if ber4 && payload.len() <= u32::MAX as usize {
        let len = payload.len() as u32;
        out.push(0x83);
        out.extend_from_slice(&len.to_be_bytes()[1..]);
    } else {
        out.extend_from_slice(&ber_shortest(payload.len()));
    }
    out.extend_from_slice(payload);
}

fn klv_vec(key: &[u8; 16], payload: &[u8], ber4: bool) -> Vec<u8> {
    let mut out = Vec::new();
    push_klv(&mut out, key, payload, ber4);
    out
}

/// FFmpeg's `klv_fill_size()`: total size of the fill KLV needed so the next
/// KLV starts on a KAG boundary (0 when already aligned).
fn klv_fill_size(size: u64) -> u64 {
    let pad = KAG_SIZE - (size & (KAG_SIZE - 1));
    if pad < 20 {
        pad + KAG_SIZE
    } else {
        pad & (KAG_SIZE - 1)
    }
}

fn push_fill(out: &mut Vec<u8>) {
    let pad = klv_fill_size(out.len() as u64);
    if pad >= 20 {
        push_klv(out, &FILL_KEY, &vec![0u8; (pad - 20) as usize], true);
    }
}

fn write_fill(io: &mut BufferedIo) -> Result<()> {
    let pad = klv_fill_size(io.tell()?);
    if pad >= 20 {
        let buf = klv_vec(&FILL_KEY, &vec![0u8; (pad - 20) as usize], true);
        io.write_all(&buf)?;
    }
    Ok(())
}

fn push_local(out: &mut Vec<u8>, tag: u16, value: &[u8]) {
    debug_assert!(value.len() <= u16::MAX as usize);
    out.extend_from_slice(&tag.to_be_bytes());
    out.extend_from_slice(&(value.len() as u16).to_be_bytes());
    out.extend_from_slice(value);
}

fn refs_value(refs: &[[u8; 16]]) -> Vec<u8> {
    let mut v = Vec::with_capacity(8 + refs.len() * 16);
    v.extend_from_slice(&(refs.len() as u32).to_be_bytes());
    v.extend_from_slice(&16u32.to_be_bytes());
    for r in refs {
        v.extend_from_slice(r);
    }
    v
}

fn rational_value(num: u32, den: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(8);
    v.extend_from_slice(&num.to_be_bytes());
    v.extend_from_slice(&den.to_be_bytes());
    v
}

fn utf16be_z(s: &str) -> Vec<u8> {
    let mut v = Vec::new();
    for u in s.encode_utf16().chain(std::iter::once(0)) {
        v.extend_from_slice(&u.to_be_bytes());
    }
    v
}

fn push_set(out: &mut Vec<u8>, suffix24: u32, instance: [u8; 16], locals: &[(u16, Vec<u8>)]) {
    let mut payload = Vec::new();
    push_local(&mut payload, 0x3c0a, &instance);
    for (tag, value) in locals {
        push_local(&mut payload, *tag, value);
    }
    push_klv(out, &set_key(suffix24), &payload, false);
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct StreamInfo {
    sample_rate: u32,
    channels: u32,
    bits: u32,
    block_align: u32,
}

impl StreamInfo {
    fn from_params(params: &CodecParameters) -> Result<Self> {
        if params.media_type != MediaType::Audio {
            return Err(Error::InvalidArgument);
        }
        let bits = match params.codec_id {
            CodecId::PcmS16le => 16,
            CodecId::PcmS24le => 24,
            CodecId::PcmS32le => 32,
            _ => return Err(Error::InvalidArgument),
        };
        if params.sample_rate == 0 || params.channel_layout.nb_channels <= 0 {
            return Err(Error::InvalidArgument);
        }
        let channels = params.channel_layout.nb_channels as u32;
        let computed = channels
            .checked_mul(bits / 8)
            .ok_or(Error::InvalidArgument)?;
        let block_align = if params.block_align > 0 {
            params.block_align
        } else {
            computed
        };
        // The demuxer derives bytes per edit unit from channels and bit
        // depth, so a conflicting BlockAlign would desynchronize durations.
        if block_align != computed {
            return Err(Error::InvalidArgument);
        }
        Ok(Self {
            sample_rate: params.sample_rate,
            channels,
            bits,
            block_align,
        })
    }
}

/// Values stored in a partition pack, grouped so the builder keeps a
/// readable signature (FFmpeg passes them as separate arguments).
#[derive(Debug, Clone, Copy, Default)]
struct PartitionFields {
    this_partition: u64,
    previous_partition: u64,
    footer_partition: u64,
    header_byte_count: u64,
    index_sid: u32,
    body_sid: u32,
}

pub(crate) struct MxfMuxer {
    stream: Option<StreamInfo>,
    /// Total samples written, in edit units (EditRate is the sampling rate).
    duration: u64,
    header_len: u64,
    body_partition_offset: u64,
    header_written: bool,
    trailer_written: bool,
}

impl Default for MxfMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MxfMuxer {
    pub(crate) fn new() -> Self {
        Self {
            stream: None,
            duration: 0,
            header_len: 0,
            body_partition_offset: 0,
            header_written: false,
            trailer_written: false,
        }
    }

    fn partition_payload(fields: PartitionFields) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&1u16.to_be_bytes()); // major version
        p.extend_from_slice(&3u16.to_be_bytes()); // minor version
        p.extend_from_slice(&(KAG_SIZE as u32).to_be_bytes());
        for v in [
            fields.this_partition,
            fields.previous_partition,
            fields.footer_partition,
            fields.header_byte_count,
            0, // index byte count: no index table segments are written
        ] {
            p.extend_from_slice(&v.to_be_bytes());
        }
        p.extend_from_slice(&fields.index_sid.to_be_bytes());
        p.extend_from_slice(&0u64.to_be_bytes()); // body offset
        p.extend_from_slice(&fields.body_sid.to_be_bytes());
        p.extend_from_slice(&OP1A_UL);
        p.extend_from_slice(&refs_value(&[BWF_CONTAINER_UL]));
        p
    }

    fn partition(kind: u8, status: u8, fields: PartitionFields) -> Vec<u8> {
        let payload = Self::partition_payload(fields);
        klv_vec(&partition_key(kind, status), &payload, true)
    }

    fn primer_pack(&self) -> Vec<u8> {
        let tags: Vec<u16> = LOCAL_TAG_ULS.iter().map(|(tag, _)| *tag).collect();
        let mut payload = Vec::with_capacity(8 + tags.len() * 18);
        payload.extend_from_slice(&(tags.len() as u32).to_be_bytes());
        payload.extend_from_slice(&18u32.to_be_bytes());
        for tag in &tags {
            let uid = LOCAL_TAG_ULS
                .iter()
                .find(|(t, _)| t == tag)
                .map(|(_, u)| *u)
                .unwrap_or([0u8; 16]);
            payload.extend_from_slice(&tag.to_be_bytes());
            payload.extend_from_slice(&uid);
        }
        klv_vec(&PRIMER_KEY, &payload, false)
    }

    fn metadata_sets(&self, info: &StreamInfo, duration: u64) -> Vec<u8> {
        let mut out = Vec::new();
        let edit_rate = rational_value(info.sample_rate, 1);
        let sample_rate = rational_value(info.sample_rate, 1);
        let mut version = Vec::with_capacity(10);
        for part in [0u16, 1, 0, 0, 0] {
            version.extend_from_slice(&part.to_be_bytes());
        }

        // Preface.
        push_set(
            &mut out,
            0x012f00,
            uuid(KIND_PREFACE, 0),
            &[
                (0x3b02, 0u64.to_be_bytes().to_vec()),
                (0x3b05, 259u16.to_be_bytes().to_vec()),
                (0x3b07, 1u32.to_be_bytes().to_vec()),
                (0x3b06, refs_value(&[uuid(KIND_IDENTIFICATION, 0)])),
                (0x3b03, uuid(KIND_CONTENT_STORAGE, 0).to_vec()),
                (0x3b09, OP1A_UL.to_vec()),
                (0x3b0a, refs_value(&[BWF_CONTAINER_UL])),
                (0x3b0b, refs_value(&[])),
            ],
        );

        // Identification.
        push_set(
            &mut out,
            0x013000,
            uuid(KIND_IDENTIFICATION, 0),
            &[
                (0x3c09, uuid(KIND_IDENTIFICATION, 1).to_vec()),
                (0x3c01, utf16be_z("Oxmpeg")),
                (0x3c02, utf16be_z("OP1a Muxer")),
                (0x3c03, version.clone()),
                (0x3c04, utf16be_z("0.1.0")),
                (0x3c05, b"Oxmpeg-MXF-Prod\0".to_vec()),
                (0x3c06, 0u64.to_be_bytes().to_vec()),
                (0x3c07, version),
                (0x3c08, utf16be_z("Oxmpeg")),
            ],
        );

        // Content storage: packages and essence container data.
        push_set(
            &mut out,
            0x011800,
            uuid(KIND_CONTENT_STORAGE, 0),
            &[
                (
                    0x1901,
                    refs_value(&[uuid(KIND_MATERIAL_PACKAGE, 0), uuid(KIND_SOURCE_PACKAGE, 1)]),
                ),
                (0x1902, refs_value(&[uuid(KIND_ESSENCE_CONTAINER_DATA, 0)])),
            ],
        );

        // Material package.
        push_set(
            &mut out,
            0x013600,
            uuid(KIND_MATERIAL_PACKAGE, 0),
            &[
                (0x4401, umid(0)),
                (0x4405, 0u64.to_be_bytes().to_vec()),
                (0x4404, 0u64.to_be_bytes().to_vec()),
                (0x4403, refs_value(&[uuid(KIND_TRACK, 0)])),
            ],
        );

        // Source package.
        push_set(
            &mut out,
            0x013700,
            uuid(KIND_SOURCE_PACKAGE, 1),
            &[
                (0x4401, umid(1)),
                (0x4405, 0u64.to_be_bytes().to_vec()),
                (0x4404, 0u64.to_be_bytes().to_vec()),
                (0x4403, refs_value(&[uuid(KIND_TRACK, 1)])),
                (0x4701, uuid(KIND_SUB_DESCRIPTOR, 0).to_vec()),
            ],
        );

        // Material track, sequence and source clip.
        push_set(
            &mut out,
            0x013b00,
            uuid(KIND_TRACK, 0),
            &[
                (0x4801, AUDIO_TRACK_ID.to_be_bytes().to_vec()),
                (0x4804, vec![0; 4]),
                (0x4b01, edit_rate.clone()),
                (0x4b02, 0u64.to_be_bytes().to_vec()),
                (0x4803, uuid(KIND_SEQUENCE, 0).to_vec()),
            ],
        );
        push_set(
            &mut out,
            0x010f00,
            uuid(KIND_SEQUENCE, 0),
            &[
                (0x0201, DATA_DEF_AUDIO.to_vec()),
                (0x0202, duration.to_be_bytes().to_vec()),
                (0x1001, refs_value(&[uuid(KIND_SOURCE_CLIP, 0)])),
            ],
        );
        push_set(
            &mut out,
            0x011100,
            uuid(KIND_SOURCE_CLIP, 0),
            &[
                (0x0201, DATA_DEF_AUDIO.to_vec()),
                (0x0202, duration.to_be_bytes().to_vec()),
                (0x1201, 0u64.to_be_bytes().to_vec()),
                (0x1101, umid(1)),
                (0x1102, AUDIO_TRACK_ID.to_be_bytes().to_vec()),
            ],
        );

        // Source track, sequence and source clip.
        push_set(
            &mut out,
            0x013b00,
            uuid(KIND_TRACK, 1),
            &[
                (0x4801, AUDIO_TRACK_ID.to_be_bytes().to_vec()),
                (0x4804, AES3_ELEMENT_KEY[12..16].to_vec()),
                (0x4b01, edit_rate),
                (0x4b02, 0u64.to_be_bytes().to_vec()),
                (0x4803, uuid(KIND_SEQUENCE, 1).to_vec()),
            ],
        );
        push_set(
            &mut out,
            0x010f00,
            uuid(KIND_SEQUENCE, 1),
            &[
                (0x0201, DATA_DEF_AUDIO.to_vec()),
                (0x0202, duration.to_be_bytes().to_vec()),
                (0x1001, refs_value(&[uuid(KIND_SOURCE_CLIP, 1)])),
            ],
        );
        push_set(
            &mut out,
            0x011100,
            uuid(KIND_SOURCE_CLIP, 1),
            &[
                (0x0201, DATA_DEF_AUDIO.to_vec()),
                (0x0202, duration.to_be_bytes().to_vec()),
                (0x1201, 0u64.to_be_bytes().to_vec()),
                (0x1101, vec![0; 32]),
                (0x1102, 0u32.to_be_bytes().to_vec()),
            ],
        );

        // Wave audio descriptor (BWF mapping, ST 382).
        push_set(
            &mut out,
            0x014800,
            uuid(KIND_SUB_DESCRIPTOR, 0),
            &[
                (0x3006, AUDIO_TRACK_ID.to_be_bytes().to_vec()),
                (0x3001, sample_rate.clone()),
                (0x3004, BWF_CONTAINER_UL.to_vec()),
                (0x3d02, vec![1]), // audio locked
                (0x3d03, sample_rate),
                (0x3d07, info.channels.to_be_bytes().to_vec()),
                (0x3d01, info.bits.to_be_bytes().to_vec()),
                (0x3d06, PCM_CODEC_UL.to_vec()),
                (0x3d0a, (info.block_align as u16).to_be_bytes().to_vec()),
                (
                    0x3d09,
                    info.block_align
                        .saturating_mul(info.sample_rate)
                        .to_be_bytes()
                        .to_vec(),
                ),
            ],
        );

        // Essence container data: links the source package UMID to the body
        // partition. IndexSID stays 0 because no index table is written.
        push_set(
            &mut out,
            0x012300,
            uuid(KIND_ESSENCE_CONTAINER_DATA, 0),
            &[
                (0x2701, umid(1)),
                (0x3f07, BODY_SID.to_be_bytes().to_vec()),
                (0x3f06, 0u32.to_be_bytes().to_vec()),
            ],
        );
        out
    }

    fn build_header(
        &self,
        info: &StreamInfo,
        closed: bool,
        duration: u64,
        footer_offset: u64,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let partition = Self::partition(
            2,
            if closed { 4 } else { 1 },
            PartitionFields {
                footer_partition: footer_offset,
                ..PartitionFields::default()
            },
        );
        out.extend_from_slice(&partition);
        push_fill(&mut out);
        let primer_start = out.len();
        out.extend_from_slice(&self.primer_pack());
        push_fill(&mut out);
        out.extend_from_slice(&self.metadata_sets(info, duration));
        push_fill(&mut out);
        let header_byte_count = (out.len() - primer_start) as u64;
        out[PARTITION_HEADER_BYTE_COUNT_FIELD..PARTITION_HEADER_BYTE_COUNT_FIELD + 8]
            .copy_from_slice(&header_byte_count.to_be_bytes());
        out
    }

    fn build_rip(body_offset: u64, footer_offset: u64) -> Vec<u8> {
        let mut pairs = Vec::new();
        for (sid, offset) in [(0u32, 0u64), (BODY_SID, body_offset), (0, footer_offset)] {
            pairs.extend_from_slice(&sid.to_be_bytes());
            pairs.extend_from_slice(&offset.to_be_bytes());
        }
        let payload_len = pairs.len() + 4;
        let ber = ber_shortest(payload_len);
        let total = 16 + ber.len() + payload_len;
        let mut out = Vec::new();
        out.extend_from_slice(&RIP_KEY);
        out.extend_from_slice(&ber);
        out.extend_from_slice(&pairs);
        out.extend_from_slice(&u32::try_from(total).unwrap_or(u32::MAX).to_be_bytes());
        out
    }
}

impl Muxer for MxfMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if self.header_written || streams.len() != 1 {
            return Err(Error::InvalidArgument);
        }
        let info = StreamInfo::from_params(&streams[0].codec_params)?;

        let header = self.build_header(&info, false, 0, 0);
        io.write_all(&header)?;
        self.header_len = header.len() as u64;

        // The body partition follows the (KAG-aligned) header partition.
        let body_offset = io.tell()?;
        debug_assert_eq!(body_offset % KAG_SIZE, 0);
        let body = Self::partition(
            3,
            4,
            PartitionFields {
                this_partition: body_offset,
                body_sid: BODY_SID,
                ..PartitionFields::default()
            },
        );
        io.write_all(&body)?;
        self.body_partition_offset = body_offset;

        self.stream = Some(info);
        self.header_written = true;
        trace!(
            header_len = self.header_len,
            body_offset, "MXF header written"
        );
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let Some(info) = self.stream else {
            return Err(Error::InvalidData);
        };
        if packet.stream_index != 0 {
            return Err(Error::InvalidArgument);
        }
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        if !(data.len() as u64).is_multiple_of(u64::from(info.block_align)) {
            return Err(Error::InvalidArgument);
        }

        write_fill(io)?;
        let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
        io.write_all(&AES3_ELEMENT_KEY)?;
        if data.len() <= 0xff_ffff {
            io.write_all(&[0x83])?;
            io.write_all(&len.to_be_bytes()[1..])?;
        } else {
            io.write_all(&ber_shortest(data.len()))?;
        }
        io.write_all(data)?;

        self.duration += data.len() as u64 / u64::from(info.block_align);
        trace!(bytes = data.len(), duration = self.duration, "MXF essence");
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.trailer_written {
            return Ok(());
        }
        let Some(info) = self.stream else {
            return Err(Error::InvalidData);
        };

        write_fill(io)?;
        let footer_offset = io.tell()?;
        let footer = Self::partition(
            4,
            4,
            PartitionFields {
                this_partition: footer_offset,
                previous_partition: self.body_partition_offset,
                footer_partition: footer_offset,
                ..PartitionFields::default()
            },
        );
        io.write_all(&footer)?;
        write_fill(io)?;
        let rip = Self::build_rip(self.body_partition_offset, footer_offset);
        io.write_all(&rip)?;
        self.trailer_written = true;

        if io.is_seekable() {
            let end = io.tell()?;
            // Point the body partition at the footer (FFmpeg patches this in
            // mxf_write_footer).
            io.seek(self.body_partition_offset + PARTITION_FOOTER_FIELD)?;
            io.write_all(&footer_offset.to_be_bytes())?;
            // Rewrite the header partition closed with the final duration.
            let header = self.build_header(&info, true, self.duration, footer_offset);
            if header.len() as u64 == self.header_len {
                io.seek(0)?;
                io.write_all(&header)?;
            }
            io.seek(end)?;
        }
        trace!(
            duration = self.duration,
            footer_offset, "MXF trailer written"
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

pub(crate) struct MxfMuxerFactory;

impl MuxerFactory for MxfMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "mxf",
            long_name: "MXF (Material eXchange Format) OP1a",
            extensions: "mxf",
            mime_types: "application/mxf",
            flags: OutputFormatFlags::empty(),
            audio_codec: CodecId::PcmS16le,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(MxfMuxer::new()))
    }
}

inventory::submit!(&MxfMuxerFactory as &dyn MuxerFactory);
