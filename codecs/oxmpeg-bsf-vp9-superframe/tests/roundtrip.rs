//! merge -> split roundtrip: the superframe index must preserve every frame.

use oxmpeg_bsf_vp9_superframe::Vp9Superframe;
use oxmpeg_bsf_vp9_superframe_split::Vp9SuperframeSplit;
use oxmpeg_codec::bitstream_filter::BitstreamFilter;
use oxmpeg_core::packet::Packet;

/// Decode a length-prefixed packet fixture: u32 BE count, then per packet a
/// u32 BE size followed by the payload.
fn packets(bytes: &[u8]) -> Vec<Vec<u8>> {
    let count = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let mut pos = 4;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let size = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        pos += 4;
        out.push(bytes[pos..pos + size].to_vec());
        pos += size;
    }
    assert_eq!(pos, bytes.len());
    out
}

fn run(filter: &mut dyn BitstreamFilter, input: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for data in input {
        out.extend(filter.filter(&Packet::from_slice(data)).unwrap());
    }
    out.into_iter().map(|p| p.data.data().to_vec()).collect()
}

#[test]
fn real_stream_roundtrips() {
    let input = packets(include_bytes!("data/packets.bin"));
    let merged = packets(include_bytes!("data/merged.bin"));

    let merged_out = run(&mut Vp9Superframe::new(), &input);
    assert_eq!(merged_out, merged);

    let split_out = run(&mut Vp9SuperframeSplit::new(), &merged);
    assert_eq!(split_out, input);
}

#[test]
fn synthetic_stream_roundtrips() {
    let input: Vec<Vec<u8>> = vec![
        vec![0x82, 0x10],       // visible keyframe
        vec![0x84, 0xaa, 0xbb], // invisible
        vec![0x80, 0xcc],       // invisible
        vec![0x86, 0xdd],       // visible
        {
            // invisible, large enough for 3-byte sizes
            let mut f = vec![0x84];
            f.resize(70_000, 0x5a);
            f
        },
        vec![0x86, 0xee, 0xff], // visible
    ];

    let merged = run(&mut Vp9Superframe::new(), &input);
    assert_eq!(merged.len(), 3);
    let split = run(&mut Vp9SuperframeSplit::new(), &merged);
    assert_eq!(split, input);
}
