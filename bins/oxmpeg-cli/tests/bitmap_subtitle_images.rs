//! End-to-end CLI test for bitmap subtitle image output.
//!
//! Builds a minimal deterministic PGS \`.sup\` file by hand (two display sets:
//! an epoch-start object and a blank erase), runs \`oxmpeg-cli -i fixture.sup
//! -map 0:s <dir>/\`, and checks that the two decoded frames land as
//! \`out_%04d.png\` files with a \`timestamps.csv\` sidecar and the expected
//! RGBA pixels.

use std::path::{Path, PathBuf};
use std::process::Command;

use oxmpeg_core::frame::FrameData;
use oxmpeg_core::pixel_format::PixelFormat;

const END: [u8; 3] = [0x80, 0x00, 0x00];
const SEG_PALETTE: u8 = 0x14;
const SEG_OBJECT: u8 = 0x15;
const SEG_PRESENTATION: u8 = 0x16;
const SEG_WINDOW: u8 = 0x17;

/// RLE for rows [[1,1,2,0],[0,2,2,1]] (short runs, literals, one EOL).
const RLE1: [u8; 14] = [
    0x00, 0x82, 0x01, 0x02, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x82, 0x02, 0x01,
];

fn seg(seg_type: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![seg_type];
    out.extend_from_slice(&(body.len() as u16).to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn pcs(w: u16, h: u16, state2: u8, palette_id: u8, objects: &[(u16, u8, u16, u16)]) -> Vec<u8> {
    let mut b = w.to_be_bytes().to_vec();
    b.extend_from_slice(&h.to_be_bytes());
    b.push(0x10);
    b.extend_from_slice(&0u16.to_be_bytes());
    b.push(state2 << 6);
    b.push(0x00);
    b.push(palette_id);
    b.push(objects.len() as u8);
    for &(oid, flags, x, y) in objects {
        b.extend_from_slice(&oid.to_be_bytes());
        b.push(0);
        b.push(flags);
        b.extend_from_slice(&x.to_be_bytes());
        b.extend_from_slice(&y.to_be_bytes());
    }
    seg(SEG_PRESENTATION, &b)
}

fn pds(entries: &[(u8, u8, u8, u8, u8)]) -> Vec<u8> {
    let mut b = vec![0u8, 0u8];
    for &(idx, y, cr, cb, a) in entries {
        b.extend_from_slice(&[idx, y, cr, cb, a]);
    }
    seg(SEG_PALETTE, &b)
}

fn wds(x: u16, y: u16, w: u16, h: u16) -> Vec<u8> {
    let mut b = vec![1u8, 0];
    for v in [x, y, w, h] {
        b.extend_from_slice(&v.to_be_bytes());
    }
    seg(SEG_WINDOW, &b)
}

fn ods_full(oid: u16, rle: &[u8], w: u16, h: u16) -> Vec<u8> {
    let mut b = oid.to_be_bytes().to_vec();
    b.push(0);
    b.push(0xC0);
    let total = rle.len() as u32 + 4;
    b.extend_from_slice(&total.to_be_bytes()[1..]);
    b.extend_from_slice(&w.to_be_bytes());
    b.extend_from_slice(&h.to_be_bytes());
    b.extend_from_slice(rle);
    seg(SEG_OBJECT, &b)
}

/// Wrap raw PGS segments into \`.sup\` records with a 10-byte PG header.
fn sup_file(records: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (pts, raw) in records {
        let mut pos = 0usize;
        while pos < raw.len() {
            let seg_type = raw[pos];
            let len = usize::from(u16::from_be_bytes([raw[pos + 1], raw[pos + 2]]));
            out.extend_from_slice(b"PG");
            out.extend_from_slice(&pts.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&[seg_type]);
            out.extend_from_slice(&(len as u16).to_be_bytes());
            out.extend_from_slice(&raw[pos + 3..pos + 3 + len]);
            pos += 3 + len;
        }
    }
    out
}

fn fixture_sup() -> Vec<u8> {
    let mut first = Vec::new();
    first.extend_from_slice(&pcs(1280, 720, 2, 0, &[(1, 0x00, 1, 1)]));
    first.extend_from_slice(&wds(0, 0, 1280, 720));
    first.extend_from_slice(&pds(&[(1, 235, 128, 128, 255), (2, 90, 180, 60, 200)]));
    first.extend_from_slice(&ods_full(1, &RLE1, 4, 2));
    first.extend_from_slice(&END);

    let mut second = Vec::new();
    second.extend_from_slice(&pcs(1280, 720, 0, 0, &[]));
    second.extend_from_slice(&END);

    sup_file(&[(90_000, first), (180_000, second)])
}

fn pixel(frame: &oxmpeg_core::frame::Frame, x: u32, y: u32) -> [u8; 4] {
    let FrameData::Video(video) = &frame.data else {
        panic!("video frame expected");
    };
    assert_eq!(video.format, PixelFormat::Rgba);
    let data = video.planes[0].buffer.data();
    let at = ((y * video.width + x) * 4) as usize;
    [data[at], data[at + 1], data[at + 2], data[at + 3]]
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-bitmap-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn png_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "png"))
        .collect();
    files.sort();
    files
}

const WHITE: [u8; 4] = [255, 255, 255, 255];
const HD_IDX2: [u8; 4] = [0xB3, 0x49, 0x00, 200];

#[test]
fn cli_writes_bitmap_subtitle_frames_as_pngs() {
    let dir = temp_dir("pgs");
    let input = dir.join("fixture.sup");
    std::fs::write(&input, fixture_sup()).unwrap();
    let frames = dir.join("frames");
    std::fs::create_dir_all(&frames).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(["-v", "error", "-i"])
        .arg(&input)
        .args(["-map", "0:s"])
        // A trailing slash selects image-sequence output.
        .arg(format!("{}/", frames.display()))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "oxmpeg-cli failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let pngs = png_files(&frames);
    assert_eq!(pngs.len(), 2, "expected one PNG per display set: {pngs:?}");
    assert_eq!(pngs[0].file_name().unwrap(), "out_0001.png");
    assert_eq!(pngs[1].file_name().unwrap(), "out_0002.png");

    let first = oxmpeg_codec_png::decode_png(&std::fs::read(&pngs[0]).unwrap()).unwrap();
    let video = first.video().expect("decoded PNG is a video frame");
    assert_eq!((video.width, video.height), (1280, 720));
    assert_eq!(pixel(&first, 1, 1), WHITE);
    assert_eq!(pixel(&first, 2, 1), WHITE);
    assert_eq!(pixel(&first, 3, 1), HD_IDX2);
    assert_eq!(pixel(&first, 4, 1), [0, 0, 0, 0]);
    assert_eq!(pixel(&first, 2, 2), HD_IDX2);
    assert_eq!(pixel(&first, 4, 2), WHITE);
    assert_eq!(pixel(&first, 0, 0), [0, 0, 0, 0]);

    let second = oxmpeg_codec_png::decode_png(&std::fs::read(&pngs[1]).unwrap()).unwrap();
    let video = second.video().expect("decoded PNG is a video frame");
    assert_eq!((video.width, video.height), (1280, 720));
    assert_eq!(pixel(&second, 0, 0), [0, 0, 0, 0]);
    assert_eq!(pixel(&second, 100, 100), [0, 0, 0, 0]);

    let sidecar = std::fs::read_to_string(frames.join("timestamps.csv")).unwrap();
    assert_eq!(
        sidecar,
        "file,pts_us,duration_us\nout_0001.png,1000000,386547056550\nout_0002.png,2000000,386547056550\n"
    );
}
