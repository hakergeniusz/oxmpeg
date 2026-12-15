//! Decode every .jxl in a directory and dump the interleaved samples.
//!
//! 8-bit samples are written as one byte each; wider samples as
//! little-endian u16. Unsupported files are reported on stderr and
//! skipped. Usage: dump <samples-dir> <out-dir>

use oxmpeg_codec_jpegxl::decode_input;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dir, out) = (&args[1], &args[2]);
    std::fs::create_dir_all(out).expect("create out dir");
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .expect("read samples dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "jxl"))
        .collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let data = std::fs::read(&path).expect("read sample");
        match decode_input(&data) {
            Ok(img) => {
                let mut bytes = Vec::with_capacity(img.samples.len() * 2);
                for &s in &img.samples {
                    if img.bit_depth <= 8 {
                        bytes.push(s as u8);
                    } else {
                        bytes.extend_from_slice(&(s as u16).to_le_bytes());
                    }
                }
                let stem = name.strip_suffix(".jxl").unwrap_or(&name);
                std::fs::write(Path::new(out).join(format!("{stem}.raw")), &bytes)
                    .expect("write raw");
                eprintln!(
                    "{name} DECODED {}x{} depth={} gray={} channels={} samples={}",
                    img.width,
                    img.height,
                    img.bit_depth,
                    img.is_gray,
                    img.channels,
                    img.samples.len()
                );
            }
            Err(e) => eprintln!("{name} UNSUPPORTED {e}"),
        }
    }
}
