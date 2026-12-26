//! H.264 SEI parsing against FFmpeg.
//!
//! The HDR10+ FATE sample is HEVC, but the mastering display / content light
//! level SEI payload syntax is shared between H.264 and H.265 (FFmpeg decodes
//! both with `h2645_sei.c`), so the sample's SEI NAL payloads are fed through
//! Oxmpeg's H.264 SEI parser and compared with `ffprobe -show_frames` side data.
//!
//! `color_transfer=smpte2084` comes from the HEVC VUI, not SEI, so it is only
//! checked as a property of the sample.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

use oxmpeg_codec_h264::sei::{Sei, parse_sei_ebsp};

fn fate_suite_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("FATE_SUITE") {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()?
        .parent()?
        .join("fate-suite");
    p.is_dir().then_some(p)
}

/// Split an Annex B byte stream into NAL units (without start codes).
fn annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i + 2 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            // A four-byte start code is a three-byte one preceded by a zero.
            let start = if i > 0 && data[i - 1] == 0 { i - 1 } else { i };
            starts.push((start, i + 3));
            i += 3;
        } else {
            i += 1;
        }
    }

    let mut nals = Vec::with_capacity(starts.len());
    for (index, &(_, payload_start)) in starts.iter().enumerate() {
        let end = starts
            .get(index + 1)
            .map_or(data.len(), |&(start, _)| start);
        if payload_start < end {
            nals.push(&data[payload_start..end]);
        }
    }
    nals
}

/// SEI NAL unit payloads from an HEVC Annex B stream (2-byte NAL header).
fn hevc_sei_payloads(data: &[u8]) -> Vec<&[u8]> {
    annex_b_nals(data)
        .into_iter()
        .filter(|nal| nal.len() > 2)
        .filter(|nal| matches!((nal[0] >> 1) & 0x3F, 39 | 40))
        .map(|nal| &nal[2..])
        .collect()
}

fn parse_ratio(value: &str) -> Option<(i64, i64)> {
    match value.split_once('/') {
        Some((num, den)) => Some((num.parse().ok()?, den.parse().ok()?)),
        None => Some((value.parse().ok()?, 1)),
    }
}

/// `key=value` pairs printed by ffprobe, with `num/den` values kept exact.
fn ffprobe_values(output: &str) -> HashMap<String, (i64, i64)> {
    output
        .lines()
        .filter_map(|line| line.split_once('='))
        .filter_map(|(key, value)| Some((key.to_string(), parse_ratio(value.trim())?)))
        .collect()
}

fn rat(values: &HashMap<String, (i64, i64)>, key: &str) -> (i64, i64) {
    *values
        .get(key)
        .unwrap_or_else(|| panic!("ffprobe did not report {key}"))
}

#[test]
fn fate_h264_sei_hdr10plus_matches_ffprobe() {
    let Some(dir) = fate_suite_dir() else {
        eprintln!("SKIP: fate-suite not found");
        return;
    };
    let sample = dir.join("hevc").join("hdr10_plus_h265_sample.hevc");
    if !sample.exists() {
        eprintln!("SKIP: {} not found", sample.display());
        return;
    }

    let data = std::fs::read(&sample).unwrap();

    // Parse every SEI NAL payload; keep the last one carrying static HDR data.
    let mut sei = Sei::default();
    let mut hdr10plus_registered = false;
    for payload in hevc_sei_payloads(&data) {
        let parsed = parse_sei_ebsp(payload);
        if parsed
            .user_data_registered
            .iter()
            .any(|u| u.payload.starts_with(&[0xB5, 0x00, 0x3C]))
        {
            // ITU-T T.35, United States, provider 0x003C: SMPTE 2094-40 (HDR10+).
            hdr10plus_registered = true;
        }
        if parsed.mastering_display_colour_volume.is_some() {
            sei = parsed;
        }
    }

    let mastering = sei
        .mastering_display_colour_volume
        .as_ref()
        .expect("HDR10+ sample has mastering display SEI");
    let content_light = sei
        .content_light_level
        .as_ref()
        .expect("HDR10+ sample has content light level SEI");
    assert!(
        hdr10plus_registered,
        "HDR10+ dynamic metadata SEI not found"
    );

    let output = match Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_frames",
            "-select_streams",
            "v:0",
            "-read_intervals",
            "%+#1",
        ])
        .arg(&sample)
        .output()
    {
        Ok(output) if output.status.success() => output,
        _ => {
            eprintln!("SKIP: ffprobe not available");
            return;
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let values = ffprobe_values(&stdout);

    // ffprobe reports primaries in RGB order with a 50000 denominator and
    // luminance in units of 0.0001 cd/m^2 (denominator 10000).
    let rgb = mastering.display_primaries_rgb();
    for (i, name) in ["red", "green", "blue"].iter().enumerate() {
        assert_eq!(
            rat(&values, &format!("{name}_x")),
            (i64::from(rgb[i][0]), 50_000),
            "{name}_x"
        );
        assert_eq!(
            rat(&values, &format!("{name}_y")),
            (i64::from(rgb[i][1]), 50_000),
            "{name}_y"
        );
    }
    assert_eq!(
        rat(&values, "white_point_x"),
        (i64::from(mastering.white_point[0]), 50_000)
    );
    assert_eq!(
        rat(&values, "white_point_y"),
        (i64::from(mastering.white_point[1]), 50_000)
    );
    assert_eq!(
        rat(&values, "max_luminance"),
        (i64::from(mastering.max_display_mastering_luminance), 10_000)
    );
    assert_eq!(
        rat(&values, "min_luminance"),
        (i64::from(mastering.min_display_mastering_luminance), 10_000)
    );

    assert_eq!(
        rat(&values, "max_content"),
        (i64::from(content_light.max_content_light_level), 1)
    );
    assert_eq!(
        rat(&values, "max_average"),
        (i64::from(content_light.max_pic_average_light_level), 1)
    );

    // The sample is PQ / BT.2020; color_transfer comes from the VUI, which is
    // outside SEI parsing, but confirms this is the HDR10+ stream.
    assert!(stdout.contains("color_transfer=smpte2084"), "{stdout}");
}
