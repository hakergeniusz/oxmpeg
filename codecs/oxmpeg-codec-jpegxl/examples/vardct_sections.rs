//! Decode the VarDCT section layer for each file argument and print a
//! summary (section bit usage and ANS verdicts).

use oxmpeg_codec_jpegxl::decode_vardct_sections;

fn main() {
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path).expect("read");
        match decode_vardct_sections(&data) {
            Ok(v) => {
                println!(
                    "== {path} OK {}x{} blocks={}x{} groups={} dc_groups={}",
                    v.width, v.height, v.blocks_w, v.blocks_h, v.num_groups, v.num_dc_groups
                );
                println!(
                    "  dc_global bits={} ans={:?} quantizer gs={} qdc={} mul_dc={:?}",
                    v.dc_global.bits_consumed,
                    v.dc_global.ans_final_ok,
                    v.dc_global.quantizer.global_scale,
                    v.dc_global.quantizer.quant_dc,
                    v.dc_global.quantizer.mul_dc
                );
                for g in &v.dc_groups {
                    println!(
                        "  dc_group {} rect={:?} ep={:?} ans={:?} meta_ans={:?} bits={} ac_count={} consumed={}",
                        g.group_id,
                        g.rect_blocks,
                        g.extra_precision,
                        g.dc_ans_final_ok,
                        g.meta_ans_final_ok,
                        g.bits_consumed,
                        g.ac_metadata.count,
                        g.ac_metadata.consumed
                    );
                }
                println!(
                    "  ac_global bits={} hist={} passes={:?}",
                    v.ac_global.bits_consumed,
                    v.ac_global.num_histograms,
                    v.ac_global
                        .passes
                        .iter()
                        .map(|p| (p.num_contexts, p.num_clusters, p.coeff_orders_ans_final_ok))
                        .collect::<Vec<_>>()
                );
                for u in &v.section_uses {
                    println!(
                        "  section {} {} bits={} bytes={} {}",
                        u.logical_index,
                        u.phase,
                        u.bits_consumed,
                        u.section_bytes,
                        if u.bits_consumed == (u.section_bytes as u64) * 8 {
                            "exact"
                        } else {
                            ""
                        }
                    );
                }
                println!("  ac_blocks={}", v.ac_coefficients.len());
                match v.dc_image() {
                    Ok(dc) => {
                        println!("  dc_image {}x{}", dc.blocks_w, dc.blocks_h);
                        for (c, plane) in dc.planes.iter().enumerate() {
                            for y in 0..dc.blocks_h {
                                let row = &plane[y * dc.blocks_w..(y + 1) * dc.blocks_w];
                                println!(
                                    "  dc c{c} y{y} {}",
                                    row.iter()
                                        .map(|v| format!("{v:.8}"))
                                        .collect::<Vec<_>>()
                                        .join(" ")
                                );
                            }
                        }
                    }
                    Err(e) => println!("  dc_image ERR {e:?}"),
                }
            }
            Err(e) => println!("== {path} ERR {e:?}"),
        }
    }
}
