//! Print parsed header/frame/TOC facts for each file argument.

use oxmpeg_codec_jpegxl::parse_input;

fn main() {
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path).expect("read");
        match parse_input(&data) {
            Ok(p) => {
                println!(
                    "== {path} kind={:?} codestream_len={} header_bits={} bits_consumed={}",
                    p.kind, p.codestream_len, p.header_bits, p.bits_consumed
                );
                println!(
                    " meta {}x{} coded {}x{} depth={} all_default={} xyb={} icc={:?} color={:?} wp={:?} prim={:?} tf={:?} extra={:?} alpha={} assoc={} anim={:?}",
                    p.metadata.width,
                    p.metadata.height,
                    p.metadata.coded_width,
                    p.metadata.coded_height,
                    p.metadata.bit_depth,
                    p.metadata.all_default,
                    p.metadata.xyb_encoded,
                    p.icc,
                    p.metadata.color_space,
                    p.metadata.white_point,
                    p.metadata.primaries,
                    p.metadata.transfer,
                    p.metadata.extra_channels,
                    p.metadata.have_alpha,
                    p.metadata.alpha_associated,
                    p.metadata.animation
                );
                for (i, f) in p.frames.iter().enumerate() {
                    let pr = &f.prefix;
                    println!(
                        " frame{i} type={:?} enc={:?} flags={:#x} ups={} gss={} passes={} lf={} crop={:?} eff={}x{} dur={} last={} bits_before_toc={} ycbcr={} ec_ups={:?} pass_shifts={:?} pass_ds={:?}",
                        pr.frame_type,
                        pr.encoding,
                        pr.flags,
                        pr.upsampling,
                        pr.group_size_shift,
                        pr.num_passes,
                        pr.lf_level,
                        pr.crop,
                        pr.effective_width,
                        pr.effective_height,
                        pr.duration,
                        pr.is_last,
                        pr.bits_before_toc,
                        pr.do_y_cb_cr,
                        pr.extra_channel_upsampling,
                        pr.pass_shifts,
                        pr.pass_downsampling
                    );
                    println!(
                        "   toc permuted={} perm={:?} entries={:?} body_length={} total={}",
                        f.toc.permuted,
                        f.toc.permutation,
                        f.toc.entries,
                        f.toc.body_length,
                        f.total_length
                    );
                }
            }
            Err(e) => println!("== {path} ERR {e:?}"),
        }
    }
}
