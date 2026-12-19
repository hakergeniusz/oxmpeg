#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|input: oxmpeg_fuzz::Mp4Input<'_>| {
    oxmpeg_fuzz::demux_mp4(input.data, input.seek);
});
