#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    oxmpeg_fuzz::demux_ogg(data, true);
});
