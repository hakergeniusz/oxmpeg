//! Demux a media resource addressed by a protocol URL.
//!
//! Usage: cargo run -p oxmpeg-format --example demux_url -- tcp://127.0.0.1:1234
//!
//! The example links the WAV demuxer from the dev-dependency, so it can demux
//! WAV streams served over any registered protocol (for example a `tcp://`
//! URL served by `python3` or `nc`).

use std::env;

use oxmpeg_core::error::Error;
use oxmpeg_format::context::InputContext;
// Force the WAV demuxer's inventory registration into this binary.
use oxmpeg_format_wav as _;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let url = env::args().nth(1).ok_or("usage: demux_url <url>")?;
    let mut input = InputContext::open(&url)?;
    println!("opened {url}");
    for stream in &input.streams {
        println!("stream {}: {:?}", stream.index, stream.codec_params);
    }
    let mut packets = 0usize;
    let mut bytes = 0usize;
    loop {
        match input.read_packet() {
            Ok(packet) => {
                packets += 1;
                bytes += packet.data.size();
            }
            Err(Error::Eof) => break,
            Err(error) => return Err(error.into()),
        }
    }
    println!("{packets} packets, {bytes} bytes");
    Ok(())
}
