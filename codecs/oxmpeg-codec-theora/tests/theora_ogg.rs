// End-to-end test: demux a real Theora stream through the Ogg demuxer and
// decode it with the native Theora decoder, comparing against FFmpeg's
// reference decode of the same file.
// LGPL-2.1-or-later, same as FFmpeg.

use std::io::SeekFrom;

use oxmpeg_codec::decoder::Decoder;
use oxmpeg_codec_theora::TheoraDecoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_format::demuxer::Demuxer;
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format_ogg::OggDemuxer;

struct MemIo {
    data: Vec<u8>,
    pos: usize,
}

impl IoContext for MemIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let n = (self.data.len() - self.pos).min(buf.len());
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        self.data.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        self.pos = match pos {
            SeekFrom::Start(p) => p as usize,
            SeekFrom::Current(p) => (self.pos as i64 + p).max(0) as usize,
            SeekFrom::End(p) => (self.data.len() as i64 + p).max(0) as usize,
        };
        Ok(self.pos as u64)
    }
    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos as u64)
    }
    fn size(&mut self) -> Result<u64> {
        Ok(self.data.len() as u64)
    }
    fn is_seekable(&self) -> bool {
        true
    }
}

fn buffered_io(data: Vec<u8>) -> BufferedIo {
    BufferedIo::new(Box::new(MemIo { data, pos: 0 }))
}

const ALLKEY_OGV: &[u8] = include_bytes!("data/allkey.ogv");
const ALLKEY_REF_YUV: &[u8] = include_bytes!("data/allkey_ref.yuv");
const INTER_OGV: &[u8] = include_bytes!("data/inter.ogv");
const ODD_OGV: &[u8] = include_bytes!("data/odd.ogv");
const ODD_REF_YUV: &[u8] = include_bytes!("data/odd_ref.yuv");
const BIG_OGV: &[u8] = include_bytes!("data/big.ogv");
const BIG_REF_YUV: &[u8] = include_bytes!("data/big_ref.yuv");

#[test]
fn demuxes_theora_stream() {
    let mut io = buffered_io(INTER_OGV.to_vec());
    let mut demuxer = OggDemuxer::new();
    let header = demuxer.read_header(&mut io).unwrap();
    assert_eq!(header.streams.len(), 1);
    let params = &header.streams[0].codec_params;
    assert_eq!(params.codec_id, CodecId::Theora);
    assert_eq!(params.width, 128);
    assert_eq!(params.height, 96);
    // Identification, comment and setup headers are packed into extradata.
    assert!(!params.extradata.is_empty());

    let mut packets = 0;
    while demuxer.read_packet(&mut io).is_ok() {
        packets += 1;
    }
    assert_eq!(packets, 5); // 5 frames at 10 fps for 0.5 s
}

#[test]
fn decodes_all_keyframes_matching_ffmpeg() {
    for (name, ogv, reference, frames, width, height) in [
        (
            "allkey.ogv",
            ALLKEY_OGV,
            ALLKEY_REF_YUV,
            3usize,
            128usize,
            96usize,
        ),
        ("odd.ogv", ODD_OGV, ODD_REF_YUV, 1, 130, 98),
        ("big.ogv", BIG_OGV, BIG_REF_YUV, 2, 320, 240),
    ] {
        let decoded = decode_ogv(ogv.to_vec());
        assert_eq!(decoded.len(), frames, "{name}: frame count");
        assert_eq!(decoded[0].0 as usize, width, "{name}: width");
        assert_eq!(decoded[0].1 as usize, height, "{name}: height");

        let cw = width.div_ceil(2);
        let ch = height.div_ceil(2);
        let frame_size = width * height + 2 * cw * ch;
        assert_eq!(
            reference.len(),
            frames * frame_size,
            "{name}: reference size"
        );

        for (i, (_, _, yuv)) in decoded.iter().enumerate() {
            let reference = &reference[i * frame_size..(i + 1) * frame_size];
            let (yp, up, vp) = plane_psnr(yuv, reference, width, height);
            eprintln!(
                "{name} frame {i}: PSNR {:.2} dB (Y {:.2} / U {:.2} / V {:.2})",
                psnr(yuv, reference),
                yp,
                up,
                vp
            );
            // The decoder is a faithful port of vp3.c and is expected to be
            // bit-exact with FFmpeg's native Theora decoder.
            assert_eq!(
                yuv, reference,
                "{name} frame {i}: output differs from FFmpeg"
            );
        }
    }
}

/// The native Theora decoder is registered in the codec registry for
/// `CodecId::Theora` (and wins over any lower-priority provider).
#[test]
fn theora_decoder_is_registered() {
    use oxmpeg_codec::descriptor::CodecCapabilities;
    use oxmpeg_codec::registry::find_decoder;

    let factory = find_decoder(CodecId::Theora)
        .expect("Theora decoder must be registered for CodecId::Theora");
    let descriptor = factory.descriptor();
    assert_eq!(descriptor.codec_id, CodecId::Theora);
    assert_eq!(descriptor.name, "theora");
    assert_eq!(
        descriptor.media_type,
        oxmpeg_core::media_type::MediaType::Video
    );
    assert!(
        descriptor.capabilities.contains(CodecCapabilities::DR1),
        "Theora should support DP/D1 decoding"
    );
}

/// PSNR of the Y, U and V planes of a packed 4:2:0 frame.
fn plane_psnr(a: &[u8], b: &[u8], w: usize, h: usize) -> (f64, f64, f64) {
    let y_size = w * h;
    let c_size = (w / 2) * (h / 2);
    (
        psnr(&a[..y_size], &b[..y_size]),
        psnr(&a[y_size..y_size + c_size], &b[y_size..y_size + c_size]),
        psnr(&a[y_size + c_size..], &b[y_size + c_size..]),
    )
}

/// Demux every packet of an Ogg Theora stream and decode it. Returns
/// `(width, height, packed yuv420p planes)` per output frame.
fn decode_ogv(data: Vec<u8>) -> Vec<(u32, u32, Vec<u8>)> {
    let mut io = buffered_io(data);
    let mut demuxer = OggDemuxer::new();
    let header = demuxer.read_header(&mut io).unwrap();
    let params = header.streams[0].codec_params.clone();
    let mut decoder = TheoraDecoder::new(params).unwrap();

    let mut out = Vec::new();
    loop {
        let pkt = match demuxer.read_packet(&mut io) {
            Ok(p) => p,
            Err(_) => break,
        };
        if pkt.stream_index != 0 {
            continue;
        }
        decoder.send_packet(Some(&pkt)).unwrap();
        while let Ok(frame) = decoder.receive_frame() {
            let video = frame.video().unwrap();
            let mut yuv = Vec::new();
            for p in &video.planes {
                yuv.extend_from_slice(p.buffer.data());
            }
            out.push((video.width, video.height, yuv));
        }
    }
    out
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sse = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x as i64 - y as i64;
        sse += (d * d) as u64;
    }
    if sse == 0 {
        return f64::INFINITY;
    }
    let mse = sse as f64 / a.len() as f64;
    10.0 * (255.0 * 255.0 / mse).log10()
}
