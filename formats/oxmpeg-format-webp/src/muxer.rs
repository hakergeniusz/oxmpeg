// WebP still-image and animated-image muxer.
//!
//! Simplified from FFmpeg's libavformat/webpenc.c: still images are
//! buffered and the complete RIFF/WEBP file (RIFF header, VP8L chunk,
//! even-size pad) is written by the trailer, so no seeking is needed
//! on non-seekable output. Packets holding a raw VP8L payload (this
//! project's encoder), a framed chunk, or a whole RIFF/WEBP file
//! (stream copy) are accepted; a VP8X header in a copied still file is
//! dropped, as in FFmpeg's muxer. Complete animated files (VP8X
//! animation flag) are passed through verbatim, mirroring FFmpeg's
//! `using_webp_anim_encoder` path: the animated encoder emits the whole
//! animation as one RIFF/WEBP packet.
//!
//! ICC profiles (ICCP chunk, or `IccProfile` packet side data) are
//! re-emitted in front of the image chunk inside a VP8X header with the
//! ICC flag set. Without a profile the output is unchanged from the
//! FFmpeg-derived muxer (no VP8X).
//! LGPL-2.1-or-later, same as FFmpeg.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::{Packet, PacketSideDataType};
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;

use crate::{VP8X_FLAG_ANIMATION, VP8X_FLAG_ICC};

/// WebP muxer state: the buffered inner chunk bytes of the one frame,
/// or the complete animated file when the encoder produced one.
#[derive(Default)]
pub struct WebpMuxer {
    inner: Option<Vec<u8>>,
    /// Complete animated RIFF/WEBP file, written verbatim.
    animated: Option<Vec<u8>>,
    /// ICC profile to write as a VP8X/ICCP prefix before the image chunk.
    icc: Option<Vec<u8>>,
    /// VP8X payload copied from the input file, reused for the prefix.
    vp8x: Option<Vec<u8>>,
    /// Stream canvas size, used to synthesize a VP8X when the input had none.
    width: u32,
    height: u32,
}

impl WebpMuxer {
    pub fn new() -> Self {
        Self::default()
    }
}

/// True for a complete animated WebP file: RIFF/WEBP with a VP8X chunk
/// whose animation flag is set (FFmpeg `is_animated_webp_packet`).
fn is_animated_file(data: &[u8]) -> bool {
    data.len() >= 12 + 8 + 5
        && &data[0..4] == b"RIFF"
        && &data[8..12] == b"WEBP"
        && &data[12..16] == b"VP8X"
        && data[20] & VP8X_FLAG_ANIMATION != 0
}

/// The ICC profile carried by a packet's side data, if any.
fn packet_icc(packet: &Packet) -> Option<Vec<u8>> {
    packet
        .side_data
        .iter()
        .find(|sd| sd.data_type == PacketSideDataType::IccProfile)
        .map(|sd| sd.data.clone())
}

/// Pieces of a packet after the RIFF/WEBP header (or of a bare chunk).
#[derive(Default)]
struct InnerChunks {
    /// First VP8X payload, kept only when an ICC profile is written.
    vp8x: Option<Vec<u8>>,
    /// First ICCP payload.
    iccp: Option<Vec<u8>>,
    /// Every other chunk, byte for byte (headers, payloads and pads).
    rest: Vec<u8>,
}

/// Reduce a packet to its inner chunks, splitting off VP8X and ICCP.
fn inner_chunks(packet: &[u8]) -> Result<InnerChunks> {
    if packet.len() >= 12 && &packet[0..4] == b"RIFF" {
        if &packet[8..12] != b"WEBP" {
            return Err(Error::InvalidData.with_context("webp muxer: missing WEBP tag"));
        }
        let mut chunks = InnerChunks::default();
        let mut offset = 12usize;
        while offset + 8 <= packet.len() {
            let kind = &packet[offset..offset + 4];
            let size = u32::from_le_bytes([
                packet[offset + 4],
                packet[offset + 5],
                packet[offset + 6],
                packet[offset + 7],
            ]) as usize;
            let start = offset + 8;
            let end = start.saturating_add(size).min(packet.len());
            let padded_end = (end + (size & 1)).min(packet.len());
            let payload = &packet[start..end];
            if kind == b"VP8X" && chunks.vp8x.is_none() {
                chunks.vp8x = Some(payload.to_vec());
            } else if kind == b"ICCP" && chunks.iccp.is_none() {
                chunks.iccp = Some(payload.to_vec());
            } else {
                chunks.rest.extend_from_slice(&packet[offset..padded_end]);
            }
            offset = padded_end;
            if end < start + size {
                break;
            }
        }
        return Ok(chunks);
    }
    let rest = if packet.len() >= 4 && (&packet[0..4] == b"VP8L" || &packet[0..4] == b"VP8 ") {
        packet.to_vec()
    } else {
        // Raw VP8L payload (starts with the 0x2F signature byte).
        let mut chunk = Vec::with_capacity(packet.len() + 9);
        chunk.extend_from_slice(b"VP8L");
        chunk.extend_from_slice(&(packet.len() as u32).to_le_bytes());
        chunk.extend_from_slice(packet);
        if packet.len() % 2 == 1 {
            chunk.push(0);
        }
        chunk
    };
    Ok(InnerChunks {
        rest,
        ..InnerChunks::default()
    })
}

/// A 10-byte VP8X payload with the given flags and canvas size.
fn make_vp8x(flags: u8, width: u32, height: u32) -> Vec<u8> {
    let mut vp8x = vec![flags, 0, 0, 0];
    vp8x.extend_from_slice(&width.saturating_sub(1).to_le_bytes()[..3]);
    vp8x.extend_from_slice(&height.saturating_sub(1).to_le_bytes()[..3]);
    vp8x
}

impl Muxer for WebpMuxer {
    fn write_header(&mut self, _io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        if !matches!(
            stream.codec_params.codec_id,
            CodecId::Webp | CodecId::WebpAnim
        ) {
            return Err(Error::InvalidArgument);
        }
        self.width = stream.codec_params.width;
        self.height = stream.codec_params.height;
        Ok(())
    }

    fn write_packet(&mut self, _io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        if is_animated_file(data) {
            if self.animated.is_some() || self.inner.is_some() {
                return Err(Error::InvalidArgument
                    .with_context("webp muxer: only one animated WebP file is supported"));
            }
            self.animated = Some(data.to_vec());
            return Ok(());
        }
        if self.animated.is_some() || self.inner.is_some() {
            return Err(Error::InvalidArgument
                .with_context("webp muxer: a second image packet is not supported"));
        }
        let mut chunks = inner_chunks(data)?;
        if let Some(icc) = packet_icc(packet) {
            chunks.iccp = Some(icc);
        }
        if chunks.iccp.is_some() {
            self.vp8x = chunks.vp8x.take();
            self.icc = chunks.iccp.take();
        }
        self.inner = Some(chunks.rest);
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if let Some(file) = self.animated.take() {
            io.write_bytes(&file)?;
            return Ok(());
        }
        let Some(inner) = self.inner.take() else {
            return Err(Error::InvalidArgument.with_context("webp muxer: no frame written"));
        };
        if let Some(icc) = self.icc.take() {
            let vp8x = match self.vp8x.take() {
                Some(payload) if payload.len() >= 10 => {
                    let mut payload = payload[..10].to_vec();
                    payload[0] |= VP8X_FLAG_ICC;
                    payload
                }
                _ => make_vp8x(VP8X_FLAG_ICC, self.width, self.height),
            };
            let mut body = Vec::new();
            body.extend_from_slice(b"WEBP");
            body.extend_from_slice(b"VP8X");
            body.extend_from_slice(&(vp8x.len() as u32).to_le_bytes());
            body.extend_from_slice(&vp8x);
            if vp8x.len() % 2 == 1 {
                body.push(0);
            }
            body.extend_from_slice(b"ICCP");
            body.extend_from_slice(&(icc.len() as u32).to_le_bytes());
            body.extend_from_slice(&icc);
            if icc.len() % 2 == 1 {
                body.push(0);
            }
            body.extend_from_slice(&inner);
            io.write_bytes(b"RIFF")?;
            io.write_u32le(body.len() as u32)?;
            io.write_bytes(&body)?;
            return Ok(());
        }
        let riff_size = (inner.len() + 4) as u32;
        io.write_bytes(b"RIFF")?;
        io.write_u32le(riff_size)?;
        io.write_bytes(b"WEBP")?;
        io.write_bytes(&inner)?;
        Ok(())
    }
}

/// Muxer factory registration.
struct WebpMuxerFactory;

impl MuxerFactory for WebpMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "webp",
            long_name: "WebP image",
            extensions: "webp",
            mime_types: "image/webp",
            flags: OutputFormatFlags::VARIABLE_FPS,
            audio_codec: CodecId::None,
            video_codec: CodecId::Webp,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(WebpMuxer::new()))
    }
}

inventory::submit!(&WebpMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::packet::PacketSideData;
    use oxmpeg_format::demuxer::Demuxer;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct MemIo {
        data: Arc<Mutex<Vec<u8>>>,
        pos: Arc<Mutex<u64>>,
    }

    impl MemIo {
        fn contents(&self) -> Vec<u8> {
            self.data.lock().unwrap().clone()
        }
    }

    impl IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let data = self.data.lock().unwrap();
            let mut pos = self.pos.lock().unwrap();
            let start = (*pos as usize).min(data.len());
            let n = (data.len() - start).min(buf.len());
            buf[..n].copy_from_slice(&data[start..start + n]);
            *pos += n as u64;
            Ok(n)
        }
        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            let mut data = self.data.lock().unwrap();
            let mut pos = self.pos.lock().unwrap();
            let start = *pos as usize;
            let end = start + buf.len();
            if end > data.len() {
                data.resize(end, 0);
            }
            data[start..end].copy_from_slice(buf);
            *pos = end as u64;
            Ok(buf.len())
        }
        fn seek(&mut self, p: SeekFrom) -> Result<u64> {
            let mut pos = self.pos.lock().unwrap();
            *pos = match p {
                SeekFrom::Start(x) => x,
                SeekFrom::Current(d) => (*pos as i64 + d).max(0) as u64,
                SeekFrom::End(_) => self.data.lock().unwrap().len() as u64,
            };
            Ok(*pos)
        }
        fn tell(&mut self) -> Result<u64> {
            Ok(*self.pos.lock().unwrap())
        }
        fn size(&mut self) -> Result<u64> {
            Ok(self.data.lock().unwrap().len() as u64)
        }
        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn mux_to_vec(codec: CodecId, packets: &[Packet]) -> Result<Vec<u8>> {
        let stream = Stream::new(0, CodecParameters::new(codec, MediaType::Video));
        mux_with_stream(stream, packets)
    }

    fn mux_with_stream(stream: Stream, packets: &[Packet]) -> Result<Vec<u8>> {
        let mem = MemIo::default();
        let mut io = BufferedIo::new(Box::new(mem.clone()));
        let mut mux = WebpMuxer::new();
        mux.write_header(&mut io, &[stream])?;
        for packet in packets {
            mux.write_packet(&mut io, packet)?;
        }
        mux.write_trailer(&mut io)?;
        io.flush()?;
        Ok(mem.contents())
    }

    /// Demux a complete WebP file held in memory.
    fn demux_all(data: &[u8]) -> (oxmpeg_format::demuxer::DemuxerHeader, Vec<Packet>) {
        let mem = MemIo::default();
        mem.data.lock().unwrap().extend_from_slice(data);
        let mut io = BufferedIo::new(Box::new(mem));
        let mut demux = crate::WebpDemuxer::new();
        let header = demux.read_header(&mut io).unwrap();
        let mut packets = Vec::new();
        loop {
            match demux.read_packet(&mut io) {
                Ok(packet) => packets.push(packet),
                Err(Error::Eof) => break,
                Err(err) => panic!("webp demux failed: {err:?}"),
            }
        }
        (header, packets)
    }

    fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        for (kind, payload) in chunks {
            body.extend_from_slice(*kind);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// Minimal sRGB ICC profile: a 132-byte header with the `acsp`
    /// signature, RGB data colour space and zero tags.
    fn srgb_icc_profile() -> Vec<u8> {
        let mut profile = vec![0u8; 132];
        profile[0..4].copy_from_slice(&132u32.to_be_bytes());
        profile[4..8].copy_from_slice(b"none");
        profile[8..12].copy_from_slice(&0x0430_0000u32.to_be_bytes());
        profile[12..16].copy_from_slice(b"mntr");
        profile[16..20].copy_from_slice(b"RGB ");
        profile[20..24].copy_from_slice(b"XYZ ");
        profile[36..40].copy_from_slice(b"acsp");
        profile[40..44].copy_from_slice(b"APPL");
        profile
    }

    fn webp_with_iccp(profile: &[u8]) -> Vec<u8> {
        let mut vp8x = vec![crate::VP8X_FLAG_ICC, 0, 0, 0];
        vp8x.extend_from_slice(&1u32.to_le_bytes()[..3]);
        vp8x.extend_from_slice(&1u32.to_le_bytes()[..3]);
        let vp8l = [0x2F, 0x01, 0x40, 0, 0];
        riff(&[(b"VP8X", &vp8x), (b"ICCP", profile), (b"VP8L", &vp8l)])
    }

    fn md5_hex(data: &[u8]) -> String {
        use md5::{Digest, Md5};
        let mut hasher = Md5::new();
        hasher.update(data);
        format!("{:x}", hasher.finalize())
    }

    /// Minimal animated WebP: VP8X (animation flag, 3x2 canvas), ANIM
    /// and one ANMF with a header-only payload.
    fn sample_animated_file() -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        body.extend_from_slice(b"VP8X");
        body.extend_from_slice(&10u32.to_le_bytes());
        body.extend_from_slice(&[VP8X_FLAG_ANIMATION, 0, 0, 0, 2, 0, 0, 1, 0, 0]);
        body.extend_from_slice(b"ANIM");
        body.extend_from_slice(&6u32.to_le_bytes());
        body.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        body.extend_from_slice(b"ANMF");
        body.extend_from_slice(&16u32.to_le_bytes());
        body.extend_from_slice(&[0; 16]);
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn animated_file_passes_through_verbatim() {
        let file = sample_animated_file();
        let out = mux_to_vec(CodecId::WebpAnim, &[Packet::from_slice(&file)]).unwrap();
        assert_eq!(out, file);
        // A second animated packet is rejected.
        let packets = [Packet::from_slice(&file), Packet::from_slice(&file)];
        assert!(mux_to_vec(CodecId::WebpAnim, &packets).is_err());
    }

    #[test]
    fn still_image_still_muxes_through_the_animated_capable_muxer() {
        let packet = Packet::from_slice(&[0x2f, 1, 2]);
        let out = mux_to_vec(CodecId::Webp, &[packet]).unwrap();
        assert_eq!(&out[0..4], b"RIFF");
        assert_eq!(&out[8..12], b"WEBP");
        assert_eq!(&out[12..16], b"VP8L");
    }

    #[test]
    fn inner_chunks_wraps_raw_vp8l() {
        let chunks = inner_chunks(&[0x2f, 1, 2]).unwrap();
        let inner = chunks.rest;
        assert!(chunks.vp8x.is_none());
        assert!(chunks.iccp.is_none());
        assert_eq!(&inner[0..4], b"VP8L");
        assert_eq!(
            u32::from_le_bytes([inner[4], inner[5], inner[6], inner[7]]),
            3
        );
        assert_eq!(&inner[8..11], &[0x2f, 1, 2]);
        assert_eq!(inner[11], 0);
    }

    #[test]
    fn inner_chunks_passes_framed_vp8_through() {
        let mut chunk = Vec::new();
        chunk.extend_from_slice(b"VP8 ");
        chunk.extend_from_slice(&3u32.to_le_bytes());
        chunk.extend_from_slice(&[1, 2, 3]);
        chunk.push(0);
        assert_eq!(inner_chunks(&chunk).unwrap().rest, chunk);
    }

    #[test]
    fn inner_chunks_strips_riff_and_vp8x() {
        let mut file = Vec::new();
        file.extend_from_slice(b"RIFF");
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(b"WEBP");
        file.extend_from_slice(b"VP8X");
        file.extend_from_slice(&10u32.to_le_bytes());
        file.extend_from_slice(&[0x10, 0, 0, 0, 1, 0, 0, 2, 0, 0]);
        file.extend_from_slice(b"VP8L");
        file.extend_from_slice(&3u32.to_le_bytes());
        file.extend_from_slice(&[0x2f, 9, 9]);
        file.push(0);
        let chunks = inner_chunks(&file).unwrap();
        assert_eq!(
            chunks.vp8x.as_deref(),
            Some(&[0x10, 0, 0, 0, 1, 0, 0, 2, 0, 0][..])
        );
        assert!(chunks.iccp.is_none());
        assert_eq!(&chunks.rest[0..4], b"VP8L");
        assert_eq!(chunks.rest.len(), 12);
    }

    #[test]
    fn demux_exposes_iccp_side_data() {
        let profile = srgb_icc_profile();
        let file = webp_with_iccp(&profile);
        let (header, packets) = demux_all(&file);
        assert_eq!(packets.len(), 1);
        let side_data = packets[0]
            .side_data
            .iter()
            .find(|sd| sd.data_type == PacketSideDataType::IccProfile)
            .expect("ICCP side data missing");
        assert_eq!(side_data.data, profile);
        assert_eq!(header.streams[0].codec_params.width, 2);
        assert_eq!(header.streams[0].codec_params.height, 2);
    }

    #[test]
    fn iccp_demux_mux_roundtrip_is_byte_identical() {
        let profile = srgb_icc_profile();
        let file = webp_with_iccp(&profile);
        let (header, packets) = demux_all(&file);
        let stream = header.streams.into_iter().next().unwrap();
        let out = mux_with_stream(stream, &packets).unwrap();
        assert_eq!(out, file);
    }

    #[test]
    fn mux_writes_vp8x_iccp_before_image_from_side_data() {
        let profile = srgb_icc_profile();
        let mut packet = Packet::from_slice(&[0x2f, 1, 2]);
        packet.side_data.push(PacketSideData {
            data_type: PacketSideDataType::IccProfile,
            data: profile.clone(),
        });
        let mut params = CodecParameters::new(CodecId::Webp, MediaType::Video);
        params.width = 2;
        params.height = 2;
        let out = mux_with_stream(Stream::new(0, params), &[packet]).unwrap();
        assert_eq!(&out[0..4], b"RIFF");
        assert_eq!(&out[8..12], b"WEBP");
        assert_eq!(&out[12..16], b"VP8X");
        assert_eq!(u32::from_le_bytes([out[16], out[17], out[18], out[19]]), 10);
        assert_ne!(out[20] & crate::VP8X_FLAG_ICC, 0);
        assert_eq!(&out[24..27], &[1, 0, 0]);
        assert_eq!(&out[27..30], &[1, 0, 0]);
        let iccp = 12 + 8 + 10;
        assert_eq!(&out[iccp..iccp + 4], b"ICCP");
        assert_eq!(
            u32::from_le_bytes([out[iccp + 4], out[iccp + 5], out[iccp + 6], out[iccp + 7]])
                as usize,
            profile.len()
        );
        assert_eq!(&out[iccp + 8..iccp + 8 + profile.len()], &profile[..]);
        let image = iccp + 8 + profile.len() + (profile.len() & 1);
        assert_eq!(&out[image..image + 4], b"VP8L");
    }

    #[test]
    fn no_profile_output_is_byte_identical() {
        let out = mux_to_vec(CodecId::Webp, &[Packet::from_slice(&[0x2f, 1, 2])]).unwrap();
        let expected: &[u8] = &[
            b'R', b'I', b'F', b'F', 16, 0, 0, 0, b'W', b'E', b'B', b'P', b'V', b'P', b'8', b'L', 3,
            0, 0, 0, 0x2f, 1, 2, 0,
        ];
        assert_eq!(out, expected);
        assert_eq!(md5_hex(&out), "250421999bcd48451ef3007f7667ce33");
    }
}
