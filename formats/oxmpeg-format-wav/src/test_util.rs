//! Shared fixtures for the WAV demuxer and muxer tests.

/// A 602-byte BEXT fixed header plus a short coding history.
///
/// Layout per EBU Tech 3285: description 256, originator 32,
/// originator_reference 32, origination_date 10, origination_time 8,
/// time_reference 8, version 2, UMID 64, loudness 10, reserved 180.
pub(crate) fn bext_payload() -> Vec<u8> {
    let mut bext = vec![0u8; 602];
    bext[..14].copy_from_slice(b"Broadcast test");
    bext[256..264].copy_from_slice(b"OxmpegHQ");
    bext[288..295].copy_from_slice(b"ref-123");
    bext[320..330].copy_from_slice(b"2026-12-22");
    bext[330..338].copy_from_slice(b"10:20:30");
    bext[338..346].copy_from_slice(&123_456_789u64.to_le_bytes());
    bext[346..348].copy_from_slice(&1u16.to_le_bytes());
    // Basic UMID (SMPTE 330M): only the first two big-endian 64-bit parts set.
    bext[348..356].copy_from_slice(&0x060A_2B34_0101_0101u64.to_be_bytes());
    bext[356..364].copy_from_slice(&0x1314_1516_1718_191Au64.to_be_bytes());
    bext.extend_from_slice(b"A=PCM,F=48000,W=16,M=stereo\r\n");
    bext
}

/// A minimal RIFF/WAVE file with `fmt `, one extra chunk and `data`.
pub(crate) fn riff_wav_with_chunk(chunk_id: &[u8; 4], chunk: &[u8], pcm: &[u8]) -> Vec<u8> {
    riff_wav_with_chunk_pad(chunk_id, chunk, pcm, 0)
}

/// Like [`riff_wav_with_chunk`], with an explicit pad byte for odd-sized
/// chunks (RIFF pads to a word boundary).
pub(crate) fn riff_wav_with_chunk_pad(
    chunk_id: &[u8; 4],
    chunk: &[u8],
    pcm: &[u8],
    pad: u8,
) -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
    fmt.extend_from_slice(&2u16.to_le_bytes()); // channels
    fmt.extend_from_slice(&48000u32.to_le_bytes());
    fmt.extend_from_slice(&192_000u32.to_le_bytes());
    fmt.extend_from_slice(&4u16.to_le_bytes()); // block align
    fmt.extend_from_slice(&16u16.to_le_bytes()); // bits per sample

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    let riff_size_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    out.extend_from_slice(&fmt);
    out.extend_from_slice(chunk_id);
    out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
    out.extend_from_slice(chunk);
    if !chunk.len().is_multiple_of(2) {
        out.push(pad);
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    out.extend_from_slice(pcm);
    let riff_size = (out.len() - 8) as u32;
    out[riff_size_pos..riff_size_pos + 4].copy_from_slice(&riff_size.to_le_bytes());
    out
}

/// Slice out the first `bext` chunk (id, size, payload and pad byte).
pub(crate) fn find_bext_chunk(bytes: &[u8]) -> Option<&[u8]> {
    let pos = bytes.windows(4).position(|w| w == b"bext")?;
    let size = u32::from_le_bytes(bytes.get(pos + 4..pos + 8)?.try_into().ok()?) as usize;
    let end = pos + 8 + size + (size & 1);
    bytes.get(pos..end)
}
