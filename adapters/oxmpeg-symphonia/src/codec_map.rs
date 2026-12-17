use oxmpeg_core::codec_id::CodecId;
use symphonia::core::codecs::audio::AudioCodecId;

/// Map a symphonia AudioCodecId to a oxmpeg CodecId.
pub fn symphonia_to_oxmpeg(ct: AudioCodecId) -> CodecId {
    // Symphonia 0.6 audio codec ID constants.
    use symphonia::core::codecs::audio::well_known::*;

    match ct {
        // PCM
        CODEC_ID_PCM_S16LE => CodecId::PcmS16le,
        CODEC_ID_PCM_S16BE => CodecId::PcmS16be,
        CODEC_ID_PCM_S24LE => CodecId::PcmS24le,
        CODEC_ID_PCM_S24BE => CodecId::PcmS24be,
        CODEC_ID_PCM_S32LE => CodecId::PcmS32le,
        CODEC_ID_PCM_S32BE => CodecId::PcmS32be,
        CODEC_ID_PCM_U8 => CodecId::PcmU8,
        CODEC_ID_PCM_U16LE => CodecId::PcmU16le,
        CODEC_ID_PCM_U16BE => CodecId::PcmU16be,
        CODEC_ID_PCM_U24LE => CodecId::PcmU24le,
        CODEC_ID_PCM_U24BE => CodecId::PcmU24be,
        CODEC_ID_PCM_U32LE => CodecId::PcmU32le,
        CODEC_ID_PCM_U32BE => CodecId::PcmU32be,
        CODEC_ID_PCM_F32LE => CodecId::PcmF32le,
        CODEC_ID_PCM_F32BE => CodecId::PcmF32be,
        CODEC_ID_PCM_F64LE => CodecId::PcmF64le,
        CODEC_ID_PCM_F64BE => CodecId::PcmF64be,
        CODEC_ID_PCM_ALAW => CodecId::PcmAlaw,
        CODEC_ID_PCM_MULAW => CodecId::PcmMulaw,
        // ADPCM
        CODEC_ID_ADPCM_MS => CodecId::AdpcmMs,
        CODEC_ID_ADPCM_IMA_WAV => CodecId::AdpcmImaWav,
        // Lossy audio
        CODEC_ID_MP1 => CodecId::Mp1,
        CODEC_ID_MP2 => CodecId::Mp2,
        CODEC_ID_MP3 => CodecId::Mp3,
        CODEC_ID_AAC => CodecId::Aac,
        CODEC_ID_VORBIS => CodecId::Vorbis,
        CODEC_ID_OPUS => CodecId::Opus,
        // Lossless audio
        CODEC_ID_FLAC => CodecId::Flac,
        CODEC_ID_ALAC => CodecId::Alac,
        CODEC_ID_WAVPACK => CodecId::WavPack,
        _ => CodecId::None,
    }
}

/// Map a oxmpeg CodecId to a symphonia AudioCodecId (for decoder lookup).
pub fn oxmpeg_to_symphonia(id: CodecId) -> AudioCodecId {
    use symphonia::core::codecs::audio::well_known::*;

    match id {
        CodecId::PcmS16le => CODEC_ID_PCM_S16LE,
        CodecId::PcmS16be => CODEC_ID_PCM_S16BE,
        CodecId::PcmS24le => CODEC_ID_PCM_S24LE,
        CodecId::PcmS24be => CODEC_ID_PCM_S24BE,
        CodecId::PcmS32le => CODEC_ID_PCM_S32LE,
        CodecId::PcmS32be => CODEC_ID_PCM_S32BE,
        CodecId::PcmU8 => CODEC_ID_PCM_U8,
        CodecId::PcmU16le => CODEC_ID_PCM_U16LE,
        CodecId::PcmU16be => CODEC_ID_PCM_U16BE,
        CodecId::PcmU24le => CODEC_ID_PCM_U24LE,
        CodecId::PcmU24be => CODEC_ID_PCM_U24BE,
        CodecId::PcmU32le => CODEC_ID_PCM_U32LE,
        CodecId::PcmU32be => CODEC_ID_PCM_U32BE,
        CodecId::PcmF32le => CODEC_ID_PCM_F32LE,
        CodecId::PcmF32be => CODEC_ID_PCM_F32BE,
        CodecId::PcmF64le => CODEC_ID_PCM_F64LE,
        CodecId::PcmF64be => CODEC_ID_PCM_F64BE,
        CodecId::PcmAlaw => CODEC_ID_PCM_ALAW,
        CodecId::PcmMulaw => CODEC_ID_PCM_MULAW,
        CodecId::AdpcmMs => CODEC_ID_ADPCM_MS,
        CodecId::AdpcmImaWav => CODEC_ID_ADPCM_IMA_WAV,
        CodecId::Mp1 => CODEC_ID_MP1,
        CodecId::Mp2 => CODEC_ID_MP2,
        CodecId::Mp3 => CODEC_ID_MP3,
        CodecId::Aac => CODEC_ID_AAC,
        CodecId::Vorbis => CODEC_ID_VORBIS,
        CodecId::Opus => CODEC_ID_OPUS,
        CodecId::Flac => CODEC_ID_FLAC,
        CodecId::Alac => CODEC_ID_ALAC,
        CodecId::WavPack => CODEC_ID_WAVPACK,
        _ => symphonia::core::codecs::audio::CODEC_ID_NULL_AUDIO,
    }
}
