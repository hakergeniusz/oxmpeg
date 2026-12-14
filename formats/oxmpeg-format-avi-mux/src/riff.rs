// RIFF header helpers for the AVI muxer, translated from FFmpeg's
// libavformat/riffenc.c (`ff_put_bmp_header`, `ff_put_wav_header`,
// `ff_parse_specific_params`) plus the small libavcodec helpers they call
// (`av_get_bits_per_sample`, `av_get_exact_bits_per_sample`,
// `av_get_audio_frame_duration2`).

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;

/// `avi_stream2fourcc()` from avienc.c:184.
pub fn stream2fourcc(index: usize, media_type: MediaType) -> [u8; 4] {
    let mut tag = *b"00wb";
    tag[0] = b'0' + (index / 10) as u8;
    tag[1] = b'0' + (index % 10) as u8;
    match media_type {
        MediaType::Video => {
            tag[2] = b'd';
            tag[3] = b'c';
        }
        MediaType::Subtitle => {
            // Note: this is not an official codec tag.
            tag[2] = b's';
            tag[3] = b'b';
        }
        _ => {}
    }
    tag
}

/// `av_gcd()`: Euclid with FFmpeg's non-positive-input shortcuts.
fn av_gcd(a: i64, b: i64) -> i64 {
    if a <= 0 {
        return b;
    }
    if b <= 0 {
        return a;
    }
    let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a as i64
}

/// `av_get_exact_bits_per_sample()` restricted to the codecs Oxmpeg knows.
fn exact_bits_per_sample(codec_id: CodecId) -> u32 {
    match codec_id {
        CodecId::PcmU8 | CodecId::PcmS8 | CodecId::PcmMulaw | CodecId::PcmAlaw => 8,
        CodecId::PcmS16le | CodecId::PcmS16be | CodecId::PcmU16le | CodecId::PcmU16be => 16,
        CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmU24le | CodecId::PcmU24be => 24,
        CodecId::PcmS32le
        | CodecId::PcmS32be
        | CodecId::PcmU32le
        | CodecId::PcmU32be
        | CodecId::PcmF32le
        | CodecId::PcmF32be => 32,
        CodecId::PcmF64le | CodecId::PcmF64be => 64,
        _ => 0,
    }
}

/// `av_get_bits_per_sample()` restricted to the codecs Oxmpeg knows.
fn bits_per_sample(codec_id: CodecId) -> u32 {
    match codec_id {
        CodecId::AdpcmImaWav | CodecId::AdpcmMs => 4,
        _ => exact_bits_per_sample(codec_id),
    }
}

/// `av_get_audio_frame_duration2()` restricted to the codecs Oxmpeg knows.
/// `frame_bytes` is 0 from `ff_parse_specific_params` and `block_align` from
/// `ff_put_wav_header`.
pub fn audio_frame_duration(par: &CodecParameters, frame_bytes: u32) -> u32 {
    let ch = par.channel_layout.nb_channels.max(0) as u32;
    let bps = exact_bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return (u64::from(frame_bytes) * 8 / (u64::from(bps) * u64::from(ch))) as u32;
    }
    let bps = par.bits_per_coded_sample;

    // Codecs with a fixed packet duration.
    match par.codec_id {
        CodecId::Mp1 => return 384,
        CodecId::Mp2 => return 1152,
        CodecId::Ac3 => return 1536,
        _ => {}
    }
    if par.sample_rate > 0 && par.codec_id == CodecId::Mp3 {
        return if par.sample_rate <= 24000 { 576 } else { 1152 };
    }

    if frame_bytes > 0 && ch > 0 && par.block_align > 0 {
        let blocks = i64::from(frame_bytes / par.block_align);
        let ba = i64::from(par.block_align);
        let ch = i64::from(ch);
        let tmp = match par.codec_id {
            CodecId::AdpcmImaWav => {
                if !(2..=5).contains(&bps) {
                    return 0;
                }
                blocks * (1 + (ba - 4 * ch) / (i64::from(bps) * ch) * 8)
            }
            CodecId::AdpcmMs => blocks * (2 + (ba - 7 * ch) * 2 / ch),
            _ => 0,
        };
        if tmp > 0 && tmp <= i64::from(i32::MAX) {
            return tmp as u32;
        }
    }

    0
}

/// `ff_parse_specific_params()` from riffenc.c:295. Returns
/// `(au_rate, au_ssize, au_scale)`.
pub fn parse_specific_params(stream: &Stream) -> (i64, i64, i64) {
    let par = &stream.codec_params;
    let audio_frame_size = i64::from(audio_frame_duration(par, 0));
    let au_ssize = i64::from(par.block_align);
    let (mut au_scale, mut au_rate) = if audio_frame_size != 0 && par.sample_rate != 0 {
        (audio_frame_size, i64::from(par.sample_rate))
    } else if matches!(
        par.media_type,
        MediaType::Video | MediaType::Data | MediaType::Subtitle
    ) {
        (
            i64::from(stream.time_base.num),
            i64::from(stream.time_base.den),
        )
    } else {
        (
            if par.block_align != 0 {
                i64::from(par.block_align) * 8
            } else {
                8
            },
            if par.bit_rate != 0 {
                par.bit_rate
            } else {
                8 * i64::from(par.sample_rate)
            },
        )
    };
    let gcd = av_gcd(au_scale, au_rate);
    if gcd != 0 {
        au_scale /= gcd;
        au_rate /= gcd;
    }
    (au_rate, au_ssize, au_scale)
}

/// `ff_put_bmp_header()` from riffenc.c:236 with `for_asf = 0` and
/// `ignore_extradata = 0`. `rgb_frame_is_flipped` mirrors the
/// `flipped_raw_rgb` muxer option.
pub fn put_bmp_header(
    io: &mut BufferedIo,
    par: &CodecParameters,
    rgb_frame_is_flipped: bool,
) -> Result<()> {
    let flipped_extradata =
        par.extradata.len() >= 9 && par.extradata[par.extradata.len() - 9..] == *b"BottomUp";
    let keep_height = flipped_extradata || rgb_frame_is_flipped;
    let extradata_size = par.extradata.len() - if flipped_extradata { 9 } else { 0 };
    let pix_fmt = par.pixel_format;
    let pal_avi = matches!(
        pix_fmt,
        PixelFormat::Pal8 | PixelFormat::MonoWhite | PixelFormat::MonoBlack
    );

    let depth = if par.bits_per_coded_sample != 0 {
        par.bits_per_coded_sample
    } else {
        24
    };

    io.write_u32le(if pal_avi {
        40
    } else {
        40 + extradata_size as u32
    })?;
    io.write_u32le(par.width)?;
    // We always store RGB top-down unless a codec tag says otherwise.
    let height = if par.codec_tag != 0 || keep_height {
        par.height as i32
    } else {
        -(par.height as i32)
    };
    io.write_u32le(height as u32)?;
    io.write_u16le(1)?; // planes
    io.write_u16le(depth as u16)?;
    io.write_u32le(par.codec_tag)?; // compression
    io.write_u32le(
        (u64::from(par.width) * u64::from(par.height) * u64::from(depth)).div_ceil(8) as u32,
    )?;
    io.write_u32le(0)?;
    io.write_u32le(0)?;
    io.write_u32le(if pal_avi {
        1u32.checked_shl(depth).unwrap_or(0)
    } else {
        0
    })?;
    io.write_u32le(0)?;

    if !par.extradata.is_empty() {
        io.write_bytes(&par.extradata[..extradata_size])?;
        if extradata_size & 1 != 0 {
            io.write_u8(0)?;
        }
    } else if pal_avi {
        for i in 0..1usize.checked_shl(depth).unwrap_or(0) {
            // Initialize 1 bpp palette to black & white: monowhite has
            // index 0 white, monoblack has index 1 white.
            let value = if (i == 0 && pix_fmt == PixelFormat::MonoWhite)
                || (i == 1 && pix_fmt == PixelFormat::MonoBlack)
            {
                0x00ff_ffff
            } else {
                0
            };
            io.write_u32le(value)?;
        }
    }
    Ok(())
}

/// The WAV channel mask for a native layout, equivalent to `AVChannelLayout.u.mask`.
fn channel_mask(layout: &ChannelLayout) -> u32 {
    if layout.order != ChannelOrder::Native {
        return 0;
    }
    layout.channels.iter().fold(0, |mask, channel| {
        mask | match channel {
            Channel::FrontLeft => 1 << 0,
            Channel::FrontRight => 1 << 1,
            Channel::FrontCenter => 1 << 2,
            Channel::LowFrequency => 1 << 3,
            Channel::BackLeft => 1 << 4,
            Channel::BackRight => 1 << 5,
            Channel::FrontLeftOfCenter => 1 << 6,
            Channel::FrontRightOfCenter => 1 << 7,
            Channel::BackCenter => 1 << 8,
            Channel::SideLeft => 1 << 9,
            Channel::SideRight => 1 << 10,
            Channel::TopCenter => 1 << 11,
            Channel::TopFrontLeft => 1 << 12,
            Channel::TopFrontCenter => 1 << 13,
            Channel::TopFrontRight => 1 << 14,
            Channel::TopBackLeft => 1 << 15,
            Channel::TopBackCenter => 1 << 16,
            Channel::TopBackRight => 1 << 17,
            _ => 0,
        }
    })
}

fn layout_eq(a: &ChannelLayout, b: &ChannelLayout) -> bool {
    a.order == b.order && a.channels == b.channels
}

/// `ff_put_wav_header()` from riffenc.c:54. `skip_channel_mask` mirrors
/// `FF_PUT_WAV_HEADER_SKIP_CHANNELMASK`.
pub fn put_wav_header(
    io: &mut BufferedIo,
    par: &CodecParameters,
    skip_channel_mask: bool,
) -> Result<()> {
    let start = io.tell()?;
    if par.codec_tag == 0 || par.codec_tag > 0xffff {
        return Err(Error::InvalidArgument);
    }

    let frame_size = i64::from(audio_frame_duration(par, par.block_align));
    let channels = par.channel_layout.nb_channels;
    let waveformatextensible = (par.channel_layout.order == ChannelOrder::Native
        && !layout_eq(&par.channel_layout, &ChannelLayout::mono())
        && !layout_eq(&par.channel_layout, &ChannelLayout::stereo()))
        || par.sample_rate > 48000
        || par.codec_id == CodecId::Eac3
        || (bits_per_sample(par.codec_id) > 16 && par.codec_tag != 0x0003);

    if waveformatextensible {
        io.write_u16le(0xfffe)?;
    } else {
        io.write_u16le(par.codec_tag as u16)?;
    }
    io.write_u16le(channels.max(0) as u16)?;
    io.write_u32le(par.sample_rate)?;

    let bps = if matches!(par.codec_id, CodecId::Mp2 | CodecId::Mp3) {
        0
    } else {
        let bps = bits_per_sample(par.codec_id);
        if bps != 0 {
            bps
        } else if par.bits_per_coded_sample != 0 {
            par.bits_per_coded_sample
        } else {
            // Default to 16.
            16
        }
    };

    let blkalign: u32 = match par.codec_id {
        CodecId::Mp2 if par.sample_rate > 0 => {
            ((144 * par.bit_rate - 1) / i64::from(par.sample_rate) + 1) as u32
        }
        CodecId::Mp3 => 576 * if par.sample_rate <= 28000 { 1 } else { 2 },
        CodecId::Ac3 => 3840,
        CodecId::Aac => 768 * channels.max(0) as u32,
        _ if par.block_align != 0 => par.block_align,
        _ => bps * channels.max(0) as u32 / av_gcd(8, i64::from(bps)) as u32,
    };

    let bytespersec: u32 = match par.codec_id {
        CodecId::PcmU8
        | CodecId::PcmS24le
        | CodecId::PcmS32le
        | CodecId::PcmF32le
        | CodecId::PcmF64le
        | CodecId::PcmS16le => par.sample_rate.wrapping_mul(blkalign),
        CodecId::AdpcmMs | CodecId::AdpcmImaWav => {
            if frame_size <= 0 {
                return Err(Error::InvalidArgument);
            }
            (i64::from(par.sample_rate) * i64::from(blkalign) / frame_size) as u32
        }
        _ => (par.bit_rate / 8) as u32,
    };
    io.write_u32le(bytespersec)?;
    io.write_u16le(blkalign as u16)?;
    io.write_u16le(bps as u16)?;

    let mut extra: Vec<u8> = Vec::new();
    match par.codec_id {
        CodecId::Mp3 => {
            extra.extend_from_slice(&1u16.to_le_bytes()); // wID
            extra.extend_from_slice(&2u32.to_le_bytes()); // fdwFlags
            extra.extend_from_slice(&1152u16.to_le_bytes()); // nBlockSize
            extra.extend_from_slice(&1u16.to_le_bytes()); // nFramesPerBlock
            extra.extend_from_slice(&1393u16.to_le_bytes()); // nCodecDelay
        }
        CodecId::Mp2 => {
            extra.extend_from_slice(&2u16.to_le_bytes()); // fwHeadLayer
            extra.extend_from_slice(&(par.bit_rate as u32).to_le_bytes()); // dwHeadBitrate
            extra.extend_from_slice(&(if channels == 2 { 1u16 } else { 8u16 }).to_le_bytes()); // fwHeadMode
            extra.extend_from_slice(&0u16.to_le_bytes()); // fwHeadModeExt
            extra.extend_from_slice(&1u16.to_le_bytes()); // wHeadEmphasis
            extra.extend_from_slice(&16u16.to_le_bytes()); // fwHeadFlags
            extra.extend_from_slice(&0u32.to_le_bytes()); // dwPTSLow
            extra.extend_from_slice(&0u32.to_le_bytes()); // dwPTSHigh
        }
        CodecId::AdpcmImaWav => {
            extra.extend_from_slice(&(frame_size as u16).to_le_bytes()); // wSamplesPerBlock
        }
        _ => {
            if !par.extradata.is_empty() {
                extra = par.extradata.clone();
            }
        }
    }

    if waveformatextensible {
        io.write_u16le((extra.len() + 22) as u16)?;
        io.write_u16le(bps as u16)?; // ValidBitsPerSample
        let mask = channel_mask(&par.channel_layout);
        io.write_u32le(if !skip_channel_mask && mask < 0x40000 {
            mask
        } else {
            0
        })?;
        io.write_u32le(par.codec_tag)?;
        io.write_u32le(0x0010_0000)?;
        io.write_u32le(0xAA00_0080)?;
        io.write_u32le(0x719B_3800)?;
    } else if par.codec_tag != 1 || !extra.is_empty() {
        if par.codec_tag == 0x1610 {
            // HEAACWAVEFORMAT
            io.write_u16le((extra.len() + 12) as u16)?;
            io.write_u16le(if extra.is_empty() { 1 } else { 0 })?; // wPayloadType
            io.write_u16le(0xfe)?; // wAudioProfileLevelIndication
            io.write_u16le(0)?; // wStructType
            io.write_u16le(0)?; // wReserved1
            io.write_u32le(0)?; // dwReserved2
        } else if par.codec_tag == 0xff && extra.is_empty() {
            // ADTS is only supported with codec tag 0x1610.
            return Err(Error::InvalidArgument);
        } else {
            io.write_u16le(extra.len() as u16)?; // cbSize
        }
    }
    io.write_bytes(&extra)?;

    if (io.tell()? - start) & 1 != 0 {
        io.write_u8(0)?;
    }
    Ok(())
}
