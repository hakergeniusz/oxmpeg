# oxmpeg-opus-enc

Opus encoder adapter for oxmpeg backed by the pure-Rust rusty-opus crate.

## Overview

Opus encoder adapter backed by the pure-Rust `rusty-opus` crate (RFC 6716). No upstream
source is copied here: the crate provides the codec, and this adapter only converts
oxmpeg frame/packet types and registers the encoder.
`extradata` is the RFC 7845 `OpusHead` identification header that Ogg and Matroska need
to describe an Opus stream. One or two channels are a single Opus stream (channel
mapping family 0); 3-8 channels use the multistream wrapper with mapping family 1, i.e.
Vorbis channel order (RFC 7845 §5.1.1), reordering the native-order input first. The
encoder delay it declares (pre-skip) is the codec lookahead in 48 kHz samples: 120 for
CELT-only streams (restricted low delay and general audio, which is CELT at typical
rates) and 312 for voice, where SILK/hybrid dominates.

## API

- `MAX_PACKET_SIZE` const
- `DEFAULT_FRAME_SIZE` const

## Status

- Registers `RustyOpusEncoderFactory` as a `EncoderFactory`.
