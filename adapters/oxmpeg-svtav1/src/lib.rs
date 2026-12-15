//! SVT-AV1 AV1 encoder adapter for oxmpeg.
//!
//! Wraps the system SVT-AV1 encoder library (`libSvtAv1Enc.so.4`) behind
//! oxmpeg's `Encoder` trait. The library is loaded at runtime with
//! dlopen (`libloading`); this crate never links against SVT-AV1, so
//! builds without the system library still work and encoder creation
//! fails gracefully with [`Error::Other`] when the library is absent.
//!
//! This is an optional adapter following the repository hardware-adapter
//! policy: the facade `svtav1` feature is off by default, the crate is
//! not part of the default or CLI build, and the pure-Rust rav1e encoder
//! remains the default AV1 encoder (this factory registers at priority
//! 49, below rav1e's 50; select SVT-AV1 by name `av1_svtav1` or via
//! [`create_svtav1_encoder`]).
//!
//! ## Root cause of the M0 zero-frame blocker (resolved)
//!
//! The M0 C probes produced well-formed temporal units that decoded to
//! an all-zero frame. An LD_PRELOAD byte-diff at
//! `svt_av1_enc_set_parameter` showed the 664-byte configuration passed
//! by system FFmpeg (`libsvtav1`) and by the probe was identical. The
//! difference was in the input header at `svt_av1_enc_send_picture`:
//! FFmpeg sets `n_filled_len` to the full frame size (6144 bytes for
//! 64x64 YUV420: sum of the plane sizes from `read_in_data` /
//! `av_image_fill_plane_sizes`), while the probes set it to
//! `sizeof(EbSvtIOFormat)` (40). With 40, the library logs "Invalid API
//! input buffer size detected" and encodes a zero frame (39-byte
//! packet); with the frame size it produces the byte-identical packet
//! to FFmpeg (56 bytes). This adapter therefore always sets
//! `n_filled_len` to the sum of the tight plane sizes it copies.
//!
//! ## Supported formats
//!
//! 8-bit YUV420p only, mirroring the rav1e adapter. Output packets are
//! raw AV1 temporal units (temporal delimiter + sequence header + frame
//! OBU), suitable for IVF/WebM or for decoders directly. MP4 `av1C`
//! extradata is deferred (see [`SvtAv1Encoder::extradata`]).

mod ffi;

use std::collections::VecDeque;

use ffi::{
    EB_AV1_INVALID_PICTURE, EB_AV1_KEY_PICTURE, EB_AV1_NON_REF_PICTURE, EB_BUFFERFLAG_EOS,
    EB_ERROR_BAD_PARAMETER, EB_ERROR_NONE, EB_NO_ERROR_EMPTY_QUEUE, EB_NO_ERROR_FRAME_SKIPPED,
    EB_YUV420, EbSvtAv1EncConfiguration, EbSvtIOFormat, SvtLib, cfg_offset,
};

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, PictureType};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

/// Bounded retries for a send rejected with `EB_ErrorBadParameter`
/// (input queue momentarily full): drain packets, yield, retry.
const MAX_SEND_RETRIES: usize = 64;
/// Bounded iterations when polling for packets without blocking.
const MAX_POLL_LOOPS: usize = 128;

fn svt_error(call: &str, code: ffi::EbErrorType) -> Error {
    Error::Other(format!("SVT-AV1 {call} failed with error 0x{code:08x}"))
}

/// Tight (unpadded) YUV420 8-bit frame size: luma plus two chroma planes.
/// This is the value FFmpeg's `read_in_data` puts in `n_filled_len` for
/// tight planes, and SVT-AV1 validates the input buffer against it.
fn tight_frame_size(width: u32, height: u32) -> usize {
    let w = width as usize;
    let h = height as usize;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    w * h + 2 * cw * ch
}

fn parse_option_i32(builder: &EncoderBuilder, key: &str) -> Result<Option<i32>> {
    match builder.options.get(key) {
        None => Ok(None),
        Some(v) => v
            .parse::<i32>()
            .map(Some)
            .map_err(|_| Error::InvalidArgument),
    }
}

/// AV1 encoder backed by the system SVT-AV1 library.
struct SvtAv1Encoder {
    lib: SvtLib,
    handle: *mut ffi::EbComponentType,
    /// True once `svt_av1_enc_init` succeeded; controls `deinit` in Drop.
    initialized: bool,
    width: u32,
    height: u32,
    force_key_frames: bool,
    /// Persistent input header and IO format, reused for every frame
    /// exactly like FFmpeg's `SvtContext::in_buf`. The pointees live in
    /// these boxes, so their addresses are stable while we send.
    header: Box<ffi::EbBufferHeaderType>,
    ioformat: Box<EbSvtIOFormat>,
    /// Owned tight plane copies for the frame being sent. SVT-AV1 copies
    /// the picture synchronously inside `svt_av1_enc_send_picture`
    /// (verified in M1: a 5-frame probe reusing one buffer per frame
    /// produced a stream byte-identical to FFmpeg encoding the same
    /// sequence), so reusing these buffers on the next frame is safe.
    planes: [Vec<u8>; 3],
    pending: VecDeque<Packet>,
    /// Bare sequence-header OBU from `svt_av1_enc_stream_header`
    /// (empty when that optional call failed). Not an `av1C` record.
    stream_header_obu: Vec<u8>,
    eos_sent: bool,
    eos_received: bool,
}

/// The raw SVT pointers (`handle`, the boxed header/ioformat pointees)
/// make this wrapper `!Send` by default, but every field is only ever
/// accessed through `&mut self` encoder methods, and `Drop` runs the
/// deinit/release calls exactly once on the owning thread before any
/// field drops. Moving the wrapper to another thread therefore moves
/// sole ownership of the SVT handle and its buffers; nothing is shared
/// or used concurrently. `SvtLib`'s function pointers and dlopen handle
/// are likewise only called through `&mut self`.
unsafe impl Send for SvtAv1Encoder {}

enum Poll {
    Packet(Packet),
    /// EOS-flagged empty packet: stream fully drained.
    Eos,
    /// No packet available right now.
    Again,
}

impl SvtAv1Encoder {
    fn new(builder: &EncoderBuilder) -> Result<Self> {
        if builder.pixel_format != PixelFormat::Yuv420p {
            tracing::warn!(
                "unsupported pixel format for SVT-AV1: {:?}",
                builder.pixel_format
            );
            return Err(Error::PatchwelcomeNotImplemented);
        }
        if builder.width == 0 || builder.height == 0 {
            return Err(Error::InvalidArgument);
        }

        // "preset" wins over the rav1e-style "speed" alias. An
        // unparsable value for the selected key is an error.
        let preset = if builder.options.get("preset").is_some() {
            parse_option_i32(builder, "preset")?
        } else {
            parse_option_i32(builder, "speed")?
        };
        if let Some(p) = preset
            && !(-1..=13).contains(&p)
        {
            return Err(Error::InvalidArgument);
        }
        let crf = parse_option_i32(builder, "crf")?;
        let qp_opt = parse_option_i32(builder, "qp")?;
        let gop = if builder.options.get("gop").is_some() {
            parse_option_i32(builder, "gop")?
        } else {
            parse_option_i32(builder, "keyint")?
        };
        for v in [crf, qp_opt].into_iter().flatten() {
            if !(0..=63).contains(&v) {
                return Err(Error::InvalidArgument);
            }
        }
        let force_key_frames = gop == Some(1);

        let lib = SvtLib::load()?;
        // The configuration struct layout is version-specific; the
        // 664-byte layout pinned here is SVT-AV1 4.x. Fail loudly on a
        // major-version mismatch instead of corrupting memory.
        if let Some(version) = lib.version_string()
            && !version.starts_with("v4.")
        {
            return Err(Error::Other(format!(
                "unsupported SVT-AV1 version {version}: config layout is for 4.x"
            )));
        }

        let mut cfg = Box::new(EbSvtAv1EncConfiguration::zeroed());
        let mut handle = ffi::null_component();
        // SAFETY: `handle` is a valid out-pointer; `cfg` is a fully
        // allocated 664-byte configuration the library fills with
        // defaults. On failure the handle is either null or released
        // below before returning.
        let code = unsafe { (lib.init_handle)(&mut handle, std::ptr::from_mut(&mut *cfg)) };
        if code != EB_ERROR_NONE {
            tracing::error!("SVT-AV1 init_handle failed: 0x{code:08x}");
            if !handle.is_null() {
                // SAFETY: best-effort release of a partially built handle.
                unsafe { (lib.deinit_handle)(handle) };
            }
            return Err(svt_error("init_handle", code));
        }
        if handle.is_null() {
            return Err(Error::Other(
                "SVT-AV1 init_handle returned a null handle".into(),
            ));
        }

        // Fields FFmpeg sets in config_enc_params for the cases this
        // adapter supports. Everything else keeps the library defaults
        // from init_handle, which the M1 byte-diff showed are already
        // identical to FFmpeg's values for an unspecified-color,
        // closed-GOP (+cgop default) encode: profile main, level auto,
        // color primaries/transfer/matrix unspecified (2), color_range
        // studio (0), intra_refresh_type 2 (closed GOP).
        cfg.set_u32(cfg_offset::SOURCE_WIDTH, builder.width);
        cfg.set_u32(cfg_offset::SOURCE_HEIGHT, builder.height);
        if builder.time_base.num > 0 && builder.time_base.den > 0 {
            cfg.set_u32(
                cfg_offset::FRAME_RATE_NUMERATOR,
                builder.time_base.den as u32,
            );
            cfg.set_u32(
                cfg_offset::FRAME_RATE_DENOMINATOR,
                builder.time_base.num as u32,
            );
        }
        cfg.set_u32(cfg_offset::ENCODER_BIT_DEPTH, 8);
        cfg.set_u32(cfg_offset::ENCODER_COLOR_FORMAT, EB_YUV420);
        if let Some(p) = preset
            && p >= -1
        {
            cfg.set_i8(cfg_offset::ENC_MODE, p as i8);
        }
        if let Some(crf) = crf.filter(|v| *v > 0) {
            cfg.set_u32(cfg_offset::QP, crf as u32);
            cfg.set_u8(cfg_offset::RATE_CONTROL_MODE, 0);
        } else if let Some(qp) = qp_opt.filter(|v| *v > 0) {
            cfg.set_u32(cfg_offset::QP, qp as u32);
            cfg.set_u8(cfg_offset::RATE_CONTROL_MODE, 0);
            cfg.set_u8(cfg_offset::AQ_MODE, 0);
        } else if builder.bit_rate > 0 {
            let target = u32::try_from(builder.bit_rate).map_err(|_| Error::InvalidArgument)?;
            cfg.set_u32(cfg_offset::TARGET_BIT_RATE, target);
            // FFmpeg sets mode 1 (VBR) for a bare `-b` (rc_max_rate is
            // still 0, so it differs from the target rate).
            cfg.set_u8(cfg_offset::RATE_CONTROL_MODE, 1);
        }
        if force_key_frames {
            cfg.set_u8(cfg_offset::FORCE_KEY_FRAMES, 1);
        }

        // SAFETY: `handle` came from init_handle and `cfg` outlives the
        // call; the library copies the configuration contents.
        let code = unsafe { (lib.set_parameter)(handle, std::ptr::from_mut(&mut *cfg)) };
        if code != EB_ERROR_NONE {
            tracing::error!("SVT-AV1 set_parameter failed: 0x{code:08x}");
            // SAFETY: handle is valid and enc_init was never called, so
            // only the handle itself is released.
            unsafe { (lib.deinit_handle)(handle) };
            return Err(svt_error("set_parameter", code));
        }
        // SAFETY: same handle contract as set_parameter.
        let code = unsafe { (lib.init)(handle) };
        if code != EB_ERROR_NONE {
            tracing::error!("SVT-AV1 init failed: 0x{code:08x}");
            // SAFETY: init failed, so release only the handle.
            unsafe { (lib.deinit_handle)(handle) };
            return Err(svt_error("init", code));
        }

        let mut encoder = Self {
            lib,
            handle,
            initialized: true,
            width: builder.width,
            height: builder.height,
            force_key_frames,
            header: Box::new(ffi::EbBufferHeaderType::default()),
            ioformat: Box::new(EbSvtIOFormat::default()),
            planes: [Vec::new(), Vec::new(), Vec::new()],
            pending: VecDeque::new(),
            stream_header_obu: Vec::new(),
            eos_sent: false,
            eos_received: false,
        };
        encoder.fetch_stream_header();
        Ok(encoder)
    }

    /// Best-effort fetch of the bare sequence-header OBU. Failure only
    /// leaves `stream_header_obu` empty; packets carry their own
    /// sequence header in every temporal unit.
    fn fetch_stream_header(&mut self) {
        let mut header: *mut ffi::EbBufferHeaderType = std::ptr::null_mut();
        // SAFETY: handle is initialized; `header` out-pointer is valid.
        let code = unsafe { (self.lib.stream_header)(self.handle, &mut header) };
        if code != EB_ERROR_NONE || header.is_null() {
            tracing::warn!("SVT-AV1 stream_header failed: 0x{code:08x}");
            return;
        }
        // SAFETY: on success the library returns a header whose
        // p_buffer/n_filled_len describe the sequence-header OBU until
        // stream_header_release is called.
        unsafe {
            let h = &*header;
            if !h.p_buffer.is_null() && h.n_filled_len > 0 {
                let bytes = std::slice::from_raw_parts(h.p_buffer, h.n_filled_len as usize);
                self.stream_header_obu = bytes.to_vec();
            }
            (self.lib.stream_header_release)(header);
        }
    }

    /// Copy the frame's planes into owned tight buffers.
    /// Returns the tight frame size for `n_filled_len`.
    fn copy_frame(&mut self, frame: &Frame) -> Result<usize> {
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.width || video.height != self.height {
            return Err(Error::InvalidArgument);
        }
        if video.planes.len() < 3 {
            return Err(Error::InvalidData);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let dims = [(w, h), (cw, ch), (cw, ch)];

        for (i, (cols, rows)) in dims.iter().enumerate() {
            let plane = &video.planes[i];
            let linesize = if plane.linesize == 0 {
                *cols
            } else {
                plane.linesize
            };
            if linesize < *cols {
                return Err(Error::InvalidData);
            }
            // Last row only needs `cols` bytes; earlier rows need a
            // full stride. Compute the required source length checked.
            let needed = rows
                .checked_sub(1)
                .and_then(|r| r.checked_mul(linesize))
                .and_then(|n| n.checked_add(*cols))
                .ok_or(Error::InvalidData)?;
            let data = plane.buffer.data();
            let src = data
                .get(plane.offset..plane.offset.checked_add(needed).ok_or(Error::InvalidData)?)
                .ok_or(Error::InvalidData)?;

            let dst = &mut self.planes[i];
            dst.clear();
            dst.resize(cols * rows, 0);
            for row in 0..*rows {
                let s = row * linesize;
                let d = row * cols;
                dst[d..d + cols].copy_from_slice(&src[s..s + cols]);
            }
        }
        Ok(tight_frame_size(self.width, self.height))
    }

    /// Poll the library once for a packet.
    fn poll_packet(&mut self, pic_send_done: u8) -> Result<Poll> {
        let mut out: *mut ffi::EbBufferHeaderType = std::ptr::null_mut();
        // SAFETY: handle is initialized; `out` is a valid out-pointer.
        let code = unsafe { (self.lib.get_packet)(self.handle, &mut out, pic_send_done) };
        if code == EB_NO_ERROR_EMPTY_QUEUE {
            return Ok(Poll::Again);
        }
        if code != EB_ERROR_NONE {
            tracing::error!("SVT-AV1 get_packet failed: 0x{code:08x}");
            return Err(svt_error("get_packet", code));
        }
        if out.is_null() {
            return Ok(Poll::Again);
        }
        // SAFETY: on success `out` points to a pooled header whose
        // p_buffer/n_filled_len describe the packet until released.
        // Copy the bytes out before releasing it back to the pool.
        let (packet, is_eos) = unsafe {
            let h = &*out;
            let data: Vec<u8> = if h.p_buffer.is_null() || h.n_filled_len == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(h.p_buffer, h.n_filled_len as usize).to_vec()
            };
            let mut pkt = Packet::from_slice(&data);
            pkt.pts = h.pts;
            pkt.dts = h.dts;
            pkt.duration = 1;
            if h.pic_type == EB_AV1_KEY_PICTURE {
                pkt.flags |= PacketFlags::KEY;
            }
            if h.pic_type == EB_AV1_NON_REF_PICTURE {
                pkt.flags |= PacketFlags::DISPOSABLE;
            }
            let is_eos = h.flags & EB_BUFFERFLAG_EOS != 0;
            (pkt, is_eos)
        };
        // SAFETY: `out` is the pooled header from get_packet above;
        // release_out_buffer nulls the pointer in place.
        unsafe { (self.lib.release_out_buffer)(&mut out) };
        if is_eos {
            self.eos_received = true;
            if packet.data.data().is_empty() {
                return Ok(Poll::Eos);
            }
            // EOS packet carrying data: deliver it; the next poll
            // reports Eof via `eos_received`.
        }
        Ok(Poll::Packet(packet))
    }

    /// Drain every currently available packet into the pending queue.
    fn drain_available(&mut self) -> Result<()> {
        for _ in 0..MAX_POLL_LOOPS {
            match self.poll_packet(0)? {
                Poll::Packet(pkt) => self.pending.push_back(pkt),
                Poll::Again | Poll::Eos => break,
            }
        }
        Ok(())
    }
}

impl Drop for SvtAv1Encoder {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        // SAFETY: handle came from init_handle and has not been released;
        // `self.lib` (and its dlopen handle) is still alive because
        // fields drop only after this impl runs.
        unsafe {
            if self.initialized {
                (self.lib.deinit)(self.handle);
            }
            (self.lib.deinit_handle)(self.handle);
        }
        self.handle = ffi::null_component();
    }
}

impl Encoder for SvtAv1Encoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        let Some(frame) = frame else {
            return self.send_eos();
        };
        if self.eos_sent {
            tracing::warn!("SVT-AV1 send_frame called after EOS");
            return Err(Error::InvalidData);
        }

        let filled = self.copy_frame(frame)?;
        let video = frame.video().ok_or(Error::InvalidData)?;
        let is_key = self.force_key_frames
            || frame.flags.contains(oxmpeg_core::frame::FrameFlags::KEY)
            || video.picture_type == PictureType::I;

        // Fill the persistent header/ioformat exactly like FFmpeg's
        // read_in_data + eb_send_frame, except that we point at owned
        // tight plane copies. The crucial field is `n_filled_len`:
        // it must be the full frame size, NOT sizeof(EbSvtIOFormat).
        // With 40 the library logs "Invalid API input buffer size
        // detected" and encodes an all-zero frame (M0 blocker).
        self.ioformat.luma = self.planes[0].as_mut_ptr();
        self.ioformat.cb = self.planes[1].as_mut_ptr();
        self.ioformat.cr = self.planes[2].as_mut_ptr();
        self.ioformat.y_stride = self.width;
        self.ioformat.cb_stride = self.width.div_ceil(2);
        self.ioformat.cr_stride = self.width.div_ceil(2);

        let filled_u32 = u32::try_from(filled).map_err(|_| Error::InvalidArgument)?;
        self.header.size = std::mem::size_of::<ffi::EbBufferHeaderType>() as u32;
        self.header.p_buffer = std::ptr::from_mut(&mut *self.ioformat).cast::<u8>();
        self.header.n_filled_len = filled_u32;
        self.header.n_alloc_len = 0; // untouched by FFmpeg's alloc_buffer too
        self.header.p_app_private = std::ptr::null_mut();
        self.header.wrapper_ptr = std::ptr::null_mut();
        self.header.n_tick_count = 0;
        self.header.dts = 0;
        self.header.pts = frame.pts;
        self.header.temporal_layer_index = 0;
        self.header.qp = 0;
        self.header.avg_qp = 0;
        self.header.pic_type = if is_key {
            EB_AV1_KEY_PICTURE
        } else {
            EB_AV1_INVALID_PICTURE
        };
        self.header.flags = 0;
        self.header.metadata = std::ptr::null_mut();

        // SAFETY: handle is initialized; `header` is a persistent box
        // whose pointee (ioformat + owned planes) stays alive and
        // unmodified until the call returns. SVT-AV1 copies the picture
        // synchronously, so the buffers may be reused next frame.
        // The header pointer is taken fresh for every attempt.
        for attempt in 0..=MAX_SEND_RETRIES {
            let code = unsafe { (self.lib.send_picture)(self.handle, &mut *self.header) };
            match code {
                EB_ERROR_NONE | EB_NO_ERROR_FRAME_SKIPPED => return Ok(()),
                EB_ERROR_BAD_PARAMETER if attempt < MAX_SEND_RETRIES => {
                    // Input queue momentarily full (or a previous packet
                    // not yet drained): drain what is available, yield,
                    // and retry the same picture. Our buffers are not
                    // touched between attempts.
                    self.drain_available()?;
                    std::thread::yield_now();
                }
                EB_ERROR_BAD_PARAMETER => return Err(Error::Again),
                other => {
                    tracing::error!("SVT-AV1 send_picture failed: 0x{other:08x}");
                    return Err(svt_error("send_picture", other));
                }
            }
        }
        Err(Error::Again)
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(pkt) = self.pending.pop_front() {
            return Ok(pkt);
        }
        if self.eos_received {
            return Err(Error::Eof);
        }
        for _ in 0..MAX_POLL_LOOPS {
            let done = u8::from(self.eos_sent);
            match self.poll_packet(done)? {
                Poll::Packet(pkt) => {
                    if pkt.data.data().is_empty() && !self.eos_received {
                        // Empty non-EOS packet: keep polling.
                        continue;
                    }
                    return Ok(pkt);
                }
                Poll::Eos => return Err(Error::Eof),
                Poll::Again => return Err(Error::Again),
            }
        }
        Err(Error::Again)
    }

    fn flush(&mut self) {
        // SVT-AV1 cannot reset a live context without deinit/reinit;
        // mirror the rav1e adapter and only clear pending packets.
        // Library state is otherwise left untouched.
        self.pending.clear();
    }

    fn extradata(&self) -> Option<Vec<u8>> {
        // Deferred in M1: the stream header OBU is not an av1C record
        // (it lacks the 4-byte AV1CodecConfigurationRecord prefix), so
        // returning it here would corrupt MP4 output. Raw OBU/IVF
        // users can use the value from `create_svtav1_encoder`.
        None
    }
}

impl SvtAv1Encoder {
    fn send_eos(&mut self) -> Result<()> {
        if self.eos_sent {
            return Ok(());
        }
        // FFmpeg-style EOS header: fully zeroed, only pic_type and the
        // EOS flag set (note: size stays 0), result ignored. We add a
        // bounded drain-and-retry only when the first attempt is
        // rejected with BadParameter, otherwise the flush through
        // get_packet(pic_send_done=1) would block on a full queue.
        let mut eos = ffi::EbBufferHeaderType {
            pic_type: EB_AV1_INVALID_PICTURE,
            flags: EB_BUFFERFLAG_EOS,
            ..Default::default()
        };
        for attempt in 0..16 {
            // SAFETY: `eos` is a valid, fully initialized header on the
            // stack for the duration of the call.
            let code = unsafe { (self.lib.send_picture)(self.handle, &mut eos) };
            if code != EB_ERROR_BAD_PARAMETER {
                tracing::debug!("SVT-AV1 EOS send_picture returned 0x{code:08x} (ignored)");
                break;
            }
            if attempt == 15 {
                tracing::debug!("SVT-AV1 EOS send_picture rejected after retries (ignored)");
                break;
            }
            self.drain_available()?;
            std::thread::yield_now();
        }
        self.eos_sent = true;
        Ok(())
    }
}

// --- Factory registration ---

struct SvtAv1EncoderFactory;

impl EncoderFactory for SvtAv1EncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Av1,
            name: "av1_svtav1",
            long_name: "AV1 Video [SVT-AV1]",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::DELAY,
            properties: CodecProperties::LOSSY,
            supported_sample_formats: &[],
            supported_pixel_formats: &[PixelFormat::Yuv420p],
            // Below rav1e (50): pure-Rust rav1e stays the default AV1
            // encoder. SVT-AV1 needs an optional system library and
            // encoder creation would fail hard where it is absent, so
            // it must not shadow rav1e in builder.open(). Select it by
            // name ("av1_svtav1") or via create_svtav1_encoder.
            priority: 49,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(SvtAv1Encoder::new(&builder)?))
    }
}

inventory::submit!(&SvtAv1EncoderFactory as &dyn EncoderFactory);

/// Create an SVT-AV1 encoder and return `(encoder, stream_header_obu)`.
///
/// The second value is the bare AV1 sequence-header OBU from
/// `svt_av1_enc_stream_header` (empty if that optional call failed).
/// It is raw OBU data for IVF/WebM-style use, not an MP4 `av1C` record;
/// every temporal unit packet also carries its own sequence header.
///
/// Options (builder string options): `preset` (or rav1e-style `speed`),
/// SVT-AV1 preset -1..=13; `crf` 1..=63; `qp` 1..=63 (ignored when
/// `crf` is set, matching FFmpeg); `gop`/`keyint` (1 forces keyframes
/// via `force_key_frames`, like FFmpeg). Frame rate comes from
/// `builder.time_base` (time_base 1/30 encodes as 30/1 fps). A positive
/// `builder.bit_rate` without `crf`/`qp` selects VBR target bitrate.
pub fn create_svtav1_encoder(builder: EncoderBuilder) -> Result<(Box<dyn Encoder>, Vec<u8>)> {
    let wrapper = SvtAv1Encoder::new(&builder)?;
    let stream_header_obu = wrapper.stream_header_obu.clone();
    Ok((Box::new(wrapper), stream_header_obu))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_offsets_match_svt43_fixture() {
        // Values measured by the C offsetof probe against SVT-AV1 4.3.0.
        assert_eq!(cfg_offset::ENC_MODE, 0);
        assert_eq!(cfg_offset::SOURCE_WIDTH, 20);
        assert_eq!(cfg_offset::SOURCE_HEIGHT, 24);
        assert_eq!(cfg_offset::FRAME_RATE_NUMERATOR, 36);
        assert_eq!(cfg_offset::FRAME_RATE_DENOMINATOR, 40);
        assert_eq!(cfg_offset::ENCODER_BIT_DEPTH, 44);
        assert_eq!(cfg_offset::ENCODER_COLOR_FORMAT, 48);
        assert_eq!(cfg_offset::RATE_CONTROL_MODE, 112);
        assert_eq!(cfg_offset::QP, 116);
        assert_eq!(cfg_offset::TARGET_BIT_RATE, 124);
        assert_eq!(cfg_offset::AQ_MODE, 332);
        assert_eq!(cfg_offset::FORCE_KEY_FRAMES, 373);
        assert_eq!(std::mem::size_of::<EbSvtAv1EncConfiguration>(), 664);
    }

    #[test]
    fn tight_frame_size_is_full_frame_not_ioformat_size() {
        // The M0 blocker in one assertion: 64x64 YUV420 tight size is
        // 6144 (what FFmpeg puts in n_filled_len), not 40.
        assert_eq!(tight_frame_size(64, 64), 6144);
        assert_eq!(tight_frame_size(176, 144), 176 * 144 * 3 / 2);
        assert_eq!(std::mem::size_of::<EbSvtIOFormat>(), 40);
    }

    #[test]
    fn missing_library_is_graceful_error() {
        let err = SvtLib::load_from(&["libSvtAv1Enc.so.4.definitely_missing_for_test"])
            .err()
            .expect("loading a missing library must fail");
        match err {
            Error::Other(msg) => assert!(msg.contains("libSvtAv1Enc"), "{msg}"),
            other => panic!("expected Error::Other, got {other:?}"),
        }
    }

    #[test]
    fn unsupported_pixel_format_rejected() {
        let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
        builder.width = 64;
        builder.height = 64;
        builder.pixel_format = PixelFormat::Yuv444p;
        assert!(matches!(
            SvtAv1Encoder::new(&builder),
            Err(Error::PatchwelcomeNotImplemented)
        ));
    }

    #[test]
    fn zero_dimensions_rejected() {
        let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
        builder.pixel_format = PixelFormat::Yuv420p;
        assert!(matches!(
            SvtAv1Encoder::new(&builder),
            Err(Error::InvalidArgument)
        ));
    }
}
