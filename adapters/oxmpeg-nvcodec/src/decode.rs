#![allow(unsafe_code)] // Direct CUDA/NVDEC driver calls and C callbacks require unsafe
//! NVDEC decode session for H.264 (M1).
//!
//! The session owns a CUDA context, an NVDEC video parser and the NVDEC
//! decoder the parser's sequence callback creates. Compressed packets are fed
//! to `cuvidParseVideoData` as Annex B; the parser calls back with picture
//! parameters (decoded via `cuvidDecodePicture`) and with display information,
//! which is mapped with `cuvidMapVideoFrame64` and copied to host YUV planes.
//!
//! The parser does the H.264 bitstream parsing, so the adapter never
//! reimplements a slice header parser; the software H.264 decoder remains the
//! parity target (see the project hardware policy).

use core::ffi::{c_int, c_uint, c_ulong, c_void};
use core::ptr;
use std::collections::VecDeque;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use tracing::{debug, trace};

use crate::ffi::cuda::{
    CUDA_MEMCPY2D, CUcontext, CUdeviceptr, CUmemorytype, CUresult, CuCtxPopCurrent,
    CuCtxPushCurrent,
};
use crate::ffi::cuvid::{
    CUVIDDECODECAPS, CUVIDDECODECREATEINFO, CUVIDEOFORMAT, CUVIDPARSERDISPINFO, CUVIDPARSERPARAMS,
    CUVIDPICPARAMS, CUVIDPROCPARAMS, CUVIDSOURCEDATAPACKET, CUvideodecoder, CUvideoparser,
    CudaVideoChromaFormat, CudaVideoCodec, CudaVideoSurfaceFormat, CuvidRect, CuvideoDisplayArea,
};
use crate::loader::{CudaApi, CuvidApi, NvLibraries, libraries};

/// FFmpeg's `NVDEC_MAX_DECODE_SURFACES`: upper bound on decode surfaces.
const MAX_DECODE_SURFACES: c_uint = 32;
/// Maximum display queue delay, as FFmpeg's `CUVID_MAX_DISPLAY_DELAY`.
const MAX_DISPLAY_DELAY: c_uint = 4;

/// State shared with the NVDEC parser callbacks.
///
/// The parser receives a raw pointer to this allocation as `pUserData`. The
/// callbacks only run synchronously inside `cuvidParseVideoData`, while the
/// session holds `&mut self`, so there is never a second live reference.
struct ParserState {
    cuda: &'static CudaApi,
    cuvid: &'static CuvidApi,
    decoder: CUvideodecoder,
    surfaces: c_uint,
    /// Output (target) width in pixels, even-aligned.
    width: u32,
    /// Output (target) height in pixels, even-aligned.
    height: u32,
    time_base: Rational,
    frames: VecDeque<Frame>,
    error: Option<String>,
}

impl ParserState {
    fn new(cuda: &'static CudaApi, cuvid: &'static CuvidApi, time_base: Rational) -> Self {
        Self {
            cuda,
            cuvid,
            decoder: ptr::null_mut(),
            surfaces: 0,
            width: 0,
            height: 0,
            time_base,
            frames: VecDeque::new(),
            error: None,
        }
    }

    /// Handles `pfnSequenceCallback`: validates the format and creates the
    /// NVDEC decoder once per sequence.
    fn on_sequence(&mut self, format: &CUVIDEOFORMAT) -> Result<c_uint> {
        if format.chroma_format != CudaVideoChromaFormat::YUV420
            || format.bit_depth_luma_minus8 != 0
        {
            return Err(Error::PatchwelcomeNotImplemented
                .with_context("NVDEC M1 supports only 8-bit 4:2:0 H.264"));
        }

        let coded_width = format.coded_width;
        let coded_height = format.coded_height;
        if coded_width == 0 || coded_height == 0 || coded_width > 32768 || coded_height > 32768 {
            return Err(Error::InvalidData.with_context("NVDEC reported an invalid frame size"));
        }

        // Display area excludes macroblock padding; NVDEC writes the display
        // area into an even-aligned target surface (FFmpeg's cuviddec.c does
        // the same, because 4:2:0 output dimensions must be even).
        let display_area = {
            let width = format.display_area.right - format.display_area.left;
            let height = format.display_area.bottom - format.display_area.top;
            if width > 0
                && height > 0
                && width as u32 <= coded_width
                && height as u32 <= coded_height
            {
                format.display_area
            } else {
                CuvideoDisplayArea {
                    left: 0,
                    top: 0,
                    right: coded_width as c_int,
                    bottom: coded_height as c_int,
                }
            }
        };
        let display_width = (display_area.right - display_area.left) as u32;
        let display_height = (display_area.bottom - display_area.top) as u32;
        let target_width = (display_width + 1) & !1;
        let target_height = (display_height + 1) & !1;
        let clamp_short = |value: c_int| value.clamp(0, i16::MAX as c_int) as i16;

        if !self.decoder.is_null() {
            if target_width == self.width && target_height == self.height {
                return Ok(self.surfaces);
            }
            return Err(Error::PatchwelcomeNotImplemented
                .with_context("NVDEC M1 does not support mid-stream resolution changes"));
        }

        // SAFETY: the caps struct is a valid, fully initialized local, and the
        // entry point was resolved from libnvcuvid with exactly this signature.
        let mut caps = CUVIDDECODECAPS::new(CudaVideoCodec::H264, CudaVideoChromaFormat::YUV420, 0);
        let result = unsafe { (self.cuvid.cuvid_get_decoder_caps)(&mut caps) };
        if !result.is_success() {
            return Err(cuda_error("cuvidGetDecoderCaps(H.264)", result));
        }
        if caps.bIsSupported == 0 {
            return Err(Error::Other("GPU cannot decode H.264 with NVDEC".into()));
        }
        if coded_width > caps.nMaxWidth
            || coded_height > caps.nMaxHeight
            || coded_width < u32::from(caps.nMinWidth)
            || coded_height < u32::from(caps.nMinHeight)
        {
            return Err(Error::InvalidArgument.with_context(format!(
                "NVDEC H.264 supports {}x{}..{}x{}, got {coded_width}x{coded_height}",
                caps.nMinWidth, caps.nMinHeight, caps.nMaxWidth, caps.nMaxHeight
            )));
        }

        let surfaces = c_uint::from(format.min_num_decode_surfaces).clamp(1, MAX_DECODE_SURFACES);

        let mut info = CUVIDDECODECREATEINFO {
            ulWidth: coded_width as c_ulong,
            ulHeight: coded_height as c_ulong,
            ulNumDecodeSurfaces: surfaces as c_ulong,
            CodecType: CudaVideoCodec::H264,
            ChromaFormat: CudaVideoChromaFormat::YUV420,
            bitDepthMinus8: 0,
            ulMaxWidth: coded_width as c_ulong,
            ulMaxHeight: coded_height as c_ulong,
            // Crop to the display area and write it into the even-aligned
            // target rectangle, like FFmpeg's cuviddec.c.
            display_area: CuvidRect {
                left: clamp_short(display_area.left),
                top: clamp_short(display_area.top),
                right: clamp_short(display_area.right),
                bottom: clamp_short(display_area.bottom),
            },
            OutputFormat: CudaVideoSurfaceFormat::NV12,
            ulTargetWidth: target_width as c_ulong,
            ulTargetHeight: target_height as c_ulong,
            ulNumOutputSurfaces: 1,
            target_rect: CuvidRect {
                left: 0,
                top: 0,
                right: clamp_short(target_width as c_int),
                bottom: clamp_short(target_height as c_int),
            },
            ..Default::default()
        };

        let mut decoder: CUvideodecoder = ptr::null_mut();
        // SAFETY: `decoder` and `info` are valid local storage, and the entry
        // point was resolved from libnvcuvid with exactly this signature.
        let result = unsafe { (self.cuvid.cuvid_create_decoder)(&mut decoder, &mut info) };
        if !result.is_success() {
            return Err(cuda_error("cuvidCreateDecoder(H.264)", result));
        }

        self.decoder = decoder;
        self.surfaces = surfaces;
        self.width = target_width;
        self.height = target_height;
        trace!(
            width = target_width,
            height = target_height,
            surfaces,
            "created NVDEC H.264 decoder"
        );
        Ok(surfaces)
    }

    /// Handles `pfnDecodePicture`.
    fn on_decode(&mut self, pic_params: &mut CUVIDPICPARAMS) -> Result<()> {
        if self.decoder.is_null() {
            return Err(Error::Bug.with_context("NVDEC decode callback without a decoder"));
        }
        // SAFETY: the decoder handle was created above, `pic_params` comes
        // from the parser and stays valid for the call.
        let result = unsafe { (self.cuvid.cuvid_decode_picture)(self.decoder, pic_params) };
        if result.is_success() {
            Ok(())
        } else {
            Err(cuda_error("cuvidDecodePicture", result))
        }
    }

    /// Handles `pfnDisplayPicture`: maps the decoded surface, downloads it to
    /// host YUV planes and queues the frame.
    fn on_display(&mut self, disp_info: &CUVIDPARSERDISPINFO) -> Result<()> {
        if self.decoder.is_null() {
            return Err(Error::Bug.with_context("NVDEC display callback without a decoder"));
        }

        // Wait for the picture to finish decoding before mapping it. FFmpeg
        // relies on same-context ordering; an explicit sync keeps the download
        // correct without depending on driver-internal serialization.
        // SAFETY: called with the CUDA context current (the parse call pushed it).
        let result = unsafe { (self.cuda.cu_ctx_synchronize)() };
        if !result.is_success() {
            return Err(cuda_error("cuCtxSynchronize", result));
        }

        let mut proc_params = CUVIDPROCPARAMS {
            progressive_frame: 1,
            ..Default::default()
        };
        let mut dev_ptr: CUdeviceptr = 0;
        let mut pitch: c_uint = 0;
        // SAFETY: valid out-params, an initialized CUVIDPROCPARAMS, and a
        // decoder handle owned by this session.
        let result = unsafe {
            (self.cuvid.cuvid_map_video_frame)(
                self.decoder,
                disp_info.picture_index,
                &mut dev_ptr,
                &mut pitch,
                &mut proc_params,
            )
        };
        if !result.is_success() {
            return Err(cuda_error("cuvidMapVideoFrame64", result));
        }

        let pts = rescale_timestamp(disp_info.timestamp, NVDEC_TIMESTAMP_BASE, self.time_base);
        let copy_result = self.download(dev_ptr, pitch as usize, pts);

        // SAFETY: `dev_ptr` came from the matching map call just above.
        let unmap = unsafe { (self.cuvid.cuvid_unmap_video_frame)(self.decoder, dev_ptr) };
        let frame = copy_result?;
        if !unmap.is_success() {
            return Err(cuda_error("cuvidUnmapVideoFrame64", unmap));
        }

        self.frames.push_back(frame);
        Ok(())
    }

    /// Copies the mapped NV12 surface into Y/U/V host planes.
    fn download(&self, dev_ptr: CUdeviceptr, pitch: usize, pts: i64) -> Result<Frame> {
        let width = self.width as usize;
        let height = self.height as usize;
        if pitch < width {
            return Err(Error::InvalidData.with_context(format!(
                "NVDEC surface pitch {pitch} is smaller than the frame width {width}"
            )));
        }
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);

        let mut y = Buffer::new(width * height);
        self.copy_plane(
            dev_ptr,
            pitch,
            y.data_mut().as_mut_ptr().cast(),
            width,
            width,
            height,
        )?;

        // NV12 stores chroma interleaved: one U/V pair per two luma columns.
        let uv_row = chroma_width * 2;
        let mut uv = vec![0u8; uv_row * chroma_height];
        let uv_offset = dev_ptr.wrapping_add((pitch * height) as CUdeviceptr);
        self.copy_plane(
            uv_offset,
            pitch,
            uv.as_mut_ptr().cast(),
            uv_row,
            uv_row,
            chroma_height,
        )?;

        let mut u = Buffer::new(chroma_width * chroma_height);
        let mut v = Buffer::new(chroma_width * chroma_height);
        {
            let (u_data, v_data) = (u.data_mut(), v.data_mut());
            for row in 0..chroma_height {
                for col in 0..chroma_width {
                    u_data[row * chroma_width + col] = uv[row * uv_row + 2 * col];
                    v_data[row * chroma_width + col] = uv[row * uv_row + 2 * col + 1];
                }
            }
        }

        let mut frame = Frame::new_video(width as u32, height as u32, PixelFormat::Yuv420p);
        frame.pts = pts;
        frame.time_base = self.time_base;
        if let FrameData::Video(video) = &mut frame.data {
            video.planes = vec![
                FramePlane {
                    buffer: y,
                    offset: 0,
                    linesize: width,
                },
                FramePlane {
                    buffer: u,
                    offset: 0,
                    linesize: chroma_width,
                },
                FramePlane {
                    buffer: v,
                    offset: 0,
                    linesize: chroma_width,
                },
            ];
        }
        Ok(frame)
    }

    /// Copies one rectangle from device memory to host memory.
    fn copy_plane(
        &self,
        src: CUdeviceptr,
        src_pitch: usize,
        dst: *mut c_void,
        dst_pitch: usize,
        width: usize,
        height: usize,
    ) -> Result<()> {
        let copy = CUDA_MEMCPY2D {
            srcMemoryType: CUmemorytype::DEVICE,
            srcDevice: src,
            srcPitch: src_pitch,
            dstMemoryType: CUmemorytype::HOST,
            dstHost: dst,
            dstPitch: dst_pitch,
            WidthInBytes: width,
            Height: height,
            ..Default::default()
        };
        // SAFETY: `copy` describes a rectangle inside the mapped surface and a
        // host buffer owned by the caller for the duration of the call.
        let result = unsafe { (self.cuda.cu_memcpy2d)(&copy) };
        if result.is_success() {
            Ok(())
        } else {
            Err(cuda_error("cuMemcpy2D", result))
        }
    }
}

fn cuda_error(operation: &str, code: CUresult) -> Error {
    Error::Other(format!("{operation} failed (CUDA error {})", code.0))
}

/// NVDEC timestamps use a fixed 10 MHz clock (`CUVIDPARSERPARAMS::ulClockRate`
/// default), so timestamps are converted at the API boundary.
const NVDEC_TIMESTAMP_BASE: Rational = Rational::new(1, 10_000_000);

/// Rescales `value` from `src` to `dst` units, rounding to nearest like
/// FFmpeg's `av_rescale_q` (`AV_ROUND_NEAR_INF`).
fn rescale_timestamp(value: i64, src: Rational, dst: Rational) -> i64 {
    if src.num <= 0 || src.den <= 0 || dst.num <= 0 || dst.den <= 0 {
        return value;
    }
    let numerator = value as i128 * src.num as i128 * dst.den as i128;
    let denominator = src.den as i128 * dst.num as i128;
    if denominator == 0 {
        return value;
    }
    let rounded = if numerator >= 0 {
        (numerator + denominator / 2) / denominator
    } else {
        -((-numerator + denominator / 2) / denominator)
    };
    rounded.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

// SAFETY: the parser invokes these callbacks synchronously from
// cuvidParseVideoData with the `pUserData` pointer given at parser creation.
// That pointer is `ParserState`'s heap allocation, which outlives the parser and
// never moves; no other reference to the state exists while the parser runs.
unsafe extern "C" fn sequence_callback(user: *mut c_void, format: *mut CUVIDEOFORMAT) -> c_int {
    if user.is_null() || format.is_null() {
        return 0;
    }
    let state = unsafe { &mut *(user as *mut ParserState) };
    let format = unsafe { &*format };
    match state.on_sequence(format) {
        Ok(surfaces) => surfaces as c_int,
        Err(err) => {
            state.error = Some(err.to_string());
            0
        }
    }
}

// SAFETY: same contract as `sequence_callback`; `pic_params` is owned by the
// parser for the duration of the call.
unsafe extern "C" fn decode_callback(user: *mut c_void, pic_params: *mut CUVIDPICPARAMS) -> c_int {
    if user.is_null() || pic_params.is_null() {
        return 0;
    }
    let state = unsafe { &mut *(user as *mut ParserState) };
    let pic_params = unsafe { &mut *pic_params };
    match state.on_decode(pic_params) {
        Ok(()) => 1,
        Err(err) => {
            state.error = Some(err.to_string());
            0
        }
    }
}

// SAFETY: same contract as `sequence_callback`; `disp_info` is owned by the
// parser for the duration of the call.
unsafe extern "C" fn display_callback(
    user: *mut c_void,
    disp_info: *mut CUVIDPARSERDISPINFO,
) -> c_int {
    if user.is_null() || disp_info.is_null() {
        return 0;
    }
    let state = unsafe { &mut *(user as *mut ParserState) };
    let disp_info = unsafe { &*disp_info };
    match state.on_display(disp_info) {
        Ok(()) => 1,
        Err(err) => {
            state.error = Some(err.to_string());
            0
        }
    }
}

/// One NVDEC H.264 decode session.
pub(crate) struct NvDecSession {
    libraries: &'static NvLibraries,
    ctx: CUcontext,
    push_current: CuCtxPushCurrent,
    pop_current: CuCtxPopCurrent,
    parser: CUvideoparser,
    state: Box<ParserState>,
    /// NAL length field size for AVCC packets (1, 2 or 4).
    length_size: usize,
    /// Extradata converted to Annex B, sent before the first packet.
    extradata: Vec<u8>,
    extradata_sent: bool,
    eos: bool,
}

// SAFETY: NvDecSession is only ever used by one thread at a time (`Decoder`
// requires Send, not Sync). Every driver call pushes the CUDA context onto the
// calling thread first, so the context can migrate between threads safely, and
// the parser state is only reachable through synchronously running callbacks.
unsafe impl Send for NvDecSession {}

impl NvDecSession {
    /// Opens an NVDEC H.264 session for `params`.
    pub(crate) fn new(params: &CodecParameters) -> Result<Self> {
        if params.codec_id != CodecId::H264 {
            return Err(Error::InvalidArgument.with_context("NVDEC M1 only decodes H.264"));
        }

        let libraries = libraries().ok_or_else(|| {
            Error::Other(
                "NVIDIA CUDA driver or NVDEC library is not available; \
                 falling back to software decoding"
                    .into(),
            )
        })?;
        let cuda = &libraries.cuda;
        let (push_current, pop_current) = match (cuda.cu_ctx_push_current, cuda.cu_ctx_pop_current)
        {
            (Some(push), Some(pop)) => (push, pop),
            _ => {
                return Err(Error::Other(
                    "CUDA driver lacks cuCtxPushCurrent_v2/cuCtxPopCurrent_v2".into(),
                ));
            }
        };

        // SAFETY: every call goes through a symbol resolved with its exact
        // signature. The device ordinal is bounded by `cuDeviceGetCount`, all
        // out-params point to initialized local storage, and `ctx` is either
        // stored in the returned session or destroyed before returning.
        unsafe {
            let result = (cuda.cu_init)(0);
            if !result.is_success() {
                return Err(cuda_error("cuInit", result));
            }

            let mut device_count: c_int = 0;
            let result = (cuda.cu_device_get_count)(&mut device_count);
            if !result.is_success() || device_count <= 0 {
                return Err(Error::Other("no CUDA device available for NVDEC".into()));
            }

            let mut device = 0;
            let result = (cuda.cu_device_get)(&mut device, 0);
            if !result.is_success() {
                return Err(cuda_error("cuDeviceGet(0)", result));
            }

            let mut ctx: CUcontext = ptr::null_mut();
            let result = (cuda.cu_ctx_create)(&mut ctx, 0, device);
            if !result.is_success() {
                return Err(cuda_error("cuCtxCreate", result));
            }
            // cuCtxCreate makes the context current; restore the caller's state.
            let mut previous: CUcontext = ptr::null_mut();
            let _ = (pop_current)(&mut previous);

            let (extradata, length_size) = convert_extradata(&params.extradata);
            let mut session = NvDecSession {
                libraries,
                ctx,
                push_current,
                pop_current,
                parser: ptr::null_mut(),
                state: Box::new(ParserState::new(cuda, &libraries.cuvid, params.time_base)),
                length_size,
                extradata,
                extradata_sent: false,
                eos: false,
            };
            // On failure the session is dropped, which destroys the parser,
            // the decoder (if any) and the CUDA context.
            session.create_parser()?;
            Ok(session)
        }
    }

    /// Creates the NVDEC parser.
    fn create_parser(&mut self) -> Result<()> {
        let mut params = CUVIDPARSERPARAMS {
            CodecType: CudaVideoCodec::H264,
            ulMaxNumDecodeSurfaces: 1,
            ulMaxDisplayDelay: MAX_DISPLAY_DELAY,
            flags: CUVIDPARSERPARAMS::FLAG_ANNEXB,
            pUserData: ptr::addr_of_mut!(*self.state).cast(),
            pfnSequenceCallback: Some(sequence_callback),
            pfnDecodePicture: Some(decode_callback),
            pfnDisplayPicture: Some(display_callback),
            ..Default::default()
        };

        // SAFETY: the context was created in `new`; the parser params contain
        // valid callback pointers and a user-data pointer to `self.state`,
        // whose allocation outlives the parser (destroyed in `reset`/`drop`).
        unsafe {
            let result = (self.push_current)(self.ctx);
            if !result.is_success() {
                return Err(cuda_error("cuCtxPushCurrent", result));
            }
            let mut parser: CUvideoparser = ptr::null_mut();
            let result = (self.libraries.cuvid.cuvid_create_video_parser)(&mut parser, &mut params);
            let mut previous: CUcontext = ptr::null_mut();
            let _ = (self.pop_current)(&mut previous);
            if !result.is_success() {
                return Err(cuda_error("cuvidCreateVideoParser", result));
            }
            self.parser = parser;
        }
        Ok(())
    }

    /// Feeds one packet (or end-of-stream) to the NVDEC parser.
    pub(crate) fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        if self.eos {
            return Err(Error::Eof);
        }
        if self.parser.is_null() {
            self.create_parser()?;
        }

        let (payload, timestamp, flags) = match packet {
            Some(packet) => {
                let mut payload = to_annexb(packet.data.data(), self.length_size);
                if !self.extradata_sent && !self.extradata.is_empty() {
                    let mut with_extradata = self.extradata.clone();
                    with_extradata.extend_from_slice(&payload);
                    payload = with_extradata;
                    self.extradata_sent = true;
                }
                let timestamp = if packet.pts == NOPTS_VALUE {
                    0
                } else {
                    rescale_timestamp(packet.pts, self.state.time_base, NVDEC_TIMESTAMP_BASE)
                };
                let flags = if packet.pts == NOPTS_VALUE {
                    0
                } else {
                    CUVIDSOURCEDATAPACKET::FLAG_TIMESTAMP
                };
                (payload, timestamp, flags)
            }
            None => {
                self.eos = true;
                (Vec::new(), 0, CUVIDSOURCEDATAPACKET::FLAG_ENDOFSTREAM)
            }
        };

        let mut data_packet = CUVIDSOURCEDATAPACKET {
            flags: flags as c_ulong,
            payload_size: payload.len() as c_ulong,
            payload: if payload.is_empty() {
                ptr::null()
            } else {
                payload.as_ptr()
            },
            timestamp,
        };

        // SAFETY: the context was created in `new`; `data_packet` points into
        // `payload`, which stays alive for the whole call, and the parser is
        // owned by this session.
        unsafe {
            let result = (self.push_current)(self.ctx);
            if !result.is_success() {
                return Err(cuda_error("cuCtxPushCurrent", result));
            }
            let result =
                (self.libraries.cuvid.cuvid_parse_video_data)(self.parser, &mut data_packet);
            let mut previous: CUcontext = ptr::null_mut();
            let _ = (self.pop_current)(&mut previous);
            if !result.is_success() {
                return Err(cuda_error("cuvidParseVideoData", result));
            }
        }

        // cuvidParseVideoData can succeed while a callback failed internally.
        if let Some(error) = self.state.error.take() {
            return Err(Error::Other(error));
        }
        Ok(())
    }

    /// Returns the next decoded frame, `Again` while more input is needed and
    /// `Eof` once the parser is drained.
    pub(crate) fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.state.frames.pop_front() {
            return Ok(frame);
        }
        if self.eos {
            return Err(Error::Eof);
        }
        Err(Error::Again)
    }

    /// Drops the parser and decoder; the next packet recreates them.
    pub(crate) fn flush(&mut self) {
        self.state.frames.clear();
        self.state.error = None;
        self.extradata_sent = false;
        self.eos = false;
        self.destroy_parser_decoder();
    }

    fn destroy_parser_decoder(&mut self) {
        // SAFETY: the context belongs to this session and the parser/decoder
        // handles are only destroyed once, here, then nulled.
        unsafe {
            let result = (self.push_current)(self.ctx);
            if !result.is_success() {
                debug!("cuCtxPushCurrent failed while destroying NVDEC session");
                return;
            }
            if !self.parser.is_null() {
                let result = (self.libraries.cuvid.cuvid_destroy_video_parser)(self.parser);
                if !result.is_success() {
                    debug!("cuvidDestroyVideoParser failed: {}", result.0);
                }
                self.parser = ptr::null_mut();
            }
            if !self.state.decoder.is_null() {
                let result = (self.libraries.cuvid.cuvid_destroy_decoder)(self.state.decoder);
                if !result.is_success() {
                    debug!("cuvidDestroyDecoder failed: {}", result.0);
                }
                self.state.decoder = ptr::null_mut();
            }
            let mut previous: CUcontext = ptr::null_mut();
            let _ = (self.pop_current)(&mut previous);
        }
    }
}

impl Drop for NvDecSession {
    fn drop(&mut self) {
        self.destroy_parser_decoder();
        // SAFETY: the context was created in `new` and is destroyed exactly once.
        unsafe {
            let _ = (self.libraries.cuda.cu_ctx_destroy)(self.ctx);
        }
    }
}

/// Converts extradata to Annex B and returns it with the NAL length field size.
///
/// Accepts Annex B extradata as-is, and AVCDecoderConfigurationRecord
/// (avcC) extradata by expanding its SPS/PPS entries into start codes.
fn convert_extradata(extradata: &[u8]) -> (Vec<u8>, usize) {
    if extradata.is_empty() {
        return (Vec::new(), 4);
    }
    if has_start_code(extradata) {
        return (extradata.to_vec(), 4);
    }
    // AVCDecoderConfigurationRecord: version 1, then the SPS/PPS tables.
    if extradata[0] != 1 || extradata.len() < 7 {
        return (Vec::new(), 4);
    }
    let length_size = usize::from(extradata[4] & 0x03) + 1;
    let mut out = Vec::with_capacity(extradata.len());
    let mut pos = 5;
    let num_sps = usize::from(extradata[pos] & 0x1F);
    pos += 1;
    for _ in 0..num_sps {
        let Some((nal, next)) = read_length_prefixed(extradata, pos, 2) else {
            return (out, length_size);
        };
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
        pos = next;
    }
    if pos < extradata.len() {
        let num_pps = usize::from(extradata[pos]);
        pos += 1;
        for _ in 0..num_pps {
            let Some((nal, next)) = read_length_prefixed(extradata, pos, 2) else {
                return (out, length_size);
            };
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(nal);
            pos = next;
        }
    }
    (out, length_size)
}

fn has_start_code(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

fn read_length_prefixed(data: &[u8], pos: usize, length_size: usize) -> Option<(&[u8], usize)> {
    let header = data.get(pos..pos + length_size)?;
    let mut length = 0usize;
    for byte in header {
        length = (length << 8) | usize::from(*byte);
    }
    let start = pos + length_size;
    let end = start.checked_add(length)?;
    Some((data.get(start..end)?, end))
}

/// Converts a length-prefixed (AVCC) packet to Annex B; Annex B input is
/// returned unchanged.
fn to_annexb(data: &[u8], length_size: usize) -> Vec<u8> {
    if has_start_code(data) {
        return data.to_vec();
    }
    let mut out = Vec::with_capacity(data.len() + 16);
    let mut pos = 0;
    while pos < data.len() {
        let Some((nal, next)) = read_length_prefixed(data, pos, length_size) else {
            break;
        };
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
        pos = next;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_rescale_round_trips() {
        let stream = Rational::new(1, 25);
        let hz10m = Rational::new(1, 10_000_000);
        // 7 at 1/25 s -> 2,800,000 at 10 MHz and back.
        let ticks = rescale_timestamp(7, stream, hz10m);
        assert_eq!(ticks, 2_800_000);
        assert_eq!(rescale_timestamp(ticks, hz10m, stream), 7);
        // Rounding is to nearest, symmetric around zero: 2/3 rounds to 1.
        assert_eq!(
            rescale_timestamp(1, Rational::new(1, 3), Rational::new(1, 2)),
            1
        );
        assert_eq!(
            rescale_timestamp(-1, Rational::new(1, 3), Rational::new(1, 2)),
            -1
        );
        // Degenerate time bases pass the value through.
        assert_eq!(rescale_timestamp(5, Rational::new(0, 1), stream), 5);
    }

    #[test]
    fn annexb_packets_pass_through() {
        let data = [0, 0, 0, 1, 0x65, 1, 2, 3];
        assert_eq!(to_annexb(&data, 4), data);
        let data = [0, 0, 1, 0x65, 1];
        assert_eq!(to_annexb(&data, 4), data);
    }

    #[test]
    fn avcc_packet_gets_start_codes() {
        let data = [0, 0, 0, 2, 0x65, 0xAA, 0, 0, 0, 1, 0x41];
        assert_eq!(
            to_annexb(&data, 4),
            [0, 0, 0, 1, 0x65, 0xAA, 0, 0, 0, 1, 0x41]
        );
    }

    #[test]
    fn truncated_avcc_packet_stops_at_last_complete_nal() {
        let data = [0, 0, 0, 2, 0x65, 0xAA, 0, 0, 0, 9, 0x41];
        assert_eq!(to_annexb(&data, 4), [0, 0, 0, 1, 0x65, 0xAA]);
    }

    #[test]
    fn avcc_extradata_expands_sps_and_pps() {
        // avcC: version, profile, compat, level, lengthSizeMinusOne=3,
        // one SPS (2 bytes), one PPS (1 byte).
        let extradata = [
            1, 0x42, 0xC0, 0x0A, 0xFF, 0xE1, 0, 2, 0x67, 0x42, 0x01, 0, 1, 0x68,
        ];
        let (annexb, length_size) = convert_extradata(&extradata);
        assert_eq!(length_size, 4);
        assert_eq!(annexb, [0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68]);
    }

    #[test]
    fn annexb_extradata_passes_through() {
        let extradata = [0, 0, 0, 1, 0x67, 0x42, 0, 0, 1, 0x68];
        let (annexb, _) = convert_extradata(&extradata);
        assert_eq!(annexb, extradata);
    }
}
