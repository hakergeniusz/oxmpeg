#![forbid(unsafe_code)]
mod seek;
mod subtitle;

use std::collections::VecDeque;
use std::env;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use seek::{
    EpochVerifier, PauseState, SerialGate, chapter_target, clamp_target, current_chapter,
    seconds_to_timestamp, timestamp_to_seconds,
};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use ringbuf::HeapRb;
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

// Ensure inventory registrations are linked in.
use oxmpeg_ass_oxideav as _;
use oxmpeg_bsf_aac_adtstoasc as _;
use oxmpeg_bsf_h264_mp4toannexb as _;
use oxmpeg_bsf_hevc_mp4toannexb as _;
use oxmpeg_codec_flac_native as _;
use oxmpeg_codec_h264 as _;
use oxmpeg_codec_hevc as _;
use oxmpeg_codec_hevc_cabac as _;
use oxmpeg_codec_hevc_dsp as _;
use oxmpeg_codec_hevc_ps as _;
use oxmpeg_codec_hevc_refs as _;
use oxmpeg_codec_mjpeg as _;
use oxmpeg_codec_mpeg12 as _;
use oxmpeg_codec_mpegvideo as _;
use oxmpeg_codec_pcm as _;
use oxmpeg_codec_vp8 as _;
use oxmpeg_codec_wavpack as _;
use oxmpeg_filter_copy as _;
use oxmpeg_filter_crop as _;
use oxmpeg_filter_format as _;
use oxmpeg_filter_fps as _;
use oxmpeg_filter_graph as _;
use oxmpeg_filter_hflip as _;
use oxmpeg_filter_pad as _;
use oxmpeg_filter_transpose as _;
use oxmpeg_filter_vflip as _;
use oxmpeg_format_avi_demux as _;
use oxmpeg_format_flv_demux as _;
use oxmpeg_format_flv_mux as _;
use oxmpeg_format_h264 as _;
use oxmpeg_format_hevc as _;
use oxmpeg_format_ivf_mux as _;
use oxmpeg_format_matroska_mux as _;
use oxmpeg_format_mjpeg_demux as _;
use oxmpeg_format_mp4 as _;
use oxmpeg_format_mpegps as _;
use oxmpeg_format_mpegts_demux as _;
use oxmpeg_format_mpegts_mux as _;
use oxmpeg_format_ogg as _;
use oxmpeg_format_wav as _;
use oxmpeg_format_webm as _;
use oxmpeg_format_wv as _;
use oxmpeg_h265_oxideav as _;
use oxmpeg_rav1d as _;
use oxmpeg_sub_image_oxideav as _;
use oxmpeg_subtitle_oxideav as _;
use oxmpeg_symphonia as _;

use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{ColorRange, ColorSpace, Frame, FramePlane};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_core::{MediaType, Packet};
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::SeekFlags;
use oxmpeg_resample::{Quality, Resampler};
use subtitle::{BitmapOverlay, CueContent, SubPosition, SubtitleCue, SubtitleStyle};

// ---------------------------------------------------------------------------
// WGSL shader: full-screen triangle + YUV420p → RGB with color space support
// ---------------------------------------------------------------------------
const SHADER: &str = r#"
struct Params {
    color_matrix: u32, // 0 = BT.601, 1 = BT.709
    full_range: u32,   // 0 = MPEG limited [16-235], 1 = JPEG full [0-255]
}

@group(0) @binding(0) var y_tex: texture_2d<f32>;
@group(0) @binding(1) var u_tex: texture_2d<f32>;
@group(0) @binding(2) var v_tex: texture_2d<f32>;
@group(0) @binding(3) var tex_sampler: sampler;
@group(0) @binding(4) var<uniform> params: Params;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

// Full-screen triangle: 3 vertices cover clip space, no vertex buffer needed.
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32(i32(idx & 1u)) * 4.0 - 1.0;
    let y = f32(i32(idx >> 1u)) * 4.0 - 1.0;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    // Map clip space to UV: x [-1,1] → [0,1], y [-1,1] → [1,0] (flip for top-left origin)
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let y_raw = textureSample(y_tex, tex_sampler, in.uv).r;
    let u_raw = textureSample(u_tex, tex_sampler, in.uv).r;
    let v_raw = textureSample(v_tex, tex_sampler, in.uv).r;

    var y: f32;
    var cb: f32;
    var cr: f32;

    if params.full_range == 1u {
        // JPEG / full range: Y in [0,1], Cb/Cr centered at 0.5
        y = y_raw;
        cb = u_raw - 0.5;
        cr = v_raw - 0.5;
    } else {
        // MPEG / limited range: Y in [16,235], Cb/Cr in [16,240] center 128
        y = (y_raw - 0.0627451) * 1.164384;   // (Y - 16/255) * 255/219
        cb = (u_raw - 0.5) * 1.138393;        // (Cb - 128/255) * 255/224
        cr = (v_raw - 0.5) * 1.138393;
    }

    var r: f32;
    var g: f32;
    var b: f32;

    if params.color_matrix == 1u {
        // BT.709 (HD)
        r = y + 1.5748 * cr;
        g = y - 0.1873 * cb - 0.4681 * cr;
        b = y + 1.8556 * cb;
    } else {
        // BT.601 (SD, default)
        r = y + 1.402 * cr;
        g = y - 0.344136 * cb - 0.714136 * cr;
        b = y + 1.772 * cb;
    }

    return vec4<f32>(clamp(r, 0.0, 1.0), clamp(g, 0.0, 1.0), clamp(b, 0.0, 1.0), 1.0);
}
"#;

// ---------------------------------------------------------------------------
// Audio clock — port of ffplay's Clock struct (lines 138-146)
// ---------------------------------------------------------------------------

/// Audio clock using ffplay's pts_drift model.
///
/// The key insight: `pts_drift = pts - wall_time`. Between updates,
/// `get()` interpolates: `pts_drift + current_wall_time`. During pause,
/// it returns the frozen `pts` directly.
///
/// Reference: ffplay.c lines 138-146 (Clock struct), 1428-1438 (get_clock),
/// 1440-1452 (set_clock_at/set_clock).
struct AudioClock {
    /// `pts - wall_time` when last set. Enables interpolation between updates.
    pts_drift: f64,
    /// Wall-clock time (seconds since process start) when last updated.
    last_updated: f64,
    /// The raw PTS value (returned directly when paused).
    pts: f64,
    /// Whether the clock is frozen (paused).
    paused: bool,
}

impl AudioClock {
    fn new() -> Self {
        Self {
            pts_drift: 0.0,
            last_updated: 0.0,
            pts: 0.0,
            paused: false,
        }
    }

    /// Set the clock to `pts` at wall-clock time `time`.
    /// Matches ffplay's `set_clock_at` (line 1440).
    fn set_at(&mut self, pts: f64, time: f64) {
        self.pts = pts;
        self.last_updated = time;
        self.pts_drift = pts - time;
    }

    /// Get the current clock value.
    /// Matches ffplay's `get_clock` (line 1428).
    fn get(&self, now: f64) -> f64 {
        if self.paused {
            self.pts
        } else {
            self.pts_drift + now
        }
    }
}

/// Get wall-clock time in seconds (monotonic, relative to process start).
fn wall_time() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(Instant::now);
    start.elapsed().as_secs_f64()
}

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

/// Decoded video frame with raw YUV plane data for GPU upload.
struct VideoFrame {
    y_data: Vec<u8>,
    u_data: Vec<u8>,
    v_data: Vec<u8>,
    width: u32,
    height: u32,
    pts_sec: f64,
    color_matrix: u32,
    full_range: u32,
    /// Byte position of the packet this frame came from (ffplay's `vp->pos`),
    /// used as the anchor for relative byte seeks.
    pos: i64,
    /// Playback serial this frame was decoded under (see `seek`).
    serial: u64,
}

/// Where a seek should land.
#[derive(Debug, Clone, Copy, PartialEq)]
enum SeekTarget {
    /// Absolute position in seconds (avformat_seek_file).
    Time(f64),
    /// Absolute byte offset in the input (AVSEEK_FLAG_BYTE).
    Byte(u64),
}

/// Subtitle stream selection from the command line (`--sid`, `--no-sub`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubSelect {
    /// Disable subtitle decoding.
    Off,
    /// First subtitle stream, if the input has one.
    Auto,
    /// 0-based ordinal among the input's subtitle streams.
    Index(usize),
}

/// Commands sent from the main thread to the read thread.
enum Command {
    Quit,
    /// Seek to an absolute position (time or byte offset).
    Seek {
        target: SeekTarget,
    },
}

/// Arguments for the read thread (reads packets, dispatches to per-stream decode threads).
struct ReadThreadArgs {
    ctx: InputContext,
    video_idx: Option<usize>,
    audio_idx: Option<usize>,
    subtitle_idx: Option<usize>,
    video_pkt_tx: Option<mpsc::Sender<PacketMsg>>,
    audio_pkt_tx: Option<mpsc::Sender<PacketMsg>>,
    subtitle_pkt_tx: Option<mpsc::Sender<PacketMsg>>,
    event_tx: mpsc::Sender<DecodeEvent>,
    cmd_rx: mpsc::Receiver<Command>,
    /// Shared atomic counters for self-throttle (matching ffplay's
    /// stream_has_enough_packets check, lines 2854/3131-3141).
    video_pkt_count: Arc<AtomicU64>,
    audio_pkt_count: Arc<AtomicU64>,
    /// Playback serial; bumped after every successful seek.
    serial: Arc<AtomicU64>,
}

/// Arguments for the video decode thread.
struct VideoDecodeArgs {
    decoder: Box<dyn oxmpeg_codec::decoder::Decoder>,
    pkt_rx: mpsc::Receiver<PacketMsg>,
    frame_tx: mpsc::SyncSender<VideoFrame>,
    vid_time_base: Rational,
    pkt_count: Arc<AtomicU64>,
    serial: Arc<AtomicU64>,
}

/// Arguments for the audio decode thread.
struct AudioDecodeArgs {
    decoder: Box<dyn oxmpeg_codec::decoder::Decoder>,
    pkt_rx: mpsc::Receiver<PacketMsg>,
    frame_tx: mpsc::SyncSender<AudioData>,
    audio_time_base: Rational,
    src_sample_rate: u32,
    device_sample_rate: u32,
    device_channels: usize,
    pkt_count: Arc<AtomicU64>,
    serial: Arc<AtomicU64>,
}

/// Arguments for the subtitle decode thread.
struct SubtitleDecodeArgs {
    decoder: Box<dyn oxmpeg_codec::decoder::Decoder>,
    pkt_rx: mpsc::Receiver<PacketMsg>,
    cue_tx: mpsc::Sender<SubtitleCue>,
    serial: Arc<AtomicU64>,
}

/// Audio samples with PTS.
struct AudioData {
    samples: Vec<f32>,
    pts_sec: f64,
    /// Playback serial this chunk was decoded under (see `seek`).
    serial: u64,
}

/// Non-blocking events from decode thread.
enum DecodeEvent {
    Eof,
    /// Demuxer seek succeeded; `serial` is the new epoch.
    Seeked {
        serial: u64,
        /// Landing time in seconds, for time-based seeks.
        target: Option<f64>,
        /// Byte offset the demuxer seeked to, for byte-based seeks.
        byte_pos: Option<u64>,
    },
    /// Demuxer seek failed; playback continues on the old serial.
    SeekFailed {
        target: String,
        error: String,
    },
}

/// Messages sent to per-stream decode threads.
enum PacketMsg {
    Packet {
        packet: Packet,
        /// Serial current when the packet was read.
        serial: u64,
    },
}

// ---------------------------------------------------------------------------
// GPU state
// ---------------------------------------------------------------------------

struct GpuState {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    render_format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    sampler: wgpu::Sampler,
    y_tex: wgpu::Texture,
    u_tex: wgpu::Texture,
    v_tex: wgpu::Texture,
    params_buf: wgpu::Buffer,
    tex_width: u32,
    tex_height: u32,
}

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------

struct App {
    // Config (set once before event loop)
    path: String,
    vid_width: u32,
    vid_height: u32,
    has_audio: bool,
    device_sample_rate: u32,
    device_channels: usize,
    init_win_size: (u32, u32),

    // Channels (to/from decode thread)
    video_rx: mpsc::Receiver<VideoFrame>,
    audio_rx: mpsc::Receiver<AudioData>,
    subtitle_rx: mpsc::Receiver<SubtitleCue>,
    event_rx: mpsc::Receiver<DecodeEvent>,
    cmd_tx: mpsc::Sender<Command>,
    /// Serial a consumer should accept; data from older seeks is discarded.
    serial_gate: SerialGate,

    // Audio shared state
    audio_clock: Arc<Mutex<AudioClock>>,
    audio_pts_shared: Arc<AtomicU64>,
    audio_samples_written: Arc<AtomicU64>,
    volume: Arc<AtomicU32>,
    muted: Arc<AtomicBool>,
    rb_prod: <HeapRb<f32> as Split>::Prod,
    audio_stream: Option<cpal::Stream>,

    // GPU (initialized in resumed)
    window: Option<Arc<Window>>,
    gpu: Option<GpuState>,

    // Playback state
    pending_video: VecDeque<VideoFrame>,
    pending_audio: Vec<f32>,
    /// Decoded subtitle cues, sorted by start time.
    cues: Vec<SubtitleCue>,
    /// Presentation overrides from the `--sub-*` options.
    sub_style: SubtitleStyle,
    frame_count: u64,
    eof: bool,
    audio_playing: bool,
    first_audio_pts: Option<f64>,
    /// ffplay's `paused`/`step` display state.
    pause: PauseState,
    pause_start: Option<Instant>,
    current_volume: f32,
    current_muted: bool,
    has_first_frame: bool,
    /// PTS of the last displayed video frame, used as the position for
    /// relative seeks when audio is not the master.
    last_video_pts: f64,
    /// Chapters with titles, in container order.
    chapters: Vec<ChapterInfo>,
    /// Chapter start times in seconds, kept in sync with `chapters`.
    chapter_starts: Vec<f64>,
    /// Chapter currently shown in the status area (avoids redundant title
    /// updates); `None` before the first chapter.
    chapter_shown: Option<usize>,
    /// Set when the input supports byte seeking (ffplay's `seek_by_bytes`).
    byte_seek: Option<ByteSeek>,

    // Frame pacing (ffplay's frame_timer + compute_target_delay pattern)
    frame_timer: Option<Instant>,
    frame_duration: f64, // nominal frame duration in seconds (e.g. 1/24)

    // FPS stats
    fps_last_print: Option<Instant>,
    fps_frame_count: u64,
    fps_dropped: u64,

    // Error propagation from resumed()
    init_error: Option<String>,
}

/// Byte-seek anchor for inputs whose demuxer supports `SeekFlags::BYTE`.
///
/// ffplay keeps `seek_by_bytes` plus the input bitrate and the last frame's
/// packet position; relative seeks are converted from seconds to bytes with
/// that bitrate (180 kB/s fallback). Here the size and duration give the same
/// estimate.
struct ByteSeek {
    /// Size of the input in bytes.
    size: u64,
    /// Input duration in seconds (0 when unknown).
    duration: f64,
    /// Last known byte position (packet position of a queued frame, or the
    /// last byte seek target).
    pos: i64,
}

impl ByteSeek {
    /// Byte offset for a relative seek of `delta` seconds (ffplay's byte
    /// branch of `do_seek`), clamped to the input.
    fn target(&self, delta: f64) -> u64 {
        let bitrate = if self.duration > 0.0 {
            self.size as f64 * 8.0 / self.duration
        } else {
            0.0
        };
        let incr = delta
            * if bitrate > 0.0 {
                bitrate / 8.0
            } else {
                180_000.0
            };
        let base = self.pos.max(0) as f64;
        (base + incr).clamp(0.0, self.size as f64) as u64
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    init_tracing();

    let args: Vec<String> = env::args().collect();

    let mut scale: Option<usize> = None;
    let mut file = None;
    let mut seek_test = false;
    let mut sub_test = false;
    let mut chapter_test = false;
    let mut start_chapter: Option<usize> = None;
    let mut sub_select = SubSelect::Auto;
    let mut sub_style = SubtitleStyle::default();
    let mut seek_cases: Vec<SeekCase> = Vec::new();
    let mut seek_tolerance = 2.0f64;
    let mut av_bound = 0.5f64;
    let mut audio_device: Option<String> = None;
    let mut volume_percent = 100.0f32;
    let mut start_muted = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--scale" => {
                i += 1;
                let s = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--scale requires a positive integer");
                    std::process::exit(1);
                });
                scale = Some(if s == 0 { 1 } else { s });
            }
            "--seek-test" => seek_test = true,
            "--sub-test" => sub_test = true,
            "--chapter-test" => chapter_test = true,
            "--chapter" => {
                i += 1;
                let index = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--chapter requires a chapter index");
                    std::process::exit(1);
                });
                start_chapter = Some(index);
            }
            "--no-sub" => sub_select = SubSelect::Off,
            "--sid" => {
                i += 1;
                let n = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--sid requires a subtitle stream number");
                    std::process::exit(1);
                });
                sub_select = SubSelect::Index(n);
            }
            "--sub-font-scale" => {
                i += 1;
                let v: f32 = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--sub-font-scale requires a number between 0.5 and 3");
                    std::process::exit(1);
                });
                if !v.is_finite() || !(0.5..=3.0).contains(&v) {
                    eprintln!("--sub-font-scale must be between 0.5 and 3 (got {v})");
                    std::process::exit(1);
                }
                sub_style.font_scale = v;
            }
            "--sub-color" => {
                i += 1;
                let value = args.get(i).map(String::as_str).unwrap_or_else(|| {
                    eprintln!("--sub-color requires #RRGGBB");
                    std::process::exit(1);
                });
                sub_style.color = Some(subtitle::parse_hex_color(value).unwrap_or_else(|| {
                    eprintln!("--sub-color requires #RRGGBB (got {value})");
                    std::process::exit(1);
                }));
            }
            "--sub-position" => {
                i += 1;
                let value = args.get(i).map(String::as_str).unwrap_or_else(|| {
                    eprintln!("--sub-position requires bottom, top or a row number");
                    std::process::exit(1);
                });
                sub_style.position = SubPosition::parse(value).unwrap_or_else(|| {
                    eprintln!("--sub-position requires bottom, top or a row number (got {value})");
                    std::process::exit(1);
                });
            }
            "--sub-delay" => {
                i += 1;
                let ms: i64 = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--sub-delay requires a number of milliseconds");
                    std::process::exit(1);
                });
                sub_style.delay = ms as f64 / 1000.0;
            }
            "--seek-at" | "--paused-seek-at" => {
                let paused = args[i] == "--paused-seek-at";
                i += 1;
                let target = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("{} requires a timestamp in seconds", args[i - 1]);
                    std::process::exit(1);
                });
                seek_cases.push(SeekCase {
                    kind: SeekKind::Time(target),
                    paused,
                });
            }
            "--seek-chapter" => {
                i += 1;
                let index = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--seek-chapter requires a chapter index");
                    std::process::exit(1);
                });
                seek_cases.push(SeekCase {
                    kind: SeekKind::Chapter(index),
                    paused: false,
                });
            }
            "--seek-byte" => {
                i += 1;
                let pos = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--seek-byte requires a byte offset");
                    std::process::exit(1);
                });
                seek_cases.push(SeekCase {
                    kind: SeekKind::Byte(pos),
                    paused: false,
                });
            }
            "--seek-tolerance" => {
                i += 1;
                seek_tolerance = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--seek-tolerance requires a number of seconds");
                    std::process::exit(1);
                });
            }
            "--av-bound" => {
                i += 1;
                av_bound = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--av-bound requires a number of seconds");
                    std::process::exit(1);
                });
            }
            "--audio-device" => {
                i += 1;
                audio_device = Some(args.get(i).cloned().unwrap_or_else(|| {
                    eprintln!("--audio-device requires a device name or \"list\"");
                    std::process::exit(1);
                }));
            }
            "--volume" => {
                i += 1;
                let v: f32 = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--volume requires a number between 0 and 100");
                    std::process::exit(1);
                });
                if !(0.0..=100.0).contains(&v) {
                    eprintln!("--volume must be between 0 and 100 (got {v})");
                    std::process::exit(1);
                }
                volume_percent = v;
            }
            "--mute" => start_muted = true,
            s if s.starts_with('-') => {
                eprintln!("Unknown option: {s}");
                std::process::exit(1);
            }
            _ => {
                file = Some(args[i].clone());
            }
        }
        i += 1;
    }

    // `--audio-device list` prints the available output devices and exits;
    // no input file is needed.
    if audio_device.as_deref() == Some("list") {
        if let Err(e) = list_audio_devices() {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let file = file.unwrap_or_else(|| {
        eprintln!(
            "Usage: oxmpeg-play <input-file> [--scale N] [--sid N | --no-sub]\n\
             \x20   [--sub-font-scale 0.5..3] [--sub-color '#RRGGBB']\n\
             \x20   [--sub-position bottom|top|ROW] [--sub-delay MS]\n\
             \x20   [--audio-device NAME | --audio-device list] [--volume 0..100] [--mute]\n\
             \n\
             Scripted seek test (headless, no window or audio device):\n\
             oxmpeg-play <input-file> --seek-test [--seek-at SECONDS]...\n\
             \x20   [--paused-seek-at SECONDS]... [--seek-chapter INDEX]...\n\
             \x20   [--seek-byte OFFSET]... [--seek-tolerance SECONDS]\n\
             \x20   [--av-bound SECONDS]\n\
             \n\
             Subtitle smoke test (headless, no window or audio device):\n\
             oxmpeg-play <input-file> --sub-test [--sid N]\n\
             \n\
             Chapter listing (headless, no window or audio device):\n\
             oxmpeg-play <input-file> --chapter-test [--chapter N]"
        );
        std::process::exit(1);
    });

    tracing::info!(file = %file, seek_test = seek_test, "starting playback");

    let result = if seek_test {
        run_seek_test(&file, &seek_cases, seek_tolerance, av_bound)
    } else if sub_test {
        run_sub_test(&file, sub_select, sub_style)
    } else if chapter_test {
        run_chapter_test(&file, start_chapter)
    } else {
        run(
            &file,
            PlayOptions {
                scale,
                sub: sub_select,
                sub_style,
                audio_device,
                volume_percent,
                start_muted,
                start_chapter,
            },
        )
    };
    if let Err(e) = result {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

/// Install the tracing subscriber, mirroring `oxmpeg-cli`'s `init_tracing`:
/// `RUST_LOG` wins when set and parseable, otherwise the CLI's default
/// level (`warn`) applies. Play has no `-loglevel` flag to map.
fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_target(true)
        .with_writer(std::io::stderr)
        .init();
}

/// Streams and decoders discovered for an input file.
struct StreamSetup {
    video_idx: Option<usize>,
    audio_idx: Option<usize>,
    subtitle_idx: Option<usize>,
    video_decoder: Option<Box<dyn oxmpeg_codec::decoder::Decoder>>,
    audio_decoder: Option<Box<dyn oxmpeg_codec::decoder::Decoder>>,
    subtitle_decoder: Option<Box<dyn oxmpeg_codec::decoder::Decoder>>,
    vid_width: u32,
    vid_height: u32,
    vid_time_base: Rational,
    audio_time_base: Rational,
    src_sample_rate: u32,
    /// File size when the input supports byte seeking, else `None`.
    byte_seek_size: Option<u64>,
}

/// Open an input file and prepare the video/audio/subtitle decoders.
fn open_input(path: &str, sub: SubSelect) -> oxmpeg_core::Result<(InputContext, StreamSetup)> {
    let mut ctx = InputContext::open(path)?;
    // Complete streams whose parameters the container header does not carry
    // (avformat_find_stream_info() in ffplay's read_thread()).
    ctx.find_stream_info()?;
    // ffplay's seek_by_bytes auto-detection: the demuxer must support byte
    // seeking and the source must report a size.
    let byte_seek_size = ctx.byte_seek_size();

    // Find video and audio streams.
    let video_info: Option<(usize, u32, u32, _, _)> = ctx
        .streams
        .iter()
        .find(|s| s.codec_params.media_type == MediaType::Video)
        .map(|s| {
            (
                s.index,
                s.codec_params.width,
                s.codec_params.height,
                s.time_base,
                s.codec_params.clone(),
            )
        });

    let audio_info: Option<(usize, u32, _, _)> = ctx
        .streams
        .iter()
        .find(|s| s.codec_params.media_type == MediaType::Audio)
        .map(|s| {
            (
                s.index,
                s.codec_params.sample_rate,
                s.time_base,
                s.codec_params.clone(),
            )
        });

    // Subtitle streams are optional: the first one is picked by default, or
    // the 0-based ordinal given with --sid among all subtitle streams.
    let subtitle_streams: Vec<_> = ctx
        .streams
        .iter()
        .filter(|s| s.codec_params.media_type == MediaType::Subtitle)
        .collect();
    let subtitle_info = match sub {
        SubSelect::Off => None,
        SubSelect::Auto => subtitle_streams.first().copied(),
        SubSelect::Index(n) => Some(subtitle_streams.get(n).copied().ok_or_else(|| {
            Error::Other(format!(
                "subtitle stream {n} not found (input has {} subtitle streams)",
                subtitle_streams.len()
            ))
        })?),
    }
    .map(|s| (s.index, s.time_base, s.codec_params.clone()));

    if video_info.is_none() && audio_info.is_none() {
        return Err(Error::StreamNotFound);
    }

    let video_decoder = video_info
        .as_ref()
        .map(|v| DecoderBuilder::new(v.4.clone()).open())
        .transpose()?;
    let audio_decoder = audio_info
        .as_ref()
        .map(|a| DecoderBuilder::new(a.3.clone()).open())
        .transpose()?;

    // A subtitle codec the player cannot decode is a warning, not a fatal
    // error: playback still works without subtitles.
    let (subtitle_idx, subtitle_decoder) = match subtitle_info {
        Some((idx, time_base, mut params)) => {
            params.time_base = time_base;
            match DecoderBuilder::new(params).open() {
                Ok(decoder) => (Some(idx), Some(decoder)),
                Err(e) => {
                    eprintln!("Warning: subtitle decoder unavailable: {e}");
                    (None, None)
                }
            }
        }
        None => (None, None),
    };

    let setup = StreamSetup {
        video_idx: video_info.as_ref().map(|v| v.0),
        audio_idx: audio_info.as_ref().map(|a| a.0),
        subtitle_idx,
        video_decoder,
        audio_decoder,
        subtitle_decoder,
        vid_width: video_info.as_ref().map(|v| v.1).unwrap_or(640),
        vid_height: video_info.as_ref().map(|v| v.2).unwrap_or(480),
        vid_time_base: video_info
            .as_ref()
            .map(|v| v.3)
            .unwrap_or(Rational::new(1, 25)),
        audio_time_base: audio_info
            .as_ref()
            .map(|a| a.2)
            .unwrap_or(Rational::new(1, 1)),
        src_sample_rate: audio_info.as_ref().map(|a| a.1).unwrap_or(0),
        byte_seek_size,
    };
    Ok((ctx, setup))
}

/// One chapter as the player shows it: its start time and optional title.
#[derive(Debug, Clone, PartialEq)]
struct ChapterInfo {
    /// Start time in seconds.
    start: f64,
    /// Chapter title from the container metadata, when present.
    title: Option<String>,
}

impl ChapterInfo {
    /// Title for display, falling back to the start time for untitled
    /// chapters (ffplay prints nothing there; a player status line needs
    /// something).
    fn label(&self) -> String {
        self.title
            .clone()
            .unwrap_or_else(|| format!("{:.3}s", self.start))
    }
}

/// Chapters in container order with their titles (ffplay's chapters[]).
fn chapter_infos(ctx: &InputContext) -> Vec<ChapterInfo> {
    ctx.chapters
        .iter()
        .map(|ch| ChapterInfo {
            start: timestamp_to_seconds(ch.start, ch.time_base),
            title: ch.title().map(str::to_owned),
        })
        .collect()
}

/// Start times in seconds, the shape the seek helpers in `seek.rs` use.
fn chapter_start_times(chapters: &[ChapterInfo]) -> Vec<f64> {
    chapters.iter().map(|ch| ch.start).collect()
}

/// Playback options collected from the command line and handed to [`run`].
struct PlayOptions {
    scale: Option<usize>,
    sub: SubSelect,
    sub_style: SubtitleStyle,
    audio_device: Option<String>,
    volume_percent: f32,
    start_muted: bool,
    start_chapter: Option<usize>,
}

fn run(path: &str, opts: PlayOptions) -> oxmpeg_core::Result<()> {
    let PlayOptions {
        scale: initial_scale,
        sub,
        sub_style,
        audio_device,
        volume_percent,
        start_muted,
        start_chapter,
    } = opts;
    let (ctx, setup) = open_input(path, sub)?;
    let has_audio = setup.audio_idx.is_some();
    let vid_width = setup.vid_width;
    let vid_height = setup.vid_height;

    // Playback serial shared by the read thread (bumps it after a seek),
    // the decode threads, the cpal callback and the display thread.
    let serial = Arc::new(AtomicU64::new(0));

    // Audio output via cpal.
    let audio_clock = Arc::new(Mutex::new(AudioClock::new()));
    // Linear gain, 1.0 = 100%; --volume is a percentage of that.
    let initial_gain = volume_percent_to_gain(volume_percent);
    let volume = Arc::new(AtomicU32::new(f32::to_bits(initial_gain)));
    let muted = Arc::new(AtomicBool::new(start_muted));
    let cpal_device = if has_audio {
        let host = cpal::default_host();
        Some(select_output_device(&host, audio_device.as_deref())?)
    } else {
        None
    };

    let (device_sample_rate, device_channels) = if has_audio {
        let config = cpal_device
            .as_ref()
            .unwrap()
            .default_output_config()
            .map_err(|e| Error::Other(format!("audio config: {e}")))?;
        let sr = config.sample_rate();
        let ch = config.channels() as usize;
        (sr, ch)
    } else {
        (48000u32, 2usize)
    };

    // Ring buffer: 2 seconds of audio at device rate, or minimal if no audio.
    let rb_capacity = if has_audio {
        device_sample_rate as usize * device_channels * 2
    } else {
        1
    };
    let rb = HeapRb::<f32>::new(rb_capacity);
    let (rb_prod, rb_cons) = rb.split();

    // Shared audio PTS: audio decode thread writes the PTS of the latest chunk
    // pushed to the ring buffer; cpal callback reads it to update the clock.
    // This tracks the PTS of audio "near the head" of the ring buffer.
    let audio_pts_shared = Arc::new(AtomicU64::new(f64::to_bits(0.0)));
    // Cumulative sample counter for precise PTS interpolation within the ring buffer.
    let audio_samples_written = Arc::new(AtomicU64::new(0));
    let audio_samples_read = Arc::new(AtomicU64::new(0));

    // Build cpal output stream with volume support.
    let audio_stream = if has_audio {
        let stream_config = cpal::StreamConfig {
            channels: device_channels as u16,
            sample_rate: device_sample_rate,
            buffer_size: cpal::BufferSize::Default,
        };

        let clock = audio_clock.clone();
        let vol = volume.clone();
        let mute = muted.clone();
        let pts_shared = audio_pts_shared.clone();
        let samples_written = audio_samples_written.clone();
        let samples_read = audio_samples_read.clone();
        let serial = Arc::clone(&serial);
        let cb_rate = device_sample_rate as f64;
        let cb_ch = device_channels as f64;
        let mut audio_consumer = rb_cons;
        let mut cb_serial = 0u64;

        let stream = cpal_device
            .as_ref()
            .unwrap()
            .build_output_stream(
                &stream_config,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    // ffplay flushes the audio queue when the serial changes;
                    // here the ring buffer is the queue, so discard everything
                    // queued from the previous epoch and stay silent until the
                    // first chunk of the new epoch arrives.
                    let current = serial.load(Ordering::Acquire);
                    if current != cb_serial {
                        cb_serial = current;
                        let mut scratch = [0f32; 1024];
                        loop {
                            let n = audio_consumer.pop_slice(&mut scratch);
                            if n == 0 {
                                break;
                            }
                            samples_read.fetch_add(n as u64, Ordering::Relaxed);
                        }
                        data.fill(0.0);
                        return;
                    }
                    let gain = f32::from_bits(vol.load(Ordering::Relaxed));
                    let is_muted = mute.load(Ordering::Relaxed);
                    let filled = audio_consumer.pop_slice(data);
                    apply_gain(&mut data[..filled], gain, is_muted);
                    for sample in &mut data[filled..] {
                        *sample = 0.0;
                    }

                    // Update audio clock (matching ffplay sdl_audio_callback line 2570).
                    // Compute the PTS of the audio currently being played:
                    // base_pts + (samples_read - samples_at_base_pts) / (rate * ch)
                    let total_read =
                        samples_read.fetch_add(filled as u64, Ordering::Relaxed) + filled as u64;
                    let total_written = samples_written.load(Ordering::Relaxed);
                    let base_pts = f64::from_bits(pts_shared.load(Ordering::Relaxed));
                    // Samples still in the ring buffer (not yet played).
                    let buffered = total_written.saturating_sub(total_read);
                    // The PTS of what's actually playing = base_pts minus
                    // the duration of buffered samples.
                    let playing_pts = base_pts - buffered as f64 / (cb_rate * cb_ch);
                    let now = wall_time();
                    if let Ok(mut clk) = clock.try_lock() {
                        clk.set_at(playing_pts, now);
                    }
                },
                |err| eprintln!("Audio error: {err}"),
                None,
            )
            .map_err(|e| Error::Other(format!("audio stream: {e}")))?;

        Some(stream)
    } else {
        drop(rb_cons);
        None
    };

    // Window size — auto-scale so small videos aren't tiny, HD stays 1:1.
    let scale = initial_scale.unwrap_or_else(|| {
        let target: usize = 1280;
        let dim = vid_width.max(vid_height) as usize;
        target.checked_div(dim).unwrap_or(1).max(1)
    });
    let init_win_w = (vid_width as usize * scale) as u32;
    let init_win_h = (vid_height as usize * scale) as u32;

    // Chapter list and byte-seek anchor are read from the input before the
    // read thread takes ownership of the context.
    let chapters = chapter_infos(&ctx);
    let chapter_starts = chapter_start_times(&chapters);
    // `--chapter N` starts playback at that chapter's start time.
    let start_target = match start_chapter {
        Some(index) => Some(
            chapters
                .get(index)
                .ok_or_else(|| {
                    Error::Other(format!(
                        "chapter {index} not found (input has {} chapters)",
                        chapters.len()
                    ))
                })?
                .start,
        ),
        None => None,
    };
    let byte_seek = setup.byte_seek_size.map(|size| ByteSeek {
        size,
        duration: if ctx.duration > 0 {
            ctx.duration as f64 / 1_000_000.0
        } else {
            0.0
        },
        pos: 0,
    });

    // --- Thread architecture (matches ffplay) ---
    let pipeline = spawn_pipeline(
        ctx,
        setup,
        device_sample_rate,
        device_channels,
        Arc::clone(&serial),
    );

    // Create event loop and application.
    let event_loop = EventLoop::new().map_err(|e| Error::Other(format!("event loop: {e}")))?;

    let mut app = App {
        path: path.to_string(),
        vid_width,
        vid_height,
        has_audio,
        device_sample_rate,
        device_channels,
        init_win_size: (init_win_w, init_win_h),
        video_rx: pipeline.video_rx,
        audio_rx: pipeline.audio_rx,
        subtitle_rx: pipeline.subtitle_rx,
        event_rx: pipeline.event_rx,
        cmd_tx: pipeline.cmd_tx,
        serial_gate: SerialGate::new(Arc::clone(&pipeline.serial)),
        audio_clock,
        audio_pts_shared,
        audio_samples_written,
        volume,
        muted,
        rb_prod,
        audio_stream,
        window: None,
        gpu: None,
        pending_video: VecDeque::new(),
        pending_audio: Vec::new(),
        cues: Vec::new(),
        sub_style,
        frame_count: 0,
        eof: false,
        audio_playing: false,
        first_audio_pts: None,
        pause: PauseState::default(),
        pause_start: None,
        current_volume: initial_gain,
        current_muted: start_muted,
        has_first_frame: false,
        last_video_pts: 0.0,
        chapters,
        chapter_starts,
        // A `--chapter N` start is shown as soon as its seek completes; do not
        // flash chapter 0 while the initial seek is in flight.
        chapter_shown: start_chapter,
        byte_seek,
        frame_timer: None,
        frame_duration: 1.0 / 24.0, // default; updated from actual PTS gaps
        fps_last_print: None,
        fps_frame_count: 0,
        fps_dropped: 0,
        init_error: None,
    };

    // Start at the chapter requested with `--chapter N`: the read thread is
    // already running from position 0, so this is an ordinary seek (serial
    // bump discards everything read before it).
    if let Some(target) = start_target {
        eprintln!("chapter: start at {target:.3}s");
        let _ = app.cmd_tx.send(Command::Seek {
            target: SeekTarget::Time(target),
        });
    }

    event_loop
        .run_app(&mut app)
        .map_err(|e| Error::Other(format!("event loop: {e}")))?;

    if let Some(err) = app.init_error {
        return Err(Error::Other(err));
    }

    eprintln!("Played {} video frames", app.frame_count);
    Ok(())
}

/// Handles for the demux/decode threads of one playback session.
struct Pipeline {
    video_rx: mpsc::Receiver<VideoFrame>,
    audio_rx: mpsc::Receiver<AudioData>,
    subtitle_rx: mpsc::Receiver<SubtitleCue>,
    event_rx: mpsc::Receiver<DecodeEvent>,
    cmd_tx: mpsc::Sender<Command>,
    serial: Arc<AtomicU64>,
}

/// Spawn the read thread and the per-stream decode threads.
///
/// Matches ffplay's thread split: the read thread reads packets and dispatches
/// them to per-stream packet channels; video and audio decode in their own
/// threads so neither can stall the other. Backpressure comes from the bounded
/// frame channels, never from the packet channels.
fn spawn_pipeline(
    ctx: InputContext,
    setup: StreamSetup,
    device_sample_rate: u32,
    device_channels: usize,
    serial: Arc<AtomicU64>,
) -> Pipeline {
    let StreamSetup {
        video_idx,
        audio_idx,
        subtitle_idx,
        video_decoder,
        audio_decoder,
        subtitle_decoder,
        vid_time_base,
        audio_time_base,
        src_sample_rate,
        ..
    } = setup;

    // Output channels (decode threads → display thread).
    let (video_tx, video_rx) = mpsc::sync_channel::<VideoFrame>(8);
    let (audio_tx, audio_rx) = mpsc::sync_channel::<AudioData>(16);
    let (subtitle_tx, subtitle_rx) = mpsc::channel::<SubtitleCue>();
    let (event_tx, event_rx) = mpsc::channel::<DecodeEvent>();
    let (cmd_tx, cmd_rx) = mpsc::channel::<Command>();

    // Per-stream packet channels (read thread → decode threads).
    // Unbounded channels matching ffplay's auto-growing PacketQueue.
    // The read thread self-throttles (sleep 10ms) when queues have enough
    // packets, matching ffplay lines 3131-3141. Backpressure comes from
    // the bounded frame channels (sync_channel(8) for video), not here.
    let (video_pkt_tx, video_pkt_rx) = if video_decoder.is_some() {
        let (tx, rx) = mpsc::channel::<PacketMsg>();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let (audio_pkt_tx, audio_pkt_rx) = if audio_decoder.is_some() {
        let (tx, rx) = mpsc::channel::<PacketMsg>();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let (subtitle_pkt_tx, subtitle_pkt_rx) = if subtitle_decoder.is_some() {
        let (tx, rx) = mpsc::channel::<PacketMsg>();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };

    // Shared atomic counters for read thread self-throttle.
    let video_pkt_count = Arc::new(AtomicU64::new(0));
    let audio_pkt_count = Arc::new(AtomicU64::new(0));

    // Spawn video decode thread.
    if let (Some(dec), Some(pkt_rx)) = (video_decoder, video_pkt_rx) {
        let cnt = Arc::clone(&video_pkt_count);
        let serial = Arc::clone(&serial);
        thread::spawn(move || {
            video_decode_thread(VideoDecodeArgs {
                decoder: dec,
                pkt_rx,
                frame_tx: video_tx,
                vid_time_base,
                pkt_count: cnt,
                serial,
            });
        });
    }

    // Spawn audio decode thread.
    if let (Some(dec), Some(pkt_rx)) = (audio_decoder, audio_pkt_rx) {
        let cnt = Arc::clone(&audio_pkt_count);
        let serial = Arc::clone(&serial);
        thread::spawn(move || {
            audio_decode_thread(AudioDecodeArgs {
                decoder: dec,
                pkt_rx,
                frame_tx: audio_tx,
                audio_time_base,
                src_sample_rate,
                device_sample_rate,
                device_channels,
                pkt_count: cnt,
                serial,
            });
        });
    }

    // Spawn subtitle decode thread.
    if let (Some(dec), Some(pkt_rx)) = (subtitle_decoder, subtitle_pkt_rx) {
        let serial = Arc::clone(&serial);
        thread::spawn(move || {
            subtitle_decode_thread(SubtitleDecodeArgs {
                decoder: dec,
                pkt_rx,
                cue_tx: subtitle_tx,
                serial,
            });
        });
    } else {
        drop(subtitle_tx);
    }

    // Spawn read thread.
    let read_serial = Arc::clone(&serial);
    let _read_handle = thread::spawn(move || {
        read_thread_fn(ReadThreadArgs {
            ctx,
            video_idx,
            audio_idx,
            subtitle_idx,
            video_pkt_tx,
            audio_pkt_tx,
            subtitle_pkt_tx,
            event_tx,
            cmd_rx,
            video_pkt_count,
            audio_pkt_count,
            serial: read_serial,
        });
    });

    Pipeline {
        video_rx,
        audio_rx,
        subtitle_rx,
        event_rx,
        cmd_tx,
        serial,
    }
}

// ---------------------------------------------------------------------------
// Scripted seek test (headless: no window, no audio device)
// ---------------------------------------------------------------------------

/// Frames to collect in each epoch before requesting the next seek.
const SEEK_TEST_FRAMES_PER_EPOCH: usize = 30;
/// Upper bound for the whole scripted run.
const SEEK_TEST_TIMEOUT: Duration = Duration::from_secs(120);

/// Check one epoch's measurements against the seek-test contract.
///
/// `target` is the expected landing time; byte seeks have none (a byte offset
/// does not map to a timestamp), so they only check that frames arrived and
/// timestamps stayed monotonic.
fn check_epoch(
    target: Option<f64>,
    stats: &seek::EpochStats,
    tolerance: f64,
    av_bound: f64,
    has_audio: bool,
) -> oxmpeg_core::Result<()> {
    let label = target.map_or_else(
        || "byte seek".to_string(),
        |target| format!("seek to {target:.3}s"),
    );
    let first = stats
        .first_pts
        .ok_or_else(|| Error::Other(format!("no video frames delivered after {label}")))?;
    if let Some(target) = target
        && (first < target - tolerance || first > target + tolerance)
    {
        return Err(Error::Other(format!(
            "seek to {target:.3}s landed at {first:.3}s (tolerance {tolerance:.3}s)"
        )));
    }
    if stats.out_of_order > 0 {
        return Err(Error::Other(format!(
            "{} non-monotonic frame timestamp(s) after {label}",
            stats.out_of_order
        )));
    }
    if has_audio && stats.max_av_delta > av_bound {
        return Err(Error::Other(format!(
            "A/V PTS delta {:.3}s exceeds bound {av_bound:.3}s after {label}",
            stats.max_av_delta
        )));
    }
    if has_audio
        && let Some(target) = target
        && let Some(audio) = stats.first_audio_pts
        && (audio - target).abs() > tolerance
    {
        return Err(Error::Other(format!(
            "audio after seek to {target:.3}s started at {audio:.3}s (tolerance {tolerance:.3}s)"
        )));
    }
    Ok(())
}

/// One scripted seek for the headless harness.
#[derive(Debug, Clone, Copy)]
struct SeekCase {
    kind: SeekKind,
    /// The seek is requested while playback is paused: the harness then
    /// expects exactly one displayed frame and a return to the paused state
    /// (ffplay's step_to_next_frame semantics).
    paused: bool,
}

#[derive(Debug, Clone, Copy)]
enum SeekKind {
    /// Absolute time in seconds.
    Time(f64),
    /// Chapter index; the chapter start is the target.
    Chapter(usize),
    /// Absolute byte offset (byte-seek-capable demuxers only).
    Byte(u64),
}

/// Run the player pipeline headlessly with a scripted seek sequence.
///
/// Reuses the exact read/decode threads (and serial filtering) of normal
/// playback, but consumes frames directly instead of uploading them to the
/// GPU or pushing them to an audio device. Each case starts a new epoch:
/// the first frame of the epoch must land near the target, timestamps must
/// stay monotonic, and the audio/video PTS delta must stay bounded. A case
/// marked `paused` also checks the ffplay step semantics: exactly one frame
/// is displayed and playback returns to the paused state.
fn run_seek_test(
    path: &str,
    cases: &[SeekCase],
    tolerance: f64,
    av_bound: f64,
) -> oxmpeg_core::Result<()> {
    let (ctx, setup) = open_input(path, SubSelect::Off)?;
    let has_audio = setup.audio_idx.is_some();
    let chapters = chapter_start_times(&chapter_infos(&ctx));
    if chapters.len() > 1 {
        eprintln!(
            "seek-test: chapters=[{}]",
            chapters
                .iter()
                .map(|c| format!("{c:.3}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    // Resolve every case before spawning threads so a bad script fails fast.
    // `Some(time)` is the expected landing time; byte seeks have none.
    let mut resolved: Vec<(SeekCase, Option<f64>)> = Vec::with_capacity(cases.len());
    for case in cases {
        let target = match case.kind {
            SeekKind::Time(t) => Some(t),
            SeekKind::Chapter(index) => Some(*chapters.get(index).ok_or_else(|| {
                Error::Other(format!(
                    "chapter {index} not found (input has {} chapters)",
                    chapters.len()
                ))
            })?),
            SeekKind::Byte(pos) => {
                let size = setup
                    .byte_seek_size
                    .ok_or_else(|| Error::Other("input does not support byte seeking".into()))?;
                if pos >= size {
                    return Err(Error::Other(format!(
                        "byte offset {pos} is past the input size {size}"
                    )));
                }
                None
            }
        };
        resolved.push((*case, target));
    }

    let sample_rate = if setup.src_sample_rate > 0 {
        setup.src_sample_rate
    } else {
        48000
    };
    let serial = Arc::new(AtomicU64::new(0));
    let pipeline = spawn_pipeline(ctx, setup, sample_rate, 2, serial);

    let mut current_serial = pipeline.serial.load(Ordering::Acquire);
    let mut verifier = EpochVerifier::new(current_serial);
    // Current epoch (the one started by the previous seek completion).
    let mut epoch_label = "start".to_string();
    let mut epoch_target: Option<f64> = Some(0.0);
    let mut epoch_paused = false;
    let mut epoch_start = Instant::now();
    let mut last_video_pts = 0.0f64;
    let mut held_audio: VecDeque<AudioData> = VecDeque::new();
    let mut frames_in_epoch = 0usize;
    let mut frames_to_collect = SEEK_TEST_FRAMES_PER_EPOCH;
    let mut next_case = 0usize;
    // Case that was sent and whose Seeked event is still outstanding.
    let mut pending: Option<(SeekCase, Option<f64>, String)> = None;
    let mut seek_pending = false;
    let mut next_seek_now = false;
    let mut done = false;
    let mut eof_seen = false;
    let mut last_progress = Instant::now();
    let deadline = Instant::now() + SEEK_TEST_TIMEOUT;
    let mut reports: Vec<(String, Option<f64>, seek::EpochStats)> = Vec::new();
    // Display-side pause/step state, the same state machine as the player.
    let mut pause = PauseState::default();
    // Audio may run this far ahead of the displayed video before it is held
    // back; the player's ring buffer plays the same role.
    let audio_lookahead = av_bound * 0.5;

    while !done {
        if Instant::now() > deadline {
            return Err(Error::Other("seek test timed out".into()));
        }

        // Seek completions first, like the player's poll_data.
        while let Ok(evt) = pipeline.event_rx.try_recv() {
            match evt {
                DecodeEvent::Seeked {
                    serial,
                    target,
                    byte_pos: _,
                } => {
                    let stats =
                        std::mem::replace(&mut verifier, EpochVerifier::new(serial)).finish();
                    check_epoch(
                        epoch_target,
                        &stats,
                        tolerance,
                        av_bound,
                        has_audio && !epoch_paused,
                    )?;
                    if epoch_paused && stats.frames != 1 {
                        return Err(Error::Other(format!(
                            "paused seek displayed {} frames, expected exactly 1",
                            stats.frames
                        )));
                    }
                    reports.push((epoch_label.clone(), epoch_target, stats));

                    let (case, case_target, label) = pending.take().ok_or_else(|| {
                        Error::Other("seek completed without a pending case".into())
                    })?;
                    current_serial = serial;
                    eof_seen = false;
                    epoch_label = label;
                    epoch_target = target;
                    epoch_paused = case.paused;
                    epoch_start = Instant::now();
                    frames_to_collect = if epoch_paused {
                        1
                    } else {
                        SEEK_TEST_FRAMES_PER_EPOCH
                    };
                    if let Some(target) = case_target {
                        last_video_pts = target;
                    }
                    held_audio.clear();
                    frames_in_epoch = 0;
                    seek_pending = false;
                    last_progress = Instant::now();
                    // ffplay: a seek while paused steps exactly one frame.
                    pause.on_seeked();
                }
                DecodeEvent::SeekFailed { target, error } => {
                    return Err(Error::Other(format!("seek to {target} failed: {error}")));
                }
                DecodeEvent::Eof => {
                    // The read thread can signal EOF before the decode threads
                    // have delivered the first frame of the epoch. Latch it so
                    // the epoch still ends once frames arrive; an EOF while a
                    // seek is in flight belongs to the previous epoch.
                    if !seek_pending {
                        eof_seen = true;
                    }
                }
            }
        }

        // A pending seek or a live stream always makes progress; give up on
        // an epoch that has stalled instead of waiting for the global timeout.
        // Never report PASS with scripted cases left unexecuted.
        if !seek_pending && last_progress.elapsed() > Duration::from_secs(10) {
            return Err(Error::Other(format!(
                "seek test stalled after {} of {} cases ({} epochs reported)",
                next_case,
                resolved.len(),
                reports.len()
            )));
        }

        // Consume one video frame (or notice the decode side went away),
        // paced to real time so the audio decoder can keep up like it does
        // during playback. Frames from before a seek are not paced, and a
        // paused display consumes nothing until the seek completion steps it.
        // Once a seek is in flight the epoch is closed: anything still queued
        // belongs to the old serial and is discarded after the Seeked event.
        if pause.is_paused() || seek_pending {
            thread::sleep(Duration::from_millis(10));
        } else {
            match pipeline.video_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(frame) => {
                    if frame.serial == current_serial {
                        if let Some(target) = epoch_target {
                            loop {
                                let due = target + epoch_start.elapsed().as_secs_f64();
                                if frame.pts_sec <= due {
                                    break;
                                }
                                thread::sleep(Duration::from_secs_f64(
                                    (frame.pts_sec - due).min(0.02),
                                ));
                            }
                        }
                        last_video_pts = frame.pts_sec;
                        if verifier.on_video(frame.serial, frame.pts_sec) {
                            frames_in_epoch += 1;
                            last_progress = Instant::now();
                            // The stepped frame re-pauses playback.
                            if pause.is_stepping() {
                                pause.on_frame_displayed();
                            }
                        }
                    } else {
                        verifier.on_video(frame.serial, frame.pts_sec);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(Error::Other(format!(
                        "video decoder disconnected after {} of {} cases",
                        next_case,
                        resolved.len()
                    )));
                }
            }
        }

        // Queue audio (bounded, like the ring buffer), then release only what
        // the lookahead allows so the A/V PTS delta stays meaningful.
        while held_audio.len() < 32 {
            match pipeline.audio_rx.try_recv() {
                Ok(audio) => held_audio.push_back(audio),
                Err(_) => break,
            }
        }
        while let Some(front) = held_audio.front() {
            if front.serial != current_serial {
                held_audio.pop_front();
                continue;
            }
            if front.pts_sec > last_video_pts + audio_lookahead {
                break;
            }
            let audio = held_audio.pop_front().unwrap();
            verifier.on_audio(audio.serial, audio.pts_sec);
        }

        // Request the next seek once the current epoch has enough frames,
        // or once EOF cut the epoch short.
        if !seek_pending
            && (frames_in_epoch >= frames_to_collect || (eof_seen && frames_in_epoch > 0))
        {
            next_seek_now = true;
        }
        if next_seek_now {
            next_seek_now = false;
            if next_case < resolved.len() {
                let (case, target) = resolved[next_case];
                next_case += 1;
                // The pause state the seek is requested from: a paused case
                // is requested while paused, a running case after resuming.
                if case.paused != pause.is_paused() {
                    pause.toggle();
                }
                seek_pending = true;
                eof_seen = false;
                frames_in_epoch = 0;
                let label = match case.kind {
                    SeekKind::Time(t) if case.paused => format!("paused@{t:.3}"),
                    SeekKind::Time(t) => format!("time@{t:.3}"),
                    SeekKind::Chapter(i) => format!("chapter[{i}]"),
                    SeekKind::Byte(pos) => format!("byte@{pos}"),
                };
                pending = Some((case, target, label));
                let command = match case.kind {
                    SeekKind::Byte(pos) => SeekTarget::Byte(pos),
                    _ => SeekTarget::Time(target.unwrap_or(0.0)),
                };
                let _ = pipeline.cmd_tx.send(Command::Seek { target: command });
            } else {
                done = true;
            }
        }
    }

    if next_case != resolved.len() || seek_pending {
        return Err(Error::Other(format!(
            "seek test ended with {} of {} cases completed",
            next_case,
            resolved.len()
        )));
    }

    let stats = verifier.finish();
    check_epoch(
        epoch_target,
        &stats,
        tolerance,
        av_bound,
        has_audio && !epoch_paused,
    )?;
    if epoch_paused && stats.frames != 1 {
        return Err(Error::Other(format!(
            "paused seek displayed {} frames, expected exactly 1",
            stats.frames
        )));
    }
    reports.push((epoch_label, epoch_target, stats));

    for (label, target, stats) in &reports {
        let first = stats.first_pts.unwrap_or(f64::NAN);
        let landing = target.map_or_else(
            || "  n/a ".to_string(),
            |target| format!("{:+6.3}s", first - target),
        );
        eprintln!(
            "seek-test: case={label} target={} first_pts={first:7.3}s landing={landing} frames={} stale={} out_of_order={} max_av_delta={:.3}s audio=[{:?}..{:?}]",
            target.map_or_else(|| "  byte ".to_string(), |t| format!("{t:7.3}s")),
            stats.frames,
            stats.stale_frames,
            stats.out_of_order,
            stats.max_av_delta,
            stats.first_audio_pts,
            stats.last_audio_pts
        );
    }
    eprintln!("seek-test: PASS ({} epochs)", reports.len());
    Ok(())
}

/// Headless chapter listing: print every chapter with its start time and
/// title, and resolve `--chapter N` to the seek target the player would use.
/// No window, no audio device, no decoding.
fn run_chapter_test(path: &str, start_chapter: Option<usize>) -> oxmpeg_core::Result<()> {
    let ctx = InputContext::open(path)?;
    let chapters = chapter_infos(&ctx);
    eprintln!("chapter-test: count={}", chapters.len());
    for (index, chapter) in chapters.iter().enumerate() {
        eprintln!(
            "chapter-test: [{index}] start={:.3} title={}",
            chapter.start,
            chapter.title.as_deref().unwrap_or("(untitled)")
        );
    }
    if let Some(index) = start_chapter {
        let chapter = chapters.get(index).ok_or_else(|| {
            Error::Other(format!(
                "chapter {index} not found (input has {} chapters)",
                chapters.len()
            ))
        })?;
        eprintln!(
            "chapter-test: chapter[{index}] target={:.3} title={}",
            chapter.start,
            chapter.title.as_deref().unwrap_or("(untitled)")
        );
    }
    Ok(())
}

/// Headless smoke test of the subtitle path: runs the real read/decode
/// threads, draws cues onto decoded frames inside their PTS window, and
/// reports what came through. No window and no audio device.
fn run_sub_test(path: &str, sub: SubSelect, style: SubtitleStyle) -> oxmpeg_core::Result<()> {
    let (ctx, setup) = open_input(path, sub)?;
    if setup.subtitle_idx.is_none() {
        return Err(Error::Other(
            "sub-test: input has no decodable subtitle stream".into(),
        ));
    }
    let sample_rate = if setup.src_sample_rate > 0 {
        setup.src_sample_rate
    } else {
        48000
    };
    let serial = Arc::new(AtomicU64::new(0));
    let pipeline = spawn_pipeline(ctx, setup, sample_rate, 2, serial);

    let deadline = Instant::now() + Duration::from_secs(60);
    let mut cues: Vec<SubtitleCue> = Vec::new();
    let mut bitmap_cues = 0usize;
    let mut frames = 0usize;
    let mut frames_with_cues = 0usize;
    let mut eof = false;
    let mut last_data = Instant::now();

    loop {
        if Instant::now() > deadline {
            return Err(Error::Other("sub-test timed out".into()));
        }
        let mut got_data = false;
        while let Ok(cue) = pipeline.subtitle_rx.try_recv() {
            if matches!(cue.content, CueContent::Bitmap(_)) {
                bitmap_cues += 1;
            }
            subtitle::insert_cue(&mut cues, cue);
            got_data = true;
        }
        loop {
            match pipeline.video_rx.try_recv() {
                Ok(mut frame) => {
                    frames += 1;
                    if subtitle::overlay_subtitles_with_style(&mut frame, &cues, &style).is_some() {
                        frames_with_cues += 1;
                    }
                    got_data = true;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
        while let Ok(evt) = pipeline.event_rx.try_recv() {
            if matches!(evt, DecodeEvent::Eof) {
                eof = true;
            }
        }
        if got_data {
            last_data = Instant::now();
        }
        // Give the decode threads a moment to flush after EOF, then stop.
        if eof && last_data.elapsed() > Duration::from_secs(1) {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    let _ = pipeline.cmd_tx.send(Command::Quit);

    eprintln!(
        "sub-test: cues={} text={} bitmap={bitmap_cues} frames={frames} frames_with_subtitles={frames_with_cues}",
        cues.len(),
        cues.len().saturating_sub(bitmap_cues)
    );
    if cues.is_empty() {
        return Err(Error::Other("sub-test: no subtitle cues decoded".into()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// App helpers
// ---------------------------------------------------------------------------

impl App {
    /// Poll decoded data from separate channels and push audio to the ring buffer.
    fn poll_data(&mut self) {
        // Events first: a completed seek resets queues and clocks and must be
        // applied before data from the new epoch is queued.
        while let Ok(evt) = self.event_rx.try_recv() {
            match evt {
                DecodeEvent::Eof => self.eof = true,
                DecodeEvent::Seeked {
                    serial,
                    target,
                    byte_pos,
                } => self.on_seeked(serial, target, byte_pos),
                DecodeEvent::SeekFailed { target, error } => {
                    eprintln!("seek to {target} failed: {error}");
                }
            }
        }
        // Chapter OSD: the status area follows the displayed position.
        self.update_chapter_status();

        // Subtitle cues decoded for the current epoch. Cues are rare, so a
        // plain Vec sorted on insert is enough.
        let mut added_cue = false;
        while let Ok(cue) = self.subtitle_rx.try_recv() {
            if self.serial_gate.accepts(cue.serial) {
                subtitle::insert_cue(&mut self.cues, cue);
                added_cue = true;
            }
        }
        if added_cue {
            // Drop cues that ended well before the displayed position. A
            // positive delay keeps them alive longer, matching the overlay.
            let horizon = self.last_video_pts - 1.0 - self.sub_style.delay;
            self.cues.retain(|c| c.end >= horizon);
        }

        if self.pause.is_paused() {
            return;
        }

        // Push any pending audio first.
        if !self.pending_audio.is_empty() {
            let pushed = self.rb_prod.push_slice(&self.pending_audio);
            self.audio_samples_written
                .fetch_add(pushed as u64, Ordering::Relaxed);
            if pushed >= self.pending_audio.len() {
                self.pending_audio.clear();
            } else {
                self.pending_audio.drain(..pushed);
            }
        }

        // Poll audio channel — fill ring buffer.
        for _ in 0..20 {
            if self.has_audio && self.rb_prod.vacant_len() < self.device_channels * 4096 {
                break;
            }
            match self.audio_rx.try_recv() {
                Ok(audio) => {
                    // Data decoded before a seek: ffplay discards it in
                    // audio_decode_frame when the serial no longer matches.
                    if !self.serial_gate.accepts(audio.serial) {
                        continue;
                    }
                    let AudioData {
                        samples, pts_sec, ..
                    } = audio;
                    if self.first_audio_pts.is_none() {
                        self.first_audio_pts = Some(pts_sec);
                    }
                    // Update shared PTS for the cpal callback's clock.
                    // PTS represents the END of this chunk (after all samples play).
                    let chunk_duration = samples.len() as f64
                        / (self.device_sample_rate as f64 * self.device_channels as f64);
                    let end_pts = pts_sec + chunk_duration;
                    self.audio_pts_shared
                        .store(f64::to_bits(end_pts), Ordering::Relaxed);
                    let pushed = self.rb_prod.push_slice(&samples);
                    self.audio_samples_written
                        .fetch_add(pushed as u64, Ordering::Relaxed);
                    if pushed < samples.len() {
                        self.pending_audio.extend_from_slice(&samples[pushed..]);
                        break;
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }

        // Poll video channel — keep pending_video small (like ffplay's
        // VIDEO_PICTURE_QUEUE_SIZE=3). The decode thread blocks on the
        // frame channel when full, providing natural backpressure.
        // Frames from before a seek are discarded (ffplay's video_refresh
        // drops vp->serial != videoq.serial).
        while self.pending_video.len() < 3 {
            match self.video_rx.try_recv() {
                Ok(frame) => {
                    if self.serial_gate.accepts(frame.serial) {
                        // ffplay's frame_queue_last_pos: anchor for byte seeks.
                        if let Some(bs) = self.byte_seek.as_mut() {
                            bs.pos = frame.pos;
                        }
                        self.pending_video.push_back(frame);
                    }
                }
                Err(_) => break,
            }
        }

        // Start audio playback once pre-buffered (~100ms).
        if self.has_audio && !self.audio_playing && !self.pause.is_paused() {
            let buffered = self.rb_prod.capacity().get() - self.rb_prod.vacant_len();
            let threshold = (self.device_sample_rate as usize * self.device_channels) / 10;
            if buffered >= threshold || self.eof {
                if let Some(ref s) = self.audio_stream {
                    let _ = s.play();
                }
                self.audio_playing = true;
            }
        }
    }

    /// Pause/unpause matching ffplay's stream_toggle_pause (line 1540).
    fn toggle_pause(&mut self) {
        self.pause.toggle();
        if self.pause.is_paused() {
            self.apply_pause();
        } else {
            self.apply_unpause();
        }
    }

    /// Side effects of entering the paused state (ffplay's
    /// stream_toggle_pause pausing branch).
    fn apply_pause(&mut self) {
        if let Some(ref s) = self.audio_stream {
            let _ = s.pause();
        }
        self.audio_clock.lock().unwrap().paused = true;
        self.pause_start = Some(Instant::now());
    }

    /// Side effects of leaving the paused state (ffplay's
    /// stream_toggle_pause unpausing branch).
    fn apply_unpause(&mut self) {
        // Adjust frame_timer for pause duration (ffplay line 1543).
        let now_inst = Instant::now();
        if let (Some(ft), Some(ps)) = (self.frame_timer, self.pause_start) {
            self.frame_timer = Some(ft + now_inst.duration_since(ps));
        }
        // Re-anchor audio clock pts_drift to current wall time
        // (ffplay line 1547: set_clock(vidclk, get_clock(vidclk))).
        {
            let now = wall_time();
            let mut clk = self.audio_clock.lock().unwrap();
            let pts = clk.get(now);
            clk.paused = false;
            clk.set_at(pts, now);
        }
        // Resume audio stream.
        if self.audio_playing
            && let Some(ref s) = self.audio_stream
        {
            let _ = s.play();
        }
        self.pause_start = None;
    }

    /// ffplay's `step_to_next_frame()`: unpause and show exactly one frame;
    /// `render()` re-pauses once that frame has been displayed.
    fn step_to_next_frame(&mut self) {
        let was_paused = self.pause.is_paused();
        self.pause.step_to_next_frame();
        if was_paused {
            self.apply_unpause();
        }
    }

    /// Current playback position in seconds, used for relative seeks.
    fn current_position(&self) -> f64 {
        if self.has_audio && self.audio_playing {
            self.audio_clock.lock().unwrap().get(wall_time())
        } else {
            self.last_video_pts
        }
    }

    /// Request a seek relative to the current position (ffplay's `do_seek`).
    fn request_seek(&mut self, delta: f64) {
        if let Some(bs) = &self.byte_seek {
            // ffplay's byte branch: the increment is converted with the input
            // bitrate (180 kB/s when unknown) and the position is the last
            // queued frame's packet offset.
            let target = bs.target(delta);
            if let Some(bs) = self.byte_seek.as_mut() {
                bs.pos = target as i64;
            }
            let _ = self.cmd_tx.send(Command::Seek {
                target: SeekTarget::Byte(target),
            });
            return;
        }
        let target = (self.current_position() + delta).max(0.0);
        self.request_seek_absolute(target);
    }

    /// Request a seek to an absolute time in seconds.
    fn request_seek_absolute(&mut self, target: f64) {
        // Point the audio clock's base at the target before the serial bump so
        // the callback never interpolates from the pre-seek position.
        self.audio_pts_shared
            .store(f64::to_bits(target), Ordering::Relaxed);
        let _ = self.cmd_tx.send(Command::Seek {
            target: SeekTarget::Time(target),
        });
    }

    /// ffplay's PageUp/PageDown handler: seek to the next/previous chapter,
    /// or 10 minutes in that direction when there is at most one chapter.
    fn seek_chapter(&mut self, direction: isize) {
        if self.chapter_starts.len() <= 1 {
            self.request_seek(if direction > 0 { 600.0 } else { -600.0 });
            return;
        }
        let current = current_chapter(&self.chapter_starts, self.current_position())
            .map(|i| i as isize)
            .unwrap_or(-1);
        if let Some((index, target)) = chapter_target(&self.chapter_starts, current + direction) {
            let label = self
                .chapters
                .get(index)
                .map(ChapterInfo::label)
                .unwrap_or_default();
            eprintln!("chapter: seek to [{index}] {target:.3}s {label}");
            self.request_seek_absolute(target);
        }
    }

    /// Chapter containing the current playback position.
    fn chapter_at_position(&self) -> Option<usize> {
        current_chapter(&self.chapter_starts, self.current_position())
    }

    /// Show the current chapter title in the status area (the window title,
    /// the only OSD this player has) and on stderr whenever the chapter
    /// changes. Mirrors ffplay's chapter OSD, minus the overlay text.
    fn update_chapter_status(&mut self) {
        let current = self.chapter_at_position();
        if current == self.chapter_shown {
            return;
        }
        self.chapter_shown = current;
        let Some(index) = current else { return };
        let label = self
            .chapters
            .get(index)
            .map(ChapterInfo::label)
            .unwrap_or_default();
        let last = self.chapters.len().saturating_sub(1);
        let status = format!("chapter [{index}/{last}] {label}");
        eprintln!("{status}");
        if let Some(window) = &self.window {
            window.set_title(&format!("oxmpeg-play - {} - {status}", self.path));
        }
    }

    /// Apply a completed seek: drop pre-seek data and re-anchor clocks.
    fn on_seeked(&mut self, serial: u64, target: Option<f64>, byte_pos: Option<u64>) {
        // The packet queues were flushed by bumping the serial; the decoded
        // queues are ours to drop (ffplay's frame_queue_flush).
        self.pending_video.clear();
        self.pending_audio.clear();
        self.cues.clear();
        self.eof = false;
        self.frame_timer = None;
        self.first_audio_pts = None;
        self.audio_playing = false;
        if let Some(target) = target {
            self.last_video_pts = target;
            let now = wall_time();
            let mut clock = self.audio_clock.lock().unwrap();
            clock.paused = false;
            clock.set_at(target, now);
        } else if let Some(pos) = byte_pos {
            // ffplay sets the external clock to NAN after a byte seek: there
            // is no landing time to re-anchor to. Keep the byte anchor.
            if let Some(bs) = self.byte_seek.as_mut() {
                bs.pos = pos as i64;
            }
        }
        // ffplay's read-thread seek completion: while paused, step one frame.
        if self.pause.is_paused() {
            self.step_to_next_frame();
        }
        eprintln!(
            "seek: serial={serial} target={}",
            target.map_or_else(
                || format!("byte {}", byte_pos.unwrap_or(0)),
                |t| format!("{t:.3}s")
            )
        );
    }

    /// Compute target delay for A/V sync (port of ffplay's compute_target_delay).
    /// `delay` is the nominal frame duration, adjusted based on video-vs-audio drift.
    fn compute_target_delay(&self, delay: f64, video_pts: f64) -> f64 {
        // ffplay sync thresholds
        const SYNC_THRESHOLD_MIN: f64 = 0.04;
        const SYNC_THRESHOLD_MAX: f64 = 0.1;
        const FRAMEDUP_THRESHOLD: f64 = 0.1;

        if !self.has_audio || !self.audio_playing {
            return delay; // no audio master — use nominal delay
        }

        // Audio clock: ffplay's pts_drift model (line 1428/1587).
        // The cpal callback updates the clock with the PTS of the audio
        // currently playing. get() interpolates between updates.
        let master_clock = self.audio_clock.lock().unwrap().get(wall_time());
        let diff = video_pts - master_clock;

        let sync_threshold = delay.clamp(SYNC_THRESHOLD_MIN, SYNC_THRESHOLD_MAX);
        if diff.abs() < 10.0 {
            if diff <= -sync_threshold {
                (delay + diff).max(0.0)
            } else if diff >= sync_threshold && delay > FRAMEDUP_THRESHOLD {
                delay + diff
            } else if diff >= sync_threshold {
                2.0 * delay
            } else {
                delay
            }
        } else {
            delay
        }
    }

    fn render(&mut self) {
        if self.gpu.is_none() {
            return;
        }

        let now = Instant::now();

        // --- Frame pacing (ffplay video_refresh, lines 1628–1745) ---
        // Exact port of ffplay's logic with retry loop for late drops.
        if !self.pending_video.is_empty() {
            if self.frame_timer.is_none() {
                self.frame_timer = Some(now);
            }

            'retry: loop {
                if self.pending_video.is_empty() {
                    break;
                }

                // Skip frame timing when paused (ffplay line 1668: goto display).
                if self.pause.is_paused() {
                    break;
                }

                // vp_duration: PTS gap to next frame (ffplay line 1609-1619).
                let duration = if self.pending_video.len() > 1 {
                    let d = self.pending_video[1].pts_sec - self.pending_video[0].pts_sec;
                    if d > 0.0 && d < 10.0 {
                        d
                    } else {
                        self.frame_duration
                    }
                } else {
                    self.frame_duration
                };

                // compute_target_delay: A/V sync adjustment (ffplay line 1673).
                let delay = self.compute_target_delay(duration, self.pending_video[0].pts_sec);

                let ft = self.frame_timer.unwrap();
                let time = now.duration_since(ft).as_secs_f64();
                if time < delay {
                    break;
                }

                // Advance frame_timer by DELAY (ffplay line 1681).
                self.frame_timer = Some(ft + Duration::from_secs_f64(delay));

                // Snap if way behind (ffplay lines 1682-1683).
                if delay > 0.0 && now.duration_since(self.frame_timer.unwrap()).as_secs_f64() > 0.1
                {
                    self.frame_timer = Some(now);
                }

                // Update cached frame_duration from actual PTS gap.
                if duration > 0.0 && duration < 10.0 {
                    self.frame_duration = duration;
                }

                // Late frame drop with retry (ffplay lines 1690-1697, goto retry).
                // If the next frame is ALSO past its deadline, drop current and retry.
                if self.pending_video.len() > 1 {
                    let next_dur = {
                        let d = self.pending_video[1].pts_sec - self.pending_video[0].pts_sec;
                        if d > 0.0 && d < 10.0 {
                            d
                        } else {
                            self.frame_duration
                        }
                    };
                    let ft = self.frame_timer.unwrap();
                    // ffplay disables late drops while stepping: the stepped
                    // frame must be shown even if it is late.
                    if !self.pause.is_stepping() && now.duration_since(ft).as_secs_f64() > next_dur
                    {
                        self.pending_video.pop_front();
                        self.fps_dropped += 1;
                        continue 'retry; // ffplay: goto retry
                    }
                }

                // Display this frame (ffplay line 1734: frame_queue_next).
                if let Some(mut frame) = self.pending_video.pop_front() {
                    self.last_video_pts = frame.pts_sec;
                    // Draw the subtitle cues covering this frame's PTS into
                    // the YUV planes before the GPU upload.
                    subtitle::overlay_subtitles_with_style(&mut frame, &self.cues, &self.sub_style);
                    let gpu = self.gpu.as_mut().unwrap();
                    if frame.width != gpu.tex_width || frame.height != gpu.tex_height {
                        gpu.recreate_textures(frame.width, frame.height);
                    }
                    gpu.upload_frame(&frame);
                    self.has_first_frame = true;
                    self.frame_count += 1;
                    self.fps_frame_count += 1;
                }
                // ffplay's video_refresh tail: a stepped frame re-pauses.
                if self.pause.on_frame_displayed() {
                    self.apply_pause();
                }
                break;
            }
        }

        // Print FPS every 2 seconds.
        let last = *self.fps_last_print.get_or_insert(now);
        let elapsed = now.duration_since(last);
        if elapsed >= Duration::from_secs(2) {
            let fps = self.fps_frame_count as f64 / elapsed.as_secs_f64();
            eprintln!(
                "fps={fps:.1} displayed={} dropped={} pending={}",
                self.fps_frame_count,
                self.fps_dropped,
                self.pending_video.len()
            );
            self.fps_frame_count = 0;
            self.fps_dropped = 0;
            self.fps_last_print = Some(now);
        }

        // Acquire surface texture.
        let result = self.gpu.as_ref().unwrap().surface.get_current_texture();
        let output = match result {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                let gpu = self.gpu.as_mut().unwrap();
                let (w, h) = (gpu.surface_config.width, gpu.surface_config.height);
                gpu.resize(w, h);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                eprintln!("Surface validation error");
                return;
            }
        };
        let gpu = self.gpu.as_ref().unwrap();

        let view = output.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(gpu.render_format),
            ..Default::default()
        });

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("yuv_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });

            if self.has_first_frame {
                let (vx, vy, vw, vh) = compute_viewport(
                    gpu.tex_width,
                    gpu.tex_height,
                    gpu.surface_config.width,
                    gpu.surface_config.height,
                );
                pass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                pass.set_pipeline(&gpu.pipeline);
                pass.set_bind_group(0, &gpu.bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        gpu.queue.submit(std::iter::once(encoder.finish()));
        output.present();
    }
}

// ---------------------------------------------------------------------------
// ApplicationHandler
// ---------------------------------------------------------------------------

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return; // Already initialized.
        }

        let attrs = Window::default_attributes()
            .with_title(format!("oxmpeg-play - {}", self.path))
            .with_inner_size(LogicalSize::new(self.init_win_size.0, self.init_win_size.1))
            .with_resizable(true);

        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.init_error = Some(format!("window creation failed: {e}"));
                event_loop.exit();
                return;
            }
        };

        match GpuState::new(window.clone(), self.vid_width, self.vid_height) {
            Ok(gpu) => {
                self.gpu = Some(gpu);
                self.window = Some(window);
            }
            Err(e) => {
                self.init_error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                let _ = self.cmd_tx.send(Command::Quit);
                event_loop.exit();
            }

            WindowEvent::Resized(size) => {
                if let Some(ref mut gpu) = self.gpu {
                    gpu.resize(size.width, size.height);
                }
            }

            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed && !event.repeat {
                    match event.logical_key {
                        Key::Named(NamedKey::Escape) => {
                            let _ = self.cmd_tx.send(Command::Quit);
                            event_loop.exit();
                        }
                        Key::Named(NamedKey::Space) => self.toggle_pause(),
                        // ffplay's `s`: show exactly one frame while paused.
                        Key::Character(ref c) if c == "s" => self.step_to_next_frame(),
                        // ffplay's `m`: toggle mute.
                        Key::Character(ref c) if c == "m" => {
                            self.current_muted = !self.current_muted;
                            self.muted.store(self.current_muted, Ordering::Relaxed);
                        }
                        // ffplay's PageUp/PageDown: next/previous chapter (or
                        // 10 minutes when the input has no chapter list).
                        // `n`/`p` are the same actions on plain keys.
                        Key::Named(NamedKey::PageUp) => self.seek_chapter(1),
                        Key::Named(NamedKey::PageDown) => self.seek_chapter(-1),
                        Key::Character(ref c) if c == "n" => self.seek_chapter(1),
                        Key::Character(ref c) if c == "p" => self.seek_chapter(-1),
                        Key::Named(NamedKey::ArrowUp) => {
                            self.current_volume = (self.current_volume + 0.1).min(2.0);
                            self.volume
                                .store(f32::to_bits(self.current_volume), Ordering::Relaxed);
                        }
                        Key::Named(NamedKey::ArrowDown) => {
                            self.current_volume = (self.current_volume - 0.1).max(0.0);
                            self.volume
                                .store(f32::to_bits(self.current_volume), Ordering::Relaxed);
                        }
                        Key::Named(NamedKey::ArrowLeft) => self.request_seek(-10.0),
                        Key::Named(NamedKey::ArrowRight) => self.request_seek(10.0),
                        _ => {}
                    }
                }
            }

            WindowEvent::RedrawRequested => {
                self.render();
            }

            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.poll_data();

        // Auto-close when playback is finished: EOF reached and all frames displayed.
        if self.eof && self.pending_video.is_empty() && self.has_first_frame {
            let _ = self.cmd_tx.send(Command::Quit);
            event_loop.exit();
            return;
        }

        // Compute remaining_time until next frame (ffplay's refresh_loop_wait_event
        // pattern, lines 3393-3408). Default to 10ms (REFRESH_RATE).
        let mut remaining = Duration::from_millis(10);
        let mut frame_ready = false;

        if let (Some(ft), Some(front)) = (self.frame_timer, self.pending_video.front()) {
            let duration = if self.pending_video.len() > 1 {
                let d = self.pending_video[1].pts_sec - front.pts_sec;
                if d > 0.0 && d < 10.0 {
                    d
                } else {
                    self.frame_duration
                }
            } else {
                self.frame_duration
            };
            let delay = self.compute_target_delay(duration, front.pts_sec);
            let target = ft + Duration::from_secs_f64(delay);
            let now = Instant::now();
            if target > now {
                remaining = remaining.min(target - now);
            } else {
                frame_ready = true;
                remaining = Duration::ZERO;
            }
        } else if !self.pending_video.is_empty() {
            // First frame, no timer yet — display immediately.
            frame_ready = true;
            remaining = Duration::ZERO;
        }

        // Only request redraw when a frame is actually due or we need to
        // present the first frame. This avoids doing redundant GPU render
        // passes when we're just waiting for the next frame deadline.
        if (frame_ready || (!self.has_first_frame && !self.pending_video.is_empty()))
            && let Some(ref w) = self.window
        {
            w.request_redraw();
        }

        // WaitUntil: wake the event loop when the next frame is due.
        // When frame_ready is true, use Poll so we process immediately.
        if remaining > Duration::ZERO {
            event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + remaining));
        } else {
            event_loop.set_control_flow(ControlFlow::Poll);
        }
    }
}

// ---------------------------------------------------------------------------
// GPU state management
// ---------------------------------------------------------------------------

/// Pick a present mode the surface actually advertises.
///
/// Preference: Mailbox, then Fifo, then Immediate, then the first supported
/// mode. An empty list falls back to Fifo (the one mode wgpu guarantees).
/// Requesting an unlisted mode (e.g. Immediate on Wayland) panics in
/// `Surface::configure`, so never pick outside `supported` when non-empty.
fn choose_present_mode(supported: &[wgpu::PresentMode]) -> wgpu::PresentMode {
    use wgpu::PresentMode;
    if supported.contains(&PresentMode::Mailbox) {
        PresentMode::Mailbox
    } else if supported.contains(&PresentMode::Fifo) {
        PresentMode::Fifo
    } else if supported.contains(&PresentMode::Immediate) {
        PresentMode::Immediate
    } else {
        supported.first().copied().unwrap_or(PresentMode::Fifo)
    }
}

/// Pick the first advertised alpha mode, falling back to Auto if none.
fn choose_alpha_mode(supported: &[wgpu::CompositeAlphaMode]) -> wgpu::CompositeAlphaMode {
    supported
        .first()
        .copied()
        .unwrap_or(wgpu::CompositeAlphaMode::Auto)
}

impl GpuState {
    fn new(window: Arc<Window>, vid_width: u32, vid_height: u32) -> Result<Self, String> {
        pollster::block_on(Self::new_async(window, vid_width, vid_height))
    }

    async fn new_async(
        window: Arc<Window>,
        vid_width: u32,
        vid_height: u32,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("create surface: {e}"))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no compatible GPU adapter: {e}"))?;

        let (device, queue): (wgpu::Device, wgpu::Queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .map_err(|e| format!("request device: {e}"))?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        // First format is the surface's preferred one; empty means the
        // surface is incompatible with this adapter.
        let surface_format = caps
            .formats
            .first()
            .copied()
            .ok_or("surface has no compatible formats")?;
        // Use non-sRGB view format so the shader outputs gamma-space values directly
        // (video YUV→RGB values are already gamma-encoded).
        let render_format = surface_format.remove_srgb_suffix();
        // RENDER_ATTACHMENT is the one usage wgpu guarantees; keep it.
        let present_mode = choose_present_mode(&caps.present_modes);
        let alpha_mode = choose_alpha_mode(&caps.alpha_modes);
        tracing::info!(
            present_mode = ?present_mode,
            alpha_mode = ?alpha_mode,
            format = ?surface_format,
            supported_present_modes = ?caps.present_modes,
            "configured wgpu surface"
        );

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode,
            view_formats: if render_format != surface_format {
                vec![render_format]
            } else {
                vec![]
            },
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        // Shader module.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("yuv_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        // Sampler with bilinear filtering for smooth scaling.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // YUV textures.
        let tw = vid_width.max(2);
        let th = vid_height.max(2);
        let (y_tex, u_tex, v_tex) = create_yuv_textures(&device, tw, th);

        // Initialize U/V textures to 128 (neutral chroma = black in YUV).
        let u_init = vec![128u8; (tw / 2 * th / 2) as usize];
        upload_plane(&queue, &u_tex, tw / 2, th / 2, &u_init);
        upload_plane(&queue, &v_tex, tw / 2, th / 2, &u_init);

        // Uniform buffer for shader params (16 bytes for alignment).
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Bind group layout.
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("yuv_bgl"),
            entries: &[
                bgl_texture(0),
                bgl_texture(1),
                bgl_texture(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let bind_group = create_bind_group(
            &device,
            &bind_group_layout,
            &y_tex,
            &u_tex,
            &v_tex,
            &sampler,
            &params_buf,
        );

        // Render pipeline.
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("yuv_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("yuv_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: render_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Ok(GpuState {
            device,
            queue,
            surface,
            surface_config,
            render_format,
            pipeline,
            bind_group_layout,
            bind_group,
            sampler,
            y_tex,
            u_tex,
            v_tex,
            params_buf,
            tex_width: tw,
            tex_height: th,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.surface_config.width = width;
            self.surface_config.height = height;
            self.surface.configure(&self.device, &self.surface_config);
        }
    }

    fn recreate_textures(&mut self, width: u32, height: u32) {
        let w = width.max(2);
        let h = height.max(2);
        let (y, u, v) = create_yuv_textures(&self.device, w, h);
        self.y_tex = y;
        self.u_tex = u;
        self.v_tex = v;
        self.tex_width = w;
        self.tex_height = h;
        self.bind_group = create_bind_group(
            &self.device,
            &self.bind_group_layout,
            &self.y_tex,
            &self.u_tex,
            &self.v_tex,
            &self.sampler,
            &self.params_buf,
        );
    }

    fn upload_frame(&self, frame: &VideoFrame) {
        upload_plane(
            &self.queue,
            &self.y_tex,
            frame.width,
            frame.height,
            &frame.y_data,
        );
        upload_plane(
            &self.queue,
            &self.u_tex,
            frame.width / 2,
            frame.height / 2,
            &frame.u_data,
        );
        upload_plane(
            &self.queue,
            &self.v_tex,
            frame.width / 2,
            frame.height / 2,
            &frame.v_data,
        );

        // Update color space params.
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&frame.color_matrix.to_ne_bytes());
        bytes[4..8].copy_from_slice(&frame.full_range.to_ne_bytes());
        self.queue.write_buffer(&self.params_buf, 0, &bytes);
    }
}

// ---------------------------------------------------------------------------
// GPU helpers
// ---------------------------------------------------------------------------

fn bgl_texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn create_yuv_textures(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::Texture, wgpu::Texture) {
    let y = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Y"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let cw = width / 2;
    let ch = height / 2;
    let u = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("U"),
        size: wgpu::Extent3d {
            width: cw,
            height: ch,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let v = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("V"),
        size: wgpu::Extent3d {
            width: cw,
            height: ch,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    (y, u, v)
}

fn create_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    y_tex: &wgpu::Texture,
    u_tex: &wgpu::Texture,
    v_tex: &wgpu::Texture,
    sampler: &wgpu::Sampler,
    params_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let y_view = y_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let u_view = u_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let v_view = v_tex.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("yuv_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&y_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&u_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&v_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: params_buf.as_entire_binding(),
            },
        ],
    })
}

fn upload_plane(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    data: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

fn compute_viewport(vid_w: u32, vid_h: u32, win_w: u32, win_h: u32) -> (f32, f32, f32, f32) {
    if vid_w == 0 || vid_h == 0 || win_w == 0 || win_h == 0 {
        return (0.0, 0.0, win_w as f32, win_h as f32);
    }
    let scale = (win_w as f32 / vid_w as f32).min(win_h as f32 / vid_h as f32);
    let dst_w = vid_w as f32 * scale;
    let dst_h = vid_h as f32 * scale;
    let x = (win_w as f32 - dst_w) / 2.0;
    let y = (win_h as f32 - dst_h) / 2.0;
    (x, y, dst_w, dst_h)
}

// ---------------------------------------------------------------------------
// YUV plane extraction
// ---------------------------------------------------------------------------

/// Extract a plane from a decoded frame, stripping stride padding if necessary.
fn extract_plane(plane: &FramePlane, width: usize, height: usize) -> Vec<u8> {
    let data = plane.buffer.data();
    let start = plane.offset;
    let linesize = plane.linesize;

    if linesize == width && start + width * height <= data.len() {
        // Contiguous: slice directly.
        data[start..start + width * height].to_vec()
    } else {
        // Stride padding: copy row by row.
        let mut out = Vec::with_capacity(width * height);
        for row in 0..height {
            let row_start = start + row * linesize;
            let row_end = row_start + width;
            if row_end <= data.len() {
                out.extend_from_slice(&data[row_start..row_end]);
            } else {
                out.resize(out.len() + width, 0);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Read thread — reads packets, dispatches to per-stream decode threads.
// Matches ffplay's read_thread (lines 2878-3224).
// ---------------------------------------------------------------------------

fn read_thread_fn(args: ReadThreadArgs) {
    let ReadThreadArgs {
        mut ctx,
        video_idx,
        audio_idx,
        subtitle_idx,
        video_pkt_tx,
        audio_pkt_tx,
        subtitle_pkt_tx,
        event_tx,
        cmd_rx,
        video_pkt_count,
        audio_pkt_count,
        serial,
    } = args;
    let gate = SerialGate::new(serial);
    let mut eof = false;

    /// Minimum buffered packets before read thread considers throttling
    /// (matches ffplay's MIN_FRAMES = 25).
    const MIN_FRAMES: u64 = 25;

    loop {
        // Check for commands.
        let cmd = if eof {
            match cmd_rx.recv() {
                Ok(cmd) => Some(cmd),
                Err(_) => break,
            }
        } else {
            cmd_rx.try_recv().ok()
        };

        if let Some(cmd) = cmd {
            match cmd {
                Command::Quit => break,
                Command::Seek { target } => {
                    // ffplay's read_thread seek block (lines 3484-3520):
                    // seek the demuxer, then flush the packet queues. Here the
                    // flush is the serial bump: decode threads discard packets
                    // tagged with an older serial.
                    seek_demuxer(&mut ctx, video_idx, audio_idx, target, &gate, &event_tx);
                    eof = false;
                    continue;
                }
            }
        }

        // Self-throttle: if both streams have enough buffered packets,
        // sleep 10ms to avoid unbounded queue growth. Matches ffplay's
        // stream_has_enough_packets check (lines 2854, 3131-3141).
        let video_enough =
            video_idx.is_none() || video_pkt_count.load(Ordering::Relaxed) > MIN_FRAMES;
        let audio_enough =
            audio_idx.is_none() || audio_pkt_count.load(Ordering::Relaxed) > MIN_FRAMES;
        if video_enough && audio_enough {
            thread::sleep(Duration::from_millis(10));
            continue; // re-check commands after sleep
        }

        // Read one packet and dispatch to the correct decode thread.
        // The packet carries the serial current at read time; after a seek
        // the decode threads drop packets from older serials.
        match ctx.read_packet() {
            Ok(packet) => {
                let idx = packet.stream_index;
                let packet_serial = gate.current();
                if Some(idx) == audio_idx {
                    audio_pkt_count.fetch_add(1, Ordering::Relaxed);
                    if let Some(ref tx) = audio_pkt_tx
                        && tx
                            .send(PacketMsg::Packet {
                                packet,
                                serial: packet_serial,
                            })
                            .is_err()
                    {
                        break;
                    }
                } else if Some(idx) == video_idx
                    && let Some(ref tx) = video_pkt_tx
                {
                    video_pkt_count.fetch_add(1, Ordering::Relaxed);
                    if tx
                        .send(PacketMsg::Packet {
                            packet,
                            serial: packet_serial,
                        })
                        .is_err()
                    {
                        break;
                    }
                } else if Some(idx) == subtitle_idx
                    && let Some(ref tx) = subtitle_pkt_tx
                    && tx
                        .send(PacketMsg::Packet {
                            packet,
                            serial: packet_serial,
                        })
                        .is_err()
                {
                    break;
                }
            }
            Err(Error::Eof) => {
                // Signal EOF to decode threads by dropping the senders.
                // (They'll see Disconnected on recv.)
                eof = true;
                let _ = event_tx.send(DecodeEvent::Eof);
            }
            Err(_) => {
                eof = true;
                let _ = event_tx.send(DecodeEvent::Eof);
            }
        }
    }
}

/// Seek the demuxer and bump the playback serial on success.
///
/// Rust counterpart of ffplay's read-thread seek block: `avformat_seek_file`
/// followed by `packet_queue_flush` on every stream queue (each flush
/// increments the queue serial) and a reset of the external clock to the
/// target. Here one shared serial covers both streams, and the decode threads
/// discard packets from older serials instead of the queues being emptied.
fn seek_demuxer(
    ctx: &mut InputContext,
    video_idx: Option<usize>,
    audio_idx: Option<usize>,
    target: SeekTarget,
    serial: &SerialGate,
    event_tx: &mpsc::Sender<DecodeEvent>,
) {
    // avformat_seek_file with stream_index -1 uses the default stream; the
    // player picks video first, then audio.
    let Some(stream_index) = video_idx.or(audio_idx) else {
        return;
    };
    let duration = if ctx.duration > 0 {
        ctx.duration as f64 / 1_000_000.0
    } else {
        0.0
    };
    let time_base = ctx.streams[stream_index].time_base;
    let (timestamp, flags, landing, byte_pos) = match target {
        SeekTarget::Time(target) => {
            let target = clamp_target(target, duration);
            (
                seconds_to_timestamp(target, time_base),
                SeekFlags::empty(),
                Some(target),
                None,
            )
        }
        // AVSEEK_FLAG_BYTE: the timestamp is a byte offset into the input.
        SeekTarget::Byte(pos) => (pos as i64, SeekFlags::BYTE, None, Some(pos)),
    };
    match ctx.seek(stream_index, timestamp, flags) {
        Ok(()) => {
            let new_serial = serial.bump();
            let _ = event_tx.send(DecodeEvent::Seeked {
                serial: new_serial,
                target: landing,
                byte_pos,
            });
        }
        Err(e) => {
            let _ = event_tx.send(DecodeEvent::SeekFailed {
                target: match target {
                    SeekTarget::Time(t) => format!("{t:.3}s"),
                    SeekTarget::Byte(p) => format!("byte {p}"),
                },
                error: e.to_string(),
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Video decode thread — decodes video packets into YUV frames.
// Matches ffplay's video_thread (lines 2216-2317).
// Blocks only on its OWN output queue — never stalls audio.
// ---------------------------------------------------------------------------

fn video_decode_thread(args: VideoDecodeArgs) {
    let VideoDecodeArgs {
        mut decoder,
        pkt_rx,
        frame_tx,
        vid_time_base,
        pkt_count,
        serial,
    } = args;

    let mut pkt_serial: Option<u64> = None;
    loop {
        match pkt_rx.recv() {
            Ok(PacketMsg::Packet {
                packet,
                serial: packet_serial,
            }) => {
                pkt_count.fetch_sub(1, Ordering::Relaxed);
                // ffplay's decoder_decode_frame: flush the codec when the
                // packet serial changes, then discard packets that are
                // already obsolete.
                if pkt_serial != Some(packet_serial) {
                    decoder.flush();
                    pkt_serial = Some(packet_serial);
                }
                if packet_serial != serial.load(Ordering::Acquire) {
                    continue;
                }
                let packet_pos = packet.pos;
                if decoder.send_packet(Some(&packet)).is_ok() {
                    drain_video_frames(
                        &mut *decoder,
                        vid_time_base,
                        &frame_tx,
                        packet_serial,
                        packet_pos,
                        &serial,
                    );
                }
            }
            Err(mpsc::RecvError) => {
                // Channel closed (EOF or quit) — flush decoder.
                let _ = decoder.send_packet(None);
                drain_video_frames(
                    &mut *decoder,
                    vid_time_base,
                    &frame_tx,
                    pkt_serial.unwrap_or(0),
                    -1,
                    &serial,
                );
                break;
            }
        }
    }
}

/// Drain all video frames from a decoder and send via channel.
fn drain_video_frames(
    decoder: &mut dyn oxmpeg_codec::decoder::Decoder,
    vid_time_base: Rational,
    frame_tx: &mpsc::SyncSender<VideoFrame>,
    frame_serial: u64,
    packet_pos: i64,
    serial: &AtomicU64,
) {
    loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                let video = match frame.video() {
                    Some(v) => v,
                    None => break,
                };

                if video.format != PixelFormat::Yuv420p && video.format != PixelFormat::Yuvj420p {
                    continue;
                }

                if video.planes.len() < 3 {
                    continue;
                }

                let w = video.width as usize;
                let h = video.height as usize;
                let y_data = extract_plane(&video.planes[0], w, h);
                let u_data = extract_plane(&video.planes[1], w / 2, h / 2);
                let v_data = extract_plane(&video.planes[2], w / 2, h / 2);

                let color_matrix = if video.color_space == ColorSpace::Bt709 {
                    1
                } else {
                    0
                };
                let full_range = if video.color_range == ColorRange::Jpeg
                    || video.format == PixelFormat::Yuvj420p
                {
                    1
                } else {
                    0
                };

                // Drop frames decoded for an obsolete epoch; ffplay does
                // this in video_refresh (vp->serial != videoq.serial).
                if frame_serial != serial.load(Ordering::Acquire) {
                    continue;
                }

                let pts_sec = pts_to_sec(frame.pts, vid_time_base);
                let vf = VideoFrame {
                    y_data,
                    u_data,
                    v_data,
                    width: video.width,
                    height: video.height,
                    pts_sec,
                    color_matrix,
                    full_range,
                    pos: packet_pos,
                    serial: frame_serial,
                };
                // Blocking send — this thread only handles video, so blocking
                // here is fine. It provides backpressure on decode without
                // affecting audio. (Matches ffplay's frame_queue_peek_writable.)
                if frame_tx.send(vf).is_err() {
                    return;
                }
            }
            Err(Error::Again | Error::Eof) => break,
            Err(_) => break,
        }
    }
}

// ---------------------------------------------------------------------------
// Audio decode thread — decodes audio packets into f32 samples.
// Matches ffplay's audio_thread (lines 2127-2203).
// Blocks only on its OWN output queue — never stalls video.
// ---------------------------------------------------------------------------

fn audio_decode_thread(args: AudioDecodeArgs) {
    let AudioDecodeArgs {
        mut decoder,
        pkt_rx,
        frame_tx,
        audio_time_base,
        src_sample_rate,
        device_sample_rate,
        device_channels,
        pkt_count,
        serial,
    } = args;

    let mut resampler: Option<Resampler> =
        if src_sample_rate > 0 && src_sample_rate != device_sample_rate {
            match Resampler::new(
                src_sample_rate,
                device_sample_rate,
                device_channels,
                Quality::Fast,
            ) {
                Ok(r) => Some(r),
                Err(e) => {
                    eprintln!("Warning: resampler init failed: {e}");
                    None
                }
            }
        } else {
            None
        };

    let mut pkt_serial: Option<u64> = None;
    loop {
        match pkt_rx.recv() {
            Ok(PacketMsg::Packet {
                packet,
                serial: packet_serial,
            }) => {
                pkt_count.fetch_sub(1, Ordering::Relaxed);
                // ffplay's decoder_decode_frame: flush the codec (and here
                // the resampler tail) when the packet serial changes, then
                // discard packets that are already obsolete.
                if pkt_serial != Some(packet_serial) {
                    decoder.flush();
                    if let Some(ref mut rs) = resampler {
                        let _ = rs.flush();
                    }
                    pkt_serial = Some(packet_serial);
                }
                if packet_serial != serial.load(Ordering::Acquire) {
                    continue;
                }
                if decoder.send_packet(Some(&packet)).is_ok() {
                    drain_audio_frames(
                        &mut *decoder,
                        &mut resampler,
                        device_channels,
                        audio_time_base,
                        &frame_tx,
                        packet_serial,
                        &serial,
                    );
                }
            }
            Err(mpsc::RecvError) => {
                // Channel closed (EOF or quit) — flush decoder + resampler.
                let _ = decoder.send_packet(None);
                let last_serial = pkt_serial.unwrap_or(0);
                drain_audio_frames(
                    &mut *decoder,
                    &mut resampler,
                    device_channels,
                    audio_time_base,
                    &frame_tx,
                    last_serial,
                    &serial,
                );
                if let Some(ref mut rs) = resampler
                    && let Ok(tail) = rs.flush()
                    && !tail.is_empty()
                {
                    let _ = frame_tx.send(AudioData {
                        samples: tail,
                        pts_sec: 0.0,
                        serial: last_serial,
                    });
                }
                break;
            }
        }
    }
}

/// Drain all audio frames from a decoder and send via channel.
fn drain_audio_frames(
    decoder: &mut dyn oxmpeg_codec::decoder::Decoder,
    resampler: &mut Option<Resampler>,
    dst_channels: usize,
    audio_time_base: Rational,
    frame_tx: &mpsc::SyncSender<AudioData>,
    frame_serial: u64,
    serial: &AtomicU64,
) {
    loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                // ffplay's audio_decode_frame drops frames whose serial no
                // longer matches the audio queue.
                if frame_serial != serial.load(Ordering::Acquire) {
                    continue;
                }
                let pts_sec = pts_to_sec(frame.pts, audio_time_base);
                match decode_audio_to_f32(&frame, resampler, dst_channels) {
                    Ok(samples) => {
                        if frame_tx
                            .send(AudioData {
                                samples,
                                pts_sec,
                                serial: frame_serial,
                            })
                            .is_err()
                        {
                            return;
                        }
                    }
                    Err(_) => break,
                }
            }
            Err(Error::Again | Error::Eof) => break,
            Err(_) => break,
        }
    }
}

// ---------------------------------------------------------------------------
// Subtitle decode thread — decodes subtitle packets into timed text cues.
// ---------------------------------------------------------------------------

/// Display time for a cue whose packet carries no duration.
const DEFAULT_CUE_SECONDS: f64 = 3.0;

fn subtitle_decode_thread(args: SubtitleDecodeArgs) {
    let SubtitleDecodeArgs {
        mut decoder,
        pkt_rx,
        cue_tx,
        serial,
    } = args;

    let mut pkt_serial: Option<u64> = None;
    loop {
        match pkt_rx.recv() {
            Ok(PacketMsg::Packet {
                packet,
                serial: packet_serial,
            }) => {
                if pkt_serial != Some(packet_serial) {
                    decoder.flush();
                    pkt_serial = Some(packet_serial);
                }
                if packet_serial != serial.load(Ordering::Acquire) {
                    continue;
                }
                if decoder.send_packet(Some(&packet)).is_ok() {
                    drain_subtitle_frames(&mut *decoder, &cue_tx, packet_serial, &serial);
                }
            }
            Err(mpsc::RecvError) => {
                let _ = decoder.send_packet(None);
                drain_subtitle_frames(&mut *decoder, &cue_tx, pkt_serial.unwrap_or(0), &serial);
                break;
            }
        }
    }
}

/// Drain all subtitle frames from a decoder and forward them as cues.
fn drain_subtitle_frames(
    decoder: &mut dyn oxmpeg_codec::decoder::Decoder,
    cue_tx: &mpsc::Sender<SubtitleCue>,
    frame_serial: u64,
    serial: &AtomicU64,
) {
    loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                if frame_serial != serial.load(Ordering::Acquire) {
                    continue;
                }
                let content = if is_bitmap_frame(&frame) {
                    // A fully transparent canvas is a valid erase: forward it
                    // so an earlier bitmap cue stops showing.
                    match bitmap_overlay(&frame) {
                        Some(Some(bitmap)) => CueContent::Bitmap(bitmap),
                        Some(None) => CueContent::ClearBitmap,
                        None => continue,
                    }
                } else {
                    let Some(text) = subtitle_text(&frame) else {
                        continue;
                    };
                    if text.trim().is_empty() {
                        continue;
                    }
                    CueContent::Text(text)
                };
                let start = pts_to_sec(frame.pts, frame.time_base);
                let duration = if frame.duration > 0 {
                    pts_to_sec(frame.duration, frame.time_base)
                } else {
                    0.0
                };
                let end = if duration > 0.0 {
                    start + duration
                } else {
                    start + DEFAULT_CUE_SECONDS
                };
                if cue_tx
                    .send(SubtitleCue {
                        start,
                        end,
                        content,
                        serial: frame_serial,
                    })
                    .is_err()
                {
                    return;
                }
            }
            Err(Error::Again | Error::Eof) => break,
            Err(_) => break,
        }
    }
}

/// Whether a subtitle frame carries a bitmap (RGBA) rather than text.
fn is_bitmap_frame(frame: &Frame) -> bool {
    frame.video().is_some_and(|v| v.format == PixelFormat::Rgba)
}

/// RGBA canvas of a bitmap subtitle frame, cropped to its painted area.
///
/// `Some(None)` is a valid, fully transparent canvas (an erase); `None` means
/// the frame is malformed.
fn bitmap_overlay(frame: &Frame) -> Option<Option<BitmapOverlay>> {
    let video = frame.video()?;
    let plane = video.planes.first()?;
    if plane.linesize == 0 || plane.linesize % 4 != 0 {
        return None;
    }
    let width = (plane.linesize / 4) as u32;
    let bytes = plane.buffer.data();
    let start = plane.offset.min(bytes.len());
    let data = &bytes[start..];
    let height = (data.len() / plane.linesize) as u32;
    if width == 0 || height == 0 {
        return None;
    }
    Some(BitmapOverlay::from_canvas(data, width, height))
}

/// Text payload of a subtitle frame: the adapter carriers put UTF-8 text in
/// plane 0, with `linesize` as its length.
fn subtitle_text(frame: &Frame) -> Option<String> {
    let video = frame.video()?;
    let plane = video.planes.first()?;
    let bytes = plane.buffer.data();
    let start = plane.offset.min(bytes.len());
    let end = start.saturating_add(plane.linesize).min(bytes.len());
    Some(String::from_utf8_lossy(&bytes[start..end]).into_owned())
}

// ---------------------------------------------------------------------------
// Time conversion helpers
// ---------------------------------------------------------------------------

fn pts_to_sec(pts: i64, time_base: Rational) -> f64 {
    if pts >= 0 && time_base.num > 0 && time_base.den > 0 {
        pts as f64 * time_base.num as f64 / time_base.den as f64
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Audio conversion helpers (unchanged from original)
// ---------------------------------------------------------------------------

fn decode_audio_to_f32(
    frame: &Frame,
    resampler: &mut Option<Resampler>,
    dst_channels: usize,
) -> oxmpeg_core::Result<Vec<f32>> {
    let audio = frame.audio().ok_or(Error::InvalidData)?;
    let channels = audio.channel_layout.nb_channels as usize;
    let nb_samples = audio.nb_samples as usize;

    let f32_samples = if audio.format.is_planar() && audio.planes.len() > 1 {
        planar_to_f32(&audio.planes, audio.format, nb_samples, channels)
    } else {
        let raw = audio.planes.first().map(|p| p.buffer.data()).unwrap_or(&[]);
        samples_to_f32(raw, audio.format, nb_samples, channels)
    };

    let mapped = map_channels(&f32_samples, channels, dst_channels);

    if let Some(rs) = resampler {
        rs.process(&mapped)
    } else {
        Ok(mapped)
    }
}

fn planar_to_f32(
    planes: &[FramePlane],
    format: SampleFormat,
    nb_samples: usize,
    channels: usize,
) -> Vec<f32> {
    let bps = format.bytes_per_sample();
    let mut out = Vec::with_capacity(nb_samples * channels);

    for s in 0..nb_samples {
        for ch in 0..channels {
            if ch >= planes.len() {
                out.push(0.0);
                continue;
            }
            let data = planes[ch].buffer.data();
            let offset = s * bps;
            if offset + bps > data.len() {
                out.push(0.0);
                continue;
            }
            out.push(match format {
                SampleFormat::U8p => (data[offset] as f32 - 128.0) / 128.0,
                SampleFormat::S16p => {
                    i16::from_ne_bytes([data[offset], data[offset + 1]]) as f32 / 32768.0
                }
                SampleFormat::S32p => {
                    i32::from_ne_bytes([
                        data[offset],
                        data[offset + 1],
                        data[offset + 2],
                        data[offset + 3],
                    ]) as f32
                        / 2_147_483_648.0
                }
                SampleFormat::Fltp => f32::from_ne_bytes([
                    data[offset],
                    data[offset + 1],
                    data[offset + 2],
                    data[offset + 3],
                ]),
                SampleFormat::Dblp => f64::from_ne_bytes([
                    data[offset],
                    data[offset + 1],
                    data[offset + 2],
                    data[offset + 3],
                    data[offset + 4],
                    data[offset + 5],
                    data[offset + 6],
                    data[offset + 7],
                ]) as f32,
                SampleFormat::S64p => {
                    i64::from_ne_bytes([
                        data[offset],
                        data[offset + 1],
                        data[offset + 2],
                        data[offset + 3],
                        data[offset + 4],
                        data[offset + 5],
                        data[offset + 6],
                        data[offset + 7],
                    ]) as f32
                        / 9_223_372_036_854_775_808.0
                }
                _ => 0.0,
            });
        }
    }
    out
}

fn samples_to_f32(
    data: &[u8],
    format: SampleFormat,
    nb_samples: usize,
    channels: usize,
) -> Vec<f32> {
    let total = nb_samples * channels;
    let mut out = Vec::with_capacity(total);

    match format {
        SampleFormat::U8 => {
            for &b in data.iter().take(total) {
                out.push((b as f32 - 128.0) / 128.0);
            }
        }
        SampleFormat::S16 => {
            for chunk in data.chunks_exact(2).take(total) {
                let s = i16::from_ne_bytes([chunk[0], chunk[1]]);
                out.push(s as f32 / 32768.0);
            }
        }
        SampleFormat::S32 => {
            for chunk in data.chunks_exact(4).take(total) {
                let s = i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(s as f32 / 2_147_483_648.0);
            }
        }
        SampleFormat::Flt => {
            for chunk in data.chunks_exact(4).take(total) {
                out.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        SampleFormat::Dbl => {
            for chunk in data.chunks_exact(8).take(total) {
                let d = f64::from_ne_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(d as f32);
            }
        }
        SampleFormat::S64 => {
            for chunk in data.chunks_exact(8).take(total) {
                let s = i64::from_ne_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(s as f32 / 9_223_372_036_854_775_808.0);
            }
        }
        _ => {
            // Unsupported packed format: output silence.
            out.resize(total, 0.0);
        }
    }

    out
}

fn map_channels(samples: &[f32], src_ch: usize, dst_ch: usize) -> Vec<f32> {
    if src_ch == dst_ch || src_ch == 0 || dst_ch == 0 {
        return samples.to_vec();
    }

    let frames = samples.len() / src_ch;
    let mut out = Vec::with_capacity(frames * dst_ch);

    // Standard sqrt(2)/2 mixing coefficient (ITU-R BS.775).
    const MIX: f32 = std::f32::consts::FRAC_1_SQRT_2;

    for f in 0..frames {
        let s = f * src_ch;
        if src_ch == 1 && dst_ch == 2 {
            out.push(samples[s]);
            out.push(samples[s]);
        } else if src_ch == 6 && dst_ch == 2 {
            let fl = samples[s];
            let fr = samples[s + 1];
            let c = samples[s + 2];
            let sl = samples[s + 4];
            let sr = samples[s + 5];
            out.push(fl + MIX * c + MIX * sl);
            out.push(fr + MIX * c + MIX * sr);
        } else if src_ch > dst_ch {
            for c in 0..dst_ch {
                out.push(samples[s + c]);
            }
        } else {
            for c in 0..dst_ch {
                if c < src_ch {
                    out.push(samples[s + c]);
                } else {
                    out.push(0.0);
                }
            }
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Audio output: volume, mute and device selection
// ---------------------------------------------------------------------------

/// Largest linear gain reachable with the volume keys (200%).
const MAX_GAIN: f32 = 2.0;

/// Map a `--volume` percentage to a linear gain.
///
/// The CLI restricts the value to 0..=100, but the mapping clamps anyway so a
/// bogus value can never produce a negative or absurd gain.
fn volume_percent_to_gain(percent: f32) -> f32 {
    (percent / 100.0).clamp(0.0, MAX_GAIN)
}

/// Apply the volume state to decoded samples in place.
///
/// `gain` is a linear multiplier (1.0 = unity), clamped to `0..=MAX_GAIN`.
/// `muted` forces silence regardless of `gain`. Samples are clamped to the
/// nominal f32 audio range so a gain above 1.0 clips instead of wrapping.
fn apply_gain(samples: &mut [f32], gain: f32, muted: bool) {
    let gain = if muted {
        0.0
    } else {
        gain.clamp(0.0, MAX_GAIN)
    };
    for sample in samples {
        *sample = (*sample * gain).clamp(-1.0, 1.0);
    }
}

/// Print every output device of the default host, marking the default one.
fn list_audio_devices() -> oxmpeg_core::Result<()> {
    let host = cpal::default_host();
    let default_name = host
        .default_output_device()
        .and_then(|d| d.description().ok())
        .map(|desc| desc.name().to_string());
    let devices = host
        .output_devices()
        .map_err(|e| Error::Other(format!("audio devices: {e}")))?;
    let mut found = false;
    for device in devices {
        if let Ok(desc) = device.description() {
            found = true;
            let name = desc.name();
            let marker = if default_name.as_deref() == Some(name) {
                " (default)"
            } else {
                ""
            };
            println!("{name}{marker}");
        }
    }
    if !found {
        println!("(no audio output devices)");
    }
    Ok(())
}

/// Resolve the output device: the default one, or the first whose name
/// contains `want` case-insensitively.
fn select_output_device(
    host: &cpal::Host,
    want: Option<&str>,
) -> oxmpeg_core::Result<cpal::Device> {
    let Some(want) = want else {
        return host
            .default_output_device()
            .ok_or(Error::Other("no audio output device".into()));
    };
    let needle = want.to_lowercase();
    let mut names = Vec::new();
    let devices = host
        .output_devices()
        .map_err(|e| Error::Other(format!("audio devices: {e}")))?;
    for device in devices {
        let Ok(desc) = device.description() else {
            continue;
        };
        let name = desc.name();
        if name.to_lowercase().contains(&needle) {
            eprintln!("Using audio device: {name}");
            return Ok(device);
        }
        names.push(name.to_string());
    }
    Err(Error::Other(format!(
        "no audio output device matching {want:?} (available: {})",
        if names.is_empty() {
            "none".to_string()
        } else {
            names.join(", ")
        }
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hevc_decoder_selection_prefers_complete_oxideav_decoder() {
        use oxmpeg_codec::registry::{find_decoder, find_decoder_by_name};
        use oxmpeg_core::codec_id::CodecId;

        // Issue #44: oxmpeg-play links both HEVC decoders, so the winner must be
        // decided by explicit registration priority, never by link order.
        let native = find_decoder_by_name("hevc").expect("native HEVC decoder linked");
        let oxideav =
            find_decoder_by_name("hevc_oxideav").expect("complete oxideav HEVC decoder linked");
        assert!(
            oxideav.descriptor().priority > native.descriptor().priority,
            "hevc_oxideav ({}) must outrank native hevc ({})",
            oxideav.descriptor().priority,
            native.descriptor().priority,
        );

        let selected = find_decoder(CodecId::Hevc).expect("HEVC decoder registered");
        assert_eq!(selected.descriptor().name, "hevc_oxideav");
    }

    #[test]
    fn byte_seek_target_uses_bitrate_and_clamps() {
        // 8 MB over 8 s is 1 MB/s, matching ffplay's bit_rate/8 increment.
        let bs = ByteSeek {
            size: 8_000_000,
            duration: 8.0,
            pos: 4_000_000,
        };
        assert_eq!(bs.target(1.0), 5_000_000);
        assert_eq!(bs.target(-10.0), 0);
        assert_eq!(bs.target(10.0), 8_000_000);

        // Unknown duration: ffplay's 180 kB/s fallback.
        let bs = ByteSeek {
            size: 8_000_000,
            duration: 0.0,
            pos: 0,
        };
        assert_eq!(bs.target(1.0), 180_000);
    }

    #[test]
    fn volume_percent_maps_to_gain_with_clamping() {
        assert_eq!(volume_percent_to_gain(0.0), 0.0);
        assert_eq!(volume_percent_to_gain(50.0), 0.5);
        assert_eq!(volume_percent_to_gain(100.0), 1.0);
        // Defensive clamp: never negative, never above the hotkey ceiling.
        assert_eq!(volume_percent_to_gain(-10.0), 0.0);
        assert_eq!(volume_percent_to_gain(250.0), MAX_GAIN);
    }

    #[test]
    fn apply_gain_handles_boundaries_and_clamping() {
        // 0% is silence.
        let mut samples = [0.5, -0.5, 0.0];
        apply_gain(&mut samples, 0.0, false);
        assert_eq!(samples, [0.0, 0.0, 0.0]);

        // 100% is unity.
        let mut samples = [0.5, -0.5, 0.25];
        apply_gain(&mut samples, 1.0, false);
        assert_eq!(samples, [0.5, -0.5, 0.25]);

        // Gain above the ceiling is clamped to MAX_GAIN and clips.
        let mut samples = [0.75, -0.75];
        apply_gain(&mut samples, 10.0, false);
        assert_eq!(samples, [1.0, -1.0]);

        // Negative gain clamps to silence.
        let mut samples = [0.5];
        apply_gain(&mut samples, -1.0, false);
        assert_eq!(samples, [0.0]);

        // Out-of-range samples are clipped even at unity.
        let mut samples = [1.5, -1.5];
        apply_gain(&mut samples, 1.0, false);
        assert_eq!(samples, [1.0, -1.0]);
    }

    #[test]
    fn mute_forces_silence_regardless_of_gain() {
        let mut samples = [0.5, -0.5];
        apply_gain(&mut samples, 1.0, true);
        assert_eq!(samples, [0.0, 0.0]);

        let mut samples = [0.5];
        apply_gain(&mut samples, MAX_GAIN, true);
        assert_eq!(samples, [0.0]);
    }

    #[test]
    fn present_mode_prefers_mailbox_then_fifo_then_immediate() {
        use wgpu::PresentMode;
        // Wayland/Vulkan surface from the crash report: no Immediate.
        assert_eq!(
            choose_present_mode(&[PresentMode::Mailbox, PresentMode::Fifo]),
            PresentMode::Mailbox
        );
        assert_eq!(choose_present_mode(&[PresentMode::Fifo]), PresentMode::Fifo);
        assert_eq!(
            choose_present_mode(&[PresentMode::Immediate, PresentMode::Mailbox]),
            PresentMode::Mailbox
        );
        assert_eq!(
            choose_present_mode(&[PresentMode::Immediate]),
            PresentMode::Immediate
        );
        assert_eq!(
            choose_present_mode(&[
                PresentMode::AutoVsync,
                PresentMode::AutoNoVsync,
                PresentMode::Fifo,
                PresentMode::FifoRelaxed,
                PresentMode::Immediate,
                PresentMode::Mailbox,
            ]),
            PresentMode::Mailbox
        );
    }

    #[test]
    fn present_mode_falls_back_without_panicking() {
        use wgpu::PresentMode;
        // Empty capability list: Fifo is the guaranteed mode.
        assert_eq!(choose_present_mode(&[]), PresentMode::Fifo);
        // No preferred mode advertised: take the first supported one.
        assert_eq!(
            choose_present_mode(&[PresentMode::FifoRelaxed]),
            PresentMode::FifoRelaxed
        );
        assert_eq!(
            choose_present_mode(&[PresentMode::AutoVsync]),
            PresentMode::AutoVsync
        );
    }

    #[test]
    fn alpha_mode_uses_first_supported_or_auto() {
        use wgpu::CompositeAlphaMode;
        assert_eq!(
            choose_alpha_mode(&[CompositeAlphaMode::Opaque, CompositeAlphaMode::Inherit]),
            CompositeAlphaMode::Opaque
        );
        assert_eq!(choose_alpha_mode(&[]), CompositeAlphaMode::Auto);
    }

    #[test]
    fn bitmap_subtitle_frames_are_detected_and_cropped() {
        use oxmpeg_core::buffer::Buffer;
        use oxmpeg_core::frame::FrameData;

        let rgba_frame = |pixels: &[u8], width: u32, height: u32| {
            let mut frame = Frame::new_video(width, height, PixelFormat::Rgba);
            if let FrameData::Video(v) = &mut frame.data {
                v.planes = vec![FramePlane {
                    buffer: Buffer::from_slice(pixels),
                    offset: 0,
                    linesize: width as usize * 4,
                }];
            }
            frame
        };

        // A 2x1 opaque block at (1, 0) on a 4x2 canvas.
        let mut canvas = vec![0u8; 4 * 2 * 4];
        for x in 1..3 {
            canvas[x * 4..x * 4 + 4].copy_from_slice(&[255, 0, 0, 255]);
        }
        let frame = rgba_frame(&canvas, 4, 2);
        assert!(is_bitmap_frame(&frame));
        let overlay = bitmap_overlay(&frame)
            .expect("well-formed frame")
            .expect("painted canvas");
        assert_eq!((overlay.width, overlay.height), (2, 1));
        assert_eq!((overlay.canvas_x, overlay.canvas_y), (1, 0));

        // A fully transparent canvas is a valid erase, not a malformed frame.
        let frame = rgba_frame(&[0u8; 4 * 2 * 4], 4, 2);
        assert_eq!(bitmap_overlay(&frame), Some(None));

        // Text carriers are not bitmap frames.
        let frame = Frame::new_video(0, 0, PixelFormat::None);
        assert!(!is_bitmap_frame(&frame));
    }

    #[derive(Clone, Default)]
    struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for SharedBuffer {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn captured_with_filter(filter: &str) -> String {
        let buffer = SharedBuffer::default();
        let writer = buffer.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
            .with_target(true)
            .with_writer(move || writer.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            tracing::info!(present_mode = "Mailbox", "configured wgpu surface");
        });
        String::from_utf8(buffer.0.lock().unwrap().clone()).unwrap()
    }

    #[test]
    fn fmt_subscriber_emits_info_only_when_filter_allows_it() {
        let captured = captured_with_filter("info");
        assert!(captured.contains("configured wgpu surface"), "{captured}");
        assert!(captured.contains("Mailbox"), "{captured}");
        // The default level in `init_tracing` is `warn`, which drops info.
        assert!(captured_with_filter("warn").is_empty());
    }
}
