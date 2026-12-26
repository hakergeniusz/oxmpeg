#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use gpui::{
    App, Bounds, Context, ExternalPaths, FontWeight, PathPromptOptions, Render, SharedString,
    TitlebarOptions, Window, WindowBounds, WindowOptions, div, prelude::*, px, rgb, size,
};
use gpui_platform::application;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_format::context::InputContext;

// Ensure inventory demuxer registrations are linked into the binary.
use oxmpeg_format_avi_demux as _;
use oxmpeg_format_flac as _;
use oxmpeg_format_flv_demux as _;
use oxmpeg_format_mp3_demux as _;
use oxmpeg_format_mp4 as _;
use oxmpeg_format_mpegts_demux as _;
use oxmpeg_format_ogg as _;
use oxmpeg_format_wav as _;
use oxmpeg_format_webm as _;

struct MediaInfoWindow {
    file_label: SharedString,
    lines: Vec<SharedString>,
    is_error: bool,
}

impl MediaInfoWindow {
    fn new(initial_path: Option<PathBuf>, cx: &mut Context<Self>) -> Self {
        let mut window = Self {
            file_label: "No file selected".into(),
            lines: vec!["Click \"Open media file...\" or drop a media file here.".into()],
            is_error: false,
        };
        if let Some(path) = initial_path {
            window.start_probe(path, cx);
        }
        window
    }

    fn start_probe(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.file_label = path.display().to_string().into();
        self.lines = vec!["Probing...".into()];
        self.is_error = false;
        cx.notify();

        let task = cx
            .background_executor()
            .spawn(async move { probe_file(&path) });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                this.is_error = result.is_err();
                this.lines = match result {
                    Ok(lines) => lines.into_iter().map(SharedString::from).collect(),
                    Err(err) => vec![err.into()],
                };
                cx.notify();
            });
        })
        .detach();
    }

    fn open_file_dialog(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Open".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await
                && let Some(path) = paths.into_iter().next()
            {
                let _ = this.update(cx, |this, cx| this.start_probe(path, cx));
            }
        })
        .detach();
    }
}

impl Render for MediaInfoWindow {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .size_full()
            .p_4()
            .gap_3()
            .bg(rgb(0x181825))
            .text_color(rgb(0xcdd6f4))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                if let Some(path) = paths.paths().first() {
                    this.start_probe(path.clone(), cx);
                }
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_2xl()
                            .font_weight(FontWeight::BOLD)
                            .child("oxmpeg"),
                    )
                    .child(
                        div()
                            .id("open-file")
                            .cursor_pointer()
                            .px_4()
                            .py_2()
                            .rounded_md()
                            .bg(rgb(0x89b4fa))
                            .text_color(rgb(0x11111b))
                            .hover(|style| style.bg(rgb(0xb4befe)))
                            .on_click(cx.listener(|this, _, _, cx| this.open_file_dialog(cx)))
                            .child("Open media file..."),
                    ),
            )
            .child(div().text_sm().text_color(rgb(0x9399b2)).child(
                "Open a file, pass one as a command-line argument, or drag one into the window.",
            ))
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(0xa6adc8))
                    .child(self.file_label.clone()),
            )
            .child(
                div()
                    .id("media-info")
                    .flex_1()
                    .w_full()
                    .p_3()
                    .gap_1()
                    .flex()
                    .flex_col()
                    .overflow_y_scroll()
                    .rounded_md()
                    .bg(rgb(0x11111b))
                    .border_1()
                    .border_color(rgb(0x313244))
                    .text_color(if self.is_error {
                        rgb(0xf38ba8)
                    } else {
                        rgb(0xcdd6f4)
                    })
                    .children(self.lines.iter().cloned().map(|line| div().child(line))),
            )
    }
}

fn duration_us(ctx: &InputContext) -> i64 {
    let stream_max = ctx
        .streams
        .iter()
        .filter(|s| s.duration > 0 && s.time_base.num > 0 && s.time_base.den > 0)
        .map(|s| rescale_q(s.duration, s.time_base, Rational::new(1, 1_000_000)))
        .max()
        .unwrap_or(0);
    ctx.duration.max(stream_max)
}

fn format_duration(us: i64) -> String {
    if us <= 0 {
        return "unknown".to_owned();
    }
    let total_ms = us / 1_000;
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms / 60_000) % 60;
    let seconds = (total_ms / 1_000) % 60;
    let millis = total_ms % 1_000;
    format!(
        "{hours:02}:{minutes:02}:{seconds:02}.{millis:03} ({:.3} s)",
        us as f64 / 1e6
    )
}

fn probe_file(path: &Path) -> Result<Vec<String>, String> {
    let path_str = path
        .to_str()
        .ok_or_else(|| "File path is not valid UTF-8".to_owned())?;
    let mut ctx = InputContext::open(path_str).map_err(|e| format!("Failed to open file: {e}"))?;
    ctx.find_stream_info()
        .map_err(|e| format!("Failed to probe streams: {e}"))?;

    let mut lines = Vec::new();
    let format_label = match oxmpeg_format::registry::find_demuxer_by_name(ctx.format_name()) {
        Some(factory) if factory.descriptor().long_name != ctx.format_name() => {
            format!("{} ({})", ctx.format_name(), factory.descriptor().long_name)
        }
        _ => ctx.format_name().to_owned(),
    };
    lines.push(format!("Format: {format_label}"));
    lines.push(format!("Duration: {}", format_duration(duration_us(&ctx))));
    lines.push(format!("Streams ({}):", ctx.streams.len()));
    for stream in &ctx.streams {
        let cp = &stream.codec_params;
        let details = match cp.media_type {
            oxmpeg_core::media_type::MediaType::Video if cp.width > 0 && cp.height > 0 => {
                format!("{}x{}", cp.width, cp.height)
            }
            oxmpeg_core::media_type::MediaType::Audio if cp.sample_rate > 0 => {
                format!(
                    "{} Hz, {} ch",
                    cp.sample_rate, cp.channel_layout.nb_channels
                )
            }
            _ => String::new(),
        };
        lines.push(format!(
            "  #{}  {:<10}  {:<18} {}",
            stream.index,
            cp.media_type.to_string(),
            cp.codec_id.name(),
            details
        ));
    }
    let _ = ctx.close();
    Ok(lines)
}

fn main() {
    let initial_path = std::env::args_os().nth(1).map(PathBuf::from);
    application().run(move |cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(900.), px(600.)), cx);
        cx.open_window(
            WindowOptions {
                focus: true,
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("oxmpeg".into()),
                    ..Default::default()
                }),
                ..Default::default()
            },
            move |_, cx| cx.new(|cx| MediaInfoWindow::new(initial_path.clone(), cx)),
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_formatting_handles_unknown_and_known_values() {
        assert_eq!(format_duration(0), "unknown");
        assert_eq!(format_duration(3_723_456_000), "01:02:03.456 (3723.456 s)");
    }

    #[test]
    fn probe_missing_file_reports_error() {
        let err = probe_file(Path::new("/nonexistent/oxmpeg-gui-missing.mp4"))
            .expect_err("missing file must fail");
        assert!(err.starts_with("Failed to open file:"), "{err}");
    }

    #[test]
    fn probe_pcm_wav_reports_format_duration_and_stream() {
        let data_len: u32 = 1_600;
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&8_000u32.to_le_bytes());
        wav.extend_from_slice(&16_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        wav.resize(wav.len() + data_len as usize, 0);

        let path = std::env::temp_dir().join(format!("oxmpeg-gui-test-{}.wav", std::process::id()));
        std::fs::write(&path, wav).expect("write temp wav");
        let result = probe_file(&path);
        let _ = std::fs::remove_file(&path);

        let lines = result.expect("probe generated wav");
        assert!(lines[0].starts_with("Format: wav"), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("(0.100 s)")), "{lines:?}");
        assert!(
            lines
                .iter()
                .any(|l| l.contains("audio") && l.contains("8000 Hz")),
            "{lines:?}"
        );
    }
}
