//! Headless preview adapter around the real Phira / prpr renderer.
//!
//! prpr was written around a game loop.  This binary keeps that renderer but
//! drives its time manually through `GameScene::render`, reads the offscreen
//! frame back and exposes a tiny loopback HTTP API for the DSH preview panel.

use anyhow::{anyhow, Context, Result};
use image::{ImageEncoder, RgbaImage};
use macroquad::prelude::*;
use macroquad::window::get_internal_gl;
use prpr::config::{Config, Mods};
use prpr::core::{clear_pick_boxes, internal_id, PickBox, BOLD_FONT, PGR_FONT, PICK_BOXES};
use prpr::ext::SafeTexture;
use prpr::fs::FileSystem;
use prpr::info::{ChartFormat, ChartInfo};
use prpr::scene::{GameMode, GameScene, LoadingScene, Scene};
use prpr::time::TimeManager;
use prpr::ui::{FontArc, TextPainter, Ui};
use serde_json::{json, Value};
use std::any::Any;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// Ask the Windows hybrid-graphics drivers to put this process on the discrete
// GPU.  NVIDIA honours the exported NvOptimusEnablement dword, AMD honours
// AmdPowerXpressRequestHighPerformance.  Without these, an OpenGL context
// created by a normal process is usually assigned to the integrated GPU.
#[cfg(windows)]
#[used]
#[no_mangle]
pub static NvOptimusEnablement: u32 = 1;
#[cfg(windows)]
#[used]
#[no_mangle]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

#[derive(Debug, Clone)]
struct Args {
    dir: PathBuf,
    assets: PathBuf,
    ready_file: PathBuf,
    token: String,
    width: u32,
    height: u32,
    duration: Option<f64>,
}

fn parse_args() -> Result<Args> {
    let mut values = HashMap::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            continue;
        }
        let value = args.next().ok_or_else(|| anyhow!("missing value for {arg}"))?;
        values.insert(arg, value);
    }
    let take = |key: &str| values.get(key).cloned();
    Ok(Args {
        dir: PathBuf::from(take("--dir").context("--dir is required")?),
        assets: PathBuf::from(take("--assets").context("--assets is required")?),
        ready_file: PathBuf::from(take("--ready-file").context("--ready-file is required")?),
        token: take("--token").context("--token is required")?,
        width: take("--width").and_then(|it| it.parse().ok()).unwrap_or(960),
        height: take("--height").and_then(|it| it.parse().ok()).unwrap_or(540),
        duration: take("--duration").and_then(|it| it.parse().ok()),
    })
}

fn window_conf() -> Conf {
    Conf {
        window_title: "Phira preview engine".to_owned(),
        window_width: 320,
        window_height: 180,
        window_resizable: false,
        high_dpi: false,
        headless: true,
        ..Default::default()
    }
}

#[macroquad::main(window_conf)]
async fn main() -> Result<()> {
    let args = match parse_args() {
        Ok(value) => value,
        Err(err) => {
            eprintln!("PREVIEW_ENGINE_ERROR: {err:#}");
            return Err(err);
        }
    };
    set_pc_assets_folder(args.assets.to_str().unwrap());
    match run(args).await {
        Ok(()) => Ok(()),
        Err(err) => {
            eprintln!("PREVIEW_ENGINE_ERROR: {err:#}");
            Err(err)
        }
    }
}

/// Local filesystem without `tokio::spawn_blocking`: macroquad's main-loop
/// executor does not support foreign wakers.  All chart staging files are
/// small and already in the OS page cache, so synchronous reads are ideal.
#[derive(Clone)]
struct LocalFs(PathBuf);

#[async_trait::async_trait]
impl FileSystem for LocalFs {
    async fn load_file(&mut self, path: &str) -> Result<Vec<u8>> {
        Ok(std::fs::read(self.0.join(path))?)
    }

    async fn exists(&mut self, path: &str) -> Result<bool> {
        Ok(self.0.join(path).is_file())
    }

    fn list_root(&self) -> Result<Vec<String>> {
        Ok(std::fs::read_dir(&self.0)?
            .filter_map(|it| it.ok()?.file_name().into_string().ok())
            .collect())
    }

    fn clone_box(&self) -> Box<dyn FileSystem> {
        Box::new(self.clone())
    }

    fn as_any(&mut self) -> &mut dyn Any {
        self
    }
}

fn read_info(text: &str) -> Result<ChartInfo> {
    let value = serde_json::from_str::<Value>(text)?;
    let meta = value.get("META").cloned().unwrap_or_default();
    let get_str = |k: &str, fallback: &str| {
        meta.get(k)
            .and_then(|v| v.as_str())
            .unwrap_or(fallback)
            .to_owned()
    };
    let level = match meta.get("level") {
        Some(v) if v.is_string() => v.as_str().unwrap().to_owned(),
        Some(v) if v.is_number() => format!("Lv.{}", v),
        _ => "Lv.?".to_owned(),
    };
    let version = meta
        .get("RPEVersion")
        .and_then(|v| v.as_i64())
        .unwrap_or(150);
    Ok(ChartInfo {
        id: meta.get("id").and_then(|v| v.as_i64()).map(|v| v as i32),
        name: get_str("name", "Untitled"),
        difficulty: 0.0,
        level,
        charter: get_str("charter", ""),
        composer: get_str("composer", ""),
        illustrator: get_str("illustrator", ""),
        chart: "chart.json".to_owned(),
        format: Some(ChartFormat::Rpe),
        music: "audio.wav".to_owned(),
        illustration: "background.png".to_owned(),
        use_rpe_170_speed: Some(version >= 170),
        ..Default::default()
    })
}

fn duration_from_chart(game: &GameScene, fallback: Option<f64>) -> f64 {
    let mut end = 0.0_f64;
    for line in &game.chart.lines {
        for note in &line.notes {
            end = end.max(note.time);
            if let prpr::core::NoteKind::Hold { end_time, .. } = note.kind {
                end = end.max(end_time);
            }
        }
    }
    // For staged pez packages the real music may outlast the chart.  The
    // preview timeline is prpr's `res.time` (= music time - offset), so the
    // usable span of the audio is `track_length - total_offset`.
    let total_offset = (game.chart.offset + game.res.info.offset) as f64;
    let music_span = (game.res.track_length - total_offset).max(0.0);
    let computed = end.max(music_span) + 1.5;
    match fallback {
        Some(value) if value.is_finite() && value > 0.0 => value.max(computed.max(1.0)),
        _ => computed.max(1.0),
    }
}

struct Shared {
    token: String,
    meta: String,
    boxes: Mutex<Vec<PickBox>>,
    last_time: Mutex<f64>,
    gpu: GpuInfo,
    timing: Mutex<FrameTiming>,
}

#[derive(Clone, Default, serde::Serialize)]
struct GpuInfo {
    vendor: String,
    renderer: String,
    version: String,
}

#[derive(Clone, Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct FrameTiming {
    total_ms: f64,
    scene_ms: f64,
    readback_ms: f64,
    encode_ms: f64,
    bytes: usize,
    png: bool,
}

fn gl_string(name: u32) -> String {
    unsafe {
        let ptr = miniquad::gl::glGetString(name);
        if ptr.is_null() {
            return String::new();
        }
        std::ffi::CStr::from_ptr(ptr as *const std::ffi::c_char)
            .to_string_lossy()
            .trim()
            .to_owned()
    }
}

struct FrameCommand {
    time: f64,
    png: bool,
    reply: SyncSender<Result<(Vec<u8>, f64), String>>,
}

#[derive(Default)]
struct ParsedRequest {
    path: String,
    query: HashMap<String, String>,
}

fn parse_request(head: &str) -> Option<ParsedRequest> {
    let first = head.lines().next()?;
    let mut parts = first.split_whitespace();
    let _method = parts.next()?;
    let target = parts.next()?;
    let (path, query) = match target.split_once('?') {
        Some((path, query)) => (path, query),
        None => (target, ""),
    };
    let mut parsed = ParsedRequest {
        path: path.to_owned(),
        ..Default::default()
    };
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        parsed.query.insert(url_decode(key), url_decode(value));
    }
    Some(parsed)
}

fn url_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let high = (bytes[i + 1] as char).to_digit(16);
                let low = (bytes[i + 2] as char).to_digit(16);
                if let (Some(high), Some(low)) = (high, low) {
                    out.push((high * 16 + low) as u8);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn response(status: &str, content_type: &str, body: &[u8]) -> Vec<u8> {
    let mut head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    head.extend_from_slice(body);
    head
}

fn respond_json(stream: &mut TcpStream, status: &str, value: &Value) {
    let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{\"ok\":false}".to_vec());
    let _ = stream.write_all(&response(status, "application/json; charset=utf-8", &body));
}

fn handle_client(mut stream: TcpStream, shared: Arc<Shared>, tx: SyncSender<FrameCommand>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 2048];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&buf[..n]);
                if raw.windows(4).any(|w| w == b"\r\n\r\n") || raw.len() > 32768 {
                    break;
                }
            }
            Err(_) => return,
        }
    }
    let head = String::from_utf8_lossy(&raw);
    let Some(req) = parse_request(&head) else {
        let _ = stream.write_all(&response("400 Bad Request", "text/plain", b"bad request"));
        return;
    };
    if head.starts_with("OPTIONS ") {
        let _ = stream.write_all(&response("204 No Content", "text/plain", b""));
        return;
    }
    if req.query.get("token").map(String::as_str) != Some(shared.token.as_str()) {
        respond_json(&mut stream, "403 Forbidden", &json!({"ok": false, "error": "bad token"}));
        return;
    }
    match req.path.as_str() {
        "/health" | "/stats" => {
            let timing = shared.timing.lock().unwrap().clone();
            respond_json(
                &mut stream,
                "200 OK",
                &json!({"ok": true, "gpu": &shared.gpu, "timing": timing, "lastTime": *shared.last_time.lock().unwrap()}),
            );
        }
        "/meta" => {
            let body = shared.meta.as_bytes();
            let _ = stream.write_all(&response("200 OK", "application/json; charset=utf-8", body));
        }
        "/layout" => {
            let boxes = shared.boxes.lock().unwrap().clone();
            let last_time = *shared.last_time.lock().unwrap();
            respond_json(&mut stream, "200 OK", &json!({"ok": true, "time": last_time, "boxes": boxes}));
        }
        "/pick" => {
            let x: f32 = req.query.get("x").and_then(|it| it.parse().ok()).unwrap_or(-1.0);
            let y: f32 = req.query.get("y").and_then(|it| it.parse().ok()).unwrap_or(-1.0);
            let boxes = shared.boxes.lock().unwrap().clone();
            respond_json(&mut stream, "200 OK", &json!({"ok": true, "hit": pick_at(&boxes, x, y)}));
        }
        "/frame" => {
            let time: f64 = req.query.get("t").and_then(|it| it.parse().ok()).unwrap_or(f64::NAN);
            if !time.is_finite() {
                respond_json(&mut stream, "400 Bad Request", &json!({"ok": false, "error": "t must be a finite number"}));
                return;
            }
            let png = req.query.get("format").map(|it| it == "png").unwrap_or(false);
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if tx.send(FrameCommand { time, png, reply: reply_tx }).is_err() {
                respond_json(&mut stream, "503 Service Unavailable", &json!({"ok": false, "error": "renderer stopped"}));
                return;
            }
            match reply_rx.recv_timeout(Duration::from_secs(90)) {
                Ok(Ok((body, _))) => {
                    let content_type = if png { "image/png" } else { "image/jpeg" };
                    let _ = stream.write_all(&response("200 OK", content_type, &body));
                }
                Ok(Err(err)) => respond_json(&mut stream, "500 Internal Server Error", &json!({"ok": false, "error": err})),
                Err(_) => respond_json(&mut stream, "504 Gateway Timeout", &json!({"ok": false, "error": "render timed out"})),
            }
        }
        _ => respond_json(&mut stream, "404 Not Found", &json!({"ok": false, "error": "not found"})),
    }
}

fn pick_at(boxes: &[PickBox], nx: f32, ny: f32) -> Option<Value> {
    // Boxes and the pointer both use normalised image coordinates (0..1,
    // top-left origin).
    let x = nx;
    let y = ny;
    let mut notes: Vec<&PickBox> = Vec::new();
    let mut lines: Vec<&PickBox> = Vec::new();
    for b in boxes {
        if x >= b.x0 - 0.006 && x <= b.x1 + 0.006 && y >= b.y0 - 0.006 && y <= b.y1 + 0.006 {
            if b.kind == 1 {
                notes.push(b);
            } else {
                lines.push(b);
            }
        }
    }
    let pick = notes
        .iter()
        .min_by(|a, b| {
            let area_a = (a.x1 - a.x0) * (a.y1 - a.y0);
            let area_b = (b.x1 - b.x0) * (b.y1 - b.y0);
            area_a.total_cmp(&area_b)
        })
        .copied()
        .or_else(|| lines.last().copied())?;
    let box_value = json!({"x0": pick.x0, "y0": pick.y0, "x1": pick.x1, "y1": pick.y1});
    Some(match pick.kind {
        1 => json!({"kind": "note", "line": pick.line, "note": pick.note, "box": box_value}),
        _ => json!({"kind": "line", "line": pick.line, "box": box_value}),
    })
}

fn encode_frame(pixels: &[u8], width: u32, height: u32, png: bool) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    if png {
        let mut image = RgbaImage::from_raw(width, height, pixels.to_vec()).ok_or_else(|| anyhow!("bad frame buffer"))?;
        image::imageops::flip_vertical_in_place(&mut image);
        image::codecs::png::PngEncoder::new(&mut out).write_image(
            image.as_raw(),
            width,
            height,
            image::ExtendedColorType::Rgba8,
        )?;
    } else {
        // The per-frame hot path: fuse the GL readback's bottom-up RGBA rows
        // into top-down tightly packed RGB without the extra RgbaImage copy,
        // row swap and DynamicImage conversion of the old implementation.
        let w = width as usize;
        let h = height as usize;
        if pixels.len() != w * h * 4 {
            return Err(anyhow!("bad frame buffer"));
        }
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            let src = &pixels[(h - 1 - y) * w * 4..(h - y) * w * 4];
            let dst = &mut rgb[y * w * 3..(y + 1) * w * 3];
            for (pixel, target) in src.chunks_exact(4).zip(dst.chunks_exact_mut(3)) {
                target[0] = pixel[0];
                target[1] = pixel[1];
                target[2] = pixel[2];
            }
        }
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 86);
        encoder.encode(&rgb, width, height, image::ExtendedColorType::Rgb8)?;
    }
    Ok(out)
}

async fn run(args: Args) -> Result<()> {
    let w = args.width;
    let h = args.height;
    let mut fs: Box<dyn FileSystem> = Box::new(LocalFs(args.dir.clone()));
    // A pez package (or any staged package with info.yml) uses Phira's own
    // serde_yaml ChartInfo as the authoritative metadata source.  Plain
    // RPEJSON charts keep the synthesized ChartInfo from their META block.
    let info = if fs.exists("info.yml").await.unwrap_or(false) {
        let mut info = prpr::fs::load_info(fs.as_mut()).await.context("failed to parse staged info.yml")?;
        if info.chart.trim().is_empty() {
            info.chart = "chart.json".to_owned();
        }
        info
    } else {
        let chart_text = String::from_utf8(fs.load_file("chart.json").await?)?;
        read_info(&chart_text)?
    };
    let illustration_name = if info.illustration.trim().is_empty() {
        "background.png".to_owned()
    } else {
        info.illustration.clone()
    };

    let (illustration, background, _color) = match LoadingScene::load(fs.as_mut(), &illustration_name).await {
        Ok(value) => value,
        Err(err) => {
            eprintln!("[preview] background fallback: {err:#}");
            let fallback: SafeTexture = image::load_from_memory(include_bytes!("../../assets/abstract.jpg"))?.into();
            (fallback.clone(), fallback, WHITE)
        }
    };

    let mut config = Config::default();
    config.mods = Mods::AUTOPLAY;
    config.interactive = false;
    config.particle = false;
    config.fxaa = false;
    config.sample_count = 1;
    config.aspect_ratio = Some(w as f32 / h as f32);

    let first_attempt = GameScene::new(
        GameMode::View,
        info.clone(),
        config.clone(),
        fs,
        None,
        background.clone(),
        illustration.clone(),
        None,
        None,
        None,
    )
    .await;
    // A pez may declare an audio file that prpr's decoder cannot open (or a
    // malformed test fixture).  The chart and its artwork are still useful, so
    // retry once with the host-provided silent WAV instead of failing the whole
    // preview.  The flag lets the host hide a broken audio badge.
    let (mut game, audio_fallback) = match first_attempt {
        Ok(game) => (game, false),
        Err(first_error) => {
            eprintln!("[preview] music fallback after unable to create scene: {first_error:#}");
            let mut fallback_info = info;
            fallback_info.music = "__phira_preview_silence.wav".to_owned();
            let fallback_fs: Box<dyn FileSystem> = Box::new(LocalFs(args.dir.clone()));
            let game = GameScene::new(
                GameMode::View,
                fallback_info,
                config,
                fallback_fs,
                None,
                background,
                illustration,
                None,
                None,
                None,
            )
            .await
            .context("failed to create Phira game scene (silent audio fallback)")?;
            (game, true)
        }
    };
    game.preview_mode = true;

    let pgr_font = FontArc::try_from_vec(load_file("phigros.ttf").await?)?;
    PGR_FONT.with(move |it| *it.borrow_mut() = Some(TextPainter::new(pgr_font, None)));
    let head = FontArc::try_from_vec(load_file("bold.ttf").await?)?;
    BOLD_FONT.with({
        let head = head.clone();
        move |it| *it.borrow_mut() = Some(TextPainter::new(head, None))
    });
    let mut painter = TextPainter::new(head, None);

    let target = render_target(w, h);
    target.texture.set_filter(FilterMode::Linear);
    let mut tm = TimeManager::default();
    Scene::enter(&mut game, &mut tm, Some(target))?;
    game.music.pause().ok();

    let duration = duration_from_chart(&game, args.duration);
    let gpu = GpuInfo {
        vendor: gl_string(miniquad::gl::GL_VENDOR),
        renderer: gl_string(0x1F01), // GL_RENDERER (not re-exported by this miniquad snapshot)
        version: gl_string(miniquad::gl::GL_VERSION),
    };
    eprintln!("[preview] gpu: {} | {} | {}", gpu.vendor, gpu.renderer, gpu.version);
    let line_count = game.chart.lines.len();
    let mut note_count = 0usize;
    let mut hold_count = 0usize;
    let mut fake_count = 0usize;
    for line in &game.chart.lines {
        for note in &line.notes {
            note_count += 1;
            fake_count += usize::from(note.fake);
            hold_count += usize::from(matches!(note.kind, prpr::core::NoteKind::Hold { .. }));
        }
    }

    let listener = TcpListener::bind(("127.0.0.1", 0)).context("failed to bind preview HTTP listener")?;
    let port = listener.local_addr()?.port();
    let token = args.token.clone();
    let meta = json!({
        "ok": true,
        "renderer": "prpr (Phira)",
        "name": game.res.info.name,
        "level": game.res.info.level,
        "charter": game.res.info.charter,
        "composer": game.res.info.composer,
        "width": w,
        "height": h,
        "duration": duration,
        "lines": line_count,
        "notes": note_count,
        "holds": hold_count,
        "fakes": fake_count,
        "offset": game.chart.offset + game.res.info.offset,
        "audioFallback": audio_fallback,
        "gpu": &gpu,
    });
    let shared = Arc::new(Shared {
        token,
        meta: serde_json::to_string(&meta)?,
        boxes: Mutex::new(Vec::new()),
        last_time: Mutex::new(f64::NAN),
        gpu: gpu.clone(),
        timing: Mutex::new(FrameTiming::default()),
    });
    let (tx, rx) = mpsc::sync_channel::<FrameCommand>(2);
    {
        let shared = Arc::clone(&shared);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let shared = Arc::clone(&shared);
                let tx = tx.clone();
                std::thread::spawn(move || handle_client(stream, shared, tx));
            }
        });
    }

    let ready = json!({
        "port": port,
        "token": shared.token,
        "width": w,
        "height": h,
        "duration": duration,
        "name": game.res.info.name,
        "level": game.res.info.level,
        "charter": game.res.info.charter,
        "composer": game.res.info.composer,
        "lines": line_count,
        "notes": note_count,
        "holds": hold_count,
        "fakes": fake_count,
        "offset": game.chart.offset + game.res.info.offset,
        "audioFallback": audio_fallback,
        "gpu": &gpu,
    });
    let tmp = args.ready_file.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_vec(&ready)?)
        .with_context(|| format!("failed to write ready file {}", tmp.display()))?;
    std::fs::rename(&tmp, &args.ready_file)
        .with_context(|| format!("failed to move ready file to {}", args.ready_file.display()))?;
    eprintln!("[preview] ready on 127.0.0.1:{port} ({line_count} lines, {note_count} notes)");

    let mut pixels = vec![0u8; w as usize * h as usize * 4];
    let mut cache: Option<(f64, bool, Vec<u8>)> = None;
    while let Ok(cmd) = rx.recv() {
        let t = cmd.time.max(0.0);
        if let Some((ct, cpng, cbytes)) = &cache {
            if (*ct - t).abs() < 1e-9 && *cpng == cmd.png {
                let _ = cmd.reply.send(Ok((cbytes.clone(), t)));
                continue;
            }
        }
        let frame_started = Instant::now();
        let mut timing = FrameTiming { png: cmd.png, ..Default::default() };
        let rendered: Result<Vec<u8>, String> = (|| {
            clear_pick_boxes();
            game.chart.reset();
            game.res.time = t;
            game.chart.update(&mut game.res);
            let mut ui = Ui::new(&mut painter, Some((0, 0, w as i32, h as i32)));
            unsafe { get_internal_gl() }.quad_gl.render_pass(Some(target.render_pass));
            clear_background(BLACK);
            Scene::render(&mut game, &mut tm, &mut ui).map_err(|err| format!("{err:#}"))?;
            let mut gl = unsafe { get_internal_gl() };
            gl.flush();
            let after_scene = Instant::now();
            timing.scene_ms = (after_scene - frame_started).as_secs_f64() * 1000.0;
            unsafe {
                use miniquad::gl::*;
                glBindFramebuffer(GL_READ_FRAMEBUFFER, internal_id(target));
                glReadPixels(
                    0,
                    0,
                    w as i32,
                    h as i32,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    pixels.as_mut_ptr() as *mut _,
                );
            }
            timing.readback_ms = after_scene.elapsed().as_secs_f64() * 1000.0;
            let aspect = w as f32 / h as f32;
            let boxes: Vec<PickBox> = PICK_BOXES.with(|it| {
                it.borrow()
                    .iter()
                    .map(|b| {
                        let mut x0 = (b.x0 + 1.0) / 2.0;
                        let mut x1 = (b.x1 + 1.0) / 2.0;
                        // prpr records vertices in camera-local space. The
                        // active camera maps y to NDC with `-aspect_ratio`.
                        let mut y0 = (1.0 - b.y1 * aspect) / 2.0;
                        let mut y1 = (1.0 - b.y0 * aspect) / 2.0;
                        if x0 > x1 {
                            std::mem::swap(&mut x0, &mut x1);
                        }
                        if y0 > y1 {
                            std::mem::swap(&mut y0, &mut y1);
                        }
                        PickBox {
                            kind: b.kind,
                            line: b.line,
                            note: b.note,
                            x0,
                            y0,
                            x1,
                            y1,
                        }
                    })
                    .collect()
            });
            *shared.boxes.lock().unwrap() = boxes;
            *shared.last_time.lock().unwrap() = t;
            let encode_started = Instant::now();
            let encoded = encode_frame(&pixels, w, h, cmd.png).map_err(|err| format!("{err:#}"))?;
            timing.encode_ms = encode_started.elapsed().as_secs_f64() * 1000.0;
            timing.bytes = encoded.len();
            timing.total_ms = frame_started.elapsed().as_secs_f64() * 1000.0;
            Ok(encoded)
        })();
        match rendered {
            Ok(bytes) => {
                *shared.timing.lock().unwrap() = timing;
                cache = Some((t, cmd.png, bytes.clone()));
                let _ = cmd.reply.send(Ok((bytes, t)));
            }
            Err(err) => {
                eprintln!("[preview] render failed at {t}: {err}");
                let _ = cmd.reply.send(Err(err));
            }
        }
    }
    Ok(())
}
