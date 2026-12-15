# Phira preview engine

This folder contains the native renderer used by the DSH Phira preview
plugin. It is not a reimplementation: it links **Phira's real `prpr` crate**
(GPL-3.0-only, upstream `TeamFlos/phira`, snapshot `36d2669`, 2026-11-25)
and drives its offscreen renderer at a requested chart time.

## What it does

- loads an RPEJSON chart staged by the host plugin: plain charts use
  `chart.json` + synthesized metadata; packaged PEZ files are staged with their
  own `info.yml` (loaded with prpr's `load_info`) and use the filename named by
  `info.yml.chart`;
- renders it at the given time using `GameScene::render` with the player HUD
  suppressed (`preview_mode`);
- reads back the 960x540 offscreen framebuffer and serves JPEG/PNG over a
  loopback-only HTTP API;
- reports the combined audio offset (`chart.offset + info.offset`) and computes
  the duration from the chart notes and the staged music's real length;
- records pick boxes while prpr draws notes and judge lines, so the UI can map
  a click back to `judgeLines[line].notes[note]` in the original JSON;
- keeps note source indices (`Note::source_index`) because prpr reorders
  `JudgeLine::notes` for rendering.

## API (127.0.0.1, random port, per-process token)

- `GET /health`, `/meta`
- `GET /health` / `/stats` also return the OpenGL vendor/renderer/version and
  the last frame's timing split (`sceneMs`, `readbackMs`, `encodeMs`, `totalMs`)
- `GET /frame?t=<chartSeconds>&format=jpeg|png&token=…`
- `GET /layout?token=…` — pick boxes from the last rendered frame, in
  normalised image coordinates (0..1, top-left origin)
- `GET /pick?x=<0..1>&y=<0..1>&token=…`

Requests are rendered sequentially; the latest queued frame wins and an
identical consecutive request is served from a one-frame cache.

## Upstream changes

Pinned upstream: `TeamFlos/phira` commit `36d2669e2e3a2c17dba21bf7d1f868d00b1052ce`.
The minimal instrumentation is in
[`patches/prpr-preview.patch`](patches/prpr-preview.patch). It adds:

- `preview_mode` to `GameScene` and skips HUD drawing when set;
- `Note::source_index` and initialisation in all chart parsers;
- a thread-local pick-box recorder fed from `draw_tex_pts` and judge-line
  rendering, plus `PICK_BOXES` / helper functions in `core.rs`.

Only `prpr`, `prpr-l10n`, `prpr-auto-offset`, `prpr-avc` (unused optional
dependency), the minimal runtime subset of upstream assets required by `prpr`
and the preview adapter, and the engine crate are vendored. The full Phira
game/front-end and unused UI assets (such as `font.ttf` and menu icons) are
**not** included. The original GPL-3.0 text is in
[`./LICENSE-PHIRA`](LICENSE-PHIRA); the instrumentation is released under the
same license.

## Rebuild

```powershell
./build.ps1
```

This produces `engine/bin/phira-preview-engine.exe`. A Rust toolchain and
Windows OpenGL (WGL; the engine reports the context it obtained) are required.
`engine/bin/` is gitignored, so build the Windows x86_64 release binary locally
with `./build.ps1` before first use. The host currently resolves
`engine/bin/phira-preview-engine.exe` explicitly.

## GPU selection and frame cost

On Windows the binary exports `NvOptimusEnablement` and
`AmdPowerXpressRequestHighPerformance` (both data exports = 1), which the
NVIDIA and AMD hybrid drivers honour when creating the OpenGL context. The
exports are added by `preview-engine/build.rs` because a Rust `#[no_mangle]
static` alone is not present in the PE export table. With Intel iGPU + RTX 5070
Laptop, `GL_RENDERER` changed from `Intel(R) Graphics` to `NVIDIA GeForce RTX
5070 Laptop GPU/PCIe/SSE2`.

The JPEG hot path fuses the bottom-up RGBA readback into top-down packed RGB
and drops the intermediate `RgbaImage` copy/row swap. `/health` reports the
selected adapter and a per-frame timing breakdown. On the above machine the
remaining dominant cost is the single-threaded CPU JPEG encode (~5.6 ms for
960×540), while prpr scene rendering is ~0.1 ms and `glReadPixels` ~0.7 ms.

## Asset / resource limitations

Charts are staged without mutating the source. When `info.yml` exists the
engine loads its metadata, `chart`, `music` and `illustration` fields from the
staging area; a missing background falls back to Phira's `abstract.jpg`, missing
chart audio to a 100 ms silent WAV, and missing non-default judge-line textures
to transparent placeholders. PEZ staging extracts every package entry, so its
illustration, audio, textures, `extra.json` and hit-sound files are available
to prpr. Plain JSON charts only receive sibling textures/extra.json, and
curated BeatMorph charts are paired with `data/processed/audio/<audio_sha1>.*`
when available. prpr gameplay judgement/score/particles are not part of this
static preview.
