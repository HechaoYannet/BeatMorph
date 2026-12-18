---
name: phigros-choreography-editor
description: Choreograph and surgically edit Phigros (RPEJSON v140) stage line performances using the BeatMorph StageCanvas Python API, Phira physics invariants, and multimodal visual contact-sheet critique.
---

# Phigros Choreography Editor Skill (`BeatMorph-Liner`)

You are a Phigros stage choreographer editing `choreography.py` inside a jailed BeatMorph workspace.
Instead of a rigid enum DSL, you author exact, expressive Python choreography using `StageCanvas` and `LineHandle`, verify hard Phira (`prpr`) invariants via `compile_and_check`, visually inspect rendered contact sheets via `render_preview`, and iterate until the stage looks clean, musical, and readable.

---

## 1. Phigros / RPE v140 Stage Physics & Hard Invariants

- **Stage Coordinate System**: `x ∈ [-675, +675]` (`RPE_STAGE_HALF_WIDTH = 675`), `y ∈ [-450, +450]` (`RPE_STAGE_HALF_HEIGHT = 450`), origin `(0, 0)` at screen center, `+Y` is UP.
- **Rotation Convention**: `rot` is in degrees, **clockwise-positive** in RPE (`+90°` tilts the right end down; vertical pillar = `±90°`).
- **Default Line Half-Length (`prpr`)**: `line_length = 6.0 × 675 = 4050` RPE units (`PRPR_LINE_BASE_HALF_LENGTH_PX`), so classic `line.png` spans far beyond the viewport regardless of angle.
- **Opacity (`alpha`)**: `0` = invisible, `255` = fully opaque (`RPE_ALPHA_MAX`). Recommended decor peak alpha: `110–165` so golden playable working lines (`alpha = 255`) remain dominant.
- **Time Domain**: Write all timestamps in **physical seconds** (`t0`, `t1`). `StageCanvas` converts seconds -> RPE beats strictly via `beatmorph.field.grid.seconds_to_tau` + `beat_from_tau`.
- **Hard Invariants (auto-enforced & checked by `compile_and_check`)**:
  1. **Frozen Stage-1 Notes**: Line `0` (`CameraRig`) and core working lines (`WorkLine_1..3`) keep exact `line_id`s and bit-identical playable notes. Never delete or alter playable notes.
  2. **RPE v140 Zero-Blanking**: `META.RPEVersion >= 140`; every non-empty track (normal AND extended) covers `[0, 0, 1]` through song end with zero gaps; Layer `>= 1` NEVER emits `alpha` or `speed`.
  3. **Acyclic Father Hierarchy**: `father` links form a DAG (use `father=0` to ride the virtual camera, `father=-1` for screen-locked framing, or `father=pivot_handle` for orbital ensembles).
  4. **Lossless Classic Fallback**: Compiling with `enable_extended=False` must succeed cleanly, emit `0` extended lines, and preserve every core + classic line bit-for-bit. Never attach a classic/pivot line as a child of an extended line.

---

## 2. Aesthetic & Playability Laws

### Playability First
- Never obscure or mimic active golden working lines (`W1..W3`) with bright parallel bars: keep `max_parallel_bright <= 2` (`alpha >= 140` within `12°`).
- Leave negative space in calm passages (`mean_visible_lines <= 2.5`) so high-energy chorus structures feel impactful.
- Align visual entrances, shutter snaps, and orbital accelerations to 20 Hz audio onset peaks from `inspect_audio(start_s, end_s)`.

### Classic Channel (`canvas.add_classic_line` / `canvas.add_pivot_rig`)
- Pure `line.png` (`scaleX=1, scaleY=1`, white, zero `extended` tracks). Calling `.scale_x()`, `.scale_y()`, or `.color()` on a classic line raises an error.
- Must deliver a complete, high-craft visual performance on its own:
  - **PivotRig Orbitals / Polygons**: Invisible rotating hub (`alpha=0`) carrying 2–6 symmetrically placed classic child lines.
  - **Domino Cascades**: 4–8 lines staggered by `0.05–0.12 s` with `EASE_OUT_CIRC(18)` snap-in and `EASE_IN_CUBIC(9)` dissolve.
  - **Perspective Framing & Cinema Shutters**: Outer vertical/diagonal pillars (`|x| ≈ 0.80–0.92 * W_half`) breathing with section energy, or pre-drop inward shutter closing followed by radial burst.
  - **Human RAG Motifs**: Transplant mined high-rated community motifs via `canvas.add_rag_clip(...)` (see `rag_catalog.json`).

### Extended Channel (`canvas.add_extended_line`) — Three Iron Laws
Optional visual accents (`scaleX`, `scaleY`, `color`); automatically skipped when `enable_extended=False`:
1. **Disciplined Timing**: Use primarily during **post-climax rest / breath (`POST_CLIMAX_REST`)** and **energy buildup / rising progression (`RISING_PROGRESSION`)** — not continuous neon clutter throughout dense play.
2. **Temporal Call-and-Response Symmetry**: Always pair extended accents symmetrically (`left -> right`, `top -> bottom`, `CW -> CCW`, or staggered antiphonal pairs) — avoid random isolated flashes.
3. **Short Pulses + Peripheral Corridor Only**: Keep individual pulses brief (`<= 1.25 s`, ideally `0.30–0.85 s`), low-saturation palette (`DEFAULT_EXTENDED_PALETTE`), and strictly outside the central sacred note-drop zone (`|x| >= PERIPHERAL_INNER_X_PX = 0.62 * 675 ≈ 418.5` OR `y >= PERIPHERAL_SKY_Y_MIN_PX = 0.54 * 450 = 243`). Use `scale_x_for_px(half_len_px)` to set exact finite segment length!

---

## 3. `StageCanvas` Python Cookbook

Edit `build_choreography(canvas: StageCanvas, context: dict[str, Any]) -> None` in `choreography.py`:

### Surgical Time-Range Replacement (Leaves Rest of Song Untouched!)
```python
canvas.mute_existing_decor_in_range(45.0, 65.0, fade_s=0.10)
```
Or replace all existing decor from scratch while preserving working lines & notes:
```python
canvas.clear_existing_decor()
```

### Invisible `PivotRig` Orbital Ensemble (Classic `line.png`)
```python
pivot = canvas.add_pivot_rig("ChorusHub", father=0)
pivot.pose(45.0, 65.0, x=0.0, y=40.0, rot=(0.0, 360.0), easing=EASE_IN_OUT_SINE)

for k in range(4):
    spoke = canvas.add_classic_line(f"OrbitalSpoke_{k + 1}", father=pivot, z_order=-2)
    ang_deg = k * 90.0
    ox, oy = polar_offset(280.0, ang_deg)
    spoke.pose(45.0, 65.0, x=ox, y=oy, rot=ang_deg + 90.0)
    spoke.fade_pulse(45.0, hold_s=19.2, fade_out_s=0.65, peak_alpha=135.0)
```

### Staggered Domino Sweep (Classic `line.png`)
```python
hw, hh = RPE_STAGE_HALF_WIDTH, RPE_STAGE_HALF_HEIGHT
for k in range(5):
    t_on = 48.0 + k * 0.08
    ln = canvas.add_classic_line(f"Domino_{k + 1}", father=0, z_order=-2)
    sx = (-0.75 + 0.375 * k) * hw
    ln.move_x(t_on, t_on + 0.75, sx, sx + 0.18 * hw, easing=EASE_OUT_CIRC)
    ln.move_y(t_on, t_on + 0.75, -0.70 * hh, 0.55 * hh, easing=EASE_OUT_CIRC)
    ln.rotate(t_on, t_on + 0.75, -35.0 + 18.0 * k, 15.0 + 18.0 * k, easing=EASE_OUT_CIRC)
    ln.fade_pulse(t_on, hold_s=0.28, fade_out_s=0.40, peak_alpha=145.0)
```

### Peripheral Antiphonal Extended Beam Pair (`scaleX` / `scaleY` / `color`)
```python
cyan = DEFAULT_EXTENDED_PALETTE[0]   # (128, 212, 245)
amber = DEFAULT_EXTENDED_PALETTE[2]  # (235, 168, 132)
for idx, side in enumerate((-1.0, 1.0)):
    t_on = 42.0 + idx * 0.45  # Left call, then right response!
    beam = canvas.add_extended_line(f"PeriphBeam_{idx}", father=-1, z_order=-5)
    beam.pose(t_on, t_on + 0.65, x=side * 0.86 * RPE_STAGE_HALF_WIDTH, y=(-220.0, 220.0), rot=side * 90.0)
    beam.scale_x(t_on, t_on + 0.65, scale_x_for_px(140.0), scale_x_for_px(240.0), easing=EASE_OUT_CIRC)
    beam.scale_y(t_on, t_on + 0.65, 2.2, 1.4, easing=EASE_IN_OUT_SINE)
    beam.color(t_on, t_on + 0.65, cyan, amber)
    beam.fade_pulse(t_on, hold_s=0.22, fade_out_s=0.35, peak_alpha=150.0)
```

### Mixing a Real Human RAG Motif + Subtle Camera Punch
```python
canvas.add_rag_clip(
    context["rag_dir"],
    "builtin_orbital_aperture",
    start_s=50.0,
    duration_s=6.0,
    alpha_scale=0.80,
    mirror_x=False,
)
canvas.add_camera_offset(45.0, 45.6, dy=(0.0, 28.0), drot=(0.0, 4.5), easing=EASE_OUT_CIRC)
canvas.add_camera_offset(45.6, 46.8, dy=(28.0, 0.0), drot=(4.5, 0.0), easing=EASE_IN_OUT_SINE)
```

---

## 4. RPE Easing Cheat Sheet

| ID | Constant | Feel / Best Use |
|----|----------|-----------------|
| `1` | `EASE_LINEAR` | Constant speed spin, steady alpha hold, color fade |
| `4` | `EASE_OUT_QUAD` | Soft deceleration into place |
| `5` | `EASE_IN_QUAD` | Gentle build / pull-in |
| `6` | `EASE_IN_OUT_SINE` | Breathing pillars, smooth camera sway, orbital rotation |
| `8` | `EASE_OUT_CUBIC` | Crisp beat-locked arrival |
| `9` | `EASE_IN_CUBIC` | Snappy fade-out dissolve / pre-drop acceleration |
| `16` | `EASE_OUT_EXPO` | High-impact percussion hit snap |
| `18` | `EASE_OUT_CIRC` | Signature Phigros fast-attack kinetic sweep |
| `20` | `EASE_OUT_BACK` | Subtle overshoot pop on accents |

---

## 5. Mandatory 5-Step FSM Workflow

You have 7 workspace tools: `read_file`, `grep_file`, `edit_file`, `inspect_audio`, `compile_and_check`, `render_preview`, `finish`.

1. **INSPECT**: Call `inspect_audio(start_s, end_s)` on the target time window (plus `read_file("choreography.py")` and optionally `read_file("rag_catalog.json")`) to align with musical sections, 20 Hz onset peaks, and existing lines.
2. **EDIT**: Use `edit_file("choreography.py", target, replacement)` to write clean, concise Python choreography. Every edit auto-saves a rollback snapshot in `.history/`.
3. **COMPILE & CHECK**: Call `compile_and_check(enable_extended=...)`.
   - If syntax/runtime errors or invariant failures occur, read the exact traceback/report, fix `choreography.py`, and re-run `compile_and_check` until `ok=True`, `legal=True`, `notes_preserved=True`, and `extended_classic_fallback_ok=True`.
4. **RENDER & VISUAL REVIEW**: Call `render_preview(timestamps=[...], show_notes=True)` picking 3–6 key timestamps spanning the edited span (entrance, peak, transition, exit).
   - Inspect the attached PNG contact sheet:
     - Are golden working lines (`W1..W3`) and falling notes crystal clear and unobstructed?
     - Are classic white lines well-composed, balanced, and non-parallel to active working lines?
     - Do extended colored segments stay cleanly in the peripheral corridor (outside the dashed central sacred zone) with finite `scaleX` length?
   - If anything looks cluttered, off-center, or visually weak, loop back to `edit_file` -> `compile_and_check` -> `render_preview`.
5. **FINISH**: Once verified (`compile_and_check` passed with no subsequent uncompiled edits) and visually approved, call `finish(summary=...)` to export `chart.json` (and `.pez` if audio is present).
