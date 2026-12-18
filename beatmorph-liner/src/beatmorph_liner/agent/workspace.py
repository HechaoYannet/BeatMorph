"""Jailed editable choreography workspace, subprocess verifier, and Phira-faithful renderer.

Provides:
- `ChoreoWorkspace`: Initializes an isolated workspace (`base_chart.json`, `audio_outline.json`,
  `rag_catalog.json`, `choreography.py`, `.history/`, `previews/`) from any exported Route B
  chart/plan.
- Strict path jail + immutable base protection + automatic numbered `.history/` snapshots
  and instant `rollback()`.
- Safe subprocess compilation (`compile_and_check`) with timeout, CPU-only isolation,
  exact Stage-1 note preservation check, Phira/RPE invariant checks, multi-line playability
  metrics, and automatic `enable_extended=False` classic fallback dry-run.
- Headless Phira-faithful PNG contact sheet renderer (`render_preview`) showing golden working
  lines, falling notes (`Tap`/`Drag`/`Flick`/`Hold`) with approach rays, classic `line.png`,
  and extended `scaleX`/`scaleY`/`color` segments.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from matplotlib.axes import Axes

import numpy as np

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_NOTE_HALF_WIDTH,
    RPE_SPEED_UNIT_RPE_Y_PER_SEC,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    ChartSource,
    EventKeyframe,
    NoteType,
    PhigrosChart,
    Side,
)
from beatmorph.core.contracts.phigros import track_value
from beatmorph.core.logging import get_logger
from beatmorph.data.parsers.rpejson import parse_rpejson
from beatmorph.data.phira.export import PhiraExportSpec, export_phira_package
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.field.grid import seconds_to_tau
from beatmorph.infra.feature_cache import load_feature_cache_checked
from beatmorph.io.formats.rpejson import dump_rpejson
from beatmorph_liner.agent.canvas import (
    DEFAULT_RPE_VERSION,
    PERIPHERAL_INNER_X_PX,
    PRPR_LINE_BASE_HALF_LENGTH_PX,
    StageCanvas,
    _infer_core_line_count,
    _line_has_extended_tracks,
)
from beatmorph_liner.route_b.compiler import verify_father_dag_acyclic
from beatmorph_liner.route_b.omni_director import analyze_audio_structure, direct_from_mert_ssm
from beatmorph_liner.route_b.pipeline import (
    _check_rpe_track_invariants,
    compute_multiline_playability_metrics,
)
from beatmorph_liner.route_b.rag_library import HumanMotifRagIndex
from beatmorph_liner.route_b.schema import FINE_DT_S, MAX_SEQ_STEPS, STEP_DT_S

logger = get_logger("liner.agent.workspace")

IMMUTABLE_WORKSPACE_FILES: Final[frozenset[str]] = frozenset(
    {
        "base_chart.json",
        "audio_outline.json",
        "rag_catalog.json",
        "workspace_meta.json",
        "compiled_chart.json",
        "chart.json",
    }
)
IMMUTABLE_DIRS: Final[frozenset[str]] = frozenset({".history", "previews"})
DEFAULT_COMPILE_TIMEOUT_S: Final[float] = 45.0
MAX_PREVIEW_FRAMES: Final[int] = 6
_NOTE_LOOKAHEAD_S: Final[float] = 0.85

_ENV_SECRET_KEYS: Final[frozenset[str]] = frozenset(
    {
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
        "BEATMORPH_OMNI_API_KEY",
        "BEATMORPH_AGENT_API_KEY",
    }
)

_INITIAL_CHOREOGRAPHY_TEMPLATE: Final[
    str
] = '''"""Editable Phigros stage choreography script for BeatMorph-Liner.

Edit `build_choreography(canvas, context)` to choreograph classic (`line.png`)
and optional peripheral extended (`scaleX` / `scaleY` / `color`) visual lines.
Stage-1 playable notes on core working lines are frozen and preserved automatically.
"""

from __future__ import annotations

import math
from typing import Any

from beatmorph_liner.agent.canvas import (
    DEFAULT_EXTENDED_PALETTE,
    EASE_IN_CUBIC,
    EASE_IN_OUT_SINE,
    EASE_IN_QUAD,
    EASE_LINEAR,
    EASE_OUT_CIRC,
    EASE_OUT_CUBIC,
    EASE_OUT_QUAD,
    PERIPHERAL_INNER_X_PX,
    PERIPHERAL_OUTER_X_PX,
    PERIPHERAL_SKY_Y_MAX_PX,
    PERIPHERAL_SKY_Y_MIN_PX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    StageCanvas,
    polar_offset,
    scale_x_for_px,
)


def build_choreography(canvas: StageCanvas, context: dict[str, Any]) -> None:
    """Build or surgically edit stage choreography on `canvas`.

    By default, existing decor lines from `base_chart.json` are preserved.
    Common editing operations:
    - `canvas.mute_existing_decor_in_range(t0, t1)` to replace a specific time span
    - `canvas.clear_existing_decor()` to replace all decor while keeping working lines & notes
    - `canvas.add_classic_line(name, father=0, z_order=-2)` for pure `line.png` lines
    - `canvas.add_pivot_rig(name, father=0)` for invisible rotating orbital hubs
    - `canvas.add_extended_line(name, father=0, z_order=-5)` for peripheral extended accents
    - `canvas.add_rag_clip(context["rag_dir"], motif_id, start_s=..., duration_s=...)`
    """
    _ = context
    # Existing decor from base_chart.json is preserved by default.
    # Add custom choreography or surgical range replacements below.
'''


class WorkspaceSecurityError(PermissionError):
    """Raised when an operation attempts to escape the jailed workspace or edit protected files."""


@dataclass(frozen=True, slots=True)
class PreviewResult:
    """Metadata for a rendered Phira-faithful PNG contact sheet."""

    image_path: Path
    timestamps: tuple[float, ...]
    byte_size: int
    frame_summaries: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": str(self.image_path),
            "timestamps": list(self.timestamps),
            "byte_size": self.byte_size,
            "frames": list(self.frame_summaries),
        }


def encode_png_base64(image_path: Path | str) -> str:
    """Read a PNG file and return its standard base64 ASCII string."""
    raw = Path(image_path).read_bytes()
    return base64.b64encode(raw).decode("ascii")


def _load_rpe_chart(chart_path: Path) -> PhigrosChart:
    data = chart_path.read_bytes()
    return parse_rpejson(data, ChartSource(chart_file=chart_path.name), strict=False)


def _note_signature(chart: PhigrosChart) -> list[tuple[int, float, float, int, int, float, bool]]:
    return [
        (
            int(n.line_id),
            round(float(n.t), 5),
            round(float(n.position_x), 4),
            int(n.side),
            int(n.type),
            round(float(n.hold_time), 5),
            bool(n.is_fake),
        )
        for n in chart.sorted_notes()
    ]


def _extract_sections_from_plan(plan_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    sheet = raw.get("control_sheet", raw) if isinstance(raw, dict) else {}
    sections = sheet.get("sections", []) if isinstance(sheet, dict) else []
    out: list[dict[str, Any]] = []
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        out.append(
            {
                "section_id": int(sec.get("section_id", len(out))),
                "start_s": round(float(sec.get("start_s", 0.0)), 3),
                "end_s": round(float(sec.get("end_s", 0.0)), 3),
                "archetype": str(sec.get("archetype", "S2_LayeredCamera")),
                "camera_energy": round(float(sec.get("camera_energy", 0.5)), 3),
                "accent_density": round(float(sec.get("accent_density", 0.5)), 3),
                "twin_group_id": int(sec.get("twin_group_id", -1)),
            }
        )
    return out


def _synthesize_note_outline(
    chart: PhigrosChart,
    duration_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Derive 2s note density, fallback onset peaks, and coarse sections directly from chart."""
    bin_s = 2.0
    n_bins = max(1, math.ceil(duration_s / bin_s))
    per_bin_counts: list[int] = [0] * n_bins
    per_bin_lines: list[dict[str, int]] = [{} for _ in range(n_bins)]
    onset_buckets: dict[int, float] = {}

    for n in chart.notes:
        if n.is_fake:
            continue
        t_s = max(0.0, float(n.t))
        b_idx = min(n_bins - 1, int(t_s / bin_s))
        per_bin_counts[b_idx] += 1
        key = str(int(n.line_id))
        per_bin_lines[b_idx][key] = per_bin_lines[b_idx].get(key, 0) + 1
        fine_idx = round(t_s / FINE_DT_S)
        onset_buckets[fine_idx] = onset_buckets.get(fine_idx, 0.0) + 1.0

    density_rows: list[dict[str, Any]] = []
    for idx in range(n_bins):
        a = round(idx * bin_s, 2)
        b = round(min(duration_s, (idx + 1) * bin_s), 2)
        density_rows.append(
            {
                "start_s": a,
                "end_s": b,
                "n_notes": per_bin_counts[idx],
                "nps": round(per_bin_counts[idx] / max(b - a, 0.1), 2),
                "per_line": per_bin_lines[idx],
            }
        )

    onsets: list[dict[str, Any]] = []
    if onset_buckets:
        max_v = max(onset_buckets.values())
        last_t = -1.0
        for f_idx in sorted(onset_buckets):
            t_s = round(f_idx * FINE_DT_S, 3)
            if t_s - last_t < 0.20:
                continue
            onsets.append({"t_s": t_s, "strength": round(onset_buckets[f_idx] / max_v, 3)})
            last_t = t_s

    # Coarse 16-second fallback sections if neither MERT feature nor director plan was supplied.
    sec_len = max(8.0, min(16.0, duration_s / max(1, round(duration_s / 12.0))))
    sections: list[dict[str, Any]] = []
    t_cur = 0.0
    sec_id = 0
    max_nps = max((row["nps"] for row in density_rows), default=1.0) or 1.0
    while t_cur < duration_s - 0.5:
        t_nxt = min(duration_s, t_cur + sec_len)
        sub = [r["nps"] for r in density_rows if r["end_s"] > t_cur and r["start_s"] < t_nxt]
        energy = float(np.mean(sub)) / max_nps if sub else 0.35
        arch = (
            "S1_SymClimax"
            if energy >= 0.78
            else ("S4_FramedCalm" if energy <= 0.32 else "S2_LayeredCamera")
        )
        sections.append(
            {
                "section_id": sec_id,
                "start_s": round(t_cur, 3),
                "end_s": round(t_nxt, 3),
                "archetype": arch,
                "camera_energy": round(min(1.0, max(0.15, energy)), 3),
                "accent_density": round(min(1.0, max(0.15, energy)), 3),
                "twin_group_id": -1,
            }
        )
        t_cur = t_nxt
        sec_id += 1
    return density_rows, onsets, sections


def _extract_feature_outline(
    feature_path: Path,
    feature_meta_path: Path | None,
    duration_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    emb, fmeta = load_feature_cache_checked(feature_path, feature_meta_path)
    structure = analyze_audio_structure(emb, duration_s=min(duration_s, float(fmeta.duration_s)))
    sheet = direct_from_mert_ssm(structure)
    sections = [
        {
            "section_id": int(s.section_id),
            "start_s": round(float(s.start_s), 3),
            "end_s": round(float(s.end_s), 3),
            "archetype": s.archetype.value,
            "camera_energy": round(float(s.camera_energy), 3),
            "accent_density": round(float(s.accent_density), 3),
            "twin_group_id": int(s.twin_group_id),
        }
        for s in sheet.sections
    ]
    flux = structure.fine_flux_20hz.astype(np.float64)
    peaks: list[dict[str, Any]] = []
    last_t = -1.0
    max_flux = max(float(np.max(flux)), 1e-6) if flux.size else 1.0
    for f in range(2, max(2, int(flux.size) - 2)):
        val = float(flux[f])
        if val >= 0.55 and val >= float(np.max(flux[f - 2 : f + 3])):
            ts = round((float(f) + 0.5) * FINE_DT_S, 3)
            if ts - last_t >= 0.22:
                peaks.append({"t_s": ts, "strength": round(val / max_flux, 3)})
                last_t = ts
    return sections, peaks


def _build_audio_outline(
    chart: PhigrosChart,
    *,
    feature_path: Path | None,
    feature_meta_path: Path | None,
    director_plan_path: Path | None,
) -> dict[str, Any]:
    duration_s = max(float(chart.duration_s()), 1.0)
    density_rows, note_onsets, fallback_sections = _synthesize_note_outline(chart, duration_s)

    sections: list[dict[str, Any]] = []
    onsets: list[dict[str, Any]] = note_onsets
    source_kind = "chart_notes"

    if feature_path is not None and feature_path.is_file():
        feat_sections, feat_onsets = _extract_feature_outline(
            feature_path, feature_meta_path, duration_s
        )
        sections = feat_sections
        if feat_onsets:
            onsets = feat_onsets
        source_kind = "mert_20hz"

    if director_plan_path is not None and director_plan_path.is_file():
        plan_sections = _extract_sections_from_plan(director_plan_path)
        if plan_sections:
            sections = plan_sections
            source_kind = f"{source_kind}+director_plan"

    if not sections:
        sections = fallback_sections

    core_count = _infer_core_line_count(chart)
    canvas_probe = StageCanvas(chart, duration_s=duration_s, core_line_count=core_count)
    return {
        "duration_s": round(duration_s, 3),
        "bpm": round(float(chart.bpm_points[0].bpm), 3),
        "bpm_points": [
            {"time_beats": round(float(p.time_beats), 4), "bpm": round(float(p.bpm), 3)}
            for p in chart.bpm_points
        ],
        "source": source_kind,
        "n_notes": len(chart.notes),
        "core_line_count": core_count,
        "sections": sections,
        "onset_peaks": onsets,
        "note_density_2s": density_rows,
        "base_lines": canvas_probe.describe_lines(),
    }


def _build_rag_catalog(rag_dir: Path | str | None, *, top_n: int = 30) -> dict[str, Any]:
    index = HumanMotifRagIndex.load_or_builtin(rag_dir)
    summaries = sorted(
        index.summaries(),
        key=lambda s: (1 if s.stratum == "ranked_gold" else 0, float(s.source_rating)),
        reverse=True,
    )
    picked = summaries[:top_n]
    return {
        "rag_dir": str(rag_dir) if rag_dir is not None else None,
        "total_motifs_in_index": len(index),
        "catalog_count": len(picked),
        "motifs": [
            {
                "motif_id": s.motif_id,
                "source_name": s.source_name,
                "archetype_hint": s.archetype_hint.value,
                "duration_beats": s.duration_beats,
                "n_lines": s.n_lines,
                "has_father_rig": s.has_father_rig,
                "has_cascade": s.has_cascade,
                "max_spin_deg": s.max_spin_deg,
                "tags": list(s.tags),
                "semantic_caption": s.semantic_caption,
            }
            for s in picked
        ],
    }


def _compute_parallel_and_vis_metrics(
    chart: PhigrosChart,
    world: np.ndarray[Any, Any],
) -> tuple[int, float, float]:
    n_samples = int(world.shape[1]) if world.ndim == 3 else 0
    if n_samples == 0 or not chart.lines:
        return 0, 0.0, 0.0
    vis_all = (world[:, :, 3] / float(RPE_ALPHA_MAX)) >= 0.08
    vis_all[0, :] = False
    vis_counts = np.sum(vis_all, axis=0)

    max_parallel = 0
    for t_idx in range(n_samples):
        bright_lids = [lid for lid in range(1, len(chart.lines)) if world[lid, t_idx, 3] >= 140.0]
        if not bright_lids:
            continue
        angs = [float(world[lid, t_idx, 2]) % 180.0 for lid in bright_lids]
        for a in angs:
            cnt = sum(1 for b in angs if min(abs(a - b), 180.0 - abs(a - b)) <= 12.0)
            max_parallel = max(max_parallel, cnt)
    return (
        int(max_parallel),
        round(float(np.mean(vis_counts)), 3),
        round(float(np.percentile(vis_counts, 90.0)), 3),
    )


def _format_choreo_traceback(exc: BaseException, choreo_path: Path) -> str:
    tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    joined = "".join(tb_lines)
    # Keep concise while always preserving choreography.py frame & final exception line.
    if len(joined) <= 2400:
        return joined
    fname = choreo_path.name
    relevant = [ln for ln in tb_lines if fname in ln]
    tail = tb_lines[-2:] if len(tb_lines) >= 2 else tb_lines
    return "".join([*relevant[-4:], *tail])[:2400]


def _verify_classic_fallback(
    build_fn: Callable[[StageCanvas, dict[str, Any]], Any],
    base_chart: PhigrosChart,
    chart: PhigrosChart,
    base_sig: list[tuple[int, float, float, int, int, float, bool]],
    context: dict[str, Any],
    *,
    duration_s: float,
    core_line_count: int,
    rag_dir: str | None,
    enable_extended: bool,
    n_ext_lines: int,
) -> tuple[bool, str | None]:
    if not enable_extended:
        if n_ext_lines == 0:
            return True, None
        return False, f"enable_extended=False still produced {n_ext_lines} extended lines."
    try:
        fb_canvas = StageCanvas(
            base_chart,
            duration_s=duration_s,
            enable_extended=False,
            core_line_count=core_line_count,
            rag_dir=rag_dir,
        )
        build_fn(fb_canvas, context)
        fb_chart, fb_report = fb_canvas.build()
        fb_ext_count = sum(1 for ln in fb_chart.lines if _line_has_extended_tracks(ln))
        fb_notes_ok = _note_signature(fb_chart) == base_sig
        prefix_match = len(fb_chart.lines) <= len(chart.lines) and all(
            fb_chart.lines[i].model_dump(mode="json") == chart.lines[i].model_dump(mode="json")
            for i in range(len(fb_chart.lines))
        )
        ok = bool(fb_report.is_legal) and fb_ext_count == 0 and fb_notes_ok and prefix_match
        if ok:
            return True, None
        return (
            False,
            f"Fallback mismatch: legal={fb_report.is_legal}, ext_lines={fb_ext_count}, "
            f"notes_ok={fb_notes_ok}, classic_prefix_match={prefix_match}",
        )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _run_compile_in_process(
    *,
    work_dir: Path,
    enable_extended: bool,
    output_chart_path: Path,
) -> dict[str, Any]:
    """Execute `choreography.py` against `base_chart.json` and return full verification report."""
    base_chart = _load_rpe_chart(work_dir / "base_chart.json")
    choreo_path = work_dir / "choreography.py"
    meta_path = work_dir / "workspace_meta.json"
    outline_path = work_dir / "audio_outline.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    outline = json.loads(outline_path.read_text(encoding="utf-8")) if outline_path.is_file() else {}
    rag_dir = meta.get("rag_dir")
    duration_s = float(meta.get("duration_s") or base_chart.duration_s() or 1.0)
    core_line_count = int(meta.get("core_line_count") or _infer_core_line_count(base_chart))

    try:
        spec = importlib.util.spec_from_file_location("beatmorph_user_choreography", choreo_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not create module spec for {choreo_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        build_fn = getattr(module, "build_choreography", None)
        if not callable(build_fn):
            raise AttributeError(
                "choreography.py must define a callable `build_choreography(canvas, context)`."
            )
        context: dict[str, Any] = {
            "duration_s": duration_s,
            "bpm": float(base_chart.bpm_points[0].bpm),
            "bpm_points": list(base_chart.bpm_points),
            "audio_outline": outline,
            "rag_dir": rag_dir,
        }
        canvas = StageCanvas(
            base_chart,
            duration_s=duration_s,
            enable_extended=enable_extended,
            core_line_count=core_line_count,
            rag_dir=rag_dir,
        )
        build_fn(canvas, context)
        chart, report = canvas.build()
    except Exception as exc:
        return {
            "ok": False,
            "legal": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": _format_choreo_traceback(exc, choreo_path),
        }

    base_sig = _note_signature(base_chart)
    notes_preserved = base_sig == _note_signature(chart)
    rpe_version = int(chart.meta.rpe_version)
    all_tracks_start_at_zero, l1_no_alpha_speed = _check_rpe_track_invariants(chart)
    father_dag_acyclic = verify_father_dag_acyclic(chart.lines)

    n_samples = max(4, min(MAX_SEQ_STEPS, round(duration_s * 4.0)))
    t_s = np.linspace(0.0, duration_s, n_samples, dtype=np.float64)
    dt_s = float(t_s[1] - t_s[0]) if n_samples > 1 else STEP_DT_S
    world = (
        sample_world_tracks(chart, np.asarray(seconds_to_tau(t_s, chart.bpm_points)))
        .numpy()
        .astype(np.float64)
    )
    ml = compute_multiline_playability_metrics(chart, world_grid=world, dt_grid_s=dt_s)
    max_parallel_bright, mean_vis_lines, p90_vis_lines = _compute_parallel_and_vis_metrics(
        chart, world
    )
    n_ext_lines = sum(1 for ln in chart.lines if _line_has_extended_tracks(ln))
    fallback_ok, fallback_error = _verify_classic_fallback(
        build_fn,
        base_chart,
        chart,
        base_sig,
        context,
        duration_s=duration_s,
        core_line_count=core_line_count,
        rag_dir=rag_dir,
        enable_extended=enable_extended,
        n_ext_lines=n_ext_lines,
    )
    hard_ok = (
        bool(report.is_legal)
        and notes_preserved
        and rpe_version >= DEFAULT_RPE_VERSION
        and all_tracks_start_at_zero
        and l1_no_alpha_speed
        and father_dag_acyclic
        and fallback_ok
    )
    if hard_ok:
        dump_rpejson(chart, output_chart_path, report=report)

    return {
        "ok": hard_ok,
        "legal": bool(report.is_legal),
        "n_violations": len(report.violations),
        "violations": [f"{v.kind}: {v.detail}" for v in report.violations[:10]],
        "n_notes_base": len(base_chart.notes),
        "n_notes_compiled": len(chart.notes),
        "notes_preserved": notes_preserved,
        "rpe_version": rpe_version,
        "all_tracks_start_at_zero": all_tracks_start_at_zero,
        "l1_no_alpha_speed": l1_no_alpha_speed,
        "father_dag_acyclic": father_dag_acyclic,
        "total_lines": len(chart.lines),
        "core_line_count": core_line_count,
        "n_classic_decor_lines": max(0, len(chart.lines) - core_line_count - n_ext_lines),
        "n_extended_lines": n_ext_lines,
        "extended_classic_fallback_ok": fallback_ok,
        "fallback_error": fallback_error,
        "ray_cross_close_aw": ml["note_ray_cross_close_aw"],
        "ray_cross_close_bw": ml["note_ray_cross_close_bw"],
        "vis_work_ge3_frac": ml["vis_work_ge3_frac"],
        "vis_work_le1_frac": ml["vis_work_le1_frac"],
        "max_visible_angular_vel_deg_s": ml["max_visible_angular_vel_deg_s"],
        "max_parallel_bright": max_parallel_bright,
        "mean_visible_lines": mean_vis_lines,
        "p90_visible_lines": p90_vis_lines,
        "compiled_chart_path": str(output_chart_path) if hard_ok else None,
    }


def _build_safe_subprocess_env() -> dict[str, str]:
    """Construct minimal CPU-only subprocess env with repo paths and zero leaked API keys."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if k.upper() in _ENV_SECRET_KEYS:
            continue
        env[k] = v
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    # Derive `beatmorph-liner/src` and repository root from this file's location.
    agent_dir = Path(__file__).resolve().parent
    liner_src = agent_dir.parent.parent
    repo_root = liner_src.parent.parent
    existing_pp = env.get("PYTHONPATH", "")
    parts = [str(liner_src), str(repo_root)]
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _eval_color_at(kfs: Sequence[EventKeyframe], tau: float) -> tuple[float, float, float]:
    if not kfs:
        return (1.0, 1.0, 1.0)
    for kf in kfs:
        if kf.start_time.to_beats() <= tau <= kf.end_time.to_beats():
            val = kf.value_at(tau)
            if isinstance(val, tuple) and len(val) == 3:
                return (
                    max(0.0, min(1.0, float(val[0]) / 255.0)),
                    max(0.0, min(1.0, float(val[1]) / 255.0)),
                    max(0.0, min(1.0, float(val[2]) / 255.0)),
                )
    last = kfs[-1].end
    if isinstance(last, tuple) and len(last) == 3:
        return (
            max(0.0, min(1.0, float(last[0]) / 255.0)),
            max(0.0, min(1.0, float(last[1]) / 255.0)),
            max(0.0, min(1.0, float(last[2]) / 255.0)),
        )
    return (1.0, 1.0, 1.0)


def _note_color(note_type: NoteType) -> str:
    if note_type is NoteType.TAP:
        return "#2EE8FF"
    if note_type is NoteType.DRAG:
        return "#FFE066"
    if note_type is NoteType.FLICK:
        return "#FF4D8D"
    return "#4DA6FF"


def _draw_preview_lines(
    ax: Axes,
    chart: PhigrosChart,
    world: np.ndarray[Any, Any],
    tau: float,
    *,
    core_line_count: int,
    note_lines: set[int],
) -> tuple[int, int, int]:
    hw, hh = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    work_vis = classic_vis = ext_vis = 0
    order = sorted(range(len(chart.lines)), key=lambda i: (chart.lines[i].z_order, i))
    for lid in order:
        ln = chart.lines[lid]
        lx, ly, lrot, lalpha = (
            float(world[lid, 0]),
            float(world[lid, 1]),
            float(world[lid, 2]),
            float(world[lid, 3]),
        )
        if lalpha < 1.0 or (lid == 0 and lid not in note_lines):
            continue
        alpha_norm = max(0.0, min(1.0, lalpha / float(RPE_ALPHA_MAX)))
        rad = math.radians(lrot)
        tx, ty = math.cos(rad), -math.sin(rad)
        is_work = (1 <= lid < core_line_count) or (lid in note_lines)
        if is_work:
            work_vis += 1
            half_len = float(PRPR_LINE_BASE_HALF_LENGTH_PX)
            ax.plot(
                [lx - half_len * tx, lx + half_len * tx],
                [ly - half_len * ty, ly + half_len * ty],
                color="#FFD452",
                lw=2.5,
                alpha=alpha_norm,
                zorder=10 + lid,
            )
            bx, by = (
                float(np.clip(lx, -0.92 * hw, 0.92 * hw)),
                float(np.clip(ly, -0.90 * hh, 0.90 * hh)),
            )
            ax.scatter([bx], [by], s=14, color="#FFD452", alpha=alpha_norm, zorder=15)
            ax.text(
                bx + 18.0,
                by + 18.0,
                f"W{lid}",
                color="#FFE58F",
                fontsize=6.5,
                fontweight="bold",
                zorder=16,
            )
        elif _line_has_extended_tracks(ln):
            ext_vis += 1
            sx = max(1e-4, track_value(ln.extended.scale_x, tau, 1.0))
            sy = max(0.1, track_value(ln.extended.scale_y, tau, 1.0))
            rgb = _eval_color_at(ln.extended.color, tau)
            half_len = float(PRPR_LINE_BASE_HALF_LENGTH_PX) * sx
            lw = max(1.2, min(12.0, 1.8 * sy))
            x0, y0, x1, y1 = (
                lx - half_len * tx,
                ly - half_len * ty,
                lx + half_len * tx,
                ly + half_len * ty,
            )
            ax.plot([x0, x1], [y0, y1], color=rgb, lw=lw + 2.0, alpha=alpha_norm * 0.28, zorder=2)
            ax.plot([x0, x1], [y0, y1], color=rgb, lw=lw, alpha=alpha_norm, zorder=3)
        else:
            classic_vis += 1
            half_len = float(PRPR_LINE_BASE_HALF_LENGTH_PX)
            ax.plot(
                [lx - half_len * tx, lx + half_len * tx],
                [ly - half_len * ty, ly + half_len * ty],
                color="#F0F5FF",
                lw=1.4,
                alpha=alpha_norm,
                zorder=5,
            )
    return work_vis, classic_vis, ext_vis


def _draw_preview_notes(
    ax: Axes,
    chart: PhigrosChart,
    world: np.ndarray[Any, Any],
    t_s: float,
) -> int:
    notes_drawn = 0
    note_hw = 0.48 * float(RPE_NOTE_HALF_WIDTH)
    for note in chart.notes:
        nt, n_end = float(note.t), float(note.t) + float(note.hold_time)
        lid = int(note.line_id)
        if n_end < t_s - 0.02 or nt > t_s + _NOTE_LOOKAHEAD_S or not 0 <= lid < len(chart.lines):
            continue
        lx, ly, lrot, lalpha, lspeed = (
            float(world[lid, 0]),
            float(world[lid, 1]),
            float(world[lid, 2]),
            float(world[lid, 3]),
            float(world[lid, 4]),
        )
        if lalpha < 0.0:
            continue
        rad = math.radians(lrot)
        tx, ty = math.cos(rad), -math.sin(rad)
        sgn = 1.0 if note.side is Side.FRONT else -1.0
        nx, ny = sgn * math.sin(rad), sgn * math.cos(rad)
        eff_speed = max(0.5, abs(lspeed)) * max(0.1, float(note.speed))
        y_off = float(note.y_offset) * float(note.speed)
        dist_head = max(0.0, nt - t_s) * eff_speed * float(RPE_SPEED_UNIT_RPE_Y_PER_SEC) + y_off

        hx, hy = lx + float(note.position_x) * tx, ly + float(note.position_x) * ty
        px, py = hx + dist_head * nx, hy + dist_head * ny
        col = _note_color(note.type)
        if dist_head > 8.0:
            ax.plot([px, hx], [py, hy], color=col, lw=0.65, ls=":", alpha=0.32, zorder=18)
        if note.is_hold() and float(note.hold_time) > 0.0:
            dist_tail = (
                max(0.0, n_end - t_s) * eff_speed * float(RPE_SPEED_UNIT_RPE_Y_PER_SEC) + y_off
            )
            ax.plot(
                [px, hx + dist_tail * nx],
                [py, hy + dist_tail * ny],
                color=col,
                lw=4.5,
                alpha=0.55,
                zorder=19,
            )
        ax.plot(
            [px - note_hw * tx, px + note_hw * tx],
            [py - note_hw * ty, py + note_hw * ty],
            color=col,
            lw=3.0,
            solid_capstyle="butt",
            zorder=20,
        )
        notes_drawn += 1
    return notes_drawn


def _draw_single_preview_frame(
    ax: Axes,
    chart: PhigrosChart,
    t_s: float,
    *,
    core_line_count: int,
    show_notes: bool,
) -> dict[str, Any]:
    hw, hh = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    tau = max(0.0, float(seconds_to_tau(max(0.0, t_s), chart.bpm_points)))
    world = sample_world_tracks(chart, [tau]).numpy().astype(np.float64)[:, 0, :]

    ax.set_facecolor("#0B0E17")
    ax.set_xlim(-hw, hw)
    ax.set_ylim(-hh, hh)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axhline(0.0, color="#1B2233", lw=0.6, zorder=-20)
    ax.axvline(0.0, color="#1B2233", lw=0.6, zorder=-20)

    inner_x = float(PERIPHERAL_INNER_X_PX)
    sacred_y_lo, sacred_y_hi = -0.78 * hh, 0.52 * hh
    ax.plot(
        [-inner_x, inner_x, inner_x, -inner_x, -inner_x],
        [sacred_y_lo, sacred_y_lo, sacred_y_hi, sacred_y_hi, sacred_y_lo],
        color="#253048",
        lw=0.7,
        ls="--",
        zorder=-15,
    )

    note_lines = {int(n.line_id) for n in chart.notes}
    work_vis, classic_vis, ext_vis = _draw_preview_lines(
        ax, chart, world, tau, core_line_count=core_line_count, note_lines=note_lines
    )
    notes_drawn = _draw_preview_notes(ax, chart, world, t_s) if (show_notes and chart.notes) else 0

    for spine in ax.spines.values():
        spine.set_edgecolor("#394663")
        spine.set_linewidth(1.0)
    ax.set_title(
        f"t={t_s:.2f}s (b={tau:.1f}) | W={work_vis} C={classic_vis} E={ext_vis} N={notes_drawn}",
        color="#E6EDF7",
        fontsize=8.5,
        pad=4.0,
    )
    return {
        "t_s": round(t_s, 3),
        "beat": round(tau, 2),
        "visible_work": work_vis,
        "visible_classic": classic_vis,
        "visible_extended": ext_vis,
        "notes_in_view": notes_drawn,
    }


def render_chart_contact_sheet(
    chart: PhigrosChart,
    timestamps: Sequence[float],
    out_path: Path | str,
    *,
    show_notes: bool = True,
    max_frames: int = MAX_PREVIEW_FRAMES,
    core_line_count: int | None = None,
) -> PreviewResult:
    """Render a Phira-faithful multi-frame PNG contact sheet on CPU (Agg backend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dur = max(float(chart.duration_s()), 1.0)
    clamped = sorted({round(max(0.0, min(dur, float(t))), 3) for t in timestamps})[
        : max(1, min(int(max_frames), MAX_PREVIEW_FRAMES))
    ]
    if not clamped:
        clamped = [round(min(dur * 0.25, 2.0), 3)]

    n = len(clamped)
    ncols = 1 if n == 1 else (2 if n in {2, 4} else 3)
    nrows = math.ceil(n / ncols)
    core_cnt = (
        int(core_line_count) if core_line_count is not None else _infer_core_line_count(chart)
    )

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.8 * ncols, 3.45 * nrows),
        dpi=140,
        facecolor="#070910",
        squeeze=False,
    )
    summaries: list[dict[str, Any]] = []
    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        if idx < n:
            summaries.append(
                _draw_single_preview_frame(
                    ax,
                    chart,
                    clamped[idx],
                    core_line_count=core_cnt,
                    show_notes=show_notes,
                )
            )
        else:
            ax.set_visible(False)

    title = chart.meta.name or "Phigros Stage Preview"
    fig.suptitle(
        f"{title}  |  Gold=WorkLines  White=Classic(line.png)  RGB=Extended  "
        "Cyan=Tap  Yellow=Drag  Pink=Flick  Blue=Hold",
        color="#CBD5E1",
        fontsize=9.0,
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    return PreviewResult(
        image_path=target,
        timestamps=tuple(clamped),
        byte_size=target.stat().st_size,
        frame_summaries=tuple(summaries),
    )


class ChoreoWorkspace:
    """Jailed workspace for editing, compiling, checking, and rendering `choreography.py`."""

    def __init__(self, work_dir: Path | str) -> None:
        self.work_dir: Path = Path(work_dir).resolve()
        if not (self.work_dir / "base_chart.json").is_file():
            raise FileNotFoundError(
                f"Workspace {self.work_dir} is missing base_chart.json. "
                "Call `ChoreoWorkspace.init_from_chart(...)` first."
            )
        self.history_dir: Path = self.work_dir / ".history"
        self.previews_dir: Path = self.work_dir / "previews"
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.previews_dir.mkdir(parents=True, exist_ok=True)

        self.dirty: bool = True
        self.last_compile_ok: bool = False
        self.last_compile_legal: bool = False
        self.last_compile_report: dict[str, Any] | None = None
        self.last_good_snapshot: str | None = (
            "v000_choreography.py"
            if (self.history_dir / "v000_choreography.py").is_file()
            else None
        )
        self._preview_counter: int = len(list(self.previews_dir.glob("preview_*.png")))

    @classmethod
    def init_from_chart(
        cls,
        work_dir: Path | str,
        *,
        chart_path: Path | str,
        feature_path: Path | str | None = None,
        feature_meta_path: Path | str | None = None,
        director_plan_path: Path | str | None = None,
        rag_dir: Path | str | None = None,
        audio_path: Path | str | None = None,
        initial_script: str | None = None,
    ) -> ChoreoWorkspace:
        """Create a fresh jailed editing workspace from an exported RPEJSON chart."""
        root = Path(work_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        (root / ".history").mkdir(exist_ok=True)
        (root / "previews").mkdir(exist_ok=True)

        src_chart = Path(chart_path).resolve()
        if not src_chart.is_file():
            raise FileNotFoundError(f"Base chart file not found: {src_chart}")
        chart = _load_rpe_chart(src_chart)
        shutil.copyfile(src_chart, root / "base_chart.json")

        feat_p = Path(feature_path).resolve() if feature_path is not None else None
        fmeta_p = Path(feature_meta_path).resolve() if feature_meta_path is not None else None
        plan_p = Path(director_plan_path).resolve() if director_plan_path is not None else None
        aud_p = Path(audio_path).resolve() if audio_path is not None else None

        outline = _build_audio_outline(
            chart,
            feature_path=feat_p,
            feature_meta_path=fmeta_p,
            director_plan_path=plan_p,
        )
        (root / "audio_outline.json").write_text(
            json.dumps(outline, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        rag_catalog = _build_rag_catalog(rag_dir)
        (root / "rag_catalog.json").write_text(
            json.dumps(rag_catalog, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        script_text = (
            initial_script if initial_script is not None else _INITIAL_CHOREOGRAPHY_TEMPLATE
        )
        choreo_path = root / "choreography.py"
        choreo_path.write_text(script_text, encoding="utf-8", newline="\n")
        (root / ".history" / "v000_choreography.py").write_text(
            script_text, encoding="utf-8", newline="\n"
        )

        meta = {
            "chart_name": chart.meta.name or src_chart.stem,
            "duration_s": outline["duration_s"],
            "bpm": outline["bpm"],
            "n_notes": len(chart.notes),
            "n_base_lines": len(chart.lines),
            "core_line_count": outline["core_line_count"],
            "difficulty": chart.meta.difficulty,
            "rag_dir": str(rag_dir) if rag_dir is not None else None,
            "audio_path": str(aud_p) if aud_p is not None and aud_p.is_file() else None,
        }
        (root / "workspace_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return cls(root)

    @property
    def can_finish(self) -> bool:
        """True only when current `choreography.py` has been compiled & passed all checks."""
        return (not self.dirty) and self.last_compile_ok and self.last_compile_legal

    def overview(self) -> dict[str, Any]:
        """Compact workspace summary for agent initialization prompts."""
        meta = json.loads((self.work_dir / "workspace_meta.json").read_text(encoding="utf-8"))
        files = sorted(
            p.name for p in self.work_dir.iterdir() if p.is_file() and not p.name.startswith(".")
        )
        return {
            **meta,
            "work_dir": str(self.work_dir),
            "files": files,
            "editable_entry": "choreography.py",
        }

    def resolve_jailed_path(self, rel_path: str, *, writable: bool = False) -> Path:
        """Resolve `rel_path` strictly inside `work_dir` and enforce immutability rules."""
        cleaned = str(rel_path).strip()
        if not cleaned:
            raise WorkspaceSecurityError("Path must not be empty.")
        raw_p = Path(cleaned)
        if raw_p.is_absolute():
            raise WorkspaceSecurityError(
                f"Absolute paths are forbidden in jailed workspace: {rel_path}"
            )
        candidate = (self.work_dir / raw_p).resolve()
        if not candidate.is_relative_to(self.work_dir):
            raise WorkspaceSecurityError(f"Path escapes workspace jail: {rel_path}")

        rel_parts = candidate.relative_to(self.work_dir).parts
        if writable:
            if not rel_parts:
                raise WorkspaceSecurityError("Cannot overwrite workspace root directory.")
            if rel_parts[0] in IMMUTABLE_DIRS:
                raise WorkspaceSecurityError(f"Directory `{rel_parts[0]}` is read-only.")
            if candidate.name in IMMUTABLE_WORKSPACE_FILES:
                raise WorkspaceSecurityError(
                    f"File `{candidate.name}` is immutable; edit `choreography.py` instead."
                )
            if candidate.suffix.lower() != ".py":
                raise WorkspaceSecurityError(
                    f"Only Python choreography scripts (*.py) are writable, got `{candidate.name}`."
                )
        return candidate

    def read_file(self, path: str, *, start_line: int = 1, end_line: int = 120) -> dict[str, Any]:
        """Read a slice of lines (1-indexed inclusive) from a jailed workspace file."""
        target = self.resolve_jailed_path(path, writable=False)
        if not target.is_file():
            raise FileNotFoundError(f"File not found in workspace: {path}")
        lines = target.read_text(encoding="utf-8").splitlines()
        total = len(lines)
        lo = max(1, int(start_line))
        hi = min(total, max(lo, int(end_line)))
        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(lo, hi + 1)]
        return {
            "path": str(target.relative_to(self.work_dir).as_posix()),
            "total_lines": total,
            "start_line": lo,
            "end_line": hi,
            "content": "\n".join(numbered),
        }

    def grep_file(
        self,
        pattern: str,
        *,
        path: str = "choreography.py",
        max_matches: int = 30,
    ) -> dict[str, Any]:
        """Search a jailed file by regex (falling back to literal substring if regex is invalid)."""
        target = self.resolve_jailed_path(path, writable=False)
        if not target.is_file():
            raise FileNotFoundError(f"File not found in workspace: {path}")
        try:
            rx = re.compile(pattern)
            used_regex = True
        except re.error:
            rx = re.compile(re.escape(pattern))
            used_regex = False

        matches: list[dict[str, Any]] = []
        total_matches = 0
        limit = max(1, int(max_matches))
        for line_no, text in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
            if rx.search(text):
                total_matches += 1
                if len(matches) < limit:
                    matches.append({"line_no": line_no, "text": text})
        return {
            "path": str(target.relative_to(self.work_dir).as_posix()),
            "pattern": pattern,
            "used_regex": used_regex,
            "total_matches": total_matches,
            "truncated": total_matches > len(matches),
            "matches": matches,
        }

    def _next_snapshot_path(self, filename: str) -> Path:
        existing = sorted(self.history_dir.glob(f"v*_{filename}"))
        next_num = 1
        for p in existing:
            m = re.match(r"^v(\d+)_", p.name)
            if m:
                next_num = max(next_num, int(m.group(1)) + 1)
        return self.history_dir / f"v{next_num:03d}_{filename}"

    def list_snapshots(self, filename: str = "choreography.py") -> list[str]:
        """Return chronological `.history/` snapshot filenames for `filename`."""
        return sorted(p.name for p in self.history_dir.glob(f"v*_{filename}"))

    def edit_file(self, path: str, target: str, replacement: str) -> dict[str, Any]:
        """Apply an exact unique text replacement with automatic `.history/` backup snapshot."""
        file_p = self.resolve_jailed_path(path, writable=True)
        if not file_p.is_file():
            raise FileNotFoundError(f"Editable file not found: {path}")
        if not target:
            raise ValueError("`target` must be a non-empty exact substring from the file.")

        original = file_p.read_text(encoding="utf-8")
        occurrences = original.count(target)
        if occurrences == 0:
            raise ValueError(
                f"Target text not found in `{path}`. Use `read_file` to copy exact lines."
            )
        if occurrences > 1:
            raise ValueError(
                f"Target text matched {occurrences} times in `{path}`; "
                "include more surrounding lines so the match is unique."
            )

        snap_path = self._next_snapshot_path(file_p.name)
        snap_path.write_text(original, encoding="utf-8", newline="\n")

        updated = original.replace(target, replacement, 1)
        file_p.write_text(updated, encoding="utf-8", newline="\n")

        self.dirty = True
        self.last_compile_ok = False
        self.last_compile_legal = False
        return {
            "path": str(file_p.relative_to(self.work_dir).as_posix()),
            "snapshot": snap_path.name,
            "lines_before": len(original.splitlines()),
            "lines_after": len(updated.splitlines()),
            "delta_lines": len(updated.splitlines()) - len(original.splitlines()),
        }

    def rollback(self, snapshot_name: str | None = None) -> dict[str, Any]:
        """Restore `choreography.py` from `.history/` (latest snapshot if `snapshot_name` is None)."""
        snaps = self.list_snapshots("choreography.py")
        if not snaps:
            raise FileNotFoundError("No backup snapshots exist in .history/.")
        chosen = snapshot_name if snapshot_name is not None else snaps[-1]
        snap_p = (self.history_dir / chosen).resolve()
        if not snap_p.is_relative_to(self.history_dir) or not snap_p.is_file():
            raise FileNotFoundError(f"Snapshot not found: {chosen}")

        restored = snap_p.read_text(encoding="utf-8")
        (self.work_dir / "choreography.py").write_text(restored, encoding="utf-8", newline="\n")
        self.dirty = True
        self.last_compile_ok = False
        self.last_compile_legal = False
        return {
            "restored_snapshot": snap_p.name,
            "lines": len(restored.splitlines()),
        }

    def inspect_audio(self, start_s: float, end_s: float) -> dict[str, Any]:
        """Return musical sections, 20 Hz onset peaks, and note density inside `[start_s, end_s]`."""
        outline = json.loads((self.work_dir / "audio_outline.json").read_text(encoding="utf-8"))
        dur = float(outline.get("duration_s", 1.0))
        a = max(0.0, min(dur, float(start_s)))
        b = max(a, min(dur, float(end_s)))

        sections = [
            s
            for s in outline.get("sections", [])
            if float(s.get("end_s", 0.0)) > a and float(s.get("start_s", 0.0)) < b
        ]
        onsets = [
            pk for pk in outline.get("onset_peaks", []) if a <= float(pk.get("t_s", -1.0)) <= b
        ]
        # Keep top 32 peaks by strength (re-sorted chronologically) so tool responses stay lean.
        if len(onsets) > 32:
            top = sorted(onsets, key=lambda p: float(p.get("strength", 0.0)), reverse=True)[:32]
            onsets = sorted(top, key=lambda p: float(p.get("t_s", 0.0)))

        density = [
            row
            for row in outline.get("note_density_2s", [])
            if float(row.get("end_s", 0.0)) > a and float(row.get("start_s", 0.0)) < b
        ]
        total_notes_span = sum(int(r.get("n_notes", 0)) for r in density)
        peak_nps = max((float(r.get("nps", 0.0)) for r in density), default=0.0)
        return {
            "start_s": round(a, 3),
            "end_s": round(b, 3),
            "duration_s": round(dur, 3),
            "bpm": outline.get("bpm"),
            "source": outline.get("source"),
            "sections": sections,
            "onset_peaks": onsets,
            "total_notes_in_span": total_notes_span,
            "peak_nps": round(peak_nps, 2),
            "note_density_2s": density,
        }

    def compile_and_check(
        self,
        *,
        enable_extended: bool = True,
        timeout_s: float = DEFAULT_COMPILE_TIMEOUT_S,
    ) -> dict[str, Any]:
        """Compile `choreography.py` in a clean CPU-only subprocess and run all legality checks."""
        compiled_path = self.work_dir / "compiled_chart.json"
        result_path = self.work_dir / ".last_compile_result.json"
        if result_path.exists():
            result_path.unlink()

        cmd = [
            sys.executable,
            "-m",
            "beatmorph_liner.agent.workspace",
            "--compile",
            str(self.work_dir),
            "--out-chart",
            str(compiled_path),
            "--out-report",
            str(result_path),
        ]
        if not enable_extended:
            cmd.append("--no-extended")

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.work_dir),
                env=_build_safe_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=max(1.0, float(timeout_s)),
                check=False,
            )
        except subprocess.TimeoutExpired:
            report: dict[str, Any] = {
                "ok": False,
                "legal": False,
                "error_type": "TimeoutExpired",
                "error_message": f"choreography.py timed out after {timeout_s:.1f}s.",
            }
            self.last_compile_ok = False
            self.last_compile_legal = False
            self.last_compile_report = report
            return report

        if result_path.is_file():
            report = json.loads(result_path.read_text(encoding="utf-8"))
        else:
            report = {
                "ok": False,
                "legal": False,
                "error_type": "SubprocessError",
                "error_message": f"Compile worker exited with code {proc.returncode}.",
                "stderr": (proc.stderr or "")[-1200:],
            }

        ok = bool(report.get("ok"))
        legal = bool(report.get("legal"))
        self.last_compile_ok = ok
        self.last_compile_legal = legal
        self.last_compile_report = report
        if ok:
            self.dirty = False
            good_snap = self.history_dir / "last_good_choreography.py"
            shutil.copyfile(self.work_dir / "choreography.py", good_snap)
            self.last_good_snapshot = good_snap.name
        return report

    def render_preview(
        self,
        timestamps: Sequence[float],
        *,
        show_notes: bool = True,
        max_frames: int = MAX_PREVIEW_FRAMES,
        out_path: Path | str | None = None,
    ) -> PreviewResult:
        """Render a Phira-faithful PNG contact sheet of the latest compiled (or base) chart."""
        compiled = self.work_dir / "compiled_chart.json"
        src = (
            compiled
            if (compiled.is_file() and not self.dirty)
            else (self.work_dir / "base_chart.json")
        )
        chart = _load_rpe_chart(src)
        meta = json.loads((self.work_dir / "workspace_meta.json").read_text(encoding="utf-8"))
        core_cnt = int(meta.get("core_line_count") or _infer_core_line_count(chart))

        if out_path is None:
            self._preview_counter += 1
            target = self.previews_dir / f"preview_{self._preview_counter:03d}.png"
        else:
            target = Path(out_path)
        return render_chart_contact_sheet(
            chart,
            timestamps,
            target,
            show_notes=show_notes,
            max_frames=max_frames,
            core_line_count=core_cnt,
        )

    def export_final(self, *, pez_name: str = "chart.pez") -> tuple[Path, Path | None]:
        """Export verified `compiled_chart.json` -> `chart.json` (and optional `.pez` package)."""
        if not self.can_finish:
            raise RuntimeError(
                "Cannot export final chart before `compile_and_check()` passes cleanly."
            )
        compiled = self.work_dir / "compiled_chart.json"
        if not compiled.is_file():
            raise FileNotFoundError("compiled_chart.json missing despite compile_and_check ok.")
        final_chart_path = self.work_dir / "chart.json"
        shutil.copyfile(compiled, final_chart_path)

        meta = json.loads((self.work_dir / "workspace_meta.json").read_text(encoding="utf-8"))
        audio_raw = meta.get("audio_path")
        pez_path: Path | None = None
        if audio_raw and Path(audio_raw).is_file():
            chart = _load_rpe_chart(final_chart_path)
            target_pez = self.work_dir / pez_name
            spec = PhiraExportSpec(
                chart=chart,
                music=Path(audio_raw),
                name=chart.meta.name or "BeatMorph-ChoreoAgent",
                composer=chart.meta.composer or "Unknown",
                charter=chart.meta.charter or "BeatMorph-ChoreoAgent",
                difficulty=float(chart.meta.difficulty or 15.0),
                level=chart.meta.level_text or "Lv.15",
                music_duration_s=float(meta.get("duration_s") or chart.duration_s()),
                generated=True,
            )
            export_phira_package(spec, target_pez)
            pez_path = target_pez
        return final_chart_path, pez_path


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BeatMorph Choreography Workspace Compile Worker")
    parser.add_argument("--compile", required=True, help="Workspace directory")
    parser.add_argument("--out-chart", required=True, help="Output RPEJSON path")
    parser.add_argument("--out-report", required=True, help="Output JSON report path")
    parser.add_argument("--no-extended", action="store_true", help="Disable extended channel")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = _run_compile_in_process(
        work_dir=Path(args.compile).resolve(),
        enable_extended=not bool(args.no_extended),
        output_chart_path=Path(args.out_chart).resolve(),
    )
    Path(args.out_report).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(_cli_main())


__all__ = [
    "DEFAULT_COMPILE_TIMEOUT_S",
    "IMMUTABLE_DIRS",
    "IMMUTABLE_WORKSPACE_FILES",
    "MAX_PREVIEW_FRAMES",
    "ChoreoWorkspace",
    "PreviewResult",
    "WorkspaceSecurityError",
    "encode_png_base64",
    "render_chart_contact_sheet",
]
