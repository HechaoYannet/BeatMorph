"""Layer 1A 工作线自适应 RDP + RPE 缓动反编译器（v0.3：向量化采样 + 阶跃硬断点切分）。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from beatmorph.core.contracts import (
    EASING_FUNCS,
    RPE_ALPHA_MAX,
    RPE_EVENT_TAIL_BEATS,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    JudgeLine,
    PhigrosChart,
)
from beatmorph.core.logging import get_logger
from beatmorph.data.cleaning import clean_chart_for_training
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.field.grid import seconds_to_tau
from beatmorph_liner.compiler import compile_working_lines
from beatmorph_liner.dsl import ChoreographyProgram, ScalarSegment, WorkingLineSpec

logger = get_logger("liner.decompiler")

#: 覆盖线性、In/Out 正弦/二次/三次/四次与 OutExpo 的精简缓动集合
CANDIDATE_EASINGS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 9, 12, 16)
_MAX_SAMPLE_BEATS: int = 1200
_DEFAULT_FALLBACK_SPEED: float = 10.0


@dataclass(frozen=True, slots=True)
class DecompileConfig:
    """Layer 1A 曲线简化反编译容差与采样粒度配置。"""

    pos_tol_norm: float = 0.015
    rot_tol_deg: float = 2.0
    opacity_tol: float = 0.02
    speed_tol: float = 0.08
    grid_step_beats: float = 0.25
    max_segments_per_track: int = 128
    pos_jump_tol_norm: float = 0.22
    rot_jump_tol_deg: float = 40.0
    opacity_jump_tol: float = 0.35
    speed_jump_tol: float = 2.0


@dataclass(frozen=True, slots=True)
class DecompileStats:
    """单张谱面反编译后的压缩率与重构误差指标。"""

    n_working_lines: int
    raw_keyframes: int
    decompiled_segments: int
    compression_ratio: float
    max_pos_err_rpe: float
    max_rot_err_deg: float
    max_alpha_err_raw: float


def _count_finite_keyframes(line: JudgeLine) -> int:
    total = 0
    for layer in line.event_layers:
        for track_name in ("move_x", "move_y", "rotate", "alpha", "speed"):
            for kf in getattr(layer, track_name):
                if kf.end_time.to_beats() < RPE_EVENT_TAIL_BEATS:
                    total += 1
    return total


def _collect_chart_sample_beats(
    chart: PhigrosChart,
    work_ids: list[int],
    total_beats: float,
    step_beats: float,
) -> list[float]:
    beats: set[float] = {0.0, float(total_beats)}
    n_grid = max(1, math.floor(total_beats / step_beats))
    for i in range(n_grid + 1):
        beats.add(round(min(total_beats, float(i) * step_beats), 6))

    knot_beats: list[float] = []
    for lid in work_ids:
        line = chart.lines[lid]
        for layer in line.event_layers:
            for track_name in ("move_x", "move_y", "rotate", "alpha", "speed"):
                for kf in getattr(layer, track_name):
                    st = kf.start_time.to_beats()
                    et = kf.end_time.to_beats()
                    if 0.0 <= st <= total_beats:
                        knot_beats.append(round(st, 6))
                    if 0.0 <= et <= total_beats and et < RPE_EVENT_TAIL_BEATS:
                        knot_beats.append(round(et, 6))
    if len(knot_beats) > _MAX_SAMPLE_BEATS:
        stride = max(1, len(knot_beats) // _MAX_SAMPLE_BEATS)
        knot_beats = knot_beats[::stride]
    beats.update(knot_beats)
    ordered = sorted(beats)
    if len(ordered) > _MAX_SAMPLE_BEATS:
        stride = max(1, len(ordered) // _MAX_SAMPLE_BEATS)
        sampled = ordered[::stride]
        if sampled[-1] != ordered[-1]:
            sampled.append(ordered[-1])
        return sampled
    return ordered


def _fit_best_easing(
    times: list[float],
    vals: list[float],
    lo: int,
    hi: int,
) -> tuple[int, float, int]:
    v0 = vals[lo]
    v1 = vals[hi]
    t0 = times[lo]
    t1 = times[hi]
    span = t1 - t0
    if span <= 1e-9 or (
        max(abs(vals[k] - v0) for k in range(lo, hi + 1)) <= 1e-7 and abs(v1 - v0) <= 1e-7
    ):
        return 1, 0.0, (lo + hi) // 2

    best_ease = 1
    best_err = math.inf
    best_split = (lo + hi) // 2
    for ease_id in CANDIDATE_EASINGS:
        fn = EASING_FUNCS[ease_id - 1]
        cur_err = -1.0
        cur_split = (lo + hi) // 2
        for k in range(lo + 1, hi):
            u = (times[k] - t0) / span
            pred = v0 + (v1 - v0) * float(fn(u))
            err = abs(vals[k] - pred)
            if err > cur_err:
                cur_err = err
                cur_split = k
        cur_err = max(cur_err, 0.0)
        if cur_err < best_err - 1e-9:
            best_err = cur_err
            best_ease = ease_id
            best_split = cur_split
    return best_ease, best_err, best_split


def _rdp_simplify_range(
    times: list[float],
    vals: list[float],
    lo_bound: int,
    hi_bound: int,
    tol: float,
) -> list[tuple[int, int, int]]:
    spans: list[tuple[int, int, int]] = []

    def _recurse(lo: int, hi: int, depth: int) -> None:
        if hi <= lo:
            return
        ease_id, err, split_idx = _fit_best_easing(times, vals, lo, hi)
        if err <= tol or hi - lo <= 1 or depth >= 11:
            spans.append((lo, hi, ease_id))
            return
        mid = max(lo + 1, min(hi - 1, split_idx))
        _recurse(lo, mid, depth + 1)
        _recurse(mid, hi, depth + 1)

    _recurse(lo_bound, hi_bound, 0)
    merged: list[tuple[int, int, int]] = []
    for span in spans:
        if merged:
            prev_lo = merged[-1][0]
            ease_id, err, _ = _fit_best_easing(times, vals, prev_lo, span[1])
            if err <= tol:
                merged[-1] = (prev_lo, span[1], ease_id)
                continue
        merged.append(span)
    return merged


def _find_jump_splits(
    times: list[float],
    vals: list[float],
    *,
    jump_tol: float,
    step_beats: float,
) -> list[int]:
    """检测瞬移或硬切换断点（相邻高变化且间隔短），禁止跨越断点拟合缓动。"""
    splits: list[int] = []
    max_dt = 1.5 * step_beats
    for i in range(len(times) - 1):
        dt = times[i + 1] - times[i]
        if dt <= max_dt and abs(vals[i + 1] - vals[i]) > jump_tol:
            splits.append(i)
    return splits


def _rdp_with_jumps(
    times: list[float],
    vals: list[float],
    *,
    tol: float,
    jump_tol: float,
    step_beats: float,
) -> list[ScalarSegment]:
    jump_indices = _find_jump_splits(times, vals, jump_tol=jump_tol, step_beats=step_beats)
    spans: list[tuple[int, int, int]] = []
    cur_lo = 0
    for j_idx in jump_indices:
        if j_idx > cur_lo:
            spans.extend(_rdp_simplify_range(times, vals, cur_lo, j_idx, tol))
        spans.append((j_idx, j_idx + 1, 1))
        cur_lo = j_idx + 1
    if len(times) - 1 > cur_lo:
        spans.extend(_rdp_simplify_range(times, vals, cur_lo, len(times) - 1, tol))

    return [
        ScalarSegment(
            start_beat=round(times[lo], 4),
            end_beat=round(times[hi], 4),
            start_val=round(vals[lo], 5),
            end_val=round(vals[hi], 5),
            easing_type=ease_id,
        )
        for lo, hi, ease_id in spans
    ]


def _simplify_track(
    times: list[float],
    vals: list[float],
    *,
    tol: float,
    jump_tol: float,
    step_beats: float,
    max_segments: int,
) -> tuple[ScalarSegment, ...]:
    if len(times) < 2:
        v = round(vals[0], 5) if vals else 0.0
        return (ScalarSegment(start_beat=0.0, end_beat=1.0, start_val=v, end_val=v, easing_type=1),)
    cur_tol = float(tol)
    segs = _rdp_with_jumps(
        times,
        vals,
        tol=cur_tol,
        jump_tol=jump_tol,
        step_beats=step_beats,
    )
    for _ in range(4):
        if len(segs) <= max_segments:
            break
        cur_tol *= 1.8
        segs = _rdp_with_jumps(
            times,
            vals,
            tol=cur_tol,
            jump_tol=jump_tol,
            step_beats=step_beats,
        )
    return tuple(segs)


def decompile_working_lines(
    chart: PhigrosChart,
    *,
    config: DecompileConfig | None = None,
) -> tuple[ChoreographyProgram, DecompileStats]:
    """利用向量化世界轨采样与阶跃预切分，将工作线反编译为紧凑 ChoreographyProgram。"""
    cfg = config if config is not None else DecompileConfig()
    if chart.notes:
        cleaned = clean_chart_for_training(chart)
        work_chart = cleaned.chart
        work_ids = [
            idx for idx in range(len(work_chart.lines)) if idx not in cleaned.driver_only_lines
        ]
    else:
        work_chart = chart
        work_ids = list(range(len(work_chart.lines)))

    dur_s = max(1.0, float(work_chart.duration_s()))
    total_beats = max(1.0, float(seconds_to_tau(dur_s, work_chart.bpm_points)))
    times = _collect_chart_sample_beats(work_chart, work_ids, total_beats, cfg.grid_step_beats)
    times_arr = np.asarray(times, dtype=np.float64)
    # 向量化求值：shape (K_work_plus_drivers, N_t, 5) -> [move_x, move_y, rotate, alpha, speed]
    orig_tracks = sample_world_tracks(work_chart, times_arr).numpy()

    raw_kfs = 0
    specs: list[WorkingLineSpec] = []
    for slot_id, orig_idx in enumerate(work_ids):
        line = work_chart.lines[orig_idx]
        raw_kfs += _count_finite_keyframes(line)
        has_speed = any(bool(layer.speed) for layer in line.event_layers)

        xs = (orig_tracks[orig_idx, :, 0] / RPE_STAGE_HALF_WIDTH).tolist()
        ys = (orig_tracks[orig_idx, :, 1] / RPE_STAGE_HALF_HEIGHT).tolist()
        rots = orig_tracks[orig_idx, :, 2].tolist()
        opacities = np.clip(orig_tracks[orig_idx, :, 3] / RPE_ALPHA_MAX, 0.0, 1.0).tolist()
        speeds = (
            orig_tracks[orig_idx, :, 4].tolist()
            if has_speed
            else [_DEFAULT_FALLBACK_SPEED] * len(times)
        )

        specs.append(
            WorkingLineSpec(
                slot_id=slot_id,
                name=line.name or f"WorkLine{slot_id}",
                is_cover=int(line.is_cover),
                x_norm=_simplify_track(
                    times,
                    xs,
                    tol=cfg.pos_tol_norm,
                    jump_tol=cfg.pos_jump_tol_norm,
                    step_beats=cfg.grid_step_beats,
                    max_segments=cfg.max_segments_per_track,
                ),
                y_norm=_simplify_track(
                    times,
                    ys,
                    tol=cfg.pos_tol_norm,
                    jump_tol=cfg.pos_jump_tol_norm,
                    step_beats=cfg.grid_step_beats,
                    max_segments=cfg.max_segments_per_track,
                ),
                rotate_deg=_simplify_track(
                    times,
                    rots,
                    tol=cfg.rot_tol_deg,
                    jump_tol=cfg.rot_jump_tol_deg,
                    step_beats=cfg.grid_step_beats,
                    max_segments=cfg.max_segments_per_track,
                ),
                opacity=_simplify_track(
                    times,
                    opacities,
                    tol=cfg.opacity_tol,
                    jump_tol=cfg.opacity_jump_tol,
                    step_beats=cfg.grid_step_beats,
                    max_segments=cfg.max_segments_per_track,
                ),
                speed=_simplify_track(
                    times,
                    speeds,
                    tol=cfg.speed_tol,
                    jump_tol=cfg.speed_jump_tol,
                    step_beats=cfg.grid_step_beats,
                    max_segments=cfg.max_segments_per_track,
                ),
            ),
        )

    program = ChoreographyProgram(total_beats=round(total_beats, 4), working_lines=tuple(specs))
    recompiled_lines = compile_working_lines(program)
    recompiled_chart = work_chart.model_copy(update={"lines": recompiled_lines, "notes": []})
    rec_tracks = sample_world_tracks(recompiled_chart, times_arr).numpy()

    max_pos_err = 0.0
    max_rot_err = 0.0
    max_alpha_err = 0.0
    decompiled_segs = 0
    for slot_id, orig_idx in enumerate(work_ids):
        spec = specs[slot_id]
        decompiled_segs += (
            len(spec.x_norm)
            + len(spec.y_norm)
            + len(spec.rotate_deg)
            + len(spec.opacity)
            + len(spec.speed)
        )
        dx = orig_tracks[orig_idx, :, 0] - rec_tracks[slot_id, :, 0]
        dy = orig_tracks[orig_idx, :, 1] - rec_tracks[slot_id, :, 1]
        max_pos_err = max(max_pos_err, float(np.max(np.hypot(dx, dy))))
        max_rot_err = max(
            max_rot_err,
            float(np.max(np.abs(orig_tracks[orig_idx, :, 2] - rec_tracks[slot_id, :, 2]))),
        )
        a_orig = np.clip(orig_tracks[orig_idx, :, 3], 0.0, RPE_ALPHA_MAX)
        a_rec = np.clip(rec_tracks[slot_id, :, 3], 0.0, RPE_ALPHA_MAX)
        max_alpha_err = max(max_alpha_err, float(np.max(np.abs(a_orig - a_rec))))

    ratio = (float(raw_kfs) / float(decompiled_segs)) if decompiled_segs > 0 else 1.0
    stats = DecompileStats(
        n_working_lines=len(specs),
        raw_keyframes=raw_kfs,
        decompiled_segments=decompiled_segs,
        compression_ratio=round(ratio, 3),
        max_pos_err_rpe=round(max_pos_err, 4),
        max_rot_err_deg=round(max_rot_err, 4),
        max_alpha_err_raw=round(max_alpha_err, 4),
    )
    logger.debug(
        "decompiled_working_lines",
        extra={
            "n_working_lines": stats.n_working_lines,
            "raw_keyframes": stats.raw_keyframes,
            "decompiled_segments": stats.decompiled_segments,
            "compression_ratio": stats.compression_ratio,
        },
    )
    return program, stats


__all__ = [
    "CANDIDATE_EASINGS",
    "DecompileConfig",
    "DecompileStats",
    "decompile_working_lines",
]
