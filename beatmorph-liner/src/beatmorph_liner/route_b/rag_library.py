"""Route B v3 真实人类高分原谱装饰片段 RAG 挖掘、检索与安全移植库。

核心职责：
1. **高分人类原谱挖掘（`build_human_motif_rag_index`）**：
   扫描 `calib_corpus_features.json` 中的 `ranked_gold + unranked_high` 纯 RPEJSON 谱面
   （严格剔除 `chart_id == 15831`《赴大荒》与全部 `pairs_5800_v2.json` `test` 分片防泄漏），
   抽取纯净 `line.png` 无音符装饰窗（`4–24` 拍、`2–8` 活跃线、`<= 20` 压缩缓动节点/线），
   关联 75 Hz MERT 1024 维片段平均嵌入与 `RagMotifSummary` 语义摘要，去重落盘至
   `outputs/liner_rag_v3/{human_motif_rag.json, human_motif_embeddings.npz}`。
2. **声学 + 语义混合检索（`HumanMotifRagIndex.retrieve`）**：
   融合 1024 维 MERT 余弦相似度、标签/说明词项重叠、曲式原型匹配与评分质量先验，
   供 Track 1 自动编排与 Track 2 Omni 导演共同调用。
3. **安全移植编译器（`build_rag_clip_track_keyframes` / `compile_rag_clip_to_lines`）**：
   将相对拍节点通过 `seconds_to_tau` + `beat_from_tau` 精确映射至目标曲目时间窗，
   强制坐标钳位、透明度封顶柔化与 `[0, 0, 1]` 全程无空洞覆盖，绝不污染扩展轨或工作线。
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    Beat,
    BpmPoint,
    EventKeyframe,
    EventLayer,
    JudgeLine,
)
from beatmorph.core.contracts.phigros import EASING_FUNCS, normalize_easing_type
from beatmorph.field.grid import seconds_to_tau, tau_to_seconds
from beatmorph.io.formats.rpejson.writer import beat_from_tau
from beatmorph_liner.route_b.scene_ir import (
    CLASSIC_MAX_LINES_PER_CUE,
    RagMotifMatch,
    RagMotifSummary,
)
from beatmorph_liner.route_b.schema import MERT_FEAT_DIM, StageArchetype

#: 默认落盘目录与防泄漏默认排除表（《赴大荒》+ 4 首未见 test 评估曲）
DEFAULT_RAG_DIR: Final[Path] = Path("outputs/liner_rag_v3")
DEFAULT_CALIB_CORPUS_PATH: Final[Path] = Path(
    "outputs/liner_eval_v3_calib/calib_corpus_features.json"
)
DEFAULT_PAIRS_PATH: Final[Path] = Path(
    r"D:\otherProject\BeatMorph\data\processed\pairs_5800_v2.json"
)
DEFAULT_EXCLUDED_CHART_IDS: Final[frozenset[int]] = frozenset({15831, 11616, 51352, 9668, 54604})

_ZERO_BEAT: Final[Beat] = Beat(i=0, n=0, d=1)
_DEFAULT_SPEED: Final[float] = 10.0
_MAX_KNOTS_PER_LINE: Final[int] = 20
_MIN_WIN_BEATS: Final[float] = 4.0
_MAX_WIN_BEATS: Final[float] = 24.0
_SAMPLE_DT_BEATS: Final[float] = 0.25
_EASE_LINEAR: Final[int] = 1
_EASE_OUT_QUAD: Final[int] = 4
_EASE_IN_QUAD: Final[int] = 5
_EASE_IN_OUT_SINE: Final[int] = 6
_EASE_OUT_CUBIC: Final[int] = 8
_EASE_IN_CUBIC: Final[int] = 9
_EASE_OUT_CIRC: Final[int] = 18


class RagLineTrack(BaseModel):
    """单条经典装饰线的紧凑相对轨迹：每个节点为 `(u, x_px, y_px, rot_deg, alpha, easing)`。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    knots: tuple[tuple[float, float, float, float, float, int], ...] = Field(..., min_length=2)


class RagMotifClip(BaseModel):
    """完整可移植的人类经典装饰表演片段（元数据摘要 + 紧凑多线轨迹）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: RagMotifSummary
    lines: tuple[RagLineTrack, ...] = Field(..., min_length=1, max_length=CLASSIC_MAX_LINES_PER_CUE)


@dataclass(frozen=True, slots=True)
class _MineTask:
    chart_id: int
    name: str
    rating: float
    stratum: str
    chart_path: str
    feature_path: str
    info_offset_s: float


def _beat_triple_to_float(raw: object) -> float:
    if isinstance(raw, list | tuple) and len(raw) == 3:
        d = float(raw[2]) if float(raw[2]) > 0.0 else 1.0
        return float(raw[0]) + float(raw[1]) / d
    if isinstance(raw, int | float):
        return float(raw)
    return 0.0


def _parse_bpm_points(raw_chart: dict[str, Any]) -> list[BpmPoint]:
    pts: list[BpmPoint] = []
    for item in raw_chart.get("BPMList") or []:
        bpm = float(item.get("bpm", 120.0))
        if bpm <= 1.0 or not math.isfinite(bpm):
            continue
        t_b = max(0.0, _beat_triple_to_float(item.get("startTime", [0, 0, 1])))
        pts.append(BpmPoint(time_beats=t_b, bpm=bpm))
    if not pts:
        return [BpmPoint(time_beats=0.0, bpm=120.0)]
    pts.sort(key=lambda p: p.time_beats)
    dedup: list[BpmPoint] = []
    for pt in pts:
        if dedup and abs(pt.time_beats - dedup[-1].time_beats) < 1e-6:
            dedup[-1] = pt
        else:
            dedup.append(pt)
    if dedup[0].time_beats > 0.0:
        dedup.insert(0, BpmPoint(time_beats=0.0, bpm=dedup[0].bpm))
    return dedup


def _has_non_classic_extended(raw_line: dict[str, Any]) -> bool:
    ext = raw_line.get("extended")
    if not isinstance(ext, dict):
        return False
    if ext.get("textEvents") or ext.get("gifEvents"):
        return True
    for scale_key in ("scaleXEvents", "scaleYEvents"):
        for ev in ext.get(scale_key) or []:
            s_v = float(ev.get("start", 1.0)) if isinstance(ev.get("start"), int | float) else 1.0
            e_v = float(ev.get("end", 1.0)) if isinstance(ev.get("end"), int | float) else 1.0
            if abs(s_v - 1.0) > 0.06 or abs(e_v - 1.0) > 0.06:
                return True
    for ev in ext.get("colorEvents") or []:
        for key in ("start", "end"):
            rgb = ev.get(key)
            if (
                isinstance(rgb, list | tuple)
                and len(rgb) == 3
                and any(abs(int(c) - 255) > 12 for c in rgb)
            ):
                return True
    return False


def _is_pure_classic_decor_line(raw_line: dict[str, Any]) -> bool:
    if raw_line.get("notes"):
        return False
    if raw_line.get("attachUI"):
        return False
    tex = str(raw_line.get("Texture") or "").strip().lower()
    if tex not in {"", "line.png"}:
        return False
    return not _has_non_classic_extended(raw_line)


def _eval_eased_progress(
    prog: NDArray[np.float64], ease: int, el: float, er: float
) -> NDArray[np.float64]:
    fn = EASING_FUNCS[ease - 1]
    lo = min(max(el, 0.0), 1.0)
    hi = min(max(er, 0.0), 1.0)
    if hi <= lo:
        lo, hi = 0.0, 1.0
    if (lo, hi) == (0.0, 1.0):
        return np.array([float(fn(float(p))) for p in prog], dtype=np.float64)
    f_lo, f_hi = float(fn(lo)), float(fn(hi))
    span = f_hi - f_lo
    if abs(span) < 1e-9:
        return np.full(prog.size, f_lo, dtype=np.float64)
    return np.array(
        [(float(fn(lo + float(p) * (hi - lo))) - f_lo) / span for p in prog],
        dtype=np.float64,
    )


def _eval_raw_events_on_grid(
    events: Sequence[dict[str, Any]],
    t_grid: NDArray[np.float64],
    default: float,
) -> NDArray[np.float64]:
    """在拍网格 `t_grid` 上快速求值原始 RPE 单轨事件数组。"""
    n_t = int(t_grid.size)
    if not events:
        return np.full(n_t, default, dtype=np.float64)

    parsed: list[tuple[float, float, float, float, int, float, float]] = []
    for ev in events:
        s_raw, e_raw = ev.get("start"), ev.get("end")
        if not isinstance(s_raw, int | float) or not isinstance(e_raw, int | float):
            continue
        parsed.append(
            (
                _beat_triple_to_float(ev.get("startTime", [0, 0, 1])),
                _beat_triple_to_float(ev.get("endTime", [0, 0, 1])),
                float(s_raw),
                float(e_raw),
                normalize_easing_type(ev.get("easingType", 1)),
                float(ev.get("easingLeft", 0.0)),
                float(ev.get("easingRight", 1.0)),
            )
        )
    if not parsed:
        return np.full(n_t, default, dtype=np.float64)

    parsed.sort(key=lambda item: item[0])
    out = np.full(n_t, parsed[0][2], dtype=np.float64)
    for st, et, sv, ev_val, ease, el, er in parsed:
        i0 = int(np.searchsorted(t_grid, st, side="left"))
        if i0 >= n_t:
            continue
        if et <= st + 1e-9:
            out[i0:] = ev_val
            continue
        i1 = int(np.searchsorted(t_grid, et, side="right"))
        if i1 > i0:
            prog = np.clip((t_grid[i0:i1] - st) / (et - st), 0.0, 1.0)
            out[i0:i1] = sv + (ev_val - sv) * _eval_eased_progress(prog, ease, el, er)
        if i1 < n_t:
            out[i1:] = ev_val
    return out


def _eval_raw_line_local(
    raw_line: dict[str, Any],
    t_grid: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    n_t = int(t_grid.size)
    lx = np.zeros(n_t, dtype=np.float64)
    ly = np.zeros(n_t, dtype=np.float64)
    lrot = np.zeros(n_t, dtype=np.float64)
    lalpha = np.zeros(n_t, dtype=np.float64)
    layers = raw_line.get("eventLayers") or []
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        if layer.get("moveXEvents"):
            lx += _eval_raw_events_on_grid(layer["moveXEvents"], t_grid, 0.0)
        if layer.get("moveYEvents"):
            ly += _eval_raw_events_on_grid(layer["moveYEvents"], t_grid, 0.0)
        if layer.get("rotateEvents"):
            lrot += _eval_raw_events_on_grid(layer["rotateEvents"], t_grid, 0.0)
        if layer.get("alphaEvents"):
            lalpha += _eval_raw_events_on_grid(layer["alphaEvents"], t_grid, 0.0)
    return lx, ly, lrot, lalpha


def _resolve_raw_world_tracks(
    raw_lines: Sequence[dict[str, Any]],
    t_grid: NDArray[np.float64],
    target_indices: Sequence[int],
) -> dict[
    int, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
]:
    """按 RPE `father` 树从根到叶递归合成世界轨迹，仅求值目标装饰线及其祖先。"""
    n_lines = len(raw_lines)
    needed: set[int] = set()
    chains: dict[int, list[int]] = {}
    for idx in target_indices:
        chain: list[int] = [idx]
        seen = {idx}
        cur = int(raw_lines[idx].get("father", -1))
        valid = True
        while cur != -1:
            if not 0 <= cur < n_lines or cur in seen:
                valid = False
                break
            seen.add(cur)
            chain.append(cur)
            cur = int(raw_lines[cur].get("father", -1))
        if valid:
            chains[idx] = chain
            needed.update(chain)

    local_cache: dict[
        int,
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ],
    ] = {}
    for lid in needed:
        local_cache[lid] = _eval_raw_line_local(raw_lines[lid], t_grid)

    world: dict[
        int,
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ],
    ] = {}
    n_t = int(t_grid.size)
    for idx, chain in chains.items():
        wx = np.zeros(n_t, dtype=np.float64)
        wy = np.zeros(n_t, dtype=np.float64)
        wrot = np.zeros(n_t, dtype=np.float64)
        walpha = np.zeros(n_t, dtype=np.float64)
        for node_id in reversed(chain):
            dx, dy, drot, da = local_cache[node_id]
            rad = np.deg2rad(wrot)
            cos_a, sin_a = np.cos(rad), np.sin(rad)
            wx = wx + dx * cos_a - dy * sin_a
            wy = wy + dx * sin_a + dy * cos_a
            rwf = bool(raw_lines[node_id].get("rotateWithFather", True))
            wrot = (wrot + drot) if rwf else drot.copy()
            walpha = walpha + da
        world[idx] = (wx, wy, wrot, np.clip(walpha, 0.0, float(RPE_ALPHA_MAX)))
    return world


def _infer_segment_easing(vals: NDArray[np.float64], a: int, b: int) -> int:
    dv = float(vals[b] - vals[a])
    if abs(dv) < 1e-3 or b - a <= 1:
        return _EASE_LINEAR
    mid = (a + b) // 2
    frac = abs(float(vals[mid] - vals[a])) / max(abs(dv), 1e-6)
    if frac >= 0.72:
        return _EASE_OUT_CIRC
    if frac >= 0.60:
        return _EASE_OUT_CUBIC
    if frac <= 0.34:
        return _EASE_IN_CUBIC
    if frac <= 0.42:
        return _EASE_IN_QUAD
    return _EASE_IN_OUT_SINE


def _compress_line_knots(
    wx: NDArray[np.float64],
    wy: NDArray[np.float64],
    wrot: NDArray[np.float64],
    walpha: NDArray[np.float64],
) -> RagLineTrack:
    """将窗内采样轨迹自适应压缩至 `<= 20` 个带缓动提示的紧凑相对节点。"""
    n = int(wx.size)
    half_w, half_h = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    selected = {0, n - 1}
    # 选取显著曲率/可见性突变点
    scores = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        ddx = abs(float(wx[i + 1] - 2.0 * wx[i] + wx[i - 1])) / half_w
        ddy = abs(float(wy[i + 1] - 2.0 * wy[i] + wy[i - 1])) / half_h
        ddr = abs(float(wrot[i + 1] - 2.0 * wrot[i] + wrot[i - 1])) / 45.0
        dda = abs(float(walpha[i + 1] - 2.0 * walpha[i] + walpha[i - 1])) / 90.0
        vis_edge = 1.5 if ((walpha[i] >= 25.0) != (walpha[i - 1] >= 25.0)) else 0.0
        scores[i] = ddx + ddy + ddr + dda + vis_edge

    # 均匀锚点 + 高分曲率点（严格限制总数 <= _MAX_KNOTS_PER_LINE）
    stride = max(1, (n - 1) // 6)
    for idx in range(stride, n - 1, stride):
        selected.add(idx)
    rank = np.argsort(-scores)
    for idx_np in rank:
        if len(selected) >= _MAX_KNOTS_PER_LINE:
            break
        idx = int(idx_np)
        if scores[idx] <= 0.04:
            break
        selected.add(idx)

    ordered = sorted(selected)[:_MAX_KNOTS_PER_LINE]
    if ordered[-1] != n - 1:
        ordered[-1] = n - 1
    knots: list[tuple[float, float, float, float, float, int]] = []
    denom = float(max(n - 1, 1))
    for k_i, idx in enumerate(ordered):
        nxt_idx = ordered[k_i + 1] if k_i + 1 < len(ordered) else idx
        e_x = _infer_segment_easing(wx, idx, nxt_idx)
        e_y = _infer_segment_easing(wy, idx, nxt_idx)
        e_r = _infer_segment_easing(wrot, idx, nxt_idx)
        ease = e_r if e_r != _EASE_LINEAR else (e_x if e_x != _EASE_LINEAR else e_y)
        knots.append(
            (
                round(float(idx) / denom, 4),
                round(float(np.clip(wx[idx], -1.2 * half_w, 1.2 * half_w)), 1),
                round(float(np.clip(wy[idx], -1.2 * half_h, 1.2 * half_h)), 1),
                round(float(np.clip(wrot[idx], -720.0, 720.0)), 1),
                round(float(np.clip(walpha[idx], 0.0, float(RPE_ALPHA_MAX))), 1),
                int(ease),
            )
        )
    return RagLineTrack(knots=tuple(knots))


def _infer_motif_archetype(
    *,
    n_lines: int,
    dur_beats: float,
    max_spin_deg: float,
    max_disp_px: float,
    has_cascade: bool,
    is_symmetric: bool,
) -> tuple[StageArchetype, str | None]:
    rules: tuple[tuple[bool, StageArchetype, str | None], ...] = (
        (max_spin_deg >= 140.0 and n_lines >= 4, StageArchetype.S1_SYM_CLIMAX, "high_energy"),
        (
            has_cascade and dur_beats <= 8.0 and max_disp_px >= 240.0,
            StageArchetype.S3_KINETIC_BURST,
            "burst",
        ),
        (
            is_symmetric and max_disp_px < 220.0 and max_spin_deg < 45.0,
            StageArchetype.S4_FRAMED_CALM,
            "frame",
        ),
        (has_cascade and max_spin_deg >= 30.0, StageArchetype.S6_DUAL_CAMERA_DRIVE, None),
        (max_spin_deg >= 35.0 and n_lines <= 4, StageArchetype.S7_ANGLED_DIALOGUE, None),
        (
            dur_beats <= 8.0 and max_disp_px >= 180.0,
            StageArchetype.S5_ANTICIPATION_BRIDGE,
            "buildup",
        ),
    )
    for cond, arch, tag in rules:
        if cond:
            return arch, tag
    return StageArchetype.S2_LAYERED_CAMERA, None


def _classify_motif_metadata(
    *,
    n_lines: int,
    dur_beats: float,
    max_spin_deg: float,
    max_disp_px: float,
    has_father_rig: bool,
    has_cascade: bool,
    is_symmetric: bool,
    peak_alpha: float,
    stratum: str,
) -> tuple[StageArchetype, tuple[str, ...], str]:
    flag_tags = (
        ("father_rig", has_father_rig),
        ("cascade", has_cascade),
        ("rotating", max_spin_deg >= 60.0),
        ("orbital", max_spin_deg >= 150.0),
        ("symmetric", is_symmetric),
        ("sweep", max_disp_px >= 280.0),
        ("architectural", dur_beats >= 12.0),
    )
    tags = [stratum, *(name for name, active in flag_tags if active)]
    arch, extra_tag = _infer_motif_archetype(
        n_lines=n_lines,
        dur_beats=dur_beats,
        max_spin_deg=max_spin_deg,
        max_disp_px=max_disp_px,
        has_cascade=has_cascade,
        is_symmetric=is_symmetric,
    )
    if extra_tag is not None:
        tags.append(extra_tag)
    style_desc = ", ".join(tags[:5])
    caption = (
        f"{n_lines}-line classic decor over {dur_beats:.1f} beats "
        f"(spin={max_spin_deg:.0f}deg, disp={max_disp_px:.0f}px, alpha={peak_alpha:.0f}; "
        f"{style_desc})"
    )
    return arch, tuple(dict.fromkeys(tags)), caption[:240]


def _pool_mert_segment(
    mert_emb: NDArray[np.float32] | None,
    t0_s: float,
    t1_s: float,
) -> NDArray[np.float32] | None:
    if mert_emb is None or mert_emb.ndim != 2 or mert_emb.shape[1] != MERT_FEAT_DIM:
        return None
    rate = float(MERT_FRAME_RATE_HZ)
    i0 = max(0, min(mert_emb.shape[0] - 1, round(t0_s * rate)))
    i1 = max(i0 + 1, min(mert_emb.shape[0], round(t1_s * rate)))
    vec = np.mean(mert_emb[i0:i1].astype(np.float32), axis=0)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6 or not math.isfinite(norm):
        return None
    return np.asarray(vec / norm, dtype=np.float32)


def _detect_symmetry_and_cascade(
    wx_list: Sequence[NDArray[np.float64]],
    walpha_list: Sequence[NDArray[np.float64]],
) -> tuple[bool, bool]:
    # 级联检测：>=3 条线在不同时间点依次显现
    onsets: list[int] = []
    for alpha in walpha_list:
        vis = np.flatnonzero(alpha >= 25.0)
        if vis.size > 0:
            onsets.append(int(vis[0]))
    onsets.sort()
    staggers = [b - a for a, b in pairwise(onsets) if 1 <= (b - a) <= 8]
    has_cascade = len(onsets) >= 3 and len(staggers) >= 2

    # 镜像对称检测：存在 x 近似互为相反数的配对线
    is_sym = False
    if len(wx_list) >= 2:
        means = [float(np.mean(x)) for x in wx_list]
        for i, mi in enumerate(means):
            if abs(mi) < 60.0:
                continue
            if any(abs(mi + mj) <= 0.25 * abs(mi) for mj in means[i + 1 :]):
                is_sym = True
                break
    return has_cascade, is_sym


def _evaluate_candidate_window(
    *,
    task: _MineTask,
    world: dict[
        int,
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ],
    ],
    raw_lines: Sequence[dict[str, Any]],
    bpm_points: Sequence[BpmPoint],
    mert_emb: NDArray[np.float32] | None,
    s0: int,
    s1: int,
    t_grid: NDArray[np.float64],
) -> tuple[float, RagMotifClip, NDArray[np.float32], tuple[int, ...]] | None:
    dur_beats = float(t_grid[s1 - 1] - t_grid[s0])
    if not (_MIN_WIN_BEATS <= dur_beats <= _MAX_WIN_BEATS):
        return None

    half_w, half_h = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    scored_lines: list[tuple[float, int, float, float, float]] = []
    for lid, (wx, wy, wrot, wa) in world.items():
        seg_a = wa[s0:s1]
        peak_a = float(np.max(seg_a))
        vis_mask = seg_a >= 25.0
        if peak_a < 75.0 or float(np.mean(vis_mask)) < 0.12:
            continue
        seg_x, seg_y, seg_r = wx[s0:s1], wy[s0:s1], wrot[s0:s1]
        if float(np.median(np.abs(seg_x[vis_mask]))) > 1.15 * half_w:
            continue
        if float(np.median(np.abs(seg_y[vis_mask]))) > 1.15 * half_h:
            continue
        disp = float(
            math.hypot(
                float(np.max(seg_x[vis_mask]) - np.min(seg_x[vis_mask])),
                float(np.max(seg_y[vis_mask]) - np.min(seg_y[vis_mask])),
            )
        )
        spin = float(np.max(seg_r[vis_mask]) - np.min(seg_r[vis_mask]))
        line_score = disp / 180.0 + spin / 40.0 + (peak_a / 255.0) * 0.5
        scored_lines.append((line_score, lid, disp, spin, peak_a))

    if len(scored_lines) < 2:
        return None
    scored_lines.sort(key=lambda item: item[0], reverse=True)
    picked = scored_lines[:8]
    max_disp = max(item[2] for item in picked)
    max_spin = max(item[3] for item in picked)
    peak_alpha = max(item[4] for item in picked)

    wx_list = [world[item[1]][0][s0:s1] for item in picked]
    wa_list = [world[item[1]][3][s0:s1] for item in picked]
    has_cascade, is_sym = _detect_symmetry_and_cascade(wx_list, wa_list)
    if max_disp < 110.0 and max_spin < 20.0 and not has_cascade:
        return None

    t0_s = max(0.0, float(tau_to_seconds(float(t_grid[s0]), bpm_points)) + task.info_offset_s)
    t1_s = max(
        t0_s + 0.2, float(tau_to_seconds(float(t_grid[s1 - 1]), bpm_points)) + task.info_offset_s
    )
    audio_vec = _pool_mert_segment(mert_emb, t0_s, t1_s)
    if audio_vec is None:
        return None

    has_father = any(int(raw_lines[item[1]].get("father", -1)) >= 0 for item in picked)
    # 相对首拍坐标去极偏置中（保持对称中心）
    tracks: list[RagLineTrack] = []
    for _sc, lid, _d, _sp, _pa in picked:
        wx, wy, wrot, wa = world[lid]
        seg_r = wrot[s0:s1]
        base_wrap = round(float(seg_r[0]) / 360.0) * 360.0
        tracks.append(_compress_line_knots(wx[s0:s1], wy[s0:s1], seg_r - base_wrap, wa[s0:s1]))

    arch, tags, caption = _classify_motif_metadata(
        n_lines=len(tracks),
        dur_beats=dur_beats,
        max_spin_deg=max_spin,
        max_disp_px=max_disp,
        has_father_rig=has_father,
        has_cascade=has_cascade,
        is_symmetric=is_sym,
        peak_alpha=peak_alpha,
        stratum=task.stratum,
    )
    motif_id = f"rag_{task.chart_id}_b{round(float(t_grid[s0]))}_l{len(tracks)}"
    summary = RagMotifSummary(
        motif_id=motif_id,
        source_chart_id=task.chart_id,
        source_name=task.name[:80],
        source_rating=float(np.clip(task.rating, 0.0, 1.0)),
        stratum=task.stratum,
        archetype_hint=arch,
        duration_beats=round(dur_beats, 2),
        n_lines=len(tracks),
        has_father_rig=has_father,
        has_cascade=has_cascade,
        max_spin_deg=round(max_spin, 1),
        peak_alpha=round(peak_alpha, 1),
        tags=tags,
        semantic_caption=caption,
    )
    richness = (1.35 if task.stratum == "ranked_gold" else 1.0) * (
        min(max_disp / 300.0, 2.0)
        + min(max_spin / 60.0, 2.5)
        + (0.9 if has_cascade else 0.0)
        + (0.8 if has_father else 0.0)
        + (0.6 if is_sym else 0.0)
        + 0.25 * min(len(tracks), 6)
    )
    fingerprint = (
        len(tracks),
        round(dur_beats / 4.0),
        round(max_spin / 30.0),
        round(max_disp / 140.0),
        int(has_cascade),
        int(is_sym),
        int(has_father),
    )
    return richness, RagMotifClip(summary=summary, lines=tuple(tracks)), audio_vec, fingerprint


def _load_chart_and_mert(
    task: _MineTask,
) -> tuple[list[dict[str, Any]], list[int], list[BpmPoint], NDArray[np.float32], float] | None:
    chart_p, feat_p = Path(task.chart_path), Path(task.feature_path)
    if not chart_p.is_file() or not feat_p.is_file():
        return None
    try:
        raw_chart = json.loads(chart_p.read_text(encoding="utf-8"))
        with np.load(feat_p) as z:
            mert_emb = np.asarray(z["emb"], dtype=np.float32)
    except (OSError, KeyError, ValueError):
        return None
    raw_lines = raw_chart.get("judgeLineList") or []
    if (
        not isinstance(raw_lines, list)
        or mert_emb.ndim != 2
        or mert_emb.shape[0] < 75
        or mert_emb.shape[1] != MERT_FEAT_DIM
    ):
        return None
    decor_ids = [idx for idx, ln in enumerate(raw_lines) if _is_pure_classic_decor_line(ln)]
    if len(decor_ids) < 2:
        return None
    bpm_points = _parse_bpm_points(raw_chart)
    total_beats = float(
        seconds_to_tau(float(mert_emb.shape[0]) / float(MERT_FRAME_RATE_HZ), bpm_points)
    )
    if not (12.0 <= total_beats <= 1600.0):
        return None
    return raw_lines, decor_ids, bpm_points, mert_emb, total_beats


def _mine_single_chart(
    task: _MineTask,
) -> list[tuple[float, dict[str, Any], NDArray[np.float32], tuple[int, ...]]]:
    """子进程单谱挖掘入口：扫描 4–24 拍经典装饰窗并挑出 <= 4 个互不重叠高表现力片段。"""
    loaded = _load_chart_and_mert(task)
    if loaded is None:
        return []
    raw_lines, decor_ids, bpm_points, mert_emb, total_beats = loaded

    n_grid = max(16, min(3200, round(total_beats / _SAMPLE_DT_BEATS) + 1))
    t_grid = np.linspace(0.0, total_beats, n_grid, dtype=np.float64)
    world = _resolve_raw_world_tracks(raw_lines, t_grid, decor_ids)
    if len(world) < 2:
        return []

    vis_cnt = np.sum(np.stack([vals[3] >= 25.0 for vals in world.values()], axis=0), axis=0)
    step_4b = max(1, round(4.0 / _SAMPLE_DT_BEATS))
    win_lens = tuple(round(b / _SAMPLE_DT_BEATS) for b in (8.0, 12.0, 16.0))

    cands: list[tuple[float, int, int, RagMotifClip, NDArray[np.float32], tuple[int, ...]]] = []
    for s0 in range(0, n_grid - win_lens[0], step_4b):
        for wlen in win_lens:
            s1 = s0 + wlen
            if s1 > n_grid:
                continue
            seg_cnt = vis_cnt[s0:s1]
            if float(np.mean(seg_cnt >= 2)) < 0.35 or int(np.max(seg_cnt)) > 14:
                continue
            res = _evaluate_candidate_window(
                task=task,
                world=world,
                raw_lines=raw_lines,
                bpm_points=bpm_points,
                mert_emb=mert_emb,
                s0=s0,
                s1=s1,
                t_grid=t_grid,
            )
            if res is not None:
                cands.append((res[0], s0, s1, res[1], res[2], res[3]))

    cands.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[float, dict[str, Any], NDArray[np.float32], tuple[int, ...]]] = []
    used_spans: list[tuple[int, int]] = []
    for score, s0, s1, clip, vec, fp in cands:
        if len(chosen) >= 4:
            break
        if any(not (s1 <= a or s0 >= b) for a, b in used_spans):
            continue
        used_spans.append((s0, s1))
        chosen.append((score, clip.model_dump(mode="json"), vec, fp))
    return chosen


def _load_test_split_ids(pairs_path: Path | None) -> set[int]:
    if pairs_path is None or not pairs_path.is_file():
        return set()
    try:
        pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
        return {int(row["chart_id"]) for row in pairs.get("test", []) if "chart_id" in row}
    except (OSError, ValueError):
        return set()


def _deduplicate_mined_motifs(
    raw_items: Sequence[tuple[float, dict[str, Any], NDArray[np.float32], tuple[int, ...]]],
    *,
    target_max_motifs: int,
) -> tuple[list[RagMotifClip], NDArray[np.float32]]:
    """按表现力排序并在指纹桶内做多样性去重，兼顾各曲式原型覆盖。"""
    ordered = sorted(raw_items, key=lambda item: item[0], reverse=True)
    fp_counts: dict[tuple[int, ...], int] = {}
    arch_counts: dict[str, int] = {}
    kept_clips: list[RagMotifClip] = []
    kept_vecs: list[NDArray[np.float32]] = []
    seen_ids: set[str] = set()
    max_per_fp = 4
    max_per_arch = max(80, target_max_motifs // 3)

    for _score, clip_dict, vec, fp in ordered:
        if len(kept_clips) >= target_max_motifs:
            break
        mid = str(clip_dict["summary"]["motif_id"])
        if mid in seen_ids:
            continue
        arch = str(clip_dict["summary"]["archetype_hint"])
        if fp_counts.get(fp, 0) >= max_per_fp or arch_counts.get(arch, 0) >= max_per_arch:
            continue
        kept_clips.append(RagMotifClip.model_validate(clip_dict))
        kept_vecs.append(vec)
        seen_ids.add(mid)
        fp_counts[fp] = fp_counts.get(fp, 0) + 1
        arch_counts[arch] = arch_counts.get(arch, 0) + 1

    emb_mat = (
        np.stack(kept_vecs, axis=0).astype(np.float32)
        if kept_vecs
        else np.zeros((0, MERT_FEAT_DIM), dtype=np.float32)
    )
    return kept_clips, emb_mat


def _tokenize_text(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9_\u4e00-\u9fff]+", text.lower()) if len(tok) >= 2}


class HumanMotifRagIndex:
    """550 首高分人类原谱经典装饰 RAG 索引（支持声学 MERT + 语义标签混合检索）。"""

    def __init__(
        self,
        clips: Sequence[RagMotifClip],
        embeddings: NDArray[np.float32],
    ) -> None:
        self._clips: tuple[RagMotifClip, ...] = tuple(clips)
        self._by_id: dict[str, RagMotifClip] = {c.summary.motif_id: c for c in self._clips}
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.shape != (len(self._clips), MERT_FEAT_DIM):
            raise ValueError(f"embeddings 形状 {emb.shape} 与 clips 数量 {len(self._clips)} 不匹配")
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self._embeddings: NDArray[np.float32] = np.where(
            norms > 1e-6, emb / np.maximum(norms, 1e-6), 0.0
        ).astype(np.float32)
        self._doc_tokens: tuple[set[str], ...] = tuple(
            _tokenize_text(
                f"{c.summary.semantic_caption} {' '.join(c.summary.tags)} "
                f"{c.summary.archetype_hint.value} {c.summary.source_name}"
            )
            for c in self._clips
        )

    def __len__(self) -> int:
        return len(self._clips)

    def get_clip(self, motif_id: str) -> RagMotifClip | None:
        return self._by_id.get(motif_id)

    def summaries(self) -> list[RagMotifSummary]:
        return [c.summary for c in self._clips]

    def clips(self) -> tuple[RagMotifClip, ...]:
        return self._clips

    def save(self, index_dir: Path | str = DEFAULT_RAG_DIR) -> tuple[Path, Path]:
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "human_motif_rag.json"
        npz_path = out / "human_motif_embeddings.npz"
        payload = {
            "schema_version": "route_b_v3_rag_v1",
            "n_motifs": len(self._clips),
            "clips": [c.model_dump(mode="json") for c in self._clips],
        }
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        np.savez_compressed(
            npz_path,
            motif_ids=np.array([c.summary.motif_id for c in self._clips]),
            embeddings=self._embeddings.astype(np.float16),
        )
        return json_path, npz_path

    @classmethod
    def load(cls, index_dir: Path | str = DEFAULT_RAG_DIR) -> HumanMotifRagIndex:
        root = Path(index_dir)
        json_path = root / "human_motif_rag.json"
        npz_path = root / "human_motif_embeddings.npz"
        if not json_path.is_file() or not npz_path.is_file():
            raise FileNotFoundError(f"RAG 索引文件缺失：{json_path} / {npz_path}")
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        clips = [RagMotifClip.model_validate(item) for item in payload.get("clips", [])]
        with np.load(npz_path) as z:
            emb = np.asarray(z["embeddings"], dtype=np.float32)
        return cls(clips, emb)

    @classmethod
    def load_or_builtin(cls, index_dir: Path | str | None = DEFAULT_RAG_DIR) -> HumanMotifRagIndex:
        if index_dir is not None:
            root = Path(index_dir)
            if (root / "human_motif_rag.json").is_file() and (
                root / "human_motif_embeddings.npz"
            ).is_file():
                return cls.load(root)
        return default_builtin_rag_index()

    def _score_candidate(
        self,
        clip: RagMotifClip,
        idx: int,
        *,
        a_sim: float,
        has_audio: bool,
        q_tokens: set[str],
        archetype: StageArchetype | None,
    ) -> tuple[float, float]:
        t_sim = len(q_tokens & self._doc_tokens[idx]) / float(len(q_tokens)) if q_tokens else 0.0
        arch_bonus = 0.0
        if archetype is not None:
            if clip.summary.archetype_hint is archetype:
                arch_bonus = 0.22
            elif archetype in {
                StageArchetype.S1_SYM_CLIMAX,
                StageArchetype.S6_DUAL_CAMERA_DRIVE,
            } and clip.summary.archetype_hint in {
                StageArchetype.S1_SYM_CLIMAX,
                StageArchetype.S6_DUAL_CAMERA_DRIVE,
            }:
                arch_bonus = 0.08
        qual = (0.04 if clip.summary.stratum == "ranked_gold" else 0.0) + 0.03 * float(
            clip.summary.source_rating
        )
        if has_audio and q_tokens:
            base = 0.58 * a_sim + 0.34 * t_sim
        elif has_audio:
            base = 0.78 * a_sim
        else:
            base = 0.80 * t_sim
        return base + arch_bonus + qual, t_sim

    def retrieve(
        self,
        audio_vec: NDArray[np.float32] | NDArray[np.float64] | None = None,
        *,
        query_text: str = "",
        archetype: StageArchetype | None = None,
        top_k: int = 5,
        exclude_ids: set[str] | None = None,
        target_section_id: int | None = None,
    ) -> list[RagMotifMatch]:
        """声学 MERT 余弦相似度 + 文本词项重叠 + 曲式原型偏好混合检索。"""
        if not self._clips or top_k <= 0:
            return []
        excluded = exclude_ids if exclude_ids is not None else set()
        audio_sims = np.zeros(len(self._clips), dtype=np.float64)
        has_audio = False
        if audio_vec is not None:
            q = np.asarray(audio_vec, dtype=np.float32).reshape(-1)
            q_norm = float(np.linalg.norm(q))
            if q.size == MERT_FEAT_DIM and q_norm > 1e-6:
                audio_sims = (self._embeddings @ (q / q_norm)).astype(np.float64)
                has_audio = True

        q_tokens = _tokenize_text(query_text)
        matches: list[RagMotifMatch] = []
        for idx, clip in enumerate(self._clips):
            if clip.summary.motif_id in excluded:
                continue
            a_sim = float(audio_sims[idx]) if has_audio else 0.0
            total, t_sim = self._score_candidate(
                clip, idx, a_sim=a_sim, has_audio=has_audio, q_tokens=q_tokens, archetype=archetype
            )
            matches.append(
                RagMotifMatch(
                    motif=clip.summary,
                    score=round(float(total), 5),
                    audio_sim=round(a_sim, 5),
                    text_sim=round(t_sim, 5),
                    target_section_id=target_section_id,
                )
            )
        matches.sort(key=lambda m: (m.score, m.motif.source_rating), reverse=True)
        return matches[:top_k]


def build_human_motif_rag_index(
    *,
    calib_features_path: Path | str = DEFAULT_CALIB_CORPUS_PATH,
    pairs_path: Path | str | None = DEFAULT_PAIRS_PATH,
    output_dir: Path | str | None = DEFAULT_RAG_DIR,
    max_workers: int = 8,
    target_max_motifs: int = 900,
    exclude_chart_ids: Sequence[int] | None = None,
) -> tuple[HumanMotifRagIndex, dict[str, Any]]:
    """从 `ranked_gold + unranked_high` 真实人类谱面挖掘构建 RAG 索引（纯 CPU 多进程）。"""
    corpus_p = Path(calib_features_path)
    records = json.loads(corpus_p.read_text(encoding="utf-8"))
    excluded = set(DEFAULT_EXCLUDED_CHART_IDS)
    excluded.update(_load_test_split_ids(Path(pairs_path) if pairs_path is not None else None))
    if exclude_chart_ids is not None:
        excluded.update(int(cid) for cid in exclude_chart_ids)

    tasks: list[_MineTask] = []
    for rec in records:
        spec = rec.get("spec") or {}
        stratum = str(spec.get("stratum") or "")
        if stratum not in {"ranked_gold", "unranked_high"}:
            continue
        cid = int(spec.get("chart_id", -1))
        cpath = str(spec.get("chart_path") or "")
        fpath = str(spec.get("feature_path") or "")
        if cid in excluded or not cpath.lower().endswith(".json"):
            continue
        tasks.append(
            _MineTask(
                chart_id=cid,
                name=str(spec.get("name") or f"Chart-{cid}"),
                rating=float(spec.get("rating") or 0.9),
                stratum=stratum,
                chart_path=cpath,
                feature_path=fpath,
                info_offset_s=float(spec.get("info_offset_s") or 0.0),
            )
        )

    all_raw: list[tuple[float, dict[str, Any], NDArray[np.float32], tuple[int, ...]]] = []
    workers = max(1, min(int(max_workers), 8))
    if workers == 1 or len(tasks) <= 4:
        for t in tasks:
            all_raw.extend(_mine_single_chart(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for chunk in pool.map(_mine_single_chart, tasks, chunksize=4):
                all_raw.extend(chunk)

    clips, emb_mat = _deduplicate_mined_motifs(all_raw, target_max_motifs=target_max_motifs)
    index = HumanMotifRagIndex(clips, emb_mat)
    saved_paths: tuple[str, str] | None = None
    if output_dir is not None:
        jp, npz_p = index.save(output_dir)
        saved_paths = (str(jp), str(npz_p))

    arch_dist: dict[str, int] = {}
    stratum_dist: dict[str, int] = {}
    unique_charts: set[int] = set()
    for c in clips:
        ak = c.summary.archetype_hint.value
        arch_dist[ak] = arch_dist.get(ak, 0) + 1
        stratum_dist[c.summary.stratum] = stratum_dist.get(c.summary.stratum, 0) + 1
        unique_charts.add(c.summary.source_chart_id)

    stats: dict[str, Any] = {
        "n_source_tasks": len(tasks),
        "n_excluded_ids": len(excluded),
        "n_raw_candidates": len(all_raw),
        "n_indexed_motifs": len(clips),
        "n_unique_source_charts": len(unique_charts),
        "stratum_counts": stratum_dist,
        "archetype_counts": arch_dist,
        "has_father_rig_count": sum(1 for c in clips if c.summary.has_father_rig),
        "has_cascade_count": sum(1 for c in clips if c.summary.has_cascade),
        "saved_paths": saved_paths,
    }
    return index, stats


def _unit_seed_vec(seed: int) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 1.0, size=(MERT_FEAT_DIM,)).astype(np.float32)
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def default_builtin_rag_index() -> HumanMotifRagIndex:
    """内置 8 组零外部文件依赖的经典人类原型片段库（供单测与离线兜底使用）。"""
    hw, hh = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    specs: list[tuple[RagMotifSummary, tuple[RagLineTrack, ...], int]] = [
        (
            RagMotifSummary(
                motif_id="builtin_orbital_aperture",
                source_chart_id=-1,
                source_name="Builtin-OrbitalAperture",
                source_rating=0.96,
                stratum="ranked_gold",
                archetype_hint=StageArchetype.S1_SYM_CLIMAX,
                duration_beats=12.0,
                n_lines=4,
                has_father_rig=True,
                has_cascade=False,
                max_spin_deg=180.0,
                peak_alpha=170.0,
                tags=(
                    "ranked_gold",
                    "father_rig",
                    "rotating",
                    "orbital",
                    "symmetric",
                    "high_energy",
                ),
                semantic_caption="4-line orbital aperture rotating 180deg over 12 beats",
            ),
            tuple(
                RagLineTrack(
                    knots=(
                        (
                            0.0,
                            round(0.45 * hw * math.cos(k * math.pi / 2), 1),
                            round(0.45 * hh * math.sin(k * math.pi / 2), 1),
                            round(90.0 * k, 1),
                            0.0,
                            _EASE_OUT_CIRC,
                        ),
                        (
                            0.15,
                            round(0.55 * hw * math.cos(k * math.pi / 2 + 0.5), 1),
                            round(0.55 * hh * math.sin(k * math.pi / 2 + 0.5), 1),
                            round(90.0 * k + 45.0, 1),
                            165.0,
                            _EASE_IN_OUT_SINE,
                        ),
                        (
                            0.85,
                            round(0.48 * hw * math.cos(k * math.pi / 2 + 2.6), 1),
                            round(0.48 * hh * math.sin(k * math.pi / 2 + 2.6), 1),
                            round(90.0 * k + 165.0, 1),
                            150.0,
                            _EASE_IN_CUBIC,
                        ),
                        (
                            1.0,
                            round(0.70 * hw * math.cos(k * math.pi / 2 + math.pi), 1),
                            round(0.70 * hh * math.sin(k * math.pi / 2 + math.pi), 1),
                            round(90.0 * k + 180.0, 1),
                            0.0,
                            _EASE_LINEAR,
                        ),
                    )
                )
                for k in range(4)
            ),
            101,
        ),
        (
            RagMotifSummary(
                motif_id="builtin_domino_sweep",
                source_chart_id=-2,
                source_name="Builtin-DominoSweep",
                source_rating=0.95,
                stratum="ranked_gold",
                archetype_hint=StageArchetype.S6_DUAL_CAMERA_DRIVE,
                duration_beats=8.0,
                n_lines=4,
                has_father_rig=False,
                has_cascade=True,
                max_spin_deg=48.0,
                peak_alpha=175.0,
                tags=("ranked_gold", "cascade", "sweep", "rotating"),
                semantic_caption="4-line staggered domino wave sweeping across stage over 8 beats",
            ),
            tuple(
                RagLineTrack(
                    knots=(
                        (
                            round(0.08 * k, 3),
                            round((-0.82 + 0.25 * k) * hw, 1),
                            round(-0.45 * hh, 1),
                            round(-36.0 + 14.0 * k, 1),
                            0.0,
                            _EASE_OUT_CIRC,
                        ),
                        (
                            round(0.22 + 0.08 * k, 3),
                            round((-0.30 + 0.25 * k) * hw, 1),
                            round(0.10 * hh, 1),
                            round(-10.0 + 14.0 * k, 1),
                            170.0,
                            _EASE_OUT_CUBIC,
                        ),
                        (
                            round(0.74 + 0.06 * k, 3),
                            round((0.25 + 0.16 * k) * hw, 1),
                            round(0.45 * hh, 1),
                            round(12.0 + 12.0 * k, 1),
                            120.0,
                            _EASE_IN_CUBIC,
                        ),
                        (
                            1.0,
                            round(0.85 * hw, 1),
                            round(0.65 * hh, 1),
                            round(24.0 + 10.0 * k, 1),
                            0.0,
                            _EASE_LINEAR,
                        ),
                    )
                )
                for k in range(4)
            ),
            102,
        ),
        (
            RagMotifSummary(
                motif_id="builtin_framed_breath",
                source_chart_id=-3,
                source_name="Builtin-FramedBreath",
                source_rating=0.94,
                stratum="ranked_gold",
                archetype_hint=StageArchetype.S4_FRAMED_CALM,
                duration_beats=16.0,
                n_lines=2,
                has_father_rig=False,
                has_cascade=False,
                max_spin_deg=16.0,
                peak_alpha=138.0,
                tags=("ranked_gold", "symmetric", "frame", "architectural"),
                semantic_caption="2-line symmetric side pillars breathing calmly over 16 beats",
            ),
            tuple(
                RagLineTrack(
                    knots=(
                        (
                            0.0,
                            round(sgn * 0.92 * hw, 1),
                            0.0,
                            round(sgn * 90.0, 1),
                            0.0,
                            _EASE_OUT_QUAD,
                        ),
                        (
                            0.18,
                            round(sgn * 0.80 * hw, 1),
                            0.0,
                            round(sgn * 82.0, 1),
                            135.0,
                            _EASE_IN_OUT_SINE,
                        ),
                        (
                            0.55,
                            round(sgn * 0.86 * hw, 1),
                            0.0,
                            round(sgn * 90.0, 1),
                            130.0,
                            _EASE_IN_OUT_SINE,
                        ),
                        (
                            0.85,
                            round(sgn * 0.78 * hw, 1),
                            0.0,
                            round(sgn * 76.0, 1),
                            138.0,
                            _EASE_IN_QUAD,
                        ),
                        (
                            1.0,
                            round(sgn * 0.95 * hw, 1),
                            0.0,
                            round(sgn * 90.0, 1),
                            0.0,
                            _EASE_LINEAR,
                        ),
                    )
                )
                for sgn in (-1.0, 1.0)
            ),
            103,
        ),
        (
            RagMotifSummary(
                motif_id="builtin_layered_wings",
                source_chart_id=-4,
                source_name="Builtin-LayeredWings",
                source_rating=0.95,
                stratum="ranked_gold",
                archetype_hint=StageArchetype.S2_LAYERED_CAMERA,
                duration_beats=12.0,
                n_lines=4,
                has_father_rig=True,
                has_cascade=False,
                max_spin_deg=64.0,
                peak_alpha=155.0,
                tags=("ranked_gold", "father_rig", "symmetric", "rotating", "sweep"),
                semantic_caption="4-line symmetric layered wings opening over 12 beats",
            ),
            tuple(
                RagLineTrack(
                    knots=(
                        (
                            0.0,
                            round(sgn * (0.28 + 0.24 * tier) * hw, 1),
                            round((0.25 - 0.50 * tier) * hh, 1),
                            round(sgn * (30.0 + 25.0 * tier), 1),
                            0.0,
                            _EASE_OUT_CIRC,
                        ),
                        (
                            0.22,
                            round(sgn * (0.48 + 0.20 * tier) * hw, 1),
                            round((0.35 - 0.55 * tier) * hh, 1),
                            round(sgn * (54.0 + 22.0 * tier), 1),
                            152.0,
                            _EASE_IN_OUT_SINE,
                        ),
                        (
                            0.80,
                            round(sgn * (0.64 + 0.16 * tier) * hw, 1),
                            round((0.15 - 0.45 * tier) * hh, 1),
                            round(sgn * (84.0 - 12.0 * tier), 1),
                            132.0,
                            _EASE_IN_CUBIC,
                        ),
                        (
                            1.0,
                            round(sgn * 0.88 * hw, 1),
                            0.0,
                            round(sgn * 90.0, 1),
                            0.0,
                            _EASE_LINEAR,
                        ),
                    )
                )
                for sgn in (-1.0, 1.0)
                for tier in (0, 1)
            ),
            104,
        ),
        (
            RagMotifSummary(
                motif_id="builtin_converging_bridge",
                source_chart_id=-5,
                source_name="Builtin-ConvergingBridge",
                source_rating=0.94,
                stratum="ranked_gold",
                archetype_hint=StageArchetype.S5_ANTICIPATION_BRIDGE,
                duration_beats=8.0,
                n_lines=4,
                has_father_rig=False,
                has_cascade=True,
                max_spin_deg=42.0,
                peak_alpha=160.0,
                tags=("ranked_gold", "cascade", "symmetric", "buildup"),
                semantic_caption="4-line converging anticipation guide tightening toward beat 8",
            ),
            tuple(
                RagLineTrack(
                    knots=(
                        (
                            0.0,
                            round(sgn * (0.90 - 0.12 * tier) * hw, 1),
                            round((0.40 - 0.80 * tier) * hh, 1),
                            round(sgn * (78.0 - 10.0 * tier), 1),
                            0.0,
                            _EASE_IN_QUAD,
                        ),
                        (
                            0.35,
                            round(sgn * (0.65 - 0.10 * tier) * hw, 1),
                            round((0.25 - 0.50 * tier) * hh, 1),
                            round(sgn * (62.0 - 8.0 * tier), 1),
                            150.0,
                            _EASE_IN_CUBIC,
                        ),
                        (
                            0.88,
                            round(sgn * 0.26 * hw, 1),
                            round((0.08 - 0.16 * tier) * hh, 1),
                            round(sgn * (38.0 - 6.0 * tier), 1),
                            165.0,
                            _EASE_OUT_QUAD,
                        ),
                        (
                            1.0,
                            round(sgn * 0.18 * hw, 1),
                            0.0,
                            round(sgn * 34.0, 1),
                            0.0,
                            _EASE_LINEAR,
                        ),
                    )
                )
                for sgn in (-1.0, 1.0)
                for tier in (0, 1)
            ),
            105,
        ),
        (
            RagMotifSummary(
                motif_id="builtin_angled_dialogue",
                source_chart_id=-6,
                source_name="Builtin-AngledDialogue",
                source_rating=0.93,
                stratum="ranked_gold",
                archetype_hint=StageArchetype.S7_ANGLED_DIALOGUE,
                duration_beats=10.0,
                n_lines=3,
                has_father_rig=False,
                has_cascade=False,
                max_spin_deg=72.0,
                peak_alpha=155.0,
                tags=("ranked_gold", "rotating", "sweep"),
                semantic_caption="3-line diagonal dialogue ribbons sweeping 72deg over 10 beats",
            ),
            tuple(
                RagLineTrack(
                    knots=(
                        (
                            0.0,
                            round((-0.55 + 0.55 * k) * hw, 1),
                            round(0.40 * hh, 1),
                            round(-32.0 + 32.0 * k, 1),
                            0.0,
                            _EASE_OUT_CIRC,
                        ),
                        (
                            0.25,
                            round((-0.35 + 0.45 * k) * hw, 1),
                            round(0.15 * hh, 1),
                            round(-6.0 + 30.0 * k, 1),
                            150.0,
                            _EASE_IN_OUT_SINE,
                        ),
                        (
                            0.80,
                            round((-0.15 + 0.35 * k) * hw, 1),
                            round(-0.25 * hh, 1),
                            round(38.0 + 26.0 * k, 1),
                            140.0,
                            _EASE_IN_CUBIC,
                        ),
                        (
                            1.0,
                            round((0.10 + 0.35 * k) * hw, 1),
                            round(-0.55 * hh, 1),
                            round(40.0 + 28.0 * k, 1),
                            0.0,
                            _EASE_LINEAR,
                        ),
                    )
                )
                for k in range(3)
            ),
            106,
        ),
        (
            RagMotifSummary(
                motif_id="builtin_kinetic_starburst",
                source_chart_id=-7,
                source_name="Builtin-KineticStarburst",
                source_rating=0.96,
                stratum="ranked_gold",
                archetype_hint=StageArchetype.S3_KINETIC_BURST,
                duration_beats=6.0,
                n_lines=6,
                has_father_rig=True,
                has_cascade=True,
                max_spin_deg=90.0,
                peak_alpha=180.0,
                tags=("ranked_gold", "father_rig", "cascade", "burst", "rotating", "symmetric"),
                semantic_caption="6-line symmetric starburst cascade over 6 beats",
            ),
            tuple(
                RagLineTrack(
                    knots=(
                        (round(0.03 * k, 3), 0.0, 0.0, round(30.0 * k, 1), 0.0, _EASE_OUT_CIRC),
                        (
                            round(0.14 + 0.03 * k, 3),
                            round(0.32 * hw * math.cos(k * math.pi / 3), 1),
                            round(0.32 * hh * math.sin(k * math.pi / 3), 1),
                            round(30.0 * k + 35.0, 1),
                            178.0,
                            _EASE_OUT_CUBIC,
                        ),
                        (
                            0.82,
                            round(0.76 * hw * math.cos(k * math.pi / 3 + 0.6), 1),
                            round(0.76 * hh * math.sin(k * math.pi / 3 + 0.6), 1),
                            round(30.0 * k + 75.0, 1),
                            120.0,
                            _EASE_IN_CUBIC,
                        ),
                        (
                            1.0,
                            round(0.95 * hw * math.cos(k * math.pi / 3 + 0.9), 1),
                            round(0.95 * hh * math.sin(k * math.pi / 3 + 0.9), 1),
                            round(30.0 * k + 90.0, 1),
                            0.0,
                            _EASE_LINEAR,
                        ),
                    )
                )
                for k in range(6)
            ),
            107,
        ),
        (
            RagMotifSummary(
                motif_id="builtin_serene_horizon",
                source_chart_id=-8,
                source_name="Builtin-SereneHorizon",
                source_rating=0.92,
                stratum="ranked_gold",
                archetype_hint=StageArchetype.S0_NEGATIVE_SPACE,
                duration_beats=12.0,
                n_lines=2,
                has_father_rig=False,
                has_cascade=False,
                max_spin_deg=12.0,
                peak_alpha=115.0,
                tags=("ranked_gold", "symmetric", "frame", "calm"),
                semantic_caption="2-line serene outer horizon breath over 12 beats",
            ),
            tuple(
                RagLineTrack(
                    knots=(
                        (
                            0.0,
                            round(sgn * 0.90 * hw, 1),
                            round(0.30 * hh, 1),
                            round(sgn * 84.0, 1),
                            0.0,
                            _EASE_OUT_QUAD,
                        ),
                        (
                            0.25,
                            round(sgn * 0.85 * hw, 1),
                            round(0.15 * hh, 1),
                            round(sgn * 90.0, 1),
                            112.0,
                            _EASE_IN_OUT_SINE,
                        ),
                        (
                            0.75,
                            round(sgn * 0.87 * hw, 1),
                            round(-0.10 * hh, 1),
                            round(sgn * 86.0, 1),
                            108.0,
                            _EASE_IN_QUAD,
                        ),
                        (
                            1.0,
                            round(sgn * 0.94 * hw, 1),
                            round(-0.20 * hh, 1),
                            round(sgn * 90.0, 1),
                            0.0,
                            _EASE_LINEAR,
                        ),
                    )
                )
                for sgn in (-1.0, 1.0)
            ),
            108,
        ),
    ]
    clips = [RagMotifClip(summary=s, lines=ln) for s, ln, _seed in specs]
    embs = np.stack([_unit_seed_vec(seed) for _s, _ln, seed in specs], axis=0)
    return HumanMotifRagIndex(clips, embs)


def _beat_at(t_s: float, bpm_points: Sequence[BpmPoint]) -> Beat:
    return beat_from_tau(max(0.0, float(seconds_to_tau(max(0.0, float(t_s)), bpm_points))))


def _cover_float_track(
    kfs: Sequence[EventKeyframe],
    *,
    start_val: float,
    end_beat: Beat,
) -> list[EventKeyframe]:
    resolved_end = end_beat if end_beat.to_beats() > 0.0 else Beat(i=1, n=0, d=1)
    if not kfs:
        return [
            EventKeyframe(
                start_time=_ZERO_BEAT,
                end_time=resolved_end,
                start=float(start_val),
                end=float(start_val),
                easing_type=_EASE_LINEAR,
            )
        ]
    ordered = sorted(kfs, key=lambda kf: (kf.start_time.to_beats(), kf.end_time.to_beats()))
    out: list[EventKeyframe] = []
    if ordered[0].start_time.to_beats() > 0.0:
        out.append(
            EventKeyframe(
                start_time=_ZERO_BEAT,
                end_time=ordered[0].start_time,
                start=float(start_val),
                end=float(start_val),
                easing_type=_EASE_LINEAR,
            )
        )
    for kf in ordered:
        cur = kf
        if out:
            prev = out[-1]
            if cur.start_time.to_beats() > prev.end_time.to_beats():
                out.append(
                    EventKeyframe(
                        start_time=prev.end_time,
                        end_time=cur.start_time,
                        start=prev.end,
                        end=prev.end,
                        easing_type=_EASE_LINEAR,
                    )
                )
            elif cur.start_time.to_beats() < prev.end_time.to_beats():
                cur = cur.model_copy(update={"start_time": prev.end_time})
        if cur.end_time.to_beats() > cur.start_time.to_beats():
            out.append(cur)
    if not out:
        return [
            EventKeyframe(
                start_time=_ZERO_BEAT,
                end_time=resolved_end,
                start=float(start_val),
                end=float(start_val),
                easing_type=_EASE_LINEAR,
            )
        ]
    if out[-1].end_time.to_beats() < resolved_end.to_beats():
        out.append(
            EventKeyframe(
                start_time=out[-1].end_time,
                end_time=resolved_end,
                start=out[-1].end,
                end=out[-1].end,
                easing_type=_EASE_LINEAR,
            )
        )
    return out


def build_rag_clip_track_keyframes(
    clip: RagMotifClip,
    *,
    start_s: float,
    duration_s: float,
    bpm_points: Sequence[BpmPoint],
    alpha_scale: float = 0.85,
    max_alpha: float = 175.0,
    x_mirror: float = 1.0,
    max_lines: int | None = None,
) -> list[
    tuple[
        list[EventKeyframe],
        list[EventKeyframe],
        list[EventKeyframe],
        list[EventKeyframe],
    ]
]:
    """将 RAG 片段编译为目标 `[start_s, start_s + duration_s]` 内的多线关键帧段列表。"""
    if duration_s <= 0.10:
        return []
    half_w, half_h = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    limit = len(clip.lines) if max_lines is None else min(len(clip.lines), max(1, int(max_lines)))
    results: list[
        tuple[
            list[EventKeyframe],
            list[EventKeyframe],
            list[EventKeyframe],
            list[EventKeyframe],
        ]
    ] = []

    for line_track in clip.lines[:limit]:
        knots = line_track.knots
        if len(knots) < 2:
            continue
        x_kfs: list[EventKeyframe] = []
        y_kfs: list[EventKeyframe] = []
        r_kfs: list[EventKeyframe] = []
        a_kfs: list[EventKeyframe] = []
        n_k = len(knots)
        for idx in range(n_k - 1):
            u0, x0, y0, r0, a0, ease0 = knots[idx]
            u1, x1, y1, r1, a1, _ease1 = knots[idx + 1]
            t0 = start_s + float(np.clip(u0, 0.0, 1.0)) * duration_s
            t1 = start_s + float(np.clip(u1, 0.0, 1.0)) * duration_s
            b0, b1 = _beat_at(t0, bpm_points), _beat_at(t1, bpm_points)
            if b1.to_beats() <= b0.to_beats():
                continue
            sx0 = round(float(np.clip(x0 * x_mirror, -1.12 * half_w, 1.12 * half_w)), 2)
            sx1 = round(float(np.clip(x1 * x_mirror, -1.12 * half_w, 1.12 * half_w)), 2)
            sy0 = round(float(np.clip(y0, -1.12 * half_h, 1.12 * half_h)), 2)
            sy1 = round(float(np.clip(y1, -1.12 * half_h, 1.12 * half_h)), 2)
            sr0 = round(float(np.clip(r0 * x_mirror, -720.0, 720.0)), 2)
            sr1 = round(float(np.clip(r1 * x_mirror, -720.0, 720.0)), 2)
            # 强制段首/段尾柔化至 0 透明度，杜绝移植片段突变闪现或残影滞留
            sa0 = 0.0 if idx == 0 else round(min(max_alpha, max(0.0, a0 * alpha_scale)), 1)
            sa1 = 0.0 if idx == n_k - 2 else round(min(max_alpha, max(0.0, a1 * alpha_scale)), 1)
            ease = normalize_easing_type(ease0)
            x_kfs.append(
                EventKeyframe(start_time=b0, end_time=b1, start=sx0, end=sx1, easing_type=ease)
            )
            y_kfs.append(
                EventKeyframe(start_time=b0, end_time=b1, start=sy0, end=sy1, easing_type=ease)
            )
            r_kfs.append(
                EventKeyframe(start_time=b0, end_time=b1, start=sr0, end=sr1, easing_type=ease)
            )
            a_kfs.append(
                EventKeyframe(
                    start_time=b0,
                    end_time=b1,
                    start=sa0,
                    end=sa1,
                    easing_type=_EASE_OUT_QUAD if sa1 > sa0 else _EASE_IN_QUAD,
                )
            )
        if a_kfs:
            results.append((x_kfs, y_kfs, r_kfs, a_kfs))
    return results


def compile_rag_clip_to_lines(
    clip: RagMotifClip,
    *,
    start_s: float,
    duration_s: float,
    bpm_points: Sequence[BpmPoint],
    total_duration_s: float,
    alpha_scale: float = 0.85,
    max_alpha: float = 175.0,
    line_id_offset: int = 0,
    father: int = 0,
    x_mirror: float = 1.0,
) -> list[JudgeLine]:
    """将单个 `RagMotifClip` 直接编译为带完整 `[0, 0, 1]` 覆盖的纯经典 `JudgeLine` 列表。"""
    end_beat = _beat_at(max(total_duration_s, start_s + duration_s), bpm_points)
    segs = build_rag_clip_track_keyframes(
        clip,
        start_s=start_s,
        duration_s=duration_s,
        bpm_points=bpm_points,
        alpha_scale=alpha_scale,
        max_alpha=max_alpha,
        x_mirror=x_mirror,
    )
    lines: list[JudgeLine] = []
    for idx, (xk, yk, rk, ak) in enumerate(segs):
        s_x = float(xk[0].start) if isinstance(xk[0].start, int | float) else 0.0
        s_y = float(yk[0].start) if isinstance(yk[0].start, int | float) else 0.0
        s_r = float(rk[0].start) if isinstance(rk[0].start, int | float) else 0.0
        lines.append(
            JudgeLine(
                line_id=line_id_offset + len(lines),
                name=f"RagClip_{clip.summary.motif_id[:20]}_{idx + 1}",
                father=father,
                rotate_with_father=(father >= 0),
                is_cover=0,
                z_order=-3,
                event_layers=[
                    EventLayer(
                        layer_index=0,
                        move_x=_cover_float_track(xk, start_val=s_x, end_beat=end_beat),
                        move_y=_cover_float_track(yk, start_val=s_y, end_beat=end_beat),
                        rotate=_cover_float_track(rk, start_val=s_r, end_beat=end_beat),
                        alpha=_cover_float_track(ak, start_val=0.0, end_beat=end_beat),
                        speed=_cover_float_track([], start_val=_DEFAULT_SPEED, end_beat=end_beat),
                    )
                ],
            )
        )
    return lines


__all__ = [
    "DEFAULT_CALIB_CORPUS_PATH",
    "DEFAULT_EXCLUDED_CHART_IDS",
    "DEFAULT_PAIRS_PATH",
    "DEFAULT_RAG_DIR",
    "HumanMotifRagIndex",
    "RagLineTrack",
    "RagMotifClip",
    "build_human_motif_rag_index",
    "build_rag_clip_track_keyframes",
    "compile_rag_clip_to_lines",
    "default_builtin_rag_index",
]
