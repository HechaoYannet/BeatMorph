"""Route B v2 冻结 Omni 导演接口与确定性 MERT-SSM 音频结构导演。

支持双后端、同一 ``GlobalControlSheet`` 契约输出：
1. ``direct_from_mert_ssm``：基于 75 Hz MERT 嵌入的 20 Hz 瞬态新颖度 + 1 Hz 棋盘格 SSM
   乐段切分 + 跨时间轴远距音频孪生（`|Δt| >= 16 s`）聚类，生成严格遵循人类叙事弧、
   `S1 <= 12%` / `S3 <= 4%` 配额、`S5` 预判桥与同孪生同原型律的控制剧本；
2. ``OpenAICompatOmniDirector``：标准 OpenAI 兼容 ``/v1/chat/completions`` 客户端，
   可直接对接本地冻结 ``LFM3-Omni-2B-GGUF``（`llama-server`）或商业原生音频 API，
   无需任何 LLM 微调成本，并对输出执行硬不变量清洗。
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import MERT_FRAME_RATE_HZ
from beatmorph.core.logging import get_logger
from beatmorph_liner.audio_tokens import mert_novelty_flux
from beatmorph_liner.route_b.schema import (
    ARCHETYPE_PRIORS,
    AUDIO_TWIN_K,
    AUDIO_TWIN_MIN_GAP_S,
    AUDIO_TWIN_MIN_GAP_STEPS,
    FINE_DT_S,
    FINE_SUBSTEPS,
    MAX_CLUTTER_CAP,
    MAX_S1_FRACTION,
    MAX_S3_FRACTION,
    MAX_SEQ_STEPS,
    MERT_FEAT_DIM,
    NUM_WORK_LINES,
    STEP_DT_S,
    STEP_RATE_HZ,
    AudioStructure,
    DirectorSection,
    GlobalControlSheet,
    StageArchetype,
    steps_for_duration,
)

logger = get_logger("liner.route_b.director")

_MIN_SECTION_S: float = 7.0
_MAX_SECTION_S: float = 24.0
_BRIDGE_MIN_S: float = 2.0
_BRIDGE_MAX_S: float = 3.5
_TWIN_SIM_PRIMARY: float = 0.62
_TWIN_SIM_FALLBACK: float = 0.48
_MAX_TWIN_CLUSTER_SIZE: int = 3


@dataclass(frozen=True, slots=True)
class OmniDirectorConfig:
    """冻结 Omni 导演（OpenAI 兼容 API / 本地 GGUF server）配置。"""

    base_url: str | None = None
    model: str = "LFM3-Omni-2B"
    api_key: str = ""
    timeout_s: float = 30.0
    temperature: float = 0.2
    style_preset: str = "balanced"
    strict: bool = False


def _smooth_1d(values: NDArray[np.float64], sigma_bins: float) -> NDArray[np.float64]:
    """零相位高斯一维平滑（纯 NumPy，无额外依赖）。"""
    n = int(values.size)
    if n < 3 or sigma_bins <= 0.25:
        return values.copy()
    half = max(1, min(n - 1, round(3.0 * sigma_bins)))
    x = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_bins) ** 2)
    kernel /= float(np.sum(kernel))
    padded = np.pad(values, (half, half), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float64)


def _minmax_01(values: NDArray[np.float64], default: float = 0.5) -> NDArray[np.float64]:
    if values.size == 0:
        return values.astype(np.float64)
    lo = float(np.percentile(values, 2.0))
    hi = float(np.percentile(values, 98.0))
    if hi - lo < 1e-8:
        lo, hi = float(np.min(values)), float(np.max(values))
    if hi - lo < 1e-8:
        return np.full_like(values, default, dtype=np.float64)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _pool_frames_mean(
    arr: NDArray[np.float64],
    n_bins: int,
    bin_dt_s: float,
    frame_rate_hz: float,
) -> NDArray[np.float64]:
    """利用前缀和在 O(F*D) 内将 75 Hz MERT 精准池化到指定秒网格。"""
    n_frames, feat_dim = int(arr.shape[0]), int(arr.shape[1])
    if n_frames == 0:
        return np.zeros((n_bins, feat_dim), dtype=np.float64)
    edges = np.arange(n_bins + 1, dtype=np.float64) * (bin_dt_s * frame_rate_hz)
    f0 = np.clip(np.floor(edges[:-1]).astype(np.int64), 0, n_frames - 1)
    f1 = np.clip(np.ceil(edges[1:]).astype(np.int64), f0 + 1, n_frames)
    csum = np.empty((n_frames + 1, feat_dim), dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(arr, axis=0, out=csum[1:])
    counts = np.maximum(1, f1 - f0).astype(np.float64)[:, None]
    return np.asarray((csum[f1] - csum[f0]) / counts, dtype=np.float64)


def _pool_frames_max(
    values: NDArray[np.float64],
    n_bins: int,
    bin_dt_s: float,
    frame_rate_hz: float,
) -> NDArray[np.float64]:
    """将 75 Hz 一维瞬态包络按窗口最大值池化至 20 Hz，保留精确起跳脉冲。"""
    n_frames = int(values.size)
    if n_frames == 0:
        return np.zeros(n_bins, dtype=np.float64)
    edges = np.arange(n_bins + 1, dtype=np.float64) * (bin_dt_s * frame_rate_hz)
    f0 = np.clip(np.floor(edges[:-1]).astype(np.int64), 0, n_frames - 1)
    f1 = np.clip(np.ceil(edges[1:]).astype(np.int64), f0 + 1, n_frames)
    out = np.empty(n_bins, dtype=np.float64)
    for idx in range(n_bins):
        out[idx] = float(np.max(values[int(f0[idx]) : int(f1[idx])]))
    return out


def _ssm_checkerboard_novelty(unit_vecs: NDArray[np.float64], half_win: int) -> NDArray[np.float64]:
    """在 L2 归一化特征的自相似矩阵上计算高斯棋盘格乐段边界新颖度。"""
    n = int(unit_vecs.shape[0])
    if n < 4:
        return np.zeros(n, dtype=np.float64)
    hw = max(2, min(half_win, n // 2))
    coords = np.arange(-hw, hw + 1, dtype=np.float64)
    sigma = max(1.5, float(hw) * 0.5)
    gauss = np.exp(-0.5 * (coords / sigma) ** 2)
    sgn = np.where(coords < 0.0, -1.0, np.where(coords > 0.0, 1.0, 0.0))
    kernel = np.outer(gauss * sgn, gauss * sgn)
    kernel /= max(float(np.sum(np.abs(kernel))), 1.0)

    ssm = unit_vecs @ unit_vecs.T
    novelty = np.zeros(n, dtype=np.float64)
    for center in range(n):
        i0 = center - hw
        i1 = center + hw + 1
        lo = max(0, i0)
        hi = min(n, i1)
        k_lo = lo - i0
        k_hi = k_lo + (hi - lo)
        novelty[center] = max(0.0, float(np.sum(ssm[lo:hi, lo:hi] * kernel[k_lo:k_hi, k_lo:k_hi])))
    return _minmax_01(novelty, default=0.0)


def _compute_step_twins(
    mert_4hz: NDArray[np.float64],
    *,
    k_twins: int = AUDIO_TWIN_K,
    min_gap_steps: int = AUDIO_TWIN_MIN_GAP_STEPS,
) -> NDArray[np.int64]:
    """计算每个 4 Hz 步的 Top-K 跨时间轴远距音频孪生步索引（`|t_i - t_j| >= 16 s`）。"""
    n_steps = int(mert_4hz.shape[0])
    if n_steps <= 1:
        return np.zeros((max(n_steps, 1), k_twins), dtype=np.int64)

    # 先降采样至 2 Hz（0.5 s 精度，T/2 <= 512）计算全曲平滑余弦自相似矩阵
    stride = 2 if n_steps >= 8 else 1
    n_coarse = math.ceil(n_steps / stride)
    coarse = np.zeros((n_coarse, int(mert_4hz.shape[1])), dtype=np.float64)
    for idx in range(n_coarse):
        s0 = idx * stride
        s1 = min(n_steps, s0 + stride)
        coarse[idx] = np.mean(mert_4hz[s0:s1], axis=0)
    # 沿时间轻度平滑（±1 步）减少局部单音噪声，提升乐句级孪生召回
    if n_coarse >= 3:
        padded = np.pad(coarse, ((1, 1), (0, 0)), mode="edge")
        coarse = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]
    # 去曲目均值中心化，消除 MERT 隐藏层全局常偏置导致的余弦塌缩（0.90–0.99 窄锥）
    centered = coarse - np.mean(coarse, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    unit = centered / np.maximum(norms, 1e-8)
    sim = unit @ unit.T

    eff_gap_coarse = max(1, min(min_gap_steps // stride, max(1, n_coarse // 4)))
    idx_grid = np.arange(n_coarse, dtype=np.int64)
    dist_mat = np.abs(idx_grid[:, None] - idx_grid[None, :])
    sim_masked = np.where(dist_mat >= eff_gap_coarse, sim, -2.0)

    # 贪婪选出彼此至少相隔 4 个粗步（~2 s）的 Top-K 孪生位置，防止 4 个孪生挤在同一拍
    nms_radius = max(1, round(2.0 / (STEP_DT_S * float(stride))))
    twins_coarse = np.zeros((n_coarse, k_twins), dtype=np.int64)
    for row_idx in range(n_coarse):
        row = sim_masked[row_idx].copy()
        chosen: list[int] = []
        for _ in range(k_twins):
            best = int(np.argmax(row))
            if row[best] <= -1.5:
                # 极短音频回退到距离最远的合法索引
                fallback = (row_idx + max(1, n_coarse // 2)) % n_coarse
                chosen.append(fallback)
                continue
            chosen.append(best)
            lo = max(0, best - nms_radius)
            hi = min(n_coarse, best + nms_radius + 1)
            row[lo:hi] = -2.0
        twins_coarse[row_idx] = np.asarray(chosen, dtype=np.int64)

    fine_map = np.minimum(np.arange(n_steps, dtype=np.int64) // stride, n_coarse - 1)
    twins_4hz = np.clip(twins_coarse[fine_map] * stride, 0, n_steps - 1)
    return twins_4hz.astype(np.int64)


def _detect_section_boundaries(
    novelty_1hz: NDArray[np.float64],
    duration_s: float,
) -> tuple[float, ...]:
    """从 1 Hz 棋盘格新颖度曲线切分音乐乐段边界（满足最小/最大段长约束）。"""
    if duration_s <= _MIN_SECTION_S * 1.6:
        return (0.0, round(float(duration_s), 3))

    n_sec = int(novelty_1hz.size)
    peaks: list[tuple[float, int]] = []
    min_margin = max(2, round(_MIN_SECTION_S))
    for t in range(min_margin, max(min_margin, n_sec - min_margin)):
        val = float(novelty_1hz[t])
        if val >= float(novelty_1hz[t - 1]) and val >= float(novelty_1hz[t + 1]) and val >= 0.22:
            peaks.append((val, t))
    peaks.sort(key=lambda item: item[0], reverse=True)

    selected: list[float] = [0.0, float(duration_s)]
    for _score, t_sec in peaks:
        cand = float(t_sec)
        if all(abs(cand - existing) >= _MIN_SECTION_S for existing in selected):
            selected.append(cand)
    selected.sort()

    # 对过长段落（> _MAX_SECTION_S）递归在局部新颖度最高处二分补切，确保每段均 <= _MAX_SECTION_S
    stack: list[tuple[float, float]] = [
        (selected[i], selected[i + 1]) for i in range(len(selected) - 1)
    ]
    stack.reverse()
    refined: list[float] = [selected[0]]
    while stack:
        a, b = stack.pop()
        if b - a <= _MAX_SECTION_S:
            refined.append(b)
            continue
        mid_lo = max(1, round(a + _MIN_SECTION_S))
        mid_hi = min(n_sec - 1, round(b - _MIN_SECTION_S))
        if mid_hi <= mid_lo:
            split_t = 0.5 * (a + b)
        else:
            sub = novelty_1hz[mid_lo : mid_hi + 1]
            split_t = float(mid_lo + int(np.argmax(sub)))
        stack.append((split_t, b))
        stack.append((a, split_t))

    return tuple(round(float(x), 3) for x in refined)


def _union_find_twins(n_secs: int, pairs: list[tuple[float, int, int]]) -> tuple[int, ...]:
    parent = list(range(n_secs))
    sizes = [1] * n_secs

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> bool:
        ra, rb = _find(a), _find(b)
        if ra == rb or sizes[ra] + sizes[rb] > _MAX_TWIN_CLUSTER_SIZE:
            return False
        parent[rb] = ra
        sizes[ra] += sizes[rb]
        return True

    matched_any = False
    for score, i, j in pairs:
        if score >= _TWIN_SIM_PRIMARY and _union(i, j):
            matched_any = True
    if not matched_any and pairs and pairs[0][0] >= _TWIN_SIM_FALLBACK:
        for score, i, j in pairs[:2]:
            if score >= _TWIN_SIM_FALLBACK:
                _union(i, j)

    members: dict[int, list[int]] = {}
    for idx in range(n_secs):
        members.setdefault(_find(idx), []).append(idx)

    group_ids = [-1] * n_secs
    next_gid = 0
    for root in sorted(members):
        grp = members[root]
        if len(grp) >= 2:
            for member in grp:
                group_ids[member] = next_gid
            next_gid += 1
    return tuple(group_ids)


def _cluster_section_twins(
    mert_4hz: NDArray[np.float64],
    boundaries_s: tuple[float, ...],
) -> tuple[int, ...]:
    """对相隔 `>= 16 s` 且去均值余弦相似度高的远距乐段赋予相同 `twin_group_id`。"""
    n_secs = max(0, len(boundaries_s) - 1)
    if n_secs < 2:
        return tuple(-1 for _ in range(n_secs))

    n_steps = int(mert_4hz.shape[0])
    mert_centered = mert_4hz - np.mean(mert_4hz, axis=0, keepdims=True)
    sec_vecs = np.zeros((n_secs, int(mert_4hz.shape[1])), dtype=np.float64)
    centers = np.zeros(n_secs, dtype=np.float64)
    for idx in range(n_secs):
        t0, t1 = boundaries_s[idx], boundaries_s[idx + 1]
        centers[idx] = 0.5 * (t0 + t1)
        s0 = max(0, min(n_steps - 1, round(t0 * STEP_RATE_HZ)))
        s1 = max(s0 + 1, min(n_steps, round(t1 * STEP_RATE_HZ)))
        vec = np.mean(mert_centered[s0:s1], axis=0)
        norm = float(np.linalg.norm(vec))
        sec_vecs[idx] = vec / max(norm, 1e-8)

    sim = sec_vecs @ sec_vecs.T
    pairs = [
        (float(sim[i, j]), i, j)
        for i in range(n_secs)
        for j in range(i + 1, n_secs)
        if abs(float(centers[j] - centers[i])) >= AUDIO_TWIN_MIN_GAP_S
    ]
    pairs.sort(key=lambda item: item[0], reverse=True)
    return _union_find_twins(n_secs, pairs)


def analyze_audio_structure(
    mert_features: NDArray[np.floating[Any]],
    *,
    duration_s: float | None = None,
    max_steps: int = MAX_SEQ_STEPS,
) -> AudioStructure:
    """从 75 Hz MERT 特征提取 4 Hz 编排输入、20 Hz 瞬态包络、曲式边界与音频孪生索引。"""
    rate = float(MERT_FRAME_RATE_HZ)
    arr = np.asarray(mert_features, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_frames = int(arr.shape[0])
    feat_dim = int(arr.shape[1]) if arr.ndim >= 2 else MERT_FEAT_DIM
    inferred_dur = float(n_frames) / rate if n_frames > 0 else 4.0
    resolved_dur = inferred_dur if duration_s is None else float(duration_s)
    max_dur = float(max_steps) * STEP_DT_S
    resolved_dur = max(STEP_DT_S, min(resolved_dur, max_dur))
    n_steps = steps_for_duration(resolved_dur, max_steps=max_steps)
    n_fine = n_steps * FINE_SUBSTEPS

    if n_frames == 0:
        zeros_mert = np.zeros((n_steps, feat_dim), dtype=np.float32)
        zeros_fine = np.zeros((n_steps, FINE_SUBSTEPS), dtype=np.float32)
        progress = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)
        scalars = np.stack(
            [
                np.full(n_steps, 0.5, dtype=np.float32),
                np.zeros(n_steps, dtype=np.float32),
                np.zeros(n_steps, dtype=np.float32),
                progress,
            ],
            axis=-1,
        )
        return AudioStructure(
            duration_s=resolved_dur,
            n_steps=n_steps,
            mert_4hz=zeros_mert,
            fine_onset=zeros_fine,
            audio_scalars=scalars,
            twin_indices=np.zeros((n_steps, AUDIO_TWIN_K), dtype=np.int64),
            section_boundaries_s=(0.0, round(resolved_dur, 3)),
            section_twin_groups=(-1,),
            section_energies=(0.5,),
            fine_flux_20hz=np.zeros(n_fine, dtype=np.float32),
        )

    # 1. 75 Hz 差分通量 -> 20 Hz 瞬态峰值包络
    flux_75 = mert_novelty_flux(arr)
    raw_vel_75 = np.zeros(n_frames, dtype=np.float64)
    if n_frames >= 2:
        raw_vel_75[1:] = np.linalg.norm(arr[1:] - arr[:-1], axis=-1)
    fine_flux = _pool_frames_max(flux_75, n_fine, FINE_DT_S, rate)
    fine_onset = fine_flux.reshape(n_steps, FINE_SUBSTEPS)

    # 2. 4 Hz MERT 池化与音色/动势综合能量曲线
    mert_4hz = _pool_frames_mean(arr, n_steps, STEP_DT_S, rate)
    norm_4hz = np.linalg.norm(mert_4hz, axis=-1)
    vel_4hz = _pool_frames_mean(raw_vel_75[:, None], n_steps, STEP_DT_S, rate).reshape(-1)
    onset_peak_4hz = np.max(np.maximum(0.0, fine_onset), axis=-1)

    energy_raw = 0.65 * _minmax_01(_smooth_1d(vel_4hz, 6.0)) + 0.35 * _minmax_01(
        _smooth_1d(norm_4hz, 6.0),
    )
    energy_norm = _minmax_01(energy_raw)
    onset_norm = _minmax_01(onset_peak_4hz, default=0.0)

    # 3. 1 Hz 去均值 SSM 棋盘格边界新颖度（避免 MERT 全局常偏置压缩动态范围）
    n_1hz = max(1, math.ceil(float(n_steps) / STEP_RATE_HZ))
    mert_1hz = _pool_frames_mean(arr, n_1hz, 1.0, rate)
    mert_1hz_c = mert_1hz - np.mean(mert_1hz, axis=0, keepdims=True)
    unit_1hz = mert_1hz_c / np.maximum(np.linalg.norm(mert_1hz_c, axis=-1, keepdims=True), 1e-8)
    novelty_1hz = _ssm_checkerboard_novelty(unit_1hz, half_win=8)
    novelty_4hz = np.interp(
        np.arange(n_steps, dtype=np.float64) * STEP_DT_S,
        np.arange(n_1hz, dtype=np.float64),
        novelty_1hz,
    )

    progress = (
        np.linspace(0.0, 1.0, n_steps, dtype=np.float64)
        if n_steps > 1
        else np.zeros(1, dtype=np.float64)
    )
    audio_scalars = np.stack([energy_norm, onset_norm, novelty_4hz, progress], axis=-1).astype(
        np.float32,
    )

    # 4. 乐段切分与跨时间轴孪生检测
    boundaries = _detect_section_boundaries(novelty_1hz, resolved_dur)
    sec_twins = _cluster_section_twins(mert_4hz, boundaries)
    sec_energies: list[float] = []
    for idx in range(len(boundaries) - 1):
        s0 = max(0, min(n_steps - 1, round(boundaries[idx] * STEP_RATE_HZ)))
        s1 = max(s0 + 1, min(n_steps, round(boundaries[idx + 1] * STEP_RATE_HZ)))
        sec_energies.append(round(float(np.mean(energy_norm[s0:s1])), 4))

    twin_indices = _compute_step_twins(mert_4hz)

    return AudioStructure(
        duration_s=resolved_dur,
        n_steps=n_steps,
        mert_4hz=mert_4hz.astype(np.float32),
        fine_onset=fine_onset.astype(np.float32),
        audio_scalars=audio_scalars,
        twin_indices=twin_indices,
        section_boundaries_s=boundaries,
        section_twin_groups=sec_twins,
        section_energies=tuple(sec_energies),
        fine_flux_20hz=fine_flux.astype(np.float32),
    )


def _apply_style_budgets(
    archetype: StageArchetype,
    *,
    energy: float,
    style_preset: str,
    difficulty: float,
) -> tuple[float, float, float, float, float]:
    """由原型先验 + 段落能量 + 风格预设 + 难度生成 5 维连续预算。"""
    prior = ARCHETYPE_PRIORS[archetype]
    diff_delta = max(-0.10, min(0.10, (float(difficulty) - 14.0) * 0.02))
    e_delta = (float(energy) - 0.5) * 0.22

    cam = prior.camera_energy + e_delta
    accent = prior.accent_density + e_delta + diff_delta
    clutter = prior.clutter_cap
    readability = prior.readability_floor
    active = prior.target_active_lines + 0.15 * max(0.0, diff_delta * 5.0)

    preset = style_preset.lower().strip()
    if preset == "cinematic_camera":
        cam = min(1.0, cam + 0.20)
        accent = min(1.0, accent + 0.08)
        clutter = min(MAX_CLUTTER_CAP, clutter + 0.15)
    elif preset == "minimalist_calm":
        cam = max(0.16, cam * 0.62)
        accent = accent * 0.42
        clutter = min(1.35, clutter * 0.72)
        readability = min(1.0, readability + 0.05)
        active = 1.55 if archetype is StageArchetype.S2_LAYERED_CAMERA else 1.0

    return (
        round(float(np.clip(cam, 0.0, 1.0)), 4),
        round(float(np.clip(accent, 0.0, 1.0)), 4),
        round(float(np.clip(clutter, 0.5, MAX_CLUTTER_CAP)), 4),
        round(float(np.clip(readability, 0.5, 1.0)), 4),
        round(float(np.clip(active, 1.0, float(NUM_WORK_LINES))), 4),
    )


def enforce_control_sheet_invariants(sheet: GlobalControlSheet) -> GlobalControlSheet:
    """强制清洗控制剧本的硬不变量：孪生原型一致、`S1 <= 12%`、`S3 <= 4%`、`clutter <= 2.5`。"""
    sections = sorted(sheet.sections, key=lambda sec: sec.start_s)
    total_dur = max(float(sheet.duration_s), 1e-6)

    # 1. 远距孪生段原型统一（按组内最主要原型对齐）
    group_votes: dict[int, dict[StageArchetype, float]] = {}
    for sec in sections:
        if sec.twin_group_id >= 0:
            votes = group_votes.setdefault(sec.twin_group_id, {})
            votes[sec.archetype] = votes.get(sec.archetype, 0.0) + sec.duration_s
    group_arch: dict[int, StageArchetype] = {
        gid: max(votes.items(), key=lambda kv: kv[1])[0] for gid, votes in group_votes.items()
    }
    archs: list[StageArchetype] = [
        group_arch.get(sec.twin_group_id, sec.archetype) for sec in sections
    ]

    # 2. 硬配额：S1_SymClimax <= 12%（若孪生组超标则整组降级为 S6_DualCameraDrive，保孪生一致）
    def _cap_archetype(
        target: StageArchetype,
        fallback: StageArchetype,
        max_frac: float,
    ) -> None:
        while True:
            cur_frac = (
                sum(sections[i].duration_s for i, a in enumerate(archs) if a is target) / total_dur
            )
            if cur_frac <= max_frac + 1e-6:
                break
            # 找到占比最低或最早出现的 target 段落/组降级
            candidates = [i for i, a in enumerate(archs) if a is target]
            drop_idx = min(candidates, key=lambda i: (sections[i].camera_energy, i))
            gid = sections[drop_idx].twin_group_id
            if gid >= 0:
                for i, sec in enumerate(sections):
                    if sec.twin_group_id == gid:
                        archs[i] = fallback
            else:
                archs[drop_idx] = fallback

    _cap_archetype(
        StageArchetype.S1_SYM_CLIMAX, StageArchetype.S6_DUAL_CAMERA_DRIVE, MAX_S1_FRACTION
    )
    _cap_archetype(
        StageArchetype.S3_KINETIC_BURST, StageArchetype.S2_LAYERED_CAMERA, MAX_S3_FRACTION
    )

    cleaned: list[DirectorSection] = []
    for idx, (sec, arch) in enumerate(zip(sections, archs, strict=True)):
        start_s = 0.0 if idx == 0 else cleaned[-1].end_s
        end_s = (
            float(sheet.duration_s) if idx == len(sections) - 1 else max(start_s + 0.25, sec.end_s)
        )
        prior = ARCHETYPE_PRIORS[arch]
        clutter_cap = min(MAX_CLUTTER_CAP, max(0.5, sec.clutter_cap))
        if arch is StageArchetype.S0_NEGATIVE_SPACE:
            clutter_cap = min(clutter_cap, 0.85)
        cleaned.append(
            DirectorSection(
                section_id=idx,
                start_s=round(start_s, 3),
                end_s=round(end_s, 3),
                archetype=arch,
                camera_energy=round(float(np.clip(sec.camera_energy, 0.0, 1.0)), 4),
                accent_density=round(float(np.clip(sec.accent_density, 0.0, 1.0)), 4),
                clutter_cap=round(clutter_cap, 4),
                readability_floor=round(
                    float(
                        np.clip(
                            max(sec.readability_floor, prior.readability_floor - 0.12), 0.5, 1.0
                        )
                    ),
                    4,
                ),
                target_active_lines=round(
                    float(np.clip(sec.target_active_lines, 1.0, float(NUM_WORK_LINES))),
                    4,
                ),
                twin_group_id=sec.twin_group_id,
                notes=sec.notes,
            ),
        )
    return GlobalControlSheet(
        duration_s=round(float(sheet.duration_s), 3),
        style_preset=sheet.style_preset,
        director_source=sheet.director_source,
        sections=cleaned,
    )


def _assign_base_archetypes(
    boundaries: tuple[float, ...],
    twins: tuple[int, ...],
    energies: tuple[float, ...],
    *,
    preset: str,
    total_dur: float,
) -> tuple[list[StageArchetype], list[float]]:
    n_secs = max(1, len(boundaries) - 1)
    group_indices: dict[int, list[int]] = {}
    for idx in range(n_secs):
        gid = twins[idx]
        if gid >= 0:
            group_indices.setdefault(gid, []).append(idx)

    eff_energies = list(energies)
    for grp in group_indices.values():
        mean_e = float(np.mean([energies[i] for i in grp]))
        for i in grp:
            eff_energies[i] = mean_e

    sorted_e = sorted(eff_energies)
    median_e = sorted_e[len(sorted_e) // 2]
    q75_e = sorted_e[min(len(sorted_e) - 1, int(0.75 * len(sorted_e)))]
    q25_e = sorted_e[max(0, int(0.16 * len(sorted_e)))]

    unit_keys: list[tuple[float, list[int]]] = []
    seen_units: set[int] = set()
    for idx in range(n_secs):
        if idx in seen_units:
            continue
        gid = twins[idx]
        members = group_indices[gid] if gid >= 0 else [idx]
        seen_units.update(members)
        unit_keys.append((eff_energies[idx], members))
    unit_keys.sort(key=lambda item: item[0], reverse=True)

    assigned = [StageArchetype.S4_FRAMED_CALM] * n_secs
    s0_used_s = 0.0
    s1_used_s = 0.0
    high_toggle = 0
    mid_toggle = 0
    for e_val, members in unit_keys:
        unit_dur = sum(boundaries[i + 1] - boundaries[i] for i in members)
        is_edge = all(i in (0, n_secs - 1) for i in members)
        arch, s0_used_s, s1_used_s, high_toggle, mid_toggle = _choose_unit_archetype(
            e_val,
            unit_dur=unit_dur,
            is_edge=is_edge,
            n_secs=n_secs,
            preset=preset,
            total_dur=total_dur,
            q25_e=q25_e,
            median_e=median_e,
            q75_e=q75_e,
            s0_used_s=s0_used_s,
            s1_used_s=s1_used_s,
            high_toggle=high_toggle,
            mid_toggle=mid_toggle,
        )
        for i in members:
            assigned[i] = arch
    return assigned, eff_energies


def _choose_unit_archetype(
    e_val: float,
    *,
    unit_dur: float,
    is_edge: bool,
    n_secs: int,
    preset: str,
    total_dur: float,
    q25_e: float,
    median_e: float,
    q75_e: float,
    s0_used_s: float,
    s1_used_s: float,
    high_toggle: int,
    mid_toggle: int,
) -> tuple[StageArchetype, float, float, int, int]:
    result = StageArchetype.S4_FRAMED_CALM
    if preset == "minimalist_calm":
        if (e_val <= q25_e or is_edge) and (s0_used_s + unit_dur) / total_dur <= 0.44:
            result = StageArchetype.S0_NEGATIVE_SPACE
            s0_used_s += unit_dur
        elif e_val >= q75_e and (s1_used_s + unit_dur) / total_dur <= 0.30:
            result = StageArchetype.S2_LAYERED_CAMERA
            s1_used_s += unit_dur
    elif ((is_edge and e_val < q75_e and n_secs >= 3) or (e_val <= q25_e and n_secs >= 4)) and (
        s0_used_s + unit_dur
    ) / total_dur <= 0.21:
        result = StageArchetype.S0_NEGATIVE_SPACE
        s0_used_s += unit_dur
    elif e_val >= q75_e and (s1_used_s + unit_dur) / total_dur <= MAX_S1_FRACTION and not is_edge:
        result = StageArchetype.S1_SYM_CLIMAX
        s1_used_s += unit_dur
    elif e_val >= median_e:
        pair = (
            (StageArchetype.S6_DUAL_CAMERA_DRIVE, StageArchetype.S2_LAYERED_CAMERA)
            if preset == "cinematic_camera"
            else (StageArchetype.S2_LAYERED_CAMERA, StageArchetype.S6_DUAL_CAMERA_DRIVE)
        )
        result = pair[high_toggle % 2]
        high_toggle += 1
    else:
        mid_pair = (StageArchetype.S4_FRAMED_CALM, StageArchetype.S7_ANGLED_DIALOGUE)
        result = mid_pair[mid_toggle % 2]
        mid_toggle += 1
    return result, s0_used_s, s1_used_s, high_toggle, mid_toggle


def _find_peak_burst_section(
    boundaries: tuple[float, ...],
    twins: tuple[int, ...],
    eff_energies: list[float],
    *,
    preset: str,
    total_dur: float,
) -> int:
    if preset == "minimalist_calm" or total_dur < 45.0:
        return -1
    best_idx = -1
    best_jump = 0.14
    for idx in range(1, len(eff_energies)):
        if twins[idx] >= 0:
            continue
        jump = eff_energies[idx] - eff_energies[idx - 1]
        if jump > best_jump and (boundaries[idx + 1] - boundaries[idx]) >= 7.5:
            best_jump = jump
            best_idx = idx
    return best_idx


def _ensure_balanced_s0_and_s1_spans(
    raw_spans: list[tuple[float, float, StageArchetype, float, int, str]],
    *,
    preset: str,
    total_dur: float,
) -> list[tuple[float, float, StageArchetype, float, int, str]]:
    """保证非极简模式拥有核心 S1 高潮子乐句（6–11%）与克制 S0 留白（12–22%）。"""
    if preset == "minimalist_calm" or total_dur < 45.0:
        return raw_spans

    out = list(raw_spans)
    # 1. 若无 S1（例如较长孪生副歌超 12% 配额被整体降级），在最高能中段核心切出 6–10s S1 华彩峰
    s1_frac = (
        sum((b - a) for a, b, arch, _, _, _ in out if arch is StageArchetype.S1_SYM_CLIMAX)
        / total_dur
    )
    if s1_frac < 0.05:
        cands = [
            idx
            for idx, (a, b, arch, _, _, _) in enumerate(out)
            if 0 < idx < len(out) - 1
            and arch in {StageArchetype.S2_LAYERED_CAMERA, StageArchetype.S6_DUAL_CAMERA_DRIVE}
            and (b - a) >= 7.0
        ]
        if cands:
            best = max(cands, key=lambda i: out[i][3])
            a, b, arch, e_val, gid, note = out[best]
            climax_dur = min(10.0, max(6.0, 0.095 * total_dur), (b - a) - 2.0)
            if climax_dur >= 5.5:
                mid_start = a + 0.5 * ((b - a) - climax_dur)
                mid_end = mid_start + climax_dur
                replacement: list[tuple[float, float, StageArchetype, float, int, str]] = []
                if mid_start - a >= 1.5:
                    replacement.append((a, mid_start, arch, e_val, gid, note))
                else:
                    mid_start = a
                replacement.append(
                    (
                        mid_start,
                        mid_end,
                        StageArchetype.S1_SYM_CLIMAX,
                        min(1.0, e_val + 0.10),
                        -1,
                        "Core climax symmetric highlight",
                    ),
                )
                if b - mid_end >= 1.5:
                    replacement.append((mid_end, b, arch, e_val, gid, note))
                else:
                    replacement[-1] = (
                        mid_start,
                        b,
                        StageArchetype.S1_SYM_CLIMAX,
                        min(1.0, e_val + 0.10),
                        -1,
                        "Core climax symmetric highlight",
                    )
                out[best : best + 1] = replacement

    # 2. 若 S0 不足 12%，把最安静的非高潮段（优先前奏）设为 S0 留白
    s0_frac = (
        sum((b - a) for a, b, arch, _, _, _ in out if arch is StageArchetype.S0_NEGATIVE_SPACE)
        / total_dur
    )
    if s0_frac < 0.11 and len(out) >= 3:
        calm_cands = [
            idx
            for idx, (a, b, arch, _, gid, _) in enumerate(out)
            if arch in {StageArchetype.S4_FRAMED_CALM, StageArchetype.S7_ANGLED_DIALOGUE}
            and gid == -1
            and (s0_frac + (b - a) / total_dur) <= 0.22
        ]
        if calm_cands:
            pick = min(calm_cands, key=lambda i: (0 if i == 0 else 1, out[i][3]))
            a, b, _arch, e_val, gid, note = out[pick]
            out[pick] = (a, b, StageArchetype.S0_NEGATIVE_SPACE, e_val, gid, note)
    return out


def direct_from_mert_ssm(
    structure: AudioStructure,
    *,
    style_preset: str = "balanced",
    difficulty: float = 15.0,
) -> GlobalControlSheet:
    """确定性 MERT-SSM 音频结构导演：由曲式边界、能量弧与远距孪生编排 `GlobalControlSheet`。"""
    boundaries = structure.section_boundaries_s
    twins = structure.section_twin_groups
    energies = structure.section_energies
    n_secs = max(1, len(boundaries) - 1)
    total_dur = max(float(structure.duration_s), STEP_DT_S)
    preset = style_preset.lower().strip()

    assigned, eff_energies = _assign_base_archetypes(
        boundaries,
        twins,
        energies,
        preset=preset,
        total_dur=total_dur,
    )
    best_jump_idx = _find_peak_burst_section(
        boundaries,
        twins,
        eff_energies,
        preset=preset,
        total_dur=total_dur,
    )

    high_set = {
        StageArchetype.S1_SYM_CLIMAX,
        StageArchetype.S2_LAYERED_CAMERA,
        StageArchetype.S6_DUAL_CAMERA_DRIVE,
    }
    calm_set = {
        StageArchetype.S0_NEGATIVE_SPACE,
        StageArchetype.S4_FRAMED_CALM,
        StageArchetype.S7_ANGLED_DIALOGUE,
    }
    max_s3_s = MAX_S3_FRACTION * total_dur
    raw_spans: list[tuple[float, float, StageArchetype, float, int, str]] = []

    for idx in range(n_secs):
        t0, t1 = float(boundaries[idx]), float(boundaries[idx + 1])
        arch, e_val, gid = assigned[idx], float(energies[idx]), int(twins[idx])
        dur = t1 - t0

        if idx == best_jump_idx and max_s3_s >= 2.5:
            burst_dur = min(3.25, max_s3_s - 0.1, dur * 0.30)
            if burst_dur >= 2.25:
                raw_spans.append(
                    (
                        t0,
                        t0 + burst_dur,
                        StageArchetype.S3_KINETIC_BURST,
                        min(1.0, e_val + 0.12),
                        -1,
                        "Peak kinetic punctuation burst",
                    ),
                )
                t0 += burst_dur
                dur = t1 - t0

        needs_bridge = (
            idx + 1 < n_secs
            and arch in calm_set
            and assigned[idx + 1] in high_set
            and dur >= 6.5
            and preset != "minimalist_calm"
        )
        if needs_bridge:
            bridge_dur = min(_BRIDGE_MAX_S, max(_BRIDGE_MIN_S, dur * 0.24))
            split_t = t1 - bridge_dur
            raw_spans.append((t0, split_t, arch, e_val, gid, f"Section {idx}"))
            raw_spans.append(
                (
                    split_t,
                    t1,
                    StageArchetype.S5_ANTICIPATION_BRIDGE,
                    min(1.0, 0.5 * (e_val + float(energies[idx + 1]))),
                    -1,
                    "Pre-chorus anticipation handoff bridge",
                ),
            )
        else:
            raw_spans.append((t0, t1, arch, e_val, gid, f"Section {idx}"))

    raw_spans = _ensure_balanced_s0_and_s1_spans(raw_spans, preset=preset, total_dur=total_dur)

    sections: list[DirectorSection] = []
    for sec_idx, (t0, t1, arch, e_val, gid, note) in enumerate(raw_spans):
        cam, accent, clutter, read_floor, active = _apply_style_budgets(
            arch,
            energy=e_val,
            style_preset=preset,
            difficulty=difficulty,
        )
        sections.append(
            DirectorSection(
                section_id=sec_idx,
                start_s=round(t0, 3),
                end_s=round(t1, 3),
                archetype=arch,
                camera_energy=cam,
                accent_density=accent,
                clutter_cap=clutter,
                readability_floor=read_floor,
                target_active_lines=active,
                twin_group_id=gid,
                notes=note,
            ),
        )

    sheet = GlobalControlSheet(
        duration_s=round(total_dur, 3),
        style_preset=preset,
        director_source="deterministic_mert_ssm",
        sections=sections,
    )
    return enforce_control_sheet_invariants(sheet)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class OpenAICompatOmniDirector:
    """兼容本地 `LFM3-Omni-2B-GGUF` (`llama-server`) 与商业 API 的冻结导演客户端。"""

    def __init__(self, config: OmniDirectorConfig | None = None) -> None:
        self.config = config if config is not None else OmniDirectorConfig()

    def build_messages(
        self,
        structure: AudioStructure,
        *,
        difficulty: float = 15.0,
    ) -> list[dict[str, str]]:
        """构造给冻结 Omni/LLM 导演的结构化音乐分析提示词。"""
        sec_lines: list[str] = []
        bounds = structure.section_boundaries_s
        for idx in range(len(bounds) - 1):
            sec_lines.append(
                f"  - sec {idx}: [{bounds[idx]:.2f}s, {bounds[idx + 1]:.2f}s], "
                f"energy={structure.section_energies[idx]:.2f}, "
                f"twin_group={structure.section_twin_groups[idx]}",
            )
        sys_prompt = (
            "You are a master Phigros chart choreographer. Return ONLY valid JSON matching "
            "GlobalControlSheet(duration_s, style_preset, director_source, sections). "
            "Valid archetypes: S0_NegativeSpace, S1_SymClimax (<=12% song), S2_LayeredCamera, "
            "S3_KineticBurst (<=4% song), S4_FramedCalm, S5_AnticipationBridge (2-4s pre-drop), "
            "S6_DualCameraDrive, S7_AngledDialogue. Enforce clutter_cap <= 2.5 and assign "
            "identical archetypes to sections sharing the same twin_group_id >= 0."
        )
        user_prompt = (
            f"Song duration: {structure.duration_s:.2f}s, difficulty: {difficulty:.1f}, "
            f"style_preset: {self.config.style_preset}.\n"
            "MERT-SSM musical sections:\n" + "\n".join(sec_lines)
        )
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def direct(
        self,
        structure: AudioStructure,
        *,
        difficulty: float = 15.0,
    ) -> GlobalControlSheet:
        """请求外部 OpenAI 兼容端点生成控制剧本；离线或未配置时按配置回退至确定性导演。"""
        if not self.config.base_url:
            return direct_from_mert_ssm(
                structure,
                style_preset=self.config.style_preset,
                difficulty=difficulty,
            )

        endpoint = self.config.base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"
        payload = {
            "model": self.config.model,
            "temperature": float(self.config.temperature),
            "messages": self.build_messages(structure, difficulty=difficulty),
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(self.config.timeout_s)) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = str(body["choices"][0]["message"]["content"])
            parsed = json.loads(_strip_json_fences(content))
            parsed.setdefault("duration_s", round(float(structure.duration_s), 3))
            parsed.setdefault("style_preset", self.config.style_preset)
            parsed["director_source"] = f"openai_compat:{self.config.model}"
            sheet = GlobalControlSheet.model_validate(parsed)
            return enforce_control_sheet_invariants(sheet)
        except (
            OSError,
            urllib.error.URLError,
            KeyError,
            IndexError,
            ValueError,
            TypeError,
        ) as exc:
            if self.config.strict:
                raise RuntimeError(f"Omni 导演请求或解析失败（{endpoint}）：{exc}") from exc
            logger.warning(
                "omni_director_fallback", extra={"endpoint": endpoint, "error": str(exc)}
            )
            return direct_from_mert_ssm(
                structure,
                style_preset=self.config.style_preset,
                difficulty=difficulty,
            )


__all__ = [
    "OmniDirectorConfig",
    "OpenAICompatOmniDirector",
    "analyze_audio_structure",
    "direct_from_mert_ssm",
    "enforce_control_sheet_invariants",
]
