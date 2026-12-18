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
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
)
from beatmorph.core.logging import get_logger
from beatmorph_liner.audio_tokens import mert_novelty_flux
from beatmorph_liner.route_b.omni_client import (
    OmniClientConfig,
    OmniClientError,
    OmniProvider,
    OmniTransport,
    UnifiedOmniClient,
)
from beatmorph_liner.route_b.scene_ir import (
    CLASSIC_MAX_LINES_PER_CUE,
    DEFAULT_EXTENDED_PALETTE,
    EXTENDED_DEFAULT_PULSE_S,
    EXTENDED_MAX_ALPHA,
    EXTENDED_MAX_LINES_PER_CUE,
    EXTENDED_MAX_SINGLE_PULSE_S,
    PERIPHERAL_INNER_X_PX,
    PERIPHERAL_OUTER_X_PX,
    PERIPHERAL_SKY_Y_MAX_PX,
    PERIPHERAL_SKY_Y_MIN_PX,
    ChoreographyDirectorPlan,
    ClassicSceneOp,
    DecorSceneCue,
    ExtendedAccentOp,
    ExtendedPlacementPhase,
    ParametricExprSpec,
    PeripheralZone,
    RagMotifMatch,
    TemporalSymmetryMode,
    VisualChannel,
    WorkStageOverride,
)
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


# ── Route B v3：RAG 增强全模态表演导演、合法扩展窗检测与硬不变量清洗器 ────────────────

#: 扩展轨双时机检测物理阈值（由契约派生，严禁高潮密集区放置扩展轨）
_POST_CLIMAX_ENERGY_DROP_MIN: Final[float] = 0.25
_POST_CLIMAX_MIN_WINDOW_S: Final[float] = 2.0
_POST_CLIMAX_MAX_WINDOW_S: Final[float] = 6.0
_RISING_SLOPE_MIN: Final[float] = 0.04
_SACRED_CENTER_Y_MIN_PX: Final[float] = -0.78 * float(RPE_STAGE_HALF_HEIGHT)
_SACRED_CENTER_Y_MAX_PX: Final[float] = 0.52 * float(RPE_STAGE_HALF_HEIGHT)

#: 克制低饱和命名主题色板（仅用于扩展轨，避开高饱和跑马灯）
NAMED_THEME_PALETTES: Final[dict[str, tuple[tuple[int, int, int], ...]]] = {
    "default": DEFAULT_EXTENDED_PALETTE,
    "cool_cyan": (
        (112, 218, 248),
        (160, 206, 242),
        (196, 236, 245),
        (140, 192, 230),
    ),
    "warm_gold": (
        (242, 198, 126),
        (235, 168, 118),
        (248, 224, 176),
        (218, 176, 128),
    ),
    "crimson": (
        (232, 118, 134),
        (242, 162, 152),
        (198, 112, 146),
        (238, 196, 188),
    ),
    "jade_epic": (
        (124, 212, 202),
        (176, 214, 224),
        (232, 194, 138),
        (198, 228, 214),
    ),
    "soft_violet": (
        (178, 148, 242),
        (138, 186, 245),
        (212, 174, 238),
        (156, 166, 228),
    ),
}

_DISABLE_EXTENDED_KEYWORDS: Final[tuple[str, ...]] = (
    "关闭扩展轨",
    "屏蔽扩展轨",
    "禁用扩展轨",
    "不用扩展轨",
    "去掉扩展轨",
    "纯经典白线",
    "纯经典模式",
    "纯经典",
    "纯白线",
    "disable extended",
    "no extended",
    "classic only",
    "classic-only",
    "without extended",
)

_PALETTE_KEYWORD_MAP: Final[tuple[tuple[tuple[str, ...], str], ...]] = (
    (("冷青", "淡青", "青蓝", "冰蓝", "冰青", "cyan", "ice blue", "cool cyan"), "cool_cyan"),
    (("暖金", "金琥珀", "琥珀", "金色", "暖色", "warm gold", "gold", "amber"), "warm_gold"),
    (("绯红", "赤红", "胭脂", "暗红", "玫瑰红", "crimson", "scarlet", "ruby"), "crimson"),
    (("古风", "青玉", "水墨", "翡翠", "国风", "jade", "ink", "guofeng"), "jade_epic"),
    (("紫罗兰", "霓虹紫", "星云", "淡紫", "violet", "purple", "lavender"), "soft_violet"),
)

_RESTRAINED_KEYWORDS: Final[tuple[str, ...]] = (
    "克制",
    "极简",
    "柔和",
    "留白",
    "简约",
    "restrained",
    "minimal",
    "calm",
    "subtle",
)
_DRAMATIC_KEYWORDS: Final[tuple[str, ...]] = (
    "爆发",
    "史诗",
    "炸场",
    "华丽",
    "强烈",
    "dramatic",
    "epic",
    "intense",
    "explosive",
)


def resolve_palette_from_text(
    text: str,
    *,
    default: tuple[tuple[int, int, int], ...] = DEFAULT_EXTENDED_PALETTE,
) -> tuple[str | None, tuple[tuple[int, int, int], ...]]:
    """从自然语言提示词中匹配主题色板名称与低饱和 RGB 元组。"""
    lowered = text.lower()
    for keywords, name in _PALETTE_KEYWORD_MAP:
        if any(kw in lowered for kw in keywords):
            return name, NAMED_THEME_PALETTES[name]
    return None, default


def _prompt_disables_extended(text: str) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in _DISABLE_EXTENDED_KEYWORDS)


def _section_energy_slice(
    structure: AudioStructure,
    start_s: float,
    end_s: float,
) -> NDArray[np.float64]:
    energy_curve = np.asarray(structure.audio_scalars[:, 0], dtype=np.float64)
    n_steps = int(energy_curve.size)
    if n_steps == 0:
        return np.zeros(0, dtype=np.float64)
    s0 = max(0, min(n_steps - 1, round(float(start_s) * STEP_RATE_HZ)))
    s1 = max(s0 + 1, min(n_steps, round(float(end_s) * STEP_RATE_HZ)))
    return energy_curve[s0:s1]


def _linear_energy_slope(values: NDArray[np.float64]) -> float:
    """计算段落能量随归一化时间 `u ∈ [0, 1]` 的最小二乘线性斜率（正值表示能量爬升）。"""
    n = int(values.size)
    if n < 4:
        return 0.0
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    u_c = u - 0.5
    v_c = values - float(np.mean(values))
    denom = float(np.dot(u_c, u_c))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(u_c, v_c) / denom)


def identify_extended_windows(
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
) -> list[tuple[int, ExtendedPlacementPhase, float, float]]:
    """识别扩展轨唯一合法的两类出场窗口（严禁在 `S1` / `S3` 高潮密集段出现）。

    返回 ``[(section_id, placement_phase, win_start_s, win_end_s), ...]``：
    1. ``POST_CLIMAX_REST``：紧随 ``S1_SymClimax`` 或 ``S3_KineticBurst`` 之后的休息/留白段
       （``S0_NegativeSpace`` / ``S4_FramedCalm``，或段落 MERT 能量骤降 ``>= 0.25``），
       裁剪为 ``2.0~6.0 s`` 极短呼应呼吸窗；
    2. ``RISING_PROGRESSION``：``S5_AnticipationBridge`` 或局部 MERT 能量斜率为正的
       ``S2_LayeredCamera`` / ``S6_DualCameraDrive`` 推进乐句。
    """
    sections = sorted(control_sheet.sections, key=lambda sec: sec.start_s)
    if not sections:
        return []

    sec_means: list[float] = []
    sec_slopes: list[float] = []
    for sec in sections:
        seg = _section_energy_slice(structure, sec.start_s, sec.end_s)
        sec_means.append(float(np.mean(seg)) if seg.size > 0 else 0.5)
        sec_slopes.append(_linear_energy_slope(seg))

    climax_set = {StageArchetype.S1_SYM_CLIMAX, StageArchetype.S3_KINETIC_BURST}
    calm_set = {StageArchetype.S0_NEGATIVE_SPACE, StageArchetype.S4_FRAMED_CALM}
    drive_set = {StageArchetype.S2_LAYERED_CAMERA, StageArchetype.S6_DUAL_CAMERA_DRIVE}

    windows: list[tuple[int, ExtendedPlacementPhase, float, float]] = []
    used_sec_ids: set[int] = set()

    for idx, sec in enumerate(sections):
        if sec.archetype in climax_set:
            continue

        # 1. 高潮后间歇停滞 / 休息段（POST_CLIMAX_REST）
        if idx > 0 and sections[idx - 1].archetype in climax_set:
            energy_drop = sec_means[idx - 1] - sec_means[idx]
            if (
                sec.archetype in calm_set or energy_drop >= _POST_CLIMAX_ENERGY_DROP_MIN
            ) and sec.duration_s >= _POST_CLIMAX_MIN_WINDOW_S:
                win_dur = min(
                    _POST_CLIMAX_MAX_WINDOW_S,
                    max(_POST_CLIMAX_MIN_WINDOW_S, 0.45 * sec.duration_s),
                )
                slack = max(0.0, sec.duration_s - win_dur)
                offset = min(0.5, 0.30 * slack)
                w_start = round(sec.start_s + offset, 3)
                w_end = round(min(sec.end_s, w_start + win_dur), 3)
                if w_end - w_start >= _POST_CLIMAX_MIN_WINDOW_S - 1e-3:
                    windows.append(
                        (sec.section_id, ExtendedPlacementPhase.POST_CLIMAX_REST, w_start, w_end),
                    )
                    used_sec_ids.add(sec.section_id)
                    continue

        # 2. 能量爬升进行段（RISING_PROGRESSION）
        if sec.section_id in used_sec_ids:
            continue
        if sec.archetype is StageArchetype.S5_ANTICIPATION_BRIDGE and sec.duration_s >= 1.2:
            w_end = round(min(sec.end_s, sec.start_s + _POST_CLIMAX_MAX_WINDOW_S), 3)
            windows.append(
                (
                    sec.section_id,
                    ExtendedPlacementPhase.RISING_PROGRESSION,
                    round(sec.start_s, 3),
                    w_end,
                ),
            )
            used_sec_ids.add(sec.section_id)
        elif (
            sec.archetype in drive_set
            and sec_slopes[idx] >= _RISING_SLOPE_MIN
            and sec.duration_s >= _POST_CLIMAX_MIN_WINDOW_S
        ):
            win_dur = min(
                _POST_CLIMAX_MAX_WINDOW_S,
                max(_POST_CLIMAX_MIN_WINDOW_S, 0.45 * sec.duration_s),
            )
            tail_margin = min(0.25, max(0.0, 0.10 * (sec.duration_s - win_dur)))
            w_end = round(sec.end_s - tail_margin, 3)
            w_start = round(max(sec.start_s, w_end - win_dur), 3)
            if w_end - w_start >= _POST_CLIMAX_MIN_WINDOW_S - 1e-3:
                windows.append(
                    (
                        sec.section_id,
                        ExtendedPlacementPhase.RISING_PROGRESSION,
                        w_start,
                        w_end,
                    ),
                )
                used_sec_ids.add(sec.section_id)

    windows.sort(key=lambda item: (item[2], item[0]))
    return windows


def _clamp_rgb(rgb: Sequence[int] | None, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    if rgb is None or len(rgb) != 3:
        return fallback
    return (
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


def _clamp_anchor_to_peripheral(
    anchor_x: float,
    anchor_y: float,
    zone: PeripheralZone,
) -> tuple[float, float]:
    """确保任何显式非零锚点绝不落入中央落键神圣区（`|x| < 0.62*W_half` 且 `y ∈ [-0.78, +0.52]*H_half`）。"""
    half_w = float(RPE_STAGE_HALF_WIDTH)
    half_h = float(RPE_STAGE_HALF_HEIGHT)
    ax = float(np.clip(anchor_x, -half_w, half_w))
    ay = float(np.clip(anchor_y, -half_h, half_h))
    if abs(ax) < 1e-6 and abs(ay) < 1e-6:
        return 0.0, 0.0

    in_sacred_center = (
        abs(ax) < PERIPHERAL_INNER_X_PX and _SACRED_CENTER_Y_MIN_PX <= ay <= _SACRED_CENTER_Y_MAX_PX
    )
    if not in_sacred_center:
        return round(ax, 2), round(ay, 2)

    if zone in {PeripheralZone.LEFT_RIGHT_EDGES, PeripheralZone.OUTER_CORNERS}:
        sign_x = -1.0 if ax < 0.0 else 1.0
        clamped_x = sign_x * min(PERIPHERAL_OUTER_X_PX, max(PERIPHERAL_INNER_X_PX, abs(ax)))
        if zone is PeripheralZone.OUTER_CORNERS:
            sign_y = -1.0 if ay < 0.0 else 1.0
            clamped_y = sign_y * min(PERIPHERAL_SKY_Y_MAX_PX, max(PERIPHERAL_SKY_Y_MIN_PX, abs(ay)))
            return round(clamped_x, 2), round(clamped_y, 2)
        return round(clamped_x, 2), round(ay, 2)

    if zone is PeripheralZone.TOP_SKY_MARGIN:
        clamped_y = float(np.clip(ay, PERIPHERAL_SKY_Y_MIN_PX, PERIPHERAL_SKY_Y_MAX_PX))
        return round(ax, 2), round(clamped_y, 2)

    # TOP_BOTTOM_SHUTTER
    sign_y = -1.0 if ay < 0.0 else 1.0
    clamped_y = sign_y * min(PERIPHERAL_SKY_Y_MAX_PX, max(PERIPHERAL_SKY_Y_MIN_PX, abs(ay)))
    return round(ax, 2), round(clamped_y, 2)


def _is_forbidden_center_extra(extra_params: dict[str, Any]) -> bool:
    """拦截显式声明中央大几何体/居中多边形的违规扩展轨参数。"""
    if extra_params.get("center_blocking") is True:
        return True
    zone_hint = str(extra_params.get("zone", "")).lower().strip()
    if zone_hint in {"center", "middle", "note_zone", "central"}:
        return True
    shape_hint = str(extra_params.get("shape", "")).lower().strip()
    return shape_hint in {"center_hexagon", "concentric_circles", "center_polygon"}


def _is_classic_cue_allowed(
    cue: DecorSceneCue,
    *,
    allowed_rag_ids: set[str] | None,
    allow_parametric_expr: bool,
) -> bool:
    if cue.channel is not VisualChannel.CLASSIC or cue.classic_op is None:
        return False
    if cue.classic_op is ClassicSceneOp.PARAMETRIC_EXPR:
        if not allow_parametric_expr or cue.parametric is None:
            return False
        if cue.parametric.scale_x_expr is not None or cue.parametric.scale_y_expr is not None:
            return False
    if cue.classic_op is ClassicSceneOp.HUMAN_RAG_CLIP:
        if not cue.rag_motif_id:
            return False
        if allowed_rag_ids is not None and cue.rag_motif_id not in allowed_rag_ids:
            return False
    return True


def _sanitize_classic_cue(
    cue: DecorSceneCue,
    control_sheet: GlobalControlSheet,
    *,
    allowed_rag_ids: set[str] | None,
    allow_parametric_expr: bool,
) -> DecorSceneCue | None:
    if not _is_classic_cue_allowed(
        cue,
        allowed_rag_ids=allowed_rag_ids,
        allow_parametric_expr=allow_parametric_expr,
    ):
        return None

    t0 = max(0.0, float(cue.start_s))
    t1 = min(float(control_sheet.duration_s), float(cue.end_s))
    if t1 <= t0 + 0.12:
        return None

    mid_sec = control_sheet.section_at(0.5 * (t0 + t1))
    n_lines = max(1, min(CLASSIC_MAX_LINES_PER_CUE, int(cue.n_lines)))
    parametric = cue.parametric
    if parametric is not None and cue.classic_op is ClassicSceneOp.PARAMETRIC_EXPR:
        parametric = parametric.model_copy(
            update={"n_lines": max(2, min(CLASSIC_MAX_LINES_PER_CUE, int(parametric.n_lines)))},
        )
    else:
        parametric = None

    return DecorSceneCue(
        cue_id=cue.cue_id[:64],
        channel=VisualChannel.CLASSIC,
        start_s=round(t0, 3),
        end_s=round(t1, 3),
        section_id=mid_sec.section_id,
        twin_group_id=mid_sec.twin_group_id,
        classic_op=cue.classic_op,
        extended_op=None,
        n_lines=n_lines,
        intensity=round(float(np.clip(cue.intensity, 0.05, 1.0)), 4),
        alpha_peak=round(float(np.clip(cue.alpha_peak, 20.0, float(RPE_ALPHA_MAX))), 2),
        spin_deg=round(float(np.clip(cue.spin_deg, -720.0, 720.0)), 2),
        stagger_s=round(float(np.clip(cue.stagger_s, 0.0, 0.50)), 4),
        easing_in=max(1, min(29, int(cue.easing_in))),
        easing_out=max(1, min(29, int(cue.easing_out))),
        anchor_x_px=round(
            float(
                np.clip(cue.anchor_x_px, -float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_WIDTH))
            ),
            2,
        ),
        anchor_y_px=round(
            float(
                np.clip(
                    cue.anchor_y_px, -float(RPE_STAGE_HALF_HEIGHT), float(RPE_STAGE_HALF_HEIGHT)
                )
            ),
            2,
        ),
        radius_px=round(float(np.clip(cue.radius_px, 40.0, float(RPE_STAGE_HALF_WIDTH))), 2),
        temporal_symmetry=cue.temporal_symmetry,
        parametric=parametric,
        rag_motif_id=cue.rag_motif_id if cue.classic_op is ClassicSceneOp.HUMAN_RAG_CLIP else None,
        extra_params=dict(cue.extra_params),
    )


def _match_extended_window(
    start_s: float,
    end_s: float,
    requested_phase: ExtendedPlacementPhase | None,
    windows: Sequence[tuple[int, ExtendedPlacementPhase, float, float]],
) -> tuple[int, ExtendedPlacementPhase, float, float] | None:
    best: tuple[float, tuple[int, ExtendedPlacementPhase, float, float]] | None = None
    for win in windows:
        _sec_id, phase, w0, w1 = win
        if requested_phase is not None and phase is not requested_phase:
            continue
        overlap = min(end_s, w1) - max(start_s, w0)
        if overlap > 0.15 and (best is None or overlap > best[0]):
            best = (overlap, win)
    return best[1] if best is not None else None


def _is_extended_cue_allowed(cue: DecorSceneCue, *, allow_parametric_expr: bool) -> bool:
    if cue.channel is not VisualChannel.EXTENDED or cue.extended_op is None:
        return False
    if cue.peripheral_zone is None or not isinstance(cue.peripheral_zone, PeripheralZone):
        return False
    if _is_forbidden_center_extra(cue.extra_params):
        return False
    return not (
        cue.extended_op is ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR
        and (not allow_parametric_expr or cue.parametric is None)
    )


def _sanitize_extended_cue(
    cue: DecorSceneCue,
    control_sheet: GlobalControlSheet,
    valid_windows: Sequence[tuple[int, ExtendedPlacementPhase, float, float]],
    *,
    theme_palette: tuple[tuple[int, int, int], ...],
    color_idx: int,
    allow_parametric_expr: bool,
) -> DecorSceneCue | None:
    if not _is_extended_cue_allowed(cue, allow_parametric_expr=allow_parametric_expr):
        return None
    assert cue.peripheral_zone is not None

    matched = _match_extended_window(
        float(cue.start_s),
        float(cue.end_s),
        cue.placement_phase if isinstance(cue.placement_phase, ExtendedPlacementPhase) else None,
        valid_windows,
    )
    if matched is None:
        return None
    sec_id, phase, w0, w1 = matched
    t0, t1 = max(w0, float(cue.start_s)), min(w1, float(cue.end_s))
    if t1 <= t0 + 0.15:
        t0, t1 = w0, w1
    sec = control_sheet.section_at(0.5 * (t0 + t1))
    if t1 <= t0 + 0.15 or sec.archetype in {
        StageArchetype.S1_SYM_CLIMAX,
        StageArchetype.S3_KINETIC_BURST,
    }:
        return None

    ax, ay = _clamp_anchor_to_peripheral(cue.anchor_x_px, cue.anchor_y_px, cue.peripheral_zone)
    sym = (
        cue.temporal_symmetry
        if isinstance(cue.temporal_symmetry, TemporalSymmetryMode)
        else TemporalSymmetryMode.MIRROR_LR
    )
    palette = theme_palette if theme_palette else DEFAULT_EXTENDED_PALETTE
    c_start = _clamp_rgb(cue.color_rgb, palette[color_idx % len(palette)])
    c_end = _clamp_rgb(cue.color_end_rgb, palette[(color_idx + 1) % len(palette)])

    pulse_s = float(np.clip(cue.single_pulse_dur_s, 0.12, EXTENDED_MAX_SINGLE_PULSE_S))
    delay_s = float(np.clip(cue.antiphonal_delay_s, 0.10, 4.0))
    n_lines = max(1, min(EXTENDED_MAX_LINES_PER_CUE, int(cue.n_lines)))
    alpha_peak = float(np.clip(cue.alpha_peak, 20.0, EXTENDED_MAX_ALPHA))
    scale_x = float(np.clip(cue.scale_x, 0.005, 1.0)) if cue.scale_x is not None else None
    scale_y = float(np.clip(cue.scale_y, 0.15, 24.0)) if cue.scale_y is not None else None

    return DecorSceneCue(
        cue_id=cue.cue_id[:64],
        channel=VisualChannel.EXTENDED,
        start_s=round(t0, 3),
        end_s=round(t1, 3),
        section_id=sec_id,
        twin_group_id=sec.twin_group_id,
        classic_op=None,
        extended_op=cue.extended_op,
        n_lines=n_lines,
        intensity=round(float(np.clip(cue.intensity, 0.05, 1.0)), 4),
        alpha_peak=round(alpha_peak, 2),
        spin_deg=round(float(np.clip(cue.spin_deg, -720.0, 720.0)), 2),
        stagger_s=round(float(np.clip(cue.stagger_s, 0.0, 0.50)), 4),
        easing_in=max(1, min(29, int(cue.easing_in))),
        easing_out=max(1, min(29, int(cue.easing_out))),
        anchor_x_px=ax,
        anchor_y_px=ay,
        radius_px=round(float(np.clip(cue.radius_px, 40.0, float(RPE_STAGE_HALF_WIDTH))), 2),
        placement_phase=phase,
        peripheral_zone=cue.peripheral_zone,
        temporal_symmetry=sym,
        single_pulse_dur_s=round(pulse_s, 3),
        antiphonal_delay_s=round(delay_s, 3),
        scale_x=scale_x,
        scale_y=scale_y,
        color_rgb=c_start,
        color_end_rgb=c_end,
        parametric=(
            cue.parametric
            if cue.extended_op is ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR
            else None
        ),
        rag_motif_id=None,
        extra_params=dict(cue.extra_params),
    )


def sanitize_director_plan(
    plan: ChoreographyDirectorPlan,
    structure: AudioStructure,
    *,
    allowed_rag_ids: Collection[str] | None = None,
    allow_parametric_expr: bool = True,
) -> ChoreographyDirectorPlan:
    """确定性硬不变量清洗器：严格守护经典/扩展隔离、三大扩展美学铁律与 RAG 引用合法性。"""
    sheet = enforce_control_sheet_invariants(plan.control_sheet)
    valid_windows = identify_extended_windows(sheet, structure)
    allowed_set = set(allowed_rag_ids) if allowed_rag_ids is not None else None
    n_secs = len(sheet.sections)

    clean_overrides: dict[int, WorkStageOverride] = {
        int(sec_id): mode
        for sec_id, mode in plan.work_mode_overrides.items()
        if 0 <= int(sec_id) < n_secs and mode is not WorkStageOverride.AUTO
    }

    clean_palette = tuple(
        _clamp_rgb(rgb, DEFAULT_EXTENDED_PALETTE[idx % len(DEFAULT_EXTENDED_PALETTE)])
        for idx, rgb in enumerate(plan.theme_palette or DEFAULT_EXTENDED_PALETTE)
    )

    clean_classic: list[DecorSceneCue] = []
    seen_ids: set[str] = set()
    for cue in plan.classic_cues:
        fixed = _sanitize_classic_cue(
            cue,
            sheet,
            allowed_rag_ids=allowed_set,
            allow_parametric_expr=allow_parametric_expr,
        )
        if fixed is not None and fixed.cue_id not in seen_ids:
            seen_ids.add(fixed.cue_id)
            clean_classic.append(fixed)

    clean_extended: list[DecorSceneCue] = []
    if plan.enable_extended:
        for idx, cue in enumerate(plan.extended_cues):
            fixed = _sanitize_extended_cue(
                cue,
                sheet,
                valid_windows,
                theme_palette=clean_palette,
                color_idx=idx,
                allow_parametric_expr=allow_parametric_expr,
            )
            if fixed is not None and fixed.cue_id not in seen_ids:
                seen_ids.add(fixed.cue_id)
                clean_extended.append(fixed)

    citations: list[str] = []
    for cue in clean_classic:
        if cue.rag_motif_id and cue.rag_motif_id not in citations:
            citations.append(cue.rag_motif_id)
    for mid in plan.rag_citations:
        if (allowed_set is None or mid in allowed_set) and mid not in citations:
            citations.append(mid)

    return ChoreographyDirectorPlan(
        schema_version=plan.schema_version,
        control_sheet=sheet,
        enable_extended=bool(plan.enable_extended),
        artistic_concept=str(plan.artistic_concept)[:600],
        user_prompt=str(plan.user_prompt)[:1200],
        director_backend=str(plan.director_backend)[:96],
        theme_palette=clean_palette,
        work_mode_overrides=clean_overrides,
        classic_cues=clean_classic,
        extended_cues=clean_extended,
        rag_citations=citations,
    )


def _pick_rag_match_for_section(
    sec: DirectorSection,
    rag_matches: Sequence[RagMotifMatch],
    used_ids: set[str],
) -> RagMotifMatch | None:
    """为指定乐段匹配最佳真实人类 RAG 片段（优先精准 section 命中，其次同原型匹配）。"""
    exact = [
        m
        for m in rag_matches
        if m.target_section_id == sec.section_id and m.motif.motif_id not in used_ids
    ]
    if exact:
        return max(exact, key=lambda m: m.score)

    by_arch = [
        m
        for m in rag_matches
        if m.motif.archetype_hint is sec.archetype and m.motif.motif_id not in used_ids
    ]
    if by_arch:
        return max(by_arch, key=lambda m: m.score)

    if sec.archetype in {
        StageArchetype.S1_SYM_CLIMAX,
        StageArchetype.S2_LAYERED_CAMERA,
        StageArchetype.S6_DUAL_CAMERA_DRIVE,
    }:
        fallback = [m for m in rag_matches if m.motif.motif_id not in used_ids]
        if fallback:
            return max(fallback, key=lambda m: m.score)
    return None


def _select_classic_op_for_section(
    sec: DirectorSection,
    *,
    next_sec: DirectorSection | None,
    toggle: int,
    is_restrained: bool,
    is_dramatic: bool,
) -> tuple[ClassicSceneOp, WorkStageOverride | None]:
    """根据乐段原型与艺术提示决定经典轨核心建筑算子及可选工作线构型覆写。"""
    arch = sec.archetype
    result: tuple[ClassicSceneOp, WorkStageOverride | None]
    if arch is StageArchetype.S0_NEGATIVE_SPACE:
        result = (ClassicSceneOp.PERSPECTIVE_FRAME, WorkStageOverride.SINGLE_W1)
    elif arch is StageArchetype.S4_FRAMED_CALM:
        op = (
            ClassicSceneOp.PERSPECTIVE_FRAME
            if (is_restrained or toggle % 2 == 0)
            else ClassicSceneOp.AFTERIMAGE_TRAIL
        )
        result = (op, None)
    elif arch is StageArchetype.S5_ANTICIPATION_BRIDGE:
        leads_climax = next_sec is not None and next_sec.archetype in {
            StageArchetype.S1_SYM_CLIMAX,
            StageArchetype.S3_KINETIC_BURST,
        }
        result = (
            (ClassicSceneOp.BLACKOUT_SHUTTER, WorkStageOverride.CRADLE_V)
            if leads_climax
            else (ClassicSceneOp.KINETIC_SWEEP, None)
        )
    elif arch is StageArchetype.S1_SYM_CLIMAX:
        result = (ClassicSceneOp.DOMINO_CASCADE, WorkStageOverride.TOP_BOTTOM)
    elif arch is StageArchetype.S3_KINETIC_BURST:
        result = (ClassicSceneOp.KINETIC_SWEEP, WorkStageOverride.ORTHOGONAL_L)
    elif arch is StageArchetype.S6_DUAL_CAMERA_DRIVE:
        op = (
            ClassicSceneOp.DOMINO_CASCADE
            if (is_dramatic or toggle % 2 == 0)
            else ClassicSceneOp.PIVOT_RIBBON
        )
        mode = WorkStageOverride.CRADLE_V if toggle % 2 == 0 else WorkStageOverride.SIDEWALL_DUAL
        result = (op, mode)
    elif arch is StageArchetype.S7_ANGLED_DIALOGUE:
        op = ClassicSceneOp.AFTERIMAGE_TRAIL if toggle % 2 == 0 else ClassicSceneOp.KINETIC_SWEEP
        result = (op, WorkStageOverride.SOLO_HANDOFF)
    else:
        op = (
            ClassicSceneOp.PIVOT_RIBBON
            if (is_dramatic or toggle % 2 == 0)
            else ClassicSceneOp.AFTERIMAGE_TRAIL
        )
        result = (op, None)
    return result


def _make_offline_classic_cue(
    sec: DirectorSection,
    *,
    chosen_op: ClassicSceneOp,
    chosen_rag: RagMotifMatch | None,
    is_restrained: bool,
    is_dramatic: bool,
) -> list[DecorSceneCue]:
    intensity_scale = 0.80 if is_restrained else (1.10 if is_dramatic else 1.0)
    base_intensity = float(np.clip(max(0.25, sec.accent_density) * intensity_scale, 0.20, 0.96))
    n_lines = (
        min(CLASSIC_MAX_LINES_PER_CUE, int(chosen_rag.motif.n_lines))
        if chosen_rag is not None
        else (
            8
            if chosen_op is ClassicSceneOp.DOMINO_CASCADE
            else (6 if chosen_op is ClassicSceneOp.PIVOT_RIBBON else 4)
        )
    )
    alpha_peak = (
        min(float(RPE_ALPHA_MAX), float(chosen_rag.motif.peak_alpha))
        if chosen_rag is not None
        else (
            120.0
            if sec.archetype is StageArchetype.S0_NEGATIVE_SPACE
            else (190.0 if sec.archetype is StageArchetype.S1_SYM_CLIMAX else 155.0)
        )
    )
    spin_deg = (
        float(np.clip(chosen_rag.motif.max_spin_deg, -360.0, 360.0))
        if chosen_rag is not None
        else (
            90.0
            if chosen_op is ClassicSceneOp.PIVOT_RIBBON
            else (45.0 if chosen_op is ClassicSceneOp.DOMINO_CASCADE else 0.0)
        )
    )
    cues = [
        DecorSceneCue(
            cue_id=f"cls_s{sec.section_id:02d}_{chosen_op.value.lower()}",
            channel=VisualChannel.CLASSIC,
            start_s=round(sec.start_s, 3),
            end_s=round(sec.end_s, 3),
            section_id=sec.section_id,
            twin_group_id=sec.twin_group_id,
            classic_op=chosen_op,
            n_lines=n_lines,
            intensity=round(base_intensity, 4),
            alpha_peak=round(alpha_peak, 2),
            spin_deg=round(spin_deg, 2),
            stagger_s=0.08 if chosen_op is ClassicSceneOp.DOMINO_CASCADE else 0.05,
            rag_motif_id=chosen_rag.motif.motif_id if chosen_rag is not None else None,
        ),
    ]
    if (
        sec.archetype is StageArchetype.S1_SYM_CLIMAX
        and chosen_op is ClassicSceneOp.HUMAN_RAG_CLIP
        and sec.duration_s >= 4.0
    ):
        cues.append(
            DecorSceneCue(
                cue_id=f"cls_s{sec.section_id:02d}_climax_cascade",
                channel=VisualChannel.CLASSIC,
                start_s=round(sec.start_s + 0.5, 3),
                end_s=round(sec.end_s - 0.25, 3),
                section_id=sec.section_id,
                twin_group_id=sec.twin_group_id,
                classic_op=ClassicSceneOp.DOMINO_CASCADE,
                n_lines=6,
                intensity=round(min(0.95, base_intensity), 4),
                alpha_peak=175.0,
                spin_deg=30.0,
                stagger_s=0.07,
            ),
        )
    return cues


def _build_offline_classic_layer(
    sections: Sequence[DirectorSection],
    *,
    rag_matches: Sequence[RagMotifMatch],
    is_restrained: bool,
    is_dramatic: bool,
) -> tuple[list[DecorSceneCue], dict[int, WorkStageOverride], list[str]]:
    work_overrides: dict[int, WorkStageOverride] = {}
    classic_cues: list[DecorSceneCue] = []
    rag_citations: list[str] = []
    twin_choice: dict[
        int, tuple[ClassicSceneOp, WorkStageOverride | None, RagMotifMatch | None]
    ] = {}
    used_rag_ids: set[str] = set()
    toggle = 0

    for idx, sec in enumerate(sections):
        next_sec = sections[idx + 1] if idx + 1 < len(sections) else None
        gid = sec.twin_group_id
        if gid >= 0 and gid in twin_choice:
            chosen_op, chosen_mode, chosen_rag = twin_choice[gid]
        else:
            chosen_rag = _pick_rag_match_for_section(sec, rag_matches, used_rag_ids)
            fallback_op, chosen_mode = _select_classic_op_for_section(
                sec,
                next_sec=next_sec,
                toggle=toggle,
                is_restrained=is_restrained,
                is_dramatic=is_dramatic,
            )
            if chosen_rag is not None:
                used_rag_ids.add(chosen_rag.motif.motif_id)
                chosen_op = ClassicSceneOp.HUMAN_RAG_CLIP
            else:
                chosen_op = fallback_op
            if gid >= 0:
                twin_choice[gid] = (chosen_op, chosen_mode, chosen_rag)
            toggle += 1

        if chosen_mode is not None and chosen_mode is not WorkStageOverride.AUTO:
            work_overrides[sec.section_id] = chosen_mode

        if (
            sec.archetype is StageArchetype.S0_NEGATIVE_SPACE
            and is_restrained
            and chosen_rag is None
            and idx == 0
        ):
            continue

        classic_cues.extend(
            _make_offline_classic_cue(
                sec,
                chosen_op=chosen_op,
                chosen_rag=chosen_rag,
                is_restrained=is_restrained,
                is_dramatic=is_dramatic,
            ),
        )
        if chosen_rag is not None and chosen_rag.motif.motif_id not in rag_citations:
            rag_citations.append(chosen_rag.motif.motif_id)
    return classic_cues, work_overrides, rag_citations


def _build_offline_extended_layer(
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    *,
    palette: tuple[tuple[int, int, int], ...],
    is_restrained: bool,
) -> list[DecorSceneCue]:
    ext_windows = identify_extended_windows(control_sheet, structure)
    rest_templates = (
        (
            ExtendedAccentOp.PERIPHERAL_BEAM_PAIR,
            PeripheralZone.LEFT_RIGHT_EDGES,
            TemporalSymmetryMode.MIRROR_LR,
            0.55,
            0.65,
        ),
        (
            ExtendedAccentOp.CINEMA_SHUTTER_BREATH,
            PeripheralZone.TOP_BOTTOM_SHUTTER,
            TemporalSymmetryMode.MIRROR_UD,
            0.72,
            0.55,
        ),
    )
    rise_templates = (
        (
            ExtendedAccentOp.EDGE_SPECTRUM_TICKS,
            PeripheralZone.TOP_SKY_MARGIN,
            TemporalSymmetryMode.CALL_RESPONSE,
            0.38,
            0.45,
        ),
        (
            ExtendedAccentOp.CORNER_BRACKET_PULSE,
            PeripheralZone.OUTER_CORNERS,
            TemporalSymmetryMode.EXPAND_CONTRACT,
            0.42,
            0.50,
        ),
    )
    extended_cues: list[DecorSceneCue] = []
    rest_count = 0
    rise_count = 0
    for idx, (sec_id, phase, w0, w1) in enumerate(ext_windows):
        if phase is ExtendedPlacementPhase.POST_CLIMAX_REST:
            ext_op, zone, sym, pulse_s, delay_s = rest_templates[rest_count % len(rest_templates)]
            rest_count += 1
        else:
            ext_op, zone, sym, pulse_s, delay_s = rise_templates[rise_count % len(rise_templates)]
            rise_count += 1

        sec = control_sheet.section_at(0.5 * (w0 + w1))
        extended_cues.append(
            DecorSceneCue(
                cue_id=f"ext_s{sec_id:02d}_{ext_op.value.lower()}",
                channel=VisualChannel.EXTENDED,
                start_s=w0,
                end_s=w1,
                section_id=sec_id,
                twin_group_id=sec.twin_group_id,
                extended_op=ext_op,
                n_lines=4,
                intensity=0.62 if is_restrained else 0.74,
                alpha_peak=round(min(EXTENDED_MAX_ALPHA, 165.0), 2),
                placement_phase=phase,
                peripheral_zone=zone,
                temporal_symmetry=sym,
                single_pulse_dur_s=pulse_s,
                antiphonal_delay_s=delay_s,
                scale_x=0.06,
                scale_y=2.4,
                color_rgb=palette[idx % len(palette)],
                color_end_rgb=palette[(idx + 1) % len(palette)],
            ),
        )
    return extended_cues


def _build_offline_director_plan(
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    *,
    user_prompt: str,
    rag_matches: Sequence[RagMotifMatch],
    enable_extended: bool,
) -> ChoreographyDirectorPlan:
    """零 API Key 确定性 MERT + RAG 导演：输出孪生一致的经典轨 + 合法余光扩展轨方案。"""
    lowered_prompt = user_prompt.lower()
    is_restrained = any(kw in lowered_prompt for kw in _RESTRAINED_KEYWORDS)
    is_dramatic = any(kw in lowered_prompt for kw in _DRAMATIC_KEYWORDS)
    palette_name, palette = resolve_palette_from_text(user_prompt)

    classic_cues, work_overrides, rag_citations = _build_offline_classic_layer(
        control_sheet.sections,
        rag_matches=rag_matches,
        is_restrained=is_restrained,
        is_dramatic=is_dramatic,
    )
    extended_cues = (
        _build_offline_extended_layer(
            control_sheet,
            structure,
            palette=palette,
            is_restrained=is_restrained,
        )
        if enable_extended
        else []
    )

    concept_parts = [
        f"Offline MERT+RAG choreography ({control_sheet.style_preset})",
        f"palette={palette_name or 'default'}",
        f"extended={'on' if enable_extended else 'off'}",
    ]
    if rag_citations:
        concept_parts.append(f"rag_motifs={len(rag_citations)}")

    raw_plan = ChoreographyDirectorPlan(
        control_sheet=control_sheet,
        enable_extended=enable_extended,
        artistic_concept="; ".join(concept_parts),
        user_prompt=user_prompt,
        director_backend="offline_mert_rag",
        theme_palette=palette,
        work_mode_overrides=work_overrides,
        classic_cues=classic_cues,
        extended_cues=extended_cues,
        rag_citations=rag_citations,
    )
    allowed_ids = {m.motif.motif_id for m in rag_matches} if rag_matches else None
    return sanitize_director_plan(
        raw_plan,
        structure,
        allowed_rag_ids=allowed_ids,
        allow_parametric_expr=False,
    )


def build_director_v3_prompt(
    control_sheet: GlobalControlSheet,
    extended_windows: Sequence[tuple[int, ExtendedPlacementPhase, float, float]],
    *,
    rag_matches: Sequence[RagMotifMatch] = (),
    user_prompt: str = "",
    enable_extended: bool = True,
    allow_parametric_expr: bool = True,
) -> tuple[str, str]:
    """构造紧凑高信噪比的 Route B v3 全模态导演 System/User Prompt。"""
    classic_ops = [
        op.value
        for op in ClassicSceneOp
        if allow_parametric_expr or op is not ClassicSceneOp.PARAMETRIC_EXPR
    ]
    extended_ops = [
        op.value
        for op in ExtendedAccentOp
        if allow_parametric_expr or op is not ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR
    ]

    tier_note = (
        "FRONTIER TIER: You may optionally invent novel geometric formations using "
        "PARAMETRIC_EXPR (classic) or PERIPHERAL_PARAMETRIC_EXPR (extended) with pure math "
        "expressions over variables (k, N, idx_norm, u, beat, energy, pi) and functions "
        "(sin, cos, tan, abs, min, max, pow, sqrt, exp, clamp, lerp, smoothstep, sign)."
        if allow_parametric_expr
        else "COMPACT TIER: Use ONLY Tier-1 architectural ops and HUMAN_RAG_CLIP. "
        "Do NOT emit PARAMETRIC_EXPR or PERIPHERAL_PARAMETRIC_EXPR."
    )

    system_prompt = (
        "You are a master Phigros stage choreographer for Route B v3. "
        "Return ONLY a single valid JSON object (no markdown fences, no commentary).\n"
        "HARD AESTHETIC & ARCHITECTURAL LAWS:\n"
        "1. CLASSIC channel uses pure line.png ONLY (no scale_x, scale_y, color_rgb) and MUST "
        "deliver a complete standalone performance. Allowed classic_op: "
        f"{', '.join(classic_ops)}.\n"
        "2. EXTENDED channel is an optional peripheral glow/antiphonal accent that MUST follow "
        "ALL THREE laws:\n"
        "   (a) Placement ONLY inside the listed POST_CLIMAX_REST or RISING_PROGRESSION windows "
        "(NEVER during S1_SymClimax or S3_KineticBurst);\n"
        "   (b) Temporal symmetry (MIRROR_LR / MIRROR_UD / ROT_CW_CCW / EXPAND_CONTRACT / "
        "CALL_RESPONSE) with antiphonal_delay_s in [0.1, 4.0];\n"
        f"   (c) Short single_pulse_dur_s <= {EXTENDED_MAX_SINGLE_PULSE_S}s and peripheral_zone "
        "in LEFT_RIGHT_EDGES / TOP_SKY_MARGIN / OUTER_CORNERS / TOP_BOTTOM_SHUTTER (NEVER block "
        "the center note zone!). Allowed extended_op: "
        f"{', '.join(extended_ops)}.\n"
        "3. Twin sections sharing the same twin_group_id >= 0 should receive matching motifs.\n"
        f"4. {tier_note}\n"
        "JSON OUTPUT SCHEMA:\n"
        "{\n"
        '  "artistic_concept": "short visual vision",\n'
        '  "enable_extended": true|false,\n'
        '  "theme_palette": [[r,g,b], ...],\n'
        '  "work_mode_overrides": {"<section_id>": "SINGLE_W1|TOP_BOTTOM|CRADLE_V|'
        'ORTHOGONAL_L|SIDEWALL_DUAL|SOLO_HANDOFF"},\n'
        '  "classic_cues": [{"cue_id": "...", "channel": "classic", "start_s": 0.0, '
        '"end_s": 10.0, "classic_op": "...", "n_lines": 6, "intensity": 0.75, '
        '"alpha_peak": 165.0, "spin_deg": 45.0, "rag_motif_id": null, "parametric": null}],\n'
        '  "extended_cues": [{"cue_id": "...", "channel": "extended", "start_s": 0.0, '
        '"end_s": 4.0, "extended_op": "...", "placement_phase": "POST_CLIMAX_REST|'
        'RISING_PROGRESSION", "peripheral_zone": "LEFT_RIGHT_EDGES|TOP_SKY_MARGIN|'
        'OUTER_CORNERS|TOP_BOTTOM_SHUTTER", "temporal_symmetry": "MIRROR_LR", '
        '"single_pulse_dur_s": 0.5, "antiphonal_delay_s": 0.6, "n_lines": 4, '
        '"color_rgb": [128,212,245], "color_end_rgb": [176,196,238]}]\n'
        "}"
    )

    sec_rows = [
        f"  - sec {s.section_id}: [{s.start_s:.2f}s, {s.end_s:.2f}s], "
        f"archetype={s.archetype.value}, cam={s.camera_energy:.2f}, "
        f"accent={s.accent_density:.2f}, twin_group={s.twin_group_id}"
        for s in control_sheet.sections
    ]
    win_rows = (
        [
            f"  - sec {sec_id}: phase={phase.value}, window=[{w0:.2f}s, {w1:.2f}s]"
            for sec_id, phase, w0, w1 in extended_windows
        ]
        if enable_extended and extended_windows
        else ["  - (NONE — emit empty extended_cues: [])"]
    )
    rag_rows = (
        [
            f"  - motif_id={m.motif.motif_id} | source={m.motif.source_name} | "
            f"beats={m.motif.duration_beats:.1f} | lines={m.motif.n_lines} | "
            f"tags={list(m.motif.tags)} | caption={m.motif.semantic_caption}"
            for m in rag_matches
        ]
        if rag_matches
        else ["  - (no RAG motif cards supplied)"]
    )

    user_msg = (
        f"Song duration: {control_sheet.duration_s:.2f}s | style_preset: "
        f"{control_sheet.style_preset} | enable_extended: {str(enable_extended).lower()}\n"
        f"User artistic direction: {user_prompt or '(none — design a tasteful Phigros stage)'}\n\n"
        "Timestamped musical sections:\n"
        + "\n".join(sec_rows)
        + "\n\nLegal EXTENDED candidate windows (ONLY allowed regions for extended_cues):\n"
        + "\n".join(win_rows)
        + "\n\nRAG Top-K Real Human Motif Cards (valid rag_motif_id values for HUMAN_RAG_CLIP):\n"
        + "\n".join(rag_rows)
    )
    return system_prompt, user_msg


def _build_common_cue_fields(
    raw: dict[str, Any],
    *,
    expected_channel: VisualChannel,
    idx: int,
    start_s: float,
    end_s: float,
) -> dict[str, Any]:
    sym_raw = raw.get("temporal_symmetry", TemporalSymmetryMode.MIRROR_LR.value)
    try:
        sym = TemporalSymmetryMode(str(sym_raw))
    except ValueError:
        sym = TemporalSymmetryMode.MIRROR_LR
    line_cap = (
        CLASSIC_MAX_LINES_PER_CUE
        if expected_channel is VisualChannel.CLASSIC
        else EXTENDED_MAX_LINES_PER_CUE
    )
    return {
        "cue_id": str(raw.get("cue_id") or f"{expected_channel.value}_{idx:02d}")[:64],
        "channel": expected_channel,
        "start_s": round(start_s, 3),
        "end_s": round(end_s, 3),
        "n_lines": max(1, min(line_cap, int(raw.get("n_lines", 4)))),
        "intensity": float(np.clip(float(raw.get("intensity", 0.70)), 0.05, 1.0)),
        "alpha_peak": float(
            np.clip(float(raw.get("alpha_peak", 155.0)), 20.0, float(RPE_ALPHA_MAX)),
        ),
        "spin_deg": float(np.clip(float(raw.get("spin_deg", 0.0)), -720.0, 720.0)),
        "stagger_s": float(np.clip(float(raw.get("stagger_s", 0.06)), 0.0, 0.50)),
        "easing_in": max(1, min(29, int(raw.get("easing_in", 18)))),
        "easing_out": max(1, min(29, int(raw.get("easing_out", 9)))),
        "anchor_x_px": float(
            np.clip(
                float(raw.get("anchor_x_px", 0.0)),
                -float(RPE_STAGE_HALF_WIDTH),
                float(RPE_STAGE_HALF_WIDTH),
            ),
        ),
        "anchor_y_px": float(
            np.clip(
                float(raw.get("anchor_y_px", 0.0)),
                -float(RPE_STAGE_HALF_HEIGHT),
                float(RPE_STAGE_HALF_HEIGHT),
            ),
        ),
        "radius_px": float(
            np.clip(float(raw.get("radius_px", 220.0)), 40.0, float(RPE_STAGE_HALF_WIDTH)),
        ),
        "temporal_symmetry": sym,
        "extra_params": dict(raw.get("extra_params", {}))
        if isinstance(raw.get("extra_params"), dict)
        else {},
    }


def _parse_raw_extended_cue(
    raw: dict[str, Any],
    common: dict[str, Any],
    *,
    idx: int,
    parametric: ParametricExprSpec | None,
    fallback_palette: tuple[tuple[int, int, int], ...],
) -> DecorSceneCue | None:
    ext_op_val = raw.get("extended_op")
    phase_val = raw.get("placement_phase")
    zone_val = raw.get("peripheral_zone")
    if not ext_op_val or not phase_val or not zone_val:
        return None
    ext_op = ExtendedAccentOp(str(ext_op_val))
    pulse_s = float(
        np.clip(
            float(raw.get("single_pulse_dur_s", EXTENDED_DEFAULT_PULSE_S)),
            0.12,
            EXTENDED_MAX_SINGLE_PULSE_S,
        ),
    )
    delay_s = float(np.clip(float(raw.get("antiphonal_delay_s", 0.50)), 0.10, 4.0))
    scale_x = (
        float(np.clip(float(raw["scale_x"]), 0.005, 1.0))
        if raw.get("scale_x") is not None
        else None
    )
    scale_y = (
        float(np.clip(float(raw["scale_y"]), 0.15, 24.0))
        if raw.get("scale_y") is not None
        else None
    )
    return DecorSceneCue(
        **common,
        extended_op=ext_op,
        placement_phase=ExtendedPlacementPhase(str(phase_val)),
        peripheral_zone=PeripheralZone(str(zone_val)),
        single_pulse_dur_s=round(pulse_s, 3),
        antiphonal_delay_s=round(delay_s, 3),
        scale_x=scale_x,
        scale_y=scale_y,
        color_rgb=_clamp_rgb(raw.get("color_rgb"), fallback_palette[idx % len(fallback_palette)]),
        color_end_rgb=_clamp_rgb(
            raw.get("color_end_rgb"),
            fallback_palette[(idx + 1) % len(fallback_palette)],
        ),
        parametric=parametric if ext_op is ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR else None,
    )


def _parse_raw_cue_dict(
    raw: dict[str, Any],
    *,
    expected_channel: VisualChannel,
    idx: int,
    fallback_palette: tuple[tuple[int, int, int], ...],
) -> DecorSceneCue | None:
    """容错解析 LLM 输出的单条 cue 字典，截断越界数值避免单字段越界导致整张方案作废。"""
    if not isinstance(raw, dict):
        return None
    try:
        start_s = max(0.0, float(raw["start_s"]))
        end_s = float(raw["end_s"])
        if end_s <= start_s + 0.10:
            return None
        parametric_raw = raw.get("parametric")
        parametric = (
            ParametricExprSpec.model_validate(parametric_raw)
            if isinstance(parametric_raw, dict)
            else None
        )
        common = _build_common_cue_fields(
            raw,
            expected_channel=expected_channel,
            idx=idx,
            start_s=start_s,
            end_s=end_s,
        )
        if expected_channel is VisualChannel.CLASSIC:
            op_val = raw.get("classic_op")
            if not op_val:
                return None
            classic_op = ClassicSceneOp(str(op_val))
            return DecorSceneCue(
                **common,
                classic_op=classic_op,
                parametric=parametric if classic_op is ClassicSceneOp.PARAMETRIC_EXPR else None,
                rag_motif_id=str(raw["rag_motif_id"])
                if raw.get("rag_motif_id") and classic_op is ClassicSceneOp.HUMAN_RAG_CLIP
                else None,
            )
        return _parse_raw_extended_cue(
            raw,
            common,
            idx=idx,
            parametric=parametric,
            fallback_palette=fallback_palette,
        )
    except (KeyError, TypeError, ValueError):
        return None


def _parse_llm_palette(
    palette_raw: object,
    fallback: tuple[tuple[int, int, int], ...],
) -> tuple[tuple[int, int, int], ...]:
    if not isinstance(palette_raw, list) or not palette_raw:
        return fallback
    return tuple(
        _clamp_rgb(
            item if isinstance(item, (list, tuple)) else None,
            fallback[idx % len(fallback)],
        )
        for idx, item in enumerate(palette_raw[:6])
    )


def _parse_llm_work_overrides(
    raw_overrides: object,
    base_overrides: dict[int, WorkStageOverride],
) -> dict[int, WorkStageOverride]:
    overrides = dict(base_overrides)
    if not isinstance(raw_overrides, dict):
        return overrides
    for key, val in raw_overrides.items():
        try:
            sec_id = int(key)
            mode = WorkStageOverride(str(val))
            if mode is WorkStageOverride.AUTO:
                overrides.pop(sec_id, None)
            else:
                overrides[sec_id] = mode
        except (TypeError, ValueError):
            continue
    return overrides


def _parse_llm_cue_list(
    raw_list: object,
    *,
    channel: VisualChannel,
    palette: tuple[tuple[int, int, int], ...],
) -> list[DecorSceneCue]:
    if not isinstance(raw_list, list):
        return []
    out: list[DecorSceneCue] = []
    for idx, item in enumerate(raw_list):
        parsed = _parse_raw_cue_dict(
            item,
            expected_channel=channel,
            idx=idx,
            fallback_palette=palette,
        )
        if parsed is not None:
            out.append(parsed)
    return out


def _merge_llm_director_json(
    data: dict[str, Any],
    base_plan: ChoreographyDirectorPlan,
    *,
    backend_name: str,
    user_prompt: str,
    enable_extended: bool,
) -> ChoreographyDirectorPlan:
    """将 Omni 返回的结构化导演 JSON 合并到基线控制剧本上（尚未过最终硬清洗）。"""
    palette = _parse_llm_palette(data.get("theme_palette"), base_plan.theme_palette)
    llm_enable_ext = data.get("enable_extended")
    resolved_ext = enable_extended and (
        bool(llm_enable_ext) if isinstance(llm_enable_ext, bool) else True
    )
    overrides = _parse_llm_work_overrides(
        data.get("work_mode_overrides"),
        base_plan.work_mode_overrides,
    )
    classic_cues = _parse_llm_cue_list(
        data.get("classic_cues"),
        channel=VisualChannel.CLASSIC,
        palette=palette,
    ) or list(base_plan.classic_cues)
    extended_cues = (
        _parse_llm_cue_list(
            data.get("extended_cues"),
            channel=VisualChannel.EXTENDED,
            palette=palette,
        )
        if resolved_ext
        else []
    )
    raw_citations = data.get("rag_citations")
    llm_citations = (
        [str(x) for x in raw_citations if isinstance(x, str)]
        if isinstance(raw_citations, list)
        else []
    )
    concept = str(data.get("artistic_concept") or base_plan.artistic_concept)[:600]
    return ChoreographyDirectorPlan(
        control_sheet=base_plan.control_sheet,
        enable_extended=resolved_ext,
        artistic_concept=concept,
        user_prompt=user_prompt,
        director_backend=backend_name,
        theme_palette=palette,
        work_mode_overrides=overrides,
        classic_cues=classic_cues,
        extended_cues=extended_cues,
        rag_citations=llm_citations,
    )


def build_compact_director_v3_prompt(
    control_sheet: GlobalControlSheet,
    extended_windows: Sequence[tuple[int, ExtendedPlacementPhase, float, float]],
    *,
    rag_matches: Sequence[RagMotifMatch] = (),
    user_prompt: str = "",
    enable_extended: bool = True,
) -> tuple[str, str]:
    """为 2B 级本地量化 Omni（`compact` 档位）构造极简分段索引表 Prompt，杜绝浮点时间戳幻觉。"""
    classic_ops = [op.value for op in ClassicSceneOp if op is not ClassicSceneOp.PARAMETRIC_EXPR]
    ext_ops = [
        op.value for op in ExtendedAccentOp if op is not ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR
    ]
    palette_names = ", ".join(sorted(NAMED_THEME_PALETTES.keys()))
    system_prompt = (
        "Respond with text.\n"
        "You are a Phigros stage choreography director. Listen closely to the audio's genre, "
        "tempo, instruments, and emotional arc, then output ONLY a single compact JSON object "
        "(no markdown fences, no commentary).\n"
        f"Valid classic_op: {', '.join(classic_ops)}.\n"
        f"Valid extended_op: {', '.join(ext_ops)}.\n"
        "Valid zone: LEFT_RIGHT_EDGES, TOP_SKY_MARGIN, OUTER_CORNERS, TOP_BOTTOM_SHUTTER.\n"
        "Valid sym: MIRROR_LR, MIRROR_UD, ROT_CW_CCW, EXPAND_CONTRACT, CALL_RESPONSE.\n"
        "Valid work_mode: SINGLE_W1, TOP_BOTTOM, CRADLE_V, ORTHOGONAL_L, SIDEWALL_DUAL, SOLO_HANDOFF.\n"
        f"Valid palette_name: {palette_names}.\n"
        "RULES:\n"
        "- Fill archetype_classic_ops for ALL 8 archetypes (choose distinct ops for calm vs climax).\n"
        "- Fill highlight_rag_picks with 3-5 entries mapping integer sec_id -> valid rag_id from RAG MOTIFS.\n"
        "- Fill extended_style choosing rest_op/rest_zone/rest_sym (for POST_CLIMAX_REST) and "
        "rise_op/rise_zone/rise_sym (for RISING_PROGRESSION).\n"
        "JSON FORMAT (replace EVERY <...> placeholder with your own choice from the valid lists above):\n"
        '{"artistic_concept": "<1 sentence describing the music mood you hear>", '
        '"enable_extended": true, "palette_name": "<palette_name>", "intensity_scale": 1.0, '
        '"archetype_classic_ops": {"S0_NegativeSpace": "<classic_op>", "S1_SymClimax": "<classic_op>", '
        '"S2_LayeredCamera": "<classic_op>", "S3_KineticBurst": "<classic_op>", '
        '"S4_FramedCalm": "<classic_op>", "S5_AnticipationBridge": "<classic_op>", '
        '"S6_DualCameraDrive": "<classic_op>", "S7_AngledDialogue": "<classic_op>"}, '
        '"archetype_work_modes": {"S1_SymClimax": "<work_mode>", "S3_KineticBurst": "<work_mode>", '
        '"S6_DualCameraDrive": "<work_mode>", "S7_AngledDialogue": "<work_mode>"}, '
        '"highlight_rag_picks": [{"sec_id": 2, "rag_id": "<rag_id>"}], '
        '"extended_style": {"rest_op": "<extended_op>", "rest_zone": "<zone>", '
        '"rest_sym": "<sym>", "rise_op": "<extended_op>", "rise_zone": "<zone>", '
        '"rise_sym": "<sym>"}}'
    )
    sec_rows = [
        f"sec_id={s.section_id} [{s.start_s:.1f}-{s.end_s:.1f}s] {s.archetype.value} "
        f"E={s.camera_energy:.2f} twin={s.twin_group_id}"
        for s in control_sheet.sections
    ]
    win_rows = (
        [
            f"sec_id={sid} phase={ph.value} [{w0:.1f}-{w1:.1f}s]"
            for sid, ph, w0, w1 in extended_windows
        ]
        if enable_extended and extended_windows
        else ["(NONE - set extended_directives: [])"]
    )
    rag_rows = (
        [
            f"rag_id={m.motif.motif_id} ({m.motif.source_name}, {m.motif.n_lines}L, "
            f"arch={m.motif.archetype_hint.value}, tags={','.join(m.motif.tags[:3])})"
            for m in rag_matches
        ]
        if rag_matches
        else ["(none)"]
    )
    user_msg = (
        f"Song: {control_sheet.duration_s:.1f}s | preset={control_sheet.style_preset} | "
        f"enable_extended={str(enable_extended).lower()}\n"
        f"User direction: {user_prompt or '(follow the music mood and dynamic arc)'}\n\n"
        "SECTIONS (emit one entry per sec_id in section_directives):\n"
        + "\n".join(sec_rows)
        + "\n\nEXTENDED CANDIDATES (ONLY allowed sec_id values for extended_directives):\n"
        + "\n".join(win_rows)
        + "\n\nRAG MOTIFS (valid rag_id for HUMAN_RAG_CLIP):\n"
        + "\n".join(rag_rows)
    )
    return system_prompt, user_msg


def _parse_compact_work_overrides(
    data: dict[str, Any],
    base_plan: ChoreographyDirectorPlan,
) -> dict[int, WorkStageOverride]:
    """解析 compact JSON 的原型级与分段级工作线舞台模式覆盖。"""
    overrides = dict(base_plan.work_mode_overrides)
    arch_modes = data.get("archetype_work_modes")
    if isinstance(arch_modes, dict):
        parsed_arch_modes: dict[StageArchetype, WorkStageOverride] = {}
        for k, v in arch_modes.items():
            try:
                parsed_arch_modes[StageArchetype(str(k))] = WorkStageOverride(str(v))
            except ValueError:
                continue
        for sec in base_plan.control_sheet.sections:
            mode = parsed_arch_modes.get(sec.archetype)
            if mode is WorkStageOverride.AUTO:
                overrides.pop(sec.section_id, None)
            elif mode is not None:
                overrides[sec.section_id] = mode
    return _parse_llm_work_overrides(data.get("work_mode_overrides"), overrides)


def _parse_compact_classic_maps(
    data: dict[str, Any],
    rag_by_id: dict[str, RagMotifMatch],
    sec_by_id: dict[int, DirectorSection],
) -> tuple[
    dict[StageArchetype, ClassicSceneOp],
    dict[int, RagMotifMatch],
    dict[int, RagMotifMatch],
    dict[int, dict[str, Any]],
]:
    """解析 compact JSON 的经典轨原型映射、RAG 亮点选型与分段覆写字典。"""
    arch_map: dict[StageArchetype, ClassicSceneOp] = {}
    raw_arch = data.get("archetype_classic_ops")
    if isinstance(raw_arch, dict):
        for k, v in raw_arch.items():
            try:
                op_v = ClassicSceneOp(str(v))
                arch_map[StageArchetype(str(k))] = (
                    ClassicSceneOp.PIVOT_RIBBON if op_v is ClassicSceneOp.PARAMETRIC_EXPR else op_v
                )
            except ValueError:
                continue

    rag_picks: dict[int, RagMotifMatch] = {}
    for item in data.get("highlight_rag_picks") or []:
        if not isinstance(item, dict) or "sec_id" not in item:
            continue
        try:
            sid = int(item["sec_id"])
        except (TypeError, ValueError):
            continue
        rid = str(item.get("rag_id") or item.get("rag_motif_id") or "")
        if rid in rag_by_id:
            rag_picks[sid] = rag_by_id[rid]

    sec_dirs: dict[int, dict[str, Any]] = {}
    for item in data.get("section_directives") or []:
        if isinstance(item, dict) and "sec_id" in item:
            try:
                sec_dirs[int(item["sec_id"])] = item
            except (TypeError, ValueError):
                continue

    twin_rag: dict[int, RagMotifMatch] = {}
    for sid, rmatch in rag_picks.items():
        sec_obj = sec_by_id.get(sid)
        if sec_obj is not None and sec_obj.twin_group_id >= 0:
            twin_rag.setdefault(sec_obj.twin_group_id, rmatch)
    return arch_map, rag_picks, twin_rag, sec_dirs


def _resolve_compact_section_cue(
    sec: DirectorSection,
    *,
    item: dict[str, Any] | None,
    picked_rag: RagMotifMatch | None,
    arch_op: ClassicSceneOp | None,
    rag_by_id: dict[str, RagMotifMatch],
    intensity_scale: float,
) -> tuple[DecorSceneCue, str | None]:
    """把单段 compact 指令解析为合法 `DecorSceneCue`（经典轨）。"""
    if item is not None:
        raw_rag = item.get("rag_id") or item.get("rag_motif_id")
        chosen_rag = rag_by_id.get(str(raw_rag)) if raw_rag else picked_rag
        try:
            chosen_op = ClassicSceneOp(str(item.get("classic_op") or ""))
        except ValueError:
            chosen_op = arch_op or ClassicSceneOp.PERSPECTIVE_FRAME
        raw_inten = item.get("intensity", max(0.3, sec.accent_density) * intensity_scale)
    else:
        chosen_rag = picked_rag
        chosen_op = (
            ClassicSceneOp.HUMAN_RAG_CLIP
            if chosen_rag is not None
            else (arch_op or ClassicSceneOp.PERSPECTIVE_FRAME)
        )
        raw_inten = max(0.25, sec.accent_density) * intensity_scale

    if chosen_op is ClassicSceneOp.PARAMETRIC_EXPR:
        chosen_op = ClassicSceneOp.PIVOT_RIBBON
    if chosen_op is ClassicSceneOp.HUMAN_RAG_CLIP and chosen_rag is None:
        chosen_op = (
            arch_op
            if (arch_op and arch_op is not ClassicSceneOp.HUMAN_RAG_CLIP)
            else ClassicSceneOp.DOMINO_CASCADE
        )
    if chosen_rag is not None:
        chosen_op = ClassicSceneOp.HUMAN_RAG_CLIP

    try:
        inten = float(np.clip(float(raw_inten), 0.15, 0.96))
    except (TypeError, ValueError):
        inten = float(np.clip(max(0.3, sec.accent_density), 0.15, 0.96))

    default_lines = (
        8
        if chosen_op is ClassicSceneOp.DOMINO_CASCADE
        else (6 if chosen_op is ClassicSceneOp.PIVOT_RIBBON else 4)
    )
    default_spin = (
        90.0
        if chosen_op is ClassicSceneOp.PIVOT_RIBBON
        else (45.0 if chosen_op is ClassicSceneOp.DOMINO_CASCADE else 0.0)
    )
    n_lines = (
        min(CLASSIC_MAX_LINES_PER_CUE, int(chosen_rag.motif.n_lines))
        if chosen_rag is not None
        else default_lines
    )
    alpha_pk = (
        min(float(RPE_ALPHA_MAX), float(chosen_rag.motif.peak_alpha))
        if chosen_rag is not None
        else float(np.clip(105.0 + 95.0 * inten, 95.0, 195.0))
    )
    spin = (
        float(np.clip(chosen_rag.motif.max_spin_deg, -360.0, 360.0))
        if chosen_rag is not None
        else default_spin
    )
    rag_id = chosen_rag.motif.motif_id if chosen_rag is not None else None
    cue = DecorSceneCue(
        cue_id=f"omni_s{sec.section_id:02d}_{chosen_op.value.lower()}",
        channel=VisualChannel.CLASSIC,
        start_s=round(sec.start_s, 3),
        end_s=round(sec.end_s, 3),
        section_id=sec.section_id,
        twin_group_id=sec.twin_group_id,
        classic_op=chosen_op,
        n_lines=n_lines,
        intensity=round(inten, 4),
        alpha_peak=round(alpha_pk, 2),
        spin_deg=round(spin, 2),
        stagger_s=0.07 if chosen_op is ClassicSceneOp.DOMINO_CASCADE else 0.05,
        rag_motif_id=rag_id,
    )
    return cue, rag_id


def _make_compact_extended_cue(
    *,
    idx: int,
    sid: int,
    phase: ExtendedPlacementPhase,
    w0: float,
    w1: float,
    raw_op: object,
    raw_zone: object,
    raw_sym: object,
    sec: DirectorSection | None,
    palette: list[tuple[int, int, int]],
) -> DecorSceneCue:
    """构造单条合法的 compact 扩展轨外围对称 Cue。"""
    is_rest = phase is ExtendedPlacementPhase.POST_CLIMAX_REST
    try:
        eop = ExtendedAccentOp(str(raw_op or ""))
    except ValueError:
        eop = (
            ExtendedAccentOp.PERIPHERAL_BEAM_PAIR
            if is_rest
            else ExtendedAccentOp.EDGE_SPECTRUM_TICKS
        )
    if eop is ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR:
        eop = ExtendedAccentOp.PERIPHERAL_BEAM_PAIR
    try:
        zone = PeripheralZone(str(raw_zone or ""))
    except ValueError:
        zone = PeripheralZone.LEFT_RIGHT_EDGES if is_rest else PeripheralZone.TOP_SKY_MARGIN
    try:
        sym = TemporalSymmetryMode(str(raw_sym or ""))
    except ValueError:
        sym = TemporalSymmetryMode.MIRROR_LR if is_rest else TemporalSymmetryMode.CALL_RESPONSE
    return DecorSceneCue(
        cue_id=f"omni_ext_s{sid:02d}_{eop.value.lower()}",
        channel=VisualChannel.EXTENDED,
        start_s=w0,
        end_s=w1,
        section_id=sid,
        twin_group_id=sec.twin_group_id if sec is not None else -1,
        extended_op=eop,
        n_lines=4,
        intensity=0.70,
        alpha_peak=round(min(EXTENDED_MAX_ALPHA, 165.0), 2),
        placement_phase=phase,
        peripheral_zone=zone,
        temporal_symmetry=sym,
        single_pulse_dur_s=0.52 if is_rest else 0.40,
        antiphonal_delay_s=0.60 if is_rest else 0.45,
        scale_x=0.055,
        scale_y=2.2,
        color_rgb=palette[idx % len(palette)],
        color_end_rgb=palette[(idx + 1) % len(palette)],
    )


def _expand_compact_extended_cues(
    data: dict[str, Any],
    base_plan: ChoreographyDirectorPlan,
    extended_windows: Sequence[tuple[int, ExtendedPlacementPhase, float, float]],
    sec_by_id: dict[int, DirectorSection],
    palette: list[tuple[int, int, int]],
) -> list[DecorSceneCue]:
    """将 compact 扩展轨指令展开为限定于合法候补窗口的 `DecorSceneCue` 列表。"""
    win_by_sec = {sid: (ph, w0, w1) for sid, ph, w0, w1 in extended_windows}
    extended_cues: list[DecorSceneCue] = []
    seen: set[int] = set()
    for idx, item in enumerate(data.get("extended_directives") or []):
        if not isinstance(item, dict) or "sec_id" not in item:
            continue
        try:
            sid = int(item["sec_id"])
        except (TypeError, ValueError):
            continue
        if sid not in win_by_sec or sid in seen:
            continue
        ph, w0, w1 = win_by_sec[sid]
        extended_cues.append(
            _make_compact_extended_cue(
                idx=idx,
                sid=sid,
                phase=ph,
                w0=w0,
                w1=w1,
                raw_op=item.get("extended_op"),
                raw_zone=item.get("zone") or item.get("peripheral_zone"),
                raw_sym=item.get("sym") or item.get("temporal_symmetry"),
                sec=sec_by_id.get(sid),
                palette=palette,
            )
        )
        seen.add(sid)
    if extended_cues:
        return extended_cues

    ext_style = data.get("extended_style")
    if isinstance(ext_style, dict) and extended_windows:
        for idx, (sid, ph, w0, w1) in enumerate(extended_windows):
            prefix = "rest" if ph is ExtendedPlacementPhase.POST_CLIMAX_REST else "rise"
            extended_cues.append(
                _make_compact_extended_cue(
                    idx=idx,
                    sid=sid,
                    phase=ph,
                    w0=w0,
                    w1=w1,
                    raw_op=ext_style.get(f"{prefix}_op"),
                    raw_zone=ext_style.get(f"{prefix}_zone"),
                    raw_sym=ext_style.get(f"{prefix}_sym"),
                    sec=sec_by_id.get(sid),
                    palette=palette,
                )
            )
        return extended_cues
    return list(base_plan.extended_cues)


def _expand_compact_director_json(
    data: dict[str, Any],
    base_plan: ChoreographyDirectorPlan,
    extended_windows: Sequence[tuple[int, ExtendedPlacementPhase, float, float]],
    *,
    rag_matches: Sequence[RagMotifMatch],
    backend_name: str,
    user_prompt: str,
    enable_extended: bool,
) -> ChoreographyDirectorPlan:
    """将 compact 分段索引表无损展开为全曲覆盖的 `ChoreographyDirectorPlan`（未覆盖段保留基线）。"""
    palette_name = str(data.get("palette_name") or "").strip().lower()
    palette = (
        NAMED_THEME_PALETTES[palette_name]
        if palette_name in NAMED_THEME_PALETTES
        else _parse_llm_palette(data.get("theme_palette"), base_plan.theme_palette)
    )
    llm_ext = data.get("enable_extended")
    resolved_ext = enable_extended and (bool(llm_ext) if isinstance(llm_ext, bool) else True)
    overrides = _parse_compact_work_overrides(data, base_plan)

    rag_by_id = {m.motif.motif_id: m for m in rag_matches}
    sec_by_id = {s.section_id: s for s in base_plan.control_sheet.sections}
    base_classic_by_sec: dict[int, list[DecorSceneCue]] = {}
    for cue in base_plan.classic_cues:
        base_classic_by_sec.setdefault(
            cue.section_id if cue.section_id is not None else -1, []
        ).append(cue)

    try:
        intensity_scale = float(np.clip(float(data.get("intensity_scale", 1.0)), 0.55, 1.35))
    except (TypeError, ValueError):
        intensity_scale = 1.0

    arch_map, rag_picks, twin_rag, sec_dirs = _parse_compact_classic_maps(
        data, rag_by_id, sec_by_id
    )
    classic_cues: list[DecorSceneCue] = []
    rag_citations: list[str] = []
    for sec in base_plan.control_sheet.sections:
        item = sec_dirs.get(sec.section_id)
        picked_rag = rag_picks.get(sec.section_id) or (
            twin_rag.get(sec.twin_group_id) if sec.twin_group_id >= 0 else None
        )
        arch_op = arch_map.get(sec.archetype)
        if item is None and picked_rag is None and arch_op is None:
            fallback_list = base_classic_by_sec.get(sec.section_id, [])
            classic_cues.extend(fallback_list)
            for fc in fallback_list:
                if fc.rag_motif_id and fc.rag_motif_id not in rag_citations:
                    rag_citations.append(fc.rag_motif_id)
            continue
        cue, rag_id = _resolve_compact_section_cue(
            sec,
            item=item,
            picked_rag=picked_rag,
            arch_op=arch_op,
            rag_by_id=rag_by_id,
            intensity_scale=intensity_scale,
        )
        classic_cues.append(cue)
        if rag_id is not None and rag_id not in rag_citations:
            rag_citations.append(rag_id)

    extended_cues = (
        _expand_compact_extended_cues(data, base_plan, extended_windows, sec_by_id, palette)
        if resolved_ext
        else []
    )
    concept = str(data.get("artistic_concept") or base_plan.artistic_concept)[:600]
    return ChoreographyDirectorPlan(
        control_sheet=base_plan.control_sheet,
        enable_extended=resolved_ext,
        artistic_concept=concept,
        user_prompt=user_prompt,
        director_backend=backend_name,
        theme_palette=palette,
        work_mode_overrides=overrides,
        classic_cues=classic_cues or list(base_plan.classic_cues),
        extended_cues=extended_cues,
        rag_citations=rag_citations,
    )


def direct_choreography_plan(
    structure: AudioStructure,
    *,
    style_preset: str = "balanced",
    difficulty: float = 15.0,
    user_prompt: str = "",
    rag_matches: Sequence[RagMotifMatch] = (),
    enable_extended: bool = True,
    client_config: OmniClientConfig | None = None,
    audio_path: Path | str | None = None,
    transport: OmniTransport | None = None,
) -> ChoreographyDirectorPlan:
    """Route B v3 统一全模态编排导演主入口（商业 Omni / 本地 GGUF / 离线 MERT+RAG）。"""
    effective_enable_ext = bool(enable_extended) and not _prompt_disables_extended(user_prompt)
    control_sheet = direct_from_mert_ssm(
        structure,
        style_preset=style_preset,
        difficulty=difficulty,
    )
    offline_plan = _build_offline_director_plan(
        control_sheet,
        structure,
        user_prompt=user_prompt,
        rag_matches=rag_matches,
        enable_extended=effective_enable_ext,
    )

    if client_config is None or not client_config.is_live:
        return offline_plan

    allow_expr = bool(client_config.allow_parametric_expr)
    use_compact_table = client_config.provider is OmniProvider.LOCAL_GGUF and transport is None
    extended_windows = identify_extended_windows(control_sheet, structure)
    if use_compact_table:
        sys_prompt, user_msg = build_compact_director_v3_prompt(
            control_sheet,
            extended_windows,
            rag_matches=rag_matches,
            user_prompt=user_prompt,
            enable_extended=effective_enable_ext,
        )
    else:
        sys_prompt, user_msg = build_director_v3_prompt(
            control_sheet,
            extended_windows,
            rag_matches=rag_matches,
            user_prompt=user_prompt,
            enable_extended=effective_enable_ext,
            allow_parametric_expr=allow_expr,
        )
    focus_windows = [(w0, w1) for _sid, _phase, w0, w1 in extended_windows]
    client = UnifiedOmniClient(client_config, transport=transport)
    try:
        result = client.complete_json(
            sys_prompt,
            user_msg,
            audio_path=audio_path,
            focus_windows_s=focus_windows,
        )
        backend_tag = f"{client_config.provider.value}:{client_config.resolved_model()}"
        if any(
            k in result.data
            for k in (
                "archetype_classic_ops",
                "highlight_rag_picks",
                "extended_style",
                "section_directives",
                "extended_directives",
            )
        ):
            merged = _expand_compact_director_json(
                result.data,
                offline_plan,
                extended_windows,
                rag_matches=rag_matches,
                backend_name=backend_tag,
                user_prompt=user_prompt,
                enable_extended=effective_enable_ext,
            )
        else:
            merged = _merge_llm_director_json(
                result.data,
                offline_plan,
                backend_name=backend_tag,
                user_prompt=user_prompt,
                enable_extended=effective_enable_ext,
            )
        allowed_ids = {m.motif.motif_id for m in rag_matches}
        return sanitize_director_plan(
            merged,
            structure,
            allowed_rag_ids=allowed_ids,
            allow_parametric_expr=allow_expr,
        )
    except (OmniClientError, ValueError, TypeError) as exc:
        if client_config.strict:
            raise RuntimeError(f"Route B v3 Omni 导演推理失败：{exc}") from exc
        logger.warning(
            "omni_director_v3_fallback",
            extra={"provider": client_config.provider.value, "error": str(exc)},
        )
        return offline_plan


__all__ = [
    "NAMED_THEME_PALETTES",
    "OmniDirectorConfig",
    "OpenAICompatOmniDirector",
    "analyze_audio_structure",
    "build_director_v3_prompt",
    "direct_choreography_plan",
    "direct_from_mert_ssm",
    "enforce_control_sheet_invariants",
    "identify_extended_windows",
    "resolve_palette_from_text",
    "sanitize_director_plan",
]
