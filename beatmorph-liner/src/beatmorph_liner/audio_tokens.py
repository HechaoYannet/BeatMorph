"""零先验节拍估计（BPM / Offset）与拍同步 MERT 音频词元提取器。

用于：
1. 纯音频输入无手工 BPM 时，从波形对数频谱通量或 75Hz MERT 差分包络估计 ``(bpm, offset_s)``；
2. 为 Step 2/3 小型编排 LLM 提取对齐 1/4 拍网格的紧凑音频与 SSM 结构边界表征。

全部帧率与分钟秒数严格从 ``beatmorph.core.contracts`` 与 ``beatmorph.field.grid`` 派生。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import MERT_FRAME_RATE_HZ, BpmPoint
from beatmorph.core.logging import get_logger
from beatmorph.field.grid import SECONDS_PER_MINUTE, tau_to_seconds

logger = get_logger("liner.audio_tokens")

_FALLBACK_BPM: float = 120.0
_MIN_TEMPO_WINDOW_S: float = 4.0
_BPM_SCAN_STEP: float = 0.5
_BPM_FINE_STEP: float = 0.05
_BPM_FINE_HALF_SPAN: float = 2.5
_TEMPO_PRIOR_LOG_SIGMA: float = 0.55
_CHECKERBOARD_SIGMA_DIVS: float = 1.0


@dataclass(frozen=True, slots=True)
class TempoEstimate:
    """音频自动测速与首拍偏移估计结果。"""

    bpm: float
    offset_s: float
    confidence: float
    source: str


@dataclass(frozen=True, slots=True)
class BeatAudioTokens:
    """拍同步池化后的音频 MERT 表征与 4 维运动学结构特征。"""

    subdivisions: int
    tau_grid: NDArray[np.float64]
    pooled_mert: NDArray[np.float32]
    #: 形状 (N_tokens, 4): [energy, onset_flux, ssm_novelty, bar_phase]
    kinematics: NDArray[np.float32]


def _zscore_nonneg_compatible(values: NDArray[np.float64]) -> NDArray[np.float64]:
    if values.size == 0:
        return values
    centered = values - float(np.mean(values))
    std = float(np.std(centered))
    if std < 1e-8:
        return np.zeros_like(centered)
    return centered / std


def mert_novelty_flux(mert_features: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    """从 75Hz MERT 特征提取相邻帧半波整流差分通量包络。"""
    arr = np.asarray(mert_features, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_frames = int(arr.shape[0])
    if n_frames < 2:
        return np.zeros(n_frames, dtype=np.float64)
    diff = np.maximum(0.0, arr[1:] - arr[:-1])
    raw = np.linalg.norm(diff, axis=-1)
    padded = np.concatenate([np.zeros(1, dtype=np.float64), raw])
    return _zscore_nonneg_compatible(padded)


def _interp_acf(acf: NDArray[np.float64], lag: float) -> float:
    lo = math.floor(lag)
    hi = lo + 1
    if lo < 0 or hi >= int(acf.shape[0]):
        return 0.0
    frac = lag - float(lo)
    return float((1.0 - frac) * acf[lo] + frac * acf[hi])


def _harmonic_acf_score(
    acf: NDArray[np.float64],
    cand_bpm: float,
    *,
    rate: float,
    preferred_bpm: float,
) -> float:
    lag = (SECONDS_PER_MINUTE / cand_bpm) * rate
    harmonic = (
        _interp_acf(acf, lag)
        + 0.45 * _interp_acf(acf, 2.0 * lag)
        + 0.25 * _interp_acf(acf, 0.5 * lag)
    )
    log_dist = math.log2(cand_bpm / preferred_bpm) / _TEMPO_PRIOR_LOG_SIGMA
    prior = math.exp(-0.5 * log_dist * log_dist)
    return harmonic * prior


def _best_comb_phase(
    pos: NDArray[np.float64],
    cand_bpm: float,
    *,
    rate: float,
) -> tuple[int, float]:
    period_frames = (SECONDS_PER_MINUTE / cand_bpm) * rate
    n_phases = max(1, round(period_frames))
    best_phi = 0
    best_comb = -1.0
    for phi in range(n_phases):
        n_beats = max(1, math.floor((pos.size - 1 - phi) / period_frames) + 1)
        indices = np.rint(
            float(phi) + np.arange(n_beats, dtype=np.float64) * period_frames,
        ).astype(np.int64)
        valid = indices[(indices >= 0) & (indices < pos.size)]
        if valid.size == 0:
            continue
        comb = float(np.mean(pos[valid]))
        if comb > best_comb:
            best_comb = comb
            best_phi = phi
    return best_phi, best_comb


def estimate_tempo_from_flux(
    flux: NDArray[np.floating[Any]],
    *,
    min_bpm: float = 85.0,
    max_bpm: float = 205.0,
    preferred_bpm: float = 142.0,
    source: str = "flux",
) -> TempoEstimate:
    """两阶段测速：粗谐波自相关 Top-K 候选 + `0.05` BPM 细网格脉冲梳联合精修。"""
    rate = float(MERT_FRAME_RATE_HZ)
    arr = np.asarray(flux, dtype=np.float64).reshape(-1)
    if arr.size < round(_MIN_TEMPO_WINDOW_S * rate):
        return TempoEstimate(bpm=_FALLBACK_BPM, offset_s=0.0, confidence=0.0, source="fallback")

    pos = np.maximum(0.0, arr - float(np.mean(arr)))
    mean_pos = float(np.mean(pos))
    if float(np.max(pos)) < 1e-8 or mean_pos < 1e-12:
        return TempoEstimate(bpm=_FALLBACK_BPM, offset_s=0.0, confidence=0.0, source="fallback")

    n_fft = 1 << math.ceil(math.log2(max(2, 2 * arr.size)))
    spec = np.fft.rfft(pos, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: arr.size]
    if float(acf[0]) <= 1e-12:
        return TempoEstimate(bpm=_FALLBACK_BPM, offset_s=0.0, confidence=0.0, source="fallback")
    acf = acf / float(acf[0])

    n_cands = max(1, round((max_bpm - min_bpm) / _BPM_SCAN_STEP) + 1)
    coarse_bpms = [min_bpm + float(idx) * _BPM_SCAN_STEP for idx in range(n_cands)]
    coarse_scores = [
        _harmonic_acf_score(acf, b, rate=rate, preferred_bpm=preferred_bpm) for b in coarse_bpms
    ]

    local_peaks = [
        idx
        for idx in range(len(coarse_bpms))
        if (idx == 0 or coarse_scores[idx] >= coarse_scores[idx - 1])
        and (idx == len(coarse_bpms) - 1 or coarse_scores[idx] >= coarse_scores[idx + 1])
    ]
    top_indices = sorted(local_peaks, key=lambda i: coarse_scores[i], reverse=True)[:4]
    seed_centers: list[float] = []
    for idx in top_indices:
        center = coarse_bpms[idx]
        for mult in (1.0, 0.5, 2.0):
            scaled = center * mult
            if min_bpm <= scaled <= max_bpm:
                seed_centers.append(scaled)

    best_bpm = _FALLBACK_BPM
    best_phi = 0
    best_joint = -1.0
    fine_steps = round((2.0 * _BPM_FINE_HALF_SPAN) / _BPM_FINE_STEP) + 1
    seen_fine: set[float] = set()
    for center in seed_centers:
        for j in range(fine_steps):
            cand = round(
                max(min_bpm, min(max_bpm, center - _BPM_FINE_HALF_SPAN + j * _BPM_FINE_STEP)),
                2,
            )
            if cand in seen_fine:
                continue
            seen_fine.add(cand)
            h_score = _harmonic_acf_score(acf, cand, rate=rate, preferred_bpm=preferred_bpm)
            phi, comb = _best_comb_phase(pos, cand, rate=rate)
            contrast = max(0.0, (comb / mean_pos) - 1.0)
            joint = h_score * (1.0 + 0.25 * min(contrast, 4.0))
            if joint > best_joint:
                best_joint = joint
                best_bpm = cand
                best_phi = phi

    best_acf = _harmonic_acf_score(acf, best_bpm, rate=rate, preferred_bpm=preferred_bpm)
    mean_score = float(np.mean(coarse_scores)) if coarse_scores else 0.0
    conf = max(0.0, min(1.0, (best_acf - mean_score) / max(best_acf, 1e-6)))
    offset_s = round(float(best_phi) / rate, 4)
    return TempoEstimate(
        bpm=round(float(best_bpm), 2),
        offset_s=offset_s,
        confidence=round(conf, 4),
        source=source,
    )


def estimate_audio_tempo(
    audio_path: Path | None,
    mert_features: NDArray[np.floating[Any]] | None = None,
) -> TempoEstimate:
    """结合原始音频频谱通量与 MERT 特征估计全局节拍速度与相位偏移。"""
    wav_flux: NDArray[np.float64] | None = None
    if audio_path is not None and Path(audio_path).is_file():
        from beatmorph.data.audio_align_qc import onset_envelope_from_waveform
        from beatmorph.infra.e2e import _load_audio_waveform

        loaded = _load_audio_waveform(Path(audio_path))
        if loaded is not None:
            mono, sr = loaded
            if sr > 0 and mono.size > 0:
                wav_flux = onset_envelope_from_waveform(mono, sr)

    mert_flux = (
        mert_novelty_flux(mert_features)
        if mert_features is not None and mert_features.size > 0
        else None
    )

    if wav_flux is not None and wav_flux.size > 0:
        if mert_flux is not None and mert_flux.size > 0:
            n_common = min(int(wav_flux.size), int(mert_flux.size))
            fused = 0.75 * wav_flux[:n_common] + 0.25 * mert_flux[:n_common]
            return estimate_tempo_from_flux(fused, source="waveform+mert")
        return estimate_tempo_from_flux(wav_flux, source="waveform")

    if mert_flux is not None and mert_flux.size > 0:
        return estimate_tempo_from_flux(mert_flux, source="mert")

    return TempoEstimate(bpm=_FALLBACK_BPM, offset_s=0.0, confidence=0.0, source="fallback")


def _ssm_novelty_curve(vectors: NDArray[np.float64], *, subdivisions: int) -> NDArray[np.float64]:
    """在局部余弦自相似矩阵上以高斯棋盘格核计算曲式边界新颖度。"""
    n_tok = int(vectors.shape[0])
    if n_tok < 4:
        return np.zeros(n_tok, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    unit = vectors / np.maximum(norms, 1e-8)

    half = max(2, 2 * subdivisions)
    coords = np.arange(-half, half + 1, dtype=np.float64)
    sigma = max(1.0, float(subdivisions) * _CHECKERBOARD_SIGMA_DIVS)
    g = np.exp(-0.5 * (coords / sigma) ** 2)
    sgn = np.where(coords < 0.0, -1.0, np.where(coords > 0.0, 1.0, 0.0))
    kernel = np.outer(g * sgn, g * sgn)
    kernel /= max(float(np.sum(np.abs(kernel))), 1.0)

    novelty = np.zeros(n_tok, dtype=np.float64)
    for center in range(n_tok):
        i0 = center - half
        i1 = center + half + 1
        lo = max(0, i0)
        hi = min(n_tok, i1)
        sub = unit[lo:hi]
        sim = sub @ sub.T
        k_lo = lo - i0
        k_hi = k_lo + (hi - lo)
        k_sub = kernel[k_lo:k_hi, k_lo:k_hi]
        novelty[center] = max(0.0, float(np.sum(sim * k_sub)))
    max_nov = float(np.max(novelty))
    if max_nov > 1e-8:
        novelty /= max_nov
    return novelty


def extract_beat_audio_tokens(
    mert_features: NDArray[np.floating[Any]],
    bpm_points: Sequence[BpmPoint],
    total_beats: float,
    *,
    subdivisions: int = 4,
    offset_s: float = 0.0,
) -> BeatAudioTokens:
    """将 75Hz MERT 序列按拍细分网格池化并附带 4 维节奏/边界运动学特征。"""
    if subdivisions < 1:
        raise ValueError(f"subdivisions 必须 >= 1，得到 {subdivisions!r}")
    arr = np.asarray(mert_features, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_frames = int(arr.shape[0])
    feat_dim = int(arr.shape[1]) if arr.ndim >= 2 else 1

    n_tokens = max(1, math.ceil(float(total_beats) * subdivisions))
    step_tau = 1.0 / float(subdivisions)
    tau_grid = np.arange(n_tokens, dtype=np.float64) * step_tau
    if n_frames == 0:
        return BeatAudioTokens(
            subdivisions=subdivisions,
            tau_grid=tau_grid,
            pooled_mert=np.zeros((n_tokens, feat_dim), dtype=np.float32),
            kinematics=np.zeros((n_tokens, 4), dtype=np.float32),
        )

    rate = float(MERT_FRAME_RATE_HZ)
    flux = mert_novelty_flux(arr)
    t_starts = np.asarray(tau_to_seconds(tau_grid, bpm_points), dtype=np.float64) + float(offset_s)
    t_ends = np.asarray(tau_to_seconds(tau_grid + step_tau, bpm_points), dtype=np.float64) + float(
        offset_s
    )

    pooled = np.zeros((n_tokens, feat_dim), dtype=np.float64)
    energies = np.zeros(n_tokens, dtype=np.float64)
    onset_vals = np.zeros(n_tokens, dtype=np.float64)
    for idx in range(n_tokens):
        f0 = max(0, min(n_frames - 1, round(float(t_starts[idx]) * rate)))
        f1 = max(f0 + 1, min(n_frames, round(float(t_ends[idx]) * rate)))
        seg = arr[f0:f1]
        pooled[idx] = np.mean(seg, axis=0)
        energies[idx] = float(np.mean(np.linalg.norm(seg, axis=-1)))
        onset_vals[idx] = float(np.max(flux[f0:f1]))

    e_lo, e_hi = float(np.min(energies)), float(np.max(energies))
    e_norm = (
        (energies - e_lo) / (e_hi - e_lo) if e_hi - e_lo > 1e-8 else np.full_like(energies, 0.5)
    )
    onset_pos = np.maximum(0.0, onset_vals)
    o_hi = float(np.max(onset_pos))
    o_norm = onset_pos / o_hi if o_hi > 1e-8 else np.zeros_like(onset_pos)
    ssm_nov = _ssm_novelty_curve(pooled, subdivisions=subdivisions)
    bar_phase = ((tau_grid % 4.0) / 4.0).astype(np.float64)

    kinematics = np.stack([e_norm, o_norm, ssm_nov, bar_phase], axis=-1).astype(np.float32)
    return BeatAudioTokens(
        subdivisions=subdivisions,
        tau_grid=tau_grid,
        pooled_mert=pooled.astype(np.float32),
        kinematics=kinematics,
    )


__all__ = [
    "BeatAudioTokens",
    "TempoEstimate",
    "estimate_audio_tempo",
    "estimate_tempo_from_flux",
    "extract_beat_audio_tokens",
    "mert_novelty_flux",
]
