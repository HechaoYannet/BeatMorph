"""L1 音频—谱面 75 Hz Onset 互相关对齐与变速漂移质检（RFC-0041）。

在 `prpr` 运行时时钟口径（``t_audio = t_chart + META.offset/1000 + info.offset``）下，
用纯 NumPy 计算 75 Hz（``MERT_FRAME_RATE_HZ`` 派生，禁止硬编码字面量）对数频谱通量
onset 包络与可玩音符打击时刻冲激序列的归一化互相关，检出显著偏移（``|lag_ms| > 60 ms``
且 ``z_score >= 4``）或前后半段漂移（``|drift_ms| > 80 ms``）的失配对。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import MERT_FRAME_RATE_HZ, PhigrosChart
from beatmorph.decoder.events import note_is_scorable

__all__ = [
    "AudioAlignQcResult",
    "check_audio_chart_alignment",
    "note_onset_envelope",
    "onset_envelope_from_waveform",
]

#: 最少需要多少个可玩打击点才做互相关（极短测试夹具跳过以避免无意义误报）。
_MIN_ONSETS_FOR_QC: int = 16
#: 最少音频时长（秒），低于该时长不足以区分前后半段漂移。
_MIN_DURATION_S_FOR_QC: float = 4.0
#: 冲激脉冲轻微平滑核（容忍 ±1~2 帧量化与 MP3 编码延迟抖动）。
_ONSET_SMOOTH_KERNEL: NDArray[np.float64] = np.asarray(
    [0.25, 0.5, 1.0, 0.5, 0.25],
    dtype=np.float64,
)
#: 毫秒转换常量（1 秒 = 1000 毫秒）。
_MS_PER_SECOND: float = 1000.0
#: 背景相关统计时排除峰值左右邻域的半径（帧）。
_PEAK_EXCLUSION_RADIUS: int = 2
#: 单帧最大音符冲激贡献上限（防止 16+ 同刻叠键统治包络）。
_MAX_ONSET_WEIGHT_PER_FRAME: float = 2.0


@dataclass(frozen=True)
class AudioAlignQcResult:
    """L1 音频—谱面对齐质检结果。"""

    passed: bool
    lag_ms: float
    z_score: float
    peak_corr: float
    drift_ms: float
    n_onsets: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """转为 JSON 友好字典。"""
        return {
            "passed": self.passed,
            "lag_ms": round(self.lag_ms, 2),
            "z_score": round(self.z_score, 3),
            "peak_corr": round(self.peak_corr, 4),
            "drift_ms": round(self.drift_ms, 2),
            "n_onsets": self.n_onsets,
            "reason": self.reason,
        }


def _zero_mean_unit_std(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """零均值、单位标准差归一化（常量序列返回全 0）。"""
    if arr.size == 0:
        return arr
    centered = arr - float(np.mean(arr))
    std = float(np.std(centered))
    if std < 1e-8:
        return np.zeros_like(centered)
    return centered / std


def onset_envelope_from_waveform(
    waveform: NDArray[np.floating[Any]],
    sample_rate: int,
) -> NDArray[np.float64]:
    """从波形提取 `MERT_FRAME_RATE_HZ` 帧率的归一化对数频谱通量（Spectral Flux）包络。"""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate 必须为正整数，得到 {sample_rate}")
    mono = np.asarray(waveform, dtype=np.float64)
    if mono.ndim == 2:
        mono = mono.mean(axis=0 if mono.shape[0] <= mono.shape[1] else 1)
    elif mono.ndim != 1:
        mono = mono.reshape(-1)
    if mono.size == 0:
        return np.zeros(0, dtype=np.float64)

    rate = float(MERT_FRAME_RATE_HZ)
    hop = max(1, round(float(sample_rate) / rate))
    win_len = max(16, 4 * hop)
    half_win = win_len // 2
    n_frames = max(1, round(float(mono.size) * rate / float(sample_rate)))

    padded = np.pad(mono, (half_win, win_len), mode="constant")
    window = np.hanning(win_len)
    centers = np.rint(np.arange(n_frames, dtype=np.float64) * (float(sample_rate) / rate)).astype(
        np.int64,
    )
    offsets = np.arange(win_len, dtype=np.int64)[None, :]
    frames = padded[centers[:, None] + offsets] * window[None, :]

    mag = np.abs(np.fft.rfft(frames, axis=-1))
    log_mag = np.log1p(10.0 * mag)
    diff = np.diff(log_mag, axis=0, prepend=log_mag[:1])
    flux = np.maximum(0.0, diff).mean(axis=-1)
    return _zero_mean_unit_std(flux)


def note_onset_envelope(
    chart: PhigrosChart,
    n_frames: int,
    *,
    offset_s: float = 0.0,
) -> tuple[NDArray[np.float64], int]:
    """按 `prpr` 时钟构造可玩音符在 `MERT_FRAME_RATE_HZ` 帧轴上的 onset 包络。"""
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float64), 0
    raw = np.zeros(n_frames, dtype=np.float64)
    rate = float(MERT_FRAME_RATE_HZ)
    count = 0
    for note in chart.notes:
        if note.is_hold() and note.hold_time <= 0.0:
            continue
        if not note_is_scorable(chart, note):
            continue
        t_audio = float(note.t) + float(offset_s)
        frame_idx = round(t_audio * rate)
        if 0 <= frame_idx < n_frames:
            raw[frame_idx] = min(_MAX_ONSET_WEIGHT_PER_FRAME, raw[frame_idx] + 1.0)
            count += 1
    if count == 0:
        return raw, 0
    smoothed = np.convolve(raw, _ONSET_SMOOTH_KERNEL, mode="same")
    return _zero_mean_unit_std(smoothed), count


def _lag_cross_corr(
    audio_env: NDArray[np.float64],
    chart_env: NDArray[np.float64],
    max_lag_frames: int,
) -> tuple[float, float, float]:
    """计算归一化互相关主峰 `(lag_ms, z_score, peak_corr)`。

    符号约定：`corr[lag] = dot(audio_env[t + lag], chart_env[t]) / overlap`。
    正值表示音频实际 onset 晚于谱面预测时刻 ``+lag_ms``。
    """
    n = min(audio_env.size, chart_env.size)
    if n <= 2 * max_lag_frames + 1:
        return 0.0, 0.0, 0.0
    a = _zero_mean_unit_std(audio_env[:n])
    c = _zero_mean_unit_std(chart_env[:n])
    if float(np.std(a)) < 1e-8 or float(np.std(c)) < 1e-8:
        return 0.0, 0.0, 0.0

    lags = np.arange(-max_lag_frames, max_lag_frames + 1, dtype=np.int64)
    corrs = np.empty(lags.shape[0], dtype=np.float64)
    for idx, lag in enumerate(lags):
        int_lag = int(lag)
        if int_lag >= 0:
            a_slice = a[int_lag:]
            c_slice = c[: n - int_lag]
        else:
            shift = -int_lag
            a_slice = a[: n - shift]
            c_slice = c[shift:]
        overlap = max(1, a_slice.size)
        corrs[idx] = float(np.dot(a_slice, c_slice)) / float(overlap)

    best_idx = int(np.argmax(corrs))
    peak_corr = float(corrs[best_idx])
    lag_frames = int(lags[best_idx])
    lag_ms = _MS_PER_SECOND * float(lag_frames) / float(MERT_FRAME_RATE_HZ)

    bg_mask = np.ones(corrs.shape[0], dtype=np.bool_)
    lo = max(0, best_idx - _PEAK_EXCLUSION_RADIUS)
    hi = min(corrs.shape[0], best_idx + _PEAK_EXCLUSION_RADIUS + 1)
    bg_mask[lo:hi] = False
    bg = corrs[bg_mask] if bool(bg_mask.any()) else corrs
    bg_mean = float(np.mean(bg))
    bg_std = max(float(np.std(bg)), 1e-6)
    z_score = (peak_corr - bg_mean) / bg_std
    return lag_ms, z_score, peak_corr


def check_audio_chart_alignment(
    waveform: NDArray[np.floating[Any]],
    sample_rate: int,
    chart: PhigrosChart,
    *,
    info_offset_s: float = 0.0,
    max_lag_s: float = 0.5,
    max_abs_lag_ms: float = 60.0,
    min_z_score: float = 4.0,
    max_drift_ms: float = 80.0,
) -> AudioAlignQcResult:
    """检查音频与谱面是否满足 `prpr` 时钟对齐及无显著变速漂移。"""
    offset_s = float(chart.meta.offset_ms) / _MS_PER_SECOND + float(info_offset_s)
    audio_env = onset_envelope_from_waveform(waveform, sample_rate)
    chart_env, n_onsets = note_onset_envelope(chart, audio_env.size, offset_s=offset_s)
    min_frames = round(_MIN_DURATION_S_FOR_QC * float(MERT_FRAME_RATE_HZ))
    if n_onsets < _MIN_ONSETS_FOR_QC or audio_env.size < min_frames:
        return AudioAlignQcResult(
            passed=True,
            lag_ms=0.0,
            z_score=0.0,
            peak_corr=0.0,
            drift_ms=0.0,
            n_onsets=n_onsets,
            reason="insufficient_onsets_skip_qc",
        )

    max_lag_frames = max(1, round(float(max_lag_s) * float(MERT_FRAME_RATE_HZ)))
    lag_ms, z_score, peak_corr = _lag_cross_corr(audio_env, chart_env, max_lag_frames)

    mid = audio_env.size // 2
    lag1_ms, z1, _ = _lag_cross_corr(audio_env[:mid], chart_env[:mid], max_lag_frames)
    lag2_ms, z2, _ = _lag_cross_corr(audio_env[mid:], chart_env[mid:], max_lag_frames)
    drift_ms = (lag2_ms - lag1_ms) if (z1 >= 3.0 and z2 >= 3.0) else 0.0

    if abs(lag_ms) > float(max_abs_lag_ms) and z_score >= float(min_z_score):
        return AudioAlignQcResult(
            passed=False,
            lag_ms=lag_ms,
            z_score=z_score,
            peak_corr=peak_corr,
            drift_ms=drift_ms,
            n_onsets=n_onsets,
            reason="audio_offset_mismatch",
        )
    if abs(drift_ms) > float(max_drift_ms):
        return AudioAlignQcResult(
            passed=False,
            lag_ms=lag_ms,
            z_score=z_score,
            peak_corr=peak_corr,
            drift_ms=drift_ms,
            n_onsets=n_onsets,
            reason="audio_tempo_drift",
        )
    return AudioAlignQcResult(
        passed=True,
        lag_ms=lag_ms,
        z_score=z_score,
        peak_corr=peak_corr,
        drift_ms=drift_ms,
        n_onsets=n_onsets,
        reason="ok",
    )
