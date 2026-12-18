"""零先验 BPM 估计与拍同步 MERT 音频词元测试。"""

from __future__ import annotations

import numpy as np
import pytest
from beatmorph_liner.audio_tokens import estimate_tempo_from_flux, extract_beat_audio_tokens

from beatmorph.core.contracts import MERT_FRAME_RATE_HZ, BpmPoint
from beatmorph.field.grid import SECONDS_PER_MINUTE


def test_estimate_tempo_from_synthetic_150bpm_flux() -> None:
    rate = float(MERT_FRAME_RATE_HZ)
    duration_s = 24.0
    n_frames = round(duration_s * rate)
    flux = np.zeros(n_frames, dtype=np.float64)
    period_s = SECONDS_PER_MINUTE / 150.0
    t = 0.12
    while t < duration_s:
        idx = round(t * rate)
        if 0 <= idx < n_frames:
            flux[idx] = 5.0
        t += period_s
    est = estimate_tempo_from_flux(flux)
    assert est.bpm == pytest.approx(150.0, abs=1.5)
    assert est.offset_s == pytest.approx(0.12, abs=0.05)
    assert est.confidence > 0.2


def test_extract_beat_audio_tokens_ssm_detects_boundary() -> None:
    rate = float(MERT_FRAME_RATE_HZ)
    bpm = [BpmPoint(time_beats=0.0, bpm=120.0)]
    total_beats = 32.0
    duration_s = total_beats * (SECONDS_PER_MINUTE / 120.0)
    n_frames = round(duration_s * rate)
    mid = n_frames // 2

    rng = np.random.default_rng(11)
    feat = np.zeros((n_frames, 16), dtype=np.float32)
    feat[:mid, :8] = 2.0 + rng.normal(0.0, 0.1, size=(mid, 8))
    feat[mid:, 8:] = 4.0 + rng.normal(0.0, 0.1, size=(n_frames - mid, 8))

    tokens = extract_beat_audio_tokens(feat, bpm, total_beats, subdivisions=4)
    assert tokens.pooled_mert.shape == (128, 16)
    assert tokens.kinematics.shape == (128, 4)

    ssm_nov = tokens.kinematics[:, 2]
    peak_idx = int(np.argmax(ssm_nov))
    assert abs(peak_idx - 64) <= 6
