"""RFC-0041 L1 75 Hz Onset 互相关对齐与漂移质检单元测试（无网络 / 无权重）。"""

from __future__ import annotations

import json

import numpy as np

from beatmorph.core.contracts import (
    MERT_SAMPLE_RATE_HZ,
    SUBDIVISIONS_PER_BEAT,
    ChartSource,
    NoteType,
)
from beatmorph.data.audio_align_qc import check_audio_chart_alignment
from beatmorph.data.parsers.rpejson import parse_rpejson
from tests.unit.data._helpers import build_rpe, note


def _beat(value: float) -> list[int]:
    whole = int(value // 1)
    return [whole, round((value - whole) * SUBDIVISIONS_PER_BEAT), SUBDIVISIONS_PER_BEAT]


def _make_click_waveform(beat_times_s: list[float], duration_s: float, sr: int) -> np.ndarray:
    """合成带清晰打击瞬态的测试波形（正弦脉冲包络 + 微弱底噪）。"""
    n_samples = round(duration_s * float(sr))
    rng = np.random.default_rng(42)
    wav = 0.002 * rng.standard_normal(n_samples)
    click_len = round(0.03 * float(sr))
    env = np.exp(-np.linspace(0.0, 6.0, click_len))
    carrier = np.sin(2.0 * np.pi * 1200.0 * np.arange(click_len) / float(sr))
    pulse = 0.9 * carrier * env
    for t_s in beat_times_s:
        idx = round(t_s * float(sr))
        if 0 <= idx < n_samples - click_len:
            wav[idx : idx + click_len] += pulse
    return wav.astype(np.float32)


def test_audio_align_qc_passes_on_offset_matched_and_flags_mismatched() -> None:
    """150ms offset 对齐通过质检；错移 +160ms 后精确检出负向 lag 并拒收。"""
    sr = int(MERT_SAMPLE_RATE_HZ)
    bpm = 120.0
    # Non-isochronous / syncopated rhythm so +/-0.5s lag has a unique aperiodic main peak
    beats = [
        0.5,
        1.0,
        1.25,
        2.0,
        2.75,
        3.0,
        3.5,
        4.25,
        4.5,
        5.5,
        6.0,
        6.25,
        7.25,
        8.0,
        8.5,
        8.75,
        9.5,
        10.25,
        11.0,
        11.75,
        12.0,
        13.0,
    ]
    chart_notes = [note(int(NoteType.TAP), _beat(b)) for b in beats]
    raw_matched = build_rpe(
        lines=[{"Name": "main", "notes": chart_notes}],
        bpm_list=[{"bpm": bpm, "startTime": [0, 0, 1]}],
        meta={"offset": 100.0},
        chart_time=8.0,
    )
    chart_matched = parse_rpejson(
        json.dumps(raw_matched).encode("utf-8"), ChartSource(sniff_evidence="unit")
    )

    # True audio hit time = t_chart + 0.100 (META.offset) + 0.050 (info.offset)
    true_audio_times = [b * 60.0 / bpm + 0.15 for b in beats]
    wav = _make_click_waveform(true_audio_times, duration_s=8.0, sr=sr)

    ok_res = check_audio_chart_alignment(wav, sr, chart_matched, info_offset_s=0.05)
    assert ok_res.passed is True
    assert abs(ok_res.lag_ms) <= 25.0
    assert ok_res.z_score >= 4.0

    # Inject a +160 ms bogus chart META.offset error -> chart predicts 160ms too late -> lag_ms ~= -160ms
    raw_bad = build_rpe(
        lines=[{"Name": "main", "notes": chart_notes}],
        bpm_list=[{"bpm": bpm, "startTime": [0, 0, 1]}],
        meta={"offset": 260.0},
        chart_time=8.0,
    )
    chart_bad = parse_rpejson(
        json.dumps(raw_bad).encode("utf-8"), ChartSource(sniff_evidence="unit")
    )
    bad_res = check_audio_chart_alignment(wav, sr, chart_bad, info_offset_s=0.05)
    assert bad_res.passed is False
    assert bad_res.reason == "audio_offset_mismatch"
    assert -200.0 < bad_res.lag_ms < -120.0
    assert bad_res.z_score >= 4.0
