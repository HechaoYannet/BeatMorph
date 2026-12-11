"""RFC-0041 L1 `prpr` 时钟对齐与 `ChartPairDataset` clean_chart / world_space 集成单测。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from beatmorph.core.contracts import (
    MERT_DEFAULT_FEAT_DIM,
    MERT_FRAME_RATE_HZ,
    MERT_SAMPLE_RATE_HZ,
    RPE_ALPHA_MAX,
    RPE_X_GRID_BINS,
    SUBDIVISIONS_PER_BEAT,
    ChartFormat,
    NoteType,
)
from beatmorph.data.dataset import (
    ChartPairDataset,
    DatasetConfig,
    _slice_audio,
    collate_field_batch,
)
from beatmorph.data.pipeline.embed import FeatureCacheMeta, feature_cache_paths, save_feature_cache
from tests.unit.data._helpers import build_rpe, keyframe, note

WINDOW: int = SUBDIVISIONS_PER_BEAT


def _beat(value: float) -> list[int]:
    whole = int(value // 1)
    return [whole, round((value - whole) * SUBDIVISIONS_PER_BEAT), SUBDIVISIONS_PER_BEAT]


def _write_feature_ramp(feature_dir: Path, key: str, n_frames: int, feat_dim: int) -> None:
    feature_dir.mkdir(parents=True, exist_ok=True)
    # 每一帧第 0 维存真实帧号，便于精确断言 offset 平移
    emb = np.zeros((n_frames, feat_dim), dtype=np.float32)
    emb[:, 0] = np.arange(n_frames, dtype=np.float32)
    npz_path, meta_path = feature_cache_paths(feature_dir, key)
    meta = FeatureCacheMeta(
        rate=float(MERT_FRAME_RATE_HZ),
        sample_rate=MERT_SAMPLE_RATE_HZ,
        layer=12,
        model_rev="unit-test",
        duration_s=float(n_frames) / float(MERT_FRAME_RATE_HZ),
        original_sample_rate=MERT_SAMPLE_RATE_HZ,
        feat_dim=feat_dim,
        dtype="float32",
        adapter="none",
    )
    save_feature_cache(emb, npz_path, meta_path, meta)


def test_slice_audio_applies_offset_with_preroll_and_g4_length() -> None:
    """`t_audio = t_chart + offset_s` 正负偏移皆补零保持精确 G4 帧数。"""
    bpm = 120.0
    from beatmorph.core.contracts import BpmPoint

    bpm_points = [BpmPoint(time_beats=0.0, bpm=bpm)]
    n_frames = round(10.0 * float(MERT_FRAME_RATE_HZ))
    emb = np.arange(n_frames, dtype=np.float32)[:, None]

    # +200ms 偏移：窗口 [1.0, 2.0) 秒（即 tau [2.0, 4.0) 拍 @ 120 BPM）应取帧 [1.2*rate, 2.2*rate)
    win_pos, start_pos, pad_pos = _slice_audio(emb, bpm_points, 2.0, 4.0, offset_s=0.2)
    expected_frames = round(1.0 * float(MERT_FRAME_RATE_HZ))
    assert win_pos.shape == (expected_frames, 1)
    assert start_pos == round(1.2 * float(MERT_FRAME_RATE_HZ))
    assert pad_pos == 0
    assert float(win_pos[0, 0]) == pytest.approx(float(start_pos))

    # -200ms 偏移于起点 [0.0, 1.0) 秒：前 0.2s（frame < 0）必须补零且总帧数仍为 expected_frames
    win_neg, start_neg, pad_neg = _slice_audio(emb, bpm_points, 0.0, 2.0, offset_s=-0.2)
    neg_shift = round(0.2 * float(MERT_FRAME_RATE_HZ))
    assert win_neg.shape == (expected_frames, 1)
    assert start_neg == -neg_shift
    assert pad_neg == neg_shift
    assert np.all(win_neg[:neg_shift, 0] == 0.0)
    assert float(win_neg[neg_shift, 0]) == 0.0  # 对应 emb[0]


def test_dataset_clean_chart_world_tracks_and_offset(tmp_path: Path) -> None:
    """ChartPairDataset 开启 clean_chart + world_space_tracks 后正确组装 FieldBatch 与 offset。"""
    chart_dir = tmp_path / "charts"
    feature_dir = tmp_path / "features"
    chart_dir.mkdir(parents=True, exist_ok=True)

    # 3 lines: parent (rot 90, no notes) + child (mixed hidden-zero kept + negative-alpha stripped)
    lines: list[dict[str, Any]] = [
        {
            "Name": "parent",
            "father": -1,
            "rotateWithFather": 1,
            "notes": [],
            "eventLayers": [
                {
                    "moveXEvents": [keyframe(_beat(0), _beat(8), 100.0, 100.0)],
                    "moveYEvents": [keyframe(_beat(0), _beat(8), 0.0, 0.0)],
                    "rotateEvents": [keyframe(_beat(0), _beat(8), 90.0, 90.0)],
                    "alphaEvents": [keyframe(_beat(0), _beat(8), RPE_ALPHA_MAX, RPE_ALPHA_MAX)],
                    "speedEvents": [keyframe(_beat(0), _beat(8), 10.0, 10.0)],
                },
            ],
        },
        {
            "Name": "child",
            "father": 0,
            "rotateWithFather": 1,
            "notes": [
                note(int(NoteType.TAP), _beat(0.25), position_x=0.0),
                note(int(NoteType.TAP), _beat(0.75), position_x=10.0),
                note(int(NoteType.TAP), _beat(1.50), position_x=20.0),
            ],
            "eventLayers": [
                {
                    "moveXEvents": [keyframe(_beat(0), _beat(8), 25.0, 25.0)],
                    "moveYEvents": [keyframe(_beat(0), _beat(8), 0.0, 0.0)],
                    "rotateEvents": [keyframe(_beat(0), _beat(8), 0.0, 0.0)],
                    "alphaEvents": [
                        keyframe(_beat(0), _beat(0.5), 0.0, 0.0),
                        keyframe(_beat(0.5), _beat(1.0), -20.0, -20.0),  # beat 0.75 stripped
                        keyframe(_beat(1.0), _beat(8.0), RPE_ALPHA_MAX, RPE_ALPHA_MAX),
                    ],
                    "speedEvents": [keyframe(_beat(0), _beat(8), 10.0, 10.0)],
                },
            ],
        },
        {
            "Name": "decor_leaf",
            "father": -1,
            "notes": [note(int(NoteType.TAP), _beat(0.5), is_fake=1)],
            "eventLayers": [{}],
        },
    ]
    raw_chart = build_rpe(
        lines=lines,
        bpm_list=[{"bpm": 120.0, "startTime": [0, 0, 1]}],
        meta={"offset": 120.0},
        chart_time=4.0,
    )
    (chart_dir / "1.json").write_text(json.dumps(raw_chart), encoding="utf-8")

    n_frames = round(5.0 * float(MERT_FRAME_RATE_HZ))
    _write_feature_ramp(feature_dir, "k1", n_frames, feat_dim=MERT_DEFAULT_FEAT_DIM)

    manifest = {
        "train": [
            {
                "chart_id": 1,
                "song_key": "s1|c1",
                "split": "train",
                "chart_path": "1.json",
                "feature_key": "k1",
                "difficulty": 14.0,
                "format": str(ChartFormat.RPE),
                "info_offset_s": 0.08,  # total offset = 0.12 + 0.08 = 0.20s
            }
        ],
        "val": [],
        "test": [],
    }
    manifest_path = tmp_path / "pairs.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    ds = ChartPairDataset(
        DatasetConfig(
            manifest_path=manifest_path,
            chart_dir=chart_dir,
            feature_dir=feature_dir,
            t_window=WINDOW * 2,  # 2 beats = 1s @ 120 BPM
            split="train",
            x_bins=RPE_X_GRID_BINS,
            clean_chart=True,
            world_space_tracks=True,
            occlusion_schedule="cosine",
            allow_full_mask=True,
            index_cache=False,
        )
    )
    assert len(ds) >= 1
    sample = ds[0]
    assert sample.valid_domain_mask is not None
    assert sample.valid_domain_mask.shape == (2, WINDOW * 2)
    # Line 0 is driver-only parent -> all False
    assert not bool(sample.valid_domain_mask[0].any())
    # Child (line 1) world-space y includes parent rotate(90) * local move_x(25) = +25
    assert float(sample.line_tracks[1, 0, 0]) == pytest.approx(100.0, abs=1e-4)
    assert float(sample.line_tracks[1, 0, 1]) == pytest.approx(25.0, abs=1e-4)
    # Audio frame shifted by +0.20s * MERT_FRAME_RATE_HZ
    expected_shift = round(0.20 * float(MERT_FRAME_RATE_HZ))
    assert sample.audio_frame_start == expected_shift
    assert float(sample.audio_emb[0, 0]) == pytest.approx(float(expected_shift))

    batch = collate_field_batch([sample])
    assert batch.valid_domain_mask is not None
    assert batch.tau_start_bins is not None
    assert batch.valid_domain_mask.dtype == torch.bool
