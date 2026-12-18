"""CPU 微型模型端到端零先验推理与 `.pez` 导出闭环测试（无权重 / 无 GPU）。"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
from beatmorph_liner.inference import (
    LinerInferenceConfig,
    export_zero_prior_artifacts,
    generate_zero_prior_chart,
)

from beatmorph.core.contracts import (
    MERT_DEFAULT_FEAT_DIM,
    MERT_FRAME_RATE_HZ,
    MERT_SAMPLE_RATE_HZ,
)
from beatmorph.data.phira.package import ChartPackage
from beatmorph.data.pipeline.embed import FeatureCacheMeta, save_feature_cache
from beatmorph.field.grid import FieldGrid
from beatmorph.infra.config.loading import config_from_mapping
from beatmorph.infra.train_loop import model_from_config

_PROVENANCE = {
    "source": "fixtures",
    "query": "n/a",
    "fetched_at": "t",
    "purpose": "train",
    "script": "s",
    "script_version": "v1",
}


def _write_test_wav(path: Path, duration_s: float) -> None:
    sr = int(MERT_SAMPLE_RATE_HZ)
    n_samples = round(duration_s * sr)
    pcm = np.zeros(n_samples, dtype=np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())


def test_zero_prior_inference_and_pez_export_on_cpu(tmp_path: Path) -> None:
    duration_s = 8.0
    n_frames = round(duration_s * float(MERT_FRAME_RATE_HZ))
    feat_dim = int(MERT_DEFAULT_FEAT_DIM)
    rng = np.random.default_rng(123)
    features = rng.normal(0.0, 0.25, size=(n_frames, feat_dim)).astype(np.float16)

    feat_npz = tmp_path / "song.npz"
    feat_meta = tmp_path / "song.meta.json"
    meta = FeatureCacheMeta(
        rate=float(MERT_FRAME_RATE_HZ),
        sample_rate=int(MERT_SAMPLE_RATE_HZ),
        layer=12,
        model_rev="m-a-p/MERT-v1-330M",
        duration_s=duration_s,
        original_sample_rate=int(MERT_SAMPLE_RATE_HZ),
        feat_dim=feat_dim,
        dtype="float16",
        adapter="none",
    )
    meta.verify(features)
    save_feature_cache(features, feat_npz, feat_meta, meta)

    wav_path = tmp_path / "song.wav"
    _write_test_wav(wav_path, duration_s)

    cfg_map: dict[str, Any] = {
        "data": {
            "source": "manifest",
            "manifest_path": str(tmp_path / "pairs.json"),
            "chart_dir": str(tmp_path / "charts"),
            "feature_dir": str(tmp_path / "features"),
            "occlusion_ratio": 0.5,
            "k_max": 16,
            "t_window": 48,
            "x_bins": 32,
            "world_space_tracks": True,
            "clean_chart": True,
            "provenance": _PROVENANCE,
        },
        "model": {
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 1,
            "window": 8,
            "global_period": 2,
            "k_max": 16,
            "audio_dim": feat_dim,
            "dropout": 0.0,
            "head": "factorized",
            "global_mode": "axial",
            "audio_align": True,
            "head_skip": False,
            "stage_routing": True,
            "spatial_channel_head": True,
            "audio_transients": True,
            "style_conditioning": True,
        },
        "optim": {"lr": 1e-3, "batch_size": 1, "max_steps": 2, "precision": "fp32", "seed": 0},
        "run": {"experiment": "liner-cpu-test", "save_every": 0, "log_every": 1},
    }
    cfg = config_from_mapping(cfg_map)
    grid = FieldGrid(x_bins=int(cfg.data.x_bins), t_bins=int(cfg.data.t_window))
    model = model_from_config(cfg, grid, seed=0).eval()

    infer_cfg = LinerInferenceConfig(
        difficulty=14.0,
        bpm=None,
        steps=2,
        device="cpu",
        precision="fp32",
        name="CpuSmokeSong",
        composer="UnitTester",
    )
    res = generate_zero_prior_chart(
        model,
        cfg,
        feature_path=feat_npz,
        feature_meta_path=feat_meta,
        audio_path=wav_path,
        infer_config=infer_cfg,
    )
    assert res.report.is_legal
    assert res.aborted is None
    assert len(res.working_template.lines) == 3
    assert len(res.final_chart.lines) > len(res.working_template.lines)

    out_dir = tmp_path / "exported"
    summary = export_zero_prior_artifacts(res, out_dir, audio_path=wav_path, pez_name="smoke.pez")
    assert summary["legal"] is True
    assert (out_dir / "chart.json").is_file()
    assert (out_dir / "program.dsl.txt").is_file()
    assert (out_dir / "liner_meta.json").is_file()
    pkg = ChartPackage.open(out_dir / "smoke.pez")
    assert pkg.info.name == "CpuSmokeSong"
