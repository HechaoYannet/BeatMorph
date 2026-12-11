"""RFC-0045 跨窗梯度累积与无偏裁剪单元测试（默认 CI，无权重、无 GPU）。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from beatmorph.generation.batch import FieldBatch
from beatmorph.infra.artifacts import RunArtifacts
from beatmorph.infra.checkpoint import ResumeMismatchError
from beatmorph.infra.config.loading import config_from_mapping
from beatmorph.infra.config.schema import ConfigError
from beatmorph.infra.smoke import SmokeBatchSource
from beatmorph.infra.train_loop import HISTORY_FILENAME, train

PROVENANCE = {
    "source": "fixtures",
    "query": "n/a",
    "fetched_at": "t",
    "purpose": "train",
    "script": "s",
    "script_version": "v1",
}
BASE = {
    "data": {
        "source": "synthetic",
        "max_samples": 4,
        "occlusion_ratio": 0.5,
        "k_max": 8,
        "provenance": PROVENANCE,
    },
    "model": {
        "d_model": 32,
        "n_heads": 2,
        "n_layers": 2,
        "window": 4,
        "global_period": 2,
        "k_max": 8,
        "audio_dim": 16,
    },
    "optim": {"lr": 1e-3, "batch_size": 1, "grad_accum_steps": 1, "max_steps": 3},
    "run": {"experiment": "accum-fixture", "save_every": 2, "keep_last": 2, "log_every": 1},
}


def _cfg(**optim_overrides: object):
    mapping = {key: dict(value) for key, value in BASE.items()}
    mapping["optim"].update(optim_overrides)  # type: ignore[arg-type]
    return config_from_mapping(mapping)


class _AlternatingTrackingSource:
    """包装 SmokeBatchSource：交替产出非空/空窗并记录微批抽样与 start_step。"""

    def __init__(self, inner: SmokeBatchSource) -> None:
        self._inner = inner
        self.draws = 0
        self.recorded_start_steps: list[int] = []

    def batch(self, *, masked: bool, samples: int | None = None, min_events: int = 0) -> FieldBatch:
        return self._inner.batch(masked=masked, samples=samples, min_events=min_events)

    def batches(
        self, *, start_step: int = 1, first: FieldBatch | None = None
    ) -> Iterator[FieldBatch]:
        self.recorded_start_steps.append(int(start_step))
        base = self._inner.batch(masked=True)
        assert base.counts is not None
        empty_batch = replace(base, counts=torch.zeros_like(base.counts))
        step_idx = 0
        if first is not None:
            self.draws += 1
            step_idx = 1
            yield first
        while True:
            self.draws += 1
            yield empty_batch if (step_idx % 2 == 1) else base
            step_idx += 1

    def describe(self) -> str:
        return self._inner.describe()

    def coverage(self) -> dict[str, float]:
        return self._inner.coverage()


def test_grad_accum_steps_schema_validation() -> None:
    """grad_accum_steps 默认 1，且 <= 0 时在配置校验阶段失败。"""
    default_cfg = config_from_mapping(
        {
            "data": dict(BASE["data"]),
            "model": dict(BASE["model"]),
        }
    )
    assert default_cfg.optim.grad_accum_steps == 1
    for bad in (0, -1):
        with pytest.raises(ConfigError, match="grad_accum_steps"):
            _cfg(grad_accum_steps=bad)


def test_grad_accum_consumes_m_microbatches_and_stratifies(tmp_path: Path) -> None:
    """grad_accum_steps=4 时 3 步消耗 12 个微批，合并输出空/非空窗分层指标与步时拆分。"""
    cfg = _cfg(grad_accum_steps=4, max_steps=3)
    src = _AlternatingTrackingSource(SmokeBatchSource(cfg, seed=0))
    art = RunArtifacts.create(runs_dir=tmp_path, experiment="accum", timestamp="T1")
    report = train(
        cfg,
        source=src,
        artifacts=art,
        data_rev="rev0",
        gates_green=True,
        device="cpu",
    )
    assert report.steps == 3
    # 1 (probe) + 11 subsequent = 12 micro-batches total across 3 optimizer steps
    assert src.draws == 12
    assert src.recorded_start_steps == [1]

    rows = [
        json.loads(line)
        for line in (art.logs / HISTORY_FILENAME).read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 3
    for row in rows:
        assert row["empty_share"] == pytest.approx(0.5)
        assert row["nonempty_share"] == pytest.approx(0.5)
        assert "loss_empty" in row
        assert "loss_nonempty_per_event" in row
        assert row["data_time_s"] + row["compute_time_s"] == pytest.approx(row["step_time_s"])


def test_grad_accum_resume_micro_step_and_fingerprint(tmp_path: Path) -> None:
    """续训按 (start_step - 1) * grad_accum_steps + 1 定位流游标，且改它拒绝续训。"""
    cfg1 = _cfg(grad_accum_steps=4, max_steps=2)
    src1 = _AlternatingTrackingSource(SmokeBatchSource(cfg1, seed=0))
    art = RunArtifacts.create(runs_dir=tmp_path, experiment="accum-resume", timestamp="T1")
    train(
        cfg1,
        source=src1,
        artifacts=art,
        data_rev="rev0",
        gates_green=True,
        device="cpu",
    )
    ckpt = art.checkpoints / "step-0000002.pt"
    assert ckpt.is_file()

    cfg2 = _cfg(grad_accum_steps=4, max_steps=4)
    src2 = _AlternatingTrackingSource(SmokeBatchSource(cfg2, seed=0))
    report2 = train(
        cfg2,
        source=src2,
        artifacts=art,
        data_rev="rev0",
        gates_green=True,
        device="cpu",
        resume_from=ckpt,
    )
    assert report2.resumed_step == 2
    assert report2.steps == 2
    # start_step=3, accum=4 -> start_micro_step = (3 - 1) * 4 + 1 = 9
    assert src2.recorded_start_steps == [9]
    assert src2.draws == 8

    cfg_mismatch = _cfg(grad_accum_steps=2, max_steps=4)
    with pytest.raises(ResumeMismatchError, match="grad_accum_steps"):
        train(
            cfg_mismatch,
            source=_AlternatingTrackingSource(SmokeBatchSource(cfg_mismatch, seed=0)),
            artifacts=art,
            data_rev="rev0",
            gates_green=True,
            device="cpu",
            resume_from=ckpt,
        )
