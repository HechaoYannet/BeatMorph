"""RFC-0053 单元测试：按 epoch 混入动态遮盖种子、.pt 断点解析与无优化器快照再预热。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from beatmorph.cli.train import _open_resume_target
from beatmorph.data.dataset import mix_epoch_seed
from beatmorph.infra.artifacts import RunArtifacts
from beatmorph.infra.checkpoint import config_diff, config_fingerprint, save_checkpoint
from beatmorph.infra.config.loading import config_from_mapping
from beatmorph.infra.smoke import SmokeBatchSource
from beatmorph.infra.train_loop import (
    _WEIGHTS_ONLY_REWARMUP_STEPS,
    HISTORY_FILENAME,
    SlotTag,
    _scheduled_lr,
    _SlotTaggedDataset,
    model_from_config,
    train,
)

PROVENANCE = {
    "source": "fixtures",
    "query": "n/a",
    "fetched_at": "t",
    "purpose": "train",
    "script": "s",
    "script_version": "v1",
}


def _cfg(**overrides: object):
    mapping: dict[str, dict[str, object]] = {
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
        "optim": {
            "lr": 1e-3,
            "warmup_steps": 1,
            "batch_size": 1,
            "max_steps": 4,
            "val_every": 0,
        },
        "run": {"experiment": "remask-fixture", "save_every": 0, "log_every": 1},
    }
    for section, values in overrides.items():
        mapping.setdefault(section, {})
        mapping[section].update(values)  # type: ignore[arg-type]
    return config_from_mapping(mapping)


def test_mix_epoch_seed_identity_and_distinctness() -> None:
    assert mix_epoch_seed(0, 0) == 0
    assert mix_epoch_seed(42, 0) == 42
    assert mix_epoch_seed(42, -3) == 42
    derived = [mix_epoch_seed(0, ep) for ep in range(1, 33)]
    assert len(set(derived)) == 32
    assert all(0 <= value < (1 << 31) for value in derived)
    assert derived == [mix_epoch_seed(0, ep) for ep in range(1, 33)]


def test_slot_tagged_dataset_delegates_epoch_with_fallback() -> None:
    class _EpochAwareDataset:
        def __len__(self) -> int:
            return 10

        def __getitem__(self, index: int) -> tuple[str, int, int]:
            return ("getitem", index, 0)

        def sample_for_epoch(self, index: int, *, epoch: int = 0) -> tuple[str, int, int]:
            return ("epoch", index, epoch)

    class _PlainDataset:
        def __len__(self) -> int:
            return 10

        def __getitem__(self, index: int) -> tuple[str, int]:
            return ("plain", index)

    aware_ep0 = _SlotTaggedDataset(_EpochAwareDataset(), epoch=0)  # type: ignore[arg-type]
    assert aware_ep0[-1] == SlotTag(stop=0)
    assert aware_ep0[5] == ("getitem", 5, 0)

    aware_ep3 = _SlotTaggedDataset(_EpochAwareDataset(), epoch=3)  # type: ignore[arg-type]
    assert aware_ep3[-4] == SlotTag(stop=3)
    assert aware_ep3[5] == ("epoch", 5, 3)

    plain_ep3 = _SlotTaggedDataset(_PlainDataset(), epoch=3)  # type: ignore[arg-type]
    assert plain_ep3[5] == ("plain", 5)


def test_epoch_remask_ignored_in_resume_fingerprint() -> None:
    cfg_on = _cfg(data={"epoch_remask": True})
    cfg_off = _cfg(data={"epoch_remask": False})
    assert config_fingerprint(cfg_on) == config_fingerprint(cfg_off)
    assert config_diff({"data": {"epoch_remask": True}}, {"data": {"epoch_remask": False}}) == []


def test_open_resume_target_accepts_pt_file(tmp_path: Path) -> None:
    artifacts = RunArtifacts.create(runs_dir=tmp_path, experiment="exp", timestamp="run-a")
    ckpt = artifacts.checkpoints / "best.pt"
    ckpt.write_bytes(b"stub")
    opened, resolved = _open_resume_target(
        str(ckpt), runs_dir=tmp_path, experiment="exp", root=tmp_path
    )
    assert opened.root == artifacts.root
    assert resolved == ckpt


def test_weights_only_resume_applies_linear_lr_rewarmup(tmp_path: Path) -> None:
    cfg = _cfg()
    artifacts = RunArtifacts.create(runs_dir=tmp_path, experiment="remask-fixture", timestamp="T")
    source = SmokeBatchSource(cfg, seed=0, k_lines=2)
    sample = source.batch(masked=True, samples=1)
    model = model_from_config(cfg, sample.grid, seed=cfg.optim.seed)
    ckpt_path = artifacts.checkpoints / "step-0000001.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        cfg=cfg,
        step=1,
        data_rev="synthetic",
        git_rev="test",
        gates_green=True,
        optimizer=None,
    )
    report = train(
        cfg,
        source=source,
        artifacts=artifacts,
        data_rev="synthetic",
        gates_green=True,
        resume_from=ckpt_path,
    )
    assert report.resumed_step == 1
    assert report.steps == 3
    rows = [
        json.loads(line)
        for line in (artifacts.logs / HISTORY_FILENAME).read_text(encoding="utf-8").splitlines()
    ]
    by_step = {int(row["step"]): row for row in rows}
    assert sorted(by_step) == [2, 3, 4]
    for step_id, rewarm_idx in ((2, 1), (3, 2), (4, 3)):
        expected = _scheduled_lr(step_id, cfg.optim) * (
            float(rewarm_idx) / float(_WEIGHTS_ONLY_REWARMUP_STEPS)
        )
        assert float(by_step[step_id]["lr"]) == pytest.approx(expected, rel=1e-6)
