"""多卷复合窗口缓存 `CompositeWindowCacheReader` 单元测试（RFC-0054 P0）。"""

from __future__ import annotations

import json
import pickle
from dataclasses import replace
from pathlib import Path

import pytest

from beatmorph.data.cleaning import CLEANING_VERSION
from beatmorph.data.dataset import ChartPairDataset, DatasetConfig
from beatmorph.data.window_build import build_window_cache
from beatmorph.data.window_cache import (
    VOLUMES_FILENAME,
    CompositeWindowCacheReader,
    WindowCacheError,
    open_composite_window_cache,
)
from tests.unit.data.test_dataset import _dataset, _spec
from tests.unit.data.test_window_cache import _assert_same_sample


def _write_manifest_subset(manifest_path: Path, payload: dict[str, object]) -> None:
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_two_volume_fixture(tmp_path: Path) -> tuple[DatasetConfig, Path, int]:
    specs = [_spec(), _spec(), _spec(), _spec()]
    base_ds = _dataset(tmp_path / "base", specs)
    base_cfg = base_ds.config
    raw_payload = json.loads(base_cfg.manifest_path.read_text(encoding="utf-8"))
    all_train = list(raw_payload["train"])
    assert len(all_train) == 4

    vol0_manifest = tmp_path / "pairs_vol0.json"
    vol1_manifest = tmp_path / "pairs_vol1.json"
    _write_manifest_subset(vol0_manifest, {**raw_payload, "train": all_train[:2]})
    _write_manifest_subset(vol1_manifest, {**raw_payload, "train": all_train[2:]})

    wc_root = tmp_path / "window_cache"
    cfg0 = replace(
        base_cfg,
        manifest_path=vol0_manifest,
        occlusion_schedule="cosine",
        occlusion_granularity="event",
        window_cache_audio_encoding="float32",
    )
    cfg1 = replace(cfg0, manifest_path=vol1_manifest)
    # 故意用 shard_windows=2，强制产生不满尾分片（与真实 Volume-0 part-000507 211 窗一致）
    rep0 = build_window_cache(cfg0, root=wc_root, seed=0, shard_windows=2, jobs=1)
    rep1 = build_window_cache(cfg1, root=wc_root, seed=0, shard_windows=2, jobs=1)

    volumes_payload = {
        "schema_version": 1,
        "split": "train",
        "cleaning_version": CLEANING_VERSION,
        "volumes": [
            {"dir": rep0.directory.name, "row_offset": 0, "n_rows": 2},
            {"dir": rep1.directory.name, "row_offset": 2, "n_rows": 2},
        ],
        "excluded_rows": [1],
    }
    (wc_root / "train" / VOLUMES_FILENAME).write_text(
        json.dumps(volumes_payload, indent=2),
        encoding="utf-8",
    )
    full_cfg = replace(
        cfg0,
        manifest_path=base_cfg.manifest_path,
        window_cache_dir=wc_root,
        window_cache_standalone=True,
    )
    return full_cfg, wc_root, rep0.n_windows + rep1.n_windows


def test_composite_reader_merges_partial_shards_excludes_rows_and_pickles(tmp_path: Path) -> None:
    full_cfg, wc_root, raw_total = _build_two_volume_fixture(tmp_path)
    ref_ds = ChartPairDataset(
        replace(full_cfg, window_cache_dir=None, window_cache_standalone=False)
    )
    comp_ds = ChartPairDataset(full_cfg)
    assert isinstance(comp_ds._window_cache, CompositeWindowCacheReader)

    ref_kept = [i for i in range(len(ref_ds)) if ref_ds[i].pair_index != 1]
    assert raw_total > len(comp_ds) == len(ref_kept)

    # 校验每个活跃窗口跨卷采样与排除行后的精确对应与逐位一致（含 pair_index 与动态 seed）
    for comp_i, ref_i in enumerate(ref_kept):
        s_ref = ref_ds[ref_i]
        s_comp = comp_ds[comp_i]
        _assert_same_sample(s_ref, s_comp, comp_i)
        assert comp_ds.window_event_count(comp_i) == ref_ds.window_event_count(ref_i)
        assert comp_ds.window_line_count(comp_i) == ref_ds.window_line_count(ref_i)

    # 校验 Windows spawn DataLoader 必需的 pickle 往返安全
    restored = pickle.loads(pickle.dumps(comp_ds._window_cache))
    assert len(restored) == len(comp_ds)
    _assert_same_sample(comp_ds[-1], restored.sample(len(restored) - 1, dynamic_cosine_seed=0), -1)

    # 校验 limit 截断仅挂载所需前缀卷
    limited_ds = ChartPairDataset(replace(full_cfg, limit=2))
    assert all(e[0] < 2 for e in limited_ds._window_cache.window_entries())  # type: ignore[union-attr]

    # fail-closed: 错误 cleaning_version 拒绝打开
    with pytest.raises(WindowCacheError):
        open_composite_window_cache(
            wc_root / "train",
            ref_ds.rows(),
            split="train",
            expected_cleaning_version=CLEANING_VERSION + 99,
        )


def test_composite_reader_sparse_fast_mode_matches_dense(tmp_path: Path) -> None:
    full_cfg, _, _ = _build_two_volume_fixture(tmp_path)
    ds_dense = ChartPairDataset(replace(full_cfg, fast_sparse_targets=False))
    ds_sparse = ChartPairDataset(replace(full_cfg, fast_sparse_targets=True, mixed_occlusion=True))
    assert len(ds_dense) == len(ds_sparse)
    for i in range(len(ds_sparse)):
        s_sp = ds_sparse[i]
        assert s_sp.counts is None
        assert s_sp.sparse_counts_tok is not None
        assert s_sp.token_occlusion is not None
        assert int(s_sp.sparse_counts_tok.sum()) == ds_dense.window_event_count(i)
