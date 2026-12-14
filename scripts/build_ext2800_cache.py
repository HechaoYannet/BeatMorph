"""构建 Volume-1（+2,800 增量精选谱面）uint8_chan 窗口缓存并生成双卷 `volumes.json`（RFC-0054）。"""

from __future__ import annotations

import argparse
import json
import os
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from beatmorph.core.logging import get_logger, setup_logging
from beatmorph.data.cleaning import CLEANING_VERSION
from beatmorph.data.dataset import DatasetConfig
from beatmorph.data.window_build import build_window_cache
from beatmorph.data.window_cache import (
    DEFAULT_SHARD_WINDOWS,
    VOLUMES_FILENAME,
    read_index,
    write_cache_manifest,
)

logger = get_logger("scripts.build_ext2800_cache")

DEFAULT_VOL0_TRAIN = "abf1595ff2734694"
DEFAULT_VOL0_VAL = "7db14f478b103b8f"


def _apply_type_b_phase_shifts(vol_dir: Path, pairs_vol1: Path) -> int:
    """对 Volume-1 中命中 Type-B 亚拍常数偏移的行，原位更新对应 shard `meta.npy` 第 8 列。"""
    raw = json.loads(pairs_vol1.read_text(encoding="utf-8"))
    rows = raw["train"]
    shifts = {
        idx: int(r.get("calibrated_phase_shift_bins") or 0)
        for idx, r in enumerate(rows)
        if int(r.get("calibrated_phase_shift_bins") or 0) != 0
    }
    if not shifts:
        return 0
    index = read_index(vol_dir)
    assert index is not None
    updated_wins = 0
    for sdir in sorted(vol_dir.glob("part-*")):
        meta_path = sdir / "meta.npy"
        if not meta_path.is_file():
            continue
        meta = np.load(meta_path)
        changed = False
        for loc in range(int(meta.shape[0])):
            row_i = int(meta[loc, 6])
            ps = shifts.get(row_i, 0)
            if ps != 0:
                meta[loc, 8] = float(int(meta[loc, 8]) - ps)
                changed = True
                updated_wins += 1
        if changed:
            tmp = sdir / "meta.npy.tmp"
            with tmp.open("wb") as handle:
                np.save(handle, meta.astype(np.float64))
            tmp.replace(meta_path)
    if updated_wins > 0:
        write_cache_manifest(vol_dir, index)
    logger.info("Volume-1 Type-B 亚拍相位更新：%d 行 / %d 窗口", len(shifts), updated_wins)
    return updated_wins


def _load_excluded_rows(cache_root: Path) -> dict[str, list[int]]:
    meta_file = cache_root / "_patches" / "_applied_v4_meta.json"
    out: dict[str, list[int]] = {"train": [], "val": []}
    if meta_file.is_file():
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
    else:
        patch_tar = cache_root / "_patches" / "patch_v3_to_v4.tar.gz"
        if not patch_tar.is_file():
            return out
        with tarfile.open(patch_tar, "r:gz") as tf:
            fobj = tf.extractfile("_patch_meta.json")
            if fobj is None:
                return out
            payload = json.loads(fobj.read().decode("utf-8"))
    for tgt in payload.get("targets", []):
        sp = str(tgt["split"])
        out[sp] = [int(x) for x in tgt.get("excluded_rows", [])]
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_ext2800_cache.py",
        description="构建 Volume-1 (+2,800) uint8_chan 窗口缓存并写双卷 volumes.json",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--cache-root", type=Path, default=Path("data/processed/window_cache"))
    parser.add_argument(
        "--vol1-pairs", type=Path, default=Path("data/processed/pairs_ext2800_vol1.json")
    )
    parser.add_argument(
        "--full-pairs", type=Path, default=Path("data/processed/pairs_5800_v2.json")
    )
    parser.add_argument("--vol0-train", default=DEFAULT_VOL0_TRAIN)
    parser.add_argument("--vol0-val", default=DEFAULT_VOL0_VAL)
    parser.add_argument("--jobs", type=int, default=min(20, os.cpu_count() or 8))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    data_root: Path = args.data_root
    cache_root: Path = args.cache_root

    full_payload = json.loads(args.full_pairs.read_text(encoding="utf-8"))
    vol1_payload = json.loads(args.vol1_pairs.read_text(encoding="utf-8"))
    n_vol1 = len(vol1_payload["train"])
    n_full_train = len(full_payload["train"])
    n_vol0 = n_full_train - n_vol1
    assert n_vol0 == 2600, f"Volume-0 train 行数应为 2600，实际 {n_vol0}"
    assert n_vol1 == 2800, f"Volume-1 train 行数应为 2800，实际 {n_vol1}"

    cfg = DatasetConfig(
        manifest_path=args.vol1_pairs,
        chart_dir=data_root / "charts",
        feature_dir=data_root / "features",
        split="train",
        t_window=192,
        x_bins=128,
        k_max=128,
        occlusion_ratio=0.5,
        occlusion_schedule="cosine",
        occlusion_granularity="event",
        clean_chart=True,
        world_space_tracks=True,
        allow_full_mask=True,
        window_cache_audio_encoding="uint8_chan",
        index_jobs=max(1, int(args.jobs)),
        seed=0,
        chart_cache_size=2,
        feature_cache_size=2,
    )
    report = build_window_cache(
        cfg,
        root=cache_root,
        seed=0,
        shard_windows=DEFAULT_SHARD_WINDOWS,
        jobs=max(1, int(args.jobs)),
        audio_encoding="uint8_chan",
        store_static_occlusion=False,
    )
    logger.info("Volume-1 构建完成：%s", report.describe())
    _apply_type_b_phase_shifts(report.directory, args.vol1_pairs)

    vol0_dir = cache_root / "train" / args.vol0_train
    vol0_idx = read_index(vol0_dir)
    if vol0_idx is None:
        raise FileNotFoundError(f"未找到 Volume-0 train 索引：{vol0_dir}")
    vol1_idx = read_index(report.directory)
    if vol1_idx is None:
        raise FileNotFoundError(f"未找到 Volume-1 索引：{report.directory}")

    excluded = _load_excluded_rows(cache_root)
    train_volumes = {
        "schema_version": 1,
        "split": "train",
        "cleaning_version": CLEANING_VERSION,
        "volumes": [
            {"dir": args.vol0_train, "row_offset": 0, "n_rows": n_vol0},
            {"dir": report.directory.name, "row_offset": n_vol0, "n_rows": n_vol1},
        ],
        "excluded_rows": excluded["train"],
        "total_windows": int(vol0_idx.n_windows) + int(vol1_idx.n_windows),
    }
    (cache_root / "train" / VOLUMES_FILENAME).write_text(
        json.dumps(train_volumes, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    val_dir = cache_root / "val" / args.vol0_val
    val_idx = read_index(val_dir)
    if val_idx is None:
        raise FileNotFoundError(f"未找到 Volume-0 val 索引：{val_dir}")
    val_volumes = {
        "schema_version": 1,
        "split": "val",
        "cleaning_version": CLEANING_VERSION,
        "volumes": [
            {"dir": args.vol0_val, "row_offset": 0, "n_rows": len(full_payload["val"])},
        ],
        "excluded_rows": excluded["val"],
        "total_windows": int(val_idx.n_windows),
    }
    (cache_root / "val" / VOLUMES_FILENAME).write_text(
        json.dumps(val_volumes, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "已写入双卷挂载清单 train=%s（vol0=%d + vol1=%d = %d 窗）| val=%s（%d 窗）",
        report.directory.name,
        vol0_idx.n_windows,
        vol1_idx.n_windows,
        vol0_idx.n_windows + vol1_idx.n_windows,
        args.vol0_val,
        val_idx.n_windows,
    )
    summary: dict[str, Any] = {
        "vol1_dir": report.directory.name,
        "vol1_windows": int(vol1_idx.n_windows),
        "vol1_shards": int(vol1_idx.n_shards),
        "total_train_windows": int(vol0_idx.n_windows) + int(vol1_idx.n_windows),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
