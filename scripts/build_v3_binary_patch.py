"""构建 Volume-0（train/abf1595ff2734694 + val/7db14f478b103b8f）精准匹配筛法二进制补丁（<45 MB）。

设计红线：
1. 先将既有非音频元数据备份至 `data/processed/window_cache/_patches/_backup_v3_meta.tar.gz`；
2. 零字节触碰 `audio.npy` / `audio_min.npy` / `audio_scale.npy` / `audio_ptr.npy`（35.6 GB），
   每个 shard 的窗口槽位总数 `n_windows` 逐一冻结不变；
3. 按现有各 shard `meta.npy` 槽位的 `(row_index, window_index, tau_start_bins)`，用
   `CLEANING_VERSION=3` 与 Type-B `calibrated_phase_shift_bins` 重算稀疏计数、有效域与按需轨道；
4. 仅将变更的紧凑元数据压缩为 `.npy.gz` 打入 `patch_v3_to_v4.tar.gz`，生成后先做 2-shard 沙盒演练！
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import tarfile
import time
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch

from beatmorph.core.contracts import ChartFormat, ChartSource
from beatmorph.core.logging import get_logger, setup_logging
from beatmorph.data.cleaning import (
    CLEANING_VERSION,
    CleanChartResult,
    build_valid_domain_mask,
    clean_chart_for_training,
)
from beatmorph.data.dataset import (
    DatasetConfig,
    FeatureCacheMeta,
    PairRow,
    _effective_occlusion_ratio,
    _window_grid,
    _window_occlusion,
    _window_seed,
    _window_subchart,
    load_pairs,
)
from beatmorph.data.parsers.rpejson import parse_rpejson
from beatmorph.data.parsers.sniff import sniff_format_with_evidence
from beatmorph.data.pipeline.embed import feature_cache_paths
from beatmorph.data.tracks import line_tracks_at
from beatmorph.data.window_cache import (
    CACHE_MANIFEST_FILENAME,
    INDEX_FILENAME,
    WindowCacheIndex,
    _token_view,
    portable_window_cache_fingerprint,
    read_index,
)
from beatmorph.field.grid import TAU_GRID_DT, FieldGrid
from beatmorph.field.target import build_target

logger = get_logger("scripts.build_v3_binary_patch")

DEFAULT_TRAIN_VOL = "abf1595ff2734694"
DEFAULT_VAL_VOL = "7db14f478b103b8f"
MAX_PATCH_BYTES = 45 * 1024 * 1024

_NON_AUDIO_FILES: tuple[str, ...] = (
    "meta.npy",
    "counts_ptr.npy",
    "counts_idx.npy",
    "counts_val.npy",
    "valid_domain.npy",
    "occl_ptr.npy",
    "occl_tok.npy",
    "tracks_ptr.npy",
)


def _sha256_bytes(data: bytes) -> tuple[int, str]:
    return len(data), hashlib.sha256(data).hexdigest()


def _npy_bytes(arr: np.ndarray[Any, Any]) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def _backup_existing_metadata(
    cache_root: Path,
    volumes: Sequence[tuple[str, str]],
    backup_path: Path,
) -> Path:
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = backup_path.with_name(backup_path.name + ".tmp")
    with tarfile.open(tmp_path, "w:gz") as tf:
        for split, vol_name in volumes:
            vol_dir = cache_root / split / vol_name
            for fname in (INDEX_FILENAME, CACHE_MANIFEST_FILENAME):
                fp = vol_dir / fname
                if fp.is_file():
                    tf.add(fp, arcname=f"{split}/{vol_name}/{fname}")
            for sdir in sorted(vol_dir.glob("part-*")):
                if not sdir.is_dir():
                    continue
                for npy_name in _NON_AUDIO_FILES:
                    np_file = sdir / npy_name
                    if np_file.is_file():
                        tf.add(np_file, arcname=f"{split}/{vol_name}/{sdir.name}/{npy_name}")
    tmp_path.replace(backup_path)
    logger.info(
        "已备份原 Volume-0 非音频元数据至 %s（%.2f MB）",
        backup_path,
        backup_path.stat().st_size / (1024.0**2),
    )
    return backup_path


def _worker_patch_shards(  # noqa: PLR0912, PLR0915
    task: tuple[
        str,
        str,
        list[int],
        str,
        str,
        str,
        list[dict[str, Any]],
        dict[int, int],
        dict[str, Any],
    ],
) -> dict[str, Any]:
    (
        split,
        _vol_name,
        shard_ids,
        vol_dir_str,
        staging_vol_str,
        root_str,
        raw_rows,
        phase_shifts,
        idx_dict,
    ) = task
    vol_dir = Path(vol_dir_str)
    staging_vol = Path(staging_vol_str)
    data_root = Path(root_str)
    chart_dir = data_root / "charts"
    feature_dir = data_root / "features"
    index = WindowCacheIndex(**idx_dict)

    # 解析缓存（每 worker 轻量 LRU 避免占满内存）
    clean_cache: OrderedDict[int, CleanChartResult] = OrderedDict()
    grid_cache: OrderedDict[int, FieldGrid] = OrderedDict()

    def _get_cleaned_and_grid(row_i: int) -> tuple[CleanChartResult, FieldGrid]:
        if row_i in clean_cache:
            clean_cache.move_to_end(row_i)
            grid_cache.move_to_end(row_i)
            return clean_cache[row_i], grid_cache[row_i]
        row = raw_rows[row_i]
        cpath = chart_dir / str(row["chart_path"])
        payload = cpath.read_bytes()
        fmt, evidence = sniff_format_with_evidence(payload)
        assert fmt is ChartFormat.RPE
        src = ChartSource(
            chart_id=int(row["chart_id"]),
            format=fmt,
            sniff_evidence=evidence,
            chart_file=cpath.name,
        )
        raw_chart = parse_rpejson(payload, src, strict=False)
        cleaned = clean_chart_for_training(raw_chart)
        tau_end_s: float = cleaned.chart.duration_s()
        fkey = str(row["feature_key"])
        _, meta_p = feature_cache_paths(feature_dir, fkey)
        try:
            fmeta = FeatureCacheMeta.model_validate_json(meta_p.read_text(encoding="utf-8"))
            if fmeta.duration_s > 0.0:
                tau_end_s = min(tau_end_s, float(fmeta.duration_s))
        except (OSError, ValueError):
            pass
        grid = FieldGrid(x_bins=index.x_bins).for_chart(cleaned.chart, tau_end_s=tau_end_s)
        clean_cache[row_i] = cleaned
        grid_cache[row_i] = grid
        if len(clean_cache) > 6:
            ev_k, _ = clean_cache.popitem(last=False)
            grid_cache.pop(ev_k, None)
        return cleaned, grid

    static_cfg = DatasetConfig(
        manifest_path=data_root / "pairs_5800_v2.json",
        chart_dir=chart_dir,
        feature_dir=feature_dir,
        split=split,
        t_window=index.t_bins,
        x_bins=index.x_bins,
        occlusion_ratio=0.5,
        occlusion_schedule="fixed" if index.has_static_occlusion else "cosine",
        occlusion_granularity="event",
        clean_chart=True,
        world_space_tracks=True,
        allow_full_mask=True,
        seed=0,
    )

    updated_files: dict[str, tuple[int, str]] = {}
    excluded_rows: set[int] = set()
    tracks_changed_shards = 0
    occl_changed_shards = 0
    phase_updated_windows = 0

    for sid in shard_ids:
        sdir = vol_dir / f"part-{sid:06d}"
        out_sdir = staging_vol / f"part-{sid:06d}"
        out_sdir.mkdir(parents=True, exist_ok=True)

        old_meta = np.array(np.load(sdir / "meta.npy", mmap_mode="r"), dtype=np.float64, copy=True)
        old_cptr = np.asarray(np.load(sdir / "counts_ptr.npy", mmap_mode="r"), dtype=np.int64)
        old_cidx = np.asarray(np.load(sdir / "counts_idx.npy", mmap_mode="r"), dtype=np.int32)
        old_cval = np.asarray(np.load(sdir / "counts_val.npy", mmap_mode="r"), dtype=np.int16)
        old_tptr = np.asarray(np.load(sdir / "tracks_ptr.npy", mmap_mode="r"), dtype=np.int64)
        old_tracks = np.load(sdir / "tracks.npy", mmap_mode="r")
        old_optr = (
            np.asarray(np.load(sdir / "occl_ptr.npy", mmap_mode="r"), dtype=np.int64)
            if index.has_static_occlusion
            else None
        )
        old_otok = (
            np.asarray(np.load(sdir / "occl_tok.npy", mmap_mode="r"), dtype=np.int32)
            if index.has_static_occlusion
            else None
        )

        new_meta = old_meta.copy()
        new_cidx: list[int] = []
        new_cval: list[int] = []
        new_cptr: list[int] = [0]
        new_vdm: list[np.ndarray[Any, Any]] = []
        new_tracks_chunks: list[np.ndarray[Any, Any]] = []
        new_tptr: list[int] = [0]
        new_otok: list[int] = []
        new_optr: list[int] = [0]

        shard_tracks_changed = False
        shard_occl_changed = False
        n_win = int(old_meta.shape[0])

        for loc in range(n_win):
            k_old = int(old_meta[loc, 0])
            row_i = int(old_meta[loc, 6])
            win_i = int(old_meta[loc, 7])
            start_bin = int(old_meta[loc, 8])

            old_t_a, old_t_b = int(old_tptr[loc]), int(old_tptr[loc + 1])
            old_tr_slice = np.asarray(old_tracks[old_t_a:old_t_b], dtype=np.float32)

            try:
                cleaned, full_grid = _get_cleaned_and_grid(row_i)
                chart = cleaned.chart
                k_new = len(chart.lines)
            except ValueError:
                k_new = 0
                cleaned = None  # type: ignore[assignment]
                chart = None  # type: ignore[assignment]
                full_grid = None  # type: ignore[assignment]

            if k_new <= 0:
                excluded_rows.add(row_i)
                new_cptr.append(new_cptr[-1])
                new_vdm.append(np.zeros((k_old, index.t_bins), dtype=np.bool_))
                new_tracks_chunks.append(old_tr_slice)
                new_tptr.append(new_tptr[-1] + old_tr_slice.shape[0])
                if index.has_static_occlusion:
                    new_optr.append(new_optr[-1])
                continue

            tau_start = start_bin * TAU_GRID_DT
            w_grid = _window_grid(index.x_bins, index.t_bins, full_grid.bpm_points, tau_start)
            w_chart = _window_subchart(
                chart,
                full_grid,
                start_bin,
                index.t_bins,
                bpm_points=w_grid.bpm_points,
            )
            counts_np = np.ascontiguousarray(build_target(w_chart, w_grid).counts, dtype=np.int16)
            flat = counts_np.reshape(-1)
            nz = np.flatnonzero(flat)
            cidx_loc = nz.astype(np.int32)
            cval_loc = flat[nz].astype(np.int16)
            new_cidx.extend(cidx_loc.tolist())
            new_cval.extend(cval_loc.tolist())
            new_cptr.append(new_cptr[-1] + int(cidx_loc.size))

            vdm_t = build_valid_domain_mask(cleaned, w_grid, tau_start_beats=float(tau_start))
            vdm_np = vdm_t.numpy().astype(np.bool_)
            if vdm_np.shape != (k_new, index.t_bins):
                raise RuntimeError(
                    f"valid_domain 形状异常: {vdm_np.shape} vs ({k_new}, {index.t_bins})"
                )
            new_vdm.append(vdm_np)

            if k_new != k_old:
                shard_tracks_changed = True
                tr_t = line_tracks_at(
                    chart,
                    np.asarray(w_grid.tau_centers() + tau_start, dtype=np.float64),
                    world_space=True,
                )
                tr_np = tr_t.numpy().astype(np.float32)
                new_meta[loc, 0] = float(k_new)
                new_tracks_chunks.append(tr_np)
                new_tptr.append(new_tptr[-1] + int(tr_np.shape[0]))
            else:
                new_tracks_chunks.append(old_tr_slice)
                new_tptr.append(new_tptr[-1] + int(old_tr_slice.shape[0]))

            # Type-B 相位对齐（仅 train 改写 meta[:, 8]，不动音频切片）
            if split == "train":
                ps = phase_shifts.get(row_i, 0)
                if ps != 0:
                    new_meta[loc, 8] = float(start_bin - ps)
                    phase_updated_windows += 1

            if index.has_static_occlusion:
                assert old_optr is not None
                assert old_otok is not None
                ca0, cb0 = int(old_cptr[loc]), int(old_cptr[loc + 1])
                counts_same = (
                    cidx_loc.size == (cb0 - ca0)
                    and np.array_equal(cidx_loc, old_cidx[ca0:cb0])
                    and np.array_equal(cval_loc, old_cval[ca0:cb0])
                )
                oa0, ob0 = int(old_optr[loc]), int(old_optr[loc + 1])
                if counts_same:
                    otok_loc = old_otok[oa0:ob0]
                    new_otok.extend(otok_loc.tolist())
                    new_optr.append(new_optr[-1] + int(otok_loc.size))
                else:
                    shard_occl_changed = True
                    seed = _window_seed(static_cfg.seed, row_i, win_i)
                    ratio = _effective_occlusion_ratio(static_cfg, seed)
                    occ_t, _, _ = _window_occlusion(
                        torch.as_tensor(counts_np),
                        ratio=ratio,
                        seed=seed,
                        granularity="event",
                        allow_full_mask=True,
                    )
                    tok = _token_view(occ_t.numpy().astype(np.bool_), k=k_new, t_bins=index.t_bins)
                    otok_loc = np.flatnonzero(tok.reshape(-1)).astype(np.int32)
                    new_otok.extend(otok_loc.tolist())
                    new_optr.append(new_optr[-1] + int(otok_loc.size))

        def _emit(
            name: str,
            arr: np.ndarray[Any, Any],
            *,
            _sdir: Path = sdir,
            _out_sdir: Path = out_sdir,
        ) -> None:
            raw = _npy_bytes(arr)
            sz, sha = _sha256_bytes(raw)
            rel = f"{_sdir.name}/{name}"
            updated_files[rel] = (sz, sha)
            (_out_sdir / f"{name}.gz").write_bytes(gzip.compress(raw, compresslevel=6))

        _emit("meta.npy", new_meta.astype(np.float64))
        _emit("counts_ptr.npy", np.asarray(new_cptr, dtype=np.int64))
        _emit("counts_idx.npy", np.asarray(new_cidx, dtype=np.int32))
        _emit("counts_val.npy", np.asarray(new_cval, dtype=np.int16))
        vdm_cat = (
            np.concatenate(new_vdm, axis=0)
            if new_vdm
            else np.zeros((0, index.t_bins), dtype=np.bool_)
        )
        _emit("valid_domain.npy", np.packbits(vdm_cat.astype(np.uint8), axis=-1))

        if shard_tracks_changed:
            tracks_changed_shards += 1
            _emit("tracks_ptr.npy", np.asarray(new_tptr, dtype=np.int64))
            _emit("tracks.npy", np.concatenate(new_tracks_chunks, axis=0).astype(np.float32))
        if index.has_static_occlusion and shard_occl_changed:
            occl_changed_shards += 1
            _emit("occl_ptr.npy", np.asarray(new_optr, dtype=np.int64))
            _emit("occl_tok.npy", np.asarray(new_otok, dtype=np.int32))

    return {
        "updated_files": updated_files,
        "excluded_rows": sorted(excluded_rows),
        "tracks_changed_shards": tracks_changed_shards,
        "occl_changed_shards": occl_changed_shards,
        "phase_updated_windows": phase_updated_windows,
    }


def _patch_one_volume(
    *,
    split: str,
    vol_name: str,
    rows_raw: list[dict[str, Any]],
    rows_typed: list[PairRow],
    cache_root: Path,
    staging_root: Path,
    data_root: Path,
    jobs: int,
) -> dict[str, Any]:
    vol_dir = cache_root / split / vol_name
    old_index = read_index(vol_dir)
    if old_index is None:
        raise FileNotFoundError(f"无法读取 {vol_dir / INDEX_FILENAME}")
    old_manifest = json.loads((vol_dir / CACHE_MANIFEST_FILENAME).read_text(encoding="utf-8"))

    # 用更新后的 PairRow + CLEANING_VERSION=3 重算 portable_fingerprint
    tmp_cfg = DatasetConfig(
        manifest_path=data_root / "pairs_5800_v2.json",
        chart_dir=data_root / "charts",
        feature_dir=data_root / "features",
        split=split,
        t_window=old_index.t_bins,
        x_bins=old_index.x_bins,
        occlusion_ratio=0.5,
        occlusion_schedule="fixed" if old_index.has_static_occlusion else "cosine",
        occlusion_granularity="event",
        clean_chart=True,
        world_space_tracks=True,
        allow_full_mask=True,
        seed=0,
    )
    new_pfp = portable_window_cache_fingerprint(
        tmp_cfg,
        rows_typed,
        seed=0,
        has_static_occlusion=old_index.has_static_occlusion,
    )
    phase_shifts = {
        idx: int(r.get("calibrated_phase_shift_bins") or 0)
        for idx, r in enumerate(rows_raw)
        if int(r.get("calibrated_phase_shift_bins") or 0) != 0
    }

    idx_dict = {
        "split": old_index.split,
        "fingerprint": old_index.fingerprint,
        "portable_fingerprint": new_pfp,
        "n_windows": old_index.n_windows,
        "shard_windows": old_index.shard_windows,
        "t_bins": old_index.t_bins,
        "x_bins": old_index.x_bins,
        "sides": old_index.sides,
        "channels": old_index.channels,
        "feature_dim": old_index.feature_dim,
        "audio_dtype": old_index.audio_dtype,
        "audio_encoding": old_index.audio_encoding,
        "has_valid_domain": old_index.has_valid_domain,
        "valid_domain_packed": old_index.valid_domain_packed,
        "has_static_occlusion": old_index.has_static_occlusion,
        "cleaning_version": CLEANING_VERSION,
        "version": old_index.version,
    }

    staging_vol = staging_root / split / vol_name
    staging_vol.mkdir(parents=True, exist_ok=True)
    all_shards = list(range(old_index.n_shards))
    chunk = max(1, (len(all_shards) + jobs - 1) // jobs)
    tasks = [
        (
            split,
            vol_name,
            all_shards[i : i + chunk],
            str(vol_dir),
            str(staging_vol),
            str(data_root),
            rows_raw,
            phase_shifts,
            idx_dict,
        )
        for i in range(0, len(all_shards), chunk)
    ]

    merged_updates: dict[str, tuple[int, str]] = {}
    excluded_rows: set[int] = set()
    tracks_changed = 0
    occl_changed = 0
    phase_wins = 0

    logger.info("生成补丁 [%s/%s]：%d shards（%d 进程）...", split, vol_name, len(all_shards), jobs)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(_worker_patch_shards, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            merged_updates.update(res["updated_files"])
            excluded_rows.update(int(x) for x in res["excluded_rows"])
            tracks_changed += int(res["tracks_changed_shards"])
            occl_changed += int(res["occl_changed_shards"])
            phase_wins += int(res["phase_updated_windows"])

    # 继承未改动文件（35.6GB audio*.npy 与未变 tracks.npy）的原 SHA-256，替换重算文件的新 SHA-256
    new_files: list[dict[str, Any]] = []
    total_bytes = 0
    for entry in old_manifest["files"]:
        rel = str(entry["path"])
        if rel in merged_updates:
            sz, sha = merged_updates[rel]
        else:
            sz, sha = int(entry["size"]), str(entry["sha256"])
        total_bytes += sz
        new_files.append({"path": rel, "size": sz, "sha256": sha})

    new_manifest = {
        **old_manifest,
        "cleaning_version": CLEANING_VERSION,
        "portable_fingerprint": new_pfp,
        "total_bytes": total_bytes,
        "files": new_files,
    }
    (staging_vol / INDEX_FILENAME).write_text(
        json.dumps(idx_dict, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (staging_vol / CACHE_MANIFEST_FILENAME).write_text(
        json.dumps(new_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "补丁就绪 [%s/%s]：重写分片文件=%d | tracks变更shard=%d | occl变更shard=%d | "
        "Type-B相位窗口=%d | excluded_rows=%s",
        split,
        vol_name,
        len(merged_updates),
        tracks_changed,
        occl_changed,
        phase_wins,
        sorted(excluded_rows),
    )
    return {
        "split": split,
        "volume_dir": vol_name,
        "n_windows": int(old_index.n_windows),
        "n_shards": int(old_index.n_shards),
        "patched_files_count": len(merged_updates),
        "tracks_changed_shards": tracks_changed,
        "occl_changed_shards": occl_changed,
        "phase_updated_windows": phase_wins,
        "excluded_rows": sorted(excluded_rows),
    }


def _extract_sandbox_patch_subset(
    sandbox: Path, patch_path: Path, train_vol: str
) -> tuple[int, dict[str, tuple[int, str]]]:
    """仅解压沙盒前 2 shard 及清单并返回 `(补丁文件数, 期望文件校验表)`。"""
    patched_members = 0
    train_manifest: dict[str, tuple[int, str]] = {}
    prefix = f"train/{train_vol}/"
    keep_exact = (f"{prefix}{INDEX_FILENAME}", f"{prefix}{CACHE_MANIFEST_FILENAME}")
    keep_parts = (f"{prefix}part-000000/", f"{prefix}part-000001/")
    with tarfile.open(patch_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            rel = m.name.lstrip("./")
            if rel not in keep_exact and not rel.startswith(keep_parts):
                continue
            raw = tf.extractfile(m).read()  # type: ignore[union-attr]
            if rel == keep_exact[1]:
                mf_json = json.loads(raw.decode("utf-8"))
                train_manifest = {
                    str(e["path"]): (int(e["size"]), str(e["sha256"])) for e in mf_json["files"]
                }
            if rel.endswith(".npy.gz"):
                (sandbox / rel[:-3]).write_bytes(gzip.decompress(raw))
                patched_members += 1
            else:
                (sandbox / rel).write_bytes(raw)
    return patched_members, train_manifest


def _sandbox_dry_run(cache_root: Path, patch_path: Path, train_vol: str) -> None:
    """在临时目录拷贝 2 个真实 shard（硬链接 audio/tracks）干跑补丁解包与重构校验。"""
    from beatmorph.data.window_cache import WindowCacheReader

    sandbox = cache_root / "_patches" / f"_sandbox_{os.getpid()}"
    if sandbox.exists():
        shutil.rmtree(sandbox)
    try:
        src_vol = cache_root / "train" / train_vol
        dst_vol = sandbox / "train" / train_vol
        dst_vol.mkdir(parents=True, exist_ok=True)
        for fname in (INDEX_FILENAME, CACHE_MANIFEST_FILENAME):
            shutil.copy2(src_vol / fname, dst_vol / fname)
        link_names = (
            "audio.npy",
            "audio_min.npy",
            "audio_scale.npy",
            "audio_ptr.npy",
            "tracks.npy",
            "tracks_ptr.npy",
        )
        for sid in (0, 1):
            sdir = src_vol / f"part-{sid:06d}"
            ddir = dst_vol / f"part-{sid:06d}"
            ddir.mkdir(parents=True, exist_ok=True)
            for f in sdir.iterdir():
                if f.name in link_names:
                    try:
                        os.link(f, ddir / f.name)
                    except OSError:
                        shutil.copy2(f, ddir / f.name)
                else:
                    shutil.copy2(f, ddir / f.name)

        patched_members, manifest_expected = _extract_sandbox_patch_subset(
            sandbox, patch_path, train_vol
        )
        raw_idx = json.loads((dst_vol / INDEX_FILENAME).read_text(encoding="utf-8"))
        assert int(raw_idx["cleaning_version"]) == CLEANING_VERSION
        raw_idx["n_windows"] = min(int(raw_idx["n_windows"]), 2 * int(raw_idx["shard_windows"]))
        (dst_vol / INDEX_FILENAME).write_text(
            json.dumps(raw_idx, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        idx = read_index(dst_vol)
        assert idx is not None
        assert int(idx.cleaning_version) == CLEANING_VERSION
        for part_rel, exp in manifest_expected.items():
            if part_rel.startswith(("part-000000/", "part-000001/")):
                assert _sha256_bytes((dst_vol / part_rel).read_bytes()) == exp
        rows = load_pairs(cache_root.parent / "pairs_5800_v2.json", "train")[:2600]
        reader = WindowCacheReader(dst_vol, idx, rows, split="train")
        s0 = reader.sample(0, dynamic_cosine_seed=0, allow_full_mask=True, fast_sparse=True)
        s512 = reader.sample(512, dynamic_cosine_seed=1, allow_full_mask=True, fast_sparse=True)
        assert s0.valid_domain_mask is not None
        assert s0.sparse_counts_tok is not None
        assert s512.valid_domain_mask is not None
        logger.info(
            "沙盒 2-shard 干跑校验通过（验证 %d 个补丁文件 & PairSample 重建）", patched_members
        )
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_v3_binary_patch.py",
        description="构建 Volume-0 (<45 MB) CLEANING_VERSION=3 二进制筛法补丁",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--cache-root", type=Path, default=Path("data/processed/window_cache"))
    parser.add_argument("--train-vol", default=DEFAULT_TRAIN_VOL)
    parser.add_argument("--val-vol", default=DEFAULT_VAL_VOL)
    parser.add_argument("--jobs", type=int, default=min(20, os.cpu_count() or 8))
    parser.add_argument(
        "--sandbox-only",
        action="store_true",
        help="仅对已存在的 patch_v3_to_v4.tar.gz 运行 2-shard 沙盒干跑校验",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    setup_logging()
    started = time.perf_counter()
    args = build_parser().parse_args(argv)
    data_root: Path = args.data_root
    cache_root: Path = args.cache_root
    patches_dir = cache_root / "_patches"
    patch_path = patches_dir / "patch_v3_to_v4.tar.gz"
    if args.sandbox_only:
        _sandbox_dry_run(cache_root, patch_path, args.train_vol)
        return 0
    staging_root = patches_dir / "_staging_v4"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)

    pairs_5800 = json.loads((data_root / "pairs_5800_v2.json").read_text(encoding="utf-8"))
    train_raw = [dict(r) for r in pairs_5800["train"][:2600]]
    val_raw = [dict(r) for r in pairs_5800["val"]]
    train_typed = load_pairs(data_root / "pairs_5800_v2.json", "train")[:2600]
    val_typed = load_pairs(data_root / "pairs_5800_v2.json", "val")

    _backup_existing_metadata(
        cache_root,
        [("train", args.train_vol), ("val", args.val_vol)],
        patches_dir / "_backup_v3_meta.tar.gz",
    )

    jobs = max(1, int(args.jobs))
    val_summary = _patch_one_volume(
        split="val",
        vol_name=args.val_vol,
        rows_raw=val_raw,
        rows_typed=val_typed,
        cache_root=cache_root,
        staging_root=staging_root,
        data_root=data_root,
        jobs=min(jobs, 12),
    )
    train_summary = _patch_one_volume(
        split="train",
        vol_name=args.train_vol,
        rows_raw=train_raw,
        rows_typed=train_typed,
        cache_root=cache_root,
        staging_root=staging_root,
        data_root=data_root,
        jobs=jobs,
    )

    patch_meta = {
        "schema_version": 1,
        "cleaning_version": CLEANING_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "targets": [val_summary, train_summary],
    }
    patch_path = patches_dir / "patch_v3_to_v4.tar.gz"
    tmp_patch = patch_path.with_name(patch_path.name + ".tmp")
    with tarfile.open(tmp_patch, "w:gz") as tf:
        meta_bytes = (json.dumps(patch_meta, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        info = tarfile.TarInfo(name="_patch_meta.json")
        info.size = len(meta_bytes)
        tf.addfile(info, io.BytesIO(meta_bytes))
        for fpath in sorted(staging_root.rglob("*")):
            if fpath.is_file():
                rel = fpath.relative_to(staging_root).as_posix()
                tf.add(fpath, arcname=rel)
    tmp_patch.replace(patch_path)
    shutil.rmtree(staging_root, ignore_errors=True)

    size_bytes = patch_path.stat().st_size
    size_mb = size_bytes / (1024.0**2)
    logger.info(
        "补丁包已生成：%s（%.2f MB，耗时 %.1fs）",
        patch_path,
        size_mb,
        time.perf_counter() - started,
    )
    if size_bytes > MAX_PATCH_BYTES * 2:
        raise RuntimeError(f"补丁包体积 {size_mb:.2f} MB 异常超出上限，中止应用")

    _sandbox_dry_run(cache_root, patch_path, args.train_vol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
