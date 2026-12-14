"""ModelScope 私有仓 RFC-0054 增量缓存与二进制补丁上传器（断点续传 + 流式压缩）。

用法：
    python scripts/upload_v4_incremental_ms.py --repo-id UnSultan/BeatMorph-Phira-3K-v1

上传优先级：
1. `v4_patch/patch_v3_to_v4.tar.gz`（Volume-0 原位二进制补丁，<45 MB）
2. `v4_patch/manifests_and_unpack_v4.tar.gz`（5.8K-v2 清单、volumes.json、apply 脚本与云端一键脚本）
3. `v4_ext2800/train_vol1_shards_XXXXXX_YYYYYY.tar`（每 5 shard 一包，非音频 .npy 流式 gzip，audio*.npy 裸存）
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import shutil
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from beatmorph.core.logging import get_logger, setup_logging
from beatmorph.data.window_cache import CACHE_MANIFEST_FILENAME, INDEX_FILENAME, VOLUMES_FILENAME
from scripts.upload_window_cache_ms import (
    check_auth,
    ensure_private_repo,
    resolve_modelscope_exe,
    upload_file_with_retry,
    upload_folder_with_retry,
)

logger = get_logger("scripts.upload_v4_incremental_ms")

DEFAULT_REPO_ID = "UnSultan/BeatMorph-Phira-3K-v1"
DEFAULT_DATA_ROOT = Path("data/processed")
DEFAULT_CACHE_ROOT = Path("data/processed/window_cache")

_AUDIO_RAW_NAMES: frozenset[str] = frozenset(
    {"audio.npy", "audio_min.npy", "audio_scale.npy", "audio_ptr.npy"}
)


def _build_cloud_upgrade_script(vol1_dir: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail

# RFC-0054 云端一键原位升级 Volume-0 + 流式解压 Volume-1（峰值额外空间 <1 GB）
# 用法: bash upgrade_and_unpack_v4.sh <download_dir> [repo_root]

DL_DIR="${{1:-/workspace/ms_v4_download}}"
REPO_ROOT="${{2:-$(pwd)}}"
CACHE_ROOT="$REPO_ROOT/data/processed/window_cache"

echo "[1/5] 解压清单与双卷挂载描述 -> $REPO_ROOT"
mkdir -p "$CACHE_ROOT/train/{vol1_dir}" "$CACHE_ROOT/val" "$CACHE_ROOT/_patches"
cp -f "$DL_DIR/v4_stage/data/processed/pairs_5800_v2.json" "$REPO_ROOT/data/processed/pairs_5800_v2.json"
cp -f "$DL_DIR/v4_stage/data/processed/curate_5800_report.json" "$REPO_ROOT/data/processed/curate_5800_report.json"
cp -f "$DL_DIR/v4_stage/data/processed/window_cache/train/volumes.json" "$CACHE_ROOT/train/volumes.json"
cp -f "$DL_DIR/v4_stage/data/processed/window_cache/val/volumes.json" "$CACHE_ROOT/val/volumes.json"
cp -f "$DL_DIR/v4_stage/data/processed/window_cache/train/{vol1_dir}/index.json" "$CACHE_ROOT/train/{vol1_dir}/index.json"
cp -f "$DL_DIR/v4_stage/data/processed/window_cache/train/{vol1_dir}/cache_manifest.json" "$CACHE_ROOT/train/{vol1_dir}/cache_manifest.json"

echo "[2/5] 原位应用 Volume-0 CLEANING_VERSION=3 精准二进制补丁（零改动 35.6 GB 音频）"
PATCH_TAR="$DL_DIR/v4_patch/patch_v3_to_v4.tar.gz"
python3 "$DL_DIR/v4_stage/scripts/apply_v3_binary_patch.py" --cache-root "$CACHE_ROOT" --patch "$PATCH_TAR"

echo "[3/5] 流式解包并还原 Volume-1 ({vol1_dir}) 压缩元数据（解一个删一个）"
for tar_f in $(ls -1 "$DL_DIR/v4_ext2800/"*.tar 2>/dev/null | sort); do
    echo "  解包 $tar_f ..."
    tar -xf "$tar_f" -C "$CACHE_ROOT"
    find "$CACHE_ROOT/train/{vol1_dir}" -name "*.npy.gz" -print0 | xargs -0 -P 8 -I {{}} gzip -df "{{}}"
    rm -f "$tar_f"
done

echo "[4/5] 核验当前磁盘空间："
df -h "$REPO_ROOT"

echo "[5/5] Volume-0 + Volume-1 双卷升级完成！可直接启动训练。"
"""


def _load_state(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload
        except (OSError, ValueError):
            pass
    return {"patch_uploaded": False, "manifests_uploaded": False, "uploaded_shards": []}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _discover_vol1(cache_root: Path) -> tuple[str, int]:
    volumes_path = cache_root / "train" / VOLUMES_FILENAME
    if not volumes_path.is_file():
        raise FileNotFoundError(f"未找到双卷清单 {volumes_path}，请先运行 build_ext2800_cache.py")
    volumes_data = json.loads(volumes_path.read_text(encoding="utf-8"))
    vols = list(volumes_data.get("volumes", []))
    if len(vols) < 2:
        raise RuntimeError(f"train/volumes.json 少于 2 个卷：{volumes_data}")
    vol1_dir = str(vols[1]["dir"])
    idx_path = cache_root / "train" / vol1_dir / INDEX_FILENAME
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    n_windows = int(idx_data["n_windows"])
    shard_windows = int(idx_data["shard_windows"])
    n_shards = (n_windows + shard_windows - 1) // shard_windows
    return vol1_dir, n_shards


def _upload_manifests_and_patch(
    *,
    exe: str,
    repo_id: str,
    data_root: Path,
    cache_root: Path,
    vol1_dir: str,
    staging_dir: Path,
    state: dict[str, Any],
    state_path: Path,
) -> None:
    patch_file = cache_root / "_patches" / "patch_v3_to_v4.tar.gz"
    if not patch_file.is_file():
        raise FileNotFoundError(f"Volume-0 二进制补丁缺失：{patch_file}")

    if not state.get("patch_uploaded"):
        logger.info(
            "上传 Volume-0 精准二进制补丁（%.2f MB）-> %s/v4_patch/patch_v3_to_v4.tar.gz",
            patch_file.stat().st_size / (1024.0**2),
            repo_id,
        )
        upload_file_with_retry(exe, repo_id, patch_file, "v4_patch/patch_v3_to_v4.tar.gz")
        state["patch_uploaded"] = True
        _save_state(state_path, state)

    if not state.get("manifests_uploaded"):
        bundle_path = staging_dir / "manifests_and_unpack_v4.tar.gz"
        tmp_bundle = bundle_path.with_name(bundle_path.name + ".tmp")
        files_to_pack: list[tuple[Path, str]] = [
            (data_root / "pairs_5800_v2.json", "v4_stage/data/processed/pairs_5800_v2.json"),
            (
                data_root / "curate_5800_report.json",
                "v4_stage/data/processed/curate_5800_report.json",
            ),
            (
                cache_root / "train" / VOLUMES_FILENAME,
                "v4_stage/data/processed/window_cache/train/volumes.json",
            ),
            (
                cache_root / "val" / VOLUMES_FILENAME,
                "v4_stage/data/processed/window_cache/val/volumes.json",
            ),
            (
                cache_root / "train" / vol1_dir / INDEX_FILENAME,
                f"v4_stage/data/processed/window_cache/train/{vol1_dir}/index.json",
            ),
            (
                cache_root / "train" / vol1_dir / CACHE_MANIFEST_FILENAME,
                f"v4_stage/data/processed/window_cache/train/{vol1_dir}/cache_manifest.json",
            ),
            (Path("scripts/apply_v3_binary_patch.py"), "v4_stage/scripts/apply_v3_binary_patch.py"),
        ]
        with tarfile.open(tmp_bundle, "w:gz") as tf:
            for src, arc in files_to_pack:
                if not src.is_file():
                    raise FileNotFoundError(f"清单包缺少必要文件：{src}")
                tf.add(src, arcname=arc)
            script_bytes = _build_cloud_upgrade_script(vol1_dir).encode("utf-8")
            info = tarfile.TarInfo(name="upgrade_and_unpack_v4.sh")
            info.size = len(script_bytes)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(script_bytes))
        tmp_bundle.replace(bundle_path)
        try:
            upload_file_with_retry(
                exe,
                repo_id,
                bundle_path,
                "v4_patch/manifests_and_unpack_v4.tar.gz",
            )
            state["manifests_uploaded"] = True
            _save_state(state_path, state)
        finally:
            bundle_path.unlink(missing_ok=True)


def _pack_vol1_tar(
    tar_path: Path,
    *,
    vol1_path: Path,
    vol1_name: str,
    shard_ids: Sequence[int],
) -> None:
    tmp_tar = tar_path.with_name(tar_path.name + ".tmp")
    with tarfile.open(tmp_tar, "w") as tf:
        for sid in shard_ids:
            sdir = vol1_path / f"part-{sid:06d}"
            for fpath in sorted(sdir.glob("*.npy")):
                if fpath.name in _AUDIO_RAW_NAMES:
                    tf.add(
                        fpath,
                        arcname=f"train/{vol1_name}/{sdir.name}/{fpath.name}",
                    )
                else:
                    gz_bytes = gzip.compress(fpath.read_bytes(), compresslevel=4)
                    info = tarfile.TarInfo(name=f"train/{vol1_name}/{sdir.name}/{fpath.name}.gz")
                    info.size = len(gz_bytes)
                    tf.addfile(info, io.BytesIO(gz_bytes))
    tmp_tar.replace(tar_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="upload_v4_incremental_ms.py",
        description="上传 Volume-0 二进制补丁与 Volume-1 流式压缩分片至私有 ModelScope 仓库",
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--shards-per-tar", type=int, default=5)
    parser.add_argument("--files-per-batch", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--modelscope-exe", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    exe = resolve_modelscope_exe(args.modelscope_exe)
    ok, msg = check_auth(exe)
    if not ok:
        logger.error("ModelScope 未登录：\n%s", msg)
        return 1
    ensure_private_repo(exe, str(args.repo_id))

    data_root: Path = args.data_root
    cache_root: Path = args.cache_root
    vol1_name, n_shards = _discover_vol1(cache_root)
    vol1_path = cache_root / "train" / vol1_name
    staging_dir = cache_root / "_ms_upload_staging" / "v4"
    staging_dir.mkdir(parents=True, exist_ok=True)
    state_path = cache_root / "_ms_upload_staging" / "upload_state_v4_ext2800.json"
    state = _load_state(state_path)

    _upload_manifests_and_patch(
        exe=exe,
        repo_id=str(args.repo_id),
        data_root=data_root,
        cache_root=cache_root,
        vol1_dir=vol1_name,
        staging_dir=staging_dir,
        state=state,
        state_path=state_path,
    )

    done_shards = {int(s) for s in state.get("uploaded_shards", [])}
    pending_shards = [sid for sid in range(n_shards) if sid not in done_shards]
    shards_per_tar = max(1, int(args.shards_per_tar))
    files_per_batch = max(1, int(args.files_per_batch))
    blocks = [
        pending_shards[i : i + shards_per_tar]
        for i in range(0, len(pending_shards), shards_per_tar)
    ]

    logger.info(
        "Volume-1 (%s) 增量上传就绪：已上传 %d / %d shards，待上传 %d shards (%d 个 tar 包)",
        vol1_name,
        len(done_shards),
        n_shards,
        len(pending_shards),
        len(blocks),
    )
    started = time.perf_counter()
    uploaded_mib = 0.0
    session_shards = 0

    for idx in range(0, len(blocks), files_per_batch):
        group = blocks[idx : idx + files_per_batch]
        batch_dir = staging_dir / f"batch_{group[0][0]:06d}_{group[-1][-1]:06d}"
        if batch_dir.exists():
            shutil.rmtree(batch_dir, ignore_errors=True)
        batch_dir.mkdir(parents=True, exist_ok=True)
        for blk in group:
            tar_name = f"train_vol1_shards_{blk[0]:06d}_{blk[-1]:06d}.tar"
            _pack_vol1_tar(
                batch_dir / tar_name,
                vol1_path=vol1_path,
                vol1_name=vol1_name,
                shard_ids=blk,
            )
        batch_mib, _ = upload_folder_with_retry(
            exe,
            str(args.repo_id),
            batch_dir,
            "v4_ext2800",
            max_workers=max(1, int(args.max_workers)),
        )
        shutil.rmtree(batch_dir, ignore_errors=True)
        for blk in group:
            done_shards.update(blk)
            session_shards += len(blk)
        state["uploaded_shards"] = sorted(done_shards)
        _save_state(state_path, state)

        uploaded_mib += batch_mib
        elapsed = max(time.perf_counter() - started, 1e-3)
        avg_mbps = (uploaded_mib * 8.0) / elapsed
        rem_shards = max(0, n_shards - len(done_shards))
        eta_min = (rem_shards * (elapsed / max(session_shards, 1))) / 60.0
        logger.info(
            "Volume-1 上传进度：%d / %d shards | 本轮已传 %.1f MiB | 均速 ~%.2f Mbps | 预计剩余 %.1f min",
            len(done_shards),
            n_shards,
            uploaded_mib,
            avg_mbps,
            eta_min,
        )

    logger.info("RFC-0054 全部补丁与 Volume-1 分片已上传至 %s！", args.repo_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
