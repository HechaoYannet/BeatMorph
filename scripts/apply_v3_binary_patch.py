"""Volume-0 精准匹配筛法二进制补丁应用器（本地/云端共用，0 字节触碰 35.6 GB audio*.npy）。

用法：
    python scripts/apply_v3_binary_patch.py \
        --cache-root data/processed/window_cache \
        --patch data/processed/window_cache/_patches/patch_v3_to_v4.tar.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
    tmp.write_bytes(data)
    tmp.replace(target)


def apply_patch(
    *,
    cache_root: Path,
    patch_path: Path,
    verify_all: bool = False,
) -> dict[str, Any]:
    """将 `patch_v3_to_v4.tar.gz` 原子解包并校验写入 `cache_root`。"""
    started = time.perf_counter()
    if not patch_path.is_file():
        raise FileNotFoundError(f"补丁包不存在：{patch_path}")

    patched_files: dict[str, list[str]] = {}
    patch_meta: dict[str, Any] | None = None

    with tarfile.open(patch_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw_bytes = fobj.read()
            rel = member.name.lstrip("./")
            if rel == "_patch_meta.json":
                patch_meta = json.loads(raw_bytes.decode("utf-8"))
                continue
            if rel.endswith(".npy.gz"):
                out_rel = rel[:-3]
                if out_rel.endswith(
                    ("audio.npy", "audio_min.npy", "audio_scale.npy", "audio_ptr.npy")
                ):
                    raise RuntimeError(f"安全阻断：补丁禁止触碰音频文件 {out_rel}")
                out_path = cache_root / out_rel
                raw_npy = gzip.decompress(raw_bytes)
                _atomic_write_bytes(out_path, raw_npy)
                vol_key = "/".join(Path(out_rel).parts[:2])
                inner_rel = "/".join(Path(out_rel).parts[2:])
                patched_files.setdefault(vol_key, []).append(inner_rel)
            else:
                out_path = cache_root / rel
                _atomic_write_bytes(out_path, raw_bytes)

    if patch_meta is None:
        raise RuntimeError(f"补丁包缺少 _patch_meta.json：{patch_path}")

    summary: dict[str, Any] = {"volumes": [], "elapsed_s": 0.0}
    for tgt in patch_meta.get("targets", []):
        split = str(tgt["split"])
        vol_dir_name = str(tgt["volume_dir"])
        vol_key = f"{split}/{vol_dir_name}"
        vol_dir = cache_root / split / vol_dir_name
        index = json.loads((vol_dir / "index.json").read_text(encoding="utf-8"))
        manifest = json.loads((vol_dir / "cache_manifest.json").read_text(encoding="utf-8"))
        expected_map = {
            str(e["path"]): (int(e["size"]), str(e["sha256"])) for e in manifest["files"]
        }

        to_check = list(expected_map) if verify_all else sorted(set(patched_files.get(vol_key, ())))
        for inner_rel in to_check:
            exp_size, exp_sha = expected_map[inner_rel]
            fpath = vol_dir / inner_rel
            act_size, act_sha = _sha256_file(fpath)
            if act_size != exp_size or act_sha != exp_sha:
                raise RuntimeError(
                    f"补丁校验失败 {vol_key}/{inner_rel}: "
                    f"期望=({exp_size}, {exp_sha[:12]}) 实际=({act_size}, {act_sha[:12]})"
                )
        summary["volumes"].append(
            {
                "volume": vol_key,
                "cleaning_version": int(index["cleaning_version"]),
                "n_windows": int(index["n_windows"]),
                "patched_files": len(patched_files.get(vol_key, ())),
                "verified_files": len(to_check),
                "excluded_rows": tgt.get("excluded_rows", []),
            }
        )
    summary["elapsed_s"] = round(time.perf_counter() - started, 2)
    applied_meta_path = cache_root / "_patches" / "_applied_v4_meta.json"
    _atomic_write_bytes(
        applied_meta_path,
        (json.dumps(patch_meta, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apply_v3_binary_patch.py",
        description="原位应用 Volume-0 CLEANING_VERSION=3 精准二进制补丁（零改动音频）",
    )
    parser.add_argument("--cache-root", type=Path, default=Path("data/processed/window_cache"))
    parser.add_argument(
        "--patch",
        type=Path,
        default=Path("data/processed/window_cache/_patches/patch_v3_to_v4.tar.gz"),
    )
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help="额外逐字节复验全部未改动文件（含 35.6GB audio*.npy）的 SHA-256",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # 防磁盘遗留 .tmp 检查（只在失败重试时清理）
    for leftover in Path(args.cache_root).rglob("*.tmp.*"):
        shutil.rmtree(leftover, ignore_errors=True) if leftover.is_dir() else leftover.unlink(
            missing_ok=True
        )
    summary = apply_patch(
        cache_root=args.cache_root,
        patch_path=args.patch,
        verify_all=bool(args.verify_all),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
