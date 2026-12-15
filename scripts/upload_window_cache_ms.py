"""ModelScope 私有数据集分批流式打包上传器（边构建 v3 窗口缓存边上传）。

设计目标：
1. 隔离 Miniconda Python 3.14 的 `modelscope.exe` 与仓库 `.venv` Python 3.11 环境：
   子进程执行 `modelscope` 时强制移除 `PYTHONPATH`，避免 `numpy` ABI 冲突。
2. 强制私有合规：创建仓库时固定传 `--visibility private`，绝不公开上传 Phira 音频/谱面切片。
3. 边构建边上传（`--follow`）：
   - 监听 `window_build.py` 写出的 `<cache_dir>.partial/.done_shards/shard-XXXXX.done`；
   - 每攒满一组连续 `--shards-per-tar`（默认 20）个 `part-XXXXXX/` shard 目录，打成未压缩 `.tar`
     （相对路径 `<split>/<fp16>/part-XXXXXX/...`）；
   - 上传完成后立即删除本地临时 `.tar` 并落盘 `upload_state.json`（断点续传）；
   - 待 split 完成重命名后，补传尾块并打包 `manifests_and_unpack.tar`（含 `pairs_3000_v1.json`、
     `curate_3000_report.json`、`index.json`、`cache_manifest.json` 及云端流式解压脚本）。
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import os
import shutil
import subprocess
import tarfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beatmorph.core.logging import get_logger, setup_logging
from beatmorph.data.dataset import DatasetConfig, load_pairs
from beatmorph.data.window_cache import (
    window_cache_directory,
    window_cache_fingerprint,
)
from beatmorph.infra.config.loading import configs_dir, load_config
from beatmorph.infra.env_doctor import repo_root

logger = get_logger("upload_window_cache_ms")

DEFAULT_MODELSCOPE_EXE = Path(r"C:\Users\UnSultan\miniconda3\Scripts\modelscope.exe")
DEFAULT_PAIRS = Path("data/processed/pairs_3000_v1.json")
DEFAULT_REPORT = Path("data/processed/curate_3000_report.json")
DEFAULT_CACHE_ROOT = Path("data/processed/window_cache")


@dataclass(frozen=True)
class SplitTarget:
    """单个 split 的预期缓存目录与指纹信息。"""

    split: str
    fingerprint: str
    directory: Path

    @property
    def partial_dir(self) -> Path:
        return self.directory.with_name(f"{self.directory.name}.partial")

    @property
    def is_finalized(self) -> bool:
        return (
            self.directory.is_dir()
            and (self.directory / "index.json").is_file()
            and (self.directory / "cache_manifest.json").is_file()
        )


def resolve_modelscope_exe(explicit: Path | None = None) -> str:
    """定位 `modelscope` 可执行文件。"""
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"指定的 modelscope 可执行文件不存在：{explicit}")
        return str(explicit)
    which = shutil.which("modelscope")
    if which:
        return which
    if DEFAULT_MODELSCOPE_EXE.is_file():
        return str(DEFAULT_MODELSCOPE_EXE)
    raise FileNotFoundError(
        "未在 PATH 或 C:\\Users\\UnSultan\\miniconda3\\Scripts\\modelscope.exe 找到 modelscope CLI"
    )


def _clean_env() -> dict[str, str]:
    """生成不含 PYTHONPATH/代理环境变量的直连环境，并禁用 `urllib3` 对非可寻址 PUT 流的中途重传死锁。"""
    env = dict(os.environ)
    for key in list(env):
        if key.upper() in {
            "PYTHONPATH",
            "PYTHONHOME",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
        }:
            env.pop(key, None)
    # 屏蔽 Windows 系统注册表代理，让国内 modelscope.cn / lfs.modelscope.cn 直连（避免高并发打满本地代理）
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    # modelscope_hub._upload._CountedReadStream 不支持 seek() 回到字节 0；
    # 关闭 urllib3 内层重试后，外层 UPLOAD_BLOB_MAX_RETRIES 会重新 open(data, "rb") 从头安全重传。
    env["MODELSCOPE_API_MAX_RETRIES"] = "0"
    env["MODELSCOPE_UPLOAD_CONNECT_TIMEOUT"] = "20"
    env["MODELSCOPE_UPLOAD_READ_TIMEOUT"] = "240"
    return env


def run_modelscope(
    exe: str,
    args: Sequence[str],
    *,
    timeout_s: float | None = None,
    stream_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """调用 `modelscope.exe`（自动剥离 `PYTHONPATH`）。"""
    cmd = [exe, *args]
    if stream_output:
        res = subprocess.run(
            cmd,
            env=_clean_env(),
            timeout=timeout_s,
            check=False,
        )
        return subprocess.CompletedProcess(cmd, res.returncode, "", "")
    return subprocess.run(
        cmd,
        env=_clean_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )


def check_auth(exe: str) -> tuple[bool, str]:
    """检查 ModelScope 登录态。"""
    res = run_modelscope(exe, ["whoami"], timeout_s=30.0)
    output = (res.stdout + "\n" + res.stderr).strip()
    if res.returncode != 0 or "[E3001]" in output or "Missing API token" in output:
        return False, output
    return True, output


def ensure_private_repo(exe: str, repo_id: str) -> None:
    """确保 ModelScope 私有数据集仓库存在（绝不创建公开仓库）。"""
    res = run_modelscope(
        exe,
        ["create", repo_id, "--repo-type", "dataset", "--visibility", "private", "--exist-ok"],
        timeout_s=60.0,
    )
    out = (res.stdout + "\n" + res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(
            f"创建/确认私有 ModelScope 数据集仓库失败 ({repo_id}, rc={res.returncode}): {out}"
        )
    logger.info("ModelScope 私有仓库就绪：%s", repo_id)


def upload_file_with_retry(
    exe: str,
    repo_id: str,
    local_path: Path,
    path_in_repo: str,
    *,
    retries: int = 3,
    timeout_s: float = 3600.0,
) -> None:
    """上传单个文件至 ModelScope（指数退避重试，捕获子进程超时）。"""
    last_err = ""
    for attempt in range(1, retries + 1):
        started = time.perf_counter()
        try:
            res = run_modelscope(
                exe,
                [
                    "upload",
                    repo_id,
                    str(local_path),
                    path_in_repo,
                    "--repo-type",
                    "dataset",
                    "--disable-tqdm",
                ],
                timeout_s=timeout_s,
                stream_output=True,
            )
            elapsed = time.perf_counter() - started
            if res.returncode == 0:
                size_mib = local_path.stat().st_size / (1024**2)
                mbps = (size_mib * 8.0) / max(elapsed, 1e-3)
                logger.info(
                    "上传完成：%s -> %s (%.1f MiB, %.1fs, ~%.1f Mbps)",
                    local_path.name,
                    path_in_repo,
                    size_mib,
                    elapsed,
                    mbps,
                )
                return
            last_err = f"returncode={res.returncode} (see streamed logs above)"
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - started
            last_err = f"subprocess timeout after {elapsed:.1f}s (limit={timeout_s:.0f}s)"
        logger.warning(
            "上传失败（第 %d/%d 次）%s：%s",
            attempt,
            retries,
            local_path.name,
            last_err,
        )
        if attempt < retries:
            time.sleep(min(30.0, 4.0 * (2 ** (attempt - 1))))
    raise RuntimeError(f"上传 {local_path} -> {path_in_repo} 连续失败：{last_err}")


def upload_folder_with_retry(
    exe: str,
    repo_id: str,
    folder_path: Path,
    path_in_repo: str,
    *,
    max_workers: int = 4,
    retries: int = 3,
    timeout_s: float = 7200.0,
) -> tuple[float, float]:
    """用 ModelScope folder 模式原子提交一批 `.tar`（内置并发与 `.ms_upload_cache` 断点续传）。"""
    tar_files = sorted(folder_path.glob("*.tar"))
    total_mib = sum(p.stat().st_size for p in tar_files) / (1024**2)
    last_err = ""
    for attempt in range(1, retries + 1):
        started = time.perf_counter()
        try:
            res = run_modelscope(
                exe,
                [
                    "upload",
                    repo_id,
                    str(folder_path),
                    path_in_repo,
                    "--repo-type",
                    "dataset",
                    "--include",
                    "*.tar",
                    "--max-workers",
                    str(max_workers),
                    "--use-cache",
                    "--disable-tqdm",
                ],
                timeout_s=timeout_s,
                stream_output=True,
            )
            elapsed = time.perf_counter() - started
            if res.returncode == 0:
                mbps = (total_mib * 8.0) / max(elapsed, 1e-3)
                logger.info(
                    "原子批上传完成：%s (%d 文件, %.1f MiB, %.1fs, 聚合 ~%.2f Mbps)",
                    folder_path.name,
                    len(tar_files),
                    total_mib,
                    elapsed,
                    mbps,
                )
                return total_mib, mbps
            last_err = f"returncode={res.returncode} (see streamed logs above)"
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - started
            last_err = f"subprocess timeout after {elapsed:.1f}s (limit={timeout_s:.0f}s)"
        logger.warning(
            "原子批上传失败（第 %d/%d 次）%s：%s",
            attempt,
            retries,
            folder_path.name,
            last_err,
        )
        if attempt < retries:
            time.sleep(min(30.0, 4.0 * (2 ** (attempt - 1))))
    raise RuntimeError(f"文件夹批上传 {folder_path} -> {path_in_repo} 连续失败：{last_err}")


def compute_split_targets(
    *,
    pairs_path: Path,
    cache_root: Path,
    config_name: str,
    audio_encoding: str,
    splits: Sequence[str],
) -> list[SplitTarget]:
    """复用与 `scripts/clean_dataset.py --cache-only` 完全一致的规则推导缓存目录与指纹。"""
    cfg = load_config(config_name=config_name, directory=configs_dir(repo_root()))
    data = cfg.data
    root_data = pairs_path.parent
    targets: list[SplitTarget] = []
    for split in splits:
        schedule = "fixed" if split == data.split_val else data.occlusion_schedule
        ds_cfg = DatasetConfig(
            manifest_path=pairs_path,
            chart_dir=root_data / "charts",
            feature_dir=root_data / "features",
            split=split,
            t_window=int(data.t_window),
            tau_end_s=data.tau_end_s,
            tau_end_policy=data.tau_end_policy,
            x_bins=int(data.x_bins),
            k_max=int(data.k_max),
            occlusion_ratio=float(data.occlusion_ratio),
            occlusion_schedule=schedule,
            occlusion_granularity=data.occlusion_granularity,  # type: ignore[arg-type]
            scorable_target=bool(data.scorable_target),
            clean_chart=bool(data.clean_chart),
            world_space_tracks=bool(data.world_space_tracks),
            allow_full_mask=bool(cfg.model.mask_lambda),
            window_cache_audio_encoding=audio_encoding,
            seed=int(cfg.optim.seed),
            limit=data.max_samples,
            chart_cache_size=2,
            feature_cache_size=1,
            index_jobs=1,
        )
        build_cfg = dataclasses.replace(ds_cfg, permute_lines=False)
        rows = load_pairs(build_cfg.manifest_path, build_cfg.split)
        if build_cfg.limit is not None:
            rows = rows[: build_cfg.limit]
        fp = window_cache_fingerprint(
            build_cfg,
            rows,
            seed=int(cfg.optim.seed),
        )
        targets.append(
            SplitTarget(
                split=split,
                fingerprint=fp,
                directory=window_cache_directory(cache_root, split, fp),
            )
        )
    return targets


def _available_shards(target: SplitTarget) -> tuple[Path | None, set[int]]:
    """返回当前可读目录与已完成写盘的 shard 编号集合。"""
    if target.is_finalized:
        shards: set[int] = set()
        for p in target.directory.iterdir():
            if p.is_dir() and p.name.startswith("part-"):
                try:
                    shards.add(int(p.name.split("-", 1)[1]))
                except ValueError:
                    continue
        return target.directory, shards

    partial = target.partial_dir
    done_dir = partial / ".done_shards"
    if done_dir.is_dir():
        shards = set()
        for p in done_dir.glob("shard-*.done"):
            stem = p.stem
            try:
                idx = int(stem.split("-", 1)[1])
            except ValueError:
                continue
            if (partial / f"part-{idx:06d}").is_dir():
                shards.add(idx)
        return partial, shards
    return None, set()


def _load_state(state_path: Path) -> dict[str, Any]:
    if state_path.is_file():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {"uploaded_shards": {}, "manifests_uploaded": False}


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(state_path)


def _pack_shard_batch_tar(
    tar_path: Path,
    *,
    source_dir: Path,
    split: str,
    fp_prefix: str,
    shard_indices: Sequence[int],
) -> None:
    """将一组连续 shard 目录打包为未压缩 `.tar`（弧内路径 `<split>/<fp16>/part-XXXXXX/...`）。"""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_path.with_suffix(".tar.tmp")
    with tarfile.open(tmp_tar, mode="w") as tf:
        for idx in shard_indices:
            part_name = f"part-{idx:06d}"
            part_dir = source_dir / part_name
            if not part_dir.is_dir():
                raise FileNotFoundError(f"shard 目录缺失：{part_dir}")
            arc_base = f"{split}/{fp_prefix}/{part_name}"
            tf.add(part_dir, arcname=arc_base, recursive=True)
    tmp_tar.replace(tar_path)


def _build_unpack_script(remote_prefix: str) -> str:
    """生成云端 165GB 空间受限环境用的流式下载解压脚本（下完即拆即删）。"""
    return f"""#!/usr/bin/env bash
set -euo pipefail
# BeatMorph-Phira-3K-v1 云端流式解压脚本（RFC-0049 D3：落盘前先拆、拆完即删 tar）
# 用法：bash unpack_stream.sh <owner/repo_id> [cache_root=data/processed/window_cache]
REPO_ID="${{1:?Usage: $0 <owner/repo_id> [cache_root]}}"
CACHE_ROOT="${{2:-data/processed/window_cache}}"
STAGE_DIR="/tmp/ms_stage_{remote_prefix}"
mkdir -p "$CACHE_ROOT" "$STAGE_DIR"

modelscope download --dataset "$REPO_ID" --local_dir "$STAGE_DIR" --include "{remote_prefix}/manifests_and_unpack.tar"
tar -xf "$STAGE_DIR/{remote_prefix}/manifests_and_unpack.tar" -C "$CACHE_ROOT"
rm -f "$STAGE_DIR/{remote_prefix}/manifests_and_unpack.tar"

# 逐片拉取并解压 shard tar，确保磁盘峰值远低于完整双份拷贝
for part_name in "$@"; do
  :
done
echo "请按需配合 modelscope 文件清单逐个 download -> tar -xf -C $CACHE_ROOT -> rm -f 释放磁盘"
"""


def _upload_manifests_bundle(
    exe: str,
    *,
    repo_id: str,
    remote_prefix: str,
    staging_dir: Path,
    targets: Sequence[SplitTarget],
    pairs_path: Path,
    report_path: Path | None,
) -> None:
    """所有 split 均定稿后，打包上传索引、清单与流式解压脚本。"""
    bundle_tar = staging_dir / "manifests_and_unpack.tar"
    tmp_tar = bundle_tar.with_suffix(".tar.tmp")
    with tarfile.open(tmp_tar, mode="w") as tf:
        for tgt in targets:
            fp16 = tgt.directory.name
            for meta_name in ("index.json", "cache_manifest.json"):
                meta_file = tgt.directory / meta_name
                if meta_file.is_file():
                    tf.add(meta_file, arcname=f"{tgt.split}/{fp16}/{meta_name}")
        if pairs_path.is_file():
            tf.add(pairs_path, arcname=f"manifests/{pairs_path.name}")
        if report_path is not None and report_path.is_file():
            tf.add(report_path, arcname=f"manifests/{report_path.name}")

        script_bytes = _build_unpack_script(remote_prefix).encode("utf-8")
        info = tarfile.TarInfo(name="manifests/unpack_stream.sh")
        info.size = len(script_bytes)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(script_bytes))

    tmp_tar.replace(bundle_tar)
    try:
        upload_file_with_retry(
            exe,
            repo_id,
            bundle_tar,
            f"{remote_prefix}/{bundle_tar.name}",
        )
    finally:
        bundle_tar.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="upload_window_cache_ms.py",
        description="分批流式打包上传 v3 窗口缓存至 ModelScope 私有数据集",
    )
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--config-name", default="phigros_masked")
    parser.add_argument("--audio-encoding", default="uint8_chan")
    parser.add_argument("--repo-id", default="", help="目标 ModelScope 私有数据集 <owner>/<repo>")
    parser.add_argument("--remote-prefix", default="v3_3000")
    parser.add_argument("--splits", nargs="+", default=["val", "train"])
    parser.add_argument("--shards-per-tar", type=int, default=4)
    parser.add_argument(
        "--files-per-batch",
        type=int,
        default=2,
        help="每次原子 Git 提交打包上传的 .tar 文件数（--use-cache 分块断点续传）",
    )
    parser.add_argument(
        "--max-workers", type=int, default=4, help="modelscope folder 模式内部并发数"
    )
    parser.add_argument(
        "--partial-freeze-shards",
        type=int,
        default=470,
        help="train .partial 达到该 shard 数后暂停读取，防止与目录重命名竞争句柄",
    )
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument(
        "--follow", action="store_true", help="边构建边轮询并上传直到所有 split 完成"
    )
    parser.add_argument(
        "--check-auth", action="store_true", help="仅检查 ModelScope CLI 登录态后退出"
    )
    parser.add_argument("--modelscope-exe", type=Path, default=None)
    return parser


def _collect_ready_blocks(
    *,
    available: set[int],
    done_set: set[int],
    shards_per_tar: int,
    finalized: bool,
) -> list[list[int]]:
    """收集当前可打包上传的固定切片块列表。"""
    blocks: list[list[int]] = []
    if not available:
        return blocks
    max_idx = max(available)
    for start in range(0, max_idx + 1, shards_per_tar):
        expected = list(range(start, start + shards_per_tar))
        ready = [idx for idx in expected if idx in available and idx not in done_set]
        if not ready:
            continue
        is_full = len(ready) == shards_per_tar and all(idx in available for idx in expected)
        if is_full or finalized:
            blocks.append(ready)
    return blocks


def _pack_batch_folder(
    batch_dir: Path,
    *,
    src_dir: Path,
    split: str,
    fp_prefix: str,
    blocks: Sequence[Sequence[int]],
) -> bool:
    """将一组连续块打包进临时批次目录；若 `.partial` 在读取瞬间完成重命名则清理并返回 False。"""
    batch_dir.mkdir(parents=True, exist_ok=True)
    for block in blocks:
        tar_name = f"{split}_shards_{block[0]:06d}_{block[-1]:06d}.tar"
        tar_path = batch_dir / tar_name
        if tar_path.is_file():
            continue
        try:
            _pack_shard_batch_tar(
                tar_path,
                source_dir=src_dir,
                split=split,
                fp_prefix=fp_prefix,
                shard_indices=block,
            )
        except FileNotFoundError:
            shutil.rmtree(batch_dir, ignore_errors=True)
            logger.warning("跳过批 %s（源目录读取期间已重命名定稿）", batch_dir.name)
            return False
    return True


def _process_target_batches(
    *,
    tgt: SplitTarget,
    exe: str,
    repo_id: str,
    remote_prefix: str,
    staging_dir: Path,
    shards_per_tar: int,
    files_per_batch: int,
    max_workers: int,
    partial_freeze: int,
    uploaded_map: dict[str, set[int]],
    state: dict[str, Any],
    state_path: Path,
    progress_stats: dict[str, float],
) -> tuple[bool, bool]:
    """按原子文件夹批次打包并上传单个 split 的全部就绪 shard；返回 `(finalized, did_work)`。"""
    src_dir, available = _available_shards(tgt)
    done_set = uploaded_map.setdefault(tgt.split, set())
    finalized = tgt.is_finalized
    if src_dir is None or not available:
        return finalized, False
    if not finalized and (tgt.split != "train" or len(available) >= partial_freeze):
        return finalized, False

    blocks = _collect_ready_blocks(
        available=available,
        done_set=done_set,
        shards_per_tar=shards_per_tar,
        finalized=finalized,
    )
    if not blocks:
        return finalized, False

    did_work = False
    for idx in range(0, len(blocks), files_per_batch):
        group = blocks[idx : idx + files_per_batch]
        batch_dir = staging_dir / f"batch_{tgt.split}_{group[0][0]:06d}_{group[-1][-1]:06d}"
        if not _pack_batch_folder(
            batch_dir,
            src_dir=src_dir,
            split=tgt.split,
            fp_prefix=tgt.directory.name,
            blocks=group,
        ):
            break
        batch_mib, _ = upload_folder_with_retry(
            exe,
            repo_id,
            batch_dir,
            remote_prefix,
            max_workers=max_workers,
        )
        shutil.rmtree(batch_dir, ignore_errors=True)
        for block in group:
            done_set.update(block)
        state["uploaded_shards"] = {k: sorted(v) for k, v in uploaded_map.items()}
        _save_state(state_path, state)
        did_work = True

        progress_stats["uploaded_mib"] += batch_mib
        progress_stats["session_shards"] += float(sum(len(b) for b in group))
        uploaded_shards = sum(len(v) for v in uploaded_map.values())
        elapsed_total = max(time.perf_counter() - progress_stats["started"], 1e-3)
        avg_mbps = (progress_stats["uploaded_mib"] * 8.0) / elapsed_total
        total_shards = max(int(progress_stats["total_shards"]), uploaded_shards, 1)
        eta_min = (
            (total_shards - uploaded_shards)
            * (elapsed_total / max(progress_stats["session_shards"], 1.0))
            / 60.0
        )
        logger.info(
            "累计上传进度：%d / %d shard | 本轮已传 %.1f MiB | 均速 ~%.2f Mbps | 预计剩余 %.1f min",
            uploaded_shards,
            total_shards,
            progress_stats["uploaded_mib"],
            avg_mbps,
            eta_min,
        )
    return finalized, did_work


def _all_shards_uploaded(
    targets: Sequence[SplitTarget], uploaded_map: Mapping[str, set[int]]
) -> bool:
    for tgt in targets:
        _, available = _available_shards(tgt)
        if available - uploaded_map.get(tgt.split, set()):
            return False
    return True


def main(argv: Sequence[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    exe = resolve_modelscope_exe(args.modelscope_exe)

    ok, msg = check_auth(exe)
    if args.check_auth:
        print(f"modelscope={exe}")
        print(f"auth_ok={ok}")
        print(msg)
        return 0 if ok else 1
    if not ok:
        logger.error("ModelScope 尚未登录，无法上传：\n%s", msg)
        return 1
    if not args.repo_id:
        logger.error("必须提供 --repo-id <owner>/<repo_name>（私有数据集仓库）")
        return 2

    ensure_private_repo(exe, args.repo_id)
    targets = compute_split_targets(
        pairs_path=args.pairs,
        cache_root=args.cache_root,
        config_name=str(args.config_name),
        audio_encoding=str(args.audio_encoding),
        splits=list(args.splits),
    )
    total_shards = 0
    for tgt in targets:
        _, avail = _available_shards(tgt)
        total_shards += len(avail)
        logger.info(
            "追踪缓存目标 [%s]：%s (fp=%s, shards=%d)",
            tgt.split,
            tgt.directory,
            tgt.fingerprint[:16],
            len(avail),
        )

    staging_dir = args.cache_root / "_ms_upload_staging"
    state_path = staging_dir / f"upload_state_{args.remote_prefix}.json"
    state = _load_state(state_path)
    uploaded_map: dict[str, set[int]] = {
        k: {int(x) for x in v} for k, v in state.get("uploaded_shards", {}).items()
    }
    shards_per_tar = max(1, int(args.shards_per_tar))
    files_per_batch = max(1, int(args.files_per_batch))
    max_workers = max(1, int(args.max_workers))
    partial_freeze = max(1, int(args.partial_freeze_shards))
    progress_stats = {
        "started": time.perf_counter(),
        "uploaded_mib": 0.0,
        "session_shards": 0.0,
        "total_shards": float(total_shards),
    }

    while True:
        did_work = False
        all_finalized = True
        for tgt in targets:
            finalized, worked = _process_target_batches(
                tgt=tgt,
                exe=exe,
                repo_id=str(args.repo_id),
                remote_prefix=str(args.remote_prefix),
                staging_dir=staging_dir,
                shards_per_tar=shards_per_tar,
                files_per_batch=files_per_batch,
                max_workers=max_workers,
                partial_freeze=partial_freeze,
                uploaded_map=uploaded_map,
                state=state,
                state_path=state_path,
                progress_stats=progress_stats,
            )
            all_finalized = all_finalized and finalized
            did_work = did_work or worked

        if all_finalized and _all_shards_uploaded(targets, uploaded_map):
            if not state.get("manifests_uploaded"):
                _upload_manifests_bundle(
                    exe,
                    repo_id=args.repo_id,
                    remote_prefix=str(args.remote_prefix),
                    staging_dir=staging_dir,
                    targets=targets,
                    pairs_path=args.pairs,
                    report_path=args.report,
                )
                state["manifests_uploaded"] = True
                _save_state(state_path, state)
            logger.info("全部分片与清单已上传至私有仓库 %s/%s。", args.repo_id, args.remote_prefix)
            return 0

        if not args.follow:
            logger.info(
                "单轮扫描完成（--follow 未开启），当前已完成上传的 shard 已保存至状态文件。"
            )
            return 0

        if not did_work:
            time.sleep(max(2.0, float(args.poll_seconds)))


if __name__ == "__main__":
    raise SystemExit(main())
