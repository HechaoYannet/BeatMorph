"""窗口预切缓存的构建器（一次性离线 pass；**不在训练路径上**）。

用法见 `beatmorph.cli.build_windows`（`beatmorph-build-windows`）。

## 为什么可以并行、而且必须并行

构建期要做的正是训练期那件贵事——逐窗口物化样本（实测每窗约 0.85 s）。但构建期有训练期
没有的两个条件：

1. **按行顺序遍历**（`window_start..stop` 落在连续的行上）⇒ `chart_cache` /
   `feature_cache` 的 LRU **必然命中**，整谱解析（49.1%）与整段解压（15.6%）
   每行只付一次；
2. 与 GPU 无关、与显存无关 ⇒ 可以按核数铺满。

全库 634 952 窗，去掉上面两项后每窗约 0.32 s ⇒ 单进程约 56 h，16 进程约 **3.5 h**。
这是**一次性**成本；索引缓存（36.5 min）每次开训都要付，本缓存的训练期收益是常驻的。

## 边界

- 不重抽特征、不改谱面文件、不动任何契约（与 RFC-0035 §4 的同一张表）；
- 产物**可删**：删掉目录即回到原路径（`ChartPairDataset` 会回落）；
- 产物**可校验**：`index.json` 带指纹，指纹不符一律拒绝使用（不是静默降级）；
- 产物**要么完整要么不存在**：先写 `<dir>.partial`，全部 shard 落盘并校验通过后
  才原子改名 ⇒ 中断只会留下一个 `.partial`（不写 `index.json`，读不出来）。
"""

from __future__ import annotations

import dataclasses
import gc
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from beatmorph.core.logging import get_logger
from beatmorph.data.cleaning import CLEANING_VERSION
from beatmorph.data.window_cache import (
    DEFAULT_SHARD_WINDOWS,
    AudioEncoding,
    WindowCacheError,
    WindowCacheIndex,
    WindowCacheWriter,
    portable_window_cache_fingerprint,
    window_cache_directory,
    window_cache_fingerprint,
    windows_on_disk,
    write_cache_manifest,
    write_index,
)
from beatmorph.field.grid import N_CHANNELS, N_SIDES

if TYPE_CHECKING:
    from collections.abc import Callable

    from beatmorph.data.dataset import DatasetConfig

logger = get_logger(__name__)

__all__ = ["WindowCacheBuildReport", "build_window_cache"]

#: 音频落盘源精度上限（float32 为无损上界，编码由 `AudioEncoding` 控制）。
AUDIO_DTYPE: str = "float32"


@dataclass(frozen=True, slots=True)
class WindowCacheBuildReport:
    """构建结果（只有运维意义，不参与任何训练语义）。"""

    directory: Path
    fingerprint: str
    n_windows: int
    n_shards: int
    seconds: float
    degraded_windows: int

    def describe(self) -> str:
        """一行诊断文本。"""
        return (
            f"窗口缓存已构建：{self.directory} | 窗口 {self.n_windows} | shard {self.n_shards} | "
            f"耗时 {self.seconds / 60:.1f} min | 退化（r==0）窗口 {self.degraded_windows}"
        )


@dataclass(frozen=True, slots=True)
class _ShardJob:
    """一个 worker 负责的连续 shard 段（picklable：Windows 上走 spawn）。"""

    config: DatasetConfig
    directory: Path
    fingerprint: str
    first_shard: int
    last_shard: int
    window_start: int
    window_stop: int
    shard_windows: int
    t_bins: int
    x_bins: int
    sides: int
    channels: int
    feature_dim: int
    has_valid_domain: bool = False
    audio_encoding: AudioEncoding = "float32"
    has_static_occlusion: bool = True


def _run_shard_job(job: _ShardJob) -> tuple[int, int]:
    """物化一段窗口并落盘。**必须是模块级函数**（spawn 要按「模块 + 限定名」重新导入）。"""
    from beatmorph.data.dataset import ChartPairDataset

    dataset = ChartPairDataset(job.config)
    writer = WindowCacheWriter(
        job.directory,
        split=job.config.split,
        fingerprint=job.fingerprint,
        t_bins=job.t_bins,
        x_bins=job.x_bins,
        sides=job.sides,
        channels=job.channels,
        feature_dim=job.feature_dim,
        audio_dtype=AUDIO_DTYPE,
        shard_windows=job.shard_windows,
        start_shard=job.first_shard,
        has_valid_domain=job.has_valid_domain,
        audio_encoding=job.audio_encoding,
        valid_domain_packed=True,
        has_static_occlusion=job.has_static_occlusion,
    )
    for index in range(job.window_start, job.window_stop):
        writer.add(dataset[index])
    count = writer.close()
    done_dir = job.directory / ".done_shards"
    done_dir.mkdir(parents=True, exist_ok=True)
    for shard_idx in range(job.first_shard, job.last_shard):
        (done_dir / f"shard-{shard_idx:05d}.done").write_text(
            f"{job.fingerprint}\n", encoding="utf-8"
        )
    fallbacks = dataset.no_visible_context_fallbacks()
    del dataset, writer
    gc.collect()
    return count, fallbacks


def _prepare_shard_jobs(
    *,
    build_config: DatasetConfig,
    staging: Path,
    fingerprint: str,
    shard_windows: int,
    n_windows: int,
    n_shards: int,
    jobs: int,
    feature_dim: int,
    has_valid_domain: bool,
    resolved_encoding: AudioEncoding,
    has_static_occl: bool,
) -> tuple[list[_ShardJob], int]:
    """清理多余历史 shard、统计可复用 shard 并生成待执行任务列表。"""
    done_dir = staging / ".done_shards"
    done_dir.mkdir(parents=True, exist_ok=True)
    for stray in staging.glob("part-*"):
        if stray.is_dir():
            try:
                shard_idx = int(stray.name.split("-", 1)[1])
            except ValueError:
                continue
            if shard_idx < 0 or shard_idx >= n_shards:
                shutil.rmtree(stray, ignore_errors=True)

    # 细粒度切块（每任务最多 4 个 shard）消除 tail straggler；worker 内显式 gc.collect() 控制内存，
    # 避免 Windows 上 max_tasks_per_child 重建进程时的 NamedPipe 死锁。
    chunk = min(4, max(1, (n_shards + jobs - 1) // jobs))
    plan: list[_ShardJob] = []
    resumed_windows = 0
    for first in range(0, n_shards, chunk):
        last = min(first + chunk, n_shards)
        all_done = all(
            (done_dir / f"shard-{s:05d}.done").is_file()
            and (done_dir / f"shard-{s:05d}.done").read_text(encoding="utf-8").strip()
            == fingerprint
            and (staging / f"part-{s:06d}" / "meta.npy").is_file()
            for s in range(first, last)
        )
        if all_done:
            resumed_windows += min(last * shard_windows, n_windows) - first * shard_windows
            continue
        for s in range(first, last):
            shutil.rmtree(staging / f"part-{s:06d}", ignore_errors=True)
            (done_dir / f"shard-{s:05d}.done").unlink(missing_ok=True)
        plan.append(
            _ShardJob(
                config=build_config,
                directory=staging,
                fingerprint=fingerprint,
                first_shard=first,
                last_shard=last,
                window_start=first * shard_windows,
                window_stop=min(last * shard_windows, n_windows),
                shard_windows=int(shard_windows),
                t_bins=int(build_config.t_window),
                x_bins=int(build_config.x_bins),
                sides=int(N_SIDES),
                channels=int(N_CHANNELS),
                feature_dim=feature_dim,
                has_valid_domain=has_valid_domain,
                audio_encoding=resolved_encoding,
                has_static_occlusion=has_static_occl,
            )
        )
    return plan, resumed_windows


def _execute_shard_plan(
    *,
    plan: list[_ShardJob],
    resumed_windows: int,
    n_windows: int,
    shard_windows: int,
    n_workers: int,
    started: float,
    progress: Callable[[int, int], None] | None,
) -> tuple[int, int]:
    """执行未完成 shard 任务并汇报聚合进度。"""
    written = resumed_windows
    degraded = 0
    log_step = max(shard_windows * 4, n_windows // 20, 1)
    next_log = written + log_step
    if not plan:
        if progress is not None:
            progress(written, n_windows)
        return written, degraded
    if len(plan) == 1:
        count, fallbacks = _run_shard_job(plan[0])
        written += count
        degraded += fallbacks
        if progress is not None:
            progress(written, n_windows)
        return written, degraded

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_run_shard_job, job) for job in plan]
        for fut in as_completed(futures):
            count, fallbacks = fut.result()
            written += count
            degraded += fallbacks
            if progress is not None:
                progress(written, n_windows)
            if written >= next_log or written == n_windows:
                elapsed = max(time.perf_counter() - started, 1e-6)
                rate = written / elapsed
                eta_min = max(0.0, (n_windows - written) / rate / 60.0)
                logger.info(
                    "缓存进度：%d / %d 窗（%.1f%%）| %.1f win/s | ETA %.1f min",
                    written,
                    n_windows,
                    100.0 * written / max(n_windows, 1),
                    rate,
                    eta_min,
                )
                next_log = written + log_step
    return written, degraded


def build_window_cache(
    config: DatasetConfig,
    *,
    root: Path,
    seed: int,
    shard_windows: int = DEFAULT_SHARD_WINDOWS,
    jobs: int = 1,
    audio_encoding: AudioEncoding | None = None,
    store_static_occlusion: bool | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> WindowCacheBuildReport:
    """把一个 split 的窗口物化到 `root` 下（返回落盘报告）。

    Args:
        config: 数据集配置（与训练**同一份**；指纹覆盖它的一切语义字段）。
        root: 缓存根目录（训练侧用同一个 `data.window_cache_dir` 指过来）。
        seed: 运行种子——遮盖种子由 `(seed, row_index, window_index)` 派生，因此它进指纹。
        shard_windows: 每个 shard 的窗口数。
        jobs: 并行进程数（1 = 本进程直接跑）。
        audio_encoding: `uint8_chan` / `float16` / `float32`；None 时读 `config.window_cache_audio_encoding`。
        store_static_occlusion: 是否落盘静态 `occl_tok.npy`；None 时固定遮盖为 True、动态余弦+event 为 False。
        progress: `(已完成窗口, 总窗口)` 回调（只用于打印进度）。

    Raises:
        ValueError: 索引里 0 个窗口。
        WindowCacheError: 落盘数与索引不符（宁可不写索引也不留半成品）。
    """
    from beatmorph.data.dataset import ChartPairDataset, load_pairs

    if shard_windows < 1:
        raise ValueError(f"shard_windows 必须 >= 1，得到 {shard_windows}")
    build_config = dataclasses.replace(config, permute_lines=False)
    resolved_encoding: AudioEncoding = (
        audio_encoding if audio_encoding is not None else build_config.window_cache_audio_encoding  # type: ignore[assignment]
    )
    has_static_occl = (
        bool(store_static_occlusion)
        if store_static_occlusion is not None
        else not (
            build_config.occlusion_schedule == "cosine"
            and build_config.occlusion_granularity == "event"
        )
    )
    rows = load_pairs(build_config.manifest_path, build_config.split)
    if build_config.limit is not None:
        rows = rows[: build_config.limit]
    fingerprint = window_cache_fingerprint(build_config, rows, seed=seed)
    portable_fp = portable_window_cache_fingerprint(
        build_config,
        rows,
        seed=seed,
        has_static_occlusion=has_static_occl,
    )
    directory = window_cache_directory(root, build_config.split, fingerprint)

    probe = ChartPairDataset(build_config)
    n_windows = len(probe)
    if n_windows <= 0:
        raise ValueError("索引里有 0 个窗口：无法构建窗口缓存")
    probe0 = probe[0]
    feature_dim = int(probe0.audio_emb.shape[1])
    has_valid_domain = probe0.valid_domain_mask is not None
    n_shards = (n_windows + shard_windows - 1) // shard_windows

    staging = directory.with_name(directory.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)

    jobs = max(1, int(jobs))
    plan, resumed_windows = _prepare_shard_jobs(
        build_config=build_config,
        staging=staging,
        fingerprint=fingerprint,
        shard_windows=int(shard_windows),
        n_windows=n_windows,
        n_shards=n_shards,
        jobs=jobs,
        feature_dim=feature_dim,
        has_valid_domain=has_valid_domain,
        resolved_encoding=resolved_encoding,
        has_static_occl=has_static_occl,
    )
    n_workers = min(jobs, len(plan))
    logger.info(
        "构建窗口缓存 v3（%s / static_occl=%s）：%d 窗（复用 %d） / %d shard / %d 任务 / %d 进程 ⇒ %s",
        resolved_encoding,
        has_static_occl,
        n_windows,
        resumed_windows,
        n_shards,
        len(plan),
        n_workers,
        directory,
    )

    started = time.perf_counter()
    written, degraded = _execute_shard_plan(
        plan=plan,
        resumed_windows=resumed_windows,
        n_windows=n_windows,
        shard_windows=int(shard_windows),
        n_workers=n_workers,
        started=started,
        progress=progress,
    )

    index = WindowCacheIndex(
        split=build_config.split,
        fingerprint=fingerprint,
        portable_fingerprint=portable_fp,
        n_windows=n_windows,
        shard_windows=int(shard_windows),
        t_bins=int(build_config.t_window),
        x_bins=int(build_config.x_bins),
        sides=int(N_SIDES),
        channels=int(N_CHANNELS),
        feature_dim=feature_dim,
        audio_dtype="uint8" if resolved_encoding == "uint8_chan" else resolved_encoding,
        audio_encoding=resolved_encoding,
        has_valid_domain=has_valid_domain,
        valid_domain_packed=bool(has_valid_domain),
        has_static_occlusion=has_static_occl,
        cleaning_version=CLEANING_VERSION,
    )
    on_disk = windows_on_disk(staging, index)
    if on_disk != n_windows or written != n_windows:
        raise WindowCacheError(
            f"窗口缓存不完整：盘上 {on_disk} / 本次写入 {written} / 索引 {n_windows}"
            f"（未写 index.json，目录留在 {staging}）"
        )
    shutil.rmtree(staging / ".done_shards", ignore_errors=True)
    if directory.exists():
        shutil.rmtree(directory)
    staging.rename(directory)
    write_index(directory, index)
    write_cache_manifest(directory, index)
    return WindowCacheBuildReport(
        directory=directory,
        fingerprint=fingerprint,
        n_windows=n_windows,
        n_shards=n_shards,
        seconds=time.perf_counter() - started,
        degraded_windows=degraded,
    )
