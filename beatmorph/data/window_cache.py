"""窗口预切缓存：把「一个窗口的样本」在**数据处理阶段**物化，训练期只做读取。

## 为什么需要这一层（实测依据）

训练期每取一个窗口都要把**整张谱**重做一遍，而一张谱平均有 96 个窗口。函数级实测
（RFC-0035 §1，真实 train split 100 窗）里每窗口 0.85 s 的 CPU 有 **91.3%** 花在
「一张谱只该做一次」的事上：

| 顶层调用 | 占每窗口 CPU |
|---|---|
| `_read_chart_or_skip`（重解析 3.8 MB RJSON） | 49.1% |
| `_window_subchart`（线性扫过全部 1294 个 note 只挑 ~13 个） | 23.6% |
| `load_feature_cache`（整段解压 11.3 MB npz） | 15.6% |
| `line_tracks_at` | 3.0% |

而计划层跨 991 桶轮转发牌 ⇒ 同一张谱的两个窗口相隔 ~991 个槽位 ⇒ 行级 LRU 命中率必然为 0。
**顺序与缓存局部性不可兼得**（RFC-0035 §2 的三条否决全都建立在这个前提上）。
把窗口**按窗口**物化之后这个前提消失：每个窗口自包含，顺序可以随便排。

## 为什么**不能**直接存张量（这条决定了本模块的整个形状）

实测（`scripts/local_window_footprint.py`，真实 train split 24 窗）：

| 字段 | 均值 MiB/窗 |
|---|---|
| `counts` (K,T,X,S,C) int16 | **15.215** |
| `occlusion` 同形状 bool | **7.607** |
| `audio_emb` | 0.394 |
| `line_tracks` | 0.119 |

稠密 22.82 MiB/窗承载的是 **10.58 个非零格**（占用率 1.3e-6）。外推 634 952 窗 =
**13.8 TiB**，而 D: 只有 858 GiB ⇒ 差 16 倍。即使盘管够，目标吞吐下的带宽也超过实测盘能力。

因此本模块存的是**重建稠密张量所需的最小记录**（稀疏计数 + token 遮盖位图 + 轨道 + 音频），
训练期用 `np.zeros` + scatter 重建。重建实测 **0.02 ms/窗**（Windows 惰性零页；
真正 touch 页的成本在今天的 H2D 里本来就在付）。

## 语义纪律

- **逐位一致**：同一 index 经本缓存读出的 `PairSample` 必须与
  `ChartPairDataset.__getitem__` 逐字段 `torch.equal`（由
  `tests/unit/data/test_window_cache.py` 锁定）。
- **指纹不符即拒绝**：缓存是**派生加速器**，不是事实源；读失败/指纹不符一律回退到原路径，
  绝不静默降级（RFC-0035 判据 5）。
- **worker 侧零私有状态**：本模块只用 `mmap` 只读视图，页缓存跨 worker / 跨 epoch
  共享 ⇒ 这是「加 worker 不再吃内存」的依据。
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
import torch

from beatmorph.core.contracts.tensors import MERT_FRAME_RATE_HZ
from beatmorph.core.logging import get_logger
from beatmorph.data.cleaning import CLEANING_VERSION
from beatmorph.field.grid import FieldGrid
from beatmorph.generation.batch import N_ORDINARY_TRACKS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from beatmorph.data.dataset import DatasetConfig, PairSample
    from beatmorph.data.pipeline.embed import PairRow

logger = get_logger(__name__)

#: 音频落盘编码方式（RFC-0049 D1.1）：
#: - `uint8_chan`: 窗口内按通道时间轴（axis=0）做仿射量化（onset 差分与梯度 <0.5% 误差，~4× 压缩）
#: - `float16`: 无损存储 MERT float16（~2× 压缩）
#: - `float32`: v2 兼容格式（严密逐位测试保留）
AudioEncoding = Literal["uint8_chan", "float16", "float32"]
AUDIO_ENCODINGS: tuple[str, ...] = get_args(AudioEncoding)

#: 缓存格式版本。**任何**布局/语义变化都必须 +1（旧目录因此自然失效，不会误读）。
WINDOW_CACHE_VERSION: int = 3

#: 一个 shard 里装多少个窗口。取 512：单个 shard 约 170 MB（内存里攒得下），
#: 全库约 1240 个 shard，读取期一次 shard 切换 = 10 次 `np.load`（mmap，微秒级）。
DEFAULT_SHARD_WINDOWS: int = 512

#: 索引文件名（一个 split 一个）。
INDEX_FILENAME: str = "index.json"
#: 便携随包清单与分片 SHA-256 校验文件名（RFC-0049 D2）。
CACHE_MANIFEST_FILENAME: str = "cache_manifest.json"
#: 多卷复合挂载清单文件名（RFC-0054 P0）。
VOLUMES_FILENAME: str = "volumes.json"

#: `meta.npy` 的列序（**只放逐窗口的量**；逐行的量从清单读，不重复存）。
META_COLUMNS: tuple[str, ...] = (
    "k",
    "bpm_eff",
    "tau_start",
    "difficulty",
    "frame_start",
    "padded_frames",
    "row_index",
    "window_index",
    "tau_start_bins",
)

__all__ = [
    "AUDIO_ENCODINGS",
    "CACHE_MANIFEST_FILENAME",
    "DEFAULT_SHARD_WINDOWS",
    "META_COLUMNS",
    "VOLUMES_FILENAME",
    "WINDOW_CACHE_VERSION",
    "AudioEncoding",
    "CompositeWindowCacheReader",
    "WindowCacheError",
    "WindowCacheIndex",
    "WindowCacheReader",
    "WindowCacheWriter",
    "open_composite_window_cache",
    "portable_window_cache_fingerprint",
    "read_index",
    "verify_window_cache_manifest",
    "window_cache_directory",
    "window_cache_fingerprint",
    "windows_on_disk",
    "write_cache_manifest",
    "write_index",
]


class WindowCacheError(RuntimeError):
    """缓存不可用（结构非法 / 指纹不符 / 自相矛盾）。调用方应回退到原路径，不静默降级。"""


@dataclass(frozen=True, slots=True)
class WindowCacheIndex:
    """一个 split 的窗口缓存索引（`index.json` 的形状）。"""

    split: str
    fingerprint: str
    n_windows: int
    shard_windows: int
    t_bins: int
    x_bins: int
    sides: int
    channels: int
    feature_dim: int
    audio_dtype: str
    has_valid_domain: bool = False
    version: int = WINDOW_CACHE_VERSION
    portable_fingerprint: str = ""
    audio_encoding: AudioEncoding = "float32"
    valid_domain_packed: bool = False
    has_static_occlusion: bool = True
    cleaning_version: int = CLEANING_VERSION

    @property
    def n_shards(self) -> int:
        """shard 数（最后一个可能不满）。"""
        if self.n_windows <= 0:
            return 0
        return (self.n_windows + self.shard_windows - 1) // self.shard_windows

    def shard_of(self, index: int) -> tuple[int, int]:
        """`(shard 序号, shard 内下标)`。"""
        if not 0 <= index < self.n_windows:
            raise IndexError(f"窗口下标 {index} 越界（共 {self.n_windows} 个窗口）")
        return divmod(int(index), self.shard_windows)


def window_cache_fingerprint(
    config: DatasetConfig,
    rows: Sequence[PairRow],
    *,
    seed: int,
) -> str:
    """缓存指纹：**一切影响逐窗口产物的输入**（含本地原文件 stat）。"""
    from beatmorph.data.dataset import _plan_fingerprint

    digest = hashlib.sha1()
    digest.update(f"window-cache-v{WINDOW_CACHE_VERSION}-clean-v{CLEANING_VERSION}".encode())
    digest.update(f"|seed={int(seed)}|frame_rate={MERT_FRAME_RATE_HZ}|".encode())
    digest.update(_plan_fingerprint(config, rows).encode())
    return digest.hexdigest()


def portable_window_cache_fingerprint(
    config: DatasetConfig,
    rows: Sequence[PairRow],
    *,
    seed: int,
    has_static_occlusion: bool = True,
) -> str:
    """便携独立指纹（RFC-0049 D2）：**不依赖原始谱面/特征文件的 `os.stat()`**。

    当 `has_static_occlusion=False`（动态余弦遮盖实时生成，不落盘 `occl_tok`）时，
    特意不哈希 `seed / occlusion_ratio / occlusion_schedule / occlusion_granularity`，
    并且永不哈希 `permute_lines`（在读端实时置换），使云端可直接复用同一份紧凑缓存。
    """
    digest = hashlib.sha1()
    payload: dict[str, Any] = {
        "wc_version": WINDOW_CACHE_VERSION,
        "cleaning_version": CLEANING_VERSION,
        "frame_rate": MERT_FRAME_RATE_HZ,
        "split": config.split,
        "limit": config.limit,
        "t_window": config.t_window,
        "x_bins": config.x_bins,
        "k_max": config.k_max,
        "tau_end_s": config.tau_end_s,
        "tau_end_policy": config.tau_end_policy,
        "scorable_target": bool(config.scorable_target),
        "clean_chart": bool(config.clean_chart),
        "world_space_tracks": bool(config.world_space_tracks),
        "allow_full_mask": bool(config.allow_full_mask),
        "has_static_occlusion": bool(has_static_occlusion),
    }
    if has_static_occlusion:
        payload["seed"] = int(seed)
        payload["occlusion_ratio"] = float(config.occlusion_ratio)
        payload["occlusion_schedule"] = str(config.occlusion_schedule)
        payload["occlusion_granularity"] = str(config.occlusion_granularity)
    digest.update(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for row in rows:
        digest.update(
            (
                f"|{row.chart_id}|{row.song_key}|{row.chart_path}|{row.feature_key}"
                f"|{row.difficulty}|{row.info_offset_s}"
            ).encode()
        )
    return digest.hexdigest()


def window_cache_directory(root: Path, split: str, fingerprint: str) -> Path:
    """`<root>/<split>/<fingerprint 前 16 位>/`（目录名带指纹 ⇒ 换配置自然分叉）。"""
    return root / split / fingerprint[:16]


def _shard_dir(directory: Path, shard: int) -> Path:
    return directory / f"part-{shard:06d}"


# ══════════════════════════════════════════════════════════════
# 写
# ══════════════════════════════════════════════════════════════


class WindowCacheWriter:
    """把一个 split 的窗口样本按 shard 落盘（构造器侧；**不在训练路径上**）。

    Args:
        directory: 本 split 的缓存目录。
        index: 索引元数据（`n_windows` 由 `close` 回填校验）。
        audio_dtype: 音频落盘 dtype——取**源特征缓存的 dtype**，read 时再升到 float32。
            fp16 -> fp32 是**精确**的，因此逐位一致；若源是 fp32 就直接存 fp32。
    """

    def __init__(
        self,
        directory: Path,
        *,
        split: str,
        fingerprint: str,
        t_bins: int,
        x_bins: int,
        sides: int,
        channels: int,
        feature_dim: int,
        audio_dtype: str,
        shard_windows: int = DEFAULT_SHARD_WINDOWS,
        start_shard: int = 0,
        has_valid_domain: bool = False,
        audio_encoding: AudioEncoding = "float32",
        valid_domain_packed: bool = True,
        has_static_occlusion: bool = True,
    ) -> None:
        if shard_windows < 1:
            raise ValueError(f"shard_windows 必须 >= 1，得到 {shard_windows}")
        if audio_encoding not in AUDIO_ENCODINGS:
            raise ValueError(
                f"未知的 audio_encoding={audio_encoding!r}（合法值：{AUDIO_ENCODINGS}）"
            )
        self._directory = directory
        self._split = split
        self._fingerprint = fingerprint
        self._t_bins = int(t_bins)
        self._x_bins = int(x_bins)
        self._sides = int(sides)
        self._channels = int(channels)
        self._feature_dim = int(feature_dim)
        self._audio_encoding: AudioEncoding = audio_encoding
        self._audio_dtype = (
            np.dtype("uint8")
            if audio_encoding == "uint8_chan"
            else np.dtype("float16" if audio_encoding == "float16" else audio_dtype)
        )
        self._shard_windows = int(shard_windows)
        #: 并行构建时每个 worker 只写自己那一段 shard ⇒ 起始编号由调用方给。
        self._shard = int(start_shard)
        self._has_valid_domain = bool(has_valid_domain)
        self._valid_domain_packed = bool(valid_domain_packed)
        self._has_static_occlusion = bool(has_static_occlusion)
        self._written = 0
        self._meta: list[tuple[float, ...]] = []
        self._counts_idx: list[int] = []
        self._counts_val: list[int] = []
        self._counts_ptr: list[int] = [0]
        self._occl_tok: list[int] = []
        self._occl_ptr: list[int] = [0]
        self._tracks: list[NDArray[np.float32]] = []
        self._tracks_ptr: list[int] = [0]
        self._valid_domain: list[NDArray[np.bool_]] = []
        self._audio: list[NDArray[Any]] = []
        self._audio_min: list[NDArray[np.float16]] = []
        self._audio_scale: list[NDArray[np.float16]] = []
        self._audio_ptr: list[int] = [0]
        self._non_token_block = 0

    # ── 写入 ────────────────────────────────────────────────────
    def add(self, sample: PairSample) -> None:  # noqa: PLR0912, PLR0915
        """登记一个窗口样本（顺序**必须**等于窗口下标 0,1,2,...）。

        Raises:
            WindowCacheError: 形状与索引声明不符，或遮盖不是 token 区块结构。
        """
        if sample.counts is None or sample.occlusion is None:
            raise WindowCacheError("WindowCacheWriter 需要稠密 counts 与 occlusion")
        counts = np.asarray(sample.counts.numpy(), dtype=np.int16)
        if counts.shape[1:] != (self._t_bins, self._x_bins, self._sides, self._channels):
            raise WindowCacheError(
                f"counts 尾维与索引声明不符：{counts.shape[1:]} != "
                f"{(self._t_bins, self._x_bins, self._sides, self._channels)}"
            )
        occlusion = np.asarray(sample.occlusion.numpy(), dtype=np.bool_)
        if occlusion.shape != counts.shape:
            raise WindowCacheError(f"occlusion 形状 {occlusion.shape} != counts {counts.shape}")
        k = int(counts.shape[0])
        if self._has_valid_domain:
            if sample.valid_domain_mask is None:
                raise WindowCacheError(
                    "索引声明 has_valid_domain=True，但样本缺少 valid_domain_mask"
                )
            vdm = np.asarray(sample.valid_domain_mask.numpy(), dtype=np.bool_)
            if vdm.shape != (k, self._t_bins):
                raise WindowCacheError(f"valid_domain_mask 形状 {vdm.shape} != {(k, self._t_bins)}")
            self._valid_domain.append(vdm)
        elif sample.valid_domain_mask is not None:
            raise WindowCacheError("样本包含 valid_domain_mask，但 writer 未启用 has_valid_domain")
        token = _token_view(occlusion, k=k, t_bins=self._t_bins)
        self._meta.append(
            (
                float(k),
                float(sample.grid.bpm_points[0].bpm),
                float(sample.tau_start),
                float(sample.difficulty.item()),
                float(sample.audio_frame_start),
                float(sample.audio_padded_frames),
                float(sample.pair_index),
                float(sample.window_index),
                float(sample.tau_start_bins),
            )
        )
        flat = counts.reshape(-1)
        nz = np.nonzero(flat)[0]
        self._counts_idx.extend(int(v) for v in nz)
        self._counts_val.extend(int(v) for v in flat[nz])
        self._counts_ptr.append(len(self._counts_idx))
        if self._has_static_occlusion:
            self._occl_tok.extend(int(v) for v in np.nonzero(token.reshape(-1))[0])
            self._occl_ptr.append(len(self._occl_tok))
        self._tracks.append(np.asarray(sample.line_tracks.numpy(), dtype=np.float32))
        self._tracks_ptr.append(self._tracks_ptr[-1] + k)
        audio_f32 = np.asarray(sample.audio_emb.numpy(), dtype=np.float32)
        if self._audio_encoding == "uint8_chan":
            if audio_f32.shape[0] > 0:
                mn = audio_f32.min(axis=0).astype(np.float16)
                mx = audio_f32.max(axis=0).astype(np.float16)
                span = mx.astype(np.float32) - mn.astype(np.float32)
                scale_raw = np.where(span > 1e-6, np.maximum(span / 255.0, 1e-6), 1.0)
                scale = scale_raw.astype(np.float16)
                mn_f32 = mn.astype(np.float32)
                scale_f32 = np.where(scale.astype(np.float32) > 0.0, scale.astype(np.float32), 1.0)
                audio_arr: NDArray[Any] = np.clip(
                    np.rint((audio_f32 - mn_f32) / scale_f32), 0, 255
                ).astype(np.uint8)
            else:
                mn = np.zeros(self._feature_dim, dtype=np.float16)
                scale = np.ones(self._feature_dim, dtype=np.float16)
                audio_arr = np.zeros((0, self._feature_dim), dtype=np.uint8)
            self._audio.append(audio_arr)
            self._audio_min.append(mn)
            self._audio_scale.append(scale)
        else:
            audio_arr = np.asarray(audio_f32, dtype=self._audio_dtype)
            self._audio.append(audio_arr)
        self._audio_ptr.append(self._audio_ptr[-1] + int(audio_arr.shape[0]))
        self._written += 1
        if len(self._meta) >= self._shard_windows:
            self._flush()

    def close(self) -> int:
        """刷最后一个 shard，返回本 writer 实际写入的窗口数。

        为什么不在这里写 `index.json`：并行构建时每个 worker 各写一段 shard，索引必须由
        **汇总方**在全部 worker 结束后写（否则会留下「索引说 N 个窗口、实际只落了一半」的半成品）。
        """
        self._flush()
        return self._written

    def _flush(self) -> None:
        if not self._meta:
            return
        target = _shard_dir(self._directory, self._shard)
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "meta.npy", np.asarray(self._meta, dtype=np.float64))
        np.save(target / "counts_ptr.npy", np.asarray(self._counts_ptr, dtype=np.int64))
        np.save(target / "counts_idx.npy", np.asarray(self._counts_idx, dtype=np.int32))
        np.save(target / "counts_val.npy", np.asarray(self._counts_val, dtype=np.int16))
        if self._has_static_occlusion:
            np.save(target / "occl_ptr.npy", np.asarray(self._occl_ptr, dtype=np.int64))
            np.save(target / "occl_tok.npy", np.asarray(self._occl_tok, dtype=np.int32))
        np.save(target / "tracks_ptr.npy", np.asarray(self._tracks_ptr, dtype=np.int64))
        tracks = (
            np.concatenate(self._tracks, axis=0)
            if self._tracks
            else np.zeros((0, self._t_bins, N_ORDINARY_TRACKS), dtype=np.float32)
        )
        np.save(target / "tracks.npy", tracks)
        if self._has_valid_domain:
            valid_domain = (
                np.concatenate(self._valid_domain, axis=0)
                if self._valid_domain
                else np.zeros((0, self._t_bins), dtype=np.bool_)
            )
            if self._valid_domain_packed:
                np.save(
                    target / "valid_domain.npy",
                    np.packbits(valid_domain.astype(np.uint8), axis=-1),
                )
            else:
                np.save(target / "valid_domain.npy", valid_domain)
        np.save(target / "audio_ptr.npy", np.asarray(self._audio_ptr, dtype=np.int64))
        audio = (
            np.concatenate(self._audio, axis=0)
            if self._audio
            else np.zeros((0, self._feature_dim), dtype=self._audio_dtype)
        )
        np.save(target / "audio.npy", audio)
        if self._audio_encoding == "uint8_chan":
            audio_min = (
                np.stack(self._audio_min, axis=0)
                if self._audio_min
                else np.zeros((0, self._feature_dim), dtype=np.float16)
            )
            audio_scale = (
                np.stack(self._audio_scale, axis=0)
                if self._audio_scale
                else np.ones((0, self._feature_dim), dtype=np.float16)
            )
            np.save(target / "audio_min.npy", audio_min)
            np.save(target / "audio_scale.npy", audio_scale)
        self._shard += 1
        self._meta = []
        self._counts_idx = []
        self._counts_val = []
        self._counts_ptr = [0]
        self._occl_tok = []
        self._occl_ptr = [0]
        self._tracks = []
        self._tracks_ptr = [0]
        self._valid_domain = []
        self._audio = []
        self._audio_min = []
        self._audio_scale = []
        self._audio_ptr = [0]


def _token_view(occlusion: NDArray[np.bool_], *, k: int, t_bins: int) -> NDArray[np.bool_]:
    """把稠密遮盖压成 `(K, T)` token 位图，并**断言它确实是 token 区块结构**。

    为什么可以压：`build_occlusion_batch` 的遮盖是按 token（线, tau）成块扩张的
    （`generation/masks.py` 的三条返回路径都做 `reshape(k, t, 1, 1, 1).expand_as(...)`）。
    但这是**实现细节**，所以这里不假设：压完立刻展开比对，不等就**抛**
    （宁可在构建期炸，也不要在训练期给模型喂错掩码）。
    """
    cells = occlusion.shape[2] * occlusion.shape[3] * occlusion.shape[4]
    token = np.asarray(occlusion.reshape(k, t_bins, cells).any(axis=2), dtype=np.bool_)
    expanded = np.broadcast_to(token.reshape(k, t_bins, 1, 1, 1), occlusion.shape)
    if not np.array_equal(expanded, occlusion):
        raise WindowCacheError(
            "遮盖不是 token 区块结构：本缓存的紧凑表示不适用（不要静默退化，请检查 masks.py）"
        )
    return token


def write_index(directory: Path, index: WindowCacheIndex) -> None:
    """原子写 `index.json`（**汇总方**在全部 shard 落盘之后调用）。"""
    directory.mkdir(parents=True, exist_ok=True)
    _write_index(directory, index)


def windows_on_disk(directory: Path, index: WindowCacheIndex) -> int:
    """数一遍盘上真实的窗口数（写索引前的最后一道校验）。"""
    total = 0
    for shard in range(index.n_shards):
        path = _shard_dir(directory, shard) / "meta.npy"
        try:
            total += int(np.load(path, mmap_mode="r").shape[0])
        except OSError as exc:
            raise WindowCacheError(f"shard {shard} 缺失或不可读（{exc}）：{path}") from exc
    return total


def _write_index(directory: Path, index: WindowCacheIndex) -> None:
    payload = {
        "split": index.split,
        "fingerprint": index.fingerprint,
        "portable_fingerprint": index.portable_fingerprint,
        "n_windows": index.n_windows,
        "shard_windows": index.shard_windows,
        "t_bins": index.t_bins,
        "x_bins": index.x_bins,
        "sides": index.sides,
        "channels": index.channels,
        "feature_dim": index.feature_dim,
        "audio_dtype": index.audio_dtype,
        "audio_encoding": index.audio_encoding,
        "has_valid_domain": bool(index.has_valid_domain),
        "valid_domain_packed": bool(index.valid_domain_packed),
        "has_static_occlusion": bool(index.has_static_occlusion),
        "cleaning_version": int(index.cleaning_version),
        "version": index.version,
    }
    temporary = directory / (INDEX_FILENAME + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(directory / INDEX_FILENAME)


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


def write_cache_manifest(directory: Path, index: WindowCacheIndex) -> Path:
    """为随包校验落盘 `cache_manifest.json`（含全部分片 `.npy` SHA-256 与体积，RFC-0049 D2）。"""
    files: list[dict[str, Any]] = []
    total_bytes = 0
    for shard in range(index.n_shards):
        sdir = _shard_dir(directory, shard)
        if not sdir.is_dir():
            raise WindowCacheError(f"缺少 shard 目录 {sdir}")
        for npy_path in sorted(sdir.glob("*.npy")):
            size, sha = _sha256_file(npy_path)
            total_bytes += size
            files.append(
                {
                    "path": f"{sdir.name}/{npy_path.name}",
                    "size": size,
                    "sha256": sha,
                }
            )
    manifest = {
        "version": index.version,
        "cleaning_version": index.cleaning_version,
        "split": index.split,
        "fingerprint": index.fingerprint,
        "portable_fingerprint": index.portable_fingerprint,
        "audio_encoding": index.audio_encoding,
        "valid_domain_packed": bool(index.valid_domain_packed),
        "has_static_occlusion": bool(index.has_static_occlusion),
        "n_windows": index.n_windows,
        "n_shards": index.n_shards,
        "total_bytes": total_bytes,
        "files": files,
    }
    target = directory / CACHE_MANIFEST_FILENAME
    temporary = directory / (CACHE_MANIFEST_FILENAME + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)
    return target


def verify_window_cache_manifest(directory: Path) -> dict[str, Any]:
    """核验 `cache_manifest.json` 与所有分片 `.npy` 大小/SHA-256（失配即抛 `WindowCacheError`）。"""
    path = directory / CACHE_MANIFEST_FILENAME
    try:
        manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        files = manifest["files"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise WindowCacheError(f"cache_manifest.json 不可读或结构非法（{exc}）：{path}") from exc
    if not isinstance(files, list):
        raise WindowCacheError(f"cache_manifest.json 缺少 files 列表：{path}")
    for entry in files:
        rel = str(entry["path"])
        fpath = directory / rel
        if not fpath.is_file():
            raise WindowCacheError(f"缓存分片文件缺失：{fpath}")
        size, sha = _sha256_file(fpath)
        if size != int(entry["size"]) or sha != str(entry["sha256"]):
            raise WindowCacheError(
                f"缓存文件校验和/大小不匹配 {rel}："
                f"期望 ({entry['size']}, {str(entry['sha256'])[:12]}), "
                f"实际 ({size}, {sha[:12]})"
            )
    return manifest


def read_index(
    directory: Path,
    *,
    fingerprint: str | None = None,
    portable_fingerprint: str | None = None,
) -> WindowCacheIndex | None:
    """读索引；**任何异常 / 指纹不符 / 版本不符都返回 None**（调用方决定回退或 fail-fast）。"""
    path = directory / INDEX_FILENAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        index = WindowCacheIndex(**payload)
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("窗口缓存索引不可用（%s）：%s", exc, path)
        return None
    if index.version != WINDOW_CACHE_VERSION:
        logger.warning("窗口缓存版本 %d != %d：%s", index.version, WINDOW_CACHE_VERSION, path)
        return None
    if index.audio_encoding not in AUDIO_ENCODINGS:
        logger.warning("窗口缓存未知音频编码 %r：%s", index.audio_encoding, path)
        return None
    if fingerprint is not None and index.fingerprint != fingerprint:
        logger.warning(
            "窗口缓存指纹不符（存 %s / 算 %s）：%s",
            index.fingerprint[:12],
            fingerprint[:12],
            path,
        )
        return None
    if portable_fingerprint is not None and (
        not index.portable_fingerprint or index.portable_fingerprint != portable_fingerprint
    ):
        logger.warning(
            "窗口缓存便携指纹不符（存 %s / 算 %s）：%s",
            index.portable_fingerprint[:12],
            portable_fingerprint[:12],
            path,
        )
        return None
    return index


# ══════════════════════════════════════════════════════════════
# 读（训练路径）
# ══════════════════════════════════════════════════════════════


class _Shard:
    """一个 shard 的 `mmap` 只读视图（10 个数组，全部惰性分页）。

    为什么是 `mmap` 而不是 `np.load`：页缓存**跨 worker、跨 epoch 共享**
    —— 这是本方案「加 worker 不再吃内存」的全部依据；每个 worker 的私有内存近似为 0。
    """

    __slots__ = (
        "audio",
        "audio_min",
        "audio_ptr",
        "audio_scale",
        "counts_idx",
        "counts_ptr",
        "counts_val",
        "meta",
        "occl_ptr",
        "occl_tok",
        "tracks",
        "tracks_ptr",
        "valid_domain",
    )

    def __init__(
        self,
        directory: Path,
        *,
        has_valid_domain: bool = False,
        audio_encoding: AudioEncoding = "float32",
        has_static_occlusion: bool = True,
    ) -> None:
        # 逐项 np.load（不抽助手）：mmap 视图的类型各不相同，抽成 Any 会被 ANN401 拦下，
        # 而「显式列出数组」本身就是格式的一部分，写开更好读。
        def _load(name: str) -> Any:  # noqa: ANN401 - np.load 的重载对 mmap_mode 返回类型不收敛
            return np.load(directory / f"{name}.npy", mmap_mode="r")

        self.meta = _load("meta")
        self.counts_ptr = _load("counts_ptr")
        self.counts_idx = _load("counts_idx")
        self.counts_val = _load("counts_val")
        self.occl_ptr = _load("occl_ptr") if has_static_occlusion else None
        self.occl_tok = _load("occl_tok") if has_static_occlusion else None
        self.tracks_ptr = _load("tracks_ptr")
        self.tracks = _load("tracks")
        self.valid_domain = _load("valid_domain") if has_valid_domain else None
        self.audio_ptr = _load("audio_ptr")
        self.audio = _load("audio")
        self.audio_min = _load("audio_min") if audio_encoding == "uint8_chan" else None
        self.audio_scale = _load("audio_scale") if audio_encoding == "uint8_chan" else None

    def __len__(self) -> int:
        return int(self.meta.shape[0])


class WindowCacheReader:
    """窗口缓存的只读视图：`index -> PairSample`，**不读谱面、不读特征缓存**。

    Args:
        directory: 本 split 的缓存目录。
        index: `index.json` 解出的索引。
        rows: 与构建期**同一份、同一顺序**的行序列（`song_key` / `chart_path`
            等逐行字段从它取，缓存里不重复存）。
        split: split 名（原样带进 `PairSample`）。
        shard_cache: 同时驻留的 shard 数（LRU）。取批顺序跨桶轮转 ⇒ 命中率不高，
            因此只用来吸收同 shard 内的连续访问。
    """

    def __init__(
        self,
        directory: Path,
        index: WindowCacheIndex,
        rows: Sequence[PairRow],
        *,
        split: str,
        shard_cache: int = 4,
        row_offset: int = 0,
    ) -> None:
        self._directory = directory
        self._index = index
        self._rows = rows
        self._split = split
        self._shard_cache = max(1, int(shard_cache))
        self._row_offset = int(row_offset)
        self._shards: OrderedDict[int, _Shard] = OrderedDict()
        self._chart_onsets: dict[int, tuple[int, int, int, int]] | None = None

    def __getstate__(self) -> dict[str, Any]:
        """spawn worker 时剥掉 mmap shard LRU 与惰性汇总表，避免跨进程序列化 memmap 句柄。"""
        return {k: v for k, v in self.__dict__.items() if k not in ("_shards", "_chart_onsets")}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._shards = OrderedDict()
        self._chart_onsets = None

    def _ensure_chart_onsets(self) -> dict[int, tuple[int, int, int, int]]:
        """一次性扫描分片稀疏计数，按 `row_index` 聚合整谱 4 类起手音符总数（零缓存重构建）。"""
        if self._chart_onsets is not None:
            return self._chart_onsets
        from beatmorph.data.dataset import ONSET_STYLE_CHANNELS

        n_rows = max(1, len(self._rows))
        totals = np.zeros((n_rows, int(self._index.channels)), dtype=np.int64)
        channels = int(self._index.channels)
        for shard_id in range(self._index.n_shards):
            shard = self._shard(shard_id)
            row_ids = np.asarray(shard.meta[:, 6], dtype=np.int64)
            ptr = np.asarray(shard.counts_ptr, dtype=np.int64)
            lengths = np.diff(ptr)
            n_entries = int(lengths.sum())
            if n_entries <= 0:
                continue
            ev_rows = np.repeat(row_ids, lengths)
            ev_chans = np.asarray(shard.counts_idx[:n_entries], dtype=np.int64) % channels
            ev_vals = np.asarray(shard.counts_val[:n_entries], dtype=np.int64)
            valid = (ev_rows >= 0) & (ev_rows < n_rows)
            if not bool(valid.all()):
                ev_rows = ev_rows[valid]
                ev_chans = ev_chans[valid]
                ev_vals = ev_vals[valid]
            np.add.at(totals, (ev_rows, ev_chans), ev_vals)
        mapping: dict[int, tuple[int, int, int, int]] = {}
        c0, c1, c2, c3 = ONSET_STYLE_CHANNELS
        for r_idx in range(len(self._rows)):
            mapping[r_idx] = (
                int(totals[r_idx, c0]),
                int(totals[r_idx, c1]),
                int(totals[r_idx, c2]),
                int(totals[r_idx, c3]),
            )
        self._chart_onsets = mapping
        return mapping

    def __len__(self) -> int:
        return self._index.n_windows

    @property
    def index(self) -> WindowCacheIndex:
        """底层索引（诊断用）。"""
        return self._index

    def sample(  # noqa: PLR0912, PLR0915
        self,
        index: int,
        *,
        dynamic_cosine_seed: int | None = None,
        allow_full_mask: bool = False,
        full_mask_prob: float | None = None,
        stage_slice_prob: float = 0.5,
        permute_lines: bool = False,
        permute_seed: int = 0,
        mixed_topology: bool = False,
        fast_sparse: bool = False,
    ) -> PairSample:
        """重建第 `index` 个窗口的 `PairSample`（支持稀疏零 6D 分配与混合拓扑遮盖）。"""
        from beatmorph.core.contracts import BpmPoint
        from beatmorph.data.dataset import (
            _OCCLUSION_SEED_STEP,
            _SEED_MODULUS,
            MAX_OCCLUSION_SEED_ATTEMPTS,
            ONSET_STYLE_CHANNELS,
            PairSample,
            _window_seed,
            compute_smoothed_style_ratios,
            line_slot_permutation,
        )
        from beatmorph.generation.masks import (
            DEFAULT_FULL_MASK_PROB,
            assert_hold_pairs_not_split_sparse,
            build_event_token_occlusion_from_sparse,
            sample_cosine_occlusion_ratio,
        )

        shard_id, local = self._index.shard_of(index)
        shard = self._shard(shard_id)
        meta = shard.meta[local]
        k = int(meta[0])
        shape = (k, self._index.t_bins, self._index.x_bins, self._index.sides, self._index.channels)
        c_start, c_stop = int(shard.counts_ptr[local]), int(shard.counts_ptr[local + 1])
        nz_idx = np.asarray(shard.counts_idx[c_start:c_stop], dtype=np.int64)
        nz_val = np.asarray(shard.counts_val[c_start:c_stop], dtype=np.int64)
        local_row_index = int(meta[6])
        global_row_index = local_row_index + self._row_offset
        window_index = int(meta[7])
        if dynamic_cosine_seed is not None:
            w_seed = _window_seed(dynamic_cosine_seed, global_row_index, window_index)
            eff_full_prob = (
                DEFAULT_FULL_MASK_PROB if full_mask_prob is None else float(full_mask_prob)
            )
            ratio = sample_cosine_occlusion_ratio(
                seed=w_seed ^ 0x9E3779B9,
                full_mask_prob=(eff_full_prob if allow_full_mask else 0.0),
            )
            token, _attempts, _degraded = build_event_token_occlusion_from_sparse(
                shape,
                nz_idx,
                nz_val,
                ratio=ratio,
                seed=w_seed,
                max_attempts=MAX_OCCLUSION_SEED_ATTEMPTS,
                seed_step=_OCCLUSION_SEED_STEP,
                seed_modulus=_SEED_MODULUS,
                allow_full_mask=allow_full_mask,
                mixed_topology=mixed_topology,
                stage_slice_prob=float(stage_slice_prob),
            )
        else:
            if shard.occl_ptr is None or shard.occl_tok is None:
                raise WindowCacheError(
                    "该缓存构建时跳过了静态遮盖（has_static_occlusion=False），"
                    "仅支持动态余弦遮盖或 _remask 重算"
                )
            token = np.zeros((k, self._index.t_bins), dtype=np.bool_)
            o_start, o_stop = int(shard.occl_ptr[local]), int(shard.occl_ptr[local + 1])
            if o_stop > o_start:
                token.reshape(-1)[shard.occl_tok[o_start:o_stop]] = True
        assert_hold_pairs_not_split_sparse(shape, nz_idx, token)
        token_t = torch.as_tensor(token, dtype=torch.bool)
        t_start, t_stop = int(shard.tracks_ptr[local]), int(shard.tracks_ptr[local + 1])
        tracks = torch.as_tensor(
            np.array(shard.tracks[t_start:t_stop], dtype=np.float32, copy=True)
        )
        valid_domain_mask: torch.Tensor | None = None
        if shard.valid_domain is not None:
            raw_vdm = shard.valid_domain[t_start:t_stop]
            if self._index.valid_domain_packed:
                vdm_np = np.unpackbits(raw_vdm, axis=-1, count=self._index.t_bins).astype(np.bool_)
            else:
                vdm_np = np.array(raw_vdm, dtype=np.bool_, copy=True)
            valid_domain_mask = torch.as_tensor(vdm_np)

        perm_np: NDArray[np.int64] | None = None
        if permute_lines and k > 1:
            perm_np = np.asarray(
                line_slot_permutation(
                    k, seed=_window_seed(permute_seed, global_row_index, window_index)
                ),
                dtype=np.int64,
            )
            perm = torch.as_tensor(perm_np, dtype=torch.long)
            tracks = tracks[perm].contiguous()
            token_t = token_t[perm].contiguous()
            if valid_domain_mask is not None:
                valid_domain_mask = valid_domain_mask[perm].contiguous()

        counts_t: torch.Tensor | None = None
        occlusion_t: torch.Tensor | None = None
        sparse_counts_tok: torch.Tensor | None = None
        sparse_event_kt: torch.Tensor | None = None
        sparse_event_cell: torch.Tensor | None = None
        sparse_event_val: torch.Tensor | None = None
        if fast_sparse:
            cells_per_token = (
                int(self._index.x_bins) * int(self._index.sides) * int(self._index.channels)
            )
            t_bins = int(self._index.t_bins)
            counts_tok_np = np.zeros((k, t_bins), dtype=np.int16)
            if nz_idx.size > 0:
                tok_flat = nz_idx // cells_per_token
                k_idx = tok_flat // t_bins
                t_idx = tok_flat % t_bins
                cell_idx = nz_idx % cells_per_token
                np.add.at(counts_tok_np, (k_idx, t_idx), nz_val)
                if perm_np is not None:
                    counts_tok_np = counts_tok_np[perm_np]
                    inv_perm = np.empty(k, dtype=np.int64)
                    inv_perm[perm_np] = np.arange(k, dtype=np.int64)
                    k_idx = inv_perm[k_idx]
                sparse_event_kt = torch.as_tensor(
                    np.stack([k_idx, t_idx], axis=-1), dtype=torch.int32
                )
                sparse_event_cell = torch.as_tensor(cell_idx, dtype=torch.int32)
                sparse_event_val = torch.as_tensor(nz_val, dtype=torch.float32)
            else:
                sparse_event_kt = torch.zeros((0, 2), dtype=torch.int32)
                sparse_event_cell = torch.zeros((0,), dtype=torch.int32)
                sparse_event_val = torch.zeros((0,), dtype=torch.float32)
            sparse_counts_tok = torch.as_tensor(counts_tok_np, dtype=torch.int16)
        else:
            counts = np.zeros(shape, dtype=np.int16)
            if c_stop > c_start:
                counts.reshape(-1)[nz_idx] = shard.counts_val[c_start:c_stop]
            counts_t = torch.as_tensor(counts)
            if perm_np is not None:
                counts_t = counts_t[torch.as_tensor(perm_np, dtype=torch.long)].contiguous()
            occlusion_t = token_t.reshape(k, self._index.t_bins, 1, 1, 1).expand(shape)

        a_start, a_stop = int(shard.audio_ptr[local]), int(shard.audio_ptr[local + 1])
        raw_audio = shard.audio[a_start:a_stop]
        if self._index.audio_encoding == "uint8_chan":
            assert shard.audio_min is not None
            assert shard.audio_scale is not None
            mn_f32 = np.asarray(shard.audio_min[local], dtype=np.float32)
            sc_f32 = np.asarray(shard.audio_scale[local], dtype=np.float32)
            audio = np.asarray(raw_audio, dtype=np.float32) * sc_f32 + mn_f32
        else:
            audio = np.array(raw_audio, dtype=np.float32, copy=True)
        row = self._rows[local_row_index]
        diff_val = float(meta[3])
        if diff_val <= 0.0:
            diff_val = 1.0
        chans_slice = (
            nz_idx % int(self._index.channels) if nz_idx.size > 0 else np.zeros(0, dtype=np.int64)
        )
        win_onsets = (
            int(nz_val[chans_slice == ONSET_STYLE_CHANNELS[0]].sum()) if nz_idx.size > 0 else 0,
            int(nz_val[chans_slice == ONSET_STYLE_CHANNELS[1]].sum()) if nz_idx.size > 0 else 0,
            int(nz_val[chans_slice == ONSET_STYLE_CHANNELS[2]].sum()) if nz_idx.size > 0 else 0,
            int(nz_val[chans_slice == ONSET_STYLE_CHANNELS[3]].sum()) if nz_idx.size > 0 else 0,
        )
        chart_onsets = self._ensure_chart_onsets().get(local_row_index, (0, 0, 0, 0))
        style_ratios = compute_smoothed_style_ratios(chart_onsets, win_onsets)
        return PairSample(
            audio_emb=torch.as_tensor(audio, dtype=torch.float32),
            frame_rate=MERT_FRAME_RATE_HZ,
            line_tracks=tracks,
            line_mask=torch.ones(k, dtype=torch.bool),
            difficulty=torch.tensor(diff_val, dtype=torch.float32),
            grid=FieldGrid(
                x_bins=self._index.x_bins,
                t_bins=self._index.t_bins,
                bpm_points=(BpmPoint(time_beats=0.0, bpm=float(meta[1])),),
            ),
            counts=counts_t,
            occlusion=occlusion_t,
            chart_id=row.chart_id,
            song_key=row.song_key,
            split=self._split,
            pair_index=global_row_index,
            window_index=window_index,
            tau_start=float(meta[2]),
            chart_path=row.chart_path,
            feature_key=row.feature_key,
            audio_frame_start=int(meta[4]),
            audio_padded_frames=int(meta[5]),
            valid_domain_mask=valid_domain_mask,
            tau_start_bins=int(meta[8]),
            style_ratios=style_ratios,
            token_occlusion=token_t,
            sparse_counts_tok=sparse_counts_tok,
            sparse_event_kt=sparse_event_kt,
            sparse_event_cell=sparse_event_cell,
            sparse_event_val=sparse_event_val,
        )

    # ── 廉价读数（**不物化稠密数组、不读音频**）──────────────────
    def event_count(self, index: int) -> int:
        """窗口内的**事件数**（= 稀疏计数之和）。

        为什么需要它（RFC-0039 R2）：val 集合要**按事件密度分层**抽样，而「这个窗口有多密」
        只有物化一次才知道——无缓存路径 0.85 s/窗（全 val split 要 17 h），所以只能从缓存读。
        代价是 10 个 mmap 数组里的两个（counts_ptr / counts_val），微秒级。

        口径：`build_target` 的每个事件恰好落进一个格子，Hold 的两端各计 1 ⇒ 稀疏计数之和
        就是窗口的事件数（与 `PairSample.counts.sum()` 逐位一致，护栏见
        `tests/unit/data/test_window_cache_event_count.py`）。
        """
        shard_id, local = self._index.shard_of(index)
        shard = self._shard(shard_id)
        start, stop = int(shard.counts_ptr[local]), int(shard.counts_ptr[local + 1])
        if stop <= start:
            return 0
        return int(np.asarray(shard.counts_val[start:stop], dtype=np.int64).sum())

    def line_count(self, index: int) -> int:
        """窗口的 **K**（判定线条数；缓存的 `meta[0]`）。同上：只为分层与构成记账。"""
        shard_id, local = self._index.shard_of(index)
        return int(self._shard(shard_id).meta[local][0])

    def window_entries(self) -> tuple[tuple[int, int, int, float, int, int], ...]:
        """直接从分片 `meta.npy` + `counts_ptr.npy` 扫描全部窗口元数据（不碰原谱/特征文件）。

        Returns:
            按全局顺序排列的 `(row_index, window_index, tau_start_bins, bpm_eff, n_events, k)`。
        """
        entries: list[tuple[int, int, int, float, int, int]] = []
        for shard_id in range(self._index.n_shards):
            shard = self._shard(shard_id)
            meta = np.asarray(shard.meta, dtype=np.float64)
            ptr = np.asarray(shard.counts_ptr, dtype=np.int64)
            val = shard.counts_val
            for local in range(int(meta.shape[0])):
                start, stop = int(ptr[local]), int(ptr[local + 1])
                n_ev = int(np.asarray(val[start:stop], dtype=np.int64).sum()) if stop > start else 0
                entries.append(
                    (
                        int(meta[local, 6]) + self._row_offset,
                        int(meta[local, 7]),
                        int(meta[local, 8]),
                        float(meta[local, 1]),
                        n_ev,
                        int(meta[local, 0]),
                    )
                )
        return tuple(entries)

    def _shard(self, shard_id: int) -> _Shard:
        cached = self._shards.get(shard_id)
        if cached is not None:
            self._shards.move_to_end(shard_id)
            return cached
        loaded = _Shard(
            _shard_dir(self._directory, shard_id),
            has_valid_domain=self._index.has_valid_domain,
            audio_encoding=self._index.audio_encoding,
            has_static_occlusion=self._index.has_static_occlusion,
        )
        self._shards[shard_id] = loaded
        while len(self._shards) > self._shard_cache:
            self._shards.popitem(last=False)
        return loaded


class CompositeWindowCacheReader:
    """多卷窗口缓存复合只读视图（RFC-0054 P0：无缝拼接 Volume 0 + Volume 1 且支持行级剔除）。

    特点：
    - 完全支持 `pickle` / Windows `spawn` DataLoader（仅持紧凑 int32 映射与可序列化的子阅读器）；
    - 自动兼容 Volume 0 尾分片不满 `DEFAULT_SHARD_WINDOWS` 的情况（绝不跨越 `divmod` 索引）。
    """

    def __init__(
        self,
        readers: Sequence[WindowCacheReader],
        *,
        excluded_rows: Sequence[int] | set[int] = (),
        max_rows: int | None = None,
    ) -> None:
        self._readers = tuple(readers)
        self._excluded_rows = frozenset(int(r) for r in excluded_rows)
        self._max_rows = None if max_rows is None else int(max_rows)
        vol_idx: list[int] = []
        local_idx: list[int] = []
        kept_entries: list[tuple[int, int, int, float, int, int]] = []
        for v_i, reader in enumerate(self._readers):
            for l_i, entry in enumerate(reader.window_entries()):
                row_i = int(entry[0])
                if row_i in self._excluded_rows:
                    continue
                if self._max_rows is not None and row_i >= self._max_rows:
                    continue
                vol_idx.append(v_i)
                local_idx.append(l_i)
                kept_entries.append(entry)
        self._vol_idx = np.asarray(vol_idx, dtype=np.int32)
        self._local_idx = np.asarray(local_idx, dtype=np.int32)
        self._entries = tuple(kept_entries)

    def __len__(self) -> int:
        return int(self._vol_idx.shape[0])

    @property
    def readers(self) -> tuple[WindowCacheReader, ...]:
        """底层子卷只读视图列表。"""
        return self._readers

    def _resolve(self, index: int) -> tuple[int, int]:
        total = int(self._vol_idx.shape[0])
        pos = index + total if index < 0 else index
        if not 0 <= pos < total:
            raise IndexError(f"复合窗口下标 {index} 越界（共 {total} 个窗口）")
        return int(self._vol_idx[pos]), int(self._local_idx[pos])

    def sample(
        self,
        index: int,
        *,
        dynamic_cosine_seed: int | None = None,
        allow_full_mask: bool = False,
        full_mask_prob: float | None = None,
        stage_slice_prob: float = 0.5,
        permute_lines: bool = False,
        permute_seed: int = 0,
        mixed_topology: bool = False,
        fast_sparse: bool = False,
    ) -> PairSample:
        """按全局活跃窗口下标委托给对应子卷重建 `PairSample`。"""
        v_i, l_i = self._resolve(index)
        return self._readers[v_i].sample(
            l_i,
            dynamic_cosine_seed=dynamic_cosine_seed,
            allow_full_mask=allow_full_mask,
            full_mask_prob=full_mask_prob,
            stage_slice_prob=stage_slice_prob,
            permute_lines=permute_lines,
            permute_seed=permute_seed,
            mixed_topology=mixed_topology,
            fast_sparse=fast_sparse,
        )

    def event_count(self, index: int) -> int:
        """第 `index` 个活跃窗口的事件数。"""
        v_i, l_i = self._resolve(index)
        return self._readers[v_i].event_count(l_i)

    def line_count(self, index: int) -> int:
        """第 `index` 个活跃窗口的判定线条数 K。"""
        v_i, l_i = self._resolve(index)
        return self._readers[v_i].line_count(l_i)

    def window_entries(self) -> tuple[tuple[int, int, int, float, int, int], ...]:
        """按活跃全局顺序返回全部窗口元数据 `(row_index, window_index, tau_start_bins, bpm_eff, n_events, k)`。"""
        return self._entries


def open_composite_window_cache(
    split_dir: Path,
    rows: Sequence[PairRow],
    *,
    split: str,
    expected_cleaning_version: int | None = CLEANING_VERSION,
) -> CompositeWindowCacheReader:
    """根据 `<split_dir>/volumes.json` 打开并校验多卷复合窗口缓存（fail-closed）。"""
    spec_path = split_dir / VOLUMES_FILENAME
    try:
        payload = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WindowCacheError(f"无法读取多卷挂载清单 {spec_path}：{exc}") from exc
    if not isinstance(payload, dict) or int(payload.get("schema_version", 0)) != 1:
        raise WindowCacheError(f"多卷清单格式/版本非法：{spec_path}")
    decl_split = str(payload.get("split") or split)
    if decl_split != split:
        raise WindowCacheError(f"多卷清单 split={decl_split!r} 与当前 {split!r} 不符")
    decl_clean = payload.get("cleaning_version")
    if (
        expected_cleaning_version is not None
        and decl_clean is not None
        and int(decl_clean) != int(expected_cleaning_version)
    ):
        raise WindowCacheError(
            f"多卷清单 cleaning_version={decl_clean} != 期望 {expected_cleaning_version}"
        )
    vol_specs = payload.get("volumes")
    if not isinstance(vol_specs, list) or not vol_specs:
        raise WindowCacheError(f"多卷清单缺少非空 volumes 列表：{spec_path}")

    declared_rows = sum(int(v["n_rows"]) for v in vol_specs)
    if len(rows) > declared_rows:
        raise WindowCacheError(
            f"清单行数 {len(rows)} 超过多卷声明容量 {declared_rows}（{spec_path}）"
        )

    readers: list[WindowCacheReader] = []
    for spec in vol_specs:
        vol_name = str(spec["dir"])
        row_offset = int(spec["row_offset"])
        n_rows = int(spec["n_rows"])
        if row_offset >= len(rows):
            continue
        vol_dir = split_dir / vol_name
        index = read_index(vol_dir)
        if index is None:
            raise WindowCacheError(f"子卷索引不可用：{vol_dir}")
        if expected_cleaning_version is not None and int(index.cleaning_version) != int(
            expected_cleaning_version
        ):
            raise WindowCacheError(
                f"子卷 {vol_name} cleaning_version={index.cleaning_version} != 期望 {expected_cleaning_version}"
            )
        on_disk = windows_on_disk(vol_dir, index)
        if on_disk != index.n_windows:
            raise WindowCacheError(
                f"子卷分片不完整 {vol_dir}（盘上 {on_disk} != 索引 {index.n_windows}）"
            )
        sub_rows = list(rows[row_offset : min(len(rows), row_offset + n_rows)])
        readers.append(
            WindowCacheReader(
                vol_dir,
                index,
                sub_rows,
                split=split,
                row_offset=row_offset,
            )
        )
    if not readers:
        raise WindowCacheError(f"多卷清单 {spec_path} 在当前行数 {len(rows)} 下未挂载任何子卷")
    excluded = [int(r) for r in payload.get("excluded_rows", ())]
    return CompositeWindowCacheReader(readers, excluded_rows=excluded, max_rows=len(rows))
