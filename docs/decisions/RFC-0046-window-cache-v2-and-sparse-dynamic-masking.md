# RFC-0046：无压缩二进制/稀疏窗口缓存 v2 与毫秒级动态余弦遮盖（clean_dataset 预落盘 + workers=16）

> 状态：**已采纳**（2026-12-10，由用户针对 600 谱面验证运行吞吐瓶颈直接指令触发）
> 涉及模块：`beatmorph/generation/masks.py`、`beatmorph/data/window_cache.py`、`beatmorph/data/window_build.py`、`beatmorph/data/dataset.py`、`beatmorph/cli/build_windows.py`、`scripts/clean_dataset.py`、`configs/phigros_masked.yaml`
> 关联前置：[RFC-0034](RFC-0034-data-supply-throughput.md)（计划/物化/搬运分离）、[RFC-0035](RFC-0035-chart-side-redundancy.md)（窗口预切缓存）、[RFC-0041](RFC-0041-phira-runtime-cleaning-and-censored-domain.md)（五层 prpr 清洗与 `valid_domain_mask`）、[RFC-0043](RFC-0043-unbiased-measure-loss-and-continuous-masking.md)（连续余弦遮盖）、[RFC-0045](RFC-0045-cross-window-grad-accum-and-unbiased-clipping.md)（跨窗梯度累积）

## 1. 背景与实测瓶颈

在 600 谱面（`train=451 / 47,889 窗`, `data.workers=6`, `clean_chart=true`, `world_space_tracks=true`, `occlusion_schedule="cosine"`）的 CUDA 实跑（`runs/verify_600charts_rfc0045/20261210-075648`）中，step `2121..2140` 均值显示：

- **端到端步时**：`step_time_s = 2.756s`，其中 `data_time_s = 1.118s`（**40.6% 主线程等数据**）+ `compute_time_s = 1.637s`。
- **主机资源**：24 物理/逻辑核、33.7 GiB 物理内存、Windows `CommitLimit = 52.31 GiB`（未缓存 6 worker 私有提交已占 `~1.85 GiB/worker`，总提交 `35.27 / 52.31 GiB`）。

逐阶段 CPU 剖析真实 `train` 窗口（`task-435` / `task-441`）揭示两大毫秒级瓶颈：

1. **整谱重复解析 + 五层清洗（LRU 命中率≈0%）**：`plan_epoch` 跨桶轮转发牌导致每次冷取谱面重做 JSON 解析与 L2/L3 清洗耗时 **`382–2,052 ms/窗`**（含特征解压与世界系轨道/删失域重建共 `+43–103 ms/窗`）。
   - 同时，`DatasetConfig.__post_init__` 在旧版 v1 缓存因未持久化 `valid_domain_mask` 与 `tau_start_bins` 而硬禁止 `clean_chart=true` / `world_space_tracks=true` 与 `window_cache_dir` 共存。
2. **动态余弦遮盖在稠密张量上反复扫 10M 格**：`build_occlusion` 对每个 `(K, 192, 128, 2, 5)` 窗口构造多个稠密 `bool` / `float32` 张量并调用 5D 邻域移位 `neighbor_leak_rate`（`_stats` 随后在 `_window_occlusion` 中直接丢弃），单次尝试 **`78.5 ms`**，遇上稀疏窗最多 8 次重掷种子时单窗飙到 **`324–885 ms`**！

## 2. 决策方案

### 2.1 无压缩二进制/稀疏窗口缓存 v2（`WINDOW_CACHE_VERSION = 2`）

将「JSON 解析 + 五层 `prpr` 清洗 + 计数稀疏压缩 + 世界系事件轨 + `valid_domain_mask` + `tau_start_bins` + 音频切片」在 `clean_dataset.py` 阶段一次性物化为无压缩 `.npy` `mmap_mode="r"` 分片缓存：

- `WINDOW_CACHE_VERSION` 从 `1` 升至 `2`，保证旧 v1 目录自动失效不误读；
- `META_COLUMNS` 新增第 9 列 `tau_start_bins`；
- `WindowCacheIndex` 新增 `has_valid_domain: bool = False`，当启用 `clean_chart=True` 时随 `tracks_ptr.npy` 对齐落盘 `valid_domain.npy` (`(sum_K, T) bool`)；
- 解除 `DatasetConfig.__post_init__` 中 `clean_chart` / `world_space_tracks` 与 `window_cache_dir` 的互斥限制（保留 `scorable_target=True` 与 `window_cache_dir` 的互斥校验）。

### 2.2 O(nnz + K·T) 毫秒级稀疏/token 动态余弦遮盖（逐位等价）

在 `beatmorph/generation/masks.py` 新增与稠密参考路径 **100% 逐位一致 (`torch.equal`)** 的稀疏/token 快路径：

- `assert_hold_pairs_not_split_sparse`：仅遍历非零稀疏下标重建 Hold 配对并在 `(K, T)` token 位图上做 `O(nnz)` 断言；
- `build_event_token_occlusion_from_sparse`：复刻 `_hold_pairs` → `_units` → `permutation(seed)` → `dilute_with_empty_tokens(seed + 977)` → Union-Find `close_hold_pairs` → `r < 1` 判定与 8 次重掷，全部在稀疏非零项与 `(K, T)` 扁平布尔数组上完成，单窗降到 **< 1 ms**；
- `WindowCacheReader.sample(..., dynamic_cosine_seed=seed)` 与 `ChartPairDataset._window_occlusion` 直接复用该快路径，`ChartPairDataset.__getitem__` 在 `window_cache` + `occlusion_schedule="cosine"` + `occlusion_granularity="event"` 下无需再触发 `_ensure_plan()` 或二次张量分配。

### 2.3 `clean_dataset.py` 集成与 `data.workers=16`

- `scripts/clean_dataset.py` 默认在输出 `pairs.json` 后自动构建 `<root>/window_cache`（支持 `--config-name`、`--window-cache-dir`、`--no-window-cache`、`--cache-jobs`），并新增 `--cache-only` 模式，可在**不修改 `pairs.json` 内容与 SHA-1（保持断点续训 `data_rev` 一致）**的前提下为现有数据集补建缓存；
- 启用 `mmap_mode="r"` 后，worker 不再驻留整谱与完整特征 LRU，私有提交内存回落到 PyTorch DLL 基础开销；在 24 核 / `52.31 GiB` CommitLimit 主机上将 `configs/phigros_masked.yaml` 中 `data.workers` 设为 **`16`**（留出 8 核给 CUDA 主循环、OS 与 TensorBoard）并设 `data.window_cache_dir: data/processed/window_cache`（两者均在 `RESUME_IGNORED_KEYS` 内，支持原实验无缝 `--resume latest`）。

## 3. 验收标准

1. `WindowCacheReader.sample`（含 `clean_chart=true` + `world_space_tracks=true` + `occlusion_schedule="cosine"`）与无缓存 `ChartPairDataset.__getitem__` **逐窗口、逐字段 `torch.equal` 逐位一致**（含 `valid_domain_mask` 与 `tau_start_bins`）。
2. `build_event_token_occlusion_from_sparse` 在空窗、单 Hold 退化、Hold 链传递闭包、多事件同格碰撞、30 组随机种子与比例下与稠密路径 `torch.equal`。
3. 600 谱面 run 通过 `--cache-only` 保持 `pairs.json` SHA-1 不变并 `--resume latest` 成功续训，`data_time_s` 与 `perf/data_share` 显著下降且不触发 Windows `WinError 1455`。
