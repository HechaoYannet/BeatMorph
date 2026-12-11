# RFC-0049：便携瘦身窗口缓存 v3（`uint8_chan` 时序保真量化 / 独立指纹）与 AMD 55G VRAM 切片长训方案

> 状态：**已采纳**（2026-12-11，经实证扰动审计修订后由决策者批准实施）
> 涉及模块：`beatmorph/data/window_cache.py`、`beatmorph/data/window_build.py`、`beatmorph/data/dataset.py`、`beatmorph/cli/build_windows.py`、`beatmorph/infra/checkpoint.py`、`beatmorph/infra/config/schema.py`、`beatmorph/infra/train_loop.py`、`scripts/clean_dataset.py`、`configs/phigros_masked.yaml`、`configs/phigros_masked_amd.yaml`
> 关联前置：[RFC-0034](RFC-0034-data-supply-throughput.md)（计划/物化/搬运分离）、[RFC-0035](RFC-0035-chart-side-redundancy.md)（窗口预切缓存）、[RFC-0041](RFC-0041-phira-runtime-cleaning-and-censored-domain.md)（五层 prpr 清洗与 `valid_domain_mask`）、[RFC-0042](RFC-0042-peri-ln-adaln-zero-qknorm-axial-backbone.md)（轴向主干与物理轨道编码器）、[RFC-0045](RFC-0045-cross-window-grad-accum-and-unbiased-clipping.md)（跨窗梯度累积）、[RFC-0046](RFC-0046-window-cache-v2-and-sparse-dynamic-masking.md)（窗口缓存 v2 与稀疏动态遮盖）、[RFC-0047](RFC-0047-token-level-count-fill-and-reveal-commit.md)（E2E 计数回填）、[RFC-0048](RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md)（宿主重绑降低平均线数 `K` 与 `CLEANING_VERSION=2`）

---

## 1. 背景、环境约束与实测诊断

### 1.1 本地全库资产与目标算力对比

全库抓取与 MERT-v1-330M 离线特征提取已于本地完成，核心落盘体量如下：

| 资产 | 规模 / 数量 | 本地实测占用 |
|---|---|---|
| 有效 RPE 谱面（`data/processed/charts/`） | `8,883` 张（`tier`: `gold=506`, `silver=8,377`；`ranked=469`） | `33.06 GB` |
| 去重音频（`data/processed/audio/`） | `8,418` 个（清单引用唯一音频 `8,395` 个） | `41.50 GB` |
| MERT-v1-330M 特征缓存（`data/processed/features/`，`store`） | `8,313 / 8,395` 对 `.npz` + `.meta.json`（覆盖率 `99.02%`，`float16`） | `180.94 GB` |
| 600 谱面试点窗口缓存 `v2`（`window_cache`） | `572` 张谱面（train `47,889` / val `6,199` 窗） | `26.39 GB` |
| 单次训练检查点（`runs/.../checkpoints/`） | `step-*.pt` / `best.pt` | `164.12 MB` / `63.01 MB` |

目标训练机资源约束对比：

| 维度 | 本地机 | ModelScope 备选机 | **首选目标：AMD GPU 实例** |
|---|---|---|---|
| GPU / 显存 | RTX 5070 Laptop / 8 GB | CUDA（有限时长） | **55 GB VRAM（有 150 GPU 时可用）** |
| CPU | 24 核 | 8 核 | **23 核** |
| 存储配额 | `D:` 剩 `545.98 GB` | 持久盘 `100 GB`（最大未知） | **持久盘 `25 GB`，带持久化总盘上限 `190 GB`** |
| 运行限制 | 上行带宽受限 | 禁外网 | **单实例最长连续开机 `8 小时`，超时自动关机** |

### 1.2 实测诊断：3 个决定方案走向的关键事实

在制定迁移与压缩方案前，对当前 `data/processed` 与 `window_cache v2` 样本进行了实测核查：

1. **`window_cache v2` 体积虚胖 2× 的根因**：
   - 统计 `572` 谱面 `v2` 缓存各文件总大小：`audio.npy` 独占 **`21.79 / 26.39 GB`（82.6%）**，`tracks.npy` 占 **`4.05 GB`（15.3%）**，`occl_tok.npy` 占 `0.34 GB`（1.3%），`valid_domain.npy` 占 `0.20 GB`（0.8%），其余稀疏计数与指针合计 `< 0.01 GB`。
   - 根因在于 [window_build.py](../../beatmorph/data/window_build.py#L58-L61) 硬编码 `AUDIO_DTYPE = "float32"`，把原本已是 `float16` 的 MERT 特征升为 `float32` 落盘。按 `572` 张实测比例线性外推，全库 `~8,800` 张 `v2` 缓存将达到 **`~406 GB`**，远超 AMD 实例 `190 GB` 磁盘上限，也难以通过本地慢速上行上传。
2. **真实模型微扰与量化口径实证审计（`best.pt` @ step 5500，24 个真实 `val` 窗口）**：
   - 原提案的逐帧仿射 `uint8_frame`（沿通道维 `axis=-1` 求 `min/scale`）虽然帧向量相对 L2 为 `2.85%`、单窗 `Δval/ratio = -0.000082`，但在 `_aligned_audio` 的帧差分 `delta = audio[:, frame] - audio[:, frame-1]` 上由于相邻帧使用了不同的 `scale_t`，**引入了 `8.88%` 的时序 onset 差分相对 L2 噪声**，反向梯度相对 L2 误差为 `2.00%`（余弦 `0.999781`）。
   - 经审计修订为 **窗口级逐通道时序连贯量化 `uint8_chan`（沿时间维 `axis=0` 求 `min/scale`，每个窗口存 `(1024,)` `fp16` `min/scale`，仅 `+3.5 KiB/窗 ≈ +2.9%` 体积）**：
     - 同一窗口同一通道共享同一个缩放因子，彻底消除跨帧缩放抖动；
     - 实测全维度大幅收敛：**反量化耗时 `0.056 µs/窗`（4× 快于 `uint8_frame`）**，帧向量相对 L2 **`0.93%`（3.1× 更准）**，**onset 差分相对 L2 从 `8.88%` 暴降至 `3.39%`**，`Δval/ratio = -0.000001`（缩小 `82×`），输出场 `lam` 相对 L2 `0.42%`，**反向传播梯度相对 L2 `0.43%`（余弦 `0.999962`，缩小 `4.7×`）**。
3. **两个必须提前绕开的隐蔽陷阱**：
   - **陷阱 A（`tracks.npy` 禁止直接降成 `fp16` / `bf16`）**：实测 `tracks.npy` 各物理通道取值与误差如下：
     - `ch0`（moveX）：`[-1507, 2000]`，`fp16` max_err `0.50` / `bf16` max_err `3.996`
     - `ch1`（moveY）：`[-3280, 3000]`，`fp16` max_err `1.00` / `bf16` max_err `8.000`
     - **`ch2`（rotation 度）**：`[-535, 100000]` —— 直接转 `fp16` 会**溢出成 `+inf`**（`fp16` 最大有限值 `65504`）；直接转 `bf16` 虽不溢出但 `max_abs` 误差高达 **`160.0°`**，会直接破坏 [model.py](../../beatmorph/generation/model.py#L577-L579) 中 `_PhysicalTrackEncoder` 的 `sin/cos` 周期嵌入。
     - `ch3`（alpha）：`[-255, 255]`；`ch4`（speed）：`[-49.8, 9999]`。
   - **陷阱 B（无原文件上云导致指纹失效）**：现行 [dataset.py](../../beatmorph/data/dataset.py#L881-L899) 的 `_plan_fingerprint` 会对 `charts/` 与 `features/*.meta.json` 执行 `os.stat()`（校验 `mtime_ns` 与文件大小）。若云端 AMD 实例仅放 `window_cache` 而不放原始 `charts/`、`audio/`、`features/`，现有加载路径会判定指纹不符并静默回退到原路径（随即因缺文件崩溃）。

---

## 2. 确定方案（D1–D4，经审计修订后）

### D1：`window_cache v3` 紧凑格式（`WINDOW_CACHE_VERSION = 3`）

修改集中在 [window_cache.py](../../beatmorph/data/window_cache.py) 与 [window_build.py](../../beatmorph/data/window_build.py)，读取端（`WindowCacheReader.sample`）统一反量化回 `float32` `PairSample`，**模型结构与 `core/contracts` 零改动**：

1. **`audio` 存储模式（由 `audio_encoding` 字段标识，默认 `"uint8_chan"`）**：
   - **`uint8_chan`（生产默认，经实证审计确认）**：按**窗口内每条特征通道的时间轴（`axis=0`）**做仿射量化，存 `audio.npy`（`(sum_T_audio, D)` `uint8`）、`audio_min.npy`（`(N_win, D)` `float16`）与 `audio_scale.npy`（`(N_win, D)` `float16`）；单窗口每通道仅增 `+4 B` 元数据（`+3.5 KiB/窗 ≈ +2.9%`），相对 `v2` `float32` 压缩约 **3.88×**，且保留相邻帧差分的线性保真性（onset 差分误差 `3.39%`、梯度误差 `0.43%`）。
   - **`float16`（无损备选）**：与源 MERT 特征 `float16` 逐位一致，相对 `v2` 压缩 **2×**。
   - **`float32`（严格逐位一致校验 / 测试保留）**：与 `v2` 同口径，用于验证除音频外所有字段与无缓存路径的 `torch.equal`。
2. **`tracks` 存储档位（锁定档位 A：无损 `float32`）**：
   - **锁定档位 A**：`tracks.npy` 保持 **无损 `float32`**，正式放弃原草案中的 `fp16` 折叠档位 B，彻底规避 `ch2` 极端旋转角溢出与长远位移精度截断风险。
   - **依据**：结合已采纳的 [RFC-0048](RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md) R4 透明叠线宿主重绑清洗，有效谱面的平均判定线数从 `18.2` 降至 `~6.2`（`tracks.npy` 与 `valid_domain.npy` 等比例缩小约 `2.9×`），从而使 **档位 A（`float32` `tracks` + `uint8_chan` `audio`）全库只需 `~117 GB`**，在 AMD `165 GB` 非持久盘内轻松留出 **`~48 GB`** 安全余量。
3. **`valid_domain.npy` 位压缩**：用 `np.packbits(..., axis=-1)` 存为 `uint8`（并在 `index.json` 记录 `valid_domain_packed: true`），体积压缩 **8×** 且 **100% 逐位无损**。
4. **静态遮盖可选跳过（`has_static_occlusion` / `store_static_occlusion`）**：在 `train` split 开启动态余弦遮盖（`occlusion_schedule="cosine"`）时，`WindowCacheReader.sample(..., dynamic_cosine_seed=seed)` 实时从稀疏计数生成遮盖，`train` 构建跳过 `occl_tok.npy`；`val` split 保留静态遮盖用于固定回放。

**全库及子集体积对比（结合 RFC-0048 R4 降维前后）**：

| 规模 | `v2` 现状 | `v3`（`uint8_chan` + 档位 A `fp32` 轨道，降 `K` 前） | **`v3` + RFC-0048 R4（已采纳定案）** |
|---|---:|---:|---:|
| **Phase 1：精选 3,000 张** | `~138 GB` | `~51 GB` | **`~40 GB`** |
| **Phase 2：全库 ~8,800 张** | `~406 GB` | `~151 GB` | **`~117 GB`（AMD 盘余 `~48 GB`）** |

---

### D2：便携独立缓存模式（Portable / Standalone Mode）

解决云端不携带原始 `charts/`、`audio/`、`features/` 文件的指纹校验与索引重建问题：

1. **修复并固化 `portable_fingerprint`**：
   - 在 `window_cache.py` 中新增仅哈希语义输入的独立指纹，强制包含：`WINDOW_CACHE_VERSION=3`、`CLEANING_VERSION=2`、`MERT_FRAME_RATE_HZ`、`split`、`limit`、`t_window`、`x_bins`、`k_max`、`tau_end_s`、`tau_end_policy`、`scorable_target`、`clean_chart`、`world_space_tracks`、`allow_full_mask`，以及 `pairs.json` 每行身份元组 `(chart_id, song_key, chart_path, feature_key, difficulty, info_offset_s)`。
   - 仅当 `has_static_occlusion=True` 时才将 `(seed, occlusion_ratio, occlusion_schedule, occlusion_granularity)` 纳入指纹；当使用动态遮盖且跳过 `occl_tok.npy` 时，改换遮盖种子或训练期开/关 `data.permute_lines`（在读端实时执行，不改磁盘布局）均**不**使缓存失效。**绝不调用 `os.stat()` 检查原始文件 `mtime_ns`**。
2. **新增配置开关 `data.window_cache_standalone: false`**（进 `RESUME_IGNORED_KEYS`，默认关闭以保持本地 `stat()` 严格校验不变）：
   - 当 `window_cache_standalone: true` 时，`ChartPairDataset._open_window_cache()` 按 `portable_fingerprint` 校验 `index.json`、`windows_on_disk` 与格式版本；若缺失或校验失败，**立即抛出 `WindowCacheError` fail-fast 终止**，绝不静默回退到缺失的原始路径。
   - **零原始文件索引重建**：`ChartPairDataset._ensure_plan()` 在 `window_cache_standalone=True` 时直接扫描缓存分片中的 `meta.npy` 与 `counts_ptr.npy` / `counts_val.npy` 重建窗口调度表（`row_index`、`window_index`、`tau_start_bins`、`bpm_eff`、`n_events`、`n_lines`），全程完全不触碰 `charts/`、`features/` 或 `.dataset_index/`。
3. **随包清单与校验和**：构建脚本同步产出 `cache_manifest.json`（含 `WINDOW_CACHE_VERSION`、`CLEANING_VERSION`、`audio_encoding`、总窗口/字节数及各分片 `.npy` 文件大小与 SHA-256 校验和），提供 `verify_window_cache_manifest()` 在云端解包后一键验真。

---

### D3：分阶段上传与扩容节奏（控制本地上行与 GPU 时沉没成本）

针对本地上行带宽受限与 150 GPU 时预算，按 4 个阶段渐进推进：

1. **Stage 0：AMD ROCm 实机冒烟与拉取带宽基准（`~1 GB` 迷你包，预算 ≤ `0.5` GPU 时）**
   - 仅传约 `60–100` 张谱面的 `v3` 迷你包上云。
   - 实机验收：① PyTorch ROCm 正确识别 55 GB VRAM；② 实测云端存储到 AMD 实例非持久盘的内网拉取带宽（MB/s）；③ `bf16-mixed` / SDPA 前向反传无 NaN 与算子报错；④ 跑通 `G1/G3/G4` 门禁 + 50 步训练 + `--resume latest` 断点恢复。**本步不绿，绝不开始几十 GB 的大文件上传。**
2. **Stage 1：本地小样本精度对照（600 谱面，约 `30 min`）**
   - 在本地既有 600 谱面上结合 RFC-0048 与 `v3 (uint8_chan)` 验证 1 Epoch 训练轨迹、`val/ratio` 及梯度稳定性，并与 `v2 (float32)` 确认反量化误差与收敛轨迹一致性。
3. **Stage 2 / Phase 1：精选 3,000 张高质量谱面上云（`~40 GB`，预算 `~25–35` GPU 时）**
   - 组成：全量 `~500` 张 `gold` 谱面 + 约 `2,500` 张通过 RFC-0041/0048 清洗的均衡抽样 `silver` 谱面。
   - **流式/逐分片解包铁律**：打包为约 `20` 个 `2 GB` 无压缩 `.tar` 分卷进行可断点续传上传；云端解包时必须采用 **流式管道解包（`tar -xf -`）或逐个分卷“下载 → 解包 → 立即删除 `.tar` 源包”**，避免本地出现「`.tar` + 解包目录 `2×` 体积」挤爆 `165 GB` 非持久盘。
   - 在 AMD 上连续推进 **6–10 个 epoch**，定期观察 `val/ratio`、`cond_audio_zero_delta` 并回传最新 `.pt` 跑本地 E2E `.pez` 试玩验收。
4. **Stage 3 / Phase 2：增量扩充至全库 `~8,800` 张（增量上传 `~77 GB`，总计 `~117 GB`，预算 `~90–100` GPU 时）**
   - 确认 Phase 1 上配方稳定有效且磁盘/内网拉取流程顺畅后，**只增量上传剩余 `~5,800` 张的分片**（不重传 Phase 1），与 Phase 1 合并后利用剩余 `~100+` GPU 时完成全库多 epoch 冲刺（并预留 `15–20` GPU 时做关键消融或 E2E 复评）。

---

### D4：AMD `25 GB` 持久盘 + `190 GB` 总盘 + `8h` 自动关机运维设计

1. **磁盘严格分区与流式解包（严守 `25 GB` 持久盘与 `190 GB` 总盘上限）**：
   - **持久盘（`25 GB`）**：仅放代码仓库（`< 200 MB`）、`configs/`、训练日志 `logs/`（TensorBoard 与 JSONL）以及检查点 `checkpoints/`（`keep_last=3` × `164 MB` + `keep_best=1` × `63 MB` ≈ **`555 MB`**，外加少量阶段性里程碑备份，全程控制 `< 5 GB`）。
   - **非持久高速盘（`~165 GB` 可用）**：每次实例开机后采用流式或逐分片删包解包策略拉取 `v3` 缓存与 `pairs.json`；使用 **`uint8_chan` + 档位 A `fp32` 轨道（`~117 GB`）** 可完整落盘并稳定留出 **`~48 GB`** 余量。
2. **`8 小时` 自动关机保护（新增 `run.max_wall_hours` 与 `SIGTERM` 优雅停机）**：
   - 在 [train_loop.py](../../beatmorph/infra/train_loop.py) 增加墙钟上限配置 `run.max_wall_hours`（AMD 默认设为 **`7.5`**，进 `RESUME_IGNORED_KEYS`）及 `SIGTERM`/`SIGINT` 优雅退出钩子：到达 `7.5 小时` 或收到停机信号时立即完成当前累积步、刷盘最新完整 checkpoint 与训练日志后安全退出（`exit 0`），避免 `8 小时` 强制断电损坏正在写入的 `.pt`。
   - 将 `save_every` 按 AMD 实测步时对齐为 **每 `25–30 分钟` 存盘一次**，确保最坏意外中断损失 `< 30 分钟`。下次开机只需拉取数据后执行 `--resume latest` 无缝接力。
3. **AMD 55G VRAM + 23 核专属配置（`configs/phigros_masked_amd.yaml`）**：
   - 保持与 `configs/phigros_masked.yaml` **完全相同的训练语义字段**（确保两地 checkpoint 无缝互通续训），仅覆盖运维性能字段：`data.window_cache_standalone: true`、`data.workers: 8`（配合 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`，平衡内核/页缓存消耗）、`optim.val_batch: 16`、`optim.vram_hygiene_gib: 4.0`、`run.max_wall_hours: 7.5`。

---

## 3. 备选方案及放弃理由

| 备选方案 | 放弃 / 不优先理由 |
|---|---|
| **只传 `charts/ + audio/`（~43 GB 压缩包）上 AMD 现场重抽 MERT 与建 `v3` 缓存** | 单次 `8h` 实例限制 + MERT 重抽约需 `~2–3h` GPU + 清洗建缓存约 `~2–4h` CPU，且非持久盘关机即清，每次开机重算会白白烧掉大量宝贵的 `150 GPU 时`。 |
| **直接用 ModelScope 8 核 + 100G 持久盘跑全库** | 持久盘仅 `100 GB` 放不下全库（即使 `v3` 档位 B 也需 `~116 GB`）；8 核 CPU 清洗/重建效率低，且缺少 55G VRAM 与 `150 GPU 时` 充裕额度。 |
| **全量留在本地 RTX 5070 Laptop 8 GB 跑完** | 本地 8 GB 显存受限于 `val_batch=4` 与热功耗（600 谱面实测 `1.39 s/step` ≈ `2.3 h/epoch`），外推全库 1 epoch 约 `~33 h`，多 epoch 验证周期过长。 |

---

## 4. 验收标准与止损红线

1. **契约与单测（CI，不依赖 GPU）**：
   - `v3` `float32` 音频 + 无损失 `fp32` 轨道 + 位压缩 `valid_domain` 与无缓存 `ChartPairDataset.__getitem__` **100% `torch.equal`**。
   - `uint8_chan` 反量化（帧 L2 `< 2%`、onset 差分 L2 `< 5%`）、`float16` 无损读写、`portable_fingerprint` 与 `window_cache_standalone=True` 在**彻底删除原始 `charts/` 与 `features/`** 下正常读取并在缺失/篡改时 fail-fast `WindowCacheError`。
   - `run.max_wall_hours` 触发保存恢复后的断点可被 `--resume latest` 精确续训且损失/优化器状态连续。
2. **Stage 0 门禁、带宽基准与 ROCm 验证**：AMD 实例 `G1/G3/G4` 全绿、50 步训练与 `--resume` 正常且无 NaN，拉取带宽达标。
3. **Stage 1 验证**：本地 600 谱面结合 RFC-0048 + `v3 (uint8_chan)` 通过门禁与梯度/loss/E2E 验收。
4. **Stage 2/3 训练健康红线（依 [RFC-0037](RFC-0037-remove-g2-and-per-event-loss.md)）**：所有 val 检查点满足 `val/ratio < 1` 且 `val/nll_shuffled_delta > 0`，并周期性导出 E2E `.pez` 人工试玩核验。

---

## 5. 裁定结果（Q1–Q4 已拍板）与显式存疑

### 已裁定结论（2026-12-11）

1. **Q1（`tracks` 精度档位与音频量化口径）**：已锁定 **档位 A（`tracks` 保持无损 `float32`）** + **`uint8_chan`（窗口内逐通道时序连贯量化）**；结合 RFC-0048 R4 降线数，全库总盘占用 `~117 GB`，兼具零轨道精度风险与 `~48 GB` 磁盘安全余量。
2. **Q2（分阶段上云节奏）**：同意 **Stage 0（1 GB 冒烟 + 带宽基准）→ Stage 1（本地 600 谱验收）→ Stage 2（3,000 张精选）→ Stage 3（增量扩全库）** 渐进路线，且解包遵循流式/逐分片即删铁律。
3. **Q3（云端数据中转介质）**：待 Stage 0 实机对比平台对象存储/私有数据集接口后择优执行。
4. **Q4（代码先行落地）**：批准先行完成 `RFC-0048` + 修订版 `RFC-0049` 的代码与单元测试实现，本地门禁/单测全绿后再进入全库清洗与上云节奏。

### 显式存疑清单（`AGENTS.md` §5 硬要求）

- **AMD ROCm 兼容性（未实测）**：当前仓库仅在本机 CUDA 12/RTX 5070 验证过；AMD 平台 PyTorch ROCm 版本、`bf16-mixed` 稳定性与 SDPA 内核表现须在 **Stage 0** 实机验证后才能确认。
- **AMD 实例内网拉取速率（未实测）**：非持久盘每次开机拉取 `40–117 GB` 耗时取决于所选云端中转站到 AMD 实例的内网带宽，须在 Stage 0 实测确认。
- **AMD 实际 `step_time_s`（未实测）**：55 GB VRAM 下配合 `val_batch=16` 的实际步时，须 Stage 0/Phase 1 实测标定后再对齐最终 `save_every`。

---

## 6. 后果与关联

- 若本 RFC 获批并实施，[window_cache.py](../../beatmorph/data/window_cache.py) 的 `WINDOW_CACHE_VERSION` 将升至 **`3`**（旧 `v2` 目录自然失效，本地测试与现有 `v2` 缓存可按需保留或一次性升级为 `v3`），`docs/plans/02-data-pipeline.md` 与 `docs/plans/07-infra-training.md` 将同步补充便携缓存与墙钟安全退出约定。
