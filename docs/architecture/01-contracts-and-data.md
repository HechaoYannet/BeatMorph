# 核心契约、坐标几何与数据管线

> 覆盖模块：`beatmorph/core/contracts/`、`beatmorph/audio/encoder/`、`beatmorph/field/`、`beatmorph/data/`、`scripts/`

---

## 1. 物理常量派生与核心契约（`beatmorph/core/contracts/`）

`core/contracts/` 不依赖 PyTorch，是全仓唯一跨模块通信边界。除极少数根定义常量外，全部网格尺寸、帧率与速度单位均写成派生式，并由 `beatmorph/infra/derive.py` 在启动期与单测中执行数值恒等校验与 AST 字面量扫描。

### 1.1 关键常量与坐标几何（`phigros.py` / `tensors.py` / `field.py`）

| 类别 | 常量 / 表达式 | 含义 |
|---|---|---|
| **舞台尺寸** | `RPE_STAGE_WIDTH = 1350.0`、`RPE_STAGE_HEIGHT = 900.0`（半宽 `675.0`、半高 `450.0`） | RPE 舞台坐标系 `[−675, 675] × [−450, 450]` |
| **空间网格** | `RPE_X_GRID_BINS = 128`，`RPE_X_GRID_DX = RPE_STAGE_WIDTH / 128 = 10.546875` | 多判定线共用的局部 `positionX` 网格；`x_bin_index()` 为半开区间 `[−675, 675)`，越界返回 `None` 且永不钳位 |
| **贴图与流速** | `RPE_NOTE_SPRITE_WIDTH = 1350 × 0.13175016 ≈ 177.863`；`RPE_SPEED_UNIT_RPE_Y_PER_SEC = 450 × (10/45) / 0.83175 ≈ 120.23` | 音符贴图宽度（用于硬核排斥 NMS）与 RPE 流速单位换算 |
| **节拍网格** | `SUBDIVISIONS_PER_BEAT = 48`，`TAU_GRID_DT = 1 / 48` | beat-aligned 时间网格 $\tau$（1/48 拍），兼容 1/4–1/32 拍及三连音 |
| **音频帧率** | `MERT_FRAME_RATE_HZ = MERT_SAMPLE_RATE_HZ / MERT_CONV_STRIDE_PRODUCT = 24000 / 320 = 75.0` | Stage 0 MERT 输出帧率（`MERT_DEFAULT_FEAT_DIM = 1024`） |
| **强度场张量** | `FIELD_SHAPE = "(batch, k, t, x, s, c)"`，`S = 2`（`FRONT=+1, BACK=-1`），`C = 5`（`tap, drag, hold, hold_end, flick`） | 多线标记点过程网格规格（`ChartFieldSpec`） |

### 1.2 核心 IR 与合法性契约

- **`PhigrosChart`（`phigros.py`）**：包含严格升序的 `bpm_points`、可变数量 `K >= 1` 的 `JudgeLine` 列表（支持 4 层普通事件轨 `move_x/move_y/rotate/alpha/speed` 跨层求和与 `fill_gaps` 补洞、第 5 层 `extended` 扩展轨、`father` 刚体继承链及 `self_alpha_raw_at()` 透明度判定）、以**秒**为唯一时间单位的 `PhigrosNote`（RPE 键型编号 `1=Tap, 2=Hold, 3=Flick, 4=Drag`；`above == 1` 为正面，其余为背面）以及 `ChartMeta` / `ChartSource`。
- **`LegalityReport`（`legality.py`）**：定义五类红线违规（`line_index_out_of_range`、`hold_reversed`、`hold_zero_length`、`duplicate_event`、`same_instant_over_limit`）与可追踪修复清单 `edits`；类型层不存在 `position_x` 钳位编辑成员，确保 `position_x_clamped == 0` 且 `is_legal == (len(violations) == 0)`。

---

## 2. Stage 0 音频理解与特征缓存（`beatmorph/audio/encoder/mert.py`）

- **编码器**：`MERTAdapter` 封装冻结的 `m-a-p/MERT-v1-330M`（24 kHz 单声道输入，支持 ModelScope 优先与 HuggingFace 回退），提取第 `12` 层隐藏表征（`1024-d`）。在线微调支持 `lora`（注入 `q_proj/v_proj`）或 `mlp`，离线特征提取使用 `none` 模式。
- **滑窗拼接**：采用 `5.0 s` 窗口、`1.0 s` 重叠（`4.0 s` 步进）的重叠平均策略，输出 `[B, T_frames, 1024]`；`output_frame_rate()` 直接从模型 `config.conv_stride` 动态派生帧率。
- **离线特征缓存校验**：`beatmorph/data/pipeline/embed.py` 落盘 `.npz` 特征及伴生 JSON 元数据（`FeatureCacheMeta`）；`beatmorph/infra/feature_cache.py` 加载时 fail-closed 校验帧率、层号、维度与帧数一致性。

---

## 3. 时间网格与强度场测度（`beatmorph/field/`）

- **唯一时间换算（`grid.py`）**：基于谱面 `BPMList` 构造分段常数 Jacobian $J(\tau) = 60 / \mathrm{BPM}(\tau)$，提供 `tau_to_seconds`、`seconds_to_tau`、`quantize_tau`、`local_bpm_points`（将整谱多段 BPM 精确限制到任意窗口，避免跨变速点漂移）与 `snap_seconds_to_grid`（对齐至 `1/48` 拍格式格点）。
- **网格体积与目标构建（`target.py` / `integrate.py` / `loss.py`）**：
  - 单个格元体积 $dV_j = J_j \cdot d\tau \cdot dx$；`FieldGrid.volume()` 汇总全部 `K` 条线（含空线）。
  - `build_target` 将真音符按 `(k, t, x, s, c)` 装箱（`HOLD` 同步在同纤维 `(k, i_x, s)` 写入 `hold` 起点与 `hold_end` 终点），忽略假音符与越界音符而不钳位。
  - `integrate_grid` 与 `integrate_cumulative` 双路径互校积分；`log_softplus_lambda`（阈值 `-20.0`）与 `factorized_log_lambda`（$\log\lambda = \log\Delta\Lambda + \log p - \log dV$）保证梯度数值稳定。

---

## 4. 数据清洗、精选与双卷便携窗口缓存 v3（`beatmorph/data/`）

### 4.1 解析、对齐质检与五层清洗（`CLEANING_VERSION = 3`）

1. **按内容嗅探与解析（`parsers/sniff.py`, `parsers/rpejson.py`）**：忽略文件后缀直接按内容识别 `rpe / pec / official / pbc`，仅将合法 RPEJSON 解析为 `PhigrosChart` IR。
2. **L1 音频对齐质检（`audio_align_qc.py`）**：按 `prpr` 运行时钟 $t_{\text{audio}} = t_{\text{chart}} + \text{META.offset}/1000 + \text{info.offset}$ 提取 75 Hz 谱通量 onset 包络并与真音符脉冲互相关，剔除大偏移（`|lag| > 60 ms & z >= 4`）或半程漂移（`|drift| > 80 ms`）样本；筛选阶段支持确定性恒定偏移校准与 `1/48` 拍子拍相移校准。
3. **Tier A / Tier B 物理清洗（`cleaning.py`）**：
   - 保留可判定真音符（`non-fake`、`attach_ui is None`、`note.alpha > 0`、`visible_time >= 0.05`、`self_alpha_raw >= 0`、非零长 Hold）。
   - 剔除命中点超出舞台 `1.15 × (±675, ±450)` 的舞台外音符以及判前几乎无下落位移的零速胶水音符。
4. **舞台中心化透明叠线宿主重绑（`cleaning.py`）**：将 `self_alpha_raw <= 1.0` 的透明寄存线音符按世界坐标投影到垂直距离 `<= 25 RPE-px` 的可见宿主线上（保持世界落点、按朝向夹角自适应翻转 `above`、重算流速并校验 Hold 端点与判前可视域）；仅保留有效游玩线及其 `father` 祖先驱动线并紧凑重编号。
5. **右删失积分域（`valid_domain_mask`）**：仅对因 `note_alpha_zero` / `visible_time_short` 被剥离的局部区域在 `±0.5` 拍范围内右删失（`False`）；确定性舞台外、隐身或冻结死区保持 `True`（目标计数 0），由泊松积分项显式训练静默；纯驱动祖先线置 `False`，保留真音符所在格强制置 `True`。缺失定数按 5 分位单调 NPS 映射回填至 `[1.0, 18.0]`。

### 4.2 生产精选数据集（`BeatMorph-Phira-5.8K-v2`）

由 `scripts/curate_phira_5800_v2.py` 在冻结的 `3K-v1`（Val 200 / Test 200 保持不变）基础上增补 2,800 张精筛训练谱构建：

- **规模与防泄漏**：`5,400` Train / `200` Val / `200` Test（严格按 `song_key`、`norm_song`、`feature_key`、`audio_sha1` 与 Val/Test 及外部审计曲隔离）。
- **质量门槛（Gate B v2）**：清洗后 `K <= 38`、`p99.5_sim <= 5`、`max_sim <= 10`、`ge3_onset_ratio <= 0.10`、总音符 `60–4500`、时长 `45–420 s`、NPS `1–22`、键型占比边界 `tap >= 0.20, drag <= 0.70, flick <= 0.45, hold <= 0.55`。

### 4.3 便携窗口缓存 v3 与多卷挂载（`window_cache.py`, `window_build.py`）

为消除训练期重复解析整谱与解压大音频的 CPU 瓶颈，所有训练/验证窗口均离线预切为 `WINDOW_CACHE_VERSION = 3` 只读 `mmap` 分片（每片 512 窗）：

- **紧凑存储布局**：`meta.npy`、CSR 稀疏计数（`counts_ptr/idx/val`）、世界系 5 维轨迹（`tracks.py` 沿 `father` 链合成 `(move_x, move_y, rotate)` 并保留本线 `(alpha, speed)`）、位压缩 `valid_domain.npy` 以及按通道仿射量化的 **`uint8_chan`** MERT 音频特征（~4× 压缩且保留时间瞬态精度）。
- **双卷无感挂载**：`CompositeWindowCacheReader` 通过 `<split>/volumes.json` 联合挂载 Volume 0（经二进制轻量补丁就地升级至 `CLEANING_VERSION=3`）与 Volume 1（增补 2,800 谱），合计提供 **536,295** 个活跃训练窗口，并执行 `cleaning_version` 与 `portable_window_cache_fingerprint` 校验。
- **在线特征派生**：动态计算每窗的 **Leave-One-Window-Out** 拉普拉斯平滑 4 维起手键型风格比例 `(tap, drag, hold, flick)`，无需重建缓存。

### 4.4 确定性分层发牌、动态重遮盖与稀疏混批（`plan.py`, `dataset.py`）

- **纯函数发牌（`plan.py`）**：`plan_epoch` 采用谱内分层均匀抖动发牌（`window_shuffle=True`），样本顺序是 `(seed, epoch, index)` 的纯函数，使多进程 `DataLoader` 的 `workers` 数量对训练序列与覆盖率完全中性。
- **Epoch 动态重遮盖与线槽置换（`dataset.py`）**：每个 epoch 混入 `mix_epoch_seed(seed, epoch)` 重新生成混合遮盖与判定线随机槽位置换（验证集与门禁固定 `epoch=0` 与 `permute_lines=False`）。
- **跨曲稀疏混批**：`multi_bpm_batch=True` 按 `(x_bins, t_window, k_bucket, bpm_bucket)` 混批打包并附带逐样本 `sample_cell_seconds`、`sample_tau_seconds`、`audio_lengths`；`fast_sparse_targets=True` 直接拼装 `SparseFieldTargets`（CPU 预构造 `vis_bkt/vis_coo_*` 与 `sup_bkt/sup_coo_*` 索引），完全跳过稠密 6D 张量分配与 GPU 同步。
