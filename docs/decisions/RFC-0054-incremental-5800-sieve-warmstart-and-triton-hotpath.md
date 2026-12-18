# RFC-0054 — 5.8K 增量精选筛法、Ep-12 严匹配热启动、去锐化正则与 ROCm Triton 稀疏热路径

- 状态：**采纳（已落地）** ｜ 提出日期：2026-12-15 ｜ 决定日期：2026-12-15
- 提出者：主会话 & 决策者（依据 3K 生产 `Ep 12→15` 反弹消融 `val_ablation_ep12.json`、3 曲 E2E 审计与 `83696` 3,823 帧 `prpr` 逐帧核查）
- 影响模块：`beatmorph/data/cleaning.py`、`beatmorph/data/window_cache.py`、`beatmorph/data/dataset.py`、`beatmorph/data/plan.py`、`beatmorph/generation/kernels.py`、`beatmorph/generation/batch.py`、`beatmorph/generation/losses.py`、`beatmorph/generation/masks.py`、`beatmorph/generation/model.py`、`beatmorph/infra/config/schema.py`、`beatmorph/infra/checkpoint.py`、`beatmorph/infra/train_loop.py`、`scripts/curate_phira_5800_v2.py`、`scripts/build_v3_binary_patch.py`、`scripts/apply_v3_binary_patch.py`、`scripts/build_ext2800_cache.py`、`configs/phigros_masked_5800_amd.yaml`
- 关联前置：[RFC-0048](RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md)、[RFC-0049](RFC-0049-portable-compact-window-cache-v3-and-amd-training.md)、[RFC-0051](RFC-0051-spatially-aware-channel-head-and-controllable-style-conditioning.md)、[RFC-0052](RFC-0052-rocm-hotpath-and-token-collapsed-sparse-poisson-training.md)、[RFC-0053](RFC-0053-epoch-indexed-dynamic-remasking-and-fork-warmup.md)

---

## 1. 背景与定量根因

在 `BeatMorph-Phira-3K-v1`（`2,600` train / `200` val / `200` test）20-Epoch 云端训练中，`Ep 12 best.pt`（`step=102,324`）取得最优盲评 `val/ratio = 0.254925`（`val/nll = 3.0008`），随后在 Ep 13–15 反弹至 `0.262619`（`+0.0906` NLL）。通过定量消融（`runs/val_ablation_ep12.json`）与三曲 E2E / `prpr` 3,823 帧核查，定位四大限制：

1. **后期空间过度锐化（`38.9%` 反弹）与 2.6K 音频帧记忆化（`~61%` 反弹）**：
   - `x_spatial_nll = +3.6335` 占净 `val/nll` 的 `121.1%`；`x` 头无约束锐化（`β* = 1.221`）即可解释 `+0.0353 / +0.0906` 反弹；
   - `H3_audio_memorization` 中帧序置换（`audio_perm`）对训练集损益（`+0.7117`）比验证集（`+0.4072`）高出 `+74.8%`，主干在无时间遮挡与通道丢弃下记忆特定曲目频谱指纹。
2. **亚拍常数偏移谱拖累**：`67/512`（`13.1%`）半拍/亚拍偏移窗 NLL 达 `4.0544` vs 正常窗 `2.8415`（`+1.2128` 惩罚），叠加 `tau_bias` 按窗口绝对格点索引加剧位置偏置。
3. **表演线停火监督缺失 & 遮盖/丢弃失配**：
   - `CLEANING_VERSION=2` 将 `self_alpha_nonpositive` / `out_of_stage_bounds` 等确定性不可玩区间误标为右删失（`valid_domain_mask=False`），剥夺了 $+\int\hat{\lambda}\,dV$ 压制表演线弥散底噪的监督信号；
   - `track_dropout=0.40` 迫使模型忽略线轨隐身先验；纯散点 MCAR 遮盖与推理端 `overlap_beats=1` 连续前缀续写脱节。
4. **W7900D 算力与云端网络/磁盘双重硬约束**：
   - 步耗时实测 `0.5388 s`（`compute = 0.5151 s`）：Read 端每窗把 ~11 个非零音符展开为 `15.2 MiB` 6D 零张量，`_QKNormAttention` 传 4D 浮点 `attn_mask` 触发 FlashAttention 回退，`FieldBatch` 单一标量 `bpm_eff` 限制只能以 `B=8, M=4` 串行拼批；
   - 已有 `39.78 GB`（`508` train + `42` val 分片）驻留云端且云盘上限 `165 GB`，**禁止**全量重传，且须**冻结 `6L-256d-4H`（`~6.8M` 参数）** 维持样本/参数比增益与本地推理能力，从 `Ep 12 best.pt` `strict=True` 无损热启动。

---

## 2. 决策内容（四大支柱）

### P1. 极致算力热路径（零参数变化、数学等价）
1. **彻底废除训练路径 6D 稠密 `counts` H2D**：新增 `SparseFieldTargets`（`counts_tok (B,K,T)` + `(event_bkt, event_cell, event_val)`，每步 `~6 KB`），`WindowCacheReader.sample(..., fast_sparse=True)` 跳过 `np.zeros(15.2 MiB)` 分配。
2. **ROCm Triton / 零 4D 掩码注意力内核（`beatmorph/generation/kernels.py`）**：
   - `banded_sliding_window_sdpa`：ROCm Linux 下走 `@triton.jit` 块跳过带状 FlashAttention（不分配 `(N,1,T,T)` 掩码）；无 Triton 时走广播 `(1,1,T,T)` SDPA，消除 `isneginf().all()` + `torch.cat` 同步开销；
   - `varlen_prefix_padded_sdpa`：面向 `cross_tracks`、`cross_line` 与 `cross_audio`，ROCm 下用 `@triton.jit` 变长 FlashAttention 跳过 padding 线的全零 K/V tile；fallback 下用紧凑 `(B,1,1,K_len)` 掩码取代 4D `(B,1,K*T,K*T)`；
   - `fast_rmsnorm` 与 `decode()` 单次预计算 RoPE `(cos, sin)` 复用。
3. **同构 `(K_bucket, BPM_bucket)` 跨曲混批（`multi_bpm_batch`）**：`FieldBatch` 携带逐样本 `bpm_eff (B,)` 与 `audio_lengths (B,)`，利用 `SECONDS_PER_MINUTE` 派生逐样本时间网格与胞元体积 $dV$，把 `B=8, M=4` 合并为 `B=16, M=2`（或 `B=32, M=1`）削减线槽 padding 浪费与 HIP 内核发射数。

### P2. 冻结 6.8M 参数规模与 `Ep 12` `strict=True` 热启动
1. 保持全部张量/模块权重名称与形状一字不变（`d_model=256, n_heads=4, n_layers=6, global_period=4`）；
2. 新增 `RunConfig.init_from`（进 `RESUME_IGNORED_KEYS`）：先在随机初值上通过 `G1/G3/G4` 门禁，再于 `step=0` 执行 `strict=True` 热加载 `Ep 12 best.pt`，以线性再预热 500 步 + 余弦退火（峰值 `lr=2.5e-4`）续训 `6–8` 轮；
3. `window: 32 -> 48`（满 1 拍半径）、`periodic_tau_bias=True`（将 `self.tau_bias` 在前向动态折叠为 `subdivisions_per_beat` 周期模板并按 `(pos + tau_start_bins) % subdivisions_per_beat` 查表，零参数改形）；`track_dropout: 0.40 -> 0.10`、`style_dropout: 0.50 -> 0.30`。

### P3. 防过拟合与混合掩码正则
1. **未遮盖瞬态的 MERT 语义时间遮挡**：训练期仅对 `audio_emb` 主语义路径施加时间条带遮挡（`p=0.5`, 最多 `0.16 s`）与 `Dropout(0.15)`，保持 `audio_transients` 瞬态特征完整无遮挡；
2. **活性事件 `x` 轴窄高斯软目标平滑（`x_smooth_sigma_bins = 0.75`）**：仅在 `forward_train_fast` 的活性事件 Token 上将目标计数沿 `x` 轴用列归一化截断高斯核（`σ=0.75` 格）平滑，严格守恒 $\sum_{x,s,c} \tilde{n} = \sum_{x,s,c} n$ 与泊松积分无偏性；
3. **Hold 闭合混合拓扑遮盖（`mixed_occlusion=True`）**：按 `65%` 散点 MCAR + `15%` 连续前缀续写 + `10%` 区间遮盖 + `10%` 全遮盖盲生混合采样，全部经过 Hold 连通分量闭合与 `assert_hold_pairs_not_split_sparse`。

### P4. 精准匹配筛法与双卷增量缓存（`BeatMorph-Phira-5.8K-v2`）
1. **`CLEANING_VERSION = 3` 表演死区解封**：`clean_chart_for_training` 仅对 `note_alpha_zero` / `visible_time_too_short` 保留右删失；对确定性不可见（`self_alpha <= 0`）与舞台外区间保持 `valid_domain_mask = True`、计数为 0，直接训练泊松积分项停火。
2. **Gate B v2 与双确定性偏移校准**：放宽瞬时花式齐押至 `p99_5_sim <= 5` 且 `max_sim <= 10`（同时收紧 `ge3_ratio <= 0.10`）；支持高置信 Type-A 秒级滞后校准（`info_offset_s`）与 Type-B 亚拍常数相位校准（`phase_shift_bins ∈ {6,12,18,24,30,36,42}`，仅改 `tau_start_bins`，不碰音频）。
3. **Volume 0 精准二进制补丁（`< 45 MB`）+ Volume 1（`+2,800` 新谱）双卷挂载**：新增 `CompositeWindowCacheReader` 读取 `volumes.json`，在不重传现有 `39.78 GB` `audio*.npy` 的前提下对 Volume 0 原位更新稀疏计数/有效域/相位元数据并屏蔽漂移坏行，同时增量追加 `+2,800` 优选谱（`5-shard` Gzip/Raw 混合小包断点续传）。

---

## 3. 后果与兼容边界

- `Ep 12 best.pt` 可零损 `strict=True` 迁移，同时保留 `val_3k_compat` 同分布 200 谱验证集与原 3K 历史读数直接对标；
- `CompositeWindowCacheReader` 与新增配置项默认关闭或向后兼容，`tests/unit/` 全量测试无需真实权重或 GPU 即可通过（Triton 内核提供逐位一致的 PyTorch 参考路径）。
