# 音符生成模型、训练栈与推理导出

> 覆盖模块：`beatmorph/generation/`、`beatmorph/decoder/`、`beatmorph/io/formats/rpejson/`、`beatmorph/data/phira/export.py`、`beatmorph/infra/`、`configs/phigros_masked_5800_rfc0057_v3_amd.yaml`

---

## 1. 生成主干架构（`MaskedFieldModel`，`6L-256d`，18.47M）

当前生产模型位于 [`beatmorph/generation/model.py`](../../beatmorph/generation/model.py)，参数量 **`18,470,404`**（`d_model = 256`、`n_heads = 4`、`6` 层，结构 `[local, local, local, global, local, global]`）。

### 1.1 输入表征与条件注入

1. **稀疏可见场词元嵌入（`FieldTokenEmbedding`）**：
   - 将可见槽位计数 `log1p(vis)` 经零初始化深度卷积 `Conv1d(10, 10, k=5)` 与分组点卷积 `vis_spatial_mix` 融合空间邻域，再经线性投影与 `RMSNorm(eps=1e-2)`；遮盖指示向量缩放 `1/sqrt(1280)` 投影并归一化。
   - 叠加 $\tau$ 正弦位置编码、由 `tau_start_bins` 派生的 6 谐波拍内周期相位（`1, 2, 3, 4, 6, 8` 周期/拍）以及 `line_embedding(k_max=128)`。
   - 训练热路径调用 `forward_fast_tokens`，仅对活跃可见 token 执行嵌入（复杂度 $O(\mathrm{nnz})$）。
2. **双路音频表征（语义流 + 多尺度瞬态旁路）**：
   - **语义流**：75 Hz 1024-d MERT 特征经 `audio_norm`、轻度噪声/时间遮挡/特征失活正则后线性投影至 `256-d`，供各层跨模态注意力消费。
   - **多尺度瞬态流（`audio_transients=True`）**：按帧率派生短/中窗步长 `d_short = round(0.040 × fs) = 3`、`d_med = round(0.120 × fs) = 9`，构造 4096-d 局部差分特征 `[cur, cur-prev_s, cur-0.5*(prev_s+next_s), relu(cur-0.5*(prev_s+prev_m))]`（支持差分前噪声/通道失活与差分后时间遮挡正则），分别通过门控 `audio_trans_proj` 注入主干 token，以及通过 `audio_trans_head_proj` 直连顶层通道头与舞台速率头。
3. **物理轨道与全局条件**：
   - `_PhysicalTrackEncoder` 将每条线的 5 维世界轨映射为无奇点 6 维特征 `[asinh(x/675), asinh(y/450), cos(rot), sin(rot), clamp(alpha/255, -2, 2), asinh(0.1·speed)]`，经 2 层 SiLU MLP + `RMSNorm` 编码，并支持 `track_dropout` 替换为 `null_track_token`。
   - 全局条件 `cond (B, 256)` 融合难度正弦嵌入与无泄漏遮盖态向量 `occ_cond_proj([occ_frac, log1p(vis_events / vis_beats)])`。
   - 键型风格条件（`style_conditioning=True`）将 4 维起手比例及其中心对数比（CLR，`8-d`）经 `style_mlp` 注入通道头，并在训练期以 `style_dropout = 0.5` 置空以支持无条件生成与推理期 CFG 引导。

### 1.2 混合局部/轴向全局编码层（`DecoderLayer`）

每一层均采用 **Peri-LN**（独立前后置 `RMSNorm` 保持残差主干恒等）、**有界 AdaLN-Zero**（缩放系数 `1 + 1.5·tanh(scale)`，残差门控围绕 `0.2` 平滑调制）、**QK-Norm** 与沿时间轴的 **1D-RoPE**：

- **局部层（`L0, L1, L2, L4`）**：`±48` 拍窗（`±1` 完整拍）带状时间自注意力 → 跨音频注意力 → **本线**事件轨交叉注意力（显存复杂度 $O(K)$ 而非 $O(K^2)$）→ 4× GELU FFN。
- **轴向全局层（`L3, L5`）**：全窗时间自注意力 $O(KT^2)$ → 同 $\tau$ 跨线自注意力 $O(TK^2)$ → 融合**多尺度非对称连续秒级 Audio-ALiBi** 的跨音频注意力 → 事件轨交叉注意力 → 4× GELU FFN。
  - Audio-ALiBi 偏置为 $b_h(t_q, t_k) = -\gamma_h^+\max(0, t_k - t_q) - \gamma_h^-\max(0, t_q - t_k)$，正负斜率 $\gamma_h^\pm = \mathrm{softplus}(\theta_h^\pm)$ 按物理秒初始化为 `[50ms, 150ms, 400ms, global]` 四个多尺度时间视野。

### 1.3 舞台守恒路由与结构化空间通道头（`FieldHead`，全 `fp32`）

- **舞台总速率 + 跨线竞争路由**：对活跃线执行均值+最大池化 `h_pool = 0.5·(mean + max)`，叠加门控瞬态直连 `cum_audio_proj(audio_trans)` 与按 `mod 48` 折叠的周期偏置 `tau_bias`，预测整舞台时间片总速率 $\Delta\Lambda_{\text{stage}}(\tau) = \mathrm{softplus}(\text{stage\_logits})$，再经活跃线 softmax 路由权重 $p(k\mid\tau)$ 分配至各线：$\Delta\Lambda_{k,\tau} = \Delta\Lambda_{\text{stage}}(\tau)\cdot p(k\mid\tau)$。
- **多押并发辅助头（`chord_head`）**：由 `h_pool` 预测 4 类并发桶 `{0, 1, 2, >=3}`，训练期以类权重 `(0.25, 1.0, 1.5, 2.0)` 监督完全遮盖时间片（权重 `0.15`），推理期零开销输出 `chord_logits (B, T, 4)` 供多押 Copula 解码使用。
- **结构化空间/通道分解**：$p(s, c, x) = p(s)\cdot p(c\mid s)\cdot p(x\mid s, c)$。侧别由 `side_head` 预测；通道由独立 2 层 `chan_mlp` 融合隐藏态、侧别、音频瞬态与风格条件（叠加门控 `style_log_odds`）预测；空间分布由共享空间几何基底与零初值均值中心化通道残差卷积合成。

### 1.4 ROCm / Triton 融合热路径（`beatmorph/generation/kernels.py`）

提供带 PyTorch SDPA 精确回退的 RDNA3 调优 Triton 内核：

- `fast_rmsnorm`、`fused_qk_rmsnorm_rope`（支持逐样本 cos/sin 步长）；
- `banded_sliding_window_sdpa`（块跳过带状 FlashAttention，无 4D mask 显存开销）；
- `varlen_prefix_padded_sdpa`（变长前缀填充 FlashAttention，内联零 4D mask 非对称 Audio-ALiBi 前向与无原子加反向 `d_slope_pos/neg`）；
- 基于原生 `unfold` / `einsum` 的微型 1D 卷积替换，规避低效卷积内核调度。

---

## 2. 损失函数、遮盖、对称增强与一致性训练栈

### 2.1 条件测度无偏稀疏泊松损失（`losses.py` / `model.py`）

- 在被遮盖且合法的积分域 $\Omega_{\text{occ}}$ 上 1:1 计算精确非齐次泊松 NLL：
  $$\mathcal{L}_{\text{Poisson}} = \frac{1}{D_{\text{cond}}}\left(\sum_{(k,t)\in\Omega_{\text{occ}}}\Delta\Lambda_{k,t} - \sum_{e\in\Omega_{\text{occ}}} \log\hat\lambda(e)\right)$$
- **Token 折叠稀疏计算（`forward_train_fast`）**：积分项在 token 粒度精确折叠，空间/通道头仅对有监督事件的活跃 token 执行前向与反传。
- **无偏条件测度归一化（`loss_reduction="measure"`）**：分母 $D_{\text{cond}} = \max(\sum 0.25\cdot\max(\text{diff},4)\cdot\overline{T}_{\text{valid\_sec}},\text{floor})$ 仅依赖条件输入而与随机事件计数解耦，消除收缩偏差与空窗梯度尖峰。
- **保质量盲态平滑校准**：基础空间高斯核 $\sigma = 0.40$ 桶；当 `occ_frac ∈ [0.85, 1.0]` 时线性过渡至盲态空间核 $\sigma = 0.55$ 并叠加密集尖峰保真的均匀底噪 `x_uniform_blind_eps = 0.045` 与 4 起手通道平滑 `chan_smooth_blind_eps = 0.05`（严格保护 `HOLD_END`）。

### 2.2 混合遮盖、精确 $\mathbb{Z}_2$ 镜像与训推一致性路由（`masks.py` / `rollout_train.py`）

- **混合遮盖（Hold 配对闭合）**：35% 结构化遮盖（全盲 10% / 前后缀 15% / 连续跨度 10%）+ 65% 信息中性 MCAR 遮盖（含独立全盲分支 `full_mask_prob = 0.53` 与舞台时间片同步遮盖比例 `stage_slice_prob = 0.80`），所有遮盖均经并查集保证同一 Hold 的起点与终点同遮同显。
- **精确 Phigros $\mathbb{Z}_2$ 水平镜像（`horizontal_mirror_prob = 0.50`）**：将 `(move_x, move_y, rotate, x, side)` 精确映射为 `(-move_x, +move_y, -rotate, -x, side)`，并针对半开 `floor` 装箱的八分轨边界（含中心桶 64）采用精确分段查表 `build_exact_z2_x_lut`。
- **四路训推一致性路由（`ConsistencyTrainConfig`）**：每个微批按配置比例路由至：
  1. **72% 标准干净遮盖批**；
  2. **14% 无孤儿 2 步自生成展开（`rollout`）**：无梯度盲态前向 → 分层揭示 `[0.15, 0.70]` → 仅采样 4 类起手（屏蔽 `HOLD_END`）→ 第 2 步以真实 GT 泊松 NLL 监督；
  3. **9% Diffusion-Forcing 噪声前缀（`df_prefix`）**：1–2 拍含噪因果前缀 + 部分揭示后缀；
  4. **5% 噪声可见上下文（`noisy_vis`）**：仅对可见上下文施加位置抖动、随机漏点与起手键型微扰。

### 2.3 优化器、锚点正则与训练循环（`beatmorph/infra/train_loop.py`）

生产配置 [`configs/phigros_masked_5800_rfc0057_v3_amd.yaml`](../../configs/phigros_masked_5800_rfc0057_v3_amd.yaml) 核心训练栈特性：

- **优化与正则**：`bf16-mixed`（输出头与关键归约保持 `fp32`），`AdamW`（对 1D/偏置/归一化/嵌入/门控/ALiBi 解耦零权重衰减，音频路径独立 `audio_weight_decay = 0.02`，高层 `L3–L5` + `occ_cond_` 采用差分学习率 `×0.35`），余弦退火 + 300 步线性预热，梯度裁剪 `10.0`。
- **非对称解耦 L2-SP 锚点与 EMA**：微调阶段通过 `torch._foreach_lerp_` 将参数向热启动权重施加解耦 L2-SP 牵引（基础 `0.05`，高层与 `occ_cond_` `4.0`）；同步维护 `fp32` GPU EMA（`decay = 0.999`），验证、E2E 与最优快照统一使用 EMA 权重。
- **异步无队头阻塞供给**：`DataLoader(in_order=False, persistent_workers=True)` 配合 `SlotTag` 主进程重排，消除慢窗口队头阻塞同时保持与单进程逐位一致的计划顺序与断点续训精确恢复。
- **双优永久快照**：每 `val_every` 步在 512 窗密度分层固定验证集上评估，永久保留 `best.pt`（最低 `val/ratio`）与 `best_blind.pt`（最低 `val/blind_ratio`），其余步级 checkpoint 按 `keep_last = 3` 滚动保留。

---

## 3. 推理采样、物理排斥解码与谱面导出

完整端到端推理流水线由 [`beatmorph/infra/e2e.py`](../../beatmorph/infra/e2e.py) 编排，分为四个阶段：

### 3.1 全曲预处理与窗口调度

1. 基于模板谱面提取可游玩子谱，调用 `build_song_valid_domain_mask` 向量化计算全曲 `(K, T_full)` 合法积分域（仅在 5 秒内存在零速或速度变号的高危窗回退精确 `pre_hit_approach_horizon` 步进校验）。
2. 按 `SongWindows` 切分重叠推理窗，并绑定精确局部多段 `local_bpm_points`；可选运行 4 状态循环 Viterbi 1/8 拍音频相位对齐；窗间重叠前缀经 `_build_prefix_tensors` 执行 Hold 安全注入。

### 3.2 迭代并行采样（`beatmorph/generation/sampling.py`）

采用生产预设 `SamplingConfig.phigros_stage(steps=8)`：

- **余弦分层舞台时间片揭示**：按舞台时间片 `(b, :, τ)` 同步揭示，活跃时间片（$\mu \ge 0.05$）按置信度 $\min(\mu, 4)\cdot p_{\max}\cdot\text{count\_cert}$ 排序优先提交，背景片按 $-\mu$ 排序。
- **无孤儿延迟队列回填（`state_fill="holdsafe_counts"`）**：仅向新揭示时间片写入状态；每步仅采样 4 类起手音符（绝不凭空回填孤儿 `HOLD_END`），为抽中的 `HOLD` 沿 `(k, x ± note_half_width, s)` 纤维解析落点并将未来终点登记至 `pending_hold_ends` 延迟队列，待对应终点时间片揭示时再写入；同步施加贴图宽度硬核 1D-NMS（豁免同位 `TAP ↔ DRAG/FLICK` 复合）。
- **揭示提交与风格校准**：每步强制用 `valid_domain_mask` 清零非法域强度，对 `lam`、`cell_prob` 与 `chord_logits` 执行 commit-on-reveal 提交；支持对数几率域风格 CFG 引导与经验贝叶斯边缘风格校准。

### 3.3 物理排斥解码与 Hold 纤维耦合（`beatmorph/decoder/`）

采用生产预设 `ThinningConfig.phigros_physical(chord_copula=True)`（[`thinning.py`](../../beatmorph/decoder/thinning.py)）：

- **亚泊松无偏计数**：采用最小方差无偏整数计数 $\lfloor\mu\rfloor + \mathrm{Bern}(\mathrm{frac}(\mu))$，同时保留多押高并发能力。
- **舞台离散 Chord Copula**：当时间片满足总期望 $\mu_{\text{stage}} \ge 0.35$ 且辅助头多押概率 $P(N \ge 2) \ge 0.40$ 时，将舞台目标押数向条件多押期望平滑融合（`alpha = 0.70`，上限 `4.0`）。
- **硬核排斥与纤维耦合 Hold**：以 `RPE_NOTE_SPRITE_WIDTH` 执行空间硬核排斥（保留同位 `TAP ↔ DRAG/FLICK` 复合与 `flank_min_share = 0.15` 侧翼自抑制），按 `min_token_onset_mass = 0.20` / `min_halfbeat_onset_mass = 0.28` 压制静默尾噪，并沿 `(k, x ± half_width, s)` 纤维向后解析 `HOLD_END`（上限截断至同纤维下一音符及 `max_hold_beats = 4.0`）。

### 3.4 格式吸附、红线 6 门禁与 `.pez` 导出

1. `pipeline.py` 完成 `pair_events`（$\tau \to s$ 转换与 `hold_pair_x_tol_bins=2` 纤维配对）→ `postprocess_events` → `chart_from_events`（先执行 `1/48` 拍格式格点吸附 `snap_notes_to_format_grid`，再进入合法性校验）。
2. `restore_full_lines` 复原完整模板判定线，`keep_scorable_notes` 与 `postprocess_chart`（[`legality.py`](../../beatmorph/decoder/postprocess/legality.py)）清除越界线索引、反序/零长 Hold 与重复事件并记录修复日志（绝不钳位 `position_x`）。
3. [`beatmorph/io/formats/rpejson/writer.py`](../../beatmorph/io/formats/rpejson/writer.py) 在 `report.is_legal` 为真时才写出确定性 LF 编码 RPEJSON（剥离合成尾哨兵）；[`beatmorph/data/phira/export.py`](../../beatmorph/data/phira/export.py) 打包根平铺 `.pez`（含 `info.yml`、`chart.json`、音频与曲绘），剥离模板谱师归属字段并通过 `ChartPackage.open` 往返自检。
