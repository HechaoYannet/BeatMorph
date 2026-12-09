# RFC-0042 — Peri-LN + AdaLN-Zero + QK-Norm 轴向主干与物理轨道重构

- 状态：**已采纳** ｜ 提出日期：2026-12-10 ｜ 决定日期：2026-12-10
- 提出者：主会话（依据 `step-0254000.pt` / `quarantine-step-0060000.pt.bad` 实时取证剖析与前沿稳定性文献调研）
- 影响模块：`beatmorph/field/grid.py`、`beatmorph/generation/model.py`、`beatmorph/infra/config/schema.py`、`beatmorph/infra/train_loop.py`、`beatmorph/infra/checkpoint.py`、`beatmorph/data/dataset.py`、`configs/phigros_masked.yaml`

---

## 1. 背景（实证根因剖析）

对历史故障 checkpoint（`step-0254000.pt` 与 `quarantine-step-0060000.pt.bad`）的逐层审计推翻了"纯由积分项导致 `1e19` 爆炸"的单一假设，暴露出五项耦合结构缺陷：

1. **滑窗掩码失效（`band_mask` 符号错误）**：`model.py` 向 `nn.MultiheadAttention(attn_mask=...)` 传入了窗内 `1.0`、窗外 `0.0` 的浮点矩阵，PyTorch 将其**直接加到 attention logits** 上（窗内仅加 `+1.0` 偏置，窗外完全未屏蔽），导致全部 4 层 `local` 退化为全窗口全局平均，触发 $\tau$ 轴坍缩（`rel: 7.218 -> 0.00000`）。
2. **24 层串联 Post-LN + 无界 AdaNorm + 无 QK-Norm 导致主干死亡与 Rank-1 塌缩**：
   - `difficulty_proj` 无归一化；`layers.0..5.ada` 的 `1 + scale` 漂移到 `43.1..241.3`，注意力 logits 达 $6.4 \times 10^4$，Layer 3 激活幅值达 `1.37e5` 且全部 $K \cdot T$ token 塌缩为 Rank-1 向量（`std_min == std_med == std_max = 6.72e4`）。
   - 在 `bf16` 下，残差分支 `1.0 + 137000.0 == 137000.0` 逐位吞没输入，且反向传播每经一层 Post-LN 梯度被 $\sigma_{\text{in}} \sim 10^4$ 稀释，致使 `layers.0..1`、`FieldTokenEmbedding` 与 `audio_align` 梯度下溢至 **`10^{-38} = 0.0`**，而 Rank-1 相干叠加造成 `ada.proj` / `difficulty_proj` 产生 **`1e6..1e19`** 尖峰。
3. **`track_norm = nn.LayerNorm(5)` 除零奇点**：跨 5 个异构物理单位做 LayerNorm 时，静止空线（全 0 或常数）触发 `Var -> 0`（$1/\sqrt{\varepsilon} \approx 316\times$ 增益），在 `quarantine-step-0060000.pt.bad` 与 `step-0254000.pt` 中均高居优化器 `exp_avg_sq` 榜首。
4. **`FieldTokenEmbedding` 134× 范数失衡**：稠密全 1 `occlusion`（$\|x\|_2 = \sqrt{1280}$）经 Kaiming Linear 映射范数为 `37.65`，而单音符 `visible`（$\|x\|_2 = 1$）范数仅 `0.258`，输入信噪比被淹没。
5. **跨线全局注意力 $O((KT)^2)$ 与缺少 warmup/跨 epoch 续训修复**：在长窗口 `T=768` 下全局层显存开销过大；且缺少 LR warmup，续训跨 epoch 时 `(epoch, slot)` 计算错位并丢失 `best_ratio`。

---

## 2. 提议

### A. 注意力修复、位置编码与轴向分解
1. 修复 `band_mask` 为严格加性对数掩码：**窗内 `0.0`，窗外 `-inf`**。
2. 为 $\tau$ 轴引入 **`1D-RoPE`** 与**拍内周期嵌入**（周期通过 `FieldGrid().subdivisions_per_beat` 派生，严守 AST 与物理常量派生红线）。
3. 增加轴向全局模式（`global_mode: "axial"`，默认写进 `phigros_masked.yaml`）：将昂贵的 $(K\cdot T)^2$ 全局注意力拆分为 **$\tau$ 轴内全窗自注意力 $O(KT^2)$** + **同刻跨线交叉注意力 $O(TK^2)$**，显存降低一个数量级以上（保留 `"joint"` 向后兼容）。

### B. Peri-LN + AdaLN-Zero + QK-Norm + fp32 输出头
- 引入 **Peri-LN**（`sublayer` 前后各加独立 `_RMSNorm`，`residual` 保持恒等无缩放通路，兼顾深度梯度穿透与激活有界性，ICML 2025）与 **AdaLN-Zero**（条件路径先过 `_RMSNorm`，`ada_proj` 零初始化，`scale` 经 `1.5 * tanh` 有界，`gate = tanh(atanh(0.2) + delta)` 有界且初值 `0.2` 保留首步条件梯度响应）。
- 所有自注意力（$\tau$ 与跨线）及交叉注意力（Audio、Track）的 Q / K 全部施加逐头 `QK-Norm`（`_RMSNorm(d_head)`），彻底杜绝 logits 爆炸与 Rank-1 塌缩；对大窗口（`B·K·T >= 4096`）自动开启 `use_reentrant=False` 激活重计算，注意力调用不强制 `sdpa_kernel`（遵守 Windows GPU TDR 红线）。
- 输出头 `FieldHead` 在 **`fp32`** 下运行，稀疏先验初始化 `cum_head.bias = -4.0`（`std = 0.02`），对空间特征 logits 做柔和软顶封（softcap=15）防止 `exp` 溢出的同时保持 `rate_logit` 上限仅单侧钳位以兼容 G1 `initial_head_bias=20.0`。

### C. 无奇点物理轨道编码 + 模态 Dropout + 平衡场嵌入
- 废除 `nn.LayerNorm(5)`，用基于派生常量的有界物理编码器替代：
  $$[\text{asinh}(x / W_{\text{half}}),\;\text{asinh}(y / H_{\text{half}}),\;\cos\theta,\;\sin\theta,\;\text{clamp}(\alpha / 255, -2, 2),\;\text{asinh}(\text{speed}/10)] \to \text{Linear} \to \text{SiLU} \to \text{RMSNorm}$$
- 新增 `track_dropout`（`phigros_masked.yaml` 设为 `0.4`），训练期按 `(b, k)` 随机置为可学习空轨向量，阻断「纯看线闪动快捷键、忽略音频」捷径。
- 重构 `FieldTokenEmbedding`：对 `visible` 做 `log1p` 与沿 $X$ 的 1D 空间卷积特征提取后经门控 `RMSNorm`；对 `occlusion` 按 $1/\sqrt{\text{cells}}$ 缩放后经 `RMSNorm`，消除 `134×` 范数失衡。

### D. 训练稳定性与续训基础设施修复
- 修复 `train_loop.py` 跨 epoch 续训 `first_epoch` / `first_slot` 计算、持久化 `best_ratio` 防止重覆写 `best.pt`，并修复 `mask_lambda=True` 下 `val_nll_full_event` 计算全遮盖前向导致的 `+Inf`。
- `dataset.py` 在 `_WindowEntry` 落盘 `n_events`/`n_lines`（`_PLAN_CACHE_VERSION = 2`），使无 `window_cache` 时也能 $O(1)$ 运行分层验证（RFC-0039 R2）。
- 加入线性 LR warmup（1500 步）+ cosine 衰减，以及对归一化层/偏置/嵌入解耦的 weight decay 分组，并记录主干层间梯度比率（`grad_norm_l0_to_last`）遥测。

---

## 3. 验证判据

1. `test_source_guards.py` 与 `test_config_schema.py` 零告警通过（`ModelConfig` 与 `ModelSchema` 严格 1:1 同步）。
2. CPU 与 CUDA 上 `smoke --gates-only`（G1/G3/G4）全部 PASS。
3. CUDA `bf16-mixed`（`T=768, K=16` 含零方差静态线与空窗）30 步压力探针：`skipped_nonfinite == 0`，预剪裁 `grad_norm < 50`，`layer0 / layer_last` 梯度比 $\in [0.1, 10.0]$（无 `10^{-38}` 下溢），峰值显存 $< 4.5\text{ GiB}$。

---

## 4. 验证结果（2026-12-10）

- 门禁自检（`smoke --gates-only` CPU 与 `--device cuda`）：G1 / G3 / G4 全绿（CUDA 上 `479.38 -> 1.07`；G3 `1.57 vs 6.35`）。
- CUDA `bf16-mixed` 30 步长窗极限压力探针（`T=768, K=16`，含全零静线与空窗）：`skipped_nonfinite = 0`（0 次 NaN/Inf），损失 `21.70 -> 1.21`，稳态 `grad_norm` 中位 `15.04`（原 `5301.1`），`grad_norm_l0_to_last` 中位 `1.52`（范围 `0.79..4.51`，彻底消除深层梯度下溢），激活检查点将峰值显存由 `5.72 GiB` 压至 **`1.75 GiB`**。
- 真实 MERT 微缩全链路训练与断点续训：G1（`213.23 -> -2.12`，300 步 / 21.1s）/ G3（`-1.17 vs 7.96`）/ G4（150 帧）全绿，`step 2 -> 6` `--resume latest` 无缝续训，`val/ratio` 持续下降（`1.0493 -> 1.0442 -> 1.0358`）。

---

## 5. 关联

- [RESEARCH-2026-11-08](../RESEARCH-2026-11-08-stability-sparsity-validity.md)、[RFC-0032](RFC-0032-local-layer-own-line-tracks.md)、[RFC-0039](RFC-0039-training-baseline-val-and-e2e-artifacts.md)、[RFC-0043](RFC-0043-unbiased-measure-loss-and-continuous-masking.md)
