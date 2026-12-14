# RFC-0052 — ROCm 热路径解锁与 Token 折叠稀疏泊松训练通路

- 状态：**采纳（已实施并完成逐位数值等价单测与 W7900D 实机验证）** ｜ 提出日期：2026-12-12 ｜ 决定日期：2026-12-12
- 提出者：主会话（依据 `AMD Radeon Pro W7900D` 47.98 GiB 实机 `torch.profiler` 根因拆解）
- 影响模块：`beatmorph/generation/batch.py`、`beatmorph/generation/losses.py`、`beatmorph/generation/model.py`、`beatmorph/data/dataset.py`、`beatmorph/data/window_cache.py`、`beatmorph/infra/train_loop.py`、`tests/unit/generation/test_rfc0052_fast_train.py`
- 关联前置：[RFC-0044](RFC-0044-structured-spatial-and-hold-duration-heads.md)、[RFC-0046](RFC-0046-window-cache-v2-and-sparse-dynamic-masking.md)、[RFC-0048](RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md)、[RFC-0049](RFC-0049-portable-compact-window-cache-v3-and-amd-training.md)、[RFC-0051](RFC-0051-spatially-aware-channel-head-and-controllable-style-conditioning.md)

---

## 1. 背景与 W7900D `torch.profiler` 实测诊断

在 Radeon Cloud `AMD Radeon Pro W7900D`（47.98 GiB VRAM、241 W 功耗上限、PyTorch `2.12.0+rocm7.14.1`）实测 `phigros_masked_amd` 冒烟时，观察到步时高达 `~0.8–1.8 s` 且 GPU 功耗仅 `64–78 W`。通过 `torch.profiler` 逐算子拆解定位到四层叠加瓶颈：

1. **ROCm MIOpen 缺少 `gfx1100_48.HIP.fdb.txt` 调优库导致 5 个微型 `Conv1d` 严重退化**：
   - `FieldTokenEmbedding`（`vis_spatial_conv`、`vis_spatial_mix`）与 `FieldHead`（`x_conv1`、`x_conv2`、`x_shared_conv`）中共有 5 个仅约 100 参数的微型分组 1D 卷积。
   - 每逢动态线数 `K` 变化，MIOpen 触发 28–109 s 的 CPU 单核现场搜核编译（期间 GPU 掉至 11 W 空转）；即使预热后，这 5 个卷积在 `B=4, M=4` 下仍独占 **`541.6 / 956.6 ms`（>56%）** GPU 时间（6 层 Transformer 全部矩阵乘 + 注意力合计仅 `169.2 ms`）。
2. **8 GB WDDM 显存保护硬编码锁死 48 GiB 卡算力**：
   - `model.py` 硬编码 `_CHECKPOINT_TOKEN_THRESHOLD = 4096`，导致 `B>=4, K>=6` 即对全 6 层 Decoder、Embedding 与 `FieldHead` 开启激活重算（前向跑两遍）。
3. **每步 116+ 次 `hipStreamSynchronize` CPU-GPU 强同步**：
   - `_QKNormAttention.forward` 的 `bool(all_masked_rows.any())`、训练循环内每微批 `.detach().item()`、`assert_lambda_valid` 及 `_component_grad_norms` 约 250 次 `.item()` 不断打断 GPU 流水线（`profiler` 实测同步开销占 CPU 墙钟 `23.9%–52%`）。
4. **6D 稠密 `fp32` 场张量带宽墙**：
   - 训练主循环构造并反复读写 `(B, K, 192, 128, 2, 5)` 稠密 6D 张量（含训练期未使用的 `cumulative_lambda_batched`、同时计算 `softmax` 与 `log_softmax`、`occlusion` 6D 布尔展开与全量零元素卷积），掩盖了真实的 96 CU 算力。

---

## 2. 技术方案（数学精确等价、零模型参数/权重格式变更）

本案**不改变**任何模型权重名称、形状、架构定义、超参含义或断点格式，仅在数学恒等式成立条件下消除冗余计算与同步：

1. **原生张量等价执行 5 个微型 `Conv1d`（保留原 `nn.Conv1d` 模块与 `state_dict`）**：
   - `groups == in_channels, kernel_size == 5` 走 `F.pad + unfold(-1, k, 1) * w`（单算子 `48.61 ms -> 3.79 ms`，快 `12.8×`，零 MIOpen JIT 编译）；
   - `kernel_size == 1` 分组点卷积走 `torch.einsum`。
2. **无同步注意力与显存自适应激活检查点 + TF32**：
   - `_QKNormAttention.forward` 用 `torch.where` 在设备侧直接放行全掩码行第 0 列，消除 `bool(any())` 同步；
   - 按显存容量自适应 `_effective_checkpoint_threshold`：`< 16 GiB` 保留 `4096`，`>= 24 GiB`（如 W7900D 48 GiB）抬至 `131072`（常规批零重算，极端高 `K` 仍自动保底不 OOM）；
   - CUDA/ROCm 训练开启 `torch.set_float32_matmul_precision("high")`。
3. **零拷贝 `token_occlusion` `(B, K, T)` 指针校验通道**：
   - `WindowCacheReader` / `PairSample` / `collate_field_batch` / `FieldBatch` 携带可选 `token_occlusion: Tensor | None`，并通过 `verified_token_occlusion()` 在 $O(1)$ 内核对 `data_ptr()` 与最后三维 `stride == (0, 0, 0)`（防止 `dataclasses.replace(batch, occlusion=...)` 留下陈旧视图）。
4. **Token 折叠积分项 + 仅活性 Token 稀疏事件项（精确数学恒等）**：
   - 在满足 `mask_lambda=True`、`head="factorized"`、token 级遮盖、全舞台 `range_mask`、无输入直连 skip 等前提（`can_use_fast_train()`）时：
     - **积分项精确坍缩**：因 $\sum_{x,s,c} p(x,s,c\mid h) = 1$，有 $\int_{\Omega_{\text{occ}}} \lambda_{b,k}\,dV \equiv \sum_{t} \delta_{b,k,t}\,\mathbb{I}[\text{occ}_{b,k,t} \land \text{valid}_{b,k,t}]$，从 6D `(B,K,T,1280)` 坍缩至 3D `(B,K,T)`（缩小 `1280×`）；
     - **事件项稀疏计算**：仅抽取有监督非零事件的 `(b,k,t)` 活性 token 送入 `FieldHead._factorized_cell_logits` 计算 `log_softmax`（当批内零监督事件时过 1 个虚设零贡献 token 保持全部参数梯度非空且为 `0`）；
     - **输入侧稀疏可见嵌入 + 常量列和遮盖嵌入**：`FieldTokenEmbedding.forward_fast_tokens` 仅对可见且非空的 `(b,k,t)` 格点执行 `vis_spatial_conv/mix`，遮盖端直接按 `token_occlusion` 广播常量列和；
     - **训练循环单次同步**：微批内零 `.item()`，`accum_steps` 结束后单次合并 `.cpu()`；`_component_grad_norms` 改为设备侧聚合后单次拷贝。

---

## 3. 3,000 精选谱 20-Epoch 云端生产配方

结合 `BeatMorph-Phira-3K-v1` 实测装箱率（`B=8, M=4` 下 `34,110` 微批/epoch、均实批 `7.616`（装箱率 `95.2%`）、`B_eff=30.47`、精确 `4.00` 独立谱/步，遵循 [RFC-0045](RFC-0045-cross-window-grad-accum-and-unbiased-clipping.md) 与 [RFC-0051](RFC-0051-spatially-aware-channel-head-and-controllable-style-conditioning.md) 稳定性准则）：

- `optim.batch_size=8`、`optim.grad_accum_steps=4`、`optim.lr=0.00055`、`optim.warmup_steps=1000`
- `optim.max_steps=170550`（精确对应 `20.00` Epochs，`8,527.5` steps/epoch）
- `optim.val_every=8527`（每 Epoch 1 次完整盲评）、`run.save_every=4250`（每半 Epoch 存盘）、`run.max_wall_hours=7.5`

---

## 4. 备选方案与放弃理由

| 备选方案 | 放弃理由 |
|---|---|
| 修改模型架构删掉 5 个微型 `Conv1d` | 会破坏与本地既有 `.pt` 权重及 RFC-0051 结构对齐；原生 `unfold`/`einsum` 保持参数与数学完全逐位等价。 |
| 仅做方案 1（不折叠 6D 场） | 6D `(B,K,T,1280)` 在大 `B` 下仍受 GDDR6 带宽与显存墙限制（`B=32` 约 `67 win/s` vs 方案 2 理论 `200+ win/s`）。 |
| 将 `(B, M)` 改为 `B=32, M=1` | `plan_epoch` 同谱分块导致 `M=1` 单步仅见 1 张谱面，违背 RFC-0045/0051 每步混入 4 张独立谱面的梯度方差控制。 |

---

## 5. 关联

- [RFC-0049](RFC-0049-portable-compact-window-cache-v3-and-amd-training.md)（AMD 55G VRAM 云端长训方案）
- [RFC-0051](RFC-0051-spatially-aware-channel-head-and-controllable-style-conditioning.md)（空间感知通道头与 3K 生产超参标定）
