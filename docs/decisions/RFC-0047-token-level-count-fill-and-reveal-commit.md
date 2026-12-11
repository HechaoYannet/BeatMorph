# RFC-0047：Token 级计数态回填与揭示期输出提交（修复端到端采样零音符塌陷）

> 状态：**已采纳**（2026-12-10，由 600 谱面 Epoch 1 `best.pt` 端到端 `.pez` 打包复检中发现并实证修复）
> 涉及模块：`beatmorph/generation/sampling.py`、`beatmorph/infra/e2e.py`、`tests/unit/generation/test_sampling.py`
> 关联前置：[RFC-0039](RFC-0039-training-baseline-val-and-e2e-artifacts.md)（E2E 人工审阅件）、[RFC-0043](RFC-0043-unbiased-measure-loss-and-continuous-masking.md)（`state_fill="counts"` 与 `reveal_granularity="token"`）、[RFC-0044](RFC-0044-structured-spatial-and-hold-duration-heads.md)（结构化条件空间头）

## 1. 背景与实测根因

600 谱面 Epoch 1 验证运行（`runs/verify_600charts_rfc0045/20261210-075648`）的 `best.pt`（step 5500，`val/ratio = 0.3200`，`val/pred_over_true = 1.0371`）在运行端到端全谱生成 `generate_chart`（《赴大荒》 `chart_id=15831`，原谱 1,284 note）时产出 **0 note**（`model_expected_events = 0.128`），`step-0005000.pt` 产出 **2 note**（`1.201`）。

逐层排查（`task-791`、`task-824`）排除了模型权重塌陷，定位出推理采样路径 `beatmorph/generation/sampling.py` 的两处结构性缺陷：

1. **逐格四舍五入使空间不确定下的 `counts` 回填全军覆没**：
   在结构化条件头 $\lambda_{k,\tau}(x,s,c) = \Lambda_{k,\tau} \cdot p_{k,\tau}(x,s,c)$ 下，全遮盖初态（`r = 1.0`）单窗单拍总期望事件数 $\Lambda_{k,\tau} \approx 1.0\text{–}1.3$，但分布分摊到 $X \times S \times C = 1280$ 个格元后，单格期望计数最大值仅 `0.05–0.08`（远小于 `0.5`）。旧 `_fill_values` 按单格 `torch.floor(expected_counts + 0.5)` 取整，把 **100% 的格元抹成 `0.0`**，等价于逐步向模型喂入「已确认为空谱」的强条件，导致到第 8 步时全谱收敛到 `0.0016` 事件。
2. **`mask_lambda = True` 下的末步 `r = 0` OOD 前向覆盖已揭示预测**：
   训练配置开启 `mask_lambda = True`，模型仅在 `occlusion == True` 的位置接受泊松 NLL 监督；`r = 1.0` 单步预测在《赴大荒》1/5 抽样窗上准确给出 `250.83`（全曲折合 `~1,254`，与真值 `1,284` 吻合），但在第 8 步揭示完所有 token（`occlusion` 全 `False`）后，旧实现于 `sampling.py:319` 再做一次无遮盖前向，导致校准事件数萎缩约 3 倍（`val[8]: 14.08 -> 4.80`）。
3. **元数据错写**：`beatmorph/infra/e2e.py:823` 仍硬编码写出 `"state_fill": "binary"`，未反映实际生效的 `SamplingConfig`。

## 2. 决策方案

1. **Token 级确定性计数分配 `_token_counts_fill`**（`state_fill="counts"` 且 `reveal_granularity="token"`）：
   - 先沿 `(X, S, C)` 维对每个 `(b, k, t)` token 求总期望事件数 `tok_sum = expected_counts.sum(dim=(3,4,5))`，按 `n_events = floor(tok_sum + 0.5)` 确定该 token 写入的离散事件个数；
   - 按该 token 内 `expected_counts` 降序选出前 `n_events` 个格元写 `1.0`，其余保持 `0.0`（确定性、无隐式 RNG，维持 `>99.8%` 稀疏度与 `state.sum() == n_events`）。
   - `"event_count"` 置信度在 token 粒度聚合时按 token 总期望 `sum` 排序（而非单格 `amax`）。
2. **揭示期同步提交（Commit-on-Reveal）**：
   - 当 `reveal_granularity == "token"` 且 `model.config.mask_lambda` 为真时，在每个 token 从被遮盖态被揭示的当步（`occlusion == True` 有效监督域），将其 `lam`、`cum`、`cell_prob` 写入 `committed_*` 缓冲，作为 `sample()` 的最终输出（跳过末步无监督 `r = 0` 覆盖）。
3. **诚实记录元数据**：`e2e.write_artifact` 从 `SamplingConfig()` 读取实际 `state_fill` 与 `reveal_granularity` 落盘。

## 3. GPU 实证对比（`best.pt` @ step 5500）

| 样本 / 切分 | 真实事件数 | 修复前 `sample(8, counts)` | 修复后 `commit_on_reveal` |
|---|---:|---:|---:|
| `val[8]` | `13.0` | `0.0016` | **`14.08`** |
| `val[10]` | `13.0` | `0.0015` | **`13.33`** |
| `val[16]` | `12.0` | `0.0019` | **`22.96`** |
| 《赴大荒》 1/5 窗 (`29/145`) | `~257` (`1284/5`) | `0.14` | **`250.46`** (全曲折合 `~1252`) |
