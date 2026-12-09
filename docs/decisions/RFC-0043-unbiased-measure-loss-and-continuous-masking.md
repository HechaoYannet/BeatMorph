# RFC-0043 — 条件测度无偏 Poisson NLL 损失与连续时间计数掩码补全

- 状态：**已采纳** ｜ 提出日期：2026-12-10 ｜ 决定日期：2026-12-10
- 提出者：主会话（依据 `RFC-0037` 偏差推导与 `sampling.py` 审计）
- 影响模块：`beatmorph/generation/losses.py`、`beatmorph/generation/masks.py`、`beatmorph/generation/sampling.py`、`beatmorph/infra/config/schema.py`、`beatmorph/infra/train_loop.py`、`configs/phigros_masked.yaml`

---

## 1. 背景

1. **RFC-0037 `per_event` 归一化的统计收缩偏差与空窗尖峰**：
   在随机点过程 $N \mid x \sim \text{Poisson}(\Lambda^*(x))$ 中，损失分母若取目标随机实现 $D(y) = \max(E_{\text{total}}(y), 1)$：
   - 对非空样本而言，给定条件输入 $x$，期望平稳条件为 $\mathbb{E}\big[\frac{N - \hat{\Lambda}(x)}{\max(N, 1)} \mid x\big] = 0$，即
     $$\hat{\Lambda}(x) = \frac{1 - e^{-\Lambda^*(x)}}{\mathbb{E}\big[1/\max(N, 1) \mid x\big]} < \Lambda^*(x)$$
     （例如 $\Lambda^*=2$ 时 $\hat{\Lambda}/\Lambda^* \approx 0.685$），系统性把高事件结果按 $1/N$ 降权、低事件结果升权，**数学上注定造成真实模型被压低到 0.59–0.70 倍区间**（实测历史 `val_pred_over_true` 恰好落在该区间）。
   - 同时当窗内仅有 0 或 1 个事件时，分母骤降至 `1`，导致空/超稀疏窗积分梯度比常规 36-事件窗放大 **36×**，直接恶化梯度方差。
2. **`sampling.py` 离散迭代解码全 1 OOD Bug**：
   `state_fill="binary"` 在 `sampling.py:214-231` 将已揭示格的 `state` 写入全 `1.0`（直到预算占满所有格元），而模型训练期看到的 `state` 为稀疏离散整数计数（>99.8% 格为 `0`），使多步去噪从第 2 步起严重分布外偏移（OOD）。此外，固定 `occlusion_ratio=0.5` 未覆盖高遮盖生成初态（`r -> 1`）。

---

## 2. 提议

### A. 条件测度无偏归一化（`loss_reduction="measure"`）
- 在 `masked_poisson_loss` 中保留 `"per_event"`（作为 `evaluate_val` / G3 历史对比统一口径及默认函数向后兼容参数），新增无偏归一化档位 `"measure"`：
  $$D_{\text{cond}}(x_b) = \max\Big(\rho_{\text{ref}}(\text{difficulty}_b) \cdot \sum_{k,t} \mathbb{I}[\text{occluded\_valid}_{b,k,t}] \cdot J_{b,t}\Delta\tau,\; 1.0\Big)$$
  其中 $\rho_{\text{ref}}(d) = 0.25 \cdot \max(d, 4.0)$ 仅依赖条件输入 $x_b$、网格几何测度及 `valid_domain_mask`，**与目标计数实现 $y_b$ 和模型参数 $\theta$ 统计独立**。
- 严格证明：因为 $D_{\text{cond}}(x)$ 仅是条件 $x$ 的函数，在点过程似然中为正的确定性条件权重，最优解满足 $\mathbb{E}[\nabla_{\hat{\Lambda}} \mathcal{L} \mid x] = 0 \iff \hat{\Lambda}(x) \equiv \Lambda^*(x)$（零收缩偏差、空窗与密窗梯度尺度一致）。

### B. MDLM 风格连续余弦遮盖调度（`occlusion_schedule="cosine"`）
- 训练期按采样 $u \sim \mathcal{U}(0, 1)$ 计算每窗遮盖比例 $r = \text{clamp}(\cos(\frac{\pi}{2} u), 0.15, 0.95)$，覆盖从全空白谱生成初态（95% 遮盖）到局部精细补全（15% 遮盖）的全轨迹；验证集保持固定 `occlusion_ratio=0.5` 可比口径。

### C. 计数态回填与 Token 级揭示（`sampling.py`）
- `iterative_decode` 默认改为 `state_fill="counts"` 与 `reveal_granularity="token"`：从预测强度计算出格内预期事件数 $\mu_j = \lambda_j \cdot dV_j$ 并采离散计数值（泊松采样或取整阈值计数）回填未遮盖区域，保持 `>99.8%` 空格为 `0.0`，并在同一 `(k, τ)` token 粒度上逐步揭示以严格匹配训练分布。

---

## 3. 验证判据

1. 合成泊松均值恢复单测：在 $N \sim \text{Poisson}(\Lambda^*=2.0)$ 上优化，`reduction="measure"` 无偏恢复 $\hat{\Lambda} \approx 2.0$，空窗与多事件窗梯度幅值同阶。
2. `sampling.py` `state_fill="counts"` 单测验证迭代解码产物稀疏度与合法性，且不影响历史显式 `"binary"` 单测语义。

---

## 4. 验证结果（2026-12-10）

- `tests/unit/generation/test_stability_and_structured_head.py` 等 55 项生成层测试全绿：验证了 `loss_reduction="measure"` 在 `Poisson(lambda*=2.0)` 合成目标上的无偏收敛（无 `per_event` 0.68× 收缩偏差）与 `valid_domain_mask` 删失交集、`sample_cosine_occlusion_ratio` 范围分布，以及 `state_fill="counts"` 稀疏计数回填与合法导出。
- 与 RFC-0042 联合通过 CPU/CUDA `G1/G3/G4` 门禁及真实 MERT `bf16-mixed` 训练/验证全链路。

---

## 5. 关联

- [RFC-0037](RFC-0037-remove-g2-and-per-event-loss.md)、[RFC-0041](RFC-0041-phira-runtime-cleaning-and-censored-domain.md)、[RFC-0042](RFC-0042-peri-ln-adaln-zero-qknorm-axial-backbone.md)
