# RFC-0045 — 跨窗梯度累积与无偏裁剪（解决 `B=1` 空/非空窗梯度冲突）

- 状态：**已采纳** ｜ 提出日期：2026-12-10 ｜ 决定日期：2026-12-10
- 提出者：决策者 + 主会话
- 影响模块：`beatmorph/infra/config/schema.py`、`beatmorph/infra/train_loop.py`、`beatmorph/infra/lightning_module.py`、`configs/phigros_masked.yaml`

---

## 1. 背景

在 30 张真实 Phira 谱面上的 200 步 CUDA 验证训练（`logs/loss_history.jsonl`）暴露出两项相互叠加的训练分布与优化失衡：

1. **取批前缀非平稳（`data.plan_window_shuffle: false`）**：
   `configs/phigros_masked.yaml` 仍沿用 `plan_window_shuffle: false`，导致每轮发牌器从全库谱面的第 0 窗（前奏静音段）依次推进，前 200 步空窗占比高达 **43%**（前 50 步达 **50%**），远高于真实语料平稳分布（~11% 空窗 / ~89% 非空窗，详见 `plan 07 §9-70`）。
2. **`batch_size=1` + `grad_clip_norm=1.0` 制造 `48×` 非对称裁剪偏差**：
   RFC-0043（`loss_reduction="measure"`）证明了**裁剪前**条件测度梯度的期望无偏性（$\mathbb{E}[g]=0 \iff \hat{\Lambda}=\Lambda^*$）。但在 `batch_size=1` 下，逐单窗先做 $\ell_2$ 裁剪再更新破坏了期望与非线性裁剪的可交换性：
   $$\mathbb{E}\big[\text{clip}(g_{\text{nonempty}}, 1.0)\big] + \mathbb{E}\big[\text{clip}(g_{\text{empty}}, 1.0)\big] \neq 0$$
   200 步日志实测统计：
   - **非空窗（$n=114$）**：裁剪前 `grad_norm` 中位数 **`47.96`**（最高 `520.61`），**`100.0%` 触发 `1.0` 裁剪**，中位有效更新权重被压至 **`0.0208`（缩小 `48.0×`）**；
   - **空窗（$n=86$）**：裁剪前 `grad_norm` 中位数 **`0.71`**，仅 `41.9%` 触发裁剪，中位有效更新权重保持 **`1.0000`（`1.0×` 全额生效）**。

不同谱面拥有各自独立的 BPM 网格身份（`FieldGrid`），无法直接拼入同一个 `FieldBatch`；但可以通过跨微批梯度累积在**优化步边界**等价构造跨谱虚拟大窗口。

---

## 2. 提议

### R1：跨窗梯度累积 `optim.grad_accum_steps`
- 在 `OptimConfig` 新增 `grad_accum_steps: int = 1`（schema 默认值保持 `1`，向后逐位兼容；**参与续训配置指纹**，不加入 `RESUME_IGNORED_KEYS`）；在 `configs/phigros_masked.yaml` 设为 **`8`**。
- 训练循环每优化步在 `O(1)` 激活显存下连续拉取 $M = \text{grad\_accum\_steps}$ 个微批，各自计算 `loss / M` 并累加梯度（$M=1$ 时直接 `loss.backward()` 保持逐位等价）：
  $$\bar{g} = \frac{1}{M}\sum_{m=1}^{M} \nabla_\theta \mathcal{L}_m$$
  于单次 `clip_grad_norm_` 与 `optimizer.step()` 之前让空窗积分抑制项与非空窗事件拉升项在线性空间先无偏抵消。
- 游标与续训契约：流式取批起点按 `start_micro_step = (start_step - 1) * M + 1` 定位；若某微批出现非有限 loss，仍消费完本优化步剩余微批后再整步跳过并 `zero_grad`，保证 `source._cursor` 严格按每优化步 $M$ 窗前进。
- Lightning 后端同步透传 `accumulate_grad_batches=max(1, int(cfg.optim.grad_accum_steps))`。

### R2：生产配置启用 `data.plan_window_shuffle: true`
- 在 `configs/phigros_masked.yaml` 开启 `plan_window_shuffle: true`，保持 100% 谱面覆盖率与轮转结构不变的同时，使任意训练前缀恢复真实语料平稳分布（~89% 非空窗 / ~11% 空窗）。

### R3：生产裁剪阈值重标定为 `optim.grad_clip_norm: 10.0`
- schema 默认值保持 `1.0`（不影响 `smoke` 与旧门禁基线）；在 `configs/phigros_masked.yaml` 设为 **`10.0`**，让梯度裁剪退回防偶发极端尖峰的护栏，而非每步强制截断。

---

## 3. 备选方案

1. **阈值法（仅对高概率 note 计算 loss）**：否决。会制造自激盲区（低估区域永远拿不到拉升梯度），且忽略背景积分项会破坏 $\int \lambda\,dV = \mathbb{E}[N]$ 的泊松计数校准。
2. **拉长单窗 `t_window`**：否决。长窗易撞上跨 BPM 变更点与 Hold 切断而损失数据，且前奏静音段扩窗后仍为空窗。
3. **两阶段空窗课程学习**：否决。开启 `plan_window_shuffle` 后语料本就以非空窗为主（~89%），无需课程切换；且二阶段若仍为 `B=1 + clip=1.0`，非对称裁剪偏差依然存在。

---

## 4. 关联

- [RFC-0034](RFC-0034-data-supply-throughput.md)、[RFC-0037](RFC-0037-remove-g2-and-per-event-loss.md)、[RFC-0043](RFC-0043-unbiased-measure-loss-and-continuous-masking.md)
