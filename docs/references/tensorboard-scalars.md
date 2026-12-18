# TensorBoard 标量参考（训练 + 验证 + E2E + 门禁）

> 本文是**读图手册**：TensorBoard 里每一条曲线的定义、单位、来源与判读要点。
> 权威记录是 `logs/loss_history.jsonl`（TB 只是可视化视图），门禁权威记录是 `gates.txt`。
> 键名 → TB 标签映射唯一定义在 [`beatmorph/infra/train_loop.py`](../../beatmorph/infra/train_loop.py) 的 `SCALAR_TAGS`。
>
> 同步版本：2026-12-18（覆盖 RFC-0037..0057 v3：`loss_reduction="measure"`、`val/blind_ratio`、梯度分层遥测、风格对照与 `e2e/*` 指标）。

---

## 0. 从哪来、怎么看

| 项 | 值 |
|---|---|
| 启动 | `uv run tensorboard --logdir runs` |
| event 文件 | `runs/<experiment>/<时间戳>/logs/events.out.tfevents.*` |
| 权威记录 | `runs/<experiment>/<时间戳>/logs/loss_history.jsonl`（每 `run.log_every` 步一行） |
| 门禁记录 | `runs/<experiment>/<时间戳>/gates.txt`（TB 的 `gate/*` 为 0/1 视图） |
| 写入代码 | 训练：`train_loop._flush_scalars()`；门禁：`gates.write_tb_scalars()` |
| 刷新频率 | 每 `run.log_every`（默认 **50**）步 flush；`val/*`、`cond/*` 仅在 `val_every` 步写入；`e2e/*` 仅在 `e2e_every` 步写入 |

### 读图四原则

1. **非有限值不进 TB**：`±inf` / `NaN` 仅保留在 `loss_history.jsonl` 中，避免压平曲线。
2. **断点 ≠ 0**：无定义的步（如无事件窗的 `integral_per_event`）直接省略，不补 0。
3. **跨口径不可直接混比**：`loss_reduction="measure"`（RFC-0043/0048）与早期 `per-event` / `sum` 口径不同；跨口径对比请参考 `train/loss_sum_raw` 或同测度验证集 `val/ratio`。
4. **TB 只是视图**：自动化判定与归档一律以 `loss_history.jsonl`、`val_composition.json` 与 `gates.txt` 为准。

---

## 1. 命名空间总表

| 前缀 | 条数 | 写入时机 | 职责 |
|---|---:|---|---|
| `train/` | 18 | 每个记录步 | 训练损失及分层分解、梯度层级范数、非有限跳过计数、步时拆分、学习率 |
| `perf/` | 1 | 每个记录步 | 数据供给占步时比例 |
| `sys/` | 2 | 每个记录步 | PyTorch 分配器高水位与空闲保留显存 |
| `coverage/` | 3 | 每个记录步 | 当前 Epoch 进度与窗口/谱面覆盖率 |
| `val/` | 20 | **仅 val 步** | 512 窗固定验证集读数（主判据 `val/ratio` 与盲态主判据 `val/blind_ratio`） |
| `cond/` | 3 | **仅 val 步** | 条件干预三元组（音频置零/置换、事件轨置零） |
| `e2e/` | 5 | **仅 e2e 步** | 周期性整曲推理耗时、音符数、合法性与失败标记 |
| `gate/` | 3 | **step 0 一次** | G1 / G3 / G4 门禁 PASS(1) / FAIL(0) |

---

## 2. `train/*` —— 训练损失、梯度与步时

当前生产训练损失采用**条件测度无偏归一化（`loss_reduction="measure"`，RFC-0043 / RFC-0048 R3）**，在合法遮盖域 $\Omega_{\text{occ}}$ 上 1:1 评估精确泊松 NLL 并除以仅依赖条件输入的 $D_{\text{cond}}$（生产配置叠加多押辅助头 CE `chord_aux_weight = 0.15`）。

### 2.1 损失与分层

| TB 标签 | 定义 | 怎么读 |
|---|---|---|
| `train/loss` | 当前配置优化的实际总损失（`measure` 口径） | 生产主优化目标 |
| `train/loss_nonempty_per_event` | 非空窗的每事件平均 NLL | 辅助观察事件侧拟合趋势 |
| `train/loss_sum_raw` | 未归一化原始泊松 NLL 总和 | 仅用于跨归一化口径的历史对照 |
| `train/loss_empty` | 批内空窗的逐窗总损失（恒等于积分项） | 下降仅表示空窗 $\lambda$ 压低，不代表学会放点 |
| `train/loss_nonempty` | 批内非空窗的逐窗总损失 | 非空窗总体 NLL |
| `train/empty_share` / `train/nonempty_share` | 批内空窗 / 非空窗占比 | 诊断批次分布平稳性 |
| `train/integral_per_event` | $\sum\int\lambda\,\mathrm{d}V / \sum n$ | 训练期计数校准度（期望接近 1.0） |

### 2.2 梯度、稳定性与学习率

| TB 标签 | 定义 | 怎么读 |
|---|---|---|
| `train/lr` | 主参数组当前学习率 | 确认预热（300 步）与余弦退火曲线正常 |
| `train/grad_norm` | 裁剪前全局梯度 L2 范数 | 结合 `clip_active` 观察数值稳定性 |
| `train/clip_active` | 本步是否触发梯度裁剪（`0/1`） | 持续 1.0 且范数发散时需检查学习率或精度 |
| `train/grad_norm_trunk` | 主干层参数梯度范数 | 与 `grad_norm_head` 对比，防主干梯度消失 |
| `train/grad_norm_head` | `FieldHead` 输出头梯度范数 | 定位头/干梯度失衡 |
| `train/grad_norm_l0_to_last` | 首层与末层梯度范数比 | 监控深层残差梯度传导健康度 |
| `train/skipped_nonfinite` | 非有限梯度/损失保护跳过的**累计步数** | **核心死锁告警**：若持续增长说明训练已失稳但未报错退出 |

### 2.3 步时拆分

| TB 标签 | 定义 |
|---|---|
| `train/step_time_s` | 完整优化步墙钟耗时（含取批） |
| `train/data_time_s` | DataLoader / 取批等待耗时 |
| `train/compute_time_s` | 前向 + 反向 + 优化器（含 L2-SP / EMA）耗时 |

---

## 3. `perf/*`、`sys/*` 与 `coverage/*`

| TB 标签 | 定义 | 判读要点 |
|---|---|---|
| `perf/data_share` | `data_time_s / (data_time_s + compute_time_s)` | **看均值而非中位**；启用 `v3` 窗口缓存后正常应远低于 20% |
| `sys/peak_vram_gib` | `torch.cuda.max_memory_allocated()` 高水位（GiB） | 仅是分配器口径；排查显存墙须以 `nvidia-smi` / `rocm-smi` 为准 |
| `sys/vram_reserved_gib` | 分配器保留但空闲的显存量（GiB） | 验证显存回收卫生是否正常 |
| `coverage/epoch` | 当前单调递增的分数 Epoch | 确认多轮推进节奏 |
| `coverage/windows_seen` | 本 Epoch 已消费窗口占比（`0–1`，每轮归零） | 锯齿形态；平滞说明供给异常 |
| `coverage/charts_seen` | 本 Epoch 去重谱面覆盖率（`0–1`，每轮归零） | 分层抖动发牌下应平稳爬升至 `1.0` |

---

## 4. `val/*` —— 512 窗固定验证集读数（仅 val 步）

固定验证集默认由 **512 个密度分层窗口**构成（4 个非空层 + 空窗层，固定遮盖与 `permute_lines=False`，集合指纹落盘于 `logs/val_composition.json`），所有读数按有效线数加权归约。

### 4.1 核心判据与选模指标

| TB 标签 | 定义 | 怎么读 |
|---|---|---|
| **`val/ratio`** | `val/nll / val/nll_masked_constant` | ✅ **综合主判据**（`< 1.0` 优于常数场）；**`best.pt` 选模依据** |
| **`val/blind_ratio`** | `val/nll_full_event / val/nll_full_constant`（100% 全盲前向） | ✅ **盲态生成核心判据**（零额外 GPU 前向）；**`best_blind.pt` 选模依据** |
| **`val/nll_shuffled_delta`** | `val/nll_shuffled − val/nll`（遮盖内线内置换） | ✅ **防零信息红线**：必须严格 **`> 0`** |

> **判读红线（RFC-0037 R1）**：任一 val 点满足 `val/ratio >= 1` 或 `val/nll_shuffled_delta <= 0` ⇒ 该 run 的扩规模结论作废。

### 4.2 其余 `val/*` 明细

| TB 标签 | 定义 | 说明 |
|---|---|---|
| `val/nll` / `val/nll_masked_constant` | 遮盖测度下模型 NLL / 同测度闭式最优常数场 NLL | `val/ratio` 分子与分母 |
| `val/nll_full_event` / `val/nll_full_constant` | 100% 盲态全事件口径模型 NLL / 全盲最优常数场 NLL | `val/blind_ratio` 分子与分母；勿与遮盖测度 `val/nll` 直接比 |
| `val/nll_shuffled` | 遮盖内线内置换后的 NLL | `val/nll_shuffled_delta` 基线 |
| `val/nll_oracle_style` / `val/nll_oracle_style_delta` | 注入真实整谱风格条件时的 NLL 及相对无风格基线的增益 | 衡量键型风格条件的可控性与信息量（RFC-0051） |
| `val/nll_empty` / `val/nll_nonempty` | 空窗 / 非空窗分层验证 NLL | 定位空窗误报或非空窗拟合问题 |
| `val/integral` / `val/events` / `val/pred_over_true` | 预测总积分、真实事件数及其比值 | `pred_over_true ≈ 1.0` 表示计数校准良好 |
| `val/windows` / `val/lines` / `val/empty_share` / `val/r0_share` / `val/time_s` | 验证集构成、有效线数、空窗比、退化比与耗时 | 诊断验证集一致性与墙钟开销 |

---

## 5. `cond/*`、`e2e/*` 与 `gate/*`

### 5.1 条件干预三元组（`cond/*`，仅 val 步）

同批、同权重前向差分 $\Delta = \text{NLL}(\text{干预}) - \text{NLL}(\text{基线})$；$\Delta > 0$ 说明该条件确实降低了损失：

| TB 标签 | 干预方式 | 意义 |
|---|---|---|
| `cond/audio_zero_delta` | 音频特征置零 | 音频模态总边际价值 |
| `cond/audio_perm_delta` | 音频时间轴置换（分布内破坏对齐） | 音频**时间对齐**被真实利用的直接证据 |
| `cond/track_zero_delta` | 判定线事件轨置零 | 舞台轨道条件的边际价值 |

### 5.2 周期性端到端产物遥测（`e2e/*`，仅 e2e 步）

由 `beatmorph/infra/e2e.py` 在每 `run.e2e_every` 步记录（非门禁，失败不中断训练）：

| TB 标签 | 含义 |
|---|---|
| `e2e/time_s` | 整曲推理与导出耗时（秒） |
| `e2e/failed` | 是否执行异常（`0` 正常 / `1` 失败） |
| `e2e/notes` | 最终合法导出谱面的总音符数 |
| `e2e/legal` | 红线 6 合法性校验结果（`1` 合法 / `0` 违规） |
| `e2e/windows` | 整曲切分的推理窗口总数 |

### 5.3 健全性门禁（`gate/*`，step 0 写入一次）

| TB 标签 | 门禁 | 通过条件（`= 1`） |
|---|---|---|
| `gate/G1_pass` | G1 单 batch 过拟合 | 有界步数内将单批 loss 压至阈值以下 |
| `gate/G3_pass` | G3 常数基线 | 模型在 fp32 全事件批上显著优于闭式最优常数场 |
| `gate/G4_pass` | G4 帧率契约 | 音频帧数与派生帧率（75 Hz）匹配 |
