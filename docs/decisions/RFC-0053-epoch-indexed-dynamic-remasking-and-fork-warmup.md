# RFC-0053：按 Epoch 混入动态重遮盖种子与分叉断点 lr 再预热

> 状态：**采纳**（2026-12-13）
> 影响范围：plan 02 / 07；配置 `DataConfig.epoch_remask`（进 `RESUME_IGNORED_KEYS`）

---

## 1. 问题现象与实证依据

在 3,000 精选谱面全量生产训练（`runs/phigros_masked_3k_20ep/20261212-155543`，`B=8, M=4, B_eff=30.47, lr=0.00055`）中，Epoch 1 → Epoch 10 实测关键指标呈现典型的**静态遮盖记忆化 / 泊松场过度锐化**与**音频对齐深化并存**的双重轨迹：

| Epoch (`step`) | `train/loss` (轮均) | `grad_norm_trunk` | `val/ratio` | `val/nll` | `val/nll_empty` | `val/nll_full_event` | `val/pred_over_true` | `cond/audio_zero_Δ` | `cond/audio_perm_Δ` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 (`8,527`) | 9.0074 | 4.324 | 0.324256 | 3.8169 | 0.0260 | 11.0991 | 1.0409 | +0.6521 | +0.2905 |
| 4 (`34,108`) | 7.2619 | 2.171 | 0.272468 | 3.2073 | 0.0191 | **10.8037** | 1.0220 | +0.8783 | +0.3968 |
| 7 (`59,689`) | 6.7459 | 3.029 | **0.264275** | **3.1109** | 0.0158 | 11.2001 | 0.9581 | +1.0654 | +0.4112 |
| 8 (`68,216`) | 6.5520 | 3.479 | 0.267342 | 3.1470 | 0.0166 | 11.2142 | 0.9228 | +1.0240 | +0.3999 |
| 9 (`76,743`) | 6.3556 | 3.972 | 0.269104 | 3.1677 | **0.0107** | 11.4049 | 0.9453 | +1.4226 | +0.4615 |
| 10 (`85,270`) | 6.1217 | ~4.42+ | 0.273386 | 3.2181 | 0.0118 | 12.0004 | 0.8618 | **+1.4492** | **+0.4866** |

1. **Train / Val 分裂**：`train/loss` 持续加速下行（`9.01 -> 6.12`），`val/nll_empty` 降到 `0.0107–0.0118`，说明空窗背景积分项未恶化；但 `val/nll_nonempty` 在 Epoch 7 见底后连续 3 轮恶化，`val/nll_full_event`（100% 全遮盖从零生成）早在 Epoch 4 见底并在 Epoch 10 恶化至 `12.0004`（劣于常数基线 `11.7714`），`val/pred_over_true` 跌至 `0.8618`，且主干梯度范数在 LR 余弦退火期内反涨逾 2×（`2.044 -> 4.42+`）。
2. **代码根因**：`ChartPairDataset.__getitem__` 将跨轮固定常量 `self.config.seed`（默认 `0`）直接传入 `WindowCacheReader.sample()`（与 `_build_sample` / `_remask`）作为 `dynamic_cosine_seed` 和 `permute_seed`。这导致全部 259,795 个训练窗口在 20 个 Epoch 中始终面对完全相同的遮盖比例（其中 85% 的窗口永远抽不到 `r=1.0` 全遮盖）、完全相同的 token 遮盖掩码及判定线槽位排列。

---

## 2. 裁定方案（零缓存重建 + 零运行开销）

利用 `v3_3000` 窗口缓存仅存储原始稀疏计数并在每次 `sample()` 现算遮盖与置换的特性，加上 `ManifestBatchSource` 本来就按 Epoch 边界重建 `DataLoader` 并维护 `self._epoch`，落地三项最小改动：

1. **R1（按 Epoch 确定性混入动态遮盖与线置换种子）**：
   - 在 `beatmorph/data/dataset.py` 定义纯函数 `mix_epoch_seed(base_seed, epoch)`：`epoch <= 0` 时原样返回 `int(base_seed)`；`epoch > 0` 时通过奇常数乘法与按位混合 `((int(base_seed) & 0x7FFFFFFF) ^ ((ep * 0x9E3779B1) & 0x7FFFFFFF)) & 0x7FFFFFFF` 生成 31 位非负整数种子。
   - 为 `ChartPairDataset` 新增 `sample_for_epoch(index, *, epoch=0)`，并在 `_remask` / `_build_sample` 中贯穿 `base_seed`；原有 `__getitem__(index)` 等价于 `epoch=0`。
   - `DataConfig` 新增 `epoch_remask: bool = True`，并加入 `checkpoint.RESUME_IGNORED_KEYS`，确保既有断点可无缝跨版本 `--resume` 且不破坏 `config_fingerprint` 校验。
   - `_SlotTaggedDataset` 与 `ManifestBatchSource._draw` 在训练流传递当前 `self._epoch`（仅 `epoch_remask=True` 且 `masked=True` 时生效）；`ValBatchSource` 与门禁路径保持 `epoch=0`，保证验证集 512 窗标尺逐位一致、`workers=0/N` 严格语义中性。
2. **R2（支持直接指定 `.pt` Checkpoint 路径续训）**：
   - `beatmorph/cli/train.py` 的 `_open_resume_target` 支持传入 `.pt` 文件路径（如 `.../checkpoints/best.pt` 或 `step-0059689.pt`），自动解析所属实验目录并打开。
3. **R3（仅权重快照续训的线性 LR 再预热）**：
   - `best.pt` 为轻量化快照（`optimizer_state=None`），直接以高学习率接续会造成初期一/二阶矩估计偏差与梯度冲击。
   - 当 `_apply_resume` 检测到 `loaded.optimizer_state is None` 时，前 `_WEIGHTS_ONLY_REWARMUP_STEPS = 300` 步将调度学习率线性缩放 `rewarm_idx / 300`（1..299 步递增至完整调度 lr）。完整包含 `optimizer_state` 的 `step-*.pt` 断点不受影响。

---

## 3. 验证要求

- 单元测试覆盖 `mix_epoch_seed` 确定性与正轮次互异性、`_SlotTaggedDataset` 的 `epoch` 委托、开启/关闭 `epoch_remask` 下的 `config_fingerprint` 不变性、`--resume` 直传 `.pt` 文件解析及 `optimizer_state=None` 线性 LR 再预热路径。
- 在线对照：从 Epoch 7 谷底快照 `best.pt`（`step 59,689`，`val/ratio = 0.264275`）派生独立实验分支 `20261213-remask-ep7`，在同 512 窗盲评验证集下观察 Epoch 8+ 的 `val/ratio`、`val/nll_full_event` 与 `grad_norm_trunk` 是否停止钝化回升。
