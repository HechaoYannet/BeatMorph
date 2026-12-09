# RFC-0044 — 结构化条件空间分布头、Hold 容差配对与合法导出护栏

- 状态：**已采纳** ｜ 提出日期：2026-12-10 ｜ 决定日期：2026-12-10
- 提出者：主会话（依据历史 `e2e` 产物审计与 `integrate.py` 严格守恒要求）
- 影响模块：`beatmorph/generation/model.py`、`beatmorph/core/contracts/legality.py`、`beatmorph/decoder/events.py`、`beatmorph/decoder/pipeline.py`、`beatmorph/decoder/postprocess/legality.py`、`beatmorph/io/formats/rpejson/writer.py`

---

## 1. 背景

对历史端到端生成谱面（`tests/e2e-val/outputs/`）与模型输出头的分析发现三类结构性退化：

1. **扁平 `1280` 维空间头导致手型/轨道分散与 Hold 配对崩溃**：旧 `factorized` 头把 $(X=128, S=2, C=5)$ 展平为单一 `Linear(D, 1280)` logits，缺乏音符横向局部空间连续性与通道条件结构，同时历史导出产物中出现 **665 个零长度 Hold vs 仅 2 个正常 Hold**，以及解码时因 `hold_end` 落在相邻 $x$ 桶而无法配对、进而遗留 `hold_time == 0.0` 非法 Hold 的现象。
2. **红线 6 漏洞（零时长 Hold）**：`legality.py` 目前仅拦截 `hold_time < 0`（`HOLD_REVERSED`），未拦截 `type == HOLD` 且 `hold_time == 0` 的零长度 Hold（格式与游玩器均不允许零长 Hold）。
3. **合成尾哨兵 `31250000` 污染导出 JSON**：`rpejson/parse` 的 `fill_gaps` 为保证长效稳态会填入 `RPE_EVENT_TAIL_BEATS = 31250000` 的合成关键帧，但 `writer.py` 将其原样写出到 `.json`，容易导致外部谱面编辑器出现极端时间轴越界或崩溃。

---

## 2. 提议

### A. 保持积分守恒的结构化空间条件头（`FieldHead`）
将扁平 `1280` 投影替换为自回归链式结构分解（在 `fp32` 下计算）：
$$\log p(s, c, x \mid h_{k,\tau}) = \log p(s \mid h) + \log p(c \mid s, h) + \log p(x \mid s, c, h)$$
其中空间分支 $x \in [0, X)$ 经过沿 $X$ 轴的分组一维空间卷积（`kernel_size=5`，捕捉音符横向局部几何包络与邻近槽位光滑性），可选叠加 $\tau$ 先验并做 softcap，最后沿各自轴取精确 `log_softmax`。
- **严格不变量**：$\sum_{s, c, x} \exp(\log p(s, c, x \mid h)) \equiv 1$，完全兼容 `beatmorph/field/integrate.py` 的双路积分恒等式（`assert_dual_path_close < 1e-6`）。

### B. 容差 Hold 配对、零时长 Hold 拦截与无哨兵导出
1. **配对容差**：`pair_holds` 新增可选 `hold_pair_x_tol_bins: int = 0`（`DecodeConfig` 默认开启 `2` 格容差），允许同一 `(line_id, side)` 上 `hold_end` 在局部合理宽度内配对到前序 `hold`；所有未配对或退化产生 `hold_time_s <= 0.0` 的 Hold 由后处理统一清理并留痕。
2. **红线 6 新增 `HOLD_ZERO_LENGTH`**：在 `contracts/legality.py` 新增 `ViolationKind.HOLD_ZERO_LENGTH` 与 `EditKind.DROP_HOLD_ZERO_LENGTH`，在 `check_events` / `fix_events` 与 `check_chart` / `fix_chart` 对 `type == HOLD` 且 `hold_time <= 0` 强制检出并留痕丢弃（`TAP`/`DRAG`/`FLICK` 的 `hold_time == 0` 保持合法）。
3. **无哨兵导出（`writer.py`）**：识别并略去 `fill_gaps` 自动追加的末尾常量保持哨兵（读回时由 `fill_gaps` 确定性无损重建），对其余 `RPE_EVENT_TAIL_BEATS`（`31250000`）关键帧钳位到有效拍界 `tail_horizon_beats = max(ceil(max_chart_beats) + 1, 1)`，兼顾导出无 `31250000` 哨兵与字节级往返幂等（`write -> parse -> write`）。

---

## 3. 验证判据

1. `test_integrate_matches_counts` 与双路积分契约在 `factorized` 新头上精度 `< 1e-6`。
2. 零时长 Hold 检出率 100% 且 `postprocess_chart` 后 0 违规导出；`write_rpejson` -> `parse_rpejson` 往返在有效时长内 `pose_at` 无损且 JSON 中 `31250000` 出现次数严格为 `0`。

---

## 4. 验证结果（2026-12-10）

- 结构化条件空间头 `log_p_side + log_p_chan + log_p_x`（含 `X` 轴 1D 空间卷积）满足概率归一化与双路积分恒等式（`test_stability_and_structured_head.py` 与 `field/integrate` 误差 `< 1e-6`）。
- 合法性与导出测试：`HOLD_ZERO_LENGTH` 100% 检出清理；`pair_holds` x 容差 `2` 格配对通过；`writer.py` 导出实测 `0` 个 `31250000` 哨兵且往返 `pose_at` 无损。
- 端到端 CUDA 生成 + 导出往返验证（`step-0000006.pt` + 装饰线复原）：`is_legal=True`、`violations=0`、`roundtrip_legal=True`。

---

## 5. 关联

- [RFC-0030](RFC-0030-decoder-export-contract-ownership.md)、[RFC-0040](RFC-0040-time-base-and-format-grid.md)、[RFC-0042](RFC-0042-peri-ln-adaln-zero-qknorm-axial-backbone.md)
