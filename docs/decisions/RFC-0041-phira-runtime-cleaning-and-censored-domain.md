# RFC-0041 — 基于 Phira (prpr) 运行时权威的五层数据清洗与右删失积分域

- 状态：**已采纳** ｜ 提出日期：2026-12-10 ｜ 决定日期：2026-12-10
- 提出者：主会话（依据 `RESEARCH-2026-11-08`、全库扫描与 `prpr` 运行时语义核查）
- 影响模块：`beatmorph/core/contracts/phigros.py`、`beatmorph/data/parsers/rpejson.py`、`beatmorph/data/cleaning.py`、`beatmorph/data/audio_align_qc.py`、`beatmorph/data/dataset.py`、`beatmorph/data/tracks.py`、`beatmorph/decoder/events.py`、`beatmorph/generation/batch.py`、`beatmorph/generation/losses.py`、`scripts/fetch_phira.py`、`scripts/clean_dataset.py`

---

## 1. 背景

实证诊断揭示了导致训练梯度冲突与分布污染的四类核心数据问题：

1. **Phira 社区谱面审核分布约束**：全库 ~9,649 张谱面中 `93.5%`（9,022 张）为 `type=2`（`unstable`）或未审谱，仅 ~627 张为 `ranked/stable`。简单剔除 `unstable`/未审谱会导致训练集萎缩到不足千张，无法支撑生成模型训练；且本项目以 Phira（`prpr`）作为唯一权威运行时口径，无需兼容官方闭源客户端差异。
2. **`alpha_raw == 0` 语义误杀**：旧 `gameplay_subchart` 将线透明度 `<= 0` 一律判为不可见并剥离。核查 `prpr` 运行时源码（`line.rs:237, 365-367`、`note.rs:213-217`）：当自线 `alpha_raw >= 0` 时仅隐藏判定线贴图，**音符仍正常渲染并可判定**（"隐线真音符"，约占语料 ~19%）；仅当自线未钳位透明度 `alpha_raw < 0`（或 `note.alpha == 0`）时，该线上的音符才被隐藏不可玩。
3. **`META.offset` 未接入切片与音频失配**：旧 `ChartPairDataset._slice_audio` 只记账不使用 `offset_ms`，且 `prpr`（`scene/game.rs:1018`）确定了精确时钟关系 $t_{\text{chart}} = t_{\text{audio}} - \text{offset}_{\text{total}} \iff t_{\text{audio}} = t_{\text{chart}} + \text{META.offset}/1000 + \text{info.offset}$，导致大量曲目亚拍相位错位。
4. **混合线性能音符剥离后的积分域假负例**：当同一条真实判定线上混有 `isFake`、胶水滞空（zero-fall / glued >3s）、舞台外不可触达音符并将其从目标计数 $n_j$ 剥离时，若该处的泊松积分域 $\Omega$ 未同步屏蔽，训练损失仍在该时刻按 $n_j=0$ 惩罚正强度，直接制造「音乐重拍却强制零密度」的梯度冲突样本。

---

## 2. 提议（五层清洗管线 + 右删失积分域）

### L0：元数据分层（保留 `unstable`，仅隔离显式非玩法类）
- **保留**所有 `unstable` / `unreviewed` 常规玩法谱面，按 `ranked` 或 `stable` 标记 `tier="gold"`，其余常规谱面标记 `tier="silver"`（用于分层验证与对照审计，而非删除主体数据）。
- **仅隔离**显式非玩法类别：`division in {"troll", "visual"}`、`type == 1`（`special`），以及显式 `troll`/`观赏`/`storyboard`/`动画` 标签；所有隔离样本写入 `quarantine.jsonl` 留痕。

### L1：精确时钟对齐与 75 Hz Onset 互相关质检
- 按 `prpr` 运行时统一时钟切片：$t_{\text{audio}} = t_{\text{chart}} + \text{META.offset}/1000 + \text{info.offset}$，窗口边界处以零填充保持精确 `round((t_end - t_start) * MERT_FRAME_RATE_HZ)` 帧数（满足 G4）。
- 使用 75 Hz 频谱通量（Spectral Flux）Onset 包络与谱面可玩音符打击时刻做互相关质检：检出严重偏移（`|lag_ms| > 60 ms` 且 `z_score >= 4.0`）或前后半段漂移（`|drift_ms| > 80 ms`）的坏对并隔离。

### L2：基于 `prpr` 物理replay的可玩性分类（与解析容错）
- 解析层对非结构性异常（越界 `note.alpha`、非结构倒置关键帧）提供收敛式修复并记账 `warnings`，避免因微小编辑误差丢弃整张好谱。
- 实现 `clean_chart_for_training` 逐 note 判定：
  - **Tier A（确定不可玩，剥离）**：`isFake`、`line.attachUI != None`、`note.alpha == 0`、`visibleTime < 0.05`、命中时刻**本线**（不含 father 继承）未钳位透明度 `self_alpha_raw < 0`（**显式保留 `self_alpha_raw == 0`**）、以及 `hold_time <= 0`。
  - **Tier B（运动学表演元素，剥离）**：命中时刻世界坐标（经含 `father` 刚体变换）超出舞台触发区（`|sx| > 1.15 * 675` 或 `|sy| > 1.15 * 450`）；或利用 `RPE_SPEED_UNIT_RPE_Y_PER_SEC` 检验命中前接近位移，识别零下落/胶水悬停表演 note。

### L3：世界系轨道编码与右删失泊松积分域（`valid_domain_mask`）
- 移除无任何可玩音符且非保留线祖先的纯装饰线；保留的 `father`-only 驱动线将其整条线的 `valid_domain_mask[k, :] = False`。
- 在混合真线上被 L2 剥离的非 `isFake` 表演音符附近 $\pm 0.5$ 拍区间（且同线同格无保留真音符）置 `valid_domain_mask[k, t] = False`。
- 训练损失与验证对事件项和积分项**同步**乘以 `valid_domain_mask`，实现严谨的右删失泊松似然（Right-Censored Poisson Point Process）。
- `tracks.py` 增加 `sample_world_tracks`（含父子旋转复合），使子线输入携带真实舞台轨迹。

### L4：物量密度异常筛查与 `gold` 锚点冲突审计
- 在 `clean_dataset.py` 中隔离 0 可玩音符、`nps > 35.0` 或高定数超稀疏异常样本，并提供 `--audit-checkpoint` 离线复检工具，基于 `tier="gold"` 锚点统计逐谱 NLL 与梯度对齐异常分位数。

---

## 3. 验证判据

1. 单元测试覆盖：`self_alpha_raw == 0` 保留 vs `< 0` 剥离、胶水 note 剥离 + `valid_domain_mask` 右删失、`father` 刚体旋转、精确 `META.offset` 帧对齐（含 G4）、75 Hz onset 偏移检测（检出 `+120 ms` 人为错位）。
2. 微型真实数据端到端流水线跑通并零违规导出。

---

## 4. 验证结果（2026-12-10）

- 单元测试与派生常量红线（`tests/unit/data/` + `test_derived_constants.py` + `test_dataset_to_generation.py`）：**353 passed**（涵盖 `strict=False` 解析修复、L0 保留 `unstable` 作 `silver`、L1 +120ms/+160ms offset 对齐与 75Hz onset 检出、`self_alpha_raw == 0` 保留 vs `<0` 剥离、`valid_domain_mask` 混合线区间右删失与 `father` 刚体旋转轨迹对齐）。
- 6 张真实 MERT 75Hz CUDA 微缩全链路端到端验证：`extract_features.py --device cuda` 5/5 提取成功；`scripts/clean_dataset.py` 保留全部 `gold (2)` 与 `silver/unstable (3)` 谱面、L0 精确隔离 `troll (1)`、保留 `5` 条 `driver_only_lines`、`1` 条 `strict=False` 警告修复、`160/167` 可玩音符与 `pairs.json`（`3/1/1`）齐备，`--audit-checkpoint` 审计正常产出 `outliers_z_gt_4`。

---

## 5. 关联

- [BasePlan v3.0](../BasePlan.md)、[RFC-0029](RFC-0029-phigros-continuous-chart-generation.md)、[RFC-0031](RFC-0031-tau-axis-endpoint.md)、[RFC-0042](RFC-0042-peri-ln-adaln-zero-qknorm-axial-backbone.md)
