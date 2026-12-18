# 决策记录（RFC / ADR）

本目录记录 BeatMorph 的架构决策与技术选型变更。任何对 [`BasePlan.md`](../BasePlan.md) 的实质性偏离或新决策，都须在此以 RFC 形式登记。当前已生效的完整系统架构见 **[`docs/architecture/`](../architecture/README.md)**。

## 何时写 RFC

- 偏离奠基文档已确定的技术选型（如换掉 MERT、改动生成/损失范式等）。
- 引入新的跨模块契约或破坏性边界变更。
- 解决某个 plan「9. 开放问题」中悬而未决的项。

## RFC 编号约定

- 格式 `RFC-XXXX`，四位编号，**全局递增、唯一、不回收**。
- 文件名 `RFC-XXXX-<短标题>.md`。
- 状态：`提案` → `讨论中` → `采纳` / `驳回` / `废弃`。
- 新增 RFC 前先查下表确认下一个可用编号，禁止复用既有编号。

## RFC 模板

```markdown
# RFC-XXXX — <标题>

- 状态：提案 ｜ 提出日期：YYYY-MM-DD ｜ 决定日期：YYYY-MM-DD
- 提出者：<name>
- 影响模块：<plan 编号 / 代码路径>

## 背景
（为何需要这个决策，触发来源）

## 提议
（具体方案）

## 备选方案
（考虑过的其它选择及放弃理由）

## 后果
（采纳后的影响、对既有 plan 的修订）

## 关联
（奠基文档章节、相关 RFC）
```

## RFC 总表

> **说明**：`RFC-0001` – `RFC-0028` 属于 v2.x（osu!mania 4K）阶段，其中 `RFC-0006` – `RFC-0023` 与 `0002/0004` 为早期提案占位（未单独成文），在 **RFC-0029（Phigros 范式修宪）** 采纳后随之失效；`RFC-0001`（秒时间单位）、`RFC-0003`（LoRA）、`RFC-0005`（变速 BPM 时间点）、`RFC-0026`（小节相位对齐）的核心思想沿用至当前 Phigros 体系。

| RFC | 主题 | 来源 plan | 状态 |
|---|---|---|---|
| RFC-0001 | Note 时间单位（秒 vs 毫秒） | 00 | [采纳](RFC-0001-note-time-unit.md)（秒，思想沿用） |
| RFC-0002 | 长音频 MERT 滑窗策略 | 01 | 历史提案占位（已由 `mert.py` 5s/1s 滑窗落地） |
| RFC-0003 | Adapter 选型 LoRA vs MLP | 01 | [采纳](RFC-0003-adapter-lora-vs-mlp.md)（LoRA） |
| RFC-0004 | Tokenizer 起步数据量 50K vs 100 万 | 02 | 失效（v2.x，被 RFC-0029 取代） |
| RFC-0005 | 变速曲 `bpm` 字段扩展为时间点 | 00/02/03 | [采纳](RFC-0005-bpm-timepoints.md)（思想沿用为 `BPMList`） |
| RFC-0006–0023 | v2.x 4K VSRG / Planner / RAG / DPO / `.osu` 开放提案占位 | 03–09（旧） | 失效（v2.x，被 RFC-0029 取代） |
| RFC-0024 | sayobot 数据源与质量过滤激活 | 08（旧） | [已归档](RFC-0024-sayobot-data-source.md)（v2.x，主线改为 Phira） |
| RFC-0025 | 多 K mania 数据标记与 4K 过滤 | 00/07/08（旧） | [已归档](RFC-0025-multikey-data-r6.md)（v2.x，被 RFC-0029 取代） |
| RFC-0026 | 小节边界相位对齐 | 02/03/08（旧） | [采纳](RFC-0026-bar-boundary-phase-alignment.md)（思想沿用） |
| RFC-0027 | VQ-VAE encoder 改 set-transformer | 02（旧） | [废弃](RFC-0027-set-encoder-vqvae.md)（被 RFC-0028 / 0029 取代） |
| RFC-0028 | 修宪议案：VQ-VAE → BPE/event tokenizer | 02/04/07（旧） | [已归档](RFC-0028-bpe-event-tokenizer-constitutional-amendment.md)（v2.x，被 RFC-0029 取代） |
| RFC-0029 | **修宪议案：目标转向 Phigros + 判定线局部系多线标记点过程 + 掩码补全** | 全量 | [**采纳**](RFC-0029-phigros-continuous-chart-generation.md)（2026-08-05，当前范式奠基） |
| RFC-0030 | 解码/导出契约归属（`legality.py`）与 plan 05 六项口径 | 00/05/06/08 | [**采纳**](RFC-0030-decoder-export-contract-ownership.md)（2026-09-27；已落地） |
| RFC-0031 | $\tau$ 轴终点口径裁定 `min(谱面口径, 音频时长)` | 00/02/03/04/07 | [**采纳**](RFC-0031-tau-axis-endpoint.md)（2026-09-27；已落地） |
| RFC-0032 | 局部层事件轨条件注入改为本线轨（显存 $O(K^2)\to O(K)$） | 04/07 | [**采纳**](RFC-0032-local-layer-own-line-tracks.md)（2026-09-27；已落地） |
| RFC-0033 | 采样器覆盖率缺陷修复与 Epoch 定义 | 02/07 | [**采纳**](RFC-0033-sampler-coverage-and-epoch.md)（2026-09-27；已落地） |
| RFC-0034 | 数据供给管线重构：计划 / 物化 / 搬运三层分离 | 02/07 | [**采纳**](RFC-0034-data-supply-throughput.md)（2026-09-27；已落地） |
| RFC-0035 | 谱面侧整谱重复计算消除（旁车缓存方案） | 02/07 | [**废弃**](RFC-0035-chart-side-redundancy.md)（被窗口预切缓存 v1/v2/v3 取代：RFC-0046 / RFC-0049） |
| RFC-0036 | 真实门禁 G2 判据效力与门禁批抽取口径 | 07 | [**废弃**](RFC-0036-gate-batch-caliber-and-g2-power.md)（被 RFC-0037 取代；诊断保留为证据） |
| RFC-0037 | 删除门禁 G2（保留 G1/G3/G4 + held-out 置换红线）与按事件归一损失 | 04/07 | [**采纳**](RFC-0037-remove-g2-and-per-event-loss.md)（2026-09-28；G1/G3/G4 与红线沿用，损失归一化后续升级为 RFC-0043 `measure`） |
| RFC-0038 | 首跑全量零进展预算收敛提案 | 07/06/04 | [**废弃**](RFC-0038-training-saturation-and-budget.md)（被 RFC-0039 根因定位与 512 窗验证升级取代） |
| RFC-0039 | 训练配置转正（`head_skip=false` + `audio_align=true`）+ 512 窗分层验证 + 周期性 E2E 审阅件 | 04/07/05 | [**采纳**](RFC-0039-training-baseline-val-and-e2e-artifacts.md)（2026-09-29；已落地） |
| RFC-0040 | 生成侧时间基准唯一化（`local_bpm_points` + `1/48` 拍格式吸附先于合法性校验） | 03/02/05/07 | [**采纳**](RFC-0040-time-base-and-format-grid.md)（2026-10-06；已落地） |
| RFC-0041 | 基于 Phira (`prpr`) 运行时权威的五层数据清洗与右删失积分域 | 00/02/03/04/05 | [**采纳**](RFC-0041-phira-runtime-cleaning-and-censored-domain.md)（2026-12-10；已落地） |
| RFC-0042 | Peri-LN + AdaLN-Zero + QK-Norm + 1D-RoPE 轴向主干与物理轨道重构 | 03/04/07 | [**采纳**](RFC-0042-peri-ln-adaln-zero-qknorm-axial-backbone.md)（2026-12-10；已落地） |
| RFC-0043 | 条件测度无偏 Poisson NLL 损失（`loss_reduction="measure"`）与连续余弦遮盖 | 04/07 | [**采纳**](RFC-0043-unbiased-measure-loss-and-continuous-masking.md)（2026-12-10；已落地） |
| RFC-0044 | 结构化条件空间分布头、Hold 容差配对、`HOLD_ZERO_LENGTH` 红线与去哨兵写出 | 00/04/05 | [**采纳**](RFC-0044-structured-spatial-and-hold-duration-heads.md)（2026-12-10；已落地） |
| RFC-0045 | 跨窗梯度累积与无偏裁剪 | 07 | [**采纳**](RFC-0045-cross-window-grad-accum-and-unbiased-clipping.md)（2026-12-10；已落地） |
| RFC-0046 | 无压缩二进制/稀疏窗口缓存 v2 与毫秒级动态遮盖 | 02/04/07 | [**采纳**](RFC-0046-window-cache-v2-and-sparse-dynamic-masking.md)（2026-12-10；已落地） |
| RFC-0047 | Token 级计数态回填与揭示期输出提交 | 04/07 | [**采纳**](RFC-0047-token-level-count-fill-and-reveal-commit.md)（2026-12-10；已落地） |
| RFC-0048 | 舞台中心化透明叠线宿主重绑、$\Omega_{\text{occ}}$ 1:1 测度对齐、跨线竞争路由头与 Epoch 平稳发牌 | 02/04/05/06/07 | [**采纳**](RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md)（2026-12-11；已落地） |
| RFC-0049 | 便携瘦身窗口缓存 v3（`uint8_chan` 时序保真量化 / 独立指纹）与 AMD 切片长训方案 | 02/07 | [**采纳**](RFC-0049-portable-compact-window-cache-v3-and-amd-training.md)（2026-12-11；已落地） |
| RFC-0050 | 物理可玩硬核排斥亚泊松解码、耦合 Hold 解析、MCAR 双分支遮盖与舞台时间片分层采样 | 00/02/04/05/07 | [**采纳**](RFC-0050-physical-repulsive-subpoisson-and-coupled-hold-decoder.md)（2026-12-11；已落地） |
| RFC-0051 | 空间感知多分类通道头、可控键型风格条件（Leave-One-Window-Out）与生产批训练标定 | 02/04/06/07 | [**采纳**](RFC-0051-spatially-aware-channel-head-and-controllable-style-conditioning.md)（2026-12-11；已落地） |
| RFC-0052 | ROCm 热路径解锁与 Token 折叠稀疏泊松训练通路 | 02/04/07 | [**采纳**](RFC-0052-rocm-hotpath-and-token-collapsed-sparse-poisson-training.md)（2026-12-12；已落地） |
| RFC-0053 | 按 Epoch 混入动态重遮盖种子与分叉断点 lr 再预热 | 02/07 | [**采纳**](RFC-0053-epoch-indexed-dynamic-remasking-and-fork-warmup.md)（2026-12-13；已落地） |
| RFC-0054 | `5.8K-v2` 增量精选筛法、`CLEANING_VERSION=3` 双卷挂载、去锐化正则与 ROCm Triton 稀疏热路径 | 02/04/07 | [**采纳**](RFC-0054-incremental-5800-sieve-warmstart-and-triton-hotpath.md)（2026-12-15；**已落地**） |
| RFC-0055 | 多尺度非对称连续 Audio-ALiBi、遮盖态条件 `occ_cond`、顶层多押瞬态直连与 `val/blind_ratio` | 02/04/06/07 | [**采纳**](RFC-0055-audio-rope-and-blind-alignment.md)（2026-12-17；已落地） |
| RFC-0056 | 反音频瞬态记忆化正则、高遮盖自适应空间校准、fp32 GPU EMA 与 `best_blind.pt` 双优快照（C5） | 04/07 | [**采纳**](RFC-0056-anti-memorization-and-adaptive-calibration.md)（2026-12-17；已落地） |
| RFC-0057 | 训推一致性根治架构：Tier 0 无孤儿物理推理闭环（含 Copula 多押）+ Tier 1 展开/DF 前缀训练 + v2 非对称 L2-SP + v3 精确 $\mathbb{Z}_2$ 镜像与盲态尖峰保真校准（`C6-v3`） | 04/05/07 | [**采纳**](RFC-0057-train-inference-consistency.md)（2026-12-17–18；**v1–v3 已全量落地，`C6-v3` 盲态 `0.44745` 完成归档**） |

> 下一个可用编号：**RFC-0058**。
