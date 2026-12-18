# 术语表

> BeatMorph（Phigros 范式）术语速查。**每条一句话定义**，附权威出处；当前架构详解见 [`docs/architecture/`](architecture/README.md)，范式奠基见 [`docs/BasePlan.md`](BasePlan.md)。
> 事实分级沿用 [`docs/knowledges/`](knowledges/) 约定：**A** = 参考实现源码 / 官方文档，**B** = 社区 wiki，**C** = 二手。

---

## 1. 格式与几何（RPEJSON / 坐标系）

| 术语 | 定义（一句） | 权威出处 |
|---|---|---|
| **above** | RPEJSON note 的侧别字段：`above == 1` 表示正面下落、其余值表示背面下落——实现必须写 `above == 1 ? FRONT : BACK`，不得当布尔解析。 | [phigros-format.md](knowledges/phigros-format.md) §5.1；RFC-0029 §8.1 |
| **beat 三元组** | RPEJSON 时间表示 `int[3]`，语义为 `beat = [0] + [1]/[2]`，由根级 `BPMList` 分段积分换算为秒（**A** 级 prpr `Triple(i32,u32,u32)`）。 | [phigros-format.md](knowledges/phigros-format.md) §5.1；[units](knowledges/phigros-units-and-geometry.md) §6.5 |
| **eventLayers（事件轨）** | 判定线的 4 层普通事件（`moveX/moveY/rotate/alpha/speed` 跨层求和并补洞）+ 第 5 层 `extended`（`scaleX/scaleY/color/text/gif/incline`）。 | [phigros-format.md](knowledges/phigros-format.md) §4.2 |
| **isFake** | RPEJSON note 字段：`1` 表示假音符（无判定、不计分、不计物量），其余值为真音符。 | [phigros-format.md](knowledges/phigros-format.md) §5.4 |
| **judgeLineList** | RPEJSON 根级判定线数组：单谱固定 `K`，跨谱可变（支持 `father` 刚体嵌套）。 | BasePlan §3.2.3；[survey](knowledges/phira-dataset-survey.md) §7.1 |
| **note type** | RPEJSON 编号：`1=Tap / 2=Hold / 3=Flick / 4=Drag`（**A** 级源码确证）；注意与官谱 JSON 编号含义不同，严禁混用。 | [phigros-format.md](knowledges/phigros-format.md) §5.2 |
| **`.pez`** | Phira 根平铺 ZIP 谱面包（含 `info.yml`、`chart.json`、音频与曲绘），由 `beatmorph/data/phira/export.py` 在通过红线 6 门禁后导出。 | [architecture/02](architecture/02-note-generation-model.md) §3.4 |
| **positionX** | note 沿判定线局部 X 轴落点（RPE 舞台单位，可见范围 `[−675, 675]`），与 `lineLength` 无关；处理中**永不钳位**。 | [units](knowledges/phigros-units-and-geometry.md) §3；CLAUDE.md 红线 3 |
| **RPEJSON** | Re:PhiEdit 标准谱面格式，Phira 原生支持（按内容嗅探而非后缀），主路径唯一权威格式。 | [phigros-format.md](knowledges/phigros-format.md) §2/§3 |
| **RPE 舞台尺寸** | `RPE_STAGE_WIDTH = 1350`、`RPE_STAGE_HEIGHT = 900`；空间网格 `N = 128`，派生桶宽 `dx = 1350 / 128 = 10.546875`。 | [units](knowledges/phigros-units-and-geometry.md) §2.2；`core/contracts/phigros.py` |
| **side** | 音符相对判定线的下落侧（`FRONT = +1` / `BACK = -1`），为独立于 `positionX` 的自由度。 | [units](knowledges/phigros-units-and-geometry.md) §2.1 |
| **$\tau$（拍相对时间坐标）** | beat-aligned 时间坐标，基本格 `1/48` 拍；秒 ↔ $\tau$ 换算与 Jacobian $J(\tau)=60/\mathrm{BPM}(\tau)$ 仅在 `beatmorph/field/grid.py` 实现。 | [architecture/01](architecture/01-contracts-and-data.md) §3；CLAUDE.md 红线 7 |
| **局部系 / 舞台系 / 世界系** | 音符在**局部系**建模与存储；判定线经 `move/rotate` 与 `father` 刚体变换映射至 **1350×900 RPE 舞台系**与 Phira 世界系。 | [units](knowledges/phigros-units-and-geometry.md) §2/§5 |

---

## 2. 音符生成建模与训练术语

| 术语 | 定义（一句） | 权威出处 |
|---|---|---|
| **Audio-ALiBi** | 多尺度非对称连续秒级跨音频注意力偏置 $b_h(t_q, t_k) = -\gamma_h^+\max(0, t_k-t_q) - \gamma_h^-\max(0, t_q-t_k)$，覆盖 `[50ms, 150ms, 400ms, global]` 视野并由 Triton 零 4D mask 融合实现。 | [RFC-0055](decisions/RFC-0055-audio-rope-and-blind-alignment.md)；[architecture/02](architecture/02-note-generation-model.md) §1.2 |
| **ChartField（强度场 $\lambda$）** | 多线标记点过程强度场 $\lambda_k(\tau, x, s, c) \ge 0$，张量形状 `(batch, k, t, x, s, c)`，其中 `S=2`、`C=5`（`tap, drag, hold, hold_end, flick`）。 | `core/contracts/field.py`；RFC-0029 §3.1 |
| **Chord Copula** | 推理期结合多押辅助头 `chord_logits` 与舞台总期望，将高概率多押时间片的并发度向条件多押期望融合的离散解码机制。 | [RFC-0057](decisions/RFC-0057-train-inference-consistency.md) Tier 0；`decoder/thinning.py` |
| **CLEANING_VERSION=3** | 基于 `prpr` 运行时语义的五层数据清洗版本：含透明叠线宿主重绑，且仅对 `note_alpha_zero` / `visible_time_short` 做局部右删失，确定性舞台外/隐身死区保留为真零以显式训练静默。 | [RFC-0041](decisions/RFC-0041-phira-runtime-cleaning-and-censored-domain.md)；[RFC-0048](decisions/RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md)；[RFC-0054](decisions/RFC-0054-incremental-5800-sieve-warmstart-and-triton-hotpath.md) |
| **DF 前缀 / 2 步自生成展开** | RFC-0057 Tier 1 训推一致性路由：训练微批按比例混入 Diffusion-Forcing 噪声因果前缀与无孤儿 2 步自生成展开，消除暴露偏差。 | [RFC-0057](decisions/RFC-0057-train-inference-consistency.md)；`generation/rollout_train.py` |
| **`holdsafe_counts`** | 迭代并行采样回填策略：每步只采样 4 类起手音符，将抽中 `HOLD` 的未来终点写入延迟队列至对应时间片揭示时落盘，根治孤儿 `HOLD_END`。 | [RFC-0057](decisions/RFC-0057-train-inference-consistency.md) Tier 0；`generation/sampling.py` |
| **`loss_reduction="measure"`** | 条件测度无偏泊松损失归一化：分母 $D_{\text{cond}}$ 仅由难度与有效时长条件构造，消除按事件归一的收缩偏差与空窗梯度尖峰。 | [RFC-0043](decisions/RFC-0043-unbiased-measure-loss-and-continuous-masking.md)；[RFC-0048](decisions/RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md) R3 |
| **MERT-v1-330M** | 冻结音乐自监督音频编码器（24 kHz，第 12 层 1024-d，派生帧率 `24000 / 320 = 75.0 Hz`）。 | [architecture/01](architecture/01-contracts-and-data.md) §2 |
| **stage-centric routing（舞台守恒路由）** | 输出头先预测整舞台时间片总速率 $\Delta\Lambda_{\text{stage}}(\tau)$，再经活跃线 softmax 路由 $p(k\mid\tau)$ 分配至各线，天然表达跨线竞争。 | [RFC-0048](decisions/RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md) R6；`generation/model.py` |
| **sub-Poisson 硬核排斥解码** | 采用最小方差亚泊松无偏计数 $\lfloor\mu\rfloor+\mathrm{Bern}(\mathrm{frac}(\mu))$、贴图宽度 `177.86 px` 硬核 1D-NMS（豁免同位 `TAP↔DRAG/FLICK`）与纤维耦合 `HOLD_END` 解析的物理可玩解码器。 | [RFC-0050](decisions/RFC-0050-physical-repulsive-subpoisson-and-coupled-hold-decoder.md)；`decoder/thinning.py` |
| **`valid_domain_mask`** | `(K, T)` 布尔合法积分域掩码，训练期右删失歧义区、推理期按整曲向量化计算以阻断死线/隐线幻觉。 | [RFC-0041](decisions/RFC-0041-phira-runtime-cleaning-and-censored-domain.md)；[RFC-0057](decisions/RFC-0057-train-inference-consistency.md) |
| **Window Cache v3（`uint8_chan`）** | 离线预切只读 `mmap` 分片缓存（CSR 计数 + 世界轨 + 位压缩合法域 + 按通道仿射 `uint8` 音频），支持 `volumes.json` 双卷挂载（`5.8K-v2` 合计 536,295 活跃训练窗）。 | [RFC-0049](decisions/RFC-0049-portable-compact-window-cache-v3-and-amd-training.md)；[RFC-0054](decisions/RFC-0054-incremental-5800-sieve-warmstart-and-triton-hotpath.md) |
| **$\mathbb{Z}_2$ 水平镜像** | Phigros 精确左右镜像对称增强，针对 `floor` 装箱八分轨边界（含中心桶 64）使用精确分段查表 `build_exact_z2_x_lut`。 | [RFC-0057](decisions/RFC-0057-train-inference-consistency.md) v3；`generation/rollout_train.py` |
| **非齐次泊松 NLL** | 训练目标 $\sum \Delta\Lambda - \sum \log\hat\lambda(e)$，在稀疏事件下防止全零塌陷并自然控制事件总数。 | RFC-0029 §3.2；[architecture/02](architecture/02-note-generation-model.md) §2.1 |

---

## 3. 判定线路径与表演术语（`beatmorph-liner`）

| 术语 | 定义（一句） | 权威出处 |
|---|---|---|
| **CameraRig + WorkLine_1..3** | Route B 舞台骨骼：`Line 0` 为不可见 4-DOF 摄像机父线，`Lines 1..3` 为继承其变换的三条常驻工作判定线（单线主导 90–95% + 4 类零射线穿越双线构型）。 | [architecture/03](architecture/03-liner-choreography.md) §2.1 |
| **ChoreoScene IR** | Route B v3 冻结双轨表演中间表示，物理隔离经典轨（`VisualChannel.CLASSIC`，纯 `line.png`、`<=14` 线）与扩展轨（`VisualChannel.EXTENDED`，`scaleX/scaleY/color`、`<=6` 线），关闭扩展轨时逐位无损回退。 | `beatmorph-liner/src/beatmorph_liner/route_b/scene_ir.py` |
| **FSM 视觉编排 Agent** | 零框架依赖的 7 状态有限状态机编排 Agent（`agent/fsm_agent.py`），通过 7 个监禁原语工具、45s 隔离编译与无头 PNG 视觉预览直接编写 `StageCanvas` Python 表演脚本。 | [architecture/03](architecture/03-liner-choreography.md) §4；[CHOREO_AGENT.md](../beatmorph-liner/docs/CHOREO_AGENT.md) |
| **LinerEval v3.3 / ST-JEField** | 编译器无关的 20 Hz 世界空间物理场与双盲评测体系：零加分乘法门控 × 四正交支柱（`s_sync / s_kinematics / s_stage / s_manifold`）× 短板惩罚 + 非惩罚性扩展工艺加分 `[0, +3.0]`。 | [architecture/04](architecture/04-evaluation-and-preview.md) §2；[EVALUATION_STANDARD.md](../beatmorph-liner/docs/EVALUATION_STANDARD.md) |
| **Q8_0 GGUF LoRA / RLVR** | 面向 8 GB 消费级显卡的本地低显存微调管线（`finetune/`）：直载 `Q8_0` 冻结底座 + `rslora/dora` 适配器、分块 128k 词表 DFT 与无 Critic GSPO/GiGPO RLVR（严格双盲奖励防火墙），直接导出 `.gguf` LoRA。 | [architecture/03](architecture/03-liner-choreography.md) §5 |
| **Route B v3** | 当前判定线路径与表演生产架构：物理秒级（4 Hz / 20 Hz，`RPEVersion=140`）、音乐稀疏注意力 `RouteBChoreographer`、双轨 `ChoreoScene IR`、AST 沙盒、人类母题 RAG、Omni 导演与 CPU 秒级 NL 局部重编。 | [architecture/03](architecture/03-liner-choreography.md) §2–§3 |

---

## 4. 评测、门禁与工程流程

| 术语 | 定义（一句） | 权威出处 |
|---|---|---|
| **G1 / G3 / G4 门禁** | 三道健全性门禁（`beatmorph/infra/sanity.py`）：**G1** 单 batch 过拟合、**G3** 常数基线、**G4** 派生帧率契约断言（原 G2 已随 RFC-0037 废弃删除，改由 held-out `val/nll_shuffled_delta` 承担）。 | BasePlan §9；[RFC-0037](decisions/RFC-0037-remove-g2-and-per-event-loss.md) |
| **plan** | 各模块实施计划（`00`–`08`），见 [`docs/plans/`](plans/README.md)。 | [docs/plans/](plans/README.md) |
| **RFC** | 架构决策与偏离 BasePlan 的记录，见 [`docs/decisions/`](decisions/README.md)（现已编至 `RFC-0057`）。 | [docs/decisions/](decisions/README.md) |
| **`val/ratio` & `val/blind_ratio`** | 固定 512 窗分层验证集上模型 NLL 与同测度常数场之比；前者选 `best.pt`，后者衡量 100% 盲态生成并选 `best_blind.pt`。 | [architecture/04](architecture/04-evaluation-and-preview.md) §1.1 |
| **事件级 F1** | 离线原始秒域主判据：贪心一对一匹配、未匹配生成事件留在分母、`±20ms` 与 `±50ms` 双容差及 Macro / Micro 双报。 | [architecture/04](architecture/04-evaluation-and-preview.md) §1.2 |
| **数据合规（已裁定）** | 2026-08-05 裁定：训练可启动，硬约束为**最终不发布模型权重**、数据可本地落盘但不得入库、脚本留存来源用途。 | CLAUDE.md 红线 5 |
| **红线** | CLAUDE.md §3 的 7 条不可违背工程与合规约束。 | [CLAUDE.md](../CLAUDE.md) §3 |

---

## 5. 已退役 / 历史术语（仅作旧文档查证）

| 术语 | 状态说明 |
|---|---|
| **G2 打乱标签门禁（已删除）** | 已随 [RFC-0037](decisions/RFC-0037-remove-g2-and-per-event-loss.md) 删除，由在线 `val/nll_shuffled_delta` 替代。 |
| **VQ-VAE / BPE-event tokenizer / DensityPlanner / osu!mania 4K（v2.x 已退役）** | 旧 4K 范式资产归档在 `archive/osu-mania` 分支，不在主路径维护。 |
| **25 Hz 帧率假设（已修复事故）** | v2.x 硬编码误值（真值 75 Hz），根因见 [POSTMORTEM-2026-08-05](POSTMORTEM-2026-08-05-frame-rate-misalignment.md)。 |
| **PEC / `.osu` / `.sm` / `.ma2`（非主路径）** | 已淘汰或归档格式，主路径唯一权威格式为 **RPEJSON**。 |
