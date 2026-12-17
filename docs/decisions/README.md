# 决策记录（RFC / ADR）

本目录记录 BeatMorph 的架构决策与技术选型变更。任何对
[`BasePlan.md`](../BasePlan.md) 的实质性偏离或新决策，都须在此以 RFC 形式登记。

## 何时写 RFC

- 偏离奠基文档已确定的技术选型（如换掉 MERT、改用对比学习等）。
- 引入新的跨模块约定（如数据契约的破坏性变更）。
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

下表为当前已分配编号（均来自各 plan「9. 开放问题」/偏离声明，状态为提案占位）。
正式立案时为本目录新增 `RFC-XXXX-*.md` 文件并更新本表状态。

| RFC | 主题 | 来源 plan | 状态 |
|-----|------|-----------|------|
| RFC-0001 | Note 时间单位（秒 vs 毫秒） | 00 | [采纳](RFC-0001-note-time-unit.md)（秒） |
| RFC-0002 | 长音频 MERT 滑窗策略 | 01 | 提案 |
| RFC-0003 | Adapter 选型 LoRA vs MLP | 01 | [采纳](RFC-0003-adapter-lora-vs-mlp.md)（LoRA） |
| RFC-0004 | Tokenizer 起步数据量 50K vs 100万 | 02（08 依赖） | 提案 |
| RFC-0005 | 变速曲 `bpm` 字段扩展为时间点 | 00/02/03（08 依赖） | [采纳](RFC-0005-bpm-timepoints.md) |
| RFC-0006 | `sections_type` 是否作分类目标 | 03 | 提案 |
| RFC-0007 | AR 隐层 dim=768 | 04 | **搁置**（RFC-0029 后 AR 退出主线，仅存为消融臂 B4；且 dim 应为 1024 而非 768） |
| RFC-0008 | 超长曲滑窗段落衔接 | 04 | 提案 |
| RFC-0009 | Flow Matching 蒸馏对齐目标 | 04 | 提案 |
| RFC-0010 | RAG 注入默认 Prefix vs Cross-Attention KV | 05 | 提案（暂定 Prefix） |
| RFC-0011 | 密度曲线检索维度 `density_dim=64` 与归一化 | 05 | 提案 |
| RFC-0012 | 流派/谱师元数据缺失兜底过滤 | 05 | 提案 |
| RFC-0013 | DPO 完整目标（含参考项）vs reference-free | 06 | 提案（暂定完整目标） |
| RFC-0014 | DPO β 默认值 0.1 | 06 | 提案 |
| RFC-0015 | DPO 用 LoRA 微调、ref=基座本身 | 06 | 提案 |
| RFC-0016 | 高分段评分稀少时分层采样 + PlayCount 权重 | 06 | 提案 |
| RFC-0017 | 4K 左右手 lane 分配（左{0,1}/右{2,3}） | 07 | 提案 |
| RFC-0018 | `apply` 越界 Note 钳位 vs 删除取舍 | 07 | 提案 |
| RFC-0019 | `.ma2`(maimai) 导出预留时机（Phase2 壳 vs Phase4） | 07 | 提案 |
| RFC-0020 | 解析产出统一到 `Chart` IR（vs NoteEvent[]） | 08 | 提案（暂定 Chart） |
| RFC-0021 | `section_bars` 默认 4 是否随曲风/拍号动态 | 08 | 提案（暂定 4） |
| RFC-0022 | 日志 JSON 化强制范围 | 09 | 提案 |
| RFC-0023 | 检查点本地 vs 云（OSS/S3）存储 | 09 | 提案 |
| RFC-0024 | sayobot 数据源与 §4.3 质量过滤激活 | 08 | [采纳](RFC-0024-sayobot-data-source.md) |
| RFC-0025 | R-6 细化：多 K mania 数据诚实标记 + 训练层 4K 过滤 | 00/07/08 | [采纳](RFC-0025-multikey-data-r6.md) |
| RFC-0026 | 小节边界相位对齐（修复栅格化系统性错位） | 02/03/08 | [采纳](RFC-0026-bar-boundary-phase-alignment.md) |
| RFC-0027 | VQ-VAE encoder：栅格 1D-CNN → note 集合 set-transformer（评估） | 02 | 搁置（RFC-0028 采纳后作废，VQ 范式退出） |
| RFC-0028 | 修宪议案：tokenizer 范式 VQ-VAE 小节粒度 → BPE/event（范式级首选） | 02/04/07（BasePlan §3.2） | [采纳](RFC-0028-bpe-event-tokenizer-constitutional-amendment.md)（BPE/event tokenizer，2026-08-04） |
| RFC-0029 | 修宪议案：目标转向 Phigros + 生成范式改为「判定线局部系**多线**标记点过程 + 掩码补全」 | 全量（BasePlan §1/§2/§3/§4/§7） | [采纳](RFC-0029-phigros-continuous-chart-generation.md)（2026-08-05；Q1/Q2/Q4/Q6/Q7/Q8 已批复） |
| RFC-0030 | 解码/导出契约归属（`legality.py`）与 plan 05 的六项实现口径（分母策略 / 无 scipy / τ 边缘强度的 J 因子 / Hold 配对 / M5.3 口径细化 / D1 两个细节） | 00/05/06/08 | [**采纳**](RFC-0030-decoder-export-contract-ownership.md)（2026-09-27；实现已落地） |
| RFC-0032 | 局部层的事件轨条件注入改为「本线轨」（实测：旧写法让每条线 attend 全部 K 条线的轨，显存 ∝K²、K 上限仅 ≈31；改为本线后 ∝K，K=128 亦可训） | 04/07 | [**采纳**](RFC-0032-local-layer-own-line-tracks.md)（2026-09-27；实现已落地） |
| RFC-0031 | τ 轴终点口径（`T` 取自 `chartTime` / 最后一事件 / 音频时长）：实测 `chartTime` 在 52% 语料上虚高（中位 52.8×），裁定 **`min(谱面口径, 音频时长)`** | 00/02/03/04/07 | [**采纳**](RFC-0031-tau-axis-endpoint.md)（2026-09-27；实现已落地） |
| RFC-0033 | 采样器覆盖率缺陷（**1000 步后饱和在 993 个窗口 / 674 张谱面**，根因是全局共享游标遇长度 1 的桶被清零）与 epoch 定义（每桶独立游标 + 桶内种子化洗牌 + 按剩余窗口加权选桶；新增覆盖率标量） | 02/07 | [**采纳**](RFC-0033-sampler-coverage-and-epoch.md)（2026-09-27；实现已落地） |
| RFC-0034 | **数据供给管线重构：计划 / 物化 / 搬运三层分离**（实测 GPU 中位利用率 **5%**、功耗仅到上限 **18.6%**，取批在训练主线程同步 ⇒ 与 GPU 零重叠；根因是采样器把「决定取什么」与「构造样本」焊在同一个有状态对象里）。v2 取代 v1 的 A/B 补丁式方案；**含「不重跑门禁、不重建索引」的论证** | 02/07 | [**采纳**](RFC-0034-data-supply-throughput.md)（2026-09-27 裁定 S1–S4；**已落地**：真实 train split 上谱面覆盖率 20k 步 91.3% → **13.2k 步 100%**；S5 巡检待做） |

> ⚠️ **RFC-0029 采纳后**：RFC-0006~0023 中与「4K VSRG / VQ-VAE / BPE-event tokenizer / planner 密度规划 / osu! 数据源」相关的开放项**随之失效**，待按 Phigros 范式重写；RFC-0001（Note 时间单位=秒）、0005（变速 bpm 时间点）、0026（小节相位对齐）的**思想仍适用**，但载体契约需重设。

| RFC-0035 | **谱面侧「整谱工作按窗口重复」的消除**（实测：一张谱平均 96 个窗口，每个窗口都重解析整张谱面 + 重解压整段特征 ⇒ 单窗口 0.85 s；**逐条算术否决**「调大缓存」「调大 `chunk`」「改顺序」三条路，提出把索引期已付出的解析落成可 mmap 的紧凑旁车）。**待裁定**，第一步是先做函数级拆分测量 | 02/07 | [**待裁定**](RFC-0035-chart-side-redundancy.md) |

| RFC-0036 | **真实门禁 G2 的判据效力与门禁批的抽取口径**（实测：门禁批＝计划头部＝一张谱的开场（63 事件 / **1 条判定线**）⇒ G2 FAIL；**逐批通过率仅 1/6**，且事件数 **248** 的那批仍 FAIL ⇒ **没有任何阈值能把通过批挑出来**。逐文件核对排除模型 / 损失 / 遮盖 / 判据 / bf16 / 配置，唯一改到门禁输入的是 RFC-0034 的取批计划层。提三个选项：修夹具（计划无关的确定性抽取）/ 改判据（多批通过率）/ 两者，**明确拒绝调阈值追绿**。**本轮新增实测**：bf16 下门禁对照臂重复运行噪声 **2.8×**（判据余量仅 5%）⇒ 所有 G1-G4 读数含 PASS 都不可解释，**P0＝对照臂改跑 fp32**（不改判据，且必要不充分：fp32 下 G2 仍 FAIL）。§2.8 增补：决策者质疑 G2 有效性本身，复核**成立**；§2.6 的 P2 经复核**撤回**（生产判据自 `013f347` 起已是符号安全式，缺陷只在探针简式）） | 07 | [**废弃**（被 RFC-0037 取代；§1–§2 诊断记录保留为证据，P0/P1 由 0037 吸收）](RFC-0036-gate-batch-caliber-and-g2-power.md) |

| RFC-0037 | **删除门禁 G2 + 训练损失按事件归一化（per-event）与附带指标**（决策者裁定：「BasePlan 中对 G2 的设计是一个错误，直接贯彻」；损失不对 mask/事件平均「从自然理解上就不对路」）。R1 删 G2 全链路并**修宪**（BasePlan §9 / CLAUDE 红线 7 / AGENTS §4 → G1/G3/G4 三道 + val held-out 置换对照判读红线：`val/ratio >= 1` 或 `val/nll_shuffled_delta <= 0` ⇒ 扩规模结论作废）；R2 训练损失**整式**除以 `max(E_total,1)`（argmin 逐位不变，§2.2 记录「只除事件项」陷阱）；R3 新增 `loss_sum_raw` / `loss_nonempty_per_event` / `clip_active`；R4 门禁臂固定 fp32（吸收 0036-P0）；R5 val 置换改**线内**（吸收 0036-P1，`shuffle_counts_within_line` 五契约进 CI） | 04/07 | [**已裁定（采纳）**](RFC-0037-remove-g2-and-per-event-loss.md) |

| RFC-0038 | **全量大训练首跑「零进展」的处置**（实测：20000 步 exit 0、无卡死，但**非空窗 per-event 训练损失按 2000 步分块中位 9.52→10.24 无趋势**，`val/ratio` 最优停在 **step 2000**，后 18000 步无一超过；`val/ratio` 单点破 1（step 3000）⇒ 依 RFC-0037 R1 该 run 扩规模结论作废，`shuffled_delta` 20/20 > 0；**音频条件边际价值 ≤0.6%（帧轴置换）/≤6%（置零）** vs 事件轨 4.6–30%；**val 占墙钟 38.3% 且只有 498 事件、57.8% 空窗**、残差 sd 0.067 ≈ 漂移 0.13）。提案 **R1** 预算收敛（max_steps 20000→4000 / val_every 1000→500，两字段均不参与续训指纹）、**R2** 对照臂降频（新增 `val_contrast_every`，红线指标每次都跑）、**R3** val 检验力二选一（512 窗 ／ 红线改趋势判据＝**修宪**）、**R4** 只测量不改语义的 3 个有界探针（可学性上界／lr 扫描／音频通路梯度）、**R5** 停机规则（连续 4 个 val 点不优于最优即停）。**不改损失、不改门禁** | 07/06/04 | [**提案**](RFC-0038-training-saturation-and-budget.md)（待裁定：Q1–Q6） |

| RFC-0040 | **生成侧时间基准唯一化**（① IR 允许格式表示不了的时间 ⇒ 产物「IR 合法、读回来 `duplicate_event`」，导出被正确拒绝；② 窗口本地 BPMList 用**单段** `bpm_eff = 60/J(τ_start)`，只在窗口 BPM 纯时正确——训练窗口由规划保证纯，但**生成侧窗口按 `t_window` 平铺、不允许留空洞**，真实语料 **2.44%** 的窗口跨换速点，换算误差 p99 **2.44 拍** / 最大 **14.4 拍**（120 BPM 下 7.2 秒）且不报错）。**R1** 窗口本地 BPMList = 谱面 BPMList 的**精确限制**（`field.grid.local_bpm_points`；纯窗口逐位不变 ⇒ **窗口缓存不需重建**）；**R2** 事件时间在 IR 边界落到格式格点、口径 = **格起点**（`floor`，与训练装箱同口径）；**R3** 校验必须面对**将要写出**的那张谱面（吸附在 `postprocess_chart` 之前） | 03/02/05/07 | [**采纳**](RFC-0040-time-base-and-format-grid.md)（2026-10-06 决策者直接裁定；**R1/R2/R3 均已落地**） |
| RFC-0039 | **训练配置转正（`head_skip=false` + `audio_align=true`）+ val 集合重选与扩大 + 每 20k 步端到端生成谱面供人工审阅**（实测：输出头的直连 skip 对**被遮盖 token** 的输入恒为常数 `[0…0,1…1]` ⇒ 只能给与 token 无关的空间先验，与真实事件格**反相关**（命中率 **0.367**）、且让 trunk 停在初始化附近（权位移 **5–20%** vs head **1100–2900%**）——**一条机制解释了此前全部零结果**。拆除后：训练损失 **10 → 0.015**、**512 窗 `val_ratio` 0.9608 → 0.7454（配对 t = +3.03，n=139）**、音频置零代价 **0.012 → 4.97**、事件轨置零代价 0.049 → 0.495。**R1** 两开关写进生产配置（代码默认值不变）；**R2** val **128 → ≥512 窗**且改分层抽样（⚠️ **历史 val 数字此后不可比**）；**R3** 每 20 000 步端到端生成 RPEJSON 到 `tests/e2e-val/outputs/<时间>-step<N>/`，供人工审阅，**不是门禁**） | 04/07/05 | [**采纳**](RFC-0039-training-baseline-val-and-e2e-artifacts.md)（2026-09-29 决策者直接裁定；**R1/R2/R3 均已落地**，复评读数见 plan 07 §9-63） |
| RFC-0041 | **基于 Phira (`prpr`) 运行时权威的五层数据清洗与右删失积分域**（保留 `unstable`/未审谱作 `silver`、隔离 `troll/visual/special`；`t_audio = t_chart + offset` + 75 Hz Onset 互相关 QC；`self_alpha_raw == 0` 隐线真音符保留、`< 0`/胶水/舞台外剥离；混合线同步置 `valid_domain_mask=False` 消除假负例） | 00/02/03/04/05 | [**采纳**](RFC-0041-phira-runtime-cleaning-and-censored-domain.md)（2026-12-10；实现与 CUDA 端到端验证已落地） |
| RFC-0042 | **Peri-LN + AdaLN-Zero + QK-Norm 轴向主干与物理轨道重构**（修 `band_mask` 浮点加性掩码符号；1D-RoPE + 拍内周期嵌入；轴向跨线全局注意力；废 `LayerNorm(5)` 改有界物理特征 + 轨模态 Dropout；`FieldTokenEmbedding` 范数平衡；`fp32` 头 + LR warmup + 多 epoch 续训与 `best_ratio` 持久化） | 03/04/07 | [**采纳**](RFC-0042-peri-ln-adaln-zero-qknorm-axial-backbone.md)（2026-12-10；实现与 CUDA 端到端验证已落地） |
| RFC-0043 | **条件测度无偏 Poisson NLL 损失与连续时间计数掩码补全**（消除 `RFC-0037` `1/max(E_total,1)` 收缩偏差与空窗 36× 梯度尖峰，`loss_reduction="measure"` 条件归一化；MDLM 连续余弦遮盖调度；`sampling.py` 计数态回填与 token 级揭示） | 04/07 | [**采纳**](RFC-0043-unbiased-measure-loss-and-continuous-masking.md)（2026-12-10；实现与 CUDA 端到端验证已落地） |
| RFC-0044 | **结构化条件空间分布头、Hold 容差配对与合法导出护栏**（$p(s)p(c\mid s)p(x\mid s,c)$ + 1D 空间卷积；`pair_holds` x 容差；红线 6 新增 `HOLD_ZERO_LENGTH`；`writer.py` 导出移除 `31250000` 合成尾哨兵） | 00/04/05 | [**采纳**](RFC-0044-structured-spatial-and-hold-duration-heads.md)（2026-12-10；实现与 CUDA 端到端验证已落地） |
| RFC-0045 | **跨窗梯度累积与无偏裁剪**（`optim.grad_accum_steps=8` 跨谱虚拟大窗口消除 `B=1` 48× 非对称裁剪偏差；生产配置启用 `plan_window_shuffle=true` 与 `grad_clip_norm=10.0`） | 07 | [**采纳**](RFC-0045-cross-window-grad-accum-and-unbiased-clipping.md)（2026-12-10） |
| RFC-0046 | **无压缩二进制/稀疏窗口缓存 v2 与毫秒级动态余弦遮盖**（`clean_dataset` 预落盘 `valid_domain.npy` + `tau_start_bins` mmap 分片；`masks.py` 逐位等价 `O(nnz+K·T)` 稀疏/token 遮盖；`data.workers=16` 无缝续训） | 02/04/07 | [**采纳**](RFC-0046-window-cache-v2-and-sparse-dynamic-masking.md)（2026-12-10） |
| RFC-0047 | **Token 级计数态回填与揭示期输出提交**（修复 `state_fill="counts"` 在空间分散时因单格 `<0.5` 全清零及 `mask_lambda` 末步 `r=0` OOD 前向导致的 E2E 零音符塌陷，无需重训即恢复全曲校准生成） | 04/07 | [**采纳**](RFC-0047-token-level-count-fill-and-reveal-commit.md)（2026-12-10） |
| RFC-0048 | **舞台中心化感知宿主归并、遮盖测度无偏对齐、跨线竞争路由头与 Epoch 平稳发牌**（实测：Epoch 1 尾部 `plan_epoch` 轮转耗尽仅剩 `59/449` 长谱、`diff=0` 魔王谱将 `D_cond` 压小 `4.8×`、`mask_lambda=true` + `1/r` 令驻点偏移至 `λ*/r`、输入茎稀疏 `_RMSNorm` 放大 `50–90×`；7.7 万音符几何审计显示 `64.2%` 保留线为 `alpha=0` 影子寄存器且 `83.3%–85.6%` 音符叠在可见宿主线上，《赴大荒》`L00` 因 1 枚叠线借道音符抢占 `id=0` 漏音。实施 **R1** 谱内分层均匀抖动发牌、**R2** `diff<=0` 物量回填、**R3** $\Omega_{\text{occ}}$ 1:1 测度对齐与输入茎稳幅、**R4** 透明叠线宿主重绑与 `alpha>0` 在场契约（仅保留有用线，不混装饰干扰线）、**R5** 训练期线轴随机槽位置换、**R6** $\Delta\Lambda_{\text{stage}}(\tau)\cdot p(k\mid\tau)$ 舞台守恒跨线路由头） | 02/04/05/06/07 | [**采纳**](RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md)（2026-12-11） |
| RFC-0049 | **便携瘦身窗口缓存 v3（`uint8_chan` 时序保真量化 / 独立指纹）与 AMD 55G VRAM 切片长训方案**（经实证审计由 `uint8_frame` 升级为 `uint8_chan`：`onset` 差分误差 `8.88%→3.39%`、梯度误差 `0.43%`、`Δval/ratio = -1e-6`；锁定档位 A 无损 `fp32` 轨道，结合 RFC-0048 R4 全库 `~117 GB`；修复 `portable_fingerprint` 与零原文件索引重建，加流式解包及 `max_wall_hours` 8h 保护） | 02/07 | [**采纳**](RFC-0049-portable-compact-window-cache-v3-and-amd-training.md)（2026-12-11） |
| RFC-0050 | **物理可玩硬核排斥解码、MCAR 信息中性双分支遮盖与舞台时间片分层采样**（基于 569 首清洗语料 `578,747` 拍与 `105,477` Hold 实证：**R1** 新增贴图几何派生常量、防 `0-time` 与 `max_hold_beats=4` 护栏、亚泊松无偏计数（Fano $\in [0, 0.25]$ 匹配实测 `0.181` 且保留 `5..12+` 复杂多押）+ Ogata 硬核排斥与复合豁免 + 纤维耦合 `HOLD_END` 解析；**R2** 将 `allow_full_mask=True` 重写为独立 Bernoulli 全遮盖 `p=0.15` + Hold 连通分量均匀抽取，消除 `N=0` `0%` vs 稀疏 `52.4%` vs 密集 `23.0%` 的密度选择性收缩；**R3** 新增舞台时间片 `(b, :, \tau)` 同步分层锚点优先揭示 + 硬核 1D-NMS 状态回填。600 谱 `B=2` 2-Epoch 实测《赴大荒》总音符 `720→1,234`、`L30` `614→1,042`、零重叠/零横条/49 Hold 全配对） | 00/02/04/05/07 | [**采纳**](RFC-0050-physical-repulsive-subpoisson-and-coupled-hold-decoder.md)（2026-12-11；已落地并完成 `B=2` 2-Epoch 与 E2E 验证） |
| RFC-0051 | **空间感知多分类通道头、可控键型风格条件与扩规模生产批训练标定**（**R1** 采样层 `marginal_counts` 边缘比例空间峰值回填与起手密度守恒对数几率域引导/CFG；**R2** `FieldHead` 共享空间几何基底 + 零初值中心化通道残差 + 独立双层 `chan_mlp`、`FieldHead` 激活检查点（省 `1.0–1.55 GiB`）、`audio_transients` 衍生帧距瞬态直连与 `vis_spatial_mix`；**R3** 零 `v3` 缓存重建的整谱 Leave-One-Window-Out 拉普拉斯平滑 `style_ratios` + 正交注入 `chan_mlp` 与盲评 `val/ratio` 护栏；**R4** 面向 3,000 精选谱的生产级 `batch_size × grad_accum_steps` 标定与 `max_vram_fraction` 8GB WDDM TDR 硬护栏） | 02/04/06/07 | [**采纳**](RFC-0051-spatially-aware-channel-head-and-controllable-style-conditioning.md)（2026-12-11；已落地并完成 600 谱 v3 生产超参标定） |
| RFC-0052 | **ROCm 热路径解锁与 Token 折叠稀疏泊松训练通路**（原生 `unfold`/`einsum` 等价替换 5 个微型 `Conv1d` 绕过 MIOpen 退化与百秒编译、无同步 `_QKNormAttention`、按显存自适应激活检查点阈值、`token_occlusion` 零拷贝视图与训练期 `FieldTokenEmbedding`/`FieldHead` Token 折叠积分 + 活性 Token 稀疏事件 NLL，零参数变更与梯度等价） | 02/04/07 | [**采纳**](RFC-0052-rocm-hotpath-and-token-collapsed-sparse-poisson-training.md)（2026-12-12；支持 3K 20-Epoch 云端极速训练） |
| RFC-0053 | **按 Epoch 混入动态重遮盖种子与分叉断点 lr 再预热**（修复 `ChartPairDataset.__getitem__` 跨轮固定种子导致的静态遮盖记忆化与 85% 窗口缺失 `r=1.0` 全遮盖；`mix_epoch_seed` + `DataConfig.epoch_remask` 零缓存重建生效且 `val`/门禁保持 `epoch=0`；支持 `.pt` 路径续训与无优化器快照 300 步线性 lr 再预热） | 02/07 | [**采纳**](RFC-0053-epoch-indexed-dynamic-remasking-and-fork-warmup.md)（2026-12-13；Epoch 7 `best.pt` 分叉去锐化续训） |
| RFC-0054 | **5.8K 增量精选筛法、Ep-12 严匹配热启动、去锐化正则与 ROCm Triton 稀疏热路径**（零参数扩容冻结 `6L-256d` + `Ep 12 best.pt` `strict=True` 热启动；`CLEANING_VERSION=3` 表演死区解封；`< 45 MB` Volume-0 精准二进制补丁 + Volume-1 `+2,800` 双卷挂载；`SparseFieldTargets`、ROCm Triton 带状/变长 FlashAttention 与跨曲 `(K, BPM)` 混批；未遮盖瞬态 MERT 时间遮挡、`x` 窄高斯软目标平滑与 Hold 闭合混合前缀/区间遮盖） | 02/04/07 | [**采纳**](RFC-0054-incremental-5800-sieve-warmstart-and-triton-hotpath.md)（2026-12-15；实施中） |
| RFC-0055 | **多尺度非对称连续 Audio-ALiBi、遮盖态条件调制、顶层多押瞬态直连与 W7900D 热路径优化**（依据 4 检查点六大支柱可解释性、Phase 0 与七臂云端 Phase 1 消融：**M1-v2** 证伪纯 RoPE 跨模态对称性破缺失效后升级为派生秒级多尺度非对称 Audio-ALiBi `[50/150/400ms/global]` + 零 4D mask Triton 融合核 + 裁掉 `0.52M` 死代码；**M2** 查出 `gp=2` 翻转 `L1` 引入 `+0.069` 冲击并经零破坏 `8L (3,5,7)` 门禁裁决锁定 **`6L gp=4` (`18.47M`)**；**M3** 零同步 `occ_cond` + `cum_audio_trans` + `chord_aux=0.15`；**M4** 遮盖课程对齐 `full_mask=0.25, stage_slice=0.80, x_smooth=0.50` + 零额外前向 `val/blind_ratio`；叠加 W7900D Tier 0 + `exp2`/BSHD/QKV 融合与层数感知检查点护栏） | 02/04/06/07 | [**采纳**](RFC-0055-audio-rope-and-blind-alignment.md)（2026-12-17；6-Epoch 完训、E2E 与六大支柱复盘完成） |
| RFC-0056 | **反音频瞬态记忆化、高遮盖自适应空间校准、EMA 与双优快照（C5）**（依据 C4 六大支柱复盘定位双工况空间校准悖论与 `_compute_audio_transients` 绕过正则化缺陷，经 W7900D 八臂消融 `F0–F4 + G1–G3` 裁决锁定 `G2_v2_from_c3`：**N1-v2** 仅 `occ_frac>0.85` 线性平滑 `0.40→1.25`；**N2-v2** 封堵 4096-d 瞬态旁路正则 `noise=0.08/fdrop=0.22/tmask=0.35/tdrop=0.20` + 音频独立权衰 `audio_weight_decay=0.03`；**N3** 证伪关闭；新增 fp32 GPU EMA `0.999` 与独立 `best_blind.pt` 盲生最优快照；从 C3 `best.pt` 干净外科热启动 3.5 Epoch） | 04/07 | [**采纳**](RFC-0056-anti-memorization-and-adaptive-calibration.md)（2026-12-17；C5 3.5-Epoch 完训、`val/ratio=0.24913`、已归档） |
| RFC-0057 | **训推一致性根治架构：无孤儿物理推理闭环（Tier 0）与自生成展开/噪声前缀训练（Tier 1，C6）**（依据前沿文献研究 + Phase 0 零重训九臂隔离 + Phase 1 W7900D 六臂消融 `R0–R5`：**Tier 0** 整曲向量化 `valid_domain_mask` 提速 650× 消减 `99.5%` 死线幻觉、无孤儿延迟队列 `holdsafe_counts`（`tau_x=0.35, rs=1.05`）、零开销暴露 `chord_logits` + 舞台离散 Copula 多押解码、Hold 安全前缀；**Tier 1** 锁定 `R5` 平衡配方 `35%` 干净 + `25%` 噪声可见 + `25%` 无孤儿 2 步自生成展开 + `15%` Diffusion-Forcing 噪声前缀 + 轻正则防稀疏螺旋，曝光偏差 `-40%`、`step1 x@4=0.200`；明文拒绝经实证证伪的 RCR / G-Fold / Fréchet / `actual_start_bin` / `Add-Thin`） | 04/05/07 | [**采纳**](RFC-0057-train-inference-consistency.md)（2026-12-17；Tier 0+1 落地，C6 1.5-Epoch 生产训练启动） |

> 下一个可用编号：**RFC-0058**。
