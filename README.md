# BeatMorph

> **Phigros 谱面端到端自动生成系统** —— 从音频到可玩谱面，自监督学习取代显式标注。
>
> **核心范式**：`音频 → MERT 隐式理解 → 判定线局部系多线强度场 → 掩码补全 → 泊松 NLL → RPEJSON`

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Status: Pre-Alpha](https://img.shields.io/badge/status-pre--alpha-orange.svg)]()

BeatMorph 从原始音频（WAV/MP3）+ 难度（+ 可选判定线事件轨）出发，端到端生成高质量、可玩的 **Phigros 谱面（RPEJSON）**。模型从社区海量自制谱自主学习创作规律，无需人工标注（标注成本 ≈ 0）。

> 📌 **状态**：Pre-Alpha。范式（[RFC-0029](docs/decisions/RFC-0029-phigros-continuous-chart-generation.md)）、奠基文档（v3.0）、事实库已就绪；**核心契约 / 数据流水线 / 强度场 / 生成主干 / 解码与导出 / 训练基础设施六层已落地并通过默认 CI**（**1089 项测试**），**真实 Phira 全库已拉到本地（8551 张 RPE 谱面 + 42.8 GB 音频，不入库）**，特征提取 **8551/8551**、训练窗口 **train 634 952 + val 74 889**，**全库窗口预切缓存已建成并终验通过**（train 353.6 GB / val 41.7 GB，逐位一致 500/500 抽查）；**显存墙已解除（[RFC-0032](docs/decisions/RFC-0032-local-layer-own-line-tracks.md)）；[RFC-0037](docs/decisions/RFC-0037-remove-g2-and-per-event-loss.md) 已裁定并落地**（门禁 G2 删除 → **G1/G3/G4** 三道 + val held-out 对照判读红线；训练损失**按事件归一**）；**首跑全量训练已跑完（20 000 步 / exit 0 / 零卡死），但这是一次「零进展」的 run** —— 训练 per-event 损失在 step ~1000 即饱和、`val/ratio` 最优停在 step 2000，且 `val@3000` 单点破线 ⇒ **依 RFC-0037 R1 该 run 的扩规模结论作废**；处置见 [RFC-0038](docs/decisions/RFC-0038-training-saturation-and-budget.md)（**提案，待裁定**）与 plan 07 §9-61；消融臂与评估接线待建**。

---

## 当前状态与下一步（**跨 session 交接件**）

> 本节读者是**下一个 session 的 agent**，不是历史记录。
> **每次交接必须整节重写，不得追加**（规则见 [AGENTS.md](AGENTS.md) §6）。
> 上次交接：**2026-10-06** ｜ 交接人：主会话（**第三十三~三十四轮：RFC-0040 采纳并落地（生成侧时间基准唯一化）+ 续训不恢复「(epoch, 槽位)」被查出**——
> ① **产物侧三个缺陷**（决策者人工审阅触发）：装饰线**线轴错配**（e2e 拿整张模板喂模型，训练用的是去表演子谱面）/
> IR 允许**格式表示不了的时间**（`duplicate_event` 只在读回来时才现形）/ **窗口本地 BPMList 单段化**在生成侧 2.44% 的跨速窗口上错到 **p99 2.44 拍、最大 14.4 拍**；
> ② 三条都改的是**测量与产物**，**训练样本与 353 GB 窗口缓存逐位不变**（纯窗口的本地 BPMList 与旧写法逐位相同）；
> ③ 两条 e2e 产物现在读回 **0 违规**、`beatmorph-export-phira` **EXIT=0**；
> ④ **新查出**：续训不恢复 `(epoch, slot)` ⇒ 链每 2 万步把同一批 2 万窗**重放**一遍（198k→254k 共 5.6 万步），读数上就是 `epoch` 横跳 —— **待修**。见 plan 07 §9-85/§9-86）

### 当前状态

自检：`ruff check beatmorph tests` ✅ ｜ `mypy beatmorph` ✅（84 files）｜ `pytest -m "not slow and not gpu and not e2e"` → **1217 passed**。
⚠️ `ruff check .` 会因**未跟踪的** `research/kipphi-rpejson/`（决策者另行加入）报错，与本仓代码无关。

**★★★ 本轮头条一：RFC-0040 采纳并落地 —— 生成侧时间基准唯一化**（plan 07 §9-86）

决策者人工审阅时导出被拒（`duplicate_event`），而产物自称「合法、0 违规」——**两个检查程序都没错**，
错的是它们检查的不是同一张谱面。三个缺陷与修法：

1. **装饰线线轴错配**：`data.scorable_target=true` ⇒ 训练用去表演子谱面（真线 ∪ 祖先、**重编号**），
   e2e 却把**整张模板**喂给模型 ⇒「第 k 条线」是训练里另一条线。本机资产：模板 34 线 / 可计分 note
   只落在 **3 条线**（30/31/32）上。修法：`subchart_line_order` + `restore_full_lines`（导出前按原索引
   逐字插回装饰线，**在校验之前**）。
2. **IR 允许格式表示不了的时间**：解码时间是连续的（thinning 均匀采样、peaks 落格中心），RPE 只能表示
   **1/48 拍** ⇒ IR 里合法的两条写出来可以**完全相同**。修法：`quantize_tau` = **格起点**（与训练装箱同口径）
   + `chart_from_events` 在 IR 边界吸附（Hold 终点同步、时长 ≥ 0）。
3. **窗口本地 BPMList（最严重）**：单段 `bpm_eff` 只在窗口 BPM 纯时对；训练窗口由规划保证纯，
   而**生成侧窗口按 `t_window` 平铺、不能留空洞** ⇒ 真实语料 **2.44%** 的窗口跨换速点，误差
   **p99 2.44 拍 / 最大 14.4 拍**且不报错。修法：`field.grid.local_bpm_points` = 谱面 BPMList 的**精确限制**
   （纯窗口**逐位不变** ⇒ 窗口缓存**不需重建**）。修后同一探针最大误差 **2.2e-13 拍**。

结果：两条 e2e 产物读回 **0 违规**、`export-phira` **EXIT=0**（此前被拒）；附带修掉 CLI 在 GBK 控制台
`UnicodeEncodeError`（包已写完却以退出码 1 结束）。**训练侧与 353 GB 缓存逐位不变**。

**★★★ 本轮头条二：续训不恢复「(epoch, 计划槽位)」⇒ 数据被重放**（plan 07 §9-85）

`step-1` 超过 `plan.n_windows`（175 723）后，续训段在新进程里按 epoch 0 建计划、把游标直接置成 `step-1`
（并行路径无越界检查）⇒ 采样器一个批次都不产出 ⇒ 循环翻页到 epoch 1、**从槽位 0 重新发牌**。
读数就是 `windows_seen 20000 → 1`、`epoch 1.1138 → 1.0000`（178 001/198 001/218 001/238 001）。
**198k→254k 的 5.6 万步喂的是同一批 2 万窗**。同步路径 `_seek` 越界会抛、并行路径 fail-open ⇒ 没暴露。

**一夜实测的坏消息**：调制软钳位（S=8）把**非有限跳步**从 1 980/段压到 ~2/段 ✅，但**没有阻止跑飞**
（梯度中位 3e7–4.8e8、p99 到 1e19）⇒ 上游还有**第三条通路**，抓凶方式同 §9-84（在活状态上定位到具体参数/层）。

**仍然成立**：数据侧全库就绪（8551 RPE / train 634 952 + val 74 889 窗 / 353.6+41.7 GB 缓存）；门禁 G1/G3/G4；
val 512 窗分层集（`f9d9f7d1068c`）；损失按事件归一；τ→秒表按窗口求值与判定线闸门（§9-64/§9-65）；
`data.plan_window_shuffle`；`model.mask_lambda`；`model.head_tau_bias`（192 参数，`val_ratio` 0.6890 → 0.5571）；
`optim.train_head_only`（诊断开关）；**对数域事件项（本轮修法）**。
⚠️ 已知：`plan_window_shuffle` 只改取窗顺序却进了窗口缓存指纹 ⇒ train 缓存对不上、退回原路径（步时 ~0.5 s）；
旧的四条无-skip 臂 + 三条 skip 臂**都训练在偏置切片上 ⇒ 作为「模型对比」全部作废**。

### 下一步（按性价比排序，只留仍然有效的）

1. ★ **修续训的 `(epoch, slot)` 恢复**（`epoch = (step-1)//n_windows`、`slot = (step-1)%n_windows`；并行路径同步 fail-closed）
   **＋ `best_ratio` 落进 checkpoint meta**（现在每段第一次 val 都会覆盖 `best.pt`：本 run 的历史最好 0.6847 @88k 就是这样丢的，
   而 88k 的 checkpoint 已被旋转删除）。两条都是小改、独立于训练动力学。
2. ★ **从 `step-0254000.pt` 续训**：验收 = `epoch` 单调不回退、覆盖率不回退、`skipped_nonfinite` 归零、`val/ratio` 下降。
3. ★ **梯度跑飞的第三条通路**：在活状态上抓凶（哪个参数/层带 1e18），再决定改什么（改语义 ⇒ 走 RFC）。
3. ★ **空间轴照 τ 的办法修一遍**（`model.head_cell_tau_bias` 已实现、**未验证**）：`gap_space` = 58.58%
   > `gap_tau` = 42.46%。**预登记判据**：`val_ratio` **< 0.55** + 空间轴命中率上升。
4. **把「被遮盖内部组内 τ AUC」做成常驻读数**（它比 `val_ratio` 灵敏得多：τ AUC 0.5009 → 0.9522 时只动 0.077）。
5. **臂对比纪律**：任何「A 比 B 好 0.0x」都要**至少 2 次同配置重复**（本轮 A1/A2 两臂的尾巴差 10× 就是本底）；
   跨口径比较必须用 `runs/_probe_val_ratio.py` 在同一套 val 窗口、同一步数上复算。

### 未决项（不阻塞「下一步」1–5）

| 未决 | 出处 |
|------|------|
| **local 层把 τ 抹平的机制**（未定）：attention 低通平均 vs 条件注入主导 —— 已量到现象（rel 2.06 → 0.00000） | §9-77④ |
| **`visible`/`occlusion` 的 134 倍尺度失衡**要不要修（归一化 / 换输入表示）；**遮盖逐 token 全有全无 ⇒ 被遮盖 slot 的空间信息在输入里不存在** | §9-72②、§9-71⑥ |
| **同配置重跑差 0.051** ⇒ 历史单跑臂对比的哪些结论需要重估 | §9-72④ |
| **onset 前端值不值得全库重提**（旧 +0.03 量的口径已作废，要重测）；**音频依赖为何在每个臂上都衰减**（4 臂复现）；§9-66 的「9 维打平 40M / top-N F1 上界」随 §9-77③ 一并作废、要重算 | §9-67 ⑤⑥、§9-77③ |
| `seconds_position`；装饰线**模型侧**旁路；`val_windows` 抽样精度 / `val_every` A/B；RFC-0038/0039 重叠处置、`nll_shuffled_delta` margin、`grad_clip_norm` | §9-64③、§9-65、§9-63、RFC-0038/0039 §5 |

**一次性探针（⚠️ `scripts/local_*` 与 `runs/_*` 均不入库，清理即丢）**：本轮 = `_probe_bpm_purity.py`（窗口本地 vs 全局换算，1107 窗）、
`_probe_roundtrip_ok.py`/`_probe_duplicate.py`（写盘-读回一致性）、`_e2e_line_audit.py`（模板线轴审计）、`_e2e_checkpoint.py`（按 checkpoint 生成）；更早 = `_probe_grid_snap.py`/`_probe_window_phase.py`（语料 τ 表 0.9292）、
`_probe_tau_layer_trace.py`（逐层定位）、`_probe_line_strip.py`/`_probe_scorable_share.py`（去表演规模）、`_probe_index_equiv.py`（并行索引逐位一致）、`_probe_val_ratio.py`（跨口径复算）；历史见 §9-70～§9-76。
⚠️ **口径陷阱**：① `val.batches()` 前 40 批是稀疏层（跨 checkpoint 比较必须固定同一批）；
② 罕见标签上拟合高维读出会欠拟合（§9-72①，`pos` 特征族那次就是被它掩盖的）；
③ **探针不要一律丢 CPU**：真实批的全局层是 `O((K·T)²)`（K=104 ⇒ 25.5 GB）⇒ **fp32/CPU 会 OOM、fp32/GPU 会溢出 8 GB
掉进 Windows 共享显存（GPU 空转、任务"还在跑"）**；正解 = 与训练同口径 `autocast_context(...)` + GPU + **同一时刻只跑一个作业**（§9-77⑧）。
## 系统架构

```
输入：① 音频(WAV/MP3)  ② 难度  ③ 判定线事件轨（可选，条件输入）
   │
   ▼
Stage 0  音频理解    MERT-v1-330M（冻结，24kHz）+ LoRA Adapter
         → audio_emb [B, T, 1024]，帧率 = 24000/320 = 75Hz（**派生量**）
   ▼
Stage 1  强度场生成   掩码补全 Encoder-Decoder（迭代并行解码）
         → λ_k(t, positionX, side, type)，k = 1..K 条判定线
   ▼
Stage 2  解码与导出   强度场 → 离散事件（Ogata thinning / find_peaks）
         → 合法性后处理（含**跨线几何冲突**）→ RPEJSON
```

**训练目标**：非齐次泊松 NLL —— 事件处强度必须高，全域积分必须低。note 分配到哪条判定线**不需要额外分类损失**，它是 K 个强度场竞争的自然结果（实测最忙的一条线独占中位 **73%** 的 note，任何"均匀 softmax 分配"假设都是错的）。

完整技术选型见 **[docs/BasePlan.md](docs/BasePlan.md)**；范式论证见 **[RFC-0029](docs/decisions/RFC-0029-phigros-continuous-chart-generation.md)**。

## 仓库结构

```
beatmorph/
├── audio/encoder/        Stage 0  MERT-v1-330M + LoRA Adapter
├── data/                 Phira 谱面获取 + RPEJSON 解析 + 质检 + 特征离线提取
├── core/contracts/       ★ 跨模块契约：JudgeLine / PhigrosNote / PhigrosChart / ChartField
├── field/                强度场：网格化、目标构建、双路径积分、可视化
├── generation/           掩码补全 Encoder-Decoder（主选）
├── decoder/              强度场 → 离散谱面 + 合法性与可玩性后处理
├── io/formats/rpejson/   RPEJSON 读写
├── eval/                 事件级 F1 / 校准 / 跨线合法性 / 人评协议
├── infra/                训练栈 + 健全性门禁 G1-G4
└── cli/  api/            命令行与服务接口
tests/   unit / integration / e2e / fixtures
configs/ Hydra 配置
docs/    BasePlan + plans + decisions + knowledges
```

详见 [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md)（含「现状 vs 目标」对照）。

## 快速开始

需 Python 3.11 与 [uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/HechaoYann/BeatMorph.git BeatMorph && cd BeatMorph
uv sync --group dev
uv run pre-commit install
make test-fast
```

自检帧率契约（**应输出 5s → 374 帧 = 75Hz**）：

```bash
python scripts/verify_mert_frame_rate.py
```

## 数据与训练

✅ **数据合规已裁定（2026-08-05）**：训练可启动，项目级硬约束为 ① **最终不发布模型权重** ② 谱面/音频可本地落盘但**不得入库** ③ 获取与处理脚本**记录来源与用途** ④ 发布权重前必须重新裁定。风险由决策者承担。详见 [BasePlan §4.4](docs/BasePlan.md)、[RFC-0029 §8.3 Q11b](docs/decisions/RFC-0029-phigros-continuous-chart-generation.md) 与 [phira-dataset-survey.md](docs/knowledges/phira-dataset-survey.md)。

流程与操作见 **[docs/TRAINING.md](docs/TRAINING.md)**。

> **硬性纪律**：任何新模型/新范式在**扩大数据规模之前**必须通过 **G1-G4** 四道健全性门禁（单 batch 过拟合 / 打乱标签对照 / 常数基线 / 契约断言）。来历见 [POSTMORTEM-2026-08-05](docs/POSTMORTEM-2026-08-05-frame-rate-misalignment.md)。

## 技术选型一览

| 模块 | 决策 | 理由 |
|------|------|------|
| 音频编码 | **MERT-v1-330M + LoRA** | 音乐专用、轻量、层次表征好 |
| 谱面表示 | **判定线局部系多线强度场** | 局部系是原生存储系；无量化损失；多线 v1 即支持 |
| 生成主干 | **掩码补全 Encoder-Decoder** | 并行 + 双向上下文；事件间强共现 |
| 目标函数 | **非齐次泊松 NLL** | 稀疏目标下不塌陷；音符数量由积分隐式决定 |
| 解码 | **Ogata thinning** | 从强度场直接采样的原则性做法 |
| 判定线运动 | **条件化输入**（v1） | 难度与观感大量来自线运动；联合生成留待后续 |
| 全局规划层 | **取消** | 段级均值池化是结构性信息瓶颈，且不需要 |

## 实施路线

| Phase | 目标 |
|-------|------|
| **2 强度场** | ✅ 场模块（双积分路径）→ ✅ 掩码补全主干（G1-G4 全绿）→ ✅ 解码与合法性后处理 + RPEJSON 写路径（plan 05 M5.1–M5.6）→ ✅ **训练栈 + 真实数据通路**（plan 07 M7.1–M7.8、plan 02 M11、`beatmorph-train --gates`）→ 🟡 评估指标库已落地（plan 06 M6.1–M6.6），**真实数据拉取**与 B1-B6 对照待建（plan 04 M7–M11）→ ⬜ 首版可玩谱面（M12，联合 plan 08） |
| **3 对齐与产品化** | DPO / 风格检索（待重估）→ 推理加速 → API / Demo |

详见 [docs/BasePlan.md §7](docs/BasePlan.md)。

## 文档

- [docs/BasePlan.md](docs/BasePlan.md) — **技术奠基（最高权威）**
- [CLAUDE.md](CLAUDE.md) — AI 协作宪法（红线、模块拓扑、开发流程）
- [docs/decisions/](docs/decisions/README.md) — RFC 决策记录（**RFC-0029 为当前范式权威**）
- [docs/knowledges/](docs/knowledges/) — 格式 / 单位几何 / 数据集 / 文献 事实库（**含 A 级源码证据与显式存疑清单**）
- [docs/plans/](docs/plans/README.md) — 各模块实施计划（00-08）
- [docs/TRAINING.md](docs/TRAINING.md) — 训练操作手册
- [docs/POSTMORTEM-2026-08-05-frame-rate-misalignment.md](docs/POSTMORTEM-2026-08-05-frame-rate-misalignment.md) — 帧率事件根因与门禁由来
- [AGENTS.md](AGENTS.md) — 子 agent 协作约定

## 协作

- 默认分支 `main`；特性分支 `feat/<module>-<topic>`。
- 提交遵循 Conventional Commits（pre-commit 强制）。
- **偏离 BasePlan 的技术变更须先开 RFC**；范式级变更须修宪（改 CLAUDE.md 红线）。
- 换行符统一 LF；模型权重 / 音频 / 数据集不入库（走 LFS 或外部存储）。

## 许可证

Apache-2.0 © 2026 BeatMorph Team。

> 训练数据仅用于学术/研究目的；生成系统输出不包含原音频拷贝。**数据来源的合规性仍在裁定中**（见上文）。
