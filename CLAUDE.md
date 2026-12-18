# CLAUDE.md — BeatMorph 项目宪法

> 本文件是 Claude Code（及任何 AI 协作 agent）在本仓库工作时的最高行为准则。
> 范式级权威见 [docs/BasePlan.md](docs/BasePlan.md)，当前系统实现架构见 [docs/architecture/](docs/architecture/README.md)。
> **文档版本：v3.1**（2026-12-18：同步 RFC-0039..0057 v3 音符主干演进、`beatmorph-liner` 判定线表演子包合入与 `plugins/phira-preview` 原生预览插件）

## 1. 项目是什么

BeatMorph 是 **Phigros 谱面端到端自动生成与表演编排系统**：从原始音频（WAV/MP3）+ 难度 + 判定线事件轨（可选，或由 `beatmorph-liner` 从纯音频编排生成）出发，自动生成 100% 可玩的 Phigros 谱面（RPEJSON / `.pez`）。

**核心范式（不可动摇，见 [BasePlan §1.2](docs/BasePlan.md) 与 [RFC-0029](docs/decisions/RFC-0029-phigros-continuous-chart-generation.md)）**：

```text
音频 → MERT (75Hz) 隐式理解 → 判定线局部系多线强度场 λ_k(τ, positionX, side, type)
     → 掩码补全迭代并行解码 → 条件测度无偏泊松 NLL 训练 → 物理排斥解码 → RPEJSON / .pez
（τ = 拍相对时间坐标，beat-aligned，1/48 拍；判定线运动与舞台表演由 beatmorph-liner 零侵入编排）
```

设计哲学：**自监督理解取代显式标注**。模型从社区海量自制谱自主学习创作规律，人只提供极简控制（难度 + 可选风格/自然语言编排提示或判定线条件），标注成本 ≈ 0。

> **历史与当前的关系**：v2.x 的 osu!mania 4K 资产归档在 `archive/osu-mania` 分支，**不在主路径维护**。当前纯描述性架构见 [docs/architecture/](docs/architecture/README.md)。

## 2. 模块拓扑

```text
BeatMorph/
├── beatmorph/                    # 主包：音符强度场生成系统
│   ├── core/contracts/           # ★ 跨模块契约与物理常量派生源（JudgeLine / PhigrosNote / PhigrosChart / ChartField / LegalityReport）
│   ├── audio/encoder/            # Stage 0  MERT-v1-330M（派生帧率 75Hz）
│   ├── data/                     # Phira 拉取 + RPEJSON 解析 + 5 层清洗 + 5.8K-v2 双卷 v3 窗口缓存 + .pez 导出
│   ├── field/                    # 强度场：1/48 拍 τ 网格、唯一 beat↔秒换算、双路径积分、可视化
│   ├── generation/               # Stage 1  6L-256d (18.47M) 掩码补全主干、ROCm/Triton 核、一致性训练与采样
│   ├── decoder/                  # Stage 2  亚泊松硬核排斥解码、Chord Copula、耦合 Hold 与红线 6 合法性后处理
│   ├── io/formats/rpejson/       # RPEJSON 确定性写出（主路径唯一权威格式）
│   ├── eval/                     # 在线验证（val/ratio, val/blind_ratio）+ 离线秒域事件 F1 / 校准 / 损坏准入
│   ├── infra/                    # 训练栈、env_doctor、derive 扫描、G1/G3/G4 门禁（sanity.py）、E2E 推理管线
│   └── cli/  api/                # CLI（train / export-phira / build_windows）与预留服务接口
├── beatmorph-liner/              # 独立零侵入子包：判定线路径与谱面表演（Route B v3 / FSM 视觉 Agent / Q8 RLVR / LinerEval v3.3）
├── plugins/phira-preview/        # DSH 本地原生 Phira (prpr) 实时预览插件（GPL-3.0-only）
├── configs/                      # OmegaConf 严格结构化训练配置
└── scripts/                      # 数据拉取、特征提取、精选、双卷缓存与运维脚本
```

各模块详细计划见 [docs/plans/](docs/plans/README.md)（`00`–`08`）；当前系统完整描述见 [docs/architecture/](docs/architecture/README.md)。

## 3. 不可违背的约束（红线）

1. **技术选型锁定 BasePlan v3.x（= RFC-0029 范式及 RFC-0039..0057 演进）**：不得擅自把 MERT 换成其它音频编码器、把「掩码补全 + 非齐次泊松 NLL」换成「逐 token 自回归 + CE」或「朴素 BCE 热图」、把**判定线局部系**换成屏幕系、把**多判定线**降级为单线。任何架构级变更须先开 RFC（[docs/decisions/](docs/decisions/README.md)）。
   > **格式红线**：`.pec` 是已淘汰格式，主路径锁定 **RPEJSON**；必须按内容嗅探而非后缀。RPE 与官谱 JSON 的 note `type` 数字含义不同，混用会静默错位。
2. **模块间只通过 `core/contracts` 通信**：跨模块数据用已定义契约类型；`beatmorph-liner/` 保持对 `beatmorph/` 零侵入只读消费。**新增跨模块类型前先开 RFC**。
3. **AI 与规则解耦**：后处理规则引擎只做「物理/格式红线」校验与留痕修复（越界线索引、Hold 反序/零长、重复事件），**永不钳位 `position_x`**，不得改变模型的落点分配与键型逻辑。
4. **单一目标 Phigros**：不得为其它游戏模式污染主路径；其它游戏一律视为独立适配工程，须新开 RFC 立项。
5. **数据/权重不入库**（见 `.gitignore`）：模型权重、原始音频、数据集与窗口缓存走外部存储或本地落盘，仅保留 `data/fixtures/**`、`tests/fixtures/**` 微型夹具。
   > ✅ **数据合规已裁定（2026-08-05）**：风险由决策者自行承担，**由此产生的项目级硬约束**：
   > 1. **最终不发布模型权重** —— 本裁决成立的前提条件，属项目级承诺；
   > 2. 谱面与音乐数据允许本地落盘，但**不得入库**；
   > 3. 获取与处理脚本须记录来源与用途，便于追溯；
   > 4. 发布权重前必须重新裁定。
   > ⚠️ **许可证隔离**：`beatmorph/` 核心解析与计算为独立实现（Apache-2.0）；`plugins/phira-preview/` 因内嵌上游 `prpr`（Rust）渲染器，单独标记为 **GPL-3.0-only**，严禁将其代码混入主包。
6. **100% 可玩/合法**：生成谱面必须经 `check_chart().is_legal`（零违规项）才允许导出 RPEJSON 或 `.pez`。
7. **物理常量必须派生 + 断言；新范式/目标必须过健全性门禁**：
   - 任何帧率/采样率/舞台与网格单位换算**不得硬编码**，必须由契约根常量派生，并由 `derive.py` 与默认 CI 契约测试护栏守卫。
   - 任何超出冒烟上限的训练在扩大数据规模前必须通过 **G1 / G3 / G4** 三道门禁（单 batch 过拟合 / 常数基线 / 帧率契约断言，原 G2 已随 [RFC-0037](docs/decisions/RFC-0037-remove-g2-and-per-event-loss.md) 删除），结果写入 `gates.txt`。
   - **在线验证判读红线**：任一 val 点 `val/ratio >= 1` 或 `val/nll_shuffled_delta <= 0` ⇒ 该 run 的扩规模结论作废；盲生质量同步跟踪 `val/blind_ratio`（`best_blind.pt`）。当前生产训练损失采用条件测度无偏归一化（`loss_reduction="measure"`，见 [RFC-0043](docs/decisions/RFC-0043-unbiased-measure-loss-and-continuous-masking.md) 与 [RFC-0048](docs/decisions/RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md) R3）。
   - **beat-aligned 时间换算只在 `field/grid.py` 内实现**（秒 ↔ $\tau$，Jacobian 由 `BPMList` 派生）。契约层 `PhigrosNote.t` 仍用秒；下游不得各自重复实现一套时间换算。
   - 硬件安全纪律（见 [docs/TRAINING.md](docs/TRAINING.md)）：不强制 SDPA 后端、不跑无界 GPU 扫批、同卡同刻只跑一个 GPU 作业并全程监控驱动侧显存。

## 4. 工程约定

- **语言/版本**：Python 3.11。
- **包管理**：`uv`。环境复现：`uv sync --group dev`（见 `Makefile`）。
- **格式/lint**：`ruff`（配置见 `pyproject.toml`）。提交前 `uv run ruff check .` 与 `uv run ruff format --check .`。
- **类型**：`uv run mypy beatmorph`（`--strict`）。
- **测试**：`pytest`，标记 `slow / gpu / integration / e2e`。CI 默认跑「非 slow、非 gpu、非 e2e」（`make test-fast`）；`beatmorph-liner/tests` 独立纯 CPU 运行。
  - ⚠️ **契约级测试不得依赖权重或 GPU**；夹具与 mock 不得固化物理常量。
- **提交**：Conventional Commits（pre-commit commitizen 强制）；提交前运行 `python scripts/_check_text.py`。
- **换行符**：全仓 LF（`.gitattributes` + `.editorconfig` 强制）。

## 5. 开发流程（对 AI agent）

1. **改任何模块前，先读 [docs/architecture/](docs/architecture/README.md) 与对应 `docs/plans/0X-*.md`**，确认接口契约与不变式。
2. **跨模块改动**先动 `core/contracts`，契约变更须同步架构文档与 RFC。
3. **不确定的技术细节**：查 `docs/knowledges/` → 查 `docs/architecture/` / `docs/BasePlan.md` → 仍不确定则登记存疑清单并提 RFC，**不要凭猜测改代码**。
4. **测试先行**：每个模块至少有契约/形状级纯 CPU 单元测试。
5. **日志**：`from beatmorph.core.logging import get_logger`，禁止裸 `print` 进生产库路径。
6. **大文件**：写代码前确认产物落入 `.gitignore` 规则（权重/音频/缓存/输出）。
7. **门禁先行**：新增训练目标或损失函数时，先跑通 **G1/G3/G4** 门禁，再谈扩数据，并盯住 `val/ratio`、`val/blind_ratio` 与 `val/nll_shuffled_delta`。

## 6. 当前状态（`v1.0.0-rc.1` 正式版预发布，2026-12-18）

> 项目已进入**正式版预发布（Release Candidate）**阶段；原 README 跨 session 交接件已归档至 [docs/HANDOFF_ARCHIVE.md](docs/HANDOFF_ARCHIVE.md)，当前系统架构统一由 [docs/architecture/](docs/architecture/README.md) 维护：

- **音符生成主干（`beatmorph/`）**：已落地 `RFC-0029` – `RFC-0057 v3` 全套管线（`5.8K-v2` 双卷 `v3` 缓存、`6L-256d / 18.47M`、ROCm Triton 热路径、$\mathbb{Z}_2$ 镜像、四路一致性训练、Tier 0 无孤儿物理排斥解码与 `.pez` 导出）；`C6-v3` 512 窗盲态 `val/blind_ratio = 0.44745` 已完成归档。
- **判定线路径与谱面表演（`beatmorph-liner/`）**：研究已收尾并合入 `main`（Route B v3 双轨编排、AST 沙盒、人类母题 RAG、Omni 导演与秒级 NL 编辑、FSM 视觉编排 Agent、低显存 `Q8_0` GGUF LoRA/RLVR 微调与 `LinerEval v3.3` 双盲评测）。
- **实时预览（`plugins/phira-preview/`）**：基于真实 `prpr` 渲染器的 DSH 本地插件已入库。

## 7. 文档导航

| 文档 | 用途 |
|---|---|
| [README.md](README.md) | 项目门户、预发布状态与快速开始 |
| [docs/architecture/](docs/architecture/README.md) | **当前系统架构描述性文档簇** |
| [docs/HANDOFF_ARCHIVE.md](docs/HANDOFF_ARCHIVE.md) | 研发期跨 session 交接件归档 |
| [docs/BasePlan.md](docs/BasePlan.md) | 技术奠基（范式权威） |
| [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md) | 全仓代码结构详解 |
| [beatmorph-liner/README.md](beatmorph-liner/README.md) | 判定线路径与谱面表演子包总览 |
| [plugins/phira-preview/README.md](plugins/phira-preview/README.md) | 原生 Phira 实时预览插件说明 |
| [docs/plans/](docs/plans/README.md) | 各模块实施计划（00–08） |
| [docs/decisions/](docs/decisions/README.md) | RFC 决策记录（`RFC-0001`–`RFC-0057`） |
| [docs/knowledges/](docs/knowledges/) | 格式 / 单位几何 / 数据集 / 文献事实库 |
| [docs/TRAINING.md](docs/TRAINING.md) | 训练与导出操作手册 |
| [docs/POSTMORTEM-2026-08-05-frame-rate-misalignment.md](docs/POSTMORTEM-2026-08-05-frame-rate-misalignment.md) | 帧率事故根因与门禁由来（历史记录） |
| [docs/glossary.md](docs/glossary.md) | 术语表 |
| [AGENTS.md](AGENTS.md) | 子 agent 协作约定 |
