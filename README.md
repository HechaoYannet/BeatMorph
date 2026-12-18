# BeatMorph

> **Phigros 谱面端到端自动生成与表演编排系统** —— 从原始音频出发，联合生成可玩音符、判定线运动路径与多轨视觉表演。
>
> **当前架构**：`音频 → MERT (75Hz) → 判定线路径与舞台编排 (beatmorph-liner Route B v3) + 多线强度场掩码补全 (MaskedFieldModel 18.47M) → 物理排斥解码与双轨表演合成 → RPEJSON / .pez → 原生 prpr 实时预览`

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Status: Alpha](https://img.shields.io/badge/status-alpha-blue.svg)]()

BeatMorph 从原始音频（WAV/MP3）+ 期望难度（+ 可选自然语言/曲绘编排提示或已有判定线模板）出发，端到端生成 100% 合法可玩的 **Phigros 谱面（RPEJSON / `.pez`）**。详见 **[当前架构文档簇（`docs/architecture/`）](docs/architecture/README.md)**。

> 📌 **项目总览**：音符强度场主干已迭代至 **[RFC-0057](docs/decisions/RFC-0057-train-inference-consistency.md) v3（`C6-v3`，`6L-256d / 18.47M`，`5.8K-v2` 双卷 v3 窗口缓存，盲态 `val/blind_ratio = 0.44745`）**；**判定线路径与谱面表演研究（[`beatmorph-liner/`](beatmorph-liner/README.md)）已成功收尾并合入 `main`**（Route B v3 双轨编排、FSM 视觉编排 Agent、低显存 `Q8_0` GGUF LoRA/RLVR 与 `LinerEval v3.3`）；本地原生 `prpr` 实时预览插件 [`plugins/phira-preview/`](plugins/phira-preview/README.md) 已就绪。

---

## 当前状态与下一步（**跨 session 交接件**）

> 本节读者是**下一个 session 的 agent**，不是历史记录。
> **每次交接必须整节重写，不得追加**（规则见 [AGENTS.md](AGENTS.md) §6）。
> 上次交接：**2026-12-18** ｜ 交接人：主会话（判定线路径与表演研究收尾合入 `main`，全仓文档同步与架构文档簇落盘）

### 当前状态

- **音符生成主干（`beatmorph/`，`main`）**：`6L-256d (18.47M)` + `5.8K-v2` 双卷 `v3` 缓存落地 [RFC-0057](docs/decisions/RFC-0057-train-inference-consistency.md) v3（精确 Phigros $\mathbb{Z}_2$ 水平镜像、无偏条件测度泊松 NLL、盲态尖峰保真平滑、非对称 L2-SP 与四路一致性训练），默认生产配置 [phigros_masked_5800_rfc0057_v3_amd.yaml](configs/phigros_masked_5800_rfc0057_v3_amd.yaml)（`G1/G3/G4` 全绿）。当前最优权重 `C6v3_blind_3k`（512 窗 `val/blind_ratio = 0.44745`，全 6 曲 `unp = 0`）与 `C6v3_best_1k` 已归档 ModelScope `UnSultan/BeatMorph-Checkpoints` 并本地落盘 `runs/phigros_masked_5800_rfc0057_v3/20261217-214255/`；可玩 `.pez` 在 `tests/e2e-val/outputs/c6_v3_rfc0057_20261218/`。
- **判定线路径与谱面表演（`beatmorph-liner/`，已合入 `main`）**：研究已成功收尾——交付 Route B v3 物理秒级双轨编排（`CameraRig + WorkLine_1..3`、`ChoreoScene IR` Classic/Extended 物理隔离与无损经典回退、AST 沙盒与人类母题 RAG）、多模态 Omni 导演与 CPU 秒级双语 NL 编辑、极简 7 状态 FSM 视觉编排 Agent（支持 `deepseek-flash` SSE 思考回传与 `--cover-image`）、本地 8 GB `Q8_0` GGUF LoRA/RLVR 微调管线，以及 `LinerEval v3.3` 双盲评测体系（纯 CPU 81 项单测全绿）。
- **原生实时预览（`plugins/phira-preview/`）**：基于真实 Rust `prpr` 渲染器的 DSH 本地插件已入库，支持 `.pez` / RPEJSON 音频同步回放、点击拾取音符/判定线源码与带标注截图。
- **文档现状**：[`docs/architecture/`](docs/architecture/README.md) 已建为当前纯描述性架构权威入口，全仓文档与链接已完成对齐。

### 下一步

1. **人工试玩与端到端联调**：试玩 `tests/e2e-val/outputs/c6_v3_rfc0057_20261218/` 的 `C6-v3` `.pez`（及用 `plugins/phira-preview` 预览），并将 `beatmorph-liner` 的 Stage 1 默认检查点与一键生成 CLI 对接至 `C6-v3` 权重。
2. **下一轮迭代规划**：结合人工试玩反馈决定 OOD 键型分布对齐、进一步突破 `val/blind_ratio` 或打包统一的 `beatmorph-generate` 端到端命令行/服务入口（Plan 08）。

---

## 系统架构

```text
输入：① 音频(WAV/MP3)  ② 难度  ③ 可选风格/自然语言编排指令（或既有判定线模板）
   │
   ▼
Stage 0  音频理解      MERT-v1-330M（冻结 L12，24kHz → 派生 75Hz，1024-d）
   │
   ├──► 舞台与判定线编排（beatmorph-liner，Route B v3）
   │      CameraRig + WorkLine_1..3（RPE v140）+ Omni 导演 / RAG 规划
   ▼
Stage 1  强度场生成     MaskedFieldModel（6L-256d，18.47M；Peri-LN / AdaLN-Zero / QK-Norm
         / 1D-RoPE / 轴向跨线 / 多尺度非对称 Audio-ALiBi / 舞台守恒路由 / 结构化空间通道头）
         → 8 步余弦分层舞台揭示（holdsafe_counts 无孤儿延迟队列）
   ▼
Stage 2  解码与表演合成  亚泊松硬核排斥 Ogata + Chord Copula + 耦合 Hold → 1/48 拍吸附 → 红线 6 门禁
         → 冻结音符下叠加 Classic/Extended 双轨表演（支持 NL 秒级编辑 / FSM 视觉 Agent 精修）
         → RPEJSON / Phira .pez → plugins/phira-preview（原生 prpr 实时预览）
```

完整当前架构详解见 **[`docs/architecture/`](docs/architecture/README.md)**；奠基范式见 **[`docs/BasePlan.md`](docs/BasePlan.md)** 与 **[`RFC-0029`](docs/decisions/RFC-0029-phigros-continuous-chart-generation.md)**。

---

## 仓库结构

```text
BeatMorph/
├── beatmorph/                 # 主包：音符强度场生成系统
│   ├── core/contracts/        # ★ 跨模块契约与物理常量派生源
│   ├── audio/encoder/         # Stage 0：MERT-v1-330M 音频编码（75 Hz）
│   ├── data/                  # Phira 拉取、RPEJSON 解析、5 层清洗、双卷 v3 窗口缓存、.pez 导出
│   ├── field/                 # beat-aligned τ 网格（1/48 拍）、唯一时间换算与泊松积分
│   ├── generation/            # Stage 1：MaskedFieldModel、Triton 热路径、一致训练与采样
│   ├── decoder/               # Stage 2：亚泊松硬核排斥解码、Chord Copula、红线 6 合法性后处理
│   ├── io/formats/rpejson/    # RPEJSON 确定性写出（含合法性导出门禁）
│   ├── eval/                  # 在线验证（val/ratio, val/blind_ratio）与秒域离线评测
│   ├── infra/                 # 训练循环、G1/G3/G4 门禁、env_doctor、E2E 推理管线
│   └── cli/  api/             # 命令行入口（train / export-phira / build_windows）与预留服务接口
├── beatmorph-liner/           # 独立零侵入子包：判定线路径与谱面表演系统（Route B v3 / FSM Agent / Q8 RLVR / LinerEval v3.3）
├── plugins/phira-preview/     # DSH 本地原生 Phira (prpr) 实时预览与拾取插件
├── configs/                   # OmegaConf 严格结构化配置（smoke / 本地 / ROCm W7900D 生产配置）
├── scripts/                   # 数据拉取、特征提取、精选、双卷缓存补丁与运维脚本
├── tests/                     # unit / integration / e2e / fixtures / e2e-val
└── docs/                      # architecture（当前架构）/ BasePlan / plans / decisions / knowledges
```

详见 **[`docs/CODE_STRUCTURE.md`](docs/CODE_STRUCTURE.md)**。

---

## 快速开始

需 Python 3.11 与 [uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/HechaoYannet/BeatMorph.git BeatMorph && cd BeatMorph
uv sync --group dev
uv run pre-commit install
make test-fast
```

自检帧率契约（**应输出 5s → 374 帧 = 75Hz**）：

```bash
uv run python scripts/verify_mert_frame_rate.py
```

运行 `beatmorph-liner` 纯 CPU 单测：

```bash
PYTHONPATH=".;beatmorph-liner/src" uv run pytest -p no:cacheprovider -o addopts="" --import-mode=importlib beatmorph-liner/tests
```

---

## 数据与训练

✅ **数据合规已裁定（2026-08-05）**：训练可启动，项目级硬约束为 ① **最终不发布模型权重** ② 谱面/音频可本地落盘但**不得入库** ③ 获取与处理脚本**记录来源与用途** ④ 发布权重前必须重新裁定。风险由决策者承担。详见 [BasePlan §4.4](docs/BasePlan.md)、[RFC-0029 §8.3 Q11b](docs/decisions/RFC-0029-phigros-continuous-chart-generation.md) 与 [phira-dataset-survey.md](docs/knowledges/phira-dataset-survey.md)。

完整操作流程见 **[`docs/TRAINING.md`](docs/TRAINING.md)**。

> **硬性纪律**：任何超出冒烟上限的训练必须通过 **G1 / G3 / G4** 三道健全性门禁（单 batch 过拟合 / 常数基线 / 帧率契约断言），并接受 held-out 验证集红线（`val/ratio < 1`、`val/nll_shuffled_delta > 0`）检验。详见 [RFC-0037](docs/decisions/RFC-0037-remove-g2-and-per-event-loss.md) 与 [POSTMORTEM-2026-08-05](docs/POSTMORTEM-2026-08-05-frame-rate-misalignment.md)。

---

## 核心技术选型一览

| 模块 | 当前生产方案 | 核心理由 |
|---|---|---|
| 音频编码 | **冻结 MERT-v1-330M (L12) + 多尺度瞬态旁路** | 音乐表征强、派生 75 Hz 精确对齐 |
| 谱面表示 | **判定线局部系多线强度场（1/48 拍 $\tau$ × 128 空间桶）** | 原生存储系、无量化损、天然支持可变多线 |
| 生成主干 | **`6L-256d (18.47M)` 掩码补全 + Audio-ALiBi + 轴向跨线 + 舞台路由** | 并行双向上下文、ROCm/Triton 融合高效训练 |
| 训练目标 | **条件测度无偏稀疏泊松 NLL + 一致性展开/DF 前缀 + $\mathbb{Z}_2$ 镜像** | 稀疏不塌陷、消除训推曝光偏差、盲生显著突破 |
| 解码与导出 | **8 步分层揭示（`holdsafe_counts`）+ 亚泊松硬核排斥 + Chord Copula** | 零孤儿 Hold、贴图防重叠、100% 红线 6 合法导出 |
| 判定线与表演 | **`beatmorph-liner`（Route B v3 双轨 IR + Omni/NL + FSM 视觉 Agent + Q8 RLVR）** | 音符零重编秒级表演精修，经典轨逐位无损回退 |
| 调试预览 | **`plugins/phira-preview`（真实 Rust `prpr` 引擎）** | 所见即所得原生渲染、音画同步与点击源码定位 |

---

## 文档导航

- **[`docs/architecture/`](docs/architecture/README.md)** — **当前系统架构描述性文档簇（推荐首读）**
- [docs/BasePlan.md](docs/BasePlan.md) — 技术奠基文档（v3.1）
- [CLAUDE.md](CLAUDE.md) — AI 协作宪法（红线、模块拓扑、开发流程）
- [beatmorph-liner/README.md](beatmorph-liner/README.md) — 判定线路径与谱面表演子包总览
- [plugins/phira-preview/README.md](plugins/phira-preview/README.md) — Phira 原生实时预览插件说明
- [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md) — 全仓代码结构详解
- [docs/TRAINING.md](docs/TRAINING.md) — 训练与导出操作手册
- [docs/decisions/](docs/decisions/README.md) — RFC 决策记录（`RFC-0001` – `RFC-0057`）
- [docs/plans/](docs/plans/README.md) — 模块实施计划（`00` – `08`）
- [docs/knowledges/](docs/knowledges/) — Phigros 格式 / 单位几何 / 数据集 / 文献事实库
- [AGENTS.md](AGENTS.md) — 子 agent 协作约定 ｜ [docs/glossary.md](docs/glossary.md) — 术语表

---

## 协作与许可证

- 默认分支 `main`；特性分支 `feat/<module>-<topic>`；提交遵循 Conventional Commits（pre-commit 强制）。
- 偏离 BasePlan 的架构级变更须先开 RFC；换行符统一 LF；模型权重 / 音频 / 数据集严禁入库。
- 许可证：主仓代码采用 **Apache-2.0** © 2026 BeatMorph Team；独立预览插件 [`plugins/phira-preview/`](plugins/phira-preview/LICENSE) 因内嵌上游 `prpr` 渲染器单独采用 **GPL-3.0-only**。

> 训练数据仅用于研究目的，不公开发布模型权重；系统输出不包含原音频拷贝（数据合规裁定见上文与 [CLAUDE.md](CLAUDE.md) 红线 5）。
