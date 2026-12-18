# 跨 Session 交接件归档（`README.md` 原「当前状态与下一步」）

> **归档日期**：2026-12-18
> **归档原因**：BeatMorph 已完成核心音符强度场主干（RFC-0057 v3 `C6-v3`）、判定线路径与谱面表演系统（`beatmorph-liner` Route B v3 / FSM 视觉 Agent / Q8 RLVR / `LinerEval v3.3`）及原生 `prpr` 实时预览插件（`plugins/phira-preview`）的研发收尾，项目正式进入**正式版预发布阶段（`v1.0.0-rc.1`）**。
>
> 自本版本起，[`README.md`](../README.md) 回归面向用户与贡献者的项目门户，不再维护跨 session 交接件；系统架构请查阅 [`docs/architecture/`](architecture/README.md)，决策记录见 [`docs/decisions/`](decisions/README.md)，模块计划见 [`docs/plans/`](plans/README.md)。

---

## 最终交接快照（2026-12-18）

> 原记录时间：**2026-12-18** ｜ 交接人：主会话（判定线路径与表演研究收尾合入 `main`，全仓文档同步与架构文档簇落盘）

### 当时状态

- **音符生成主干（`beatmorph/`，`main`）**：`6L-256d (18.47M)` + `5.8K-v2` 双卷 `v3` 缓存落地 [RFC-0057](decisions/RFC-0057-train-inference-consistency.md) v3（精确 Phigros $\mathbb{Z}_2$ 水平镜像、无偏条件测度泊松 NLL、盲态尖峰保真平滑、非对称 L2-SP 与四路一致性训练），默认生产配置 [phigros_masked_5800_rfc0057_v3_amd.yaml](../configs/phigros_masked_5800_rfc0057_v3_amd.yaml)（`G1/G3/G4` 全绿）。最优权重 `C6v3_blind_3k`（512 窗 `val/blind_ratio = 0.44745`，全 6 曲 `unp = 0`）与 `C6v3_best_1k` 已归档 ModelScope `UnSultan/BeatMorph-Checkpoints` 并本地落盘 `runs/phigros_masked_5800_rfc0057_v3/20261217-214255/`；可玩 `.pez` 位于 `tests/e2e-val/outputs/c6_v3_rfc0057_20261218/`。
- **判定线路径与谱面表演（`beatmorph-liner/`，已合入 `main`）**：研究已成功收尾——交付 Route B v3 物理秒级双轨编排（`CameraRig + WorkLine_1..3`、`ChoreoScene IR` Classic/Extended 物理隔离与无损经典回退、AST 沙盒与人类母题 RAG）、多模态 Omni 导演与 CPU 秒级双语 NL 编辑、极简 7 状态 FSM 视觉编排 Agent（支持 `deepseek-flash` SSE 思考回传与 `--cover-image`）、本地 8 GB `Q8_0` GGUF LoRA/RLVR 微调管线，以及 `LinerEval v3.3` 双盲评测体系（纯 CPU 81 项单测全绿）。
- **原生实时预览（`plugins/phira-preview/`）**：基于真实 Rust `prpr` 渲染器的 DSH 本地插件已入库，支持 `.pez` / RPEJSON 音频同步回放、点击拾取音符/判定线源码与带标注截图。
- **文档现状**：[`docs/architecture/`](architecture/README.md) 已建为当前纯描述性架构权威入口，全仓文档与链接已完成对齐。

### 归档时留存的后续工程项

1. **人工试玩与端到端联调**：试玩 `tests/e2e-val/outputs/c6_v3_rfc0057_20261218/` 的 `C6-v3` `.pez`（及用 `plugins/phira-preview` 预览），并将 `beatmorph-liner` 的 Stage 1 默认检查点与一键生成 CLI 对接至 `C6-v3` 权重。
2. **正式版发布前打磨**：结合人工试玩反馈推进 OOD 键型分布对齐、进一步突破 `val/blind_ratio`，以及封装统一的 `beatmorph-generate` 端到端命令行/服务入口（Plan 08）。
