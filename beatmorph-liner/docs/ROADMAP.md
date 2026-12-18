# BeatMorph-Liner 研究演进路线与收尾总结

> **状态**：✅ **研究已成功收尾并合入 `main`（提交 `6e69244`）**
> 当前生产架构说明见 [`../README.md`](../README.md) 与主仓架构文档 [`docs/architecture/03-liner-choreography.md`](../../docs/architecture/03-liner-choreography.md)。

---

## 1. 研究目标与最终交付闭环

BeatMorph-Liner 围绕「**从纯音频起步生成高可读性 Phigros 判定线轨迹与电影级舞台表演，且对主仓 `beatmorph/` 零侵入**」展开，现已完整收尾并合入 `main`，最终交付五大核心系统：

| 阶段 / 支柱 | 核心交付物 | 状态 |
|---|---|---|
| **Pillar 1：Route B 物理秒级舞台骨骼** | `route_b/{schema,compiler,model,targets,pipeline}.py`：4 Hz / 20 Hz 物理秒锁定、`RPEVersion=140`、`CameraRig + WorkLine_1..3` 单线主导（90–95%）+ 4 类零射线穿越双线构型 + `RouteBChoreographer`（~5.02M 音乐稀疏注意力 Conformer-Transformer） | ✅ 已合入 `main` |
| **Pillar 2：双轨 `ChoreoScene IR`、AST 沙盒与人类母题 RAG** | `route_b/{scene_ir,decor_engine,expr_sandbox,rag_library}.py`：经典轨（纯 `line.png`、`<=14` 线）与扩展轨（`scaleX/scaleY/color`、`<=6` 线）物理隔离、`enable_extended=False` 逐位无损经典回退、扩展轨三大铁律、零 `eval/exec` AST 沙盒与高分谱母题 RAG | ✅ 已合入 `main` |
| **Pillar 3：多模态 Omni 导演与 CPU 秒级双语 NL 编辑** | `route_b/{omni_client,omni_director,nl_editor}.py` + `cli.py`：4 类零第三方 HTTP 后端（`openai_compat / gemini_native / local_gguf / offline`）、10 种原子 `PatchOpKind` 与音符冻结 `< 2 s` CPU 局部重编 | ✅ 已合入 `main` |
| **Pillar 4：极简 7 状态 FSM 视觉编排 Agent 与便携 Skill** | `agent/{canvas,workspace,tools,fsm_agent}.py` + `skills/phigros-choreography-editor/SKILL.md`：`StageCanvas` 链式 Python 编排 API、7 监禁工具、45s 隔离编译校验、无头 PNG 预览视觉审查、DeepSeek SSE 思考回传与 `--cover-image` 支持 | ✅ 已合入 `main` |
| **Pillar 5：低显存 `Q8_0` GGUF LoRA / RLVR 与 `LinerEval v3.3`** | `finetune/`（8 模块 + 4 脚本：8 GB 显存直载 `Q8_0` GGUF、分块 DFT + 无 Critic GSPO/GiGPO RLVR、双盲奖励防火墙、`.gguf` LoRA 直出）+ `st_jefield.py` / `eval.py` / `assets/eval_v3_reference.json`（20 Hz 编译器无关 `ST-JEField` + 463 谱流形参考） | ✅ 已合入 `main` |

---

## 2. 与早期阶段基线的关系

早期探索构建的节拍域三层 HFSM + 群宏 DSL 流水线（`dsl.py` / `compiler.py` / `hfsm.py` / `vibration.py` / `pipeline.py` / `inference.py`）与 871 词元小语言模型先导基建（`llm/`）在双盲 `LinerEval v3.3` 与人工试玩对照中已被 Route B v3 全面超越，当前仅作为基准对照与工具组件保留于仓内（其中 `audio_tokens.py` 测速与新颖度通量模块由 Route B 与评测器持续复用）。

---

## 3. 工程红线与主仓隔离原则（持续有效）

1. **对主仓 `beatmorph/` 零侵入**：所有判定线与表演能力均封装在 `beatmorph-liner/` 内，只读复用主仓契约、时间网格、Stage 1 模型与导出器；
2. **物理常量唯一引用 `beatmorph.core.contracts`**，秒 ↔ 拍换算唯一调用 `beatmorph.field.grid`，量化至 `Beat` 唯一调用 `beatmorph.io.formats.rpejson.writer.beat_from_tau`；
3. **双盲防火墙**：`finetune/rewards.py` 与 `route_b/` 严禁导入或窥探 `eval.py` / `st_jefield.py`；
4. **纯 CPU 契约单测全绿**：全套 `beatmorph-liner/tests/`（81 项）与 `ruff check/format` 通过。

---

## 4. 后续工程衔接方向（非研究阻塞项）

- 将 `route_b/pipeline.py` 与 `inference.py` 的默认 Stage 1 检查点更新为最新 `RFC-0057 v3 (C6-v3)` 权重，并在主仓 Plan 08 中与 `beatmorph-generate` 统一封装为单一端到端 CLI。
