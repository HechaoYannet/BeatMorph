# Route B v3 二期架构设计规范（Creative Performance + RAG + Multimodal Omni + NL Editing）

> **状态**：✅ **已完成并合入 `main`（`6e69244`）**（基线：`7c837bc`；三轨道全部落地并通过 81 项纯 CPU 单测；后续同分支新增 `agent/` 极简 FSM 视觉编排 Agent 与 `finetune/` 低显存 Q8 LoRA/RLVR 管线，详见 [`CHOREO_AGENT.md`](CHOREO_AGENT.md) 与 [`../README.md`](../README.md)）

---

## 1. 设计目标与硬性边界

在一期已验证的 `Route B v2`（单线主导 90–95%、4 类零穿越高对比双线构型、`RPEVersion=140` 零黑屏）基础上，二期集中攻克两大能力天花板：

1. **突破装饰线“5 模板循环”保守天花板** → 采用**方案 4：三层统一 `ChoreoScene IR`**（建筑级可组合原语 + AST 沙盒数学公式算子 `ParametricExpr` + 550 首真实人类高分谱 RAG）。
2. **打通全模态创作闭环** → 统一多模态 Omni 音频适配器（商业原生音频 API + 本地 GGUF `LFM3-Omni` / `Qwen-Omni` + 离线 MERT+RAG 兜底）+ 自然语言秒级 Patch 编辑器（纯装饰/扩展/镜头修改跳过 Stage-1 GPU 解码，音符 100% 冻结，CPU `<2s` 重编）。

---

## 2. 经典轨与扩展轨的物理隔离与完美回退（用户核心审美规范）

| 维度 | 经典轨（`VisualChannel.CLASSIC`） | 扩展轨（`VisualChannel.EXTENDED`） |
|---|---|---|
| **RPE 通道** | 仅纯 `line.png`（`scaleX=1, scaleY=1`，零染色） | 独立槽位启用 `scaleX / scaleY / color` |
| **承担角色** | **100% 完整的核心舞台表演**（`PivotRig` 疏朗旋转框、`DominoCascade` 错峰瀑布、`PerspectiveFrame` 纵深外框、`AfterimageTrail` 主线残影、`BlackoutShutter` 骤收炸场、`ParametricExpr`、`HumanRAGClip`） | **可开关的轻量余光氛围与呼应加分项** |
| **屏蔽回退** | `enable_extended=False` 时零改动、零残缺（**完美回退**） | 物理跳过扩展槽位编译，输出零扩展轨 |
| **允许出场时机** | 全曲按乐段调度 | **仅限两类时机**：`POST_CLIMAX_REST`（高潮爆发后的间歇停滞休息段）与 `RISING_PROGRESSION`（音乐能量爬升进行段） |
| **空间与时长纪律** | `z_order < 0`，避让主工作线落键区，严守平行高亮上限 | **三大铁律**：① 时间轴呼应对称（如先左后右渐变线束）；② 单次极短（`0.25~0.85 s`，硬上限 `1.25 s`）；③ **仅驻留玩家余光带**（左右边缘 `|x| >= 0.62 W_half` / 顶部天际 `y >= 0.54 H_half` / 外四角 / 电影黑边，**严禁中央悬浮同心六边形**） |
| **评测口径** | 核心 4 支柱 + 门控 | **只作轻量加分项（`+0.0 ~ +3.0`），绝不作扣分项**（纯经典谱零扣分） |

---

## 3. 并行子 Agent 模块所有权边界（防冲突 + 严格双盲隔离）

| 轨道 | 负责 Agent | 设备 | 独占写入边界 |
|---|---|---|---|
| **Frozen Contract** | Main Coordinator | CPU | `route_b/scene_ir.py`, `docs/ROUTE_B_V3_DESIGN.md` |
| **Track 1（表演引擎 + RAG）** | `Route B v2 Choreographer` | GPU（仅终态 Stage-1 导出） | `route_b/{expr_sandbox.py, decor_engine.py, rag_library.py, compiler.py, pipeline.py, __init__.py}`, `tests/test_choreo_scene_and_rag.py`, `outputs/liner_rag_v3/`, `outputs/liner_route_b_v2/` |
| **Track 2（Omni 导演 + NL 编辑）** | `Omni Director & NL Editor` | 纯 CPU（`CUDA_VISIBLE_DEVICES=""`） | `route_b/{omni_client.py, nl_editor.py, omni_director.py}`, `cli.py`, `tests/test_omni_and_nl_editor.py`, `docs/OMNI_AND_NL_EDITING.md` |
| **Track 3（双盲评测 v3.3）** | `LinerEval v3 Architect` | 纯 CPU（`CUDA_VISIBLE_DEVICES=""`） | `st_jefield.py`, `eval.py`, `assets/eval_v3_reference.json`, `tests/test_eval_metrics.py`, `docs/EVALUATION_STANDARD.md`, `outputs/liner_eval_v3_calib/` |

> **双盲防火墙红线**：Track 3 严禁读取 `route_b/` 或任何生成产物；Track 1 与 Track 2 严禁读取 `eval.py`、`st_jefield.py` 或 `EVALUATION_STANDARD.md`。
