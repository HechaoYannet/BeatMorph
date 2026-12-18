# BeatMorph 当前系统架构总览

> 本目录是 BeatMorph **当前生产架构**的纯描述性文档簇，仅说明当前正在运行的模块、契约、模型、管线与工具，不包含历史演进记录（演进脉络见 [`docs/decisions/`](../decisions/README.md) 与 [`docs/BasePlan.md`](../BasePlan.md)）。

---

## 1. 系统定位与三大子系统

BeatMorph 是面向 **Phigros（RPEJSON / `.pez`）** 的端到端谱面自动生成与表演编排系统。当前仓库由三个边界清晰的子系统组成：

| 子系统 | 代码路径 | 核心职责 |
|---|---|---|
| **音符强度场生成系统** | [`beatmorph/`](../../beatmorph/) | Stage 0 音频理解（冻结 MERT-v1-330M，75 Hz）→ Stage 1 判定线局部系多线强度场掩码补全模型（`6L-256d`，18.47M）→ Stage 2 物理排斥解码、红线合法性校验与 RPEJSON / `.pez` 导出 |
| **判定线路径与谱面表演系统** | [`beatmorph-liner/`](../../beatmorph-liner/) | 零侵入独立子包：物理秒级双轨舞台编排（`Route B v3`）、经典/扩展双轨 `ChoreoScene IR` 与 AST 沙盒/人类母题 RAG、多模态 Omni 导演与秒级 NL 编辑、极简 FSM 视觉编排 Agent、低显存 `Q8_0` GGUF LoRA/RLVR 微调管线与 `LinerEval v3.3` 双盲评测 |
| **原生 Phira 实时预览插件** | [`plugins/phira-preview/`](../../plugins/phira-preview/) | DSH 本地交互预览插件，内嵌经轻量补丁适配的真实 Rust `prpr` 渲染器，支持 RPEJSON / `.pez` 音频同步回放、点击拾取音符/判定线源码定位与带标注截图 |

三个子系统之间的耦合边界严格单向：

- `beatmorph/` 内部各模块只通过 [`beatmorph/core/contracts/`](../../beatmorph/core/contracts/) 通信，不反向依赖 `beatmorph-liner/` 或 `plugins/`。
- `beatmorph-liner/` 以只读方式消费 `beatmorph` 的契约、时间网格、Stage 1 音符生成器与 RPEJSON / `.pez` 导出器，做到对主仓零侵入。
- `plugins/phira-preview/` 以非侵入暂存目录方式直接加载工作区内的 `chart.json` 与 `.pez` 产物。

---

## 2. 端到端数据与控制流

```mermaid
flowchart TD
    A["输入音频 WAV/MP3 + 期望难度 + 可选风格/编排指令"] --> B["Stage 0 音频理解<br/>MERT-v1-330M L12 (24kHz -> 75Hz, 1024-d)"]

    B --> C1["判定线路径与舞台编排<br/>beatmorph-liner (Route B v3)"]
    C1 -->|"CameraRig + WorkLine_1..3 (RPE v140)"| D

    B --> D["Stage 1 音符强度场生成<br/>MaskedFieldModel (6L-256d, 18.47M)<br/>Audio-ALiBi + 轴向跨线 + 舞台守恒路由"]
    D -->|"8 步余弦分层舞台揭示 (holdsafe_counts)"| E["Stage 2 物理排斥解码与导出<br/>亚泊松 Ogata + Chord Copula + 耦合 Hold<br/>1/48 拍吸附 + 红线 6 合法性门禁"]

    E -->|"冻结可玩音符"| F["表演合成与交互精修<br/>ChoreoScene IR (Classic / Extended 隔离)<br/>NL 秒级局部重编 / FSM 视觉编排 Agent"]
    F --> G["RPEJSON + Phira .pez 谱面包"]

    G --> H1["双盲评测<br/>beatmorph/eval + LinerEval v3.3"]
    G --> H2["原生实时预览调试<br/>plugins/phira-preview (prpr)"]
```

---

## 3. 文档导航

| 文档 | 内容范围 |
|---|---|
| [`01-contracts-and-data.md`](./01-contracts-and-data.md) | 物理常量派生体系、IR 契约、Stage 0 MERT 编码、`BeatMorph-Phira-5.8K-v2` 数据清洗、双卷便携窗口缓存 v3 与动态重遮盖发牌 |
| [`02-note-generation-model.md`](./02-note-generation-model.md) | `MaskedFieldModel` 主干架构、ROCm/Triton 融合热路径、条件测度无偏泊松损失与一致性训练栈、迭代并行采样与物理排斥解码导出 |
| [`03-liner-choreography.md`](./03-liner-choreography.md) | `beatmorph-liner` Route B v3 双轨编排、经典/扩展隔离与无损回退、AST 沙盒与人类母题 RAG、Omni 导演与 NL 编辑、FSM 视觉 Agent 与 `Q8_0` GGUF LoRA/RLVR 微调管线 |
| [`04-evaluation-and-preview.md`](./04-evaluation-and-preview.md) | 音符生成在线/离线评测、`LinerEval v3.3`（`ST-JEField` + 四支柱 + 双盲参考流形）与 `plugins/phira-preview` 原生 `prpr` 预览插件 |
| [`05-operations-and-interfaces.md`](./05-operations-and-interfaces.md) | 全项目 CLI 入口、生产配置文件、运维脚本、环境变量、健全性门禁（G1/G3/G4）与工程质量护栏 |

---

## 4. 核心工程不变式

1. **物理常量全派生**：所有舞台尺寸、空间桶宽、时间细分与 MERT 帧率均由极少数根常量在 [`beatmorph/core/contracts/`](../../beatmorph/core/contracts/) 中派生，并由静态扫描与启动断言护栏强制校验。
2. **唯一时间换算面**：契约层音符时间一律使用**秒**；秒与拍相对坐标 $\tau$（`1/48` 拍网格）的换算及分段 Jacobian $J(\tau)=60/\mathrm{BPM}(\tau)$ 只在 [`beatmorph/field/grid.py`](../../beatmorph/field/grid.py) 中实现。
3. **100% 合法可导出**：RPEJSON 写入与 `.pez` 打包统一受 `check_chart().is_legal` 门禁保护，违规即拒绝导出；后处理只做物理/格式红线修复并留痕，永不钳位 `position_x`。
4. **双轨物理隔离与零侵入编辑**：`beatmorph-liner` 的扩展表演轨与经典纯 `line.png` 轨在 IR 与编译期彻底隔离（`enable_extended=False` 逐位无损回退）；表演编辑与 FSM Agent 迭代全程冻结 Stage 1 可玩音符，纯 CPU 秒级重编。
5. **数据与权重合规隔离**：原始谱面、音频、窗口缓存与模型权重均落盘在本地或外部存储并被 `.gitignore` 严格屏蔽，不入代码仓，且不公开发布模型权重。
