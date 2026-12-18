# 判定线路径与谱面表演系统（`beatmorph-liner`）

> 覆盖模块：`beatmorph-liner/src/beatmorph_liner/{route_b,agent,finetune,audio_tokens,cli}.py`、`beatmorph-liner/skills/phigros-choreography-editor/SKILL.md`

`beatmorph-liner` 是面向 Phigros **判定线运动轨迹编排与多轨视觉表演合成**的独立零侵入子包：它只读取主仓 `beatmorph` 的物理契约、时间网格、Stage 1 音符生成器与导出工具，完全不修改主仓代码，即可从纯音频起步生成完整舞台模板并编排电影级视觉演出。

---

## 1. 系统分层与主仓协作契约

```mermaid
flowchart LR
    A["音频 + MERT (75Hz) + 可选提示词/曲绘"] --> B["音频结构分析与测速<br/>audio_tokens + omni_director"]
    B --> C["多模态导演规划<br/>UnifiedOmniClient / 离线 MERT+RAG"]
    C --> D["ChoreographyDirectorPlan<br/>(ChoreoScene IR)"]
    D --> E["工作线骨骼编译<br/>CameraRig + WorkLine_1..3<br/>(RouteBChoreographer + compiler)"]
    E -->|"RPE v140 模板"| F["主仓 Stage 1 音符生成<br/>MaskedFieldModel + 物理排斥解码"]
    F -->|"冻结可玩音符"| G["双轨表演引擎<br/>Classic (<=14) + Extended (<=6)<br/>AST 沙盒 + 人类母题 RAG"]
    G --> H["交互精修（CPU 秒级，音符冻结）<br/>NL Patch 编辑 / FSM 视觉编排 Agent"]
    H --> I["合法性校验 -> RPEJSON / .pez"]
```

核心隔离契约：

- **物理秒级锁定与 RPE v140 规范**：`Route B` 以物理秒（`4.0 Hz` 宏观节拍轨 / `20.0 Hz` 瞬态子帧、`offset_s = 0.0`、`META.RPEVersion = 140`）统一建模，`[0, 0, 1]` 起全覆盖零黑屏，`eventLayers[1]` 禁止写入 `alpha/speed`，`father` 继承图为无环 DAG。
- **音符与表演解耦**：仅修改工作线拓扑或乐段原型时需要重跑 Stage 1 GPU 解码；所有装饰增删、扩展轨配色/开关、镜头微调及 FSM Agent 编辑均在纯 CPU 下 `< 2 s` 重编，核心工作线上的可玩音符 100% 冻结。

---

## 2. 核心舞台编排引擎（`route_b/`）

### 2.1 4-DOF 摄像机骨骼与三工作线编队（`schema.py` / `compiler.py` / `model.py` / `targets.py`）

- **舞台骨骼**：`Line 0` 为不可见的 4-DOF `CameraRig`（`father = -1`），`Lines 1..3` 为常驻工作线 `WorkLine_1..3`（`father = 0`），通过刚体继承统一承载镜头推进、摇移与倾斜。
- **可读性编队纪律**：默认维持单线主导（90–95% 时长），高能段或结构对比段仅在 4 类零射线穿越高对比双线布局中切换：`TOP_BOTTOM`（天地线）、`CRADLE_V`（V 翼）、`ORTHOGONAL_L`（正交 L）、`SIDEWALL_DUAL`（双侧墙），辅以 `SOLO_HANDOFF` 隐身换位（`alpha == 0` 期间无感切换，杜绝音符瞬间跳变）。
- **神经轨迹模型（`RouteBChoreographer`，~5.02M）**：基于音乐稀疏注意力的 Conformer-Transformer（每个时间步关注局部 `±16` 步 ∪ 步长 8 全局锚点 ∪ MERT 自相似矩阵 top-4 远距回声孪生 `|Δt| >= 16 s`），经 AdaLN 注入导演控制条件，配套编译器无关 4 Hz 监督目标提取器（`targets.py`）与运动学损失。
- **端到端 Stage 1 流水线（`pipeline.py`）**：`generate_route_b_chart` 编译工作骨骼 → 调用主仓 Stage 1 仅在有效工作线 `{1, 2, 3}` 上解码音符 → `apply_multiline_note_zone_guard` 防止多线落键区冲突 → 合并表演线并导出 `.pez`；`recompile_decor_only` 提供音符冻结的纯 CPU 局部重编入口。

### 2.2 双轨 `ChoreoScene IR`、表演引擎、AST 沙盒与人类 RAG

[`scene_ir.py`](../../beatmorph-liner/src/beatmorph_liner/route_b/scene_ir.py) 将舞台表演严格划分为物理隔离的双轨：

| 通道 | 槽位预算 | RPE 渲染属性 | 支持原语 | 角色与约束 |
|---|---:|---|---|---|
| **`VisualChannel.CLASSIC`** | 最多 14 线（2 `PivotRig` + 6 旋转子线 + 8 自由线，区间图池化复用） | 纯 `line.png`（`scaleX=1, scaleY=1`，零染色） | `PIVOT_RIBBON`、`DOMINO_CASCADE`、`PERSPECTIVE_FRAME`、`AFTERIMAGE_TRAIL`、`BLACKOUT_SHUTTER`、`KINETIC_SWEEP`、`PARAMETRIC_EXPR`、`HUMAN_RAG_CLIP` | 独立承担 100% 完整核心舞台演出；`z_order < 0` 避让落键区 |
| **`VisualChannel.EXTENDED`** | 最多 6 线（独立 `ExtAccent_*` 槽位） | 启用 `scaleX / scaleY / color` | `PERIPHERAL_BEAM_PAIR`、`EDGE_SPECTRUM_TICKS`、`CORNER_BRACKET_PULSE`、`CINEMA_SHUTTER_BREATH`、`PERIPHERAL_PARAMETRIC_EXPR` | 可开关的轻量余光氛围与呼应加分项 |

- **无损经典回退**：`enable_extended = False` 时编译器物理跳过扩展分支，输出 0 条扩展线，核心工作线与经典表演线与开启时逐位一致。
- **扩展轨三大铁律**（Schema + 编译期双重强制）：
  1. 仅允许出现在 `POST_CLIMAX_REST`（高潮后留白休息段）与 `RISING_PROGRESSION`（能量爬升进行段），严禁侵入高潮爆发段；
  2. 强制声明时间轴呼应对称模式（`TemporalSymmetryMode`：`MIRROR_LR` / `MIRROR_UD` / `ROT_CW_CCW` / `EXPAND_CONTRACT` / `CALL_RESPONSE`）；
  3. 单次脉冲硬上限 `<= 1.25 s`，且强制投影至外围余光走廊（`|x| >= 0.62·W_half` 或 `y >= 0.54·H_half`），绝不侵入中央读谱区。
- **AST 数学公式沙盒（`expr_sandbox.py`）**：零 `eval`/`exec`，基于严格 AST 白名单求值（7 个变量、13 个纯数学函数、节点/深度/幂次上限），并对扩展轨表达式自动施加外围走廊投影。
- **人类高分谱母题 RAG（`rag_library.py`）**：从高分真实 Phira 谱面挖掘干净的 `line.png` 装饰片段（4–24 拍、2–8 线、每线 `<= 20` 关键帧，严格排除留出评测曲目），提供 MERT-1024 + 标签/原型混合检索与安全关键帧移植，并在外部索引目录缺失时自动回退至内置 `default_builtin_rag_index()`。

---

## 3. 多模态 Omni 导演与双语 NL 局部编辑

- **统一零依赖客户端（`omni_client.py`）**：仅用 Python 标准库（`urllib.request` / `wave` / `base64`）统一适配四种后端：
  - `openai_compat`（前沿商业原生音频 API，支持 WAV 超预算自动多段代表性采样重封装与 `PARAMETRIC_EXPR`）；
  - `gemini_native`（Google Gemini 原生多模态音频 API）；
  - `local_gguf`（本地 `llama-server`，自动锁定 `compact` 预算并禁用高风险公式生成）；
  - `offline`（离线确定性 MERT-SSM + RAG 导演，零外部依赖）。
- **导演编排器（`omni_director.py`）**：结合 75 Hz MERT 自相似曲式分割、能量包络与 RAG 召回，生成经 `sanitize_director_plan()` 规则清洗的 `ChoreographyDirectorPlan`，并自动识别合法扩展轨窗口（`identify_extended_windows`）。
- **双语自然语言编辑（`nl_editor.py`）**：`parse_nl_edit_to_patch` + `apply_choreography_patch` + `ChoreoEditSession` 支持 10 种原子 `PatchOpKind`（开关扩展轨、换色板、按乐段或 `MM:SS` 增删经典/扩展/RAG 表演、调镜头/密度、改工作线构型），内置 `undo()` / `redo()` 与 JSON 会话持久化，仅 `SET_SECTION_WORK_MODE` 与 `SET_SECTION_ARCHETYPE` 标记 `requires_stage1_redecode = True`。

---

## 4. 极简 FSM 视觉编排 Agent（`agent/` 与便携 `SKILL.md`）

为突破固定 Patch 枚举的艺术上限，`beatmorph_liner.agent` 提供零第三方框架依赖的显式有限状态机视觉编排 Agent，让多模态 LLM 或通用编码 Agent 直接针对安全的 `StageCanvas` Python API 编写可验证的表演脚本。

### 4.1 显式 7 状态机与 7 个监禁原语工具

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> INSPECT : 加载 SKILL.md 与工作区概览
    INSPECT --> EDIT : edit_file()
    EDIT --> VERIFY : compile_and_check()
    VERIFY --> EDIT : 语法或不变式失败
    VERIFY --> VISUAL_REVIEW : render_preview() 注入 PNG 视觉帧
    VISUAL_REVIEW --> EDIT : 视觉微调
    VISUAL_REVIEW --> DONE : finish()（须编译合法）
    VERIFY --> DONE : finish()（须编译合法）
```

- **`StageCanvas` / `LineHandle`（`agent/canvas.py`）**：提供链式 Python 编排接口（`add_classic_line`、`add_pivot_rig`、`add_extended_line`、`mute_existing_decor_in_range`、`add_rag_clip`、`add_camera_offset`、`scale_x_for_px`），在编译边界硬性保障 Stage 1 音符冻结、RPE v140、`[0,0,1]` 全覆盖、L1 无 `alpha/speed`、`father` 无环及 `enable_extended=False` 逐位无损经典回退。
- **监禁工作区与隔离编译（`agent/workspace.py`）**：严格路径越狱检查与基础文件只读锁；每次编辑写入 `.history/v{NNN}_choreography.py` 快照，失败自动回滚至最近合法版本；`compile_and_check` 在独立纯 CPU 子进程（`CUDA_VISIBLE_DEVICES=""`、剥离 API Key 环境变量、超时 **`45 s`**）中执行编译与 7 项硬不变式检验；`render_preview` 无头渲染最多 6 帧 Phira 风格 PNG 接触表供视觉审查。
- **多供应商工具调用（`agent/tools.py` / `agent/fsm_agent.py`）**：支持 `deepseek`（默认 `deepseek-flash`，SSE 流式推理思考链回传 + `--cover-image` 曲绘视觉上下文注入）、`openai_compat`、`gemini_native` 与 `local_gguf`（含文本 JSON 工具调用回退），内置重复调用熔断护栏。
- **独立便携技能（`beatmorph-liner/skills/phigros-choreography-editor/SKILL.md`）**：封装完整 RPE 物理常量、表演法则、`StageCanvas` 范例与 5 步工作流，可直接载入任意通用编码 Agent 独立运作。

---

## 5. 低显存 `Q8_0` GGUF LoRA / RLVR 本地微调管线（`finetune/`）

面向 8 GB 消费级显卡直训本地多模态导演与编排模型（如 `LFM3-Omni-2B-Q8_0.gguf` + `mmproj`），无需下载 BF16 全量权重，彻底消除训练与 `llama-server` 推理间的量化偏差：

- **直载 `Q8_0` 冻结底座 + 适配器（`q8_gguf_loader.py`）**：`Q8_0FrozenLinear` 与 `Q8_0LoRALinear` 在约 `2.4 GiB` 静态显存内加载全部 24 层 9 类线性投影，支持 `rslora` / `lora` / `dora` 与 `LoRA+` 非对称学习率，并通过零额外显存的 `disable_lora_adapters()` 计算参考策略对数概率。
- **分块大词表损失与无 Critic 策略优化（`chunked_loss.py`, `trainer.py`）**：
  - 阶段 1（`run_sft_dft_loop`）：活跃 token 过滤分块 128k `lm_head` 交叉熵与动态微调（DFT）；
  - 阶段 2（`run_rlvr_gspo_loop` / `run_fsm_agent_gigpo_rlvr_loop`）：无 Critic 的 GSPO / Dr.GRPO 与多轮轨迹级 GiGPO 强化学习（无偏 k3 KL 约束）。
- **零泄漏四支柱数据集与双盲奖励防火墙（`dataset_builder.py`, `rewards.py`, `chat_format.py`）**：构建代码修复、真实音频 Omni 导演、真实多轮 FSM Agent 轨迹与多模态回放四类样本（严格隔离留出评测曲目）；`rewards.py` 严守双盲防火墙，只基于编译/语法/合法性/过程可验证信号打分，绝不导入 `eval.py` 或 `st_jefield.py`。
- **GGUF 适配器直出（`gguf_export.py`）**：将训练后的 LoRA / rsLoRA 权重（含 rsLoRA 等效缩放 `lora_alpha × sqrt(r)`）直接导出为 `.gguf` 文件，由 `llama-server --lora` 热加载部署。
