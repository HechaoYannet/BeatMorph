# BeatMorph-Liner

> **Phigros 判定线路径编排、双轨舞台表演合成、极简 FSM 视觉编排 Agent、低显存 Q8 LoRA/RLVR 微调与双盲评测子包**
>
> **状态**：✅ **研究已收尾并合入 `main`**（对主仓 `beatmorph/` 零侵入）。完整架构总览见 [`docs/architecture/03-liner-choreography.md`](../docs/architecture/03-liner-choreography.md) 与 [`docs/architecture/04-evaluation-and-preview.md`](../docs/architecture/04-evaluation-and-preview.md)。

---

## 核心能力与当前架构

`beatmorph-liner` 作为独立子包，以只读方式复用主仓 `beatmorph` 的物理契约、时间网格、Stage 1 音符生成器与 RPEJSON / `.pez` 导出管线，完整交付五大核心模块：

1. **Route B v3 物理秒级双轨舞台编排（`route_b/`）**：
   - 物理秒锁定（`4.0 Hz` 宏观 / `20.0 Hz` 瞬态子帧、`RPEVersion=140`、`offset_s=0`）、~5.02M 音乐稀疏注意力 `RouteBChoreographer`、4-DOF `CameraRig`（`Line 0`）+ 3 条常驻 `WorkLine_1..3`（单线主导 90–95% + 4 类零射线穿越高对比双线布局 + 隐身接力 `SOLO_HANDOFF`）。
   - 冻结双轨 `ChoreoScene IR` 物理隔离 **经典轨（`VisualChannel.CLASSIC`，纯 `line.png`，`<=14` 线）** 与 **扩展轨（`VisualChannel.EXTENDED`，`scaleX/scaleY/color`，`<=6` 线）**，支持 `enable_extended=False` 逐位无损经典回退，内置零 `eval/exec` AST 数学公式沙盒（`expr_sandbox.py`）与高分人类谱母题混合 RAG（`rag_library.py`）。
2. **多模态 Omni 导演与 CPU 秒级双语 NL 编辑（`route_b/{omni_client,omni_director,nl_editor}.py`）**：
   - 零第三方 HTTP 依赖统一适配 `openai_compat`、`gemini_native`、`local_gguf` 与 `offline`（MERT-SSM + RAG）四种后端；
   - 支持 10 种原子 `PatchOpKind` 与可撤销 `ChoreoEditSession`；除工作线拓扑与乐段原型变更外，所有装饰/扩展/色板/镜头修改在纯 CPU 下 `< 2 s` 重编，Stage 1 可玩音符 100% 冻结。
3. **极简 7 状态 FSM 视觉编排 Agent（`agent/` + `skills/phigros-choreography-editor/SKILL.md`）**：
   - 零第三方 Agent 框架，基于 `StageCanvas` / `LineHandle` Python API、7 个路径监禁原语工具、独立 CPU 子进程编译校验（45s 超时、密钥剥离、自动快照回滚）与无头 `matplotlib` Phira 风格多帧 PNG 预览；
   - 支持 `deepseek`（默认 `deepseek-flash`，SSE 思考链回传 + `--cover-image`）、`openai_compat`、`gemini_native`、`local_gguf` 及作为独立 `SKILL.md` 载入通用编码 Agent。
4. **低显存 `Q8_0` GGUF LoRA / RLVR 微调管线（`finetune/`）**：
   - 面向 8 GB 消费级显卡直载 `Q8_0` GGUF + `mmproj`（~2.4 GiB 静态显存，零量化差），支持 `rslora/lora/dora` + `LoRA+`、活跃 token 分块 128k 词表 DFT、无 Critic 的 GSPO/Dr.GRPO/GiGPO RLVR（严格双盲奖励防火墙），并直接导出可由 `llama-server --lora` 热加载的 `.gguf` LoRA。
5. **编译器无关双盲评测体系（`LinerEval v3.3`：`st_jefield.py` / `eval.py` / `assets/eval_v3_reference.json`）**：
   - 20 Hz `ST-JEField` 世界空间物理场 + 零加分乘法可行性门控 × 四正交核心支柱（`s_sync / s_kinematics / s_stage / s_manifold`，463 首真实谱 4-Center Diag-PPCA-GMM 流形）× 短板耦合 + 非惩罚性扩展工艺加分 `[0.0, +3.0]`。

---

## 目录导航

```text
beatmorph-liner/
├── README.md                                  # 本文件
├── pyproject.toml                             # 独立子包配置（依赖主仓 beatmorph）
├── skills/
│   └── phigros-choreography-editor/SKILL.md   # 独立便携 Phigros 编排 Agent 技能文件
├── docs/
│   ├── ROADMAP.md                             # 研究演进路线与收尾总结
│   ├── ROUTE_B_V3_DESIGN.md                   # Route B v3 双轨表演架构与双盲规范
│   ├── OMNI_AND_NL_EDITING.md                 # 多模态 Omni 导演与双语 NL 编辑手册
│   ├── CHOREO_AGENT.md                        # 极简 FSM 视觉编排 Agent 设计与安全边界
│   ├── EVALUATION_STANDARD.md                 # LinerEval v3.3 编译器无关双盲评测规范
│   ├── CHOREOGRAPHY_EXPERT_AND_ML_STUDY.md    # 专家编排机理与 ML 路线综合研究
│   └── (ROUTE_B_V2_PROTOTYPE / ROUTE_B_OMNI_SPARSE_REPORT / DSL_SPEC / STEP1_CORPUS_SURVEY / BENCHMARK_3K_E2E / LLM_INFRA).md  # 阶段研究与基准存档
├── src/beatmorph_liner/
│   ├── route_b/                               # ★ Route B v3 舞台骨骼、双轨 IR、表演引擎、AST 沙盒、RAG、Omni 导演与 NL 编辑
│   │   ├── schema.py / scene_ir.py / expr_sandbox.py / rag_library.py
│   │   ├── decor_engine.py / compiler.py / model.py / targets.py / pipeline.py
│   │   └── omni_client.py / omni_director.py / nl_editor.py
│   ├── agent/                                 # ★ 极简 FSM 视觉编排 Agent（canvas / workspace / tools / fsm_agent）
│   ├── finetune/                              # ★ 低显存 Q8_0 GGUF LoRA + DFT/GSPO/GiGPO RLVR 与 GGUF 导出
│   ├── st_jefield.py / eval.py                # ★ LinerEval v3.3（配 assets/eval_v3_reference.json）
│   ├── audio_tokens.py                        # 零先验两阶段测速与 75Hz MERT 新颖度通量
│   ├── cli.py                                 # 统一 CLI（6 个子命令）
│   └── (dsl / compiler / decompiler / vibration / hfsm / serializer / symmetry / pipeline / inference / llm/)  # 兼容基线与语料分析工具
├── scripts/                                   # 10 个评测、展示、语料分析与 LFM3-Omni 微调脚本
└── tests/                                     # 15 个测试文件，共 81 项纯 CPU 单元测试
```

---

## CLI 快速开始

在仓库根目录执行（PowerShell 请先设置 `$env:PYTHONPATH = "$PWD;$PWD\beatmorph-liner\src"`，类 Unix 使用 `PYTHONPATH=".:beatmorph-liner/src"`）：

### 1. Route B v3 多模态导演规划与双语 NL 局部编辑

```bash
# 生成 Route B v3 导演方案（离线 MERT+RAG；可加 --provider openai_compat/gemini_native/local_gguf）
PYTHONPATH=".:beatmorph-liner/src" uv run python -m beatmorph_liner.cli route-b-direct \
  --feature path/to/song_mert.npz \
  --audio path/to/song.wav \
  --out-plan outputs/plan.json \
  --prompt "古风史诗感，高潮爆发，副歌后留白加冷青余光呼应"

# 双语自然语言局部编辑（输出 diff 与 requires_stage1_redecode）
PYTHONPATH=".:beatmorph-liner/src" uv run python -m beatmorph_liner.cli route-b-edit \
  --plan outputs/plan.json \
  --instruction "在 0:50~1:05 加多米诺瀑布，并把扩展轨改成暖金配色" \
  --out-plan outputs/plan_v2.json
```

### 2. 极简 FSM 视觉编排 Agent（支持曲绘视觉输入与预览自查）

```bash
# 初始化监禁工作区
PYTHONPATH=".:beatmorph-liner/src" uv run python -m beatmorph_liner.cli agent-init \
  --chart path/to/chart.json \
  --director-plan outputs/plan.json \
  --work-dir outputs/choreo_session

# 运行多模态 FSM 视觉编排循环（DeepSeek SSE 思考回传 + 可选 --cover-image）
PYTHONPATH=".:beatmorph-liner/src" uv run python -m beatmorph_liner.cli agent-edit \
  --work-dir outputs/choreo_session \
  --instruction "将 45s-65s 替换为 4 线对称 PivotRig 旋转光环，并在 42s 铺垫加左右外围脉冲" \
  --provider deepseek --model deepseek-flash --max-steps 12
```

### 3. 基础零先验 `.pez` 生成与曲线反编译

```bash
PYTHONPATH=".:beatmorph-liner/src" uv run python -m beatmorph_liner.cli generate \
  --feature tests/e2e-val/feature/fudahuang.npz \
  --feature-meta tests/e2e-val/feature/fudahaung.json \
  --audio tests/e2e-val/audio/fudahuang.mp3 \
  --difficulty 15.3 --name "赴大荒" --composer "Unknown" \
  --out-dir outputs/liner_demo

PYTHONPATH=".:beatmorph-liner/src" uv run python -m beatmorph_liner.cli decompile \
  --chart path/to/chart.json --out-dsl outputs/chart.dsl
```

---

## 本地自检命令

```bash
uv run ruff check --no-cache beatmorph-liner
uv run ruff format --check --no-cache beatmorph-liner
PYTHONPATH=".:beatmorph-liner/src" uv run pytest -p no:cacheprovider -o addopts="" --import-mode=importlib beatmorph-liner/tests -v
```
