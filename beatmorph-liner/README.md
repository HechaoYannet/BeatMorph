# BeatMorph-Liner

> **Phigros 判定线编排、五维量化评测与舞台表演合成子工程** —— 为零基础用户提供纯音频起步的判定线舞台条件，直连主仓 3K / 6kv2 Stage 1 注入物理微振动与群对称视觉演出，同时内置编排小语言模型全栈微调基建。

---

## 核心三层架构

BeatMorph-Liner 将判定线问题拆解为因果清晰的三层，对主仓 `beatmorph/` 零侵入：

1. **Layer 1A — 工作线宏观编排（Note 前置，`eventLayers[0]`）**：结合波形+MERT 两阶段精测速（`bpm, offset_s`）与 75Hz MERT 曲式分割，生成 2–4 条满足人体工学流速（`speed ~ 10.0`）与可读性的工作判定线，供主仓 Stage 1 强度场模型作为条件模板。
2. **Layer 1B — 音符触发物理微振动（Note 后置，`eventLayers[1]`）**：利用主干训练 `track_dropout = 0.4` 的解耦性质，在 Stage 1 解码离散 Note 后，按落点精确叠加多押/Flick 法向冲击回弹与长空载出音预警微颤，100% 卡拍且末尾严格归零。
3. **Layer 2 — 群对称空线视觉表演（独立旁路合并）**：通过循环群 $C_m$、二面体群 $D_m$、对称菱形晶格与相位波宏原语展开，经**区间图贪心槽位池化（`reuse_line_slots=True`）**复用空闲槽位，并结合音符密度自动避让（Ducking）。

---

## 目录导航

```text
beatmorph-liner/
├── README.md                              # 本文件
├── pyproject.toml                         # 独立子包配置（依赖主仓 beatmorph）
├── docs/
│   ├── ROADMAP.md                         # 三步演进路线图与架构决策记录
│   ├── DSL_SPEC.md                        # 归一化坐标系、DSL 原语与群对称展开规范
│   ├── STEP1_CORPUS_SURVEY.md             # 200 谱时空对称群勘探与 50 谱反编译基准
│   ├── BENCHMARK_3K_E2E.md                # 3K Checkpoint《赴大荒》v0.1 -> v0.3 实测演进
│   ├── EVALUATION_STANDARD.md             # 五维量化制线评判标准与 12 曲留出六臂消融
│   └── LLM_INFRA.md                       # 编排小语言模型全栈基建与 CUDA SFT 先导报告
├── src/beatmorph_liner/
│   ├── dsl.py                             # ChoreographyProgram 与群宏 Pydantic Schema
│   ├── compiler.py                        # DSL -> JudgeLine 编译器（含槽位池化）
│   ├── vibration.py                       # Layer 1B 音符触发零漂移微振动器
│   ├── audio_tokens.py                    # 零先验两阶段测速与拍同步 SSM 词元提取
│   ├── hfsm.py                            # 曲式分割与 v0.3 定标 HFSM 编排器
│   ├── serializer.py                      # 紧凑 DSL 行式文本双向序列化器
│   ├── decompiler.py                      # Layer 1A 向量化+阶跃切分曲线反编译器
│   ├── symmetry.py                        # 时空对称群检测器 v2（含相位波与滑窗）
│   ├── eval.py                            # 五维量化制线评判指标与基准聚合器
│   ├── pipeline.py                        # 两阶段流水线与 NPB 避让组装
│   ├── inference.py                       # 3K Checkpoint 零先验推理与 Phira .pez 打包
│   ├── cli.py                             # 统一命令行入口（generate / decompile）
│   └── llm/                               # 编排小 LLM 全栈基建
│       ├── vocab.py                       # 871 词元结构化词表与容错状态机解码
│       ├── dataset.py                     # 多进程 SFT 分片构建与音画同步裁剪
│       ├── model.py                       # AudioChoreographyLM + HF PEFT LoRA 桥接器
│       ├── gates.py                       # G1 / G3 / G4 门禁与听觉零消融校验
│       └── train.py                       # SFT 余弦训练循环与门禁闭环
├── scripts/
│   ├── inspect_corpus_symmetry.py         # 200 谱时空对称群离线抽样勘探
│   ├── benchmark_decompiler.py            # 50 谱工作线曲线反编译压缩率与误差基准
│   ├── benchmark_3k_e2e.py                # 3K Checkpoint《赴大荒》单曲对比脚本
│   ├── run_llm_pilot.py                   # 真实语料 CUDA SFT 先导训练与门禁脚本
│   └── evaluate_liner_benchmark.py        # 全曲《赴大荒》+ 12 首留出谱 6 臂五维评测
└── tests/                                 # 18 项纯 CPU 单元测试
```

---

## 命令行快速使用

### 1. 纯音频/MERT 零先验生成完整 `.pez` 谱面

```powershell
$env:PYTHONPATH = "$PWD;$PWD\beatmorph-liner\src;D:\otherProject\BeatMorph\.venv\Lib\site-packages"
& "C:\Users\UnSultan\AppData\Roaming\uv\python\cpython-3.11-windows-x86_64-none\python.exe" `
    -m beatmorph_liner.cli generate `
    --feature D:\otherProject\BeatMorph\tests\e2e-val\feature\fudahuang.npz `
    --feature-meta D:\otherProject\BeatMorph\tests\e2e-val\feature\fudahaung.json `
    --audio D:\otherProject\BeatMorph\tests\e2e-val\audio\fudahuang.mp3 `
    --difficulty 15.3 --name "赴大荒" --composer "Unknown" `
    --out-dir outputs/liner_3k_fudahuang_v03
```

### 2. 运行 SFT 小语言模型先导实验与五维基准评测

```powershell
& $PY beatmorph-liner/scripts/run_llm_pilot.py --train-limit 240 --val-limit 40 --epochs 18
& $PY beatmorph-liner/scripts/evaluate_liner_benchmark.py --per-band 4 --clip-s 40.0
```

---

## 本地自检命令

```powershell
& "D:\otherProject\BeatMorph\.venv\Scripts\ruff.exe" check --no-cache beatmorph-liner
& "D:\otherProject\BeatMorph\.venv\Scripts\ruff.exe" format --check --no-cache beatmorph-liner

$env:PYTHONPATH = "$PWD;$PWD\beatmorph-liner\src;D:\otherProject\BeatMorph\.venv\Lib\site-packages"
& "C:\Users\UnSultan\AppData\Roaming\uv\python\cpython-3.11-windows-x86_64-none\python.exe" -m mypy --strict --cache-dir=outputs/.mypy_cache beatmorph-liner/src beatmorph-liner/tests beatmorph-liner/scripts
& "C:\Users\UnSultan\AppData\Roaming\uv\python\cpython-3.11-windows-x86_64-none\python.exe" -m pytest -p no:cacheprovider -o addopts="" beatmorph-liner/tests -v
```
