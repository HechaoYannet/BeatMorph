# BeatMorph-Liner 技术路线图与架构决策

> 状态：**Step 1 v0.3 流水线、五维量化评测基准与 Step 2/3 小语言模型基建已全部落地并完成 CUDA 实测**（分支 `feat/liner-choreography`）

---

## 1. 核心问题与三层因果拆解

零基础用户仅能提供音频（MP3/WAV）与期望难度，而主仓 6kv2 强度场模型依赖判定线事件轨作为舞台上下文。同时，Phigros 的舞台表现由两类性质截然不同的判定线共同构成：

| 层次 | 角色 | 因果时机 | RPE 存储落点 | 关键运动特征 |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1A** | 工作判定线宏观机位编排 | **Note 之前**（Stage 1 条件） | `eventLayers[0]` | 线条少（实测清洗归并后中位 `4.0` 条/谱）、幅度克制、结构规律，须满足 `alpha > 0` 与可读流速（`speed ~ 10.0`） |
| **Layer 1B** | 音符触发微振动与出音预警 | **Note 之后**（后置物理叠加） | `eventLayers[1]` | 依赖精确落点拍数、坐标与 `side`；末尾必须严格归 `0.0`，利用跨层线性求和零漂移叠加 |
| **Layer 2** | 无可判定音符的舞台表演线 | **Note 之后/并行**（独立旁路） | 独立 `JudgeLine`（`is_cover=0`） | 全库占比 `87.83%`（归并后）、持续时间长、幅度大、强空间与时间对称；直接逐线连续回归会触发 100% 梯度冲突与几何破相 |

---

## 2. 三步演进路线与当前交付状态

### Step 1：确定性编译器 + 物理微振动 + 3K 零先验闭环 v0.3 + 五维评测基准（✅ 已完成）

- **已落地交付物**：
  1. [dsl.py](../src/beatmorph_liner/dsl.py) / [compiler.py](../src/beatmorph_liner/compiler.py)：归一化工作线与三类群宏编译器；v0.3 新增**区间图贪心槽位池化（`reuse_line_slots=True`）**，在不重叠隐身间隙重用表演线槽位，将单曲表演线从 `258` 条压至 **`12` 条**。
  2. [vibration.py](../src/beatmorph_liner/vibration.py)：Layer 1B 音符触发零漂移微振动器。
  3. [audio_tokens.py](../src/beatmorph_liner/audio_tokens.py) & [hfsm.py](../src/beatmorph_liner/hfsm.py)：v0.3 升级两阶段精测速（《赴大荒》`166.5 -> 165.0 BPM`，相对误差 `0.61%`），并修复 working line `speed=1.0 -> 10.0` 流速定标、2 拍预淡入与段落衔接平滑。
  4. [pipeline.py](../src/beatmorph_liner/pipeline.py) / [inference.py](../src/beatmorph_liner/inference.py) / [cli.py](../src/beatmorph_liner/cli.py)：零先验 `.pez` 生成闭环，支持局部/全曲、震动与槽位池化消融开关。
  5. [eval.py](../src/beatmorph_liner/eval.py) & [evaluate_liner_benchmark.py](../scripts/evaluate_liner_benchmark.py)：**五维量化制线评判基准**，在全曲《赴大荒》（综合分 **`88.92`** vs v0.1 `60.72`）与 `12` 首未见 `test` 分层曲目（综合分均值 **`88.74`** vs Static `62.49` / v0.1 `71.93`）上实证有效。

### Step 2：Layer 1A 工作线宏观编排小 LLM 基建与先导实验（✅ 基建与先导已验证，待全库扩规模）

- **已落地交付物**：
  1. [decompiler.py](../src/beatmorph_liner/decompiler.py) & [serializer.py](../src/beatmorph_liner/serializer.py)：v0.3 向量化世界轨采样 + 阶跃断点硬切分，将 50 谱反编译 p95 位置误差从 `1,189.18 px` 压降至 **`257.08 px`**（`-78.4%`）。
  2. [llm/vocab.py](../src/beatmorph_liner/llm/vocab.py)：**871 词元**结构化编排分词器与**容错语法状态机**，保证任意截断/噪点序列都能严格单调非重叠编译。
  3. [llm/dataset.py](../src/beatmorph_liner/llm/dataset.py)：多进程 SFT 分片构建器与同步节拍时间窗裁剪，实测处理 `1024`-dim MERT + `4`-dim 拍动力学特征。
  4. [llm/model.py](../src/beatmorph_liner/llm/model.py)、[llm/gates.py](../src/beatmorph_liner/llm/gates.py)、[llm/train.py](../src/beatmorph_liner/llm/train.py)：原生听觉交叉注意力小语言模型 `AudioChoreographyLM` + `HuggingFace / PEFT LoRA` 软听觉前缀桥接器 `HFChoreographyLoRABridge`，完整接入 **G1 / G3 / G4** 门禁并在 CUDA 上完成 `159` 训练谱 / `30` 验证谱先导实验（`val_ratio=0.3846`, `val/audio_zero_delta=+0.3093`）。
- **下一步扩规模方向**：增加可见性/透明度解码保护约束，在 `pairs_5800_v2.json` 全量 `5,400` 训练谱上扩规模，并通过 `HFChoreographyLoRABridge` 对接 `0.5B–1.5B` 开源基座权重。

### Step 3：Layer 2 群对称反编译与多模态表演导演 LLM（前置勘探与词表骨架已就绪）

- 基于 `symmetry.py` v2（16 拍局部滑窗 + 相位延迟波 + 旋转/晶格/镜像检测）开展全库装饰线时空群宏反编译；将 Layer 2 宏原语并入 `ChoreographyTokenizer`，实现工作线与群对称表演的一体化神经生成。

---

## 3. 工程红线与主仓隔离原则

1. 严禁修改主仓 `beatmorph/` 与根 `pyproject.toml` 任何现有代码与契约；
2. 物理常量（舞台宽高、透明度上界、拍细分、MERT 帧率）唯一引用 `beatmorph.core.contracts`；
3. 秒 ↔ 拍（`tau`）换算唯一调用 `beatmorph.field.grid`，量化至 `Beat` 唯一调用 `beatmorph.io.formats.rpejson.writer.beat_from_tau`；
4. 所有库代码通过 `ruff`、`mypy --strict` 与纯 CPU 契约单测，且不触发主仓 `test_derive.py` / `test_source_guards.py`。
