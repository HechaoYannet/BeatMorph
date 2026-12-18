# BeatMorph-Liner 编排小语言模型（LLM）微调全栈基建

> **阶段存档说明**：本文件记录早期 871 词元节拍域小模型基建（`beatmorph_liner.llm`）；最终收尾生产架构已升级为 `route_b/` 稀疏注意力轨迹模型 + `agent/` FSM 视觉编排 Agent + `finetune/` 低显存 `Q8_0` GGUF LoRA/RLVR 管线，详见 [`../README.md`](../README.md) 与 [`../../docs/architecture/03-liner-choreography.md`](../../docs/architecture/03-liner-choreography.md)。

> 状态：**Step 2/3 先导基建存档**
> 模块目录：[beatmorph_liner.llm](../src/beatmorph_liner/llm/__init__.py) ｜ 先导脚本：[run_llm_pilot.py](../scripts/run_llm_pilot.py) ｜ 单元测试：[test_llm_infra.py](../tests/test_llm_infra.py)

---

## 1. 总体架构与设计定位

为了平滑过渡从手写规则状态机（HFSM）到基于数据驱动的编排大模型，我们将离散结构化编排生成封装为与 `beatmorph-liner` DSL 严格同构的端到端工具链：

1. **结构化离散词表与容错状态机**（[vocab.py](../src/beatmorph_liner/llm/vocab.py)）：`ChoreographyTokenizer`（词表大小 **871**，时间增量严格由 `SUBDIVISIONS_PER_BEAT` 派生，位置 `[-1.5, 1.5]` 分 121 桶、旋转 `[-720°, 720°]` 分 289 桶、透明度 `[0, 1]` 分 21 桶、流速 `[0, 25]` 分 51 桶、全部 29 种 RPE 缓动 `EASING_FUNCS` 与 18 档定数条件 `<DIFF_01..18>`）。
   - `decode()` 内置**容错语法状态机**：任意截断、噪点或提前终止的采样序列，经容错解析后均可 100% 闭合为合法的 `ChoreographyProgram` 并通过 `compile_working_lines()` 编译，杜绝结构化解码崩盘。
   - `to_hf_added_tokens()` 可将全部结构化词元导出以扩充任意 HuggingFace LLM 词表。
2. **SFT 语料自动构建器**（[dataset.py](../src/beatmorph_liner/llm/dataset.py)）：`build_liner_sft_shards()` 直接从 `pairs_5800_v2.json` 读取真实谱面与离线 `1024`-dim MERT 缓存，经 `decompile_working_lines()` 反编译并用 `extract_beat_audio_tokens()` 提取拍同步特征（`audio_mert + 4 维动力学 kinematics`）。针对长曲超过上下文窗口的情况，采用**音画同步的节拍时间窗裁剪**（保留 top-3 核心工作线并在 `total_beats` / `128.0` / `80.0` 拍间匹配 `max_seq_len=1024`），确保音频帧与 DSL 片段时域严格对齐。
3. **双架构模型支持**（[model.py](../src/beatmorph_liner/llm/model.py)）：
   - **原生听觉交叉注意力小语言模型（`AudioChoreographyLM`）**：内置拍同步 MERT + Kinematics 编码器（LayerNorm + MLP + 正弦时间位置编码 + 自注意力混合）、因果自注意力 + 听觉记忆交叉注意力 + SwiGLU + 词表权重共享，支持纯离线 CPU/CUDA 高速训练与推理（`generate_program()`）。
   - **通用 HuggingFace + PEFT LoRA 桥接器（`HFChoreographyLoRABridge`）**：通过 `peft.get_peft_model()` 为任意开源 CausalLM（如 Qwen2.5-0.5B/1.5B 或 GPT2）注入 LoRA 低秩旁路，同时以自适应平均池化 + 双层 MLP `audio_prefix_proj` 将变长音频序列映射为固定长度软前缀（`n_prefix_tokens`），本地单元测试已验证使用内存级 `GPT2LMHeadModel` + `peft.LoraConfig` 的前向、反向梯度与自回归生成闭环。
4. **G1 / G3 / G4 训练门禁体系**（[gates.py](../src/beatmorph_liner/llm/gates.py) & [train.py](../src/beatmorph_liner/llm/train.py)）：
   - **G1 单批过拟合门禁**（`run_g1_overfit_gate`）：强制验证模型梯度通路与交叉熵收敛（`final_nll / init_nll <= 0.25`）。
   - **G3 常数基线与听觉消融门禁**（`run_g3_baseline_gate`）：校验 `val/ratio = val_nll / unigram_nll < 1.0`，同时计算将 `audio_mert` 与 `audio_kin` 全置零后的 `val/audio_zero_delta = audio_zero_nll - val_nll`，定量验证模型是否真正利用了音频条件而非纯背诵文本先验。
   - **G4 契约与编译闭环门禁**（`run_g4_contract_gate`）：断言词表与张量维度对齐、logits 无 NaN/Inf，并实测自回归采样解码结果可无报错编译。

---

## 2. 真实语料 SFT 先导实验实测（CUDA）

运行命令（`NVIDIA GeForce RTX 5070 Laptop GPU`，`train=240` / `val=40` 抽样，`epochs=18`）：

```powershell
& $PY beatmorph-liner/scripts/run_llm_pilot.py --train-limit 240 --val-limit 40 --epochs 18 --batch-size 8 --workers 8
```

产物落盘于 `outputs/liner_sft_pilot/`（`pilot_summary.json`）：

| 指标 | 实测数值 | 说明 / 门槛 |
| :--- | --: | :--- |
| SFT 过滤后有效样本（Train / Val） | **159** / **30** | `max_pos_err_rpe <= 55.0`，`max_seq_len <= 1024`，`max_working_lines <= 3` |
| 模型参数量 / 架构 | **2,913,736** (`2.91M`) | `d_model=192, n_heads=6, n_layers=4`，输入 `1024`-dim MERT + `4`-dim kin |
| CUDA 训练耗时 / 峰值显存 | **30.15 s** / **1,141.05 MiB** | `18 epochs`，余弦退火 |
| **G1 单批过拟合门禁** | **PASSED** (`6.7628 -> 0.2769`, ratio=`0.0409`) | 远低于门槛 `0.25`（`g1_steps=160`） |
| **G3 最优验证交叉熵** (`epoch=17`) | **1.3898** nats/token | 一元经验常数基线 `val_unigram_nll = 3.6134` |
| **G3 `val/ratio`** | **0.3846** | 远低于门槛 `1.0`（对比常数基线降低 `61.5%` NLL） |
| **听觉因果依赖度 `val/audio_zero_delta`** | **+0.3093** nats/token (`1.3898 -> 1.6991`) | 抹除音频特征导致验证 NLL 显著恶化，证明交叉注意力切实有效 |
| **G4 契约与编译闭环门禁** | **PASSED** | 验证集首样本生成 `177` tokens → 解码 `3` 条工作线 + `4` 曲式段并成功编译 |

---

## 3. 存疑清单（Open Questions & Limitations）

1. **当前先导规模仅使用 `159` 训练谱与 `2.91M` 模型**：全库 `pairs_5800_v2.json` 含 `5,400` 训练样本；扩展到全库 + 使用 `HFChoreographyLoRABridge` 挂载 `0.5B–1.5B` 预训练底座模型预期可进一步压低 `val_nll` 并提升对长曲 4–6 线编排的表征力，目前受限于本地 `8 GiB` 显存仅验证了 `GPT2LMHeadModel` + `peft` 的内存级桥接单测，尚未拉取大体积开源权重实训。
2. **`ChoreographyTokenizer` 当前仅覆盖 Layer 1A 与 `sections`**：Layer 2 群对称表演宏（`CyclicGroupMacro` / `LatticeGridMacro` / `PhaseWaveMacro`）在当前 `Arm-4` 推理中仍借助 `hfsm_ref` 对齐段落配发，Layer 2 宏序列的独立 SFT 词表扩展与全曲联动微调留待后续接入。
3. **长曲（`> 128` 拍）的训练切片偏置**：为适配 `max_seq_len=1024`（`~36.7%` 原始长度超过 `1024` 需回退到 `[0, 128]` / `[0, 80]` 拍前缀窗口），当前训练分片偏重曲目开篇前两分钟的句式演化；后续可升级为随机起拍滑动窗口切片以覆盖中后段高潮段落。
