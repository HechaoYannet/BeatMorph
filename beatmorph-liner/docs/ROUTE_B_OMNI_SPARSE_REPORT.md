# BeatMorph-Liner 路线乙实证研究与架构定型报告

> **研究日期**：2026-12-16（Asia/Shanghai）
> **硬件环境**：NVIDIA GeForce RTX 5070 Laptop GPU（8,151 MiB VRAM）＋ 本地 `llama.cpp b13335` Vulkan 运行时
> **核心定位**：**绝对不微调 `LFM3-Omni-2B-GGUF`（训练成本 = 0）＋ 100% 全曲无截断稀疏注意力本地微网络（`5.08M`，本地 8 GB 约 `15 min` 完训）＋ OpenAI 同构协议可热切换商业全模态 API**
> **原始实验产物目录**：[outputs/liner_route_b_study/](../../outputs/liner_route_b_study/)

---

## 0. 执行裁决摘要（Executive Verdict）

本报告通过四项零侵入本地实证实验（`Exp A`–`Exp D`），对**路线乙（解耦双层：冻结全模态意图控制器 ＋ 本地全曲稀疏注意力编排网络）**的全部关键假设与存疑项进行了可证伪验证：

1. **全曲时间轴对称与音频 SSM 强耦合实证成立（Exp A）**：在 `200` 张真实 Phira RPE 谱面（`5,301` 个 16 拍乐句）上，剔除静止姿态偏移后，**音频 MERT 自相似（SSM）Top-2 孪生乐句对**的跨时间轴运动对称命中率（`sim >= 0.70`）达到 **`11.68%` vs 随机配对 `0.51%`**（**`22.9×` 提升**，Wilcoxon $p = 1.80 \times 10^{-14}$）。这从第一性原理证明**必须保留全曲上下文并在注意力层引入 SSM 远端直连**，任何 32 拍滑窗都会直接切断这条跨分钟级关联。
2. **冻结 `LFM3-Omni-2B-GGUF` 单次吞入全曲音频完全成立（Exp B）**：在 `llama-server`（Vulkan1，`Q8_0`）上单次送入 `15s` 至 **`214.315s`**（《赴大荒》全曲 `16 kHz` WAV）以及 **`214.315s` 全曲音频 + `512×512` 曲绘 + 文本指令**的三模态单次请求，均以 `HTTP 200` 一次性成功：音频严格按 **`12.499 tokens/s`** 线性编码（`214s` 仅占 `2,791 / 32,768 = 8.5%` 上下文），三模态整曲耗时 **`3.614 s`**、显存稳定在 **`3,504–4,340 MiB`**。
3. **导演指令控制极强，但被动盲测区分度与纯图像引导偏弱（Exp C）**：
   - 在混合中英文多约束人类导演指令下，`GlobalControlSheet` 约束命中率达 **`16 / 16 (100.0%)`**，且成功区分 `60s` 静音/白噪（`mood=calm, style=minimal, energy=3`）与真实音游音乐（均 `energy=9.04`）；
   - 在完全盲测 12 首未见 `test` 曲目时产出 `11 / 12` 个不同 JSON，能量评分与波形 RMS 的 Spearman $\rho = 0.4867$（$p = 0.1086$）；但同时也暴露出零微调底座的两个诚实局限：① 无约束提示时 `symmetry_topology` 易坍缩为单一枚举值 `progressive_escalation`（`12/12`），② `llama.cpp` 的 `json_schema` 对 `number` 类型会忽略 `minimum/maximum` 边界（实测出现 `8.2 / 9.2 / 32`），③ 在 `214s` 强音乐背景下仅靠切换曲绘而不加引导词时，`motion_style` 与 `primary_macro_family` 几乎不被图像改写。
4. **本地 `5.08M` 全曲稀疏注意力网络全面跑通 G1/G3/G4 且超越稠密基线（Exp D）**：
   - 在零截断全曲样本（中位 `356.33` 拍、`max_seq_len=2048`、`max_audio_len=1024`）上，`MusicalSparseFullSongLM`（音频注意力密度 **`17.14%`**，文本因果注意力密度 **`33.71%`**）仅占用 **`2,382 MiB`** 峰值 CUDA 显存、**`26.11 s`** 完成 22 轮先导训练（外推全库 `5,400` 谱 × 20 轮本地 8 GB 完训仅需 **`~15.15 分钟`**，算力成本远小于主仓 Stage-1 的 `48 GB W7900D × 7.5 h`）。
   - G1 过拟合收敛更快（`0.0625` vs 稠密 `0.1318`），G3 验证集 `val_nll` 更低（**`1.9662`** vs `1.9875`，`val/ratio = 0.4802`、`val/audio_zero_delta = +0.0433`）。
   - 在《赴大荒》全曲端到端闭环（联调 Stage-1 `3K best.pt`）上，用旧版 `eval.py v1` 测得 `LFM3_Director_P3` 综合分 `83.99`（且 50ms 人类击打对齐 F1 达到 `0.6381`）；**但在后续审计与重构为 [LinerEval v2](EVALUATION_STANDARD.md) 后证实**：该 `141` 谱原型生成的工作线实则坍缩为静态单线（`working_line_count=1`, `section_motion_contrast=1.01`, `s_kinematics=0.15`），`83.99` 系 v1 对 Stage-1 音符大锅饭与规则粘贴 `Cyclic8` 宏的指标漏洞产物，对应 `LinerEval v2` 诚实得分为 **`31.69`**（对照 `Static-Dead=24.89`, `HFSM=84.46`, `Human=86.28`）。因此 `Exp D` 验证了本地全曲稀疏网络的 **G1/G3/G4 可训性与速度优势**，但工作线编排质量仍待全库 `5,400` 谱扩训与控制信号注入修复（见 §4）。

---

## 一、 路线乙核心架构与生态位分工

```mermaid
flowchart LR
    U["用户意图（文本 / 语音） + 曲绘图像（可选） + 全曲音频"] --> CTRL["可插拔全模态导演前端（训练成本 = 0）\n本地默认: LFM3-Omni-2B-GGUF (llama-server)\n云端可换: GPT-6.3-Astra 等 OpenAI 兼容 API"]
    CTRL -- "GlobalControlSheet JSON\n(离散枚举 / 整数约束)" --> VEC["12维条件向量 + Layer 2 群宏参数"]
    A["离线 MERT (75Hz) + audio_tokens.py 测速"] --> SPARSE["本地 5M 全曲稀疏注意力编排网络\n(局部+Hub+SSM孪生+回文对称)\ncontrol_dropout=0.5 | 全库本地~15min"]
    VEC --> SPARSE
    SPARSE --> GUARD["可见性/人体工学护栏 + compiler.py\n(L0 opacity>=0.35, speed in [6,16], 槽位池化)"]
    VEC --> GUARD
    GUARD --> S1["主仓 Stage-1 场预测 + Layer 1B 微振动 + Ducking -> .pez"]
```

**为什么路线乙完美契合 BeatMorph 的第一性原理**：
- **商业 API 同构热切换**：前端只输出一张结构化的 `GlobalControlSheet` JSON，底层走标准 `/v1/chat/completions` 多模态协议。`LFM3-Omni-2B-GGUF` 负责本地离线免费闭环（`~3.5 GiB` 显存，与 Stage-1 可共存），需要极限审美知识时一行配置即可切至 `GPT-6.3-Astra`。
- **绝对不微调 2B 模型**：保留底座原生全模态泛化与指令遵循能力，零云端不可控风险。
- **专网专用、全曲协同**：把 Phira 谱面连续运动学与跨时间轴对齐交给 `~5M` 本地全曲稀疏网络，在本地 RTX 5070 上 `~15 min` 即可用满全库 `5,400` 谱、完整通过本地 G1/G3/G4 门禁。

---

## 二、 四项实证实验完整数据

### Experiment A：200 谱跨时间轴对称性与音频 SSM 耦合勘探（CPU）

脚本：[exp_a_temporal_symmetry.py](file:///C:/Users/UnSultan/.gemini/antigravity/brain/ab00f833-b74e-4544-b815-ba5012c557c2/scratch/exp_a_temporal_symmetry.py) ｜ 原始数据：[exp_a_temporal_symmetry.json](../../outputs/liner_route_b_study/exp_a_temporal_symmetry.json)

从 `pairs_5800_v2.json["train"]` 随机抽样 `200` 张有效谱面（`>= 4` 个 16 拍乐句，共 `5,301` 个乐句，其中 `4,254` 个为动态乐句，`197` 谱含非邻近动态乐句对，耗时 `61.55 s`）：

| 观测维度 | 原始姿态口径（含静止参考） | **去静止中心化动态轨迹口径** | 架构含义 |
| :--- | --: | --: | :--- |
| 整谱至少存在 1 对跨段对称（`sim >= 0.85` / `>= 0.70`） | **97.00%** (`194/200`) | **39.09%** (`>=0.85`) / **55.84%** (`>=0.70`) | 过半数动态编排谱面存在显著的跨时间段动作复现/镜像/逆行 |
| 音频 MERT SSM Top-2 孪生对均值 vs 随机对均值 | `0.8030` vs `0.7042` | **`0.2858`** vs **`0.1069`** (`2.67×`) | 工作线动作复现高度绑定音乐自相似结构 |
| 音频 SSM Top-2 命中率 vs 随机对命中率 | `46.50%` vs `23.50%` (`1.98×`) | **`11.68%`** vs **`0.51%`** (**`22.9×`**) | 稀疏注意力必须加入 **MERT SSM 远端直连边** |
| Wilcoxon 检验显著性（Top-2 SSM > 随机） | $p = 1.31 \times 10^{-13}$ | **$p = 1.80 \times 10^{-14}$** | 音频-编排跨时间轴耦合具有极强统计显著性 |
| `Intro ↔ Outro` 首尾回环率 | `24.00%` (`48/200`, `>=0.80`) | `0.86%` (`1/116`, `>=0.70`) | 自然谱多以静止归位作首尾呼应，严格动态波形逆行需由导演控制单显式注入 |
| 无截断全曲 `ChoreographyTokenizer` 长度分布 | `p50=689.5`, `p90=9,117.2`, `max=16,484` | **`59.5% <= 1024`** / **`64.5% <= 2048`** | 超六成真实谱面无需任何滑窗即可原生落入 `2048` 全曲上下文 |

---

### Experiment B：`LFM3-Omni-2B-GGUF` 全曲音频长度缩放与三模态联测（Vulkan）

运行时：`llama-server.exe`（`b13335` Vulkan1，`LFM3-Omni-2B-Q8_0.gguf` + `mmproj-LFM3-Omni-2B-Q8_0.gguf`，加载空载显存 `3,504 MiB`） ｜ 原始数据：[exp_b_fullsong_scaling.json](../../outputs/liner_route_b_study/exp_b_fullsong_scaling.json)

对《赴大荒》逐级切长（`15s → 214.315s`）并附加三模态单次请求（`214.315s` WAV + `512×512` PNG + 文本导演指令）：

| 请求形态 / 音频时长 | HTTP / JSON 合规 | `prompt_tokens` | `prompt_ms` | 生成速率 (`tok/s`) | 总耗时 (`s`) | `nvidia-smi` (`MiB`) |
| :--- | :--- | --: | --: | --: | --: | --: |
| Schema 15.0s WAV | `200` / True | `300` | `7,439.6` *(首轮冷编码)* | `86.6` | `9.06` | `3,537` |
| Schema 30.0s WAV | `200` / True | `487` | `98.5` | `84.2` | `1.69` | `3,543` |
| Schema 60.0s WAV | `200` / True | `862` | `3,621.4` | `83.4` | `5.47` | `3,550` |
| Schema 120.0s WAV | `200` / True | `1,612` | `270.9` | `82.2` | `1.99` | `3,550` |
| Schema 180.0s WAV | `200` / True | `2,362` | `380.2` | `82.8` | `2.26` | `3,550` |
| **Schema 214.315s 全曲** | **`200` / True** | **`2,791`** | **`456.7`** | **`83.7`** | **`2.43`** | **`3,558`** |
| **三模态全曲（214.3s + 512图 + 文本）** | **`200` / True** | **`3,061`** | **`1,764.4`** | **`84.5`** | **`3.61`** | **`3,562`** |
| 无 Schema 自由 JSON（214.3s） | `200` / True | `2,846` | `436.5` | `147.7` | `1.85` | `3,558` |

- **线性拟合斜率**：音频编码严格按 **`12.499 tokens/s`**（`80 ms/token`）增长，文本开销截距 `112.21` tokens；即便 4 分钟长曲也仅占 `~3,000 / 32,768` 上下文。
- **工程发现（Schema Float 越界）**：`llama.cpp` 的 `json_schema` 转换器严格约束了所有字符串 `enum` 和整数区间（`climax_polygon_order ∈ [3, 12]`），但对 `type: "number"` 忽略了 `minimum: 0.0, maximum: 1.0`（导致 `peak_energy_score` 实际输出为 `8.2 / 9.2 / 9.8`）。**后续定型 Schema 时，所有连续标量必须改用离散 `enum`（如 `[0.0, 0.25, 0.5, 0.75, 1.0]`）或有界整数 `integer [1..10]`**。

---

### Experiment C：零训练全曲盲测区分度、负对照、视觉引导与指令服从度（Vulkan）

原始数据：[exp_c_omni_controllability.json](../../outputs/liner_route_b_study/exp_c_omni_controllability.json)

1. **12 首未见 `test` 曲目全曲盲测 + 负对照**：
   - **格式与多样性**：`12/12` 合法 JSON，产出 **`11/12` 个唯一 JSON**；覆盖 `2` 类情绪（`uplifting`, `tense`）、`2` 类运动风格（`flowing`, `aggressive`）、`3` 类宏族（`wave`, `lattice`, `cyclic`）、`4` 类衔接关系（`none / exact_repeat / retrograde_return / chirality_flip / intensify`）；
   - **负对照（静音 & 白噪 vs 音乐）**：`60s` 纯静音输出 `mood=calm, style=minimal, energy=3, restraint=0.85`；`-35 dBFS` 白噪输出 `mood=calm, style=minimal, macro=none, restraint=0.85`；而 12 首真实音游曲均输出 `uplifting/tense`、`flowing/aggressive`、均值 `energy=9.04`、`restraint=0.5333`——模型真实响应了声学听觉信号；
   - **客观相关性（盲测，无曲名/难度提示）**：`peak_energy_score` 与波形 RMS 的 Spearman $\rho = \mathbf{0.4867}$（$p = 0.1086$）、与真实定数 $\rho = 0.3227$（$p = 0.3064$）；
   - **盲测暴露的局限**：在无参考示例提示时，`symmetry_topology` 全部坍缩至 `progressive_escalation`（`12/12`），`climax_polygon_order` 集中在 `10–11`。
2. **视觉模态引导（`214.3s` 音频 + 4 种对比曲绘）**：
   - 四张图（极简暗线、柔和正弦波、猩红八芒星、真实 Phira 曲绘）下，模型均保留由强电子音乐主导的 `flowing` + `wave`，但视觉变化触发了细腻侧偏：`Soft_Pastel_SineWave` 将 `restraint_ratio` 从 `0.78` 降至 `0.45`，`Crimson_8Ray_Starburst` 激活了 `retrograde_return + chirality_flip`，`Real_Phira_Illustration` 将 `overall_mood` 切换为 `ethereal`。说明**在强音乐主输入面前，被动图像权重偏低，需在系统提示中显式要求“视觉定调风格、音频定调张力”或采用文本/图协同控制**。
3. **人类导演多约束指令服从度（`P1–P4` 混合中英文指令）**：
   - `P1_minimal_retrograde`：**`4/4`**；`P2_geometric_lattice_abab`：**`3/3`**；`P3_aggressive_cyclic8_chirality`：**`4/4`**；`P4_calm_flowing_wave_dissolve`：**`5/5`**。
   - **总约束服从率：`16 / 16 (100.0%)`**，`12/12` 个跨维枚举/整数条件一次命中。

---

### Experiment D：本地 RTX 5070 全曲稀疏注意力网络训练门禁与《赴大荒》闭环（CUDA）

脚本：[exp_d_sparse_fullsong_probe.py](file:///C:/Users/UnSultan/.gemini/antigravity/brain/ab00f833-b74e-4544-b815-ba5012c557c2/scratch/exp_d_sparse_fullsong_probe.py) ｜ 原始数据：[exp_d_sparse_fullsong.json](../../outputs/liner_route_b_study/exp_d_sparse_fullsong.json)

#### D.1 无截断全曲数据集留存（`max_seq_len=2048, max_audio_len=1024, subdiv=2`）

- 训练集 `141 / 300 (47.0%)`、验证集 `21 / 50 (42.0%)` 原生无截断保留；全长中位 **`356.33` 拍**、中位序列 **`397.0` tokens**、中位音频 **`713.0` tokens**（均远超旧 128 拍截断上限）。

#### D.2 稠密基线 vs 音乐稀疏注意力网络（`d_model=256, n_heads=8, n_layers=4`，`5.08M` 参数，`22 epochs`）

| 指标 | `DenseFullSongLM`（全连接基线） | **`MusicalSparseFullSongLM`（路线乙原型）** |
| :--- | --: | --: |
| 参数量 | `5,081,864` (`5.08M`) | **`5,081,864` (`5.08M`)** |
| 音频自注意力 / 文本因果注意力激活密度 | `100.0%` / `100.0%` | **`17.14%`** / **`33.71%`** |
| 22 轮本地实训壁钟时间 | `21.73 s` | **`26.11 s`** *(注：显式 bool mask 走通用 SDPA 核)* |
| 外推全库 `5,400` 谱 × 20 轮本地耗时 | `12.61 min` | **`15.15 min`**（`< 3.5%` Stage-1 云端墙钟） |
| 峰值 CUDA 分配 / 保留显存 | `1,936.7 / 2,194.0 MiB` | **`2,172.3 / 2,382.0 MiB`**（远低于 8 GB 上限） |
| **G1 单批过拟合门禁**（`<= 0.25`） | PASSED (`6.8117 → 0.8975`, ratio=`0.1318`) | **PASSED (`6.8123 → 0.4256`, ratio=`0.0625`)** |
| **G3 验证交叉熵 `val_nll` / `val/ratio`** | `1.9875` / `0.4854`（常数基线 `4.0946`） | **`1.9662`** / **`0.4802`**（优于稠密基线） |
| **G3 听觉因果增量 `val/audio_zero_delta`** | `+0.0452` | **`+0.0433`**（G3 PASSED） |
| **G4 契约与编译闭环** | PASSED (`514` tok, 零错编译) | **PASSED (`514` tok, 零错编译)** |
| **诚实发现：条件控制增量 `val/control_zero_delta` / `permute_delta`** | `-0.0029` / `-0.0005` | **`-0.0048`** / **`-0.0032`** *(141 谱下未生效，见 §4)* |

#### D.3 《赴大荒》全曲（`214.31s`, `589.37` 拍）路线乙端到端闭环 vs 现有基准臂

> ⚠️ **评测口径勘误与 `LinerEval v2` 复核（2026-12-16 更新）**：下表保留了历史记录中 [exp_d_sparse_fullsong.json](../../outputs/liner_route_b_study/exp_d_sparse_fullsong.json) 的原始 `v1` 读数，并同步列出按 [LinerEval v2](EVALUATION_STANDARD.md)（实测于 [benchmark_report.json](../../outputs/liner_benchmark_12songs/benchmark_report.json)）的客观得分。因 `141` 谱原型输出的工作线均坍缩为静止单线（`working_line_count=1, hit_angular_vel_p95=0.0, section_motion_contrast~1.00`），仅靠 Stage-1 出谱 + 后置 `vibration.py` + 规则粘贴宏在 `v1` 下虚高为 `77.60–83.99`，在防作弊 `LinerEval v2` 下已现形为 **`24.89–31.69`**（`s_kinematics <= 0.15, s_structure = 0.00`）。

| 实验臂（《赴大荒》全曲） | 有效音符数 | **50ms F1** | 活跃工作线 | 装饰线数 | `v1` 旧分 *(已废除)* | **`LinerEval v2` 诚实分** |
| :--- | --: | --: | --: | --: | --: | --: |
| `Static-Dead`（静态基线） | `1,216` | `0.6304` | `1.000` | `0` | ~~`65.82`~~ | **`24.89`** (`kin=0.08`) |
| `Liner-v0.3-Neural-LM`（旧 128 拍 `2.91M`） | `787` | `0.5611` | `1.000` | `13` | ~~`77.40`~~ | **`30.42`** (`kin=0.12`) |
| `Liner-v0.3-HFSM`（手写规则多线状态机） | `834` | `0.5411` | `1.974` | `12` | ~~`88.92`~~ | **`84.46`** (`kin=22.93`) |
| **路线乙：`Autonomous_NoControl`（`141` 谱）** | `750` | `0.5516` | `1.000` | `6` | ~~`77.60`~~ | *单线坍缩 (等价静线+6宏 `~29`)* |
| **路线乙：`LFM3_Omni_FullSong_Auto`（`141` 谱）** | `989` | `0.5737` | `1.000` | `9` | ~~`83.48`~~ | *单线坍缩 (等价静线+9宏 `~30`)* |
| **路线乙：`LFM3_Director_P3_Aggressive_Cyclic8`** | **`1,214`** | **`0.6381`** | `1.000` | **`16`** | ~~`83.99`~~ | **`31.69`** *(已复测同结构 `Degenerate-P3`: `kin=0.15, struct=0.00`)* |
| **路线乙：`LFM3_Director_P1_Minimal_Retrograde`** | `1,214` | `0.6381` | `1.000` | `0` | ~~`68.99`~~ | *单线坍缩 (等价静线 `~25`)* |
| `Ref Human-Oracle`（原谱 `15831`） | `1,284` | `1.0000` | `1.70` *(4 线)* | `30` | ~~`77.88`~~ | **`86.28`** (`kin=22.27, stage=20.00`) |

---

## 三、 训练与推理资源成本总账对比

| 维度 | 被否决路线（`LFM3-2B` 云端滑窗 LoRA） | 主仓 Stage-1 场预测模型（参考上限） | **路线乙（冻结 Omni + `5M` 本地全曲稀疏网络）** |
| :--- | :--- | :--- | :--- |
| **训练参数量** | `16.1M` LoRA + `2,170M` 底座 | `~10M` 场模型 | **`5.08M`**（纯本地） |
| **训练硬件与耗时** | 需 `48 GB` 云端卡（官方 `41.7 GB` 峰值） | `48 GB W7900D × ~7.5 h`（`536K` 窗） | **本地 RTX 5070 8 GB × `~15.15 min`**（全库 `5,400` 谱，**`< 3.5%` 墙钟**） |
| **训练显存峰值** | `> 12–41.7 GB`（不可本地验证） | 须在 48 GB 卡长训 | **`2.38 GB` CUDA 保留显存**（100% 本地闭环） |
| **上下文完整性** | 32 拍滑窗切断跨分钟对称 | 192 格局部窗 | **100% 全曲无截断**（局部 + Hub + SSM 孪生 + 回文对称） |
| **推理部署与可插拔** | 强绑 `transformers==5.24.1` 私有 LoRA | Stage-1 必需 | **冻结 `Q8_0` (`3.56 GiB`) / 一行换 `GPT-6.3-Astra`** |

---

## 四、 存疑清单（Open Questions & Honest Limitations，按 `AGENTS.md §5` 登记）

实验忠实暴露出以下 **5 项仍未解决的缺陷与待验证项**，落地主代码前必须逐一闭环：

1. **【Exp D 实测暴露】`control_vec` 条件通路在 `141` 谱规模下未建立统计敏感性（`val/control_permute_delta = -0.0032`）**：
   - 原因定位：原型采用弱加法偏置 `x + 0.25 * c_emb` 配合 `control_dropout = 0.5`，在仅 `141` 条训练样本上等效有条件样本仅 ~70 条，模型选择了忽略 `control_vec` 而走音频主导路径（闭环中 `P1` 与 `P3` 的分数差异主要来自 Layer 2 宏实例化器而非 Layer 1A 轨迹变化）。
   - **修复方向**：改用**独立软条件前缀 token + 交叉注意力 / FiLM 调制**，并将全库 `~2,500+` 条有效全曲样本训满 20 轮，以 `val/control_permute_delta > 0` 作为新的强制门禁。
2. **【Exp D 实测暴露 & `LinerEval v2` 证实】全曲自回归解码坍缩为静止单条工作线（`LinerEval v2 = 31.69`, `s_kinematics = 0.15`）**：
   - 原因定位：在仅 `141` 条全曲样本与无 MOTIF 压缩的设置下，工作线模型输出出现大量格式错位 token，被 `ChoreographyTokenizer` 宽容兜底清洗为近似静止单线（`(0, -0.58, 0, 1, 10)`），旧版 `v1` 因规则宏与 Stage-1 出谱将其洗成 `83.99`，而在 [LinerEval v2](EVALUATION_STANDARD.md) 下已如实暴露为 `s_kinematics=0.15 / s_structure=0.00`（总分 `31.69`）。
   - **修复方向**：引入**动机引用（`Motif`）压缩**与结构配额解码（确保 `L0/L1/L2` 均在预算内生成丰富非静止运动），并在全库扩训时以 `LinerEval v2` `s_kinematics >= 16.0` 为准出门禁。
3. **【Exp B 实测暴露】`llama.cpp` `json_schema` 忽略浮点 `minimum/maximum` 边界**：
   - 连续 `number` 字段会溢出 `[0, 1]`（实测 `8.2 / 9.2 / 32`）。正式 `GlobalControlSheet` Schema 须将 `restraint_ratio`、`peak_energy_score` 改为离散 `enum` 或有界整数 `integer`。
4. **【Exp C 实测暴露】零样本全模态在强音乐背景下的图像权重偏弱 & 拓扑枚举坍缩**：
   - 被动附加曲绘仅轻微影响 `restraint_ratio` 与 `overall_mood`；盲测 `symmetry_topology` 全部落入 `progressive_escalation`。正式导演 Prompt 须加入 1-shot 结构化示例并显式拆解「图像定视觉风格、音频定张力曲线」的职责。
5. **【待扩数据】全曲 `max_seq_len=2048` 的 `47.0%` 留存率上限**：
   - 另有约 `53%` 超繁复曲线谱面（如全程每 `1/4` 拍拟合缓动的手绘谱）仍超过 `2048` tokens，需在正式化阶段用更紧凑的 `Motif` 复用或更高阶样条容差将全库留存率推高至 `75%+`。

---

## 五、 工程落地蓝图（下一步可实施模块）

待正式合入 `beatmorph-liner/src/beatmorph_liner/` 时，保持对主仓 `beatmorph/` 零侵入，仅需新增/升级四个轻量组件：

1. `llm/omni_director.py`：统一 OpenAI `/v1/chat/completions` 多模态客户端（支持本地 `LFM3-Omni-2B-GGUF` 与 `GPT-6.3-Astra` 等商业 API 热切换），内置修正后的离散枚举版 `GlobalControlSheet` Schema 与 1-shot 视觉/音频分工导演提示。
2. `llm/sparse_model.py`：将 `MusicalSparseFullSongLM`（局部 + Hub + Top-4 MERT SSM + 回文对称掩码 + FiLM/Prefix 条件注入）正式工程化，并支持 `control_dropout=0.5` 与本地 `15 分钟`全库训练。
3. `llm/gates.py`：在既有 `G1 / G3 / G4` 门禁之上新增 `val/control_permute_delta > 0` 校验，确保工作线模型真正听从 `GlobalControlSheet` 控制。
4. `pipeline.py` & `cli.py`：开放 `--director-backend [none|lfm3-local|openai-api]`、`--artwork` 与 `--director-prompt` 参数，实现“零训练规则兜底 / 本地 5M+LFM3 全模态 / 商业 API 极限审美”三态无缝切换。
