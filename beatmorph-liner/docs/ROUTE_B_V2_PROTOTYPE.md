# Route B v2（路线乙 v2）：冻结 Omni 导演 + 全曲稀疏注意力编排原型报告

> **阶段存档说明**：本报告记录 Route B 一期原型交付（`7c837bc`）；二期双轨表演、AST 沙盒、人类母题 RAG、多模态 Omni/NL 编辑、极简 FSM 视觉 Agent、Q8 RLVR 与 `LinerEval v3.3` 已全部交付并合入 `main`（`6e69244`），详见 [`ROUTE_B_V3_DESIGN.md`](ROUTE_B_V3_DESIGN.md)、[`CHOREO_AGENT.md`](CHOREO_AGENT.md) 与 [`../../docs/architecture/03-liner-choreography.md`](../../docs/architecture/03-liner-choreography.md)。

> **日期**：2026-12-16 ｜ **工作区**：`beatmorph-liner/`（严格零侵入主仓 `beatmorph/` 与根配置）
> **隔离协议**：严格盲隔离 `LinerEval v3`（全流程未读取、未导入、未调用 `eval.py` / `st_jefield.py` / `eval_v3_reference.json` / `EVALUATION_STANDARD.md` / `outputs/liner_eval_v3_calib/`）；全部训练、选模与诊断仅基于真实人类高分 Phira 谱面的编译无关物理目标重构损失、强制健全性门禁与导出物理遥测。
> **Stage-1 音符生成权重**：`DEFAULT_3K_CHECKPOINT`（`D:\otherProject\BeatMorph\runs\phigros_masked_3k_20ep\20261213-remask-ep7\checkpoints\best.pt`，与 `HFSM-v0.3` 同口径公平对比）。

---

## 1. 范式重构与系统架构

为彻底废除 `HFSM-v0.3`（人类实玩 `9/100`）的「12 条低透明永动屏保宏 + 静止工作线高频抽搐 + 盲测 BPM 累积漂移」范式，Route B v2 基于 [CHOREOGRAPHY_EXPERT_AND_ML_STUDY.md](CHOREOGRAPHY_EXPERT_AND_ML_STUDY.md) 提炼的人类制线第一性原理，实现了五段式数据驱动架构（位于 `beatmorph-liner/src/beatmorph_liner/route_b/`）：

1. **真实物理秒锁相网格（`schema.py`）**：
   - 编排主干运行在精确物理秒 **`4.0 Hz`**（`0.25 s/步`，全曲最长 `1024` 步 = `256 s`，无滑窗整曲单次前向），辅以 **`20.0 Hz`**（`5` 子帧/步 = `50 ms`）MERT 瞬态通量通道；
   - 全部舞台几何与音频帧率（`MERT_FRAME_RATE_HZ`, `RPE_STAGE_HALF_WIDTH`, `RPE_STAGE_HALF_HEIGHT`, `RPE_ALPHA_MAX`, `RPE_EVENT_TAIL_BEATS`）严格从 `beatmorph.core.contracts` 导入派生；所有物理秒到拍换算一律经 `seconds_to_tau` 与 `beat_from_tau` 完成，**即使估计 BPM 存在偏差，整曲音画累积漂移恒为 0**（`offset_s = 0.0`, `META.offset = 0`）。
2. **冻结 Omni 导演 + 确定性 MERT-SSM 音频结构导演（`omni_director.py`）**：
   - 统一输出 `GlobalControlSheet` 契约，词表为千谱无监督分解发现的 **8 大人类舞台原型（`S0..S7`）** 及 5 维连续预算（`camera_energy`, `accent_density`, `clutter_cap <= 2.5`, `readability_floor`, `target_active_lines`）；
   - 支持 **OpenAI 兼容 `/v1/chat/completions` 客户端**（可直接对接本地冻结 `LFM3-Omni-2B-GGUF` `llama-server` 或商业多模态原生音频 API，零 LLM 微调成本，内建硬不变量清洗与离线回退）；
   - 确定性 `direct_from_mert_ssm` 基于**去曲目均值中心化**的 1 Hz SSM 棋盘格乐段切分、远距音频孪生（`|Δt| >= 16 s`，簇大小上限 `<= 3`）与能量弧自动生成完整叙事剧本，强制约束 `S0` 平衡留白预算（`~12–22%`）、`S1 ∈ [6%, 12%]`（在较舒缓曲目的高能/孪生核心 6–10 s 子句亦可精确点亮华彩峰）、`S3 <= 4%`、`clutter_cap <= 2.5`、同孪生段同原型及 `2–3.5 s` `S5` 预判桥，支持 `"balanced"` / `"cinematic_camera"` / `"minimalist_calm"` 风格预设。
3. **编译无关真实人类目标提取器（`targets.py`）**：
   - 直接调用 `beatmorph.data.tracks.sample_world_tracks` 在真实秒 20 Hz 网格求值全层叠加与 `father` SE(2) 刚体变换（抗 Kipphi 1/16 拍线性烘焙），提取：
     - **4-DOF 虚拟摄像机总控轨** `(cam_x, cam_y, cam_rot, cam_zoom)`（带复位弹簧的加权最小二乘相似变换速度场积分）；
     - **3 条持久槽位工作线**的精确 SE(2) 相机逆变换局部姿态 `(dx, dy, drot)`、透明度 `vis` 与载键活跃度 `play_active`；
     - 装饰线上的真实人类 **`G8` 重音法向急停消散扫线**触发标签与 `(amp, dir_sin, dir_cos, count)`；
     - 谱面自身的粗粒度段落级 `GlobalControlSheet` 条件序列（消除逐帧泄露，用于训练真正的条件可控性）。
4. **全曲音乐稀疏注意力编排模型（`model.py`，`5,016,928` 参数）**：
   - 6 层 `d_model=256, n_heads=8, d_ff=768, d_cond=64` Transformer + RoPE + Conformer 局部深度可分离卷积 + AdaLN 导演调制；
   - 每层使用**结构化音乐稀疏注意力掩码**：局部稠密窗（`±16` 步 = `±4.0 s`）∪ 全局乐句锚点（每 `8` 步 = `2.0 s`）∪ 动态跨时间轴 Top-4 MERT SSM 远距音频孪生连接（`|Δt| >= 16 s`，`±2` 步邻域）；
   - 联合预测有符号位姿、符号无关动能包络头（`cam_mag`, `kin_speed`——克服左右对称回归均值坍缩）、工作线显隐/活跃概率与 `G8` 瞬态触发及参数；采用 PyTorch 默认安全 SDPA 路径（严禁强制后端）。
5. **`father` 刚体 + 多母题瞬态消散 RPE 编译器与流水线（`compiler.py`, `pipeline.py`）**：
   - **Phira (`prpr`) 零黑屏引擎守卫**：`META.RPEVersion = 140`；全部判定线的全部非空事件轨（含 L0 与 L1）一律经 `_ensure_full_timeline_coverage` 从精确 `[0, 0, 1]` 连续无空洞覆盖全曲；L1 绝不写出冗余 `alphaEvents`/`speedEvents`；
   - **Line 0（`CameraRig`）**：不可见父骨架（`alpha=0, is_cover=0, father=-1`），Layer 0 承载曲式分段调制的平滑推拉摇移，Layer 1 仅在有脉冲时叠加 1/5 幅度重音纵深回弹；
   - **Lines 1..3（`WorkLine_1..3`）**：`father=0, rotate_with_father=True, speed=10.0`，采用**单线主导 + 4 大人类高对比零交错多线原型 + 隐身零鞭打换位**架构：全曲 `~85–95%` 仅保持单一清晰工作线常亮（`vis_work >= 3 == 0%`），高潮/副歌窗（总计 `<= 14.5%`）轮换 `TOP_BOTTOM`（天地线 `±285 px / 0°↔180°`）、`CRADLE_V`（凸摇篮左右分翼 `±340 px / ±24°` + 单调安全翼区落点护栏）、`ORTHOGONAL_L`（正交底线+侧墙 `0°↔±90°`）与 `SIDEWALL_DUAL`（左右侧墙对向 `±455 px / ±90°`，`WorkLine_1` 隐匿），辅以 `<= 10.5%` 纯单线交替接力（`SOLO_HANDOFF`）；`WorkLine_2/3` 一切 `90°/180°` 姿态切换严格发生在 `alpha == 0` 暗窗内（零显身角甩鞭）；主线 `WorkLine_1` 全程温和（`<= 40.3°`），保留 1–2 处纯单线标志性高潮运镜与沿 `-n_front` 的精确 Layer-1 `G6` 节拍回弹；
   - **Lines 4..9（`<= 6` 可复用瞬态槽池）**：20 Hz 音频瞬态峰锁相的 **5 大音乐条件装饰母题**（`HORIZON_SHOCKWAVE` 水平冲击波、`CURTAIN_GATES` 竖直幕门、`ROTATING_FAN_G4` 动态 `32°–48°` 旋转扫翼、`CONVERGING_GUIDE_G5` `InQuad/InCubic` 渐加速汇聚引导、`DIAGONAL_SLASH` 变角斜切），并自动规避当前多线可玩形态的平行视觉冲突；
   - **Lines 10..11（`SidePillar_1..2`）**：正交影院侧柱/斜角框景（`x = ±0.88 * half_w`, `rot = ±90° / ±76°`, 克制实度 `alpha = 128–138`），遇可玩侧墙窗自动退让，彻底消除水平平行框线堆叠。

---

## 2. 数据集构建、RTX 5070 训练与强制门禁结果

从 `D:\otherProject\BeatMorph\data\processed\pairs_5800_v2.json` 关联 `meta_enriched.jsonl`，仅筛选 `format == "rpe"` 且 `ratingCount >= 20` 且（`ranked == True` 或 `rating >= 0.92`）的高分真谱，**严格隔离 `train` / `val` / `test` 并显式排除 `chart_id == 15831`（《赴大荒》）**。离线目标缓存（`max_workers=8`, `OMP_NUM_THREADS=1`）共提取 **`1,100` 张 `train` + `155` 张 `val`（`0` 失败，耗时 `253.65 s`）**，训练集真实人类 `G8` 步触发率均值 **`17.85%`**（与千谱研究 Exp 1 的 `17.9%` 高度吻合）、`cam_r2` 均值 **`0.3128`**。

### 2.1 强制训练与 Held-out 消融门禁（RTX 5070 Laptop GPU，全部 PASS）

记录落盘于 `train_report.json`，最优权重落盘于 `outputs/liner_route_b_v2/best_route_b_v2.pt`（Epoch 7 EMA）：

| 门禁项目 | 判据 | 实测读数 | 状态 |
| :--- | :--- | :--- | :-: |
| **G4 契约与资源断言** | `2M <= params <= 8M`, VRAM `< 2.8 GiB`, 无 NaN/Inf, `father` DAG 无环 | `5,016,928` params ｜ G4 峰值 `0.814 GiB` ｜ 全训峰值 **`1.369 GiB`** ｜ DAG 无环 | **PASS** |
| **G1 单批过拟合** | 单真实小批 120 步损失下降 `> 60%` | `4.10422 → 0.18673`（下降 **`95.45%`**） | **PASS** |
| **G3 常数基线 (`val/ratio`)** | 未见 `val`（155 谱）重构损失比 `< 0.85` | **`0.82737`**（模型 `1.96398` vs 常数均值基线 `2.37376`） | **PASS** |
| **Held-out `val/audio_zero_delta`** | 置零 MERT + 20 Hz 瞬态后损失上升 `> 0` | **`+0.264886`**（`1.96398 → 2.22887`） | **PASS** |
| **Held-out `val/audio_permute_delta`** | 跨曲+跨时间置换音频后损失上升 `> 0` | **`+0.267911`**（`1.96398 → 2.23189`） | **PASS** |
| **Held-out `val/control_permute_delta`** | 置换 `GlobalControlSheet` 后损失上升 `> 0` | **`+0.747314`**（`1.96398 → 2.71129`） | **PASS** |

- **本地训练墙钟**：18 轮共 **`185.51 s`**（`~10.3 s/epoch`，`batch_size=8`, `bf16-mixed`, `AdamW lr=3e-4, wd=0.08`, 水平镜像增强 `p=0.5`, MERT 输入 LayerNorm + `mert_dropout=0.30`, EMA `0.992`）。

### 2.2 关键原型排障记录（第一性原理发现）

1. **左右对称回归均值坍缩与 `G8` 方向单位化陷阱**：初版纯有符号 Huber 回归（`val/ratio = 0.8759`）暴露了 `cam_pose`/`work_pose` 因左右/顺逆时针 50/50 风格对称而趋近零均值，以及在 X 镜像增强下强行对 `G8` 方向做 `F.normalize` 导致 `g8_params` 退化至 `1.46×` 常数基线。引入符号无关动能包络头（`cam_mag` 达 `0.80×` 常数基线、`kin_speed` 达 `0.85×`）、训练期 `tanh` 方向回归（推理期单位化）、MERT 通道 Dropout 与 EMA 后，`val/ratio` 稳步降至 **`0.82737`** 且三项消融增量同步放大。
2. **真实 MERT 曲内窄锥余弦塌缩修复**：首次端到端导出《赴大荒》时，物理遥测立即暴露 `g8=0, lines=4`——根因是真实 MERT-v1-330M 同一曲目的隐藏态共享高均值方向（段间原始余弦全部落在 `[0.892, 0.999]`），导致 Union-Find 传递闭包将全曲 10 段合并为同一孪生组并塌缩成 100% `S0_NegativeSpace`。在 `omni_director.py` 引入**曲目均值中心化**（余弦动态范围恢复至 `[-0.713, +0.871]`）、簇上限 `<= 3` 与过长段落递归二分后，《赴大荒》精准检出相隔 96 秒的 4 组副歌孪生段与清晰叙事弧。
3. **Round-2 物理与编舞精修（导演/编译器升级）**：将平衡模式 `S0` 收口至 `[12%, 22%]`、允许高能/孪生子句切出 `6–11%` `S1` 华彩峰，并在工作线 Layer 1 增配 `G6` 节拍回弹。
4. **Round-3 Phira (`prpr`) 实机逐帧试玩反馈四项精准修复（无须重训）**：用户实机打开 `fudahuang_route_b_v2.pez` 肯定了主线克制感与随乐落装饰的阶段性胜利，同时定位了 4 项具体缺陷，本轮全部彻底修复并通过强契约单测与全量 JSON 逐帧审计：
   - **① 修复 `0–15 s` 黑屏引擎缺陷**：新增 `_ensure_full_timeline_coverage` 强制全层全非空轨自 exact `[0, 0, 1]` 无空洞覆盖至曲末；清空 L1 冗余 `alpha`/`speed` 轨；`META.RPEVersion` 统一置 `140`；`WorkLine_1` 在 `[0, 0, 1]` 立即以 `alpha=200→255` 出线。
   - **② 根除 5 条平行黄线同屏堆叠**：副工作线 `WorkLine_2/3` 紧致包络真实音符簇（空载 >2s 即淡出）并强制与主线保持 `>= 17.5°` 对向 V 翼/三翼非平行角差；废弃水平 `OuterFrame`，改为正交影院外侧柱/斜角框景 `SidePillar_1..2`（`x=±0.88*half_w`, `rot=±90°/±76°`, `alpha=128–138`）。实测《赴大荒》全曲 `max_simultaneous_parallel_bright = 2`（`frac > 2 == 0.0%`）。
   - **③ 根除单一静态 `±45°` 十字叉装饰**：替换为 5 大音乐条件母题（`ROTATING_FAN_G4` 真正 `32°–48°` 动态旋翼、`CURTAIN_GATES` 竖直幕门、`CONVERGING_GUIDE_G5` `EaseIn` 汇聚引导、`HORIZON_SHOCKWAVE` 水平波、`DIAGONAL_SLASH` 变角斜切），《赴大荒》检出 `132` 次 `|Δθ| >= 20°` 动态旋翼与 `67` 种朝向角度。
   - **④ 打破 3.5 分钟主线单调并保留克制手感**：为 `S0/S2/S4/S5/S6/S7/S1/S3` 赋予清晰宏观高度与倾角舞台弧。
5. **Round-4 单线主导与人类高对比零交错多线范式重构（无须重训）**：针对 Round-3 实机在 `0:26.841` 出现的 3 线中部锐角交叉导致下落音符穿线难读痛点，结合千谱人类高分谱（`300 ranked_gold`：`w35_f1=87.4%`、`ray_cross_close_aw=0.0%`、`d_hit_p50=523 px`）实证法则，彻底废除中部 `±21°` 剪刀叠线：
   - 确立 **单线主导（`vis_work <= 1` 达 `89.7–94.9%`，`w35_f1` 达 `90.3–95.7%`）+ 严禁 3 线同屏常亮（全 6 谱 `vis_work >= 3 == 0.0%`）**；
   - 引入 4 大人类高对比 2 线原型（`TOP_BOTTOM` / `CRADLE_V` / `ORTHOGONAL_L` / `SIDEWALL_DUAL`，总计 `<= 14.5%`）+ 纯单线交替接力（`SOLO_HANDOFF`，`<= 10.5%`）+ 精确 SE(2) 逆变换与 `alpha == 0` 隐身零鞭打换位；
   - 在 `pipeline.py` 增加 `apply_multiline_note_zone_guard`（单调线性翼区重映射，零碰撞、保相对节奏形态）与纯物理多线可读性遥测：实测全部 6 份导出谱 **`note_ray_cross_close_aw == 0.0000`**、**`note_ray_cross_close_bw == 0.0000`**、**`max_simultaneous_parallel_bright == 2`（`0.00% > 2`）**、**`active_pair_d_hit_p50 = 627.6–733.2 px`**，且全部 5 首平衡曲均覆盖全部 5 类人类多线/接力模式与 5 大装饰母题。

---

## 3. 端到端导出产物与物理遥测汇总（Round-4）

全部 6 份导出产物均通过红线 6 合法性校验（`legal=True`, `violations=0, edits=0`）与 Phira 引擎完整性校验（`RPEVersion=140`, `all_tracks_start_at_zero=True`, `l1_has_no_alpha_or_speed=True`），汇总落盘于 `export_summary.json`：

| 导出目标 | 导演风格 | 音符数 (`L1/L2/L3`) | `w35_f1` / `f3p` | `vis_work<=1` / `>=3` | 近距射线穿越 `aw / bw` | 双线质心距 `d_hit_p50` | 并发平行高亮 `max / >2` | 多线模式分布 (`TB/CV/OL/SW/SH`) | `G8` (`G4` / 母题) | `drop_kin` / 合法性 |
| :--- | :--- | :---: | :---: | :---: | :---: | --: | :---: | :---: | :---: | :-: |
| **`fudahuang_default`** (`.pez` `13.30 MiB`) | `balanced` | `864` (`787/75/2`) | **`94.7%`** / **`0.00%`** | **`91.3%`** / **`0.0%`** | **`0.00% / 0.00%`** | **`627.6 px`** | **`2` / `0.00%`** | `2/1/1/1/3` | `240` (`136` / `5`) | `1` / **PASS (0/0)** |
| **`fudahuang_minimalist`** | `minimalist_calm` | `1039` (`1039/0/0`) | **`100%`** / **`0.00%`** | **`100%`** / **`0.0%`** | **`0.00% / 0.00%`** | `—` | **`2` / `0.00%`** | `0/0/0/0/0` | `44` (`13` / `3`) | `0` / **PASS (0/0)** |
| `test/11616` (*Connected Sky*) | `balanced` | `265` (`229/34/2`) | **`94.3%`** / **`0.00%`** | **`90.2%`** / **`0.0%`** | **`0.00% / 0.00%`** | **`733.2 px`** | **`2` / `0.00%`** | `1/1/1/1/1` | `134` (`74` / `5`) | `0` / **PASS (0/0)** |
| `test/51352` (*トリックハート*) | `balanced` | `668` (`623/43/2`) | **`95.7%`** / **`0.00%`** | **`94.9%`** / **`0.0%`** | **`0.00% / 0.00%`** | **`687.8 px`** | **`2` / `0.00%`** | `1/1/1/1/2` | `174` (`90` / `5`) | `1` / **PASS (0/0)** |
| `test/9668` (*The Last Page*) | `balanced` | `704` (`643/54/7`) | **`90.3%`** / **`0.00%`** | **`89.7%`** / **`0.0%`** | **`0.00% / 0.00%`** | **`644.6 px`** | **`2` / `0.00%`** | `1/1/1/1/2` | `157` (`88` / `5`) | `3` / **PASS (0/0)** |
| `test/54604` (*Crush the Dystopia*) | `balanced` | `1063` (`960/100/3`) | **`91.3%`** / `0.28%` | **`90.2%`** / **`0.0%`** | **`0.00% / 0.00%`** | **`673.6 px`** | **`2` / `0.00%`** | `1/1/1/1/2` | `181` (`100` / `5`) | `2` / **PASS (0/0)** |

- **《赴大荒》关键帧实机审计（`t = 0.000s / 13.133s / 26.841s / 32.0s / 92.0s / 127.0s / 190.5s`）**：`0–13.133 s` 为纯净单主线低锚（`y=-224..-268 px`, `r≈0°`, `a=200→255`）；原 Round-3 三线锐角交错点 `26.841 s` 已彻底升级为 `TOP_BOTTOM` 天地线（`W1 y=-290, r=-0.1°` + `W2 y=+307, r=179.9°`, `597 px` 间距、`0%` 穿线、`W3` 隐匿）；`32.0 s` 切换凸摇篮分翼 `CRADLE_V`（`W1(-350,-218,+22.9°)` + `W2(+346,-191,-25.1°)`）；`92.0 s` 纯单线天顶独奏接力；`127.0 s` 正交 L（底线+右侧墙，装饰侧柱自动退让）；`190.5 s` 双侧墙对向（`923 px` 间距，`W1` 隐匿）。
- **同曲可控性实证**：《赴大荒》同一音频与随机种子下，`balanced` → `minimalist_calm` 切换后，多线模式由 5 类全覆盖收敛为纯单线（`100%` `w35_f1`），相机横向摆幅由 `[-138,+143] px` 温润收束至 `[-38,+38] px`（保留 `87 px` 纵向浮动、`±4.1°` 旋转、`138` 次柔化 `G6` 回弹与 `44` 次 3 母题装饰），均值装饰线由 `2.16` 降至 `0.13`。

---

## 4. 代码质量与测试自检

- `pytest beatmorph-liner/tests/test_route_b.py -v --no-cov`：**9/9 PASSED**（纯 CPU，无权重/GPU/网络依赖；新增 Round-4 专项测试 `test_round4_single_line_dominance_zero_ray_cross_and_hidden_repose` 严格断言 `vis_work_ge3 == 0`、`w35_ge3 == 0`、`vis_work_le1 >= 0.72`、`w35_f1 >= 0.80`、`ray_cross_aw <= 0.005`、`ray_cross_bw <= 0.015`、`d_hit_p50 >= 400 px`、`max_visible_angular_vel < 120°/s` 及全部 Round-3 引擎/反堆叠/多母题不变量）；
- `ruff check --no-cache` 与 `ruff format --check --no-cache`：零告警、全通过；
- `mypy --strict beatmorph-liner/src/beatmorph_liner/route_b`：**Success: no issues found in 7 source files**。

---

## 5. 存疑清单（Open Questions & Limitations，依 `AGENTS.md §5` 显式登记）

1. **有符号轨迹回归仍存在轻微均值回归，且尚未引入扩散/流匹配多模态采样器**：本原型通过新增符号无关动能包络头（`cam_mag`, `kin_speed`）配合编译器相位展开解决了幅度坍缩问题，但有符号 `cam_pose`/`work_pose` 相对常数基线的改善幅度（`~1.5–2.5%`）仍受限于左右/顺逆时针双峰对称性。下一代可将主干输出头升级为条件 Flow Matching / Diffusion 轨迹采样器。
2. **`targets_cache.pt` 抽取期尚未启用去曲目均值中心化孪生索引**：当前 `targets_cache.pt`（1,100+155 谱）是在修复 `omni_director.py` 的曲目均值中心化之前抽取的；训练/验证均通过全部门禁，但重抽去均值中心化孪生缓存有望进一步增强跨段落长程呼应。
3. **`SIDEWALL_DUAL` 窗内 `WorkLine_3` 音符密度偏低（`2–7` 颗）且 `test/54604` 在切换边界有 `0.28%` `w35_f3p`**：由于冻结 Stage-1 偏向将多数音符分配给较早编号的活跃工作线，`3.25 s` 短爆发窗内 `WorkLine_3` 落键偏少（`2–7` 颗）；同时 `test/54604` 在 `SIDEWALL_DUAL` 交接边界前后 `±0.35 s` 窗口内恰好跨到了 `W1` 末尾与 `W2/W3` 开头导致 `3/1063 = 0.28%` 的 `w35_f3p`（同帧可见工作线仍严格 `<= 2`、`vis_work_ge3 == 0.0%`、射线穿越 `0.0%`）。若需进一步把 `w35_f3p` 压至绝对 `0.00%`，可在 `SIDEWALL_DUAL` 入口前留出 `0.40 s` 短停顿缓冲。
4. **未接入真实在线 Omni 权重做端到端人工导演对照**：本轮已在 `OpenAICompatOmniDirector` 实现标准 OpenAI 兼容 `/v1/chat/completions` 接口并通过 Mock 单测验收，但全部 6 份导出谱均使用零成本本地确定性 MERT-SSM 导演生成；真实冻结 `LFM3-Omni-2B-GGUF` 或商业原生音频 API 的语义增益尚待实机接入对比。
5. **扩展视觉通道与 Round-4 实机复测**：本原型聚焦几何刚体轨迹、单线主导高对比多线可读性与多母题瞬态装饰，尚未生成 `colorEvents` / `scaleX` / `textEvents` / `extra.json` Shader；新版 `fudahuang_route_b_v2.pez` 在 Phira (`prpr`) 实机手感与外部父协调器 `LinerEval v3` 盲测结果待进一步复核。
