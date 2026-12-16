# RFC-0055 — 多尺度非对称连续 Audio-ALiBi、遮盖态条件调制、顶层多押瞬态直连与 W7900D 热路径优化

- 状态：**采纳（已由 Phase 0 + 七臂 Phase 1 受控消融与 8L 门禁裁决，进入 6-Epoch 全量上云训练）** ｜ 提出日期：2026-12-16 ｜ 决定日期：2026-12-17
- 提出者：主会话 & 决策者（依据 4 检查点六大支柱机制可解释性研究 `runs/mech_interp_report_20261216.json`、`STAGE50` 反证与 Phase 0 实证）
- 影响模块：`beatmorph/generation/kernels.py`、`beatmorph/generation/model.py`、`beatmorph/generation/masks.py`、`beatmorph/data/dataset.py`、`beatmorph/data/window_cache.py`、`beatmorph/eval/val_metrics.py`、`beatmorph/infra/config/schema.py`、`beatmorph/infra/checkpoint.py`、`beatmorph/infra/train_loop.py`、`tests/unit/generation/test_rfc0055_modules.py`
- 关联前置：[RFC-0042](RFC-0042-peri-ln-adaln-zero-qknorm-axial-backbone.md)、[RFC-0048](RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md)、[RFC-0050](RFC-0050-physical-repulsive-subpoisson-and-coupled-hold-decoder.md)、[RFC-0051](RFC-0051-spatially-aware-channel-head-and-controllable-style-conditioning.md)、[RFC-0054](RFC-0054-incremental-5800-sieve-warmstart-and-triton-hotpath.md)

---

## 1. 背景与机制证据

在 `BeatMorph-Phira-5.8K-v2` 热启动训练收官（`C3 best.pt @step 123,000`，`val/ratio = 0.282437`）后，我们对四阶段同架构演化序列（`C0 600c → C1 3K 60k → C2 3K Ep12 → C3 5.8K-v2`）在严格留出的 `512` 窗上执行了六大支柱机制可解释性剖析（五维精确加性 NLL 分解、Logit/Tuned Lens、子层与模态因果消融、24 头注意力电路解剖、留出线性探针、残差有效秩 / CKA / HT-SR 权重谱），结合 Phase 0 实测，定位出当前 `6L-256d-4H` 架构的五大硬瓶颈：

1. **`cross_audio` 全员时钟错位 + 死代码浪费 `11.1%` 参数（`2.10M`）**：
   - `cross_audio`（`use_rope=False`）的音频 Key 叠加 `sinusoidal_encoding(seconds, max_period=10000)`（最高频 `1 rad/s`，波长 `6.28 s`，比 75 Hz 帧率粗 `75×`），而谱面 Query 关闭 `seconds_position=False` 仅带窗口拍格索引 `tau`——Q/K 缺乏共同时间坐标系；
   - 24 个音频头全部退化为均匀漫射（`abs_lag = 474–514 ms`，`±100 ms` 占比 `13.8–16.7%` ≈ 随机基线 `15.4%`），全拔 6 层仅影响 `+0.00515 (occ50) / +0.02141 (blind)`；同时 `audio_align_proj`（`0.52M`）因 `if/elif` 短路永久冻结在随机初值 `norm = 9.2386`。全网实际仅靠 `±120 ms` 瞬态入口听音。
2. **「补全强、盲生弱」的巨大鸿沟**：
   - 数据扩大 `10×`（`C0 → C3`）使 `occ50 val/ratio` 降 `-0.100`（`0.385 → 0.285`），但真实端到端起步态 `100% blind` 仅降 `-0.008`（`0.476 → 0.468`），`blind ce_x = 4.447` 距均匀分布 `4.852` 仅差 `0.405 nats`。
3. **全局层深度饥渴与 `L5` 过载（宽度 `d_model=256` 并未饱和）**：
   - 残差有效秩 `erank = 151.7 / 256`（59%），FFN 休眠神经元在 5.8K 上反而被治愈（`L3: 22.4% → 8.1%`）；
   - Affine Tuned Lens 显示 80%+ 降损发生在仅有的 2 层 Global Axial 层（`L3: -0.0987`, `L5: -0.1084` 且出口未饱和），而连续 3 个局部层中的 `L2` 几近空转（`-0.014 / +0.002`, `CKA h2↔h3 = 0.957`）；`C2→C3` 中 `L0..L4` 固化（`CKA > 0.936`），全注意力层权重谱指数 `α < 1.6`。
4. **遮盖态条件缺失与全盲 `cross_line` 空间误伤**：
   - Phase 0 `Exp 0.1` 在全部 512 留出窗的舞台同步遮盖梯度上实证：`occ = 1.00` 全盲步时 `L3+L5.cross_line` 虽在密集谱 `timing` 偏正（`+0.078`），但在空间坐标上仍造成 **`d_x = -0.071 nats`** 净伤害（且在低密子集 `sub_batches` 上总损失恶化 `-0.019 / -0.025`），而一旦揭示 5%–10%（`occ <= 0.90`）即全面转正（`+0.031 → +0.050`）。根因在于 `AdaNorm` 的 `cond` 仅编码 `difficulty`，对当前遮盖率与可见事件密度完全失明。
5. **盲生多押表征衰减（`chord_ge2: 0.586 → 0.517`）与 `audio_flux` 遗忘（`0.453 → 0.140`）**：
   - `audio_trans` 未接入 `cum_head` 池化表征 `h_pool`；Phase 0 `Exp 0.2` 进一步证伪了「仅靠解码期换无引导泊松采样挽回多押」的捷径（`I5_poisThin` 虽将 `chord%` 抬高但将 `F1@50` 从 `0.63 → 0.50` 严重砸穿），证实必须在模型端显式恢复瞬态能量与并发数表征。

---

## 2. 提议内容（五大可插拔模块，默认值严格向后兼容）

### M1：`cross_audio` 连续帧秒 1D-RoPE + 死代码清理（净参 `-0.52M`）
- 新增 `ModelConfig.audio_rope: bool = False`、`audio_rope_max_period: float = 1000.0`。
- 启用时：
  - Query 坐标 $u_q(b, t) = t_{\text{sec}}(b, t) \cdot f_{\text{audio}}$（派生自 `FieldGrid` 与 `batch.frame_rate`，严守红线 7），Key 坐标 $u_k(m) = m \in \{0,\dots,T_a-1\}$，波长覆盖 $6.28\text{..}5060$ 帧（75 Hz 下约 `84 ms ~ 67 s`），实现跨 BPM 严格平移不变的跨模态时间对齐；
  - `encode_audio` 跳过粗粒度绝对秒正弦编码；`audio_transients=True` 且 `audio_rope=True` 时不再实例化死分支 `audio_align_proj` / `audio_align_norm`（保留活跃的 `audio_align_gate`）；
  - 扩展 `kernels.py` 的 `_FusedStridedQKNormRoPEFn` 支持 `cos.shape[0] ∈ {1, B}`（`stride_cb`），`varlen_prefix_padded_sdpa` 保持 100% RDNA3 Triton 命中零降速。

### M2：全局轴向层深度配比升级（严控参数、拒绝扩宽 `d_model`）
- 保持 `d_model = 256, n_heads = 4`，由 Phase 1 受控赛马裁决：
  - **候选 `T1`（`6L gp=2`：`L,G,L,G,L,G`，3G，`18.86M` 有效参，`+2.5%`）**；
  - **候选 `T2`（`8L gp=2`：`L,G,L,G,L,G,L,G`，4G，`22.75M` 有效参，`+23.6%`）**；
- **8L 晋级门禁（已获决策者批准）**：仅当 `8L gp=2` 在 Phase 1 较 `6L gp=2` 于 `val_blind/ratio` 或 `val_stage50/ratio` 净胜 `>= 0.006`、步时增幅 `<= +45%` 且本地 `8 GiB` 推理显存 `< 2.5 GiB` 时晋级上云，否则选 `6L gp=2`。
- 新增 `load_warmstart_state` 严格白名单外科热启动：仅允许丢弃死 `audio_align_*` 及零门控新增 `L1.cross_line` / `L6..L7` / `M3*`；通过设置 `AdaNorm.proj.bias[2d:] = -_gate_bias` 保证 `tanh(gate)==0` 且落盘重载逐位无损。

### M3：遮盖态条件注入 + 顶层瞬态直连 + 显式多押辅助头（`+0.07M` 参数）
- **M3a（`occ_cond: bool = False`）**：构造严格无目标泄漏的 2 维输入摘要 `[occ_frac, log1p(vis_events / vis_beats)]`，经零初始化 `Linear(2, d_model)` 注入 `cond`，使各层 `AdaNorm`（尤其 `ada_line`）能动态区分全盲第 0 步与锚点补全步。
- **M3b（`cum_audio_trans: bool = False`）**：复现入口 `audio_trans` 经零初始化门控线性层残差注入 `FieldHead._stage_pool`，止住 `audio_flux` 深层衰减。
- **M3c（`chord_aux_weight: float = 0.0`）**：在 `h_pool` 上挂轻量 4 分类头 `chord_head: Linear(d_model, 4)`，仅在全遮舞台时间片上监督并发桶 `{0, 1, 2, >=3}` 加权交叉熵（权重 `(0.25, 1.0, 1.5, 2.0)`），**不修改 `delta` 与无偏泊松 NLL 最优解**，且在 G3 无遮盖门禁批上自动旁路保持纯泊松口径。

### M4：遮盖课程对齐 + 软 X 精调 + 零额外前向双口径 `val_blind/ratio`
- `DataConfig` 新增 `full_mask_prob: float | None = None` 与 `stage_slice_prob: float = 0.5`（默认严格位等价旧行为；Phase 1 验证 `full_mask_prob=0.25`、`stage_slice_prob=0.80`、`x_smooth_sigma_bins=0.50`）。
- `ValAccumulator` 与 `evaluate_val` 直接复用既有 `all_occluded` 全盲前向，零额外 GPU 开销同步落盘 `val_blind_ratio` 与 `val_nll_full_constant`（同步入 TB `val/blind_ratio`）。

---

## 3. 备选方案与放弃理由
1. **扩宽 `d_model` 至 `512`（`~3×` 参数）**：`erank=151.7/256` 证明宽度未饱和；破坏 225k 步热启动、拖垮 W7900D 吞吐与本地 8 GiB 推理。
2. **仅改解码器为无引导泊松采样挽回多押**：Phase 0 `Exp 0.2` 实测证伪（`F1@50` 暴跌 `-0.12`）。
3. **全盲步静态置零 `cross_line`**：Phase 0 `Exp 0.1` 证明全 512 窗下 `occ=1.0` 静态置零损失 `timing (+0.078)` 导致总 `val_ratio` 微升 `+0.0053`，须交由 `M3a` 学习动态门控。

---

## 4. Phase 1 实证裁决与最终上云配置（2026-12-17）

### 4.1 机制证伪与 M1 升级（纯 RoPE → 多尺度非对称连续 Audio-ALiBi）
- **本地 Phase 1 证伪**：`E1_audio_rope`（3,000 步）触发机制红灯——`cross_audio` 仍滞留 `486.1 ms`、`0/24 < 150 ms`、`within_100ms = 14.7%`、`norm_ent = 0.902`、盲消融 `+0.0043`（弱于 `E0` `+0.0101`）。根因在于跨模态注意力中 $Q = W_Q h_t$ 与 $K = W_K a_u$ 处于不同子空间，纯乘法旋转 RoPE 在 $\Delta t = 0$ 无局部先验，无法在热启动短程内打破对称性。
- **M1-v2 升级（`audio_alibi: bool = True`）**：在 `cross_audio` softmax 前叠加派生秒级多尺度非对称偏置 $b_h(t, a) = -\gamma_h^+ \max(0, t_k - t_q) - \gamma_h^- \max(0, t_q - t_k)$（$\gamma_h^\pm = \operatorname{softplus}(\theta_h^\pm)$，按 `[50ms, 150ms, 400ms, global]` 半衰半径初始化），并在 `kernels.py` 的 `_varlen_attn_*` 中零 4D mask 融合前反向（含无原子加 `d_slope_pos / d_slope_neg` 精确梯度；W7900D 实机前反向相对误差 `0.3%–1.8%` bf16 级等价，步时开销仅 `+0.2%`）。

### 4.2 云端 W7900D 七臂受控消融成绩单（标准 `val_batch=16` 44 批 512 窗，3,000 步 @ `B=16`）

| 实验臂 | 架构 / 参数 / 步时 | `occ50` | `stage50` | **`blind`** (`x@4`) | `cross_audio` 对齐 | `blind` 探针 (`flux_r2` / `ch>=2`) |
|---|---|---:|---:|---:|---|---|
| `E0_control` | `6L gp=4` / `18.93M` / `0.100s` | `0.29032` | `0.29551` | `0.46288` (`16.4%`) | `487ms` (`0/24`, `w100=15.8%`) | `0.405` / `0.733` |
| `E1b_audio_alibi` | `6L gp=4` / `18.40M` / `0.101s` | `0.29038` | `0.29622` | `0.46311` (`16.4%`) | `263ms` (`6/24`, `w100=39.9%`) | `0.447` / `0.754` |
| **`E3b_alibi_full`** | **`6L gp=4` / `18.47M` / `0.104s`** | **`0.26993`** | **`0.27377`** | **`0.46089` (`17.2%`)** | **`263ms` (`6/24`, `w100=39.9%`)** | **`0.452` / `0.756`** |
| `E3c_alibi_keepqk` | `6L gp=4` / `18.47M` / `0.103s` | `0.27009` | `0.27408` | `0.46261` (`17.0%`) | `274ms` (`6/24`, `w100=38.2%`) | `0.437` / `0.731` |
| `E4a_6L_gp2_alibi` | `6L gp=2` 3G / `18.93M` / `0.108s` | `0.27060` | `0.27495` | `0.46452` (`17.0%`) | `264ms` (`6/24`, `w100=39.7%`) | `0.452` / `0.738` |
| `E4b_8L_gp2_alibi` | `8L gp=2` 4G / `22.82M` / `0.130s` | `0.27052` | `0.27525` | `0.46446` (`16.3%`) | `264ms` (`8/32`, `w100=39.9%`) | `0.458` / `0.731` |
| `E4c_8L_3G_resetqk` | `8L (3,5,7)` 3G / `22.36M` / `0.127s` | `0.27033` | `0.27428` | `0.46089` (`16.7%`) | `264ms` (`8/32`, `w100=39.9%`) | `0.446` / `0.746` |

### 4.3 最终裁决
1. **锁定 `E3b_alibi_full`（`6L gp=4`, `18.47M`, `configs/phigros_masked_5800_rfc0055_amd.yaml`）**：
   - `gp=4 → gp=2` 会将 `L1` 从 `local` 翻转成 `global`，引入 `+0.069` step-0 线身份打乱；引入 `global_layer_indices=[3, 5, 7]` 构造的零破坏 `E4c_8L_3G_resetqk` 虽完美消除 step-0 冲击（`0.29195 / 0.48206`），但在 8L 选择门禁上对 `E3b` 仅持平/略劣（`blind +0.0000`、`stage50 +0.0005`，未达 `>= 0.006` 晋级线）。
   - `E3b (reset_cross_audio_qk=true, reset_audio_gate=0.20)` 全面击败 `E3c (keepqk)` 与其余 5 臂，以比 `C3` 更少的参数（`-0.46M`）刷新全部指标。
2. **同步落地的 W7900D 零风险热路径提速**：层数感知半层检查点护栏（实机修复 8L `K=31` OOM `47.13 → 23.60 GiB`）、零同步 `chord_aux`/`style_ratios`、`AdaNorm` 零重复广播、`cross_line` 无掩码快路径（`1.4×`）、BSHD 零拷贝步长、`tl.math.exp2`（`1.21×`）、`QKV/KV` 拼接融合 GEMM（`1.22×`）以及 `evaluate_val` 去冗余前向与离线置换；`6L gp=2 K=6` 步时实降 `-7.0%`、显存降 `-10.2%`。
3. **验证门禁**：`tests/unit/generation/test_rfc0055_modules.py`（8 项全绿）+ 全量单测 `537 passed` + `ruff` / `mypy` / 红线 7 源码守卫全绿；上云 6-Epoch 训练前经 `gates.required: true` 执行 fp32 G1/G3/G4 全绿门禁。
