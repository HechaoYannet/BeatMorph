# RFC-0057 — 训推一致性根治架构：无孤儿物理推理闭环（Tier 0）与自生成展开/噪声前缀训练（Tier 1）

- 状态：采纳 ｜ 提出日期：2026-12-17 ｜ 决定日期：2026-12-17
- 提出者：BeatMorph 核心研发（基于前沿文献对齐调研 + Phase 0 零重训九臂隔离验证 + Phase 1 W7900D 六臂消融实证）
- 影响模块：Plan 04 / 05 / 07（`beatmorph/generation/batch.py`、`beatmorph/generation/model.py`、`beatmorph/generation/sampling.py`、`beatmorph/generation/rollout_train.py`、`beatmorph/decoder/thinning.py`、`beatmorph/infra/e2e.py`、`beatmorph/infra/config/schema.py`、`beatmorph/infra/train_loop.py`、`configs/phigros_masked_5800_rfc0057_amd.yaml`）

---

## 1. 背景与实证根因

`C5`（RFC-0056）3.5 Epoch 长训以 `val/ratio = 0.24913`、`blind gap_x = -0.007`、`chord_head AUROC = 0.8393` 创下训练态标尺历史新高，但离线 **Mirror Gap 分解探针** 与端到端三曲审计揭示了制约真谱质量的三大训推鸿沟：

1. **曝光偏差主导总鸿沟（占总训推 NLL 差的 63–74%）**：在 80 个非空分层验证窗上，`C5` 真实自生成展开 NLL 在 `occ=0.50` 下达 `0.51283`（`dExp = +0.13391`、`pot = 0.643`），到 `occ=0.30` 时进一步恶化至 `0.61719`（`dExp = +0.30043`、`pot` 塌缩至 `0.419`）——源于训练期 100% 喂入干净 GT 可见上下文且 `C5` 强音频正则拉低了盲生 `pot = 0.817`，触发迭代采样稀疏坍缩螺旋。
2. **推理期三大确定性失配（零重训可修复）**：
   - 不可见/装饰/静止线在采样期未被 `valid_domain_mask` 掩蔽，导致 3 曲累计产生 `185` 枚死线幻觉并污染后续迭代步骤的可见上下文；
   - `marginal_counts` 对 5 通道联合采样会生成孤儿 `HOLD_END` 并叠加硬截断 `<0.16` 抹杀低密度辅线，同时 `argmax_x` 产生过度自信尖峰；
   - 已训好的高精度 `chord_head`（AUROC `0.8393`）在推理期完全闲置，单线独立亚泊松采样因 `μ_k < 1.0` 存在多押并发率天花板（`15831` `18.7%` / `83696` `31.6%` vs GT `62%`）。
3. **跨窗前缀未经历噪声续写训练**：重叠滑窗推理需面对含误差的自生成前缀，标准干净 MCAR 训练缺乏对应条件分布覆盖。

---

## 2. 经实证裁决采纳的方案

### 2.1 Tier 0：零额外参数、全量实证胜出的推理闭环升级

1. **T0-3A — 整曲向量化 `valid_domain_mask` 采样期前置掩蔽（`beatmorph/infra/e2e.py`、`beatmorph/generation/sampling.py`）**：
   - 新增 `build_song_valid_domain_mask`，利用 `line_tracks_at(..., world_space=True)` 一次性求值整曲世界系位姿与自线 `alpha`/`speed`，仅在速度过零/变号 5s 风险窗内回落精确 `pre_hit_approach_horizon`（单曲耗时由 `39.4s` 降至 **`0.06s–4.9s`，提速 650×**）；
   - `sample(...)` 每步前向对 `output.lam` 施加 `batch.valid_domain_mask` 掩蔽（保持 `cell_prob` 归一化与双路积分不变量）；三曲后处理丢弃幻觉由 `185 → 0–1`（消除 `99.5%`）、`unpaired_holds → 0`。
2. **T0-3B — 无孤儿 Hold 安全随机状态回填 `state_fill="holdsafe_counts"`（`beatmorph/generation/sampling.py`）**：
   - 仅在当步新揭开切片 `chosen_bt & slice_occ` 上抽取 4 起手通道（`TAP/DRAG/HOLD/FLICK`），移除 `<0.16` 辅线截断，以温度 `x_temperature=0.35` 与轻度补偿 `state_fill_rate_scale=1.05` 采样；
   - 抽中 `HOLD` 起点后沿 `(k, x ± tol, s)` 纤维解析终点 `t_end`：若已揭开立即写入，若仍遮盖则入队 `pending_hold_ends` 等待 `t_end` 揭开瞬间写入——严格保证 `(state != 0) & occlusion == 0` 且 **零孤儿 `HOLD_END`**（实测修复孤儿泄漏后 `C5` `83696` `F1@50` 从 `0.6537 → 0.6752`、`tAcc` 升至 `0.586`、`tTVD` 降至 `0.079`）。
3. **T0-3C — `chord_head` 零开销暴露与舞台离散 Copula 多押解码（`beatmorph/generation/batch.py`、`beatmorph/generation/model.py`、`beatmorph/decoder/thinning.py`）**：
   - `FieldHead.forward_with_chord` 复用已算好的 `h_pool` 零额外算力输出 `FieldOutput.chord_logits (B, T, 4)`，`sample(...)` 随揭示步同步提交；
   - `decode_thinning` 在 `p(N≥2) ≥ 0.40` 且舞台起手期望 `≥ 0.35` 的时间片上启用舞台级离散 Copula 并发采样（保留线内贴图硬核 NMS 与 `TAP ↔ DRAG/FLICK` 复合豁免及纤维耦合 `HOLD_END`），在低多押守卫曲 `73532`（GT `28.6%`）上自适应维持 `34–38%` 无滥发，高多押曲 `83696` 多押率由 `31.6% → 56.2%`。
4. **Hold 安全前缀构造（`beatmorph/infra/e2e.py`）**：`_build_prefix_tensors` 过滤跨越前缀边界的未闭合 `HOLD_START`/`HOLD_END`，消除重叠续写时的残缺 Hold 注入。

### 2.2 Tier 1：自生成展开 + 噪声可见上下文 + Diffusion-Forcing 噪声前缀训练（C6）

新增 `beatmorph/generation/rollout_train.py`（`ConsistencyTrainConfig` + 确定性步级 RNG），接入 `OptimConfig` 与 `train_loop.py`（全 0 时零开销关闭），经 W7900D 6 臂消融（`R0–R5`，4k 步/臂 @ `B=32`）裁决锁定 **`R5` 平衡配方**用于生产 `C6`（`configs/phigros_masked_5800_rfc0057_amd.yaml`）：

- **微批路由配比**：`35%` 干净 GT + `25%` 噪声可见上下文（`jitter=1.5, drop=0.12, flip=0.04`）+ `25%` 精确 2 步无孤儿自生成展开（Step-1 `@no_grad` 复用分层锚点排序并屏蔽 `HOLD_END`，Step-2 监督精确 GT 泊松 NLL）+ `15%` Diffusion-Forcing 噪声因果前缀（`1–2` 拍，长度由 `SUBDIVISIONS_PER_BEAT` 派生）；
- **抗稀疏坍缩校准**：适度回调 `C5` 过重音频正则至 `noise=0.04 / fdrop=0.12 / tmask=0.25 / tdrop=0.10` + `x_smooth_blind=0.90` + `audio_weight_decay=0.03` + fp32 GPU EMA `0.999`；
- **起点与预算**：直接从 `C5_best_47k`（`best.pt`，EMA `val/ratio=0.24913`）热启动，Cosine LR `8e-5 → 8e-6` 跑 `30,000` 步（约 `1.5 Epoch`、`~1.65 GPU-hours` on W7900D），零参数扩容（锁定 `6L-256d / 18.47M`）。

---

## 3. 经实验证伪并明文拒绝的备选方案

所有下列候选已在本地 RTX 5070 或云端 W7900D 受控实验中定量证伪，**不得合入主线**：

| 候选方案 | 证伪实测数据 | 拒绝理由 |
|---------|-------------|---------|
| **T0-1A**（迭代中段 RCR 重遮盖） | `15831 dx 170 → 237px`，`83696 F1` 下降 | 破坏已建连贯空间轨迹 |
| **T0-1B**（末步 `G=2` 棋盘格双折重估） | 即使零孤儿 `HOLD` 比例仍暴涨 `2.5–4.5×`（`5.3%→23.6%`），`tAcc` 跌 `0.586→0.459` | 周期 2-bin 交替遮盖属 OOD 拓扑，且无 `gfold` 的 `V_clean_FIX` 已全面更优且快 20% |
| **T0-2**（Fast-dLLM++ Fréchet 轮廓截断） | `83696 F1 -0.022 / cF1 -0.035 / tAcc -6.4pp` | 过严轮廓门控压制正常并行多押锚点 |
| **T0-4**（`tau_start_bins` 改 `actual_start_bin`） | `15831 cF1@25` 崩跌 `0.447 → 0.254` | 破坏拍内周期相位对齐，原 `base_start_bin` 口径正确 |
| **T1-2**（`Add-Thin` 全 `tok_occ=True` 事件稀疏化） | `blind 0.458 → 0.464`，`pot 0.861 → 0.807`，`step1 ce_ch 0.602 → 0.873`，`x@4 0.151 → 0.099` | 与纯盲生共享 `tok_occ=True` 导致 `occ=1.0` 语义污染 |

---

## 4. 关键定量验证汇总（Phase 0 + Phase 1）

- **Mirror Gap（80 非空分层窗）**：相对 `C5`（`occ=0.85 self=0.44958 / dExp=+0.10114`、`step1 x@4=0.176 / pot=0.892`），`R5` 仅 4,000 步即降至 `occ=0.85 self=0.43881 / dExp=+0.06074`（曝光偏差 `-40%`），`step1 x@4` 跃升至 **`0.200`**（全 7 模型最高）、`pot` 稳至 **`0.920`**；
- **端到端三曲审计（OOD `83696` / Test `15831` / 守卫 `73532`，100% 合法）**：
  - `C5 V0` → `R5 + Tier 0 (ov=0)`：`83696` `F1@50 0.6287 → 0.6703`、`calF1@25 0.6151 → 0.6603`、`chd 31.6% → 56.2%`、`tTVD 0.098`、`drop 113 → 2`、`unp 6 → 0`；
  - `R5 + Tier 0 (ov=2` Diffusion-Forcing 前缀续写`)`：`15831` `F1@50 = 0.2620 / tAcc = 0.605 / lAcc = 1.000 / lTVD = 0.014 / drop=0+0`；`83696` `tAcc = 0.593 / dx = 165.6px / chd = 57.5% / tTVD = 0.094`。

---

## 5. 关联

- 前置研究报告：[train_inference_consistency_research.md](file:///C:/Users/UnSultan/.gemini/antigravity/brain/36942625-5132-4195-98a5-01848b044e33/train_inference_consistency_research.md)
- 上游基座与校准：RFC-0055（Audio-ALiBi / `occ_cond` / `chord_head`）、RFC-0056（抗音频记忆化 / EMA / `best_blind.pt`）

## 附录 A：首轮 C6 后半段 `blind_ratio` 恶化根因与 `C6-v2` 修正（2026-12-17）

- **观测现象**：首轮 `C6`（30,000 步）在 `step 5k`（`best_blind=0.45471`）与 `step 8k`（`best=0.27186`）达优后，第 `10k` 步起 `val/blind_ratio` 跳涨并持续恶化至 `0.46420`（`step 30k`）。
- **因果定位（双向权重置换 + Train/Val 泛化差 + 6 组 10k 消融 + WiSE-FT 几何）**：
  1. **92% 盲生过拟合集中于 `layers.3..5`**（`C6_30k` `trBL 0.4424→0.4263` 而 `vlBL 0.4547→0.4642`，`gapBL` 翻倍 `+0.0187→+0.0380`；仅回退 `layers.3..5` 至 `C5` 立刻将 `vlBL` 压至 `0.44997`、`gapBL` 压回 `+0.02031`；音频通路实为净正向，证伪“音频记忆化”猜想）；`occ_cond` 漂移拉坏低遮盖 Mirror Gap（`m30 +0.079`）。
  2. **硬冻结（`α_high=0`）与纯重正则均次优**：硬冻结配轻正则会引发“水床效应”（过拟合转移进 `L0..2+head`），配 `C5` 重正则则压死盲生学习（`vlBL=0.459–0.461`）。
  3. **分层 `WiSE-FT` 实证帕累托最优点**：`WiSE(α_low=1.00, α_high=0.25–0.35)` 同时创全项目新低 `vlBL=0.45249`、`df_suffix=0.31922`、`m30=0.59151`、`gapBL=+0.0241`。
- **`C6-v2` 工程落地**（[phigros_masked_5800_rfc0057_v2_amd.yaml](../../configs/phigros_masked_5800_rfc0057_v2_amd.yaml)）：
  - `OptimConfig` 新增 `freeze_prefixes` 与解耦非对称 **L2-SP 权重锚定 + 分层差异学习率**（`anchor_l2_weight=0.4`、`anchor_high_prefixes=["layers.3.","layers.4.","layers.5.","occ_cond_"]`、`anchor_high_l2_weight=6.0`、`anchor_high_lr_scale=0.30`），在优化步内以 `torch._foreach_lerp_` 零开销原生收敛至 `(α_low≈1.0, α_high≈0.30)`；
  - 有效盲生占比由 `15%` 补回 `25%`（`full_mask_prob=0.385`），一致性配比调至 `20/20/15`（`vis_drop=0.08`），适中音频正则（`0.045/0.14/0.25/0.12`, `x_smooth_blind=1.00`），训练 `20,000` 步（`1.0` Epoch）。

## 附录 B：RFC-0057 v3 盲生突破 `< 0.450` 因果发现（2026-12-18）

`C6-v2` 经 10 分钟固定监控在 `step 8,200` 证实完全封死过拟合（`L3..5` 漂移锁在 `0.010–0.012`），但过紧的高层锚定（`λ_high=6.0`）与传统正则将 `val/blind_ratio` 锁在 `0.4568`（`mech_interp` 512 窗同口径）。经四轮正交消融（`V1 / M1-M2 / J1-J3 / K1-K4`），发现并根治了三处此前未被触及的物理瓶颈：

1. **精确 Phigros $\mathbb{Z}_2$ 水平镜像（半开 `floor` 格边界奇偶分裂）**：
   - Phigros 谱面 8 等分主轨（`x = 0, ±W/8, ±W/4, ±3W/8`，含占全库 `~12%`、`28×` 尖峰的中心格 `bin 64`）落在 `floor((x+W/2)/dx)` 的精确整数格边界，满足 `bin(-x) = x_bins - ex`；其余全部格内坐标（`±405, ±380, ±202.5...`）满足 `bin(-x) = (x_bins - 1) - ex`。
   - `C5` `val_occ50` 实测：`orig = 0.21675`，粗映射 `127-ex = 0.28666`（`+0.070`），粗映射 `clamp(128-ex) = 0.32655`（`+0.110`），精确 `octant-mod8` 映射 **`0.21733`（`Δ = +0.00058`，99.5% 精确不变性）**；落地为 `build_exact_z2_x_lut` / `mirror_batch_exact_z2` 与 `data.horizontal_mirror_prob`。
2. **消除泊松点过程 Jensen 不等式塌缩**：
   - 泊松损失 $\int \exp(z)\,\mathrm{d}V - \sum z$ 在训练期隐态/音频噪声下满足 $\mathbb{E}[\exp(z+\varepsilon)] = \exp(z+\tfrac{1}{2}\sigma_\varepsilon^2) > \exp(z)$，迫使模型系统性压低对数率（`M2` `dropout=0.15` + 重音频遮蔽导致验证态 `pot` 跌至 `0.805`、`tim` 退化至 `-0.911`）。
   - 结合附录 A 已证 `audio_all` 不引发过拟合，将 `dropout` 降至 `0.0`、`track_dropout` 降至 `0.01` 并采用极轻音频正则后，`pot` 跃升至 **`0.92–0.94`**、`tim` 推进至 **`-0.974`**（新纪录），配合精确镜像与仅高层 L2-SP（`λ_high=4.0`）仍保持零过拟合。
3. **盲态尖峰保真平滑 + 盲态起手通道平滑 + 适量一致性正增益**：
   - `x_smooth_blind_sigma_bins = 0.55` 叠加 `x_uniform_blind_eps = 0.045` 保留中心格与 8 等分主轨尖峰并用均匀底噪兜底远端错轨 NLL，`ce_x` 创全项目新低 **`4.309`**（较 `C5` `-0.086`）；
   - `chan_smooth_blind_eps = 0.05`（质量守恒、仅作用于起手 4 通道并保护 `HOLD_END`）将盲态通道过度自信 `gC` 从 `+0.075` 精准归零至 `+0.005`；
   - `K1 (cons=20%)` vs `K2 (cons=0%)` 严格 A/B 对照实证：适量 RFC-0057 一致性本身将 `vlBL` 再拉低 **`-0.0020`**（`0.45042 vs 0.45266`）并压低全部 Mirror Gap 与 DF-suffix；
   - 综合代表臂 `K3` 全程 5/5 检查点压在 `0.450` 以下（**`vlBL = 0.44813 @ 3k / 0.44845 @ 4k`**，较 `C5` **`-0.01300`**、较 `C6_5k` **`-0.00658`**，`vl50 = 0.2602`，`m30 = 0.5686`，`df = 0.3268`）。生产配置固化为 `configs/phigros_masked_5800_rfc0057_v3_amd.yaml`。
