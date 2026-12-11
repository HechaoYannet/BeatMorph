# RFC-0048 — 舞台中心化感知宿主归并、遮盖测度无偏对齐、跨线竞争路由头与 Epoch 平稳发牌

- 状态：**已采纳（核心设计与全套细节已由决策者批准实施）** ｜ 提出日期：2026-12-11 ｜ 决定日期：2026-12-11
- 提出者：决策者 + 主会话
- 影响模块：`beatmorph/data/plan.py`、`beatmorph/data/cleaning.py`、`beatmorph/data/dataset.py`、`beatmorph/data/window_cache.py`、`beatmorph/generation/losses.py`、`beatmorph/generation/masks.py`、`beatmorph/generation/model.py`、`beatmorph/decoder/events.py`、`beatmorph/eval/val_metrics.py`、`beatmorph/infra/config/schema.py`、`beatmorph/infra/e2e.py`、`scripts/clean_dataset.py`、`configs/phigros_masked.yaml`
- 关联前置：[RFC-0034](RFC-0034-data-supply-throughput.md)、[RFC-0041](RFC-0041-phira-runtime-cleaning-and-censored-domain.md)、[RFC-0042](RFC-0042-peri-ln-adaln-zero-qknorm-axial-backbone.md)、[RFC-0043](RFC-0043-unbiased-measure-loss-and-continuous-masking.md)、[RFC-0044](RFC-0044-structured-spatial-and-hold-duration-heads.md)、[RFC-0045](RFC-0045-cross-window-grad-accum-and-unbiased-clipping.md)、[RFC-0047](RFC-0047-token-level-count-fill-and-reveal-commit.md)、[RFC-0049](RFC-0049-portable-compact-window-cache-v3-and-amd-training.md)

---

## 1. 背景与实证根因

本提案针对 600 谱面 1-Epoch 验证训练（`runs/verify_600charts_rfc0045/20261210-075648`，共 `5,987` 步、`47,889` 训练窗 / `449` 张有效谱面）及其后《赴大荒》（`chart_id=15831`）端到端 `.pez` 生成审查暴露出的两类结构性问题给出根因定性与系统性方案。

### 1.1 Epoch 1 后半段 `grad_norm` 与 `loss` 尖峰加剧的三重正交根因

对 `logs/loss_history.jsonl` 全量 `5,987` 步按 `500` 步分箱统计：

| Step 区间 | 活跃谱面数 | 单窗 `K` 均值 (`>50` 占比) | `diff<=4` 微批数 | `loss` 均值 / `p95` | 单事件 `lpe_p50` | `grad_norm` `p50` / `p95` / `max` | `gn > 35` 步数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1..500` | `449/449` | `21.58` (`9.5%`) | `58` | `15.57` / `28.15` | `5.91` | `29.58` / `85.98` / `279.2` | `176` |
| `1501..2000` | `442/449` | `19.92` (`5.9%`) | `50` | `8.18` / `15.30` | `2.99` | `15.19` / `29.73` / `92.6` | `15` |
| `3501..4000`（最稳谷底） | `375/449` | `19.79` (`4.4%`) | `33` | `6.77` / `13.11` | `2.46` | `14.54` / `27.62` / `65.1` | **`9`** |
| `4501..5000` | `274/449` | `19.93` (`4.2%`) | `34` | `6.43` / `12.62` | `2.23` | `15.91` / `29.66` / `64.1` | `16` |
| `5001..5500` | **`180/449`** | `21.41` (`5.7%`) | `53` | `7.00` / `14.42` | **`2.10`** | `17.30` / `40.44` / `148.5` | **`31`** |
| `5501..5987`（尾部恶化） | **`59/449`** | **`30.68` (`20.9%`)** | **`136`** | **`8.23` / `20.18`** | **`2.21`** | **`21.19` / `50.54` / `155.7`** | **`83`（`9.2×` 谷底）** |

固定留出集 `val/ratio` 全程单调下降至 `VAL@5500 = 0.320010`，训练单事件对数似然 `loss_nonempty_per_event`（`lpe_p50 = 2.10..2.21`）在尾部并未发散。后半段 `loss` 均值反弹及 `gn > 35` 尖峰频发由以下三个正交机制叠加造成：

1. **`plan_epoch` 整轮次轮转（Round-Robin）的 Epoch 尾部耗尽偏聚**：
   - [plan.py](../../beatmorph/data/plan.py#L233-L258) 按「第 `k` 轮每张谱面发 `1` 窗」全局排序（`plan_window_shuffle=true` 只打乱谱内先发哪一窗，不改变跨谱轮转寿命）。
   - 全库谱面窗口数呈强重尾分布（`min=18, p50=97, p75=119, p90=157, p95=203, max=775`）。`step ~4500`（约第 `97` 轮）后中短曲耗尽退场，`5501..5987` 仅剩 `59/449`（`13.1%`）张超长曲与高 `K` 曲（`chart_id=79463` *Soulless 5* 共 `775` 窗独占尾部 `16.4%` 微批；`K>50` 窗口占比从 `4.2%` 升至 `20.9%`；至 `step 5934` 退化为仅在 2 张谱面间交替采样）。
   - 即使按全局单 Epoch 总和看，整数轮转下任意步 $t$ 的边缘采样分布非平稳：前段高估短谱 `5.9×`、尾段高估长谱高达 `74×`，叠加余弦 `lr` 衰减（首尾 `10×`）与 AdamW 二阶矩估计滞后，直接在尾部诱发优化失配与尖峰扎堆。
2. **`difficulty <= 0` 未标定数魔王谱 × `D_cond` 分母坍缩**：
   - 尾部全部高 `loss` 尖峰步（`step 5631 / 5793 / 3355 / 4048`）经微批级重放核实，100% 命中 `difficulty = 0.0`（Phira 缺省未标定数）却实际高密度的谱面（`chart_id=43489` *Fight Against the Past*、`chart_id=84907` *Titania*，单窗 `36–52` 事件）。
   - 双重放大：训练后期 AdaLN-Zero 已学会依赖 `difficulty`，`diff=0.0` 诱使模型预测极低密度从而产生巨额 `-n log λ`；同时 [losses.py](../../beatmorph/generation/losses.py#L168-L169) 的 `measure_normalizer` 按 `0.25 * clamp_min(0.0, 4.0) = 1.0` 计算，得出 `D_cond ≈ 1.14`（较真实 `17` 级谱 `~5.5` 缩小 `4.8×`）。实测 `step 5631` 微批 `m1`（`cid=43489`）单微批 `loss_m = 198.94`、未缩放 `grad_norm = 680.88`（除以 `8` 后仍贡献 `85.11`，占整步梯度 `86%`）。
3. **`mask_lambda=true` 与 `reweight="hidden"` (`1/r`) 的双重缩放驻点偏移 + 输入茎局部雅可比虚高**：
   - **双重缩放驻点偏移**：[model.py](../../beatmorph/generation/model.py#L1185-L1188) 在 `mask_lambda=true` 时将未遮盖区域 `lam` 乘 `0`，使 `integral_term` 仅在被遮盖子域 $\Omega_{\text{occ}}$ 上积分；但 [losses.py](../../beatmorph/generation/losses.py#L289-L313) 仍沿用全域积分下的 `scale = 1/r` 仅缩放事件项：
     $$\mathcal{L} = \frac{1}{D_{\text{cond}}} \sum_{j \in \Omega_{\text{occ}}} \left( -\frac{1}{r} n_j \log \hat{\lambda}_j + \hat{\lambda}_j \Delta V_j \right) \implies \mathbb{E}\!\left[\frac{\partial\mathcal{L}}{\partial\hat{\lambda}_j}\right] = 0 \iff \hat{\lambda}^*_j = \frac{1}{r}\lambda^*_j \neq \lambda^*_j$$
     蒙特卡洛闭式优化（真值 $\lambda^* = 2.00$，`250` 步 Adam）实测：`r=0.8` 收敛到 `2.512`（理论 `2.500`）、`r=0.5` 收敛到 `3.998`（理论 `4.000`）、`r=0.2` 上冲至 `7.900`（理论极限 `10.000`）。在固定 `r=0.5` 的 `val` 上该 `2×` 偏移被未遮盖域 `lam=0` 抵消（`0.5 × 2.07 ≈ 1.037`）而隐身；在余弦遮盖训练中则迫使同一个头在 $1.05\lambda^*$（`r=0.95`）与 $6.67\lambda^*$（`r=0.15`）之间剧烈拉锯。外加稀疏窗 `r==1` 重掷失败后退化为 `r==0` 全可见分支，进一步增大步间方差。
   - **输入茎局部雅可比尺度放大**：对 `step 5576` 微批 `m5`（`K=73, 14` 事件，`single_gn = 426.28`）挂反向 Hook 实测，71 条空线平均嵌入梯度仅为 `0.006`，2 条真线平均 `4.143`，跨线相干比精确为 `1.00×`（**绝非**跨线求和放大，因此**不得**按 `K` 除损失或梯度）；真正推高全局 L2 范数的是 `FieldTokenEmbedding.visible`（`1280` 维 1-hot 稀疏输入经稠密初始化投影后均方根仅 `0.01–0.02`，反向穿过 `_RMSNorm` 放大 `50–90×`，单层梯度 `290.04`）与 `audio_align_proj`（`2048` 维特征未先归一，输入范数约 `~34×`，单层梯度 `258.72`，而 `head.cum` 仅 `13.56`），导致全程 `>92%` 的步常态触碰 `grad_clip_norm = 10.0`。

### 1.2 《赴大荒》开场菱形网格漏音与全库 `77,168` 音符空间几何审计

1. **《赴大荒》（`chart_id=15831`，`34` 线 / `1,378` 原始音符 / 清洗后 `1,284` 音符）逐线解剖**：
   - 开场 `t = 0..14.5s`：`L00..L19` 为 `rot = ±30°, raw_alpha = 50..183` 的 20 线对称菱形装饰网格（`0` 音符）；真主线 `L30`（`1,084` 音符，`15.27s` 首音）开场设为 `raw_alpha = -5` 隐藏，`L31`（`55` 音符，`23.46s` 首音）与 `L32`（`144` 音符，`75.32s` 首音）开场以 `raw_alpha = 0` 停泊在舞台中央 `(0, 0)`。
   - **击穿链路**：
     - 谱师在 `t = 37.41s`（`beat = 102.25`）借用闲置寄存器 `L00` 以 `raw_alpha = 0.0` 叠在主线附近 `(1.4, -270.0, rot=0.0°)` 放置了全线唯一 `1` 枚 `0.183s` 真 `HOLD`（`L00` 随后于 `90s` 又恢复成斜线视觉装饰）。
     - 当前整线级清洗放行了 `L00` 全曲（`kept_line_ids = (0, 30, 31, 32)`），并按升序将 `L00` 重编号为 `new_id = 0`（对 `120` 张训练谱实测，重编号后 `line_id == 0` 平均承载全谱 `56.7%` 音符，致使 `line_embedding(0)` 学到极强主线先验），同时删掉 `L01..L19` 破坏了菱形对称性。开场 `0..14.5s` 内顶着 `line_embedding(0)` 且 `alpha > 0` 的 `L00` 误导模型在菱形网格上漏出 `10` 枚（`best_step5500`）/ `25` 枚（`latest_step5000`）音符；`L31` / `L32` 因 `raw_alpha == 0` 亦在 `(0, 0)` 漏出 `5`–`9` 枚音符。
2. **全库普遍性（`50` 张训练谱、`77,168` 枚可玩音符、`908` 条保留线空间几何审计）**：
   - 清洗后平均每谱保留 **`18.2`** 条线，但承载过可见音符（`self_alpha_raw > 1`）的「真实舞台判定线」仅 `312` 条（`34.4%`，均值 **`6.2` 条/谱**，占音符 `75.1%`）；
   - **`583` 条（`64.2%`）为纯 `self_alpha_raw == 0` 透明辅助寄存器**（占音符 `24.9%`，`19,246` 枚）。将其世界坐标投影到同期可见判定线上，**`83.3%`（`16,036 / 19,246`）垂距 `<= RPE_STAGE_HALF_HEIGHT / 18.0`（即 `25` RPE 像素），`85.6%` 垂距 `<= RPE_STAGE_HALF_HEIGHT / 7.5`**，仅 `3.6%`（占全库音符）为远离所有可见线的纯悬空音符。

---

## 2. 决策与核心提议（`R1`–`R6`）

> **边界前提（决策者裁定）**：**训练与推理阶段的生成主干输入线轴均只包含「有用工作判定线」（及必要的 `driver_only` 刚体驱动父线，其 `valid_domain_mask=False`），绝不在训练期混入 0 音符装饰干扰线作为负例**。推理期假定条件模板已剥离纯装饰线，并在导出前经 `restore_full_lines` 原样插回完整模板。

### R1：`plan_epoch` 谱内分层均匀抖动发牌（Stratified Uniform Jitter）

1. 在 [beatmorph/data/plan.py](../../beatmorph/data/plan.py) 的 `plan_epoch` 中（`window_shuffle=True` 路径），将全局跨桶块排序键从离散整数轮次 `k` 改为谱内分层均匀抖动键值：
   $$\tau_{c, j} = \frac{j + U_{c, j}}{M_c} \in [0, 1), \quad U_{c, j} \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(0, 1)$$
   其中 $M_c$ 为第 $c$ 张谱面按块长 `block` 切分后的块数，$j \in \{0, \dots, M_c - 1\}$ 为洗牌后的块序，随机流仍由 `(seed, epoch)` 经排序行序确定性派生，保持跨 `data.workers` 逐位一致与同桶同批约束。
2. **统计无偏性与低方差性质**：对单谱任意一块，$\tau_{c, j} \sim \mathcal{U}\!\left(\frac{j}{M_c}, \frac{j+1}{M_c}\right)$，故 $M_c$ 个互不相交区间的等权混合使全库每一个窗口 $w_i$ 在整个时间轴上的边缘分布精确为 $\mathcal{U}(0, 1)$：
   $$\forall t \in [1, T_{\max}],\quad \mathbb{E}[\bar{g}_t \mid \theta_t] = \frac{1}{N}\sum_{i=1}^N \nabla_\theta \mathcal{L}(w_i; \theta_t) = \nabla_\theta \mathcal{J}(\theta_t)$$
   同时同谱块在时间上负相关互斥均匀铺开，不会在同一 `8`-微批累积步内扎堆，降低步级梯度方差并消除尾部 59 谱偏聚。

### R2：`difficulty <= 0` 未标定数谱面的物量密度单调回填

1. 在 [scripts/clean_dataset.py](../../scripts/clean_dataset.py) 清洗汇总阶段，利用全库有效定数谱面（`difficulty > 0`）建立清洗后「有效音符密度（NPS）$\to$ 定数分位点」单调映射表；对 `difficulty <= 0` 或非有限定数谱面按自身清洗后 NPS 回填等效定数 $\hat{d}_{\text{eff}}$，并在 `charts_clean.jsonl` 与 `pairs.json` 记录 `difficulty_imputed: true` 与 `difficulty_raw`。
2. `ChartPairDataset` 同步增加定数合法性防线，消除 `diff = 0.0` 条件矛盾与 `D_cond` 的 `4.8×` 分母坍缩。

### R3：遮盖子域 $\Omega_{\text{occ}}$ 1:1 泊松测度无偏对齐与输入茎稳幅

1. **子域 1:1 无偏配对（修复 `mask_lambda=true` + `1/r` 驻点偏移）**：
   - 当模型开启 `mask_lambda=true`（仅在遮盖域 $\Omega_{\text{occ}} = \text{occlusion} \cap \text{valid\_domain}$ 输出非零 $\hat{\lambda}$）时，事件项与积分项已位于完全相同的子域上。此时 [losses.py](../../beatmorph/generation/losses.py) 不得再对事件项单边乘以 $1/r$（即 `scale = 1.0`），而是将**整式**除以仅依赖被遮盖有效域条件测度的归一化子：
     $$\mathcal{L}_{\text{occ}} = \frac{\sum_{j \in \Omega_{\text{occ}}} \big( -n_j \log \hat{\lambda}_j + \hat{\lambda}_j \Delta V_j \big)}{D_{\text{cond}}(\Omega_{\text{occ}})}$$
     $$D_{\text{cond}}(\Omega_{\text{occ}}) = \max\Big(\sum_{b=1}^B \rho_{\text{ref}}(\text{difficulty}_b) \cdot \text{mean\_occ\_valid\_sec}_b,\; D_{\min}\Big)$$
     （其中 $\rho_{\text{ref}}(d)$ 沿用 `RFC-0043` 派生公式，$D_{\min} = 0.25$ 防止极端极小遮盖片除零）。整式同除条件确定性标量后，对**任意** $r \in (0, 1]$ 均有 $\mathbb{E}[\nabla \mathcal{L}_{\text{occ}} \mid x, \Omega_{\text{occ}}] = 0 \iff \hat{\lambda}^*_j \equiv \lambda^*_j$，消除 $r \in [0.15, 0.95]$ 间的 `1.05×..6.67×` 驻点拉锯。
   - **解除 `r == 1.0` 禁令并废除非空窗 `r == 0` 退化**：在子域 1:1 配对模式下，`r == 1.0` 不存在除零奇点且对应端到端推理首步全空白生成初态，允许 `r == 1.0` 直接训练；移除 `build_event_token_occlusion_from_sparse` / `ChartPairDataset` 中非空窗因 `r >= 1` 重掷失败后退化回 `r == 0` 全可见前向的 OOD 分支。
   - **验证指标同口径修正**：[val_metrics.py](../../beatmorph/eval/val_metrics.py) 在子域模式下同步使用子域常数基线与子域校准比 `val/pred_over_true = Σ∫_{Ω_occ} λ̂ dV / Σ N_occ`，消除 `0.5 × 2 = 1` 假抵消。
2. **输入茎（Input Stem）局部雅可比稳幅**：
   - 将 `FieldTokenEmbedding.visible`（见 [model.py](../../beatmorph/generation/model.py#L603-L660)）面对稀疏输入的初始化增益与前向缩放对齐到 `O(1)` 均方根尺度（避免 `_RMSNorm` 反向放大 `50–90×`）；
   - 在 `audio_align_proj` 前对拼接特征 `[current, delta]`（`2 * audio_dim` 维）施加 `_RMSNorm` 或 `1 / sqrt(2 * audio_dim)` 尺度归一，使输入茎、主干与输出头处于同一梯度量级，`clip_grad_norm_` 回归防偶发尖峰护栏本意。

### R4：感知宿主线几何归并（Shadow-Note Rebinding）与 `self_alpha_raw > 0` 舞台在场契约

1. **透明叠线音符投影归并回可见宿主线（清洗阶段 `clean_chart_for_training`）**：
   - 阈值由契约舞台常量派生（严禁硬编码字面值）：`REBIND_MAX_PERP_DIST = RPE_STAGE_HALF_HEIGHT / 18.0`（对应 `25.0` RPE 单位）、`REBIND_HOST_MIN_ALPHA = RPE_ALPHA_MAX / 255.0`（即 `alpha_raw > 1.0`）。
   - 对命中时刻本线透明（`self_alpha_raw <= REBIND_HOST_MIN_ALPHA`）的可玩音符，计算其命中世界坐标（`HOLD` 同步检验起点与终点），在同期所有可见工作判定线（`self_alpha_raw > REBIND_HOST_MIN_ALPHA` 且 `attach_ui is None`）中寻找最小垂直距离宿主线 $m^*$：
     - 若垂直距离 `<= REBIND_MAX_PERP_DIST` 且投影局部坐标 `|proj_x| <= RPE_STAGE_HALF_WIDTH`（`HOLD` 两端须落在同一可见宿主线邻域内）：将该音符无损**重绑**至宿主线 $m^*$（更新 `line_id = m*`、`position_x = proj_x`、当 $\cos(\theta_k - \theta_{m^*}) < 0$ 时翻转 `side`、按两线瞬时流速比折算 `note.speed`）。
     - 无法匹配任何可见宿主线的残余纯悬空/透明借线音符（全库约 `3.6%`）按 Tier-B `unhosted_invisible_note` 剥离并在混合真线上做 $\pm 0.5$ 拍右删失；由此仅靠 `alpha == 0` 叠线客串的寄存器（如《赴大荒》`L00` 与纯影子线 `L31`）自然净空并完整退回装饰旁路，真实舞台工作线数 `K` 从 `~18.2` 收敛到 `~6.2`。
2. **确立统一舞台在场契约：`工作可承载音符 ⇔ self_alpha_raw(τ) > 0`（零真值时间泄漏）**：
   - **训练侧**：所有保留的有用工作线**完整保留全曲 `[0, T]` 时长**；其 `self_alpha_raw(τ) <= 0`（未登场或变透明退场）期间（除 Tier-B 剥离删失邻域外）**保持 `valid_domain_mask = True` 且目标计数 `0`**，保留 $+\int\hat{\lambda}\,dV$ 误报惩罚以教会模型「线变透明即退场停火」，严禁按真值音符时段截断线或屏蔽空闲段（彻底杜绝幸存者偏见泄漏）。
   - **解码与复检侧**：[events.py](../../beatmorph/decoder/events.py) 的 `filter_field_events_by_line` 与 `keep_scorable_notes` 在带 `alpha` 轨的线上将拦截判据从 `raw_alpha < 0.0` 升级为 `raw_alpha <= 0.0`（或与宿主归并阈值一致），物理双保险拦截未登场/已退场透明线上（如 `L32` 开场 `alpha=0` 待机段）的残余解码点。

### R5：训练期 `K` 轴随机槽位置换（Random Line-Axis Slot Permutation）

- 在训练取样输出到 `FieldBatch` 前（或 `ChartPairDataset.__getitem__` 训练模式），按窗口派生确定性种子生成长度为 `K` 的随机排列 $\pi$，同步置换 `line_tracks`、`counts`、`occlusion`、`valid_domain_mask` 的 `K` 轴（`val` 与 `e2e` 推理保持原序）。
- 彻底消除 RPEJSON 建线数组顺序导致的 `line_id = 0`（承载 `56.7%` 音符）伪先验，同时完整保留 `line_embedding` 的线身份槽位区分能力（满足 [Plan 04 §3.3-2](../../docs/plans/04-generation.md#L123) 排列敏感性契约测试）。

### R6：全舞台总强度 $\times$ 跨线竞争路由结构化输出头

依据泊松点过程叠加与稀疏化定理，在 `ModelConfig` / `ModelSchema` 新增 `stage_routing: bool = False`（默认 `False` 兼容存量单测，`configs/phigros_masked.yaml` 设为 `true`），对 `FieldHead(mode="factorized")` 的单拍总强度进行等价结构分解：

$$\Delta\Lambda_{k,\tau} = \Delta\Lambda_{\text{stage}}(\tau) \cdot p(k \mid \tau)$$

1. **全舞台总强度分支 $\Delta\Lambda_{\text{stage}}(\tau)$**：对每拍隐状态 $h_{b,k,\tau}$ 沿有效线 `line_mask` 做 `masked mean` 与 `masked max` 池化并拼接该拍对齐音频条件特征，经 `stage_cum_head` + 限制后 $\text{tau\_bias}$ + `softplus` 输出全舞台单拍总期望事件数 $\Delta\Lambda_{\text{stage}}(\tau) \ge 0$。
2. **跨线竞争路由分支 $p(k \mid \tau)$**：经 `line_route_head(h_{b,k,\tau})` 输出每线路由 logit，对 `~line_mask`（padding 线）置 $-\infty$ 后沿 $K$ 维取 `log_softmax` 得 $\log p(k \mid \tau)$（满足 $\sum_{k=1}^K p(k \mid \tau) \equiv 1$）。
   - **安全约束**：不在头内对 `alpha <= 0` 的工作线硬置 $-\infty$，保证 `evaluate_val` 的 `track_zero` 全零干预臂及全零轨道单测永不因全线 `alpha==0` 产生全 $-\infty$ Softmax `NaN`；透明退场行为由模型在 `R4` 训练损失监督下自主学得，并在推理后处理由 `R4` 物理闸门兜底。
3. **无偏损失诱导与向下游零侵入**：
   - 将 $\Delta\Lambda_{k,\tau} = \Delta\Lambda_{\text{stage}}(\tau) \cdot p(k \mid \tau)$ 代入多线泊松 NLL 后自动恒等分解为「对 `K` 守恒的全舞台节拍密度拟合」+「跨线竞争路由似然」，**不引入任何额外分类损失**，严格满足 Plan 04 §3.3-4 红线；
   - `FieldHead` 仍向外输出标准 `(lam, cum, cell_prob, log_lam)`，`sampling.py` 与 `decoder` 无需更改即可收益于跨线守恒特性。
4. **缓存版本同步**：因 `R2` 与 `R4` 改变了窗口特征、清洗目标与 `valid_domain_mask` 物化内容，实施时须递增 [window_cache.py](../../beatmorph/data/window_cache.py) 缓存格式版本号（若与 [RFC-0049](RFC-0049-portable-compact-window-cache-v3-and-amd-training.md) 合并实施则合入其缓存格式递增）并强制重建窗口缓存，确保无旧缓存混读。

---

## 3. 备选方案（已否决及依据）

1. **在训练期按比例混入 0 音符装饰干扰线作为负例（否决）**：决策者明确裁定「推理阶段仅包含有用判定线」是必要前提；强行混入装饰干扰线既违背推理期分布假设，又无谓推高训练期 `K` 与计算开销。
2. **按有效线数 `K` 缩小损失或梯度（否决）**：`step 5576 m5 (K=73)` 张量级反向 Hook 实测 71 条空线均方梯度仅 `0.006`、跨线相干比 `1.00×`；音乐总音符数不随 `K` 线性增长，除以 `K` 会将高 `K` 谱真音符梯度缩小 `K` 倍而毁掉多线拟合。
3. **按真值音符出现时段裁剪线时长或在空闲段置 `valid_domain_mask = False`（否决）**：造成「存在线即必有音符」的幸存者先验泄漏，且删除空闲段 $+\int\hat{\lambda}\,dV$ 惩罚会诱导模型在空闲段与表演段输出高密度假阳性。

---

## 4. 验收判据

1. **契约与数学单测全绿**：
   - `plan_epoch` 分层均匀抖动全覆盖不重不漏、任意 500 步分片长/短谱与 `K` 分布平稳；
   - `masked_poisson_loss` 子域 1:1 配对在蒙特卡洛 $r \in \{0.2, 0.5, 0.8, 1.0\}$ 上无偏恢复 $\hat{\lambda}^* \equiv \lambda^*$；
   - `clean_chart_for_training` 透明叠线宿主重绑（含旋转线正反面 `side` 翻转、速度比折算与 `HOLD` 起止一致校验）；
   - `MaskedFieldModel(stage_routing=True)` 对交换两条真线的排列敏感性、全零轨道 / `padding` 线零 `NaN` 契约、双路积分相对误差 `< 1e-6` 与 `G1 / G3 / G4` 门禁全绿。
2. **600 谱面 1-Epoch 复验指标**：
   - 尾部 `5501..5987` 活跃谱面占比与 `K` 均值保持全轮平稳，`gn > 35` 尖峰较 `83` 步大幅收敛且 `val/ratio`、`val/nll_shuffled_delta > 0`、子域 `val/pred_over_true ∈ [0.9, 1.1]` 全面达标。
3. **《赴大荒》端到端 `.pez` 验收**：
   - 开场 `0..14.5s` 菱形网格（及 `alpha == 0` 待机段）音符数为 **`0`**，主谱音乐段节拍与手感正常且 `violations == []` 合法导出。
