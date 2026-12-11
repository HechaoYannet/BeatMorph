# RFC-0050 — 物理可玩硬核排斥解码、MCAR 信息中性双分支遮盖与舞台时间片分层采样

- 状态：**已采纳（实现与 600 谱面 `batch_size=2` 2-Epoch 全链路实测通过）** ｜ 提出日期：2026-12-11 ｜ 更新日期：2026-12-11
- 提出者：主会话（依据 600 谱面 2-Epoch CUDA E2E 试玩诊断、梯度尖峰审计与 569 首清洗语料实证统计）
- 影响模块：`beatmorph/core/contracts/phigros.py`、`beatmorph/core/contracts/__init__.py`、`beatmorph/decoder/events.py`、`beatmorph/decoder/thinning.py`、`beatmorph/decoder/pipeline.py`、`beatmorph/generation/masks.py`、`beatmorph/generation/sampling.py`、`beatmorph/data/dataset.py`、`beatmorph/data/window_cache.py`、`beatmorph/infra/e2e.py`
- 关联前置：[RFC-0029](RFC-0029-phigros-continuous-chart-generation.md)、[RFC-0030](RFC-0030-decoder-export-contract-ownership.md)、[RFC-0040](RFC-0040-time-base-and-format-grid.md)、[RFC-0044](RFC-0044-structured-spatial-and-hold-duration-heads.md)、[RFC-0047](RFC-0047-token-level-count-fill-and-reveal-commit.md)、[RFC-0048](RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md)

---

## 1. 问题诊断与 569 首真实语料实证审计

600 谱面 v3 基线训练（`runs/verify_600charts_rfc0048_49/20261210-205556`，`step 13000`，`best.pt val/ratio = 0.353659`）与《赴大荒》（`chart_id=15831`，定数 `15.3`）端到端生成暴露出四大机理问题（注：`step 12797` 的 `grad_norm = 110.7` 经微批回放验证为 `chart_id=80464`（定数 `19.4`、`peak 1s = 120 NPS`、单窗 99 事件 = 参考密度 `34.5×`）造成的正常高密泊松得分梯度，各层梯度范数健康、零非有限值）：

1. **贴图 ~80% 重叠与无间隔蓝键横条**：旧 `ogata_thinning` 对同拍多事件在模糊空间分布 $p(x \mid k, \tau)$ 上做独立有放回抽样（无空间排斥），在禁区 $1 < |\Delta x| < W_{\text{note}}$ 内产生 `76` 对（舞台距离 `< 35` RPE 达 `13` 对）重叠音符与 `16` 组同刻 $\ge 3$ 蓝键横条。
2. **泊松过离散（$\text{Var}(N)=\mathbb{E}[N]$）放大假多押**：在强拍 $\Delta\Lambda \approx 1.6\text{–}2.0$ 处，泊松抽样以 `21.7%–32.3%` 概率抽出 3/4 押，且在真有音符但期望 `< 1.0` 的拍点以 $e^{-\Lambda}$ 概率抽成 `0` 个音符。
3. **Hold 配对断裂与 `0-time Hold` 吞音**：旧 `e2e.py` 导出仅存活 **1 条 Hold**，却丢弃 **`52` 条无终点 `HOLD_START`** 与 **`71` 个孤儿 `HOLD_END`**（蒸发 `123` 个事件）。
4. **`r=1.0` 全遮盖零上下文密度收缩（音符偏少的主因）与 8 步采样首步冻结**：
   - 全谱期望从真谱 `1,277` 跌至 `822.3`（与全验证集 `val/pred_over_true @r=0.5 = 0.8874` vs `@r=1.0 = 0.6502` 同源）；
   - 原 `build_event_token_occlusion_from_sparse` 按事件权重累加后调用 `dilute_with_empty_tokens`，使 **100% 全窗遮盖率** 对空窗 `N=0` 为 `0%`、稀疏窗 `N=1..10` 为 **`52.4%`**、密集副歌窗 `N>=20` 仅 **`23.0%`**（相差 `2.3×`），导致全遮盖训练集平均事件数比部分遮盖低 `26.7%`（`11.61` vs `15.83`），训练出一阶贝叶斯先验收缩；
   - `SamplingConfig(confidence="event_count")` 在 **Step 1（`r=1.0` 零上下文）就一次性提交了全曲 `92.8%` 的期望事件**（Steps 3–8 仅剩 `0.4%`），无法享受多步双向上下文。

为确保所有修正符合真实语料规律，先使用 24 核并发对 `charts_clean_600_v3.jsonl` 全量 **569 首清洗后真实谱面**（`578,747` 个活跃 `1/48` 拍、`462,386` 对同线同侧同刻音符对、`105,477` 条原始 Hold）完成精确普查：

### 1.1 真实语料每拍（1/48 拍）基数分布与复杂多押实证

- **全场活跃拍事件数分布**（5 通道含 `HOLD_END` 与同坐标复合叠键，共 `578,747` 拍）：
  `1`: `66.40%`，`2`: `28.13%`，`3`: `3.89%`，`4`: `1.25%`，**`5..12+`: 合计 `1,874` 拍（`0.32%`；在 `difficulty >= 17` 谱面中 `>= 3` 独立落点占比达 `7.35%`，`>= 5` 场事件占比达 `0.70%`）**。
- **`>= 5` 场事件拍的构成解剖**：`drag_curtain(>=3_drags)` `478` 拍、`chord_+_hold_end` `409` 拍、`true_5plus_finger_chord` `402` 拍、`composite_stack(Tap+Drag/Flick)` `367` 拍、`composite_stack_+_hold_end` `218` 拍。
- **活跃拍条件 Fano 因子 $\text{Var}(N)/\mathbb{E}[N]$**：中位数 **`0.181`**（`p10 = 0.111`，`p90 = 0.409`），**远低于泊松过程的 `1.0`**。

> **结论 1**：不可将泊松 NLL 替换为固定小上界分类极大似然（会截断真多指多押、Drag 幕与叠 Hold 尾）；正道是**训练端维持无偏一阶泊松 NLL**，**解码端采用保持 $\mathbb{E}[N] \equiv \Delta\Lambda$ 的无界亚泊松无偏计数（Fano $\in [0, 0.25]$）**。

### 1.2 真实语料同线同侧同刻空间间距 $|\Delta x|$ 分布

| 配对类型 | 样本对数 | 精确同坐标叠键 (`0..0.5` RPE) | 禁止窄距重叠区 (`11..90` RPE) | 贴图主域之后 (`>=180` RPE) | `p1 (\|\Delta x\|>1)` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `TAP-TAP` | 92,845 | 0.97% | **0.02%** (`14` 对) | **99.74%** | **192.9 RPE** |
| `HOLD-HOLD` | 13,854 | 1.75% | **0.36%** | **96.52%** | 163.5 RPE |
| `FLICK-FLICK` | 5,797 | 1.59% | **0.26%** | **97.54%** | **180.0 RPE** |
| `TAP/HOLD/FLICK-cross` | 47,572 | **8.31%** (`3,952` 对) | 0.57% | 89.05% | 81.0 RPE |
| `DRAG-DRAG` | 279,811 | **15.20%** | 0.23% | 84.20% | **202.5 RPE** |
| `ANY+DRAG-cross` | 22,507 | **17.03%** (`3,832` 对) | 1.82% | 73.78% | — |

> **结论 2**：人类谱面在 `RPE_NOTE_SPRITE_WIDTH = 0.13175016 * 1350 ≈ 177.86` RPE 内几乎零非精确重叠同类音符（`TAP-TAP` `99.74% >= 177.86`），但存在高频的**精确同坐标（`0..0.5` RPE）跨通道复合叠键**（`Tap+Drag` / `Tap+Flick`）。同时在 Loss 中加入空间排斥惩罚会在边缘处扭曲 $\int\lambda\,dV$ 校准并误伤模糊真多押，应在解码器与采样回填阶段严格按硬核排斥 + 复合豁免执行。

### 1.3 Hold 配对断裂与 `0-time Hold` 根因解剖

1. **原始语料零 `0-time Hold`**：`105,477` 条原始 Hold 中 `hold_time <= 0` 为 `0`（0.000%），仅 `0.046%` 短于 1/48 拍；**`98.37%`** $\le 192$ 格（`4.0` 拍，中位 `24` 格、`p90 = 72`、`p95 = 96`）。
2. **`HOLD_END` 背景弥散**：《赴大荒》中 **`79.6%` 的 `HOLD_END` 质量**弥散在 `he_kt < 0.10` 的弱背景格，独立通道抽样产生 `71` 个孤儿终点；而有 `HOLD_START` 的下游 4 拍同侧纤维平均聚积 `0.17–0.23` 终点质量。
3. **契约接驳与吸附坍缩**：旧 `e2e.py` 未传 `hold_pair_x_tol_bins = 2`，且 `pair_events` 允许同格内终点在 `RFC-0040` 格起点吸附后归零并触发 `HOLD_ZERO_LENGTH` 删除，而无最长拍数限制的全曲容差配对会产生 `23–40` 秒跨曲鬼长条。

---

## 2. RFC-0050 三支柱技术设计

### R1. 物理可玩硬核排斥、亚泊松无偏计数与纤维耦合 Hold 解码器

1. **契约层新增音符贴图派生常量（`beatmorph/core/contracts/phigros.py`）**：
   - 新增 A 级源码常量 `RPE_NOTE_WIDTH_RATIO_BASE = 0.13175016`，严格派生：
     - `RPE_NOTE_HALF_WIDTH = 0.5 * RPE_NOTE_WIDTH_RATIO_BASE * RPE_STAGE_WIDTH`（`≈ 88.931` RPE）
     - `RPE_NOTE_SPRITE_WIDTH = RPE_NOTE_WIDTH_RATIO_BASE * RPE_STAGE_WIDTH`（`≈ 177.863` RPE）
   - 纳入 `test_derived_constants.py` AST 黑名单防线。
2. **`pair_events` 防 `0-time` 与防鬼长条护栏（`beatmorph/decoder/events.py`）**：
   - `min_hold_bins: int = 1`：强制终点满足 `tau_bin_index(end) >= start_bin + min_hold_bins`；
   - `max_hold_beats: float | None = DEFAULT_MAX_HOLD_BEATS`（`4.0` 拍）：限制跨曲误配对。
3. **Phigros 物理可玩点过程解码器 `ThinningConfig.phigros_physical`（`beatmorph/decoder/thinning.py` / `pipeline.py` / `infra/e2e.py`）**：
   - 向后兼容保留默认 `ThinningConfig()` 供纯泊松 M5.3 KS 检验；新增 `ThinningConfig.phigros_physical` 为生成默认：
     - `count_mode="sub_poisson"`：$N = \lfloor\Delta\Lambda\rfloor + \text{Bernoulli}(\{\Delta\Lambda\})$（$\mathbb{E}[N] \equiv \Delta\Lambda$，无硬截断上界，单格 Fano $\in [0, 0.25]$）；
     - `refrac_width = RPE_NOTE_SPRITE_WIDTH`：屏蔽 $|x - x_b| < W_{\text{sprite}}$ 同侧起手通道，**精确豁免同格 `(x_b, side)` `TAP ↔ DRAG/FLICK` 复合伙伴**，并施加 Ogata 侧翼自抑制（`flank_min_share=0.15`）；
     - `coupled_holds=True`：主抽样仅在 4 条音符起手通道进行，落下的 `HOLD_START` 沿同线同侧下游 `[t+1, min(t+192, t_next)]` 纤维对真实 $\lambda_{\text{hold\_end}}\,dV$ 积分后条件抽样 `HOLD_END`。

### R2. 满足 MCAR ($M \perp\!\!\!\perp Y$) 的信息中性双分支动态遮盖（`masks.py` / `dataset.py` / `window_cache.py`）

为彻底消除训练期 `r=1.0` 全遮盖对高密窗的负选择偏差（`N=0: 0%` vs `N=1..10: 52.4%` vs `N>=20: 23.0%`），同时 **100% 复用既有 `window_cache v3`（零缓存重建成本）**：
1. **显式独立全遮盖开关（`DEFAULT_FULL_MASK_PROB = 0.15`）**：
   - `sample_cosine_occlusion_ratio(..., full_mask_prob=...)` 在 `allow_full_mask=True` 路径先以独立概率 `p_full = 0.15` 直接返回 `1.0`，否则再由余弦调度在 `[0.15, 0.95]` 抽样。
   - 对 `ratio >= 1.0` 的任意窗口（含空窗 `N=0`、稀疏窗、密集副歌窗），`build_event_token_occlusion_from_sparse(..., allow_full_mask=True)` 统一返回全 `True`（使 $P(\text{全遮盖} \mid N) \equiv 0.15$ 与事件密度统计独立，条件期望回归无偏真值）。
2. **部分分支的 Hold 连通分量均匀抽取**：
   - 将窗口划分为互不相交的 Hold 配对连通分量与独立单 token/单时间片（含事件与空白等同视之），按目标遮盖比 `ratio` 在分量集合上**均匀随机无偏抽样**（并阻止大连通分量溢出到 `100%` 全遮盖）：
     - 一半样本按**整舞台时间片 `( :, \tau)`** 分量均匀遮盖（对齐 R3 推理分布与 `stage_routing`）；
     - 一半样本按 **token `(k, \tau)` 连通分量**均匀遮盖（对齐验证集评估口径与跨线局部补全）。
   - 保持 `allow_full_mask=False` 原路径与缓存指纹完全不变，`assert_hold_pairs_not_split_sparse` 与 `mask_leak_tokens ≈ base_density` 双双严格满足。

### R3. 舞台时间片分层锚点采样与硬核 1D-NMS 状态回填（`sampling.py` / `infra/e2e.py`）

1. **为什么按舞台时间片 `(b, :, \tau)` 同步揭示（`reveal_granularity="stage"`）**：
   - `RFC-0048 R6` 路由头在每一时刻 $\tau$ 对全部 $K$ 条判定线做 `0.5 * (h_mean + h_max)` 池化计算 $\Delta\Lambda_{\text{stage}}(\tau)$ 并满足 $\sum_{k=1}^K p(k \mid \tau) = 1$。若同刻先揭开多条空线而留主线被遮，`mask_lambda=True` 下已揭示空线会稀释 `h_mean(\tau)` 并使主线强度失真（20 副歌窗实测跌至 `0.487×`）。改为整舞台时间片同步揭示与提交，确保被遮时刻路由归一化恒成立且跨线多押协同对齐。
2. **分层比例锚点揭示（`confidence="stratified"`）与「低遮盖重掩码陷阱」实证否决**：
   - 按 `mu_stage >= 0.05` 将未揭示时间片分为活跃候选与背景空窗两层，每步按总进度比例抽取各层配额；活跃层优先揭示计数确定性高且空间峰尖锐的锚点（`mu.clamp(max=2.0) * p_max * count_cert`），将高不确定度弱拍/16 分细分留待中后期结合多向可见上下文再判定；
   - **否决二次稀疏重掩码（Re-mask Trap）**：实验验证在末步对经 `floor(sum + 0.5)` 截断后的稀疏 `state` 施加局部 `r≈0.18` 重掩码会因弱上下文缺席而触发稀疏收缩（10 副歌窗期望由 `86.1` 塌缩至 `40.4`）；因此停留在完整 8 步舞台分层揭示与 `commit_on_reveal`，严守「不传非零被遮状态」与「不在未遮位置读取 `lam`」两条不变量。
   - 同旧权重（`@step 13000`，未重训）对比：10 个副歌窗口期望事件由 `71.0` 升至 `86.1`（`+21.3%`），活跃拍空间峰值集中度 $p_{\max}$ 从 `0.0673` 提升至 `0.1297`（`+92.7%`）。
3. **贴图硬核 1D-NMS 计数回填（`_token_counts_fill` / `_stage_counts_fill`）**：
   - 在真实尺寸网格（`X = 128 > 8`）上回填 `n_events >= 2` 的可见 `state` 时，按从高到低贪心选取并施加派生自 `RPE_NOTE_WIDTH_RATIO_BASE` 的同线同侧硬核 1D-NMS 抑制（豁免同格 `TAP ↔ DRAG/FLICK` 复合伙伴），在状态演化中阻断自重叠上下文蔓延。

---

## 3. 验证与实验设计（`batch_size = 2`, 600 谱面 2-Epoch）

1. **静态检查与单元测试**：`ruff`、`mypy --strict`、M5.3 纯泊松 KS 合同检验、RFC-0050 MCAR 全遮率密度无关检验、舞台分层采样与 NMS 复合豁免单测全部通过。
2. **`batch_size=2` 双 epoch CUDA 对比训练**（`pairs_600_v3.json`，`51,997` 窗，`batch_size=2, grad_accum_steps=4` 维持 `8` 窗/步等效大批，`max_steps=13500`）：
   - 验证 G1/G3/G4 门禁、RFC-0037 `val/ratio < 1` 与 `val/nll_shuffled_delta > 0`；
   - 对比基线 `20261210-205556`：吞吐、同集合 `@r=0.5` 与 `@r=1.0` 零上下文 `val/pred_over_true` 校准消除幅度、以及《赴大荒》E2E 全曲/L30 音符数、Hold 配对数与 0 重叠/0 横条物理表现。

---

## 4. 验证实测记录

- **2026-12-11（仅 R1 解码器阶段 @旧权重 `step 13000`）**：
  - 静态与单元 CI：`161 passed`、`mypy --strict` 0 报错、`tests/e2e-val/outputs/20261211-112444-step13000`；
  - 《赴大荒》同权重仅升级 R1 解码器：音符数 `720 -> 751`，独立时间戳 `538 -> 715`（`+32.9%`），合法 Hold `1 -> 52`（`0` 无终点 / `0` 孤儿终点 / `0` 零长），同线 `<177.9` RPE 贴图重叠 `76 -> 0`，舞台 `<35` RPE 重叠 `13 -> 0`，`>=3` 蓝键横条 `16 -> 0`，红线 6 `violations=[]`。
- **完整 RFC-0050（R1 + R2 + R3）`batch_size=2` 600 谱面 2-Epoch 重训实测（2026-12-11，`runs/verify_600charts_rfc0050/20261211-051644`，`git_rev=82b37a2`）**：
  - **门禁与运行健康**：`gates.txt` G1/G3/G4 全绿；全部 13,500 步（`epoch=2.0612`，覆盖 `451/453` 谱）`skipped_nonfinite=0`，27 个 val 点全部满足 RFC-0037（`val_ratio < 1`、`val_nll_shuffled_delta > 0`）。
  - **吞吐与显存**：`batch_size=2, grad_accum_steps=4` 均步耗时 **`0.504 s`**（中位 `0.491 s`，较 `B=1` 基线 `0.795 s` 加速 **`1.58×`**），`data_share=1.94%`，峰值显存 `2.095 GiB`。
  - **零上下文校准与音频依赖**：`best.pt @step 13000` 在同 128 窗固定验证集下：`@r=1.0` 零上下文 `pred_over_true` 从 `0.6502` 升至 **`0.6995`**（`+7.6%`），`@r=0.5` `val_ratio=0.3969`、`pred_over_true=0.7886`；音频置零边际增益 `cond_audio_zero_delta` 从 `+0.6811` 大幅提升至 **`+1.0447`**（`+53.4%`，`cond_audio_perm_delta=+0.2366`）。
  - **《赴大荒》E2E 全链路四联对比（`tests/e2e-val/outputs/20261211-152614-step13000`，`.pez` `11,715,983` B）**：
    - 场期望事件 $\int\lambda\,dV = \mathbf{1,274.0}$（vs 清洗真谱 `1,277` = **`99.77%`**），总导出音符 **`1,234`**（**`96.6%`**，较基线 `720` 提升 **`+71.4%`**），主线 `L30` 音符 **`1,042`**（vs 清洗真谱 `1,122` = **`92.9%`**，较基线 `614` 提升 **`+69.7%`**），独立时间戳 **`1,008`**（`TAP=1052, HOLD=49, FLICK=27, DRAG=106`）；
    - Hold 配对 **`49/49`**（`0` 无终点、`0` 孤儿终点、`0` 零长 Hold）；同侧非复合 `<177.9` RPE 重叠 = **`0`**、舞台 `<35` RPE 重叠 = **`0`**、`>=3` 蓝键横条 = **`0`**、红线 6 `violations=[]`。
