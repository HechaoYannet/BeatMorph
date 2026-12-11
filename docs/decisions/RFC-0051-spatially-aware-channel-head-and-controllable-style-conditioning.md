# RFC-0051 — 空间感知多分类通道头、可控键型风格条件与扩规模生产批训练标定

- 状态：**采纳（已落地并完成 600 谱 v3 显存护栏与生产超参标定）** ｜ 提出日期：2026-12-11 ｜ 更新日期：2026-12-11
- 提出者：主会话（依据 `RFC-0050` 重训 `best.pt` 通道概率剖析与 51,997 训练窗 / 256 验证窗实证审计）
- 影响模块：`beatmorph/generation/batch.py`、`beatmorph/generation/model.py`、`beatmorph/generation/sampling.py`、`beatmorph/data/dataset.py`、`beatmorph/data/window_cache.py`、`beatmorph/eval/val_metrics.py`、`beatmorph/infra/train_loop.py`、`beatmorph/infra/checkpoint.py`、`beatmorph/infra/config/schema.py`、`configs/phigros_masked.yaml`、`configs/phigros_masked_amd.yaml`
- 关联前置：[RFC-0034](RFC-0034-data-supply-throughput.md)、[RFC-0037](RFC-0037-remove-g2-and-per-event-loss.md)、[RFC-0044](RFC-0044-structured-spatial-and-hold-duration-heads.md)、[RFC-0045](RFC-0045-cross-window-grad-accum-and-unbiased-clipping.md)、[RFC-0048](RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md)、[RFC-0049](RFC-0049-portable-compact-window-cache-v3-and-amd-training.md)、[RFC-0050](RFC-0050-physical-repulsive-subpoisson-and-coupled-hold-decoder.md)

---

## 1. 背景与四级实证诊断

完成 [RFC-0050](RFC-0050-physical-repulsive-subpoisson-and-coupled-hold-decoder.md) 重训后，《赴大荒》（`chart_id=15831`，定数 `15.3`）总音符数已追平真谱（`1,234 / 1,277 = 96.6%`），但键型显著向 `TAP` 倾斜、`FLICK` 与 `DRAG` 偏保守（`TAP 1,052 / DRAG 106 / FLICK 27` vs 真谱 `876 / 195 / 179`）。基于 `best.pt @step 13000` 对 **51,997 个训练窗口**、**256 个验证窗口（54 首未见谱）** 及 **《赴大荒》全 145 窗（5 组受控消融）** 的逐阶段剖析揭示四级原因：

1. **语料 10.4:1 先验落差与风格条件缺失**：51,997 个训练窗口起手音符真实占比为 `TAP 61.81% / DRAG 20.88% / HOLD 11.35% / FLICK 5.96%`（单谱 `FLICK` 占比 `p10=1.41%, p50=6.24%, p90=12.83%`），而模型仅有单标量 `difficulty` 条件，无法区分同定数的纯蓝键底力谱与高频 `FLICK` 技巧谱（《赴大荒》达 `13.9%`，超 `p90`）。
2. **无权交叉熵下的重音偶然不确定性弥散**：`val` 上 `FLICK` 总积分其实基本校准（`6.21% vs 6.79%`），但真 `FLICK` 拍上 `P(flick | k, t)` 处处 `< 0.48`（中位 `0.0718`, `p90 = 0.2381`, `> 0.5` 占比 `0.000%`），而同位置 `P(tap)` 平均 `55.2%`；物理点过程解码器本身无偏，但采样层先陷入停滞。
3. **`FieldHead` 空间盲通道分解、轨迹捷径与少数类表征欠收敛**：
   - 现行 `FieldHead` 按 $p(s\mid h)\cdot p(c\mid s,h)\cdot p(x\mid s,c,h)$ 令整条线同拍同侧 `X=128` 桶强行共享单一通道分布，异类双押（如左 `TAP` 右 `FLICK`）数学上锁死在 `<=50%`，且单层 `Linear(258, 5)` `chan_head` 在梯度竞争中弱于 `1,280` 维 `x_head`；
   - `val @r=1.0` 模态消融显示：置零音频时真 `FLICK` 拍的 `P(flick)` 从 `10.28%` 降至 `5.42%`；但**置零判定线轨迹后 `P(flick)` 反而从 `10.28%` 暴涨 `2.55×` 至 `26.26%`**（模型过度利用“稳定常规主线轨迹 ⇒ 低划键”捷径）；
   - `FieldTokenEmbedding.vis_spatial_conv` 在 `tap`/`drag` 的卷积核范数（`0.229`/`0.221`）是 `flick`/`hold`（`0.052`/`0.051`）的 **`4.4×`**。
4. **确定性 `argmax` 回填引发全 `TAP` 自回归雪崩**：由于 `P(flick) < 0.5`，旧 `_stage_counts_fill`（`max(dim=1)`）向 8 步迭代可见 `state` 写入 **`1,246 TAP : 31 DRAG : 0 HOLD : 0 FLICK`**；训练集 `0.5` 拍内马尔可夫转移律实测 `TAP -> TAP` 高达 `80.6%`（`TAP -> FLICK` 仅 `3.2%`，而 `FLICK -> FLICK` 为 `22.5%` = `7.0×`），于是全 `TAP` 可见上下文把后半程未揭时间片的 `FLICK` 期望从 Step 1 的 `3.58%` 一步步压坍缩到 Step 8 的 `1.11%`。

---

## 2. 技术方案（R1–R4）

### R1. 采样层无偏回填与对数几率空间引导（[sampling.py](../../beatmorph/generation/sampling.py) / [e2e.py](../../beatmorph/infra/e2e.py)）
1. **边缘比例空间峰值回填（`state_fill="marginal_counts"`，已落地 `71be4f8`）**：按 5 通道总和执行亚泊松无偏抽计数 $N$，先沿 $X$ 求和在 `(k, s, c)` 边缘比例上用隔离确定性 `torch.Generator` 抽选通道，再锚定至该通道空间峰值 $x^* = \arg\max_x \text{ec}[k,x,s,c]$ 并施加贴图硬核 1D-NMS（豁免复合叠键）。不重训即在 54 首 `val` 上将 `TAP` 虚高（`75.8%->66.1%`）与 `DRAG` 坍缩（`13.2%->21.9%` vs 真谱 `24.2%`）恢复，在《赴大荒》上 `TAP 1,052->908`、`DRAG 106->190`（真谱 `195`）。
2. **起手总密度守恒 `onset_logit_bias` 与对数几率域风格无分类器引导 `style_cfg_scale`**：严禁在线性强度域 $\lambda$ 做外推相减（$w>1$ 会产生 $\lambda < 0$）；CFG 外推 $\log m_u + w(\log m_c - \log m_u)$ 仅作用于 4 个起手通道边缘对数几率空间并归一化回原起手总质量，保持 `HOLD_END` 与总期望事件数 $\int\lambda\,dV$ 精确不变及 M3 双路积分恒等。

### R2. 空间感知多分类通道头与多尺度音频瞬态直连（[model.py](../../beatmorph/generation/model.py) / [schema.py](../../beatmorph/infra/config/schema.py)）
通过可配置开关 `spatial_channel_head` 与 `audio_transients`（默认 `False` 向后兼容既有检查点，`configs/phigros_masked*.yaml` 启用）：
1. **`R2.1` 共享空间几何基底 + 零初值中心化通道残差 + 独立 `chan_mlp`**：
   $$\ell_{\text{cell}}(x, s, c) = \log p(s\mid h) + \ell_{\text{chan}}^{\text{MLP}}(s, c\mid \text{Drop}(h), a^{\text{trans}}, \mathbf{z}_{\text{style}}) + \text{softcap}\!\Big(\ell_x^{\text{shared}}(x, s) + g_c\cdot\tilde{\Delta\ell}_{x,c}(x, s, c),\ 15.0\Big)$$
   其中 $\tilde{\Delta\ell}_{x,c}$ 沿 $X$ 中心化（零均值），最终在 `X*S*C=1280` 维联合 `softmax`/`log_softmax`，既解决异类双押空间互锁，又让 `FLICK`/`HOLD` 复用已收敛的空间几何定位并严格保持 $\sum_{x,s,c} p = 1$ 与 M3 双路积分一致。
2. **`R2.2` 零缓存重建多尺度衍生瞬态特征**：基于 `batch.audio_emb` 按**派生帧距**（短窗 `0.040s * frame_rate`、中窗 `0.120s * frame_rate`，严禁硬编码帧数）实时构建 `[cur, Δ_short, accel_short, ReLU(flux_med)]` 4×`audio_dim` 特征，经 `_RMSNorm(..., eps=1e-2)`（防止 `uint8_chan` 静音段 `1-LSB` 抖动被 `eps=1e-6` 放大为假瞬态）旁路直连注入 `chan_mlp` 并门控注入主干。
3. **`R2.3` 轨迹捷径去偏与跨通道可见卷积混合**：`chan_mlp` 对 `h` 施加 `Dropout(0.2)` 弱化静态主线偏置；`FieldTokenEmbedding` 在 `vis_spatial_conv` 后串联 Zero-Init 1×1 跨通道混合卷积 `vis_spatial_mix`（`groups=sides`），加速稀疏通道空间卷积收敛。
4. **`R2.4` `FieldHead` 高 `K` 激活检查点与 Windows WDDM 显存硬上限**：在 `B*K*T >= _CHECKPOINT_TOKEN_THRESHOLD (4096)` 时对 `_factorized_cell_logits` 启用 `torch.utils.checkpoint(..., use_reentrant=False)`（保留 Dropout RNG 状态），消除 `fp32` 头内约 16 个 `(B, K, T, 1280)` 中间张量滞留；同时在 [schema.py](../../beatmorph/infra/config/schema.py) / [train_loop.py](../../beatmorph/infra/train_loop.py) 新增 `optim.max_vram_fraction`（调用 `torch.cuda.set_per_process_memory_fraction`，同步加入 [checkpoint.py](../../beatmorph/infra/checkpoint.py) `RESUME_IGNORED_KEYS` 协同 `optim.vram_hygiene_gib`），确保 Windows 8 GB WDDM 越界时由 PyTorch 干净抛出 `OutOfMemoryError` 而**绝不滑入共享显存或触发 `nvlddmkm` TDR 驱动重启**。

### R3. 整谱 Leave-One-Window-Out 可控风格条件（[batch.py](../../beatmorph/generation/batch.py) / [dataset.py](../../beatmorph/data/dataset.py) / [window_cache.py](../../beatmorph/data/window_cache.py) / [val_metrics.py](../../beatmorph/eval/val_metrics.py) / [train_loop.py](../../beatmorph/infra/train_loop.py)）
1. **无目标泄漏平滑比例**：从整谱起手计数减去本窗起手计数并做对称拉普拉斯平滑 $\tilde{r}_c = \frac{\max(0, N_{c,\text{chart}} - N_{c,w}) + 1.0}{\sum_{c'}\max(0, N_{c',\text{chart}} - N_{c',w}) + 4.0}$，彻底杜绝单窗目标泄漏与 `log(0)` 奇点。
2. **零 `window_cache v3` 重建**：`WindowCacheReader` 在初始化时以矢量化 `np.add.at` 扫描分片稀疏数组（`< 10 ms` 覆盖 5.2 万窗）构建整谱计数字典，`ChartPairDataset` 非缓存路径惰性聚合对齐，两者在 `style_ratios` 上严格 `torch.equal`，**既有 v3 缓存与便携指纹零失效**。
3. **正交注入拓扑与盲评验证**：编码 8 维 `[r, clr(r)]` 并以 `style_dropout=0.5` 替换为独立 `null_style_token`；**绝不混入控制总物量 `cum_head` 与线路由 `route_head` 的全局 `cond`**，仅注入 `chan_mlp` 并辅以零初始化可学习门控的先验对数赔率残差，拓扑上保证「调节风格绝不篡改每拍总音符密度」。验证主指标 `val/ratio` 强制在 `style_ratios=None` 盲评下计算，另单报 `val/nll_oracle_style_delta` 监控风格可控信息增益。

### R4. 面向 3,000 精选谱扩规模的 `batch_size × grad_accum_steps` 标定准则
结合 [RFC-0045](RFC-0045-cross-window-grad-accum-and-unbiased-clipping.md)（`plan_epoch` 桶内按谱分块相关性 ⇒ 需要跨步/跨批混合多张谱以消除单谱批方差与非对称裁剪偏差）与 [RFC-0049](RFC-0049-portable-compact-window-cache-v3-and-amd-training.md)（本地 RTX 5070 8 GB Windows WDDM 防共享内存回退 vs 云端 AMD 55 GB 8h 切片长训）：
- 在全功能 RFC-0051 模型 + 600 谱 v3 缓存上完成三项实测标定：① `PlanBatchSampler` 分桶装箱率与极端 `K`（`K=6..64`）显存压测；② 实时流式吞吐、`nvidia-smi` GPU 利用率与功耗矩阵；③ 等窗口预算（`12,800` 窗）配合 $\sqrt{B_{\text{eff}}/8}$ 缩放的收敛精度、稳定性与 `G1/G3/G4` 门禁验收。

---

## 3. 备选方案及放弃理由

| 备选方案 | 放弃理由 |
|---|---|
| 修改 `window_cache` 落盘新增整谱 `style` 列（升至 `v4`） | 会作废既有 7.5 GB / 待建 40–117 GB v3 缓存；分片里已有 `meta.npy[:,6]` 与 `counts_idx/val`，内存向量聚合 `<10 ms` 且与无缓存逐位一致。 |
| 把 `style_emb` 拼入全局 `cond` 注入主干 `AdaNorm` | 高 `DRAG`/`TAP` 风格与谱面 NPS 高度相关，注入主干会导致调键型风格时连带篡改 `cum_head` 总物量与 `route_head` 线分配。 |
| 将 `batch_size` 盲目拉到极值并设 `grad_accum_steps=1` | `plan_epoch` 按 `block = max(chunk, B)` 从同谱切块，`M=1` 时单优化步只见 `1.0` 张谱，梯度方向高自相关且在 `B>=6` 时易在高 `K` 窗触及 8 GB WDDM 共享显存回退悬崖。 |

---

## 4. 实测验证记录与 3,000 谱面推荐超参

### 4.1 正式 CUDA 健全性门禁（终版配置 `phigros_masked.yaml`）

在终版生产配置（`batch_size=4, grad_accum_steps=4, lr=0.000424, max_vram_fraction=0.85`，全套 RFC-0051 开关与 `FieldHead` 激活检查点启用，`data.manifest_path=data/processed/pairs_600_v3.json`、`max_samples=200`）下，`--gates-only --device cuda` 全绿通过（`runs/hparam_gates_rfc0051_final/20261211-123154/gates.txt`）：

| 门禁项 | 实测读数 | 阈值判据 | 结果 |
|---|---|---|---|
| **G1** 单 batch 过拟合（`K=5, samples=4, events=59`） | `147.983414 -> -0.926175`（300 步，`31.5s`） | `<= 14.798341` | **PASS** |
| **G3** 常数基线（`K=1, samples=16, chunks=16, events=397`） | 模型 `-1.396445` vs 均值基线 `4.931974` | `<= 4.438776` | **PASS** |
| **G4** 帧率契约 | `1.50s × 75.0Hz = 112.5` 帧，实际 `113` 帧（差 `0.5`） | 容差 `<= 2` 帧 | **PASS** |

### 4.2 `5.1A` 同桶装箱率与梯度累积步谱面多样性（51,997 训练窗 / 453 谱）

实测 `pairs_600_v3` 训练集 `K` 分位为 `p10=2, p25=4, p50=6, p75=10, p90=14, p95=18, p99=27, max=29`；`plan_epoch` 桶内按谱切块排序下：

| `batch_size` ($B$) | 均实批大小 | 装箱率 | 残尾批占比 | $M=1$ 独立谱/步 | $M=2$ 独立谱/步 | $M=4$ 独立谱/步 | $M=8$ 独立谱/步 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `1.000` | `100.0%` | `0.00%` | `1.000` | `2.000` | `3.998` | `7.990` |
| `2` | `1.985` | `99.24%` | `1.52%` | `1.000` | `1.999` | `3.996` | `7.989` |
| **`4`** | **`3.905`** | **`97.63%`** | **`4.45%`** | `1.000` | `2.000` | **`3.999`（`15.62` 窗）** | `7.992`（`31.24` 窗） |
| `6` | `5.753` | `95.88%` | `7.25%` | `1.001` | `2.001` | `3.999`（`23.01` 窗） | `7.990`（`46.02` 窗） |
| `8` | `7.553` | `94.42%` | `9.79%` | `1.001` | `2.001` | `3.998`（`30.21` 窗） | `7.979`（`60.42` 窗） |
| `12` | `10.928` | `91.07%` | `14.82%` | `1.002` | `2.000` | `3.999` | `7.976` |
| `16` | `14.137` | `88.36%` | `19.55%` | `1.001` | `2.003` | `4.000` | `7.980` |

### 4.3 `5.1B` 极端 `K` 显存壁与 `FieldHead` 检查点 / WDDM 护栏实测对比（RTX 5070 Laptop 8 GB）

> **WDDM 事故复盘**：首轮未启用 `FieldHead` 激活检查点与 `set_per_process_memory_fraction` 时，`(K=48, B=6)` 滑入 WDDM 共享内存（`7.900 GiB alloc / 10.420 GiB reserved`，步时退化为 `1,574.8 ms/win`），继续推至 `K=64` 触发驱动 TDR 重载与 Windows 重启。部署双层防护（`FieldHead` 检查点 + `fraction=0.80`）后全部干净受控：

| $(K, B)$ | $B\cdot K\cdot T$ tokens | 改造前 alloc / reserved (`ms/win`) | **改造后 alloc / reserved (`ms/win`)** | 状态与结论 |
| :---: | :---: | :---: | :---: | :--- |
| `(6, 4)` | `4,608` | `0.961 / 1.125 GiB` (`38.6`) | `0.773 / 0.938 GiB` (`33.9`) | `OK`（显存减 `17%`） |
| `(14, 4)` | `10,752` | `1.797 / 2.133 GiB` (`68.0`) | `1.372 / 1.729 GiB` (`67.5`) | `OK`（显存减 `19%`） |
| `(29, 4)` | `22,272` | `3.368 / 4.031 GiB` (`161.2`) | `2.595 / 3.295 GiB` (`162.7`) | `OK`（600 谱极值 `B=4` 降 `0.74 GiB`） |
| `(29, 8)` | `44,544` | `6.467 / 7.666 GiB` (`204.5`) | **`4.916 / 6.217 GiB` (`174.8`)** | `OK`（**降 `1.45 GiB` 且更快 `14.5%`**） |
| `(48, 2)` | `18,432` | `2.818 / 3.643 GiB` (`292.6`) | `2.342 / 3.029 GiB` (`292.2`) | `OK` |
| **`(48, 4)`** | `36,864` | `5.358 / 7.033 GiB` (`318.4`) | **`4.405 / 5.713 GiB` (`320.4`)** | **`OK`（落入 `85%` = `6.74 GiB` 护栏内）** |
| `(48, 6)` | `55,296` | **`7.900 / 10.420 GiB` (`1,574.8` WDDM 抖动)** | 已截断禁止 | **8 GB 禁用 `B>=6`** |
| `(64, 2)` | `24,576` | 未到达（已重启） | **`3.302 / 3.672 GiB` (`457.6`)** | `OK`（极端高 `K` 8 GB 安全退路） |
| `(64, 4)` | `49,152` | 触发驱动 TDR 重启 | **`OOM_CAPPED` @ `5.041 / 5.361 GiB`** | **干净抛出 CUDA OOM，零 TDR 崩溃** |

### 4.4 `5.2` 真实 600 谱 `v3` 流式吞吐与 GPU 利用率矩阵（`workers=8`, 8 预热 + 35 实测步）

| `(B, M)` | $B_{\text{eff}}$ (名义/实测) | 均步时 (`s`) | 吞吐 (`win/s`) | 数据占比 (`%`) | SM 均值 / p90 (`%`) | 功耗均值 (`W`) | 峰值 alloc / reserved (`GiB`) | 3k 谱 8ep 预计 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(1, 8)` | `8` / `8.00` | `0.6968` | `11.481` | `1.13%` | `45.3%` / `60.4%` | `44.3 W` | `1.987 / 2.484` | `50.3 h` |
| `(2, 4)` | `8` / `7.97` | `0.4471` | `17.827` | `1.40%` | `56.3%` / `77.6%` | `57.3 W` | `1.898 / 2.600` | `32.4 h` |
| `(4, 2)` | `8` / `7.89` | `0.3397` | `23.215` | `1.59%` | `75.1%` / `96.0%` | `73.4 W` | `2.542 / 4.439` | `24.9 h` |
| **`(4, 4)`** | **`16` / `15.80`** | **`0.6898`** | **`22.905`** | **`1.75%`** | **`74.1%` / `95.0%`** | **`76.0 W`** | **`2.544 / 4.436`** | **`25.2 h`** |
| `(4, 8)` | `32` / `31.00` | `1.2810` | `24.200` | `1.84%` | `72.1%` / `95.0%` | `76.1 W` | `2.623 / 4.434` | `23.9 h` |
| `(6, 4)` | `24` / `22.77` | `0.9582` | `23.766` | `1.83%` | `81.2%` / `98.0%` | `84.4 W` | `3.779 / 6.133` | `24.3 h` |

- `B` 从 `1 -> 4` 使本地 GPU 吞吐直接翻倍（`11.48 -> 22.91–24.20 win/s`，SM 利用率 `45.3% -> 74.1%`），且 `workers=8` 下 `data_share` 稳定在 `1.1%–1.8%`；继续推高至 `B=6` **无吞吐增益**（`23.77 vs 24.20 win/s`），却令保留显存飙至 `6.133 GiB`（紧贴 8 GB 安全悬崖）。

### 4.5 `5.3` 等窗口预算（`7,200` 窗）4 臂收敛、稳定性与条件可学性对照

固定同权重起点（`seed=0`）、余弦 LR（$\sqrt{B_{\text{eff}}/8}$ 缩放）及固定分层 `128` 窗留出验证集：

| 实验臂 | 步数 / `lr` | 纯训 `win/s` | 峰值 alloc / reserved (`GiB`) | `gn` `p50` / `p95` / `max` | 裁剪率 (`clip_frac`) | 末段 `val/ratio` | `val/pred_over_true` | `shuffled_delta` | `oracle_style_delta` | `audio_zero_delta` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B2_M4_Beff8` | `900` / `3.00e-4` | `13.30` | `1.932 / 3.189` | `14.69 / 45.08 / 164.86` | `85.56%` | `0.522401` | `0.7435` | `+11.0327` | `+0.101715` | `+0.801879` |
| `B4_M2_Beff8` | `900` / `3.00e-4` | `18.47` | `2.624 / 4.607` | `16.91 / 50.81 / 181.33` | `86.89%` | `0.560670` | `0.7682` | `+11.4570` | `+0.099376` | `+0.657828` |
| **`B4_M4_Beff16`** | `450` / `4.24e-4` | **`19.46`** | **`2.626 / 4.850`** | **`13.17 / 37.80 / 145.04`** | **`74.89%`** | `0.566501` | **`0.8729`** | **`+11.1573`** | **`+0.118289`** | `+0.497968` |
| `B4_M8_Beff32` | `225` / `5.50e-4` | `20.36` | `2.625 / 6.203` | `11.02 / 34.29 / 142.29` | `60.00%` | `0.568503` | `0.9124` | `+10.9358` | `+0.123499` | `+0.414107` |

- 全臂 `nonfinite_steps = 0`、`val/ratio < 0.57`、`val_nll_shuffled_delta >= +10.9`、`val_nll_oracle_style_delta ≈ +0.10–0.12 nats/line`（验证可控风格先验确实带来了稳定信息增益，且与盲评 `val/ratio` 完全解耦）。
- **关键对比结论**：
  1. `B4_M2` 仅混合 `2.0` 张谱/步，单步梯度方差最大（`gn p95 = 50.81`、`clip_frac = 86.89%`），同 `900` 步下 `val/ratio` 明显劣于 `B2_M4`（`0.5607` vs `0.5224`），印证 RFC-0045 对每步至少混入 `4` 张独立谱的要求；
  2. `B4_M4_Beff16` 兼顾 **`4.0` 独立谱/步**、`2.0×` 吞吐提速、梯度噪声显著收敛（`gn p95 45.1 -> 37.8`、`clip_frac 85.6% -> 74.9%`）与最优事件校准（`0.8729`）；在 `7,200` 窗短跑中因更新步减半（`450` vs `900`）暂落后于 `B2_M4`（与 `B4_M8` 同理：`M=8` 在 `3,000` 谱单 epoch 仅 ~`8,400` 步且长程分配器保留显存升至 `6.203 GiB`），因此在 **3,000 谱长训（约 8–10 Epoch / 13–17 万步）**下，**`B=4, M=4` 是本地 8 GB 与云端 55G 互操作的最优帕累托甜点**。

### 4.6 3,000 精选谱生产配置落盘结论

1. **双端 `--resume latest` 互操作基线（[phigros_masked.yaml](../../configs/phigros_masked.yaml) & [phigros_masked_amd.yaml](../../configs/phigros_masked_amd.yaml)）**：
   - `optim.batch_size = 4`、`optim.grad_accum_steps = 4`（$B_{\text{eff}} \approx 15.62$，`4.0` 独立谱/步）、`optim.lr = 0.000424`、`optim.warmup_steps = 1000`；
   - `configs/phigros_masked.yaml` 设 `optim.max_vram_fraction = 0.85`（`~6.74 GiB` 硬上限）、`data.workers = 8`；`configs/phigros_masked_amd.yaml` 设 `optim.max_vram_fraction = null`（均进 `RESUME_IGNORED_KEYS`，双端配置指纹逐位一致）。
2. **纯云端 55 GB AMD 独立长训加速覆写**（无需回本地 8 GB 续训时）：`optim.batch_size=8 optim.grad_accum_steps=4 optim.lr=0.00055 optim.warmup_steps=500`（装箱率 `94.4%`，$B_{\text{eff}} = 30.2$）。
3. **纯本地 8 GB 遭遇极端 `K >= 56` 谱面时的安全回退覆写**：`optim.batch_size=2 optim.grad_accum_steps=8 optim.lr=0.000424`（`K=64` 实测峰值仅 `3.30 / 3.67 GiB`）。
