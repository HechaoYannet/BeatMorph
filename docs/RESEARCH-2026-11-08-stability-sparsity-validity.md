# BeatMorph 研究综合报告（2026-11-08）

> **历史阶段报告（已闭环）**：本报告所提诊断与机制建议已全部经 [RFC-0041](decisions/RFC-0041-phira-runtime-cleaning-and-censored-domain.md) – [RFC-0045](decisions/RFC-0045-cross-window-grad-accum-and-unbiased-clipping.md) 裁定落地，随后系统继续演进至 [RFC-0057](decisions/RFC-0057-train-inference-consistency.md) v3。当前最新架构请直接查阅 [`docs/architecture/`](architecture/README.md)。

## 训练不稳定诊断 · 稀疏性与离散假设 · 目标有效性与机制矩阵

> **撰写**：lead（agent 主会话）；协作子 agent：log-miner（日志考古）、rl-assessor（RL 评估）、lit-audit（文献逐字核对）、wiring-audit（仓内机制盘点）、mechanism-sweep（运行时机制覆盖矩阵）。
> **性质**：研究综合 + 裁定请求。**本报告不推翻任何现行人工决策。**`configs/phigros_masked.yaml` 是当前人工审定的接线基线（RFC-0037 / RFC-0039 / RFC-0040 与 plan 07 各轮实测）；本报告全部对比以它为参照。所有建议按第四部分总表分级：**执行既定计划 / 超参提案（RFC 快速通道）/ 语义裁定请求（RFC）/ 明确不动**。
> **可核验性**：每条结论标注证据等级并给出核验路径（file:line、探针脚本、落盘 JSON）。底层明细见附录 B 的产物索引。

### 证据等级标注规范（与仓库文献库分级一致）

| 标记 | 含义 | 核验方式 |
|---|---|---|
| 【裁定】 | 决策者已明确裁定（RFC 采纳 / plan 07 决策者注记） | docs/decisions/、plan 07 对应节 |
| 【实测】 | 数字来自 runs/ 落盘日志或探针 JSON | 附录 A 复现入口 |
| 【代码】 | file:line 可直接打开核验 | 仓库源码 |
| 【文献A/B/C】 | 与文献库分级一致：A=本轮逐字核对原文（ar5iv/arxiv 直取）；B=元数据；C=二手 | 引句附来源 |
| 【推断】 | 数学推导或未实测假说 | 必须附推导或代码证据，并存疑清单登记 |

---

## 0. 执行摘要

| # | 问题 | 结论 | 证据强度 | 与现行人工决策的关系 |
|---|---|---|---|---|
| 1 | 「grad norm 超百、1.2 epoch 梯度爆炸」是什么 | grad>100 的常态来源 = **积分项的维度放大** `‖∂L_int/∂u`₂ = σ(u)̄·√(K·T)/D`（标度律机器验证 12/12；空窗 D=1 不归一）；「1.2 epoch 爆炸」定位为 `probe_win768`（T=768，epoch max **1.1138**），性质是**日志尺度病理而非优化发散**（裁剪前范数；265,653 行 loss 零 NaN/Inf；val 62 点仅 2 点破线；实际代价 val_ratio ≈0.11） | 【实测】+【代码】+【推断】 | **不推翻** §9-83/§9-84 已有修复；新增 4 项仪表/超参级提案（第四部分 R-A 组） |
| 2 | 梯度传播是否存在矩阵连乘放大 | 头部两条分支梯度**全部有闭式且逐项有界**（对账误差 7e-9）；深度方向唯一无界放大器是**残差后 LayerNorm 的反向增益 ≈1/σ_token**——T=192 未发作，T=768 发作（与 §9-77「输出沿 τ 常数化」互证） | 【实测】+【代码】+【推断·高置信】 | 无冲突；补 §9-83 修复的机制解释 |
| 3 | 稀疏性/离散假设是否成立 | 四层离散假设全部有支撑：τ 格 1/48（**95.86%** 事件吸附；三次独立收敛）、空间格碰撞结构性存在（72.5% 谱面最小同刻间距=0）⇒ 计数语义 `n_j·log λ_j` 是正解、thinning 与 NLL 同构 | 【实测】+【代码】+【文献A】 | **不推翻**；论文引用纪律经逐字核对成立（§2.2） |
| 4 | 论文原始表述与实现是否有偏差 | 六组必查点全部逐字核对：引用一致；所有超出原文的设计（事件锚定遮盖/扩张/稀释/hold 收口/桶内计数）在仓库里都有【推断】标注；两处措辞校准点；一个新消融维度（固定 r=0.5 vs 原文 r~U(0,1)） | 【文献A】 | 无推翻；补记消融维度 |
| 5 | 筛选（记分 note）是否完善 | **不完善，且中心判据 L2 与权威运行时存在语义冲突**（Q1）：prpr 源码证明线 alpha 不遮盖 note ⇒ 「命中时线不可见⇒不可计分」在 alpha==0 情形把语料 **19.03%/22.81%** 的 note 判为表演，而运行时认为它们可判定、可计分 | 【代码·A 级 file:line】+【实测基率】 | **唯一挑战现行人工决策的发现**——以完整证据组呈报，请求裁定实验（实机探针 E/F），**不请求直接推翻**（第三部分 §3.4） |

---

# 第一部分 研究一：训练不稳定诊断

## 1.1 题面与定位

题面：「grad norm 超百，在 1.2 epoch 梯度爆炸」。

**定位【实测】**：34 条 run 中唯一 epoch>1 的真实训练是 `runs/probe_win768/20260930-142147`（**T=768 窗长跑**，2026-09-30 22:23 → 10-06 10:48，12 个 resume 分段，去重 265,653 步）。epoch 字段最大 **1.1138**——没有任何 run 到过 1.2（次高 probe_overfit=1.0，53 窗 toy）。「1.2」是约数口径。

注意：该 run 之后仓库已落地两轮修复（§9-83 非有限跳步护栏、§9-84 事件项对数域化，均【裁定】+【实测】），本部分先给出完整诊断，再盘点修复与其覆盖范围。

## 1.2 性质判定：日志尺度病理，不是优化发散

六条独立证据【实测】（明细与脚本：runs/_research/q5_grad_explosion.md 及 q5_*.py）：

| # | 证据 | 数字 |
|---|---|---|
| E1 | loss 全程有限 | 265,653 行 loss **零 NaN/Inf**；爆炸后 loss p50 仅 5.74 → 6.55 |
| E2 | 梯度与损失解耦 | log10(grad)~loss 相关从 0.57 **崩到 0.07**（20260927 老基线上二者相关 0.996，「grad 是 loss 的影子」；解耦本身就是新病理的签名） |
| E3 | 量级 | 去重 grad_norm p50=**190,697** / p99=4.54e18 / max=**1.844e19** @step 171,902（该步 loss=5.78、events=16、K=4、lr=3e-4）；>100 占 74.6%；万步分箱 p50 单调升级 6→236→5,136→2.3e7→1e10→1.7e17 |
| E4 | 起爆点 | 第一遍 step 57,587-57,881（epoch≈0.328）出现 **244 行 Inf 梯度而 loss 全有限**（空窗 loss=284 ⇒ 前向有限、反向先爆）；幸存轨迹首个 >1e6 在 step 58,330（K=81、compute_time 63.3 s） |
| E5 | val 行为 | 62 个 val 点中 60 点 ratio 0.64-0.92，仅 148,000（1.0139）与 220,000（1.0114）两点 ≥1；shuffled_delta 62/62>0。两点破线 ⇒ 按 RFC-0037 R1 该 run 扩规模结论作废 |
| E6 | 配对代价 | 同 step 60,000：爆炸态权重 val ratio 0.917 vs 重跑 0.804 ⇒ 爆炸实际代价 ≈**0.11**（可感、未崩） |

**真·发散对照【实测】**：`probe_lr1e3`（lr=1e-3）step 2666 起爆、loss 持续 9-63、step 2793 死于 `AssertionError: lambda 出现 NaN`——形态完全不同（loss 与梯度同步失控 → 权重污染 → 断言崩溃）。win768 不属于这一类。

**运维现场【实测】**（防重复账）：3 个 `quarantine-*.pt.bad`（step-0058000 两次 + step-0060000）证明 resume 确定性复撞坏窗口（取批计划是纯函数）；`skipped_nonfinite` 守卫是**中途上线**的（li=68,078，step 58,001）；某 resume 段 2,277 步里 2,203 步被跳过（**96.8% 僵尸段**）；幸存轨迹缺失 step 数 3,948 = 各进程跳步计数之和（2+3+2203+1724+12+2+2，精确相等）。

## 1.3 梯度路径的数学（完整推导与验证）

### 1.3.1 设置

factorized 输出头（model.py:445-483；integrate.py:205-255）：

    λ_j = δ_{k,t} · p_j / dV_j，   δ = softplus(u)，p = softmax(z)

- u = cum_head 输出的 logits，形状 (B,K,T)——每条 (k,τ) **纤维**一个标量；
- z = cell_head 输出的 logits，形状 (B,K,T,X·S·C)=1280 格；
- dV_j = J(τ)·dτ·dx 是测度（grid 唯一出口，红线 7）。

遮盖损失（losses.py:224-276，RFC-0037 per_event）：

    L = [ (1/r) · Σ_{被遮盖格 j} n_j·(−log λ_j)  +  Σ_j λ_j·dV_j ] / D，   D = max(E_total, 1)

### 1.3.2 纤维恒等式（关键结构）

p 在 (X,S,C) 上归一 ⇒ 每条纤维上 Σ_{x,s,c} λ_j·dV_j = δ_{k,t}·Σp = **δ**。因此：

- **积分项 = Σ_纤维 δ**，且**对 cell 分支（z）的梯度恒为 0**（探针实测：空窗 cell_branch 梯度 = 0.0）；
- 事件项走 log 域孪生式（log λ = log_softplus(u) + log_softmax(z) − log dV），反向**不出现 1/λ**（plan 07 §9-84 的人工修复）。

### 1.3.3 精确闭式

    ∂L/∂u(k,t)  = σ(u)/D  −  n_sup(k,t)/(r·D) · σ(u)/softplus(u)
    ∂L/∂z_j     = ( p_j·N_sup(fiber) − n_j ) / (r·D)

（σ = sigmoid。）

### 1.3.4 推导中容易犯的两个错（探针当场抓住，供复核者对照）

1. 事件项经 log_softplus 的导数是 **σ(u)/softplus(u)**，不是 σ(u)——x=0 处 0.721 vs 0.5，x→−∞ 时趋近 1，x→+∞ 时 ≈1/u。错用 σ 会在非空窗上产生 ~2 倍系统性偏差（诊断脚本 q5_dbg_grad.py 抓到）。
2. cell 分支闭式的符号是 **p·N_sup − n**，不是 n − p·N_sup（有限差分裁决）。

### 1.3.5 数值验证协议与结果【实测】

探针 runs/_research/q5_gradient_math_probe.py（纯 CPU，约 2.6 s）：
- 用**仓库自己的** factorized_lambda / log_softplus_lambda / masked_poisson_loss 构图，对 δ_logits 与 cell_logits 两个叶张量反传，与闭式逐项对账：**误差 7.45e-9（δ）/ 3.73e-9（cell）**，相对误差 1e-7 量级；有限差分交叉验证方向与符号；
- 空窗（full 口径）下 cell 分支梯度恰为 0.0（机器验证了上面的恒等式）；
- 有界性推论：Σ_纤维 n_sup/(r·D) = E/D ≤ 1 ⇒ **事件项总范数 O(1)**（per_event 归一有效；HT 重标定 1/r 与 1/D 相消，不是放大器）。

### 1.3.6 放大路径排名

| # | 路径 | 放大量 | 判定 |
|---|---|---|---|
| P1 | **积分项的维度放大**（求和维 √(K·T)，非矩阵连乘） | T=192、u=0/2 时：K=25 → 34.6/61.0；K=63 → 55.0/**96.9**；K=128 → 78.4/**138.1**；标度律 ‖grad‖=σ(u)̄·√(K_act·T)/D **12/12 组合 ratio≈1.000**。空窗 D=1 无归一 | **grad>100 的常态主项**【实测】 |
| P2 | 事件项 log 域增益 σ/softplus | u→−∞ 时增益→1（λ 低估的事件纤维每事件给 ≈1 的 logit 梯度）；总范数 O(1) | 有界【实测】 |
| P3 | HT 1/r 重标定 | Σn_sup=rE ⇒ 与 1/D 相消 | 无净放大【推断+实测】 |
| P4 | **深度方向矩阵连乘**：J = Π_l ∂LN·(I+∂F_l)；残差后 LayerNorm 的 J_LN ≈ (1/σ_token)·proj·diag(g) | σ_token→0 时**前向不变（LN 输出恒归一 ⇒ loss 有限）、反向无界** | 唯一无界放大器；T=192 未发作，**T=768 发作**（见 1.5）【推断·高置信】 |
| P5 | softmax/softplus 头部 Jacobian（diag(p)−ppᵀ 等） | 谱范数 ≤1 | 无失控【推断】 |
| P6 | cum（累积强度）路径 | 不在训练损失里（loss 用 lam 与 log_lam；cum 只供解码/诊断） | 排除【代码】 |
| P7 | bf16 前向溢出 / λ 下溢 | §9-83（T=768 62k 步 NaN 写进权重）与 §9-84（57.4k 步 λ 下溢反向 1e19→inf） | **已人工修复**【裁定】 |

### 1.4 T=768 爆炸的机制链（两级）

- **触发级【推断·源码注释自证】**：bf16 前向在 T=768+大 K 批上溢出——57,587 起 244 行「loss 有限、梯度 Inf」；train_loop.py:1328-1331 的守卫注释自证同一动机。resume 确定性复撞同一坏窗口（取批计划纯函数）。
- **放大级【推断·高置信，签名匹配】**：token 方差塌缩 ⇒ LayerNorm 反向增益 ≈1/σ_token 爆炸。匹配全部观测：loss 有限而梯度 1e17-1e19、与 loss 解耦（E2）、逐步恶化（σ_token 随训练缩小）、max 发生在 **K=4** 的步（排除「大 K 维度」解释：√(4·768)=55）；与 §9-77 的独立观测互证——decode 输出沿 τ 的相对起伏训练后 2.064 → **0.00000**（trunk 输出常数化 = σ_token→0）。
- **clip 的意外作用【推断】**：Inf 总范数下 `clip_grad_norm_` 的 scale=0 ⇒ 裁剪意外充当 NaN 盾（Inf 梯度 → 零更新 → 权重存活）——这解释了 run 没死透、只付出 ≈0.11 val 代价。
- **诚实声明**：σ_token 塌缩是**高置信推断**，未在 T=768 checkpoint 上直接实测 σ_token 分布（需要 GPU/单作业纪律下的探针，见 R-A3）。

### 1.5 已有修复盘点（人工已审计，本研究无翻案）

| 修复 | 出处 | 本研究关系 |
|---|---|---|
| 非有限梯度跳步护栏（在权重被污染前拦下） | §9-83【裁定】 | 覆盖触发级；本研究补充其机制解释 |
| 事件项对数域化（log_softplus + factorized_log_lambda，反向无 1/λ） | §9-84【裁定】 | 覆盖 λ 下溢通路；本研究闭式验证了修复后的梯度确为有界 |
| clip_active 仪表化 + loss_sum_raw 对照 | RFC-0037 R3【裁定】 | 与本研究 P1 的读数建议同向 |

## 1.6 剩余建议（全部为提案，见第四部分 R-A 组与总表）

- **R-A1（仪表，零语义风险）**：记 clip_ratio（raw/阈值 的分位数）与裁剪后范数；空窗/非空窗分层 grad_norm；把 §1.3 闭式做成单元测试（防回归的梯度契约）。
- **R-A2（超参，RFC 快速通道）**：warmup（500-1000 步线性）。理由：post-add-norm 形态 + 无调度（grep 全仓无 warmup）+ P4 的 1/σ_token 增益在训练早期最危险；post-LN 对 warmup 敏感是文献共识。
- **R-A3（探针）**：σ_token 监控（一行 .std()）——把 P4 从「高置信推断」升级为可观测仪表；T=768 复跑前必须先有它。
- **R-A4（目标语义，需 RFC）**：空窗（43.8% 步）损失=纯积分项且 D=1 不归一 ⇒ 空窗步梯度范数结构性大于非空窗（探针 7.12 vs 0.198，36×）。候选：独立归一 / 降采样 / 拆先验头。

---

# 第二部分 稀疏性与离散假设（研究二）

## 2.1 离散假设的四层与证据

现行架构把「谱面生成」建立在四层离散化上，逐层给出证据：

| 层 | 内容 | 证据 | 判定 |
|---|---|---|---|
| τ 格 1/48 拍 | beat-aligned 网格（Q15【裁定】） | 谱面事件 **95.86%** 落 1/48 拍、82.76% 落 1/4 拍（§9-77①，600 张谱/782,902 事件，不经数据管线）；GOCT hop、ITGPT 48 位/拍、本项目 v2.x **三次独立收敛**同一细分 | 成立 |
| 空间格 N=128 | Δx=10.546875（派生式） | 共格碰撞是**结构性现象**：72.5% 谱面最小同刻间距=0.0 ⇒「不共格所需 N」不可达（plan 02 §M12）；N 消融工具已备、数值待回填（plan 03 M6/M7 🟡） | 成立（计数语义正确处理碰撞） |
| 桶内计数语义 | 事件项 = −Σ n_j·log λ_j（n_j≥2 贡献 2·log λ_j） | 文献 §4.4-4 点名的失真源（一桶多事件只产生 1 个 log λ 项）被计数形式**结构性排除**（plan 03 §R-03-2 断言） | 成立【推断，泊松桶计数 ~ Poisson(λ_j·dV_j)】 |
| 解码 thinning | Ogata 舍选采样，与 NLL 同构 | 760 候选 vs 期望 721 自洽（§9-63⑧）；RFC-0040 修复两处解码侧离散化缺陷 | 成立 |

**结论**：没有证据支持换掉离散假设；全部证据指向「在离散假设内修信息通路与解码工程」。

## 2.2 论文原始表述对照（lit-audit，全部逐字核对【文献A】）

| 设计点 | 论文原文（逐字） | 判定 |
|---|---|---|
| MaskGIT（arXiv 2202.04200） | "predict **randomly masked** tokens"；训练 "sample a ratio from 0 to 1, then **uniformly select** ⌈γ(r)·N⌉ tokens"；仓库所引 *We find this challenging due to inconsistency with the training task* 逐字命中；cosine schedule；8 步 256 token | 引用一致。**原文无任何内容锚定遮盖表述** ⇒ 本仓「事件锚定 + (k,τ) token 扩张 + 空格稀释 + hold 收口」是已自认的新增设计（文献库 §5.5② 标【推断】）。⚠️ 新发现：原文训练 r~U(0,1) 逐样本随机，本仓固定 r=0.5 无调度——此差异未进消融清单（plan 04 §9-3 只列了 r 数值扫描） |
| Omi et al. 2019（**arXiv 1905.09690**；勘误：早期工作简报误写 1902.04814，该号实为无关论文；仓库引用一直正确） | "we first model the **integral of the intensity function**… then obtain the intensity as its derivative… **exactly evaluate the log-likelihood… without any numerical approximations**" | 积分路径引用一致（仓库还加了两路径一致性门禁，超出原文但同向）。**桶内计数语义不来自 Omi**（原文对离散化无处方）⇒ n_j·log λ_j 是仓库自己的离散化层，数学自洽 |
| Ogata 1981 | **原文未取得**（IEEE 付费墙）——唯一引文级缺口 | 实现与教科书口径一致且更严（分块保守上界×safety≥1、逐候选校验、raise/resample、向量化等价 + KS 检验） |
| arXiv 2510.03289 式(10) | 时间步加权掩码 CE（权重+指示函数逐字命中）；三条批评逐字命中："**parallel sampling cannot be theoretically guaranteed**"、"…they provide little useful information for sampling"、"…likely still the **autoregressive** approach" | 一致；仓库用作「B4 AR 上界臂不可省」的风险提示，口径恰当（预印本、针对语言模型） |
| EBC-ZIP（arXiv 2506.19955） | "**often over 95%** contain no people"；MSE/MAE "**biased toward predicting low or zero values**"；"the **dominance of zero-valued regions weakens the supervisory signal**"；解法 = ZIP-NLL；"existing methods adopt **blockwise prediction**" | 引用准确（原文针对 MSE/MAE，RFC 未越界到 BCE）。**稀疏度量级对比**：本任务 cell 占用率 **1.3e-6**（10.58 非零格/窗，window_cache.py:31）比其「95% 零」极端约 4 个数量级 |
| GOCT / ITGPT / GenéLive! | GOCT："**binary class imbalance due to the temporal sparsity** of ground-truth chart events"→"removing the binary class imbalance"；hop=**1/48 beat**；8th unaligned 70.0 vs aligned 87.9。ITGPT："**48 evenly distributed steps per beat**" + 加权 BCE（权重 2/1.5/0.5 本轮新核实） | 一致；两处限定词校准点：GOCT「漂移」原文是 *qualitatively observed*（定性观察），RFC-0029:118 转述略超原文强度；"integral **to** successful training" 摘要带 may be |

**总判定：引用纪律成立**——未发现「谎称论文说过」；文献库的【推断】标注体系在工作。

## 2.3 现行接线的人工审计基础（本报告的对照基线）

应决策者要求，本节逐项列出现行配置与其背后的人工决策链，作为全部讨论的基线。**本研究不挑战其中任何一项的既有依据。**

| 配置项（yaml 行号） | 值 | 决策来源 | 支撑证据 | 本报告立场 |
|---|---|---|---|---|
| head_skip=false + audio_align=true（yaml:131-132） | — | RFC-0039 R1【裁定】 | plan 07 §9-62：512 窗 val_ratio 0.9608→0.7454（配对 t=+3.03）；§9-68（拆 skip 丢 τ 轴的教训推动了 head_tau_bias 的后续设计） | 尊重；本研究建议的 head_tau_bias 转正与 R1 同构（见 §2.5-1） |
| reduction=per_event（yaml 未列，代码固定） | 整式÷max(E,1) | RFC-0037 R2【裁定】 | §2.2 的 argmin 不变证明；loss_sum_raw 对照标量保留 | 尊重；研究一发现空窗 D=1 的残余不对称（R-A4 提案） |
| ReweightMode=hidden（1/r） | 数学自洽口径 | plan 04 §9-6 登记（RFC-0029 字面 1/(1−r) 与实现分歧待 RFC） | losses.py:97-105 推导 | 尊重；分歧登记维持 |
| occlusion_granularity=event + token_block + dilute（yaml:62；masks.py:423-424） | — | plan 04 §9-18【实测】 | mask 泄漏门禁抓到（泄漏=1.0 时补全退化为照抄 mask）；默认路径 mask_leak_tokens=0.00079 | 尊重；block 粒度作为已实现备选（§2.5-3） |
| occlusion_ratio=0.5（yaml:59） | — | RFC-0029 §3.3 | r 数值扫描是 plan 04 §9-3 既定待办 | 尊重；补充「固定 r vs U(0,1)」消融维度（§2.2 新发现） |
| dropout=0.1 / d_model=256 / n_layers=6 / lr=3e-4（yaml:112-142） | — | plan 04/07 既有 | — | 不动 |
| precision=bf16-mixed（yaml:203） | — | plan 07 §9-36【实测】（峰值 0.58×、步时 0.49×） | 门禁臂固定 fp32（RFC-0037 R4：bf16 重复噪声 2.8×） | 尊重；T=768 溢出教训已由 §9-83 护栏吸收 |
| grad_clip_norm=1.0（schema.py:287 默认，yaml 未覆盖） | 每步裁剪 | 人工保留 | q2 诊断「AdamW 下近安慰剂」+ clip_active 仪表（RFC-0037 R3） | 尊重；clip_ratio 分位数仪表与阈值自适应为**提案**（R-A1） |
| val_every=10000 / val_windows=512 / e2e_every=20000（yaml:31,186,192） | — | RFC-0039 R2/R3【裁定】 | §9-63 复评 | 不动 |
| gates G1/G3/G4 fail-closed + initial_head_bias=20 仅门禁路径（yaml:206-238） | — | RFC-0037【裁定】 | q2 报告 §5.1 各门禁证明力边界 | 不动 |
| scorable_target=false（yaml:66） | — | §9-80 负结果（Δ=0.0064<本底 0.051）+ 与缓存互斥【裁定】 | §9-80④ 自登记混杂（线轴 K 26→5） | **待 U1 裁定后重开**（第三部分 §3.4/§4-P0） |
| mask_lambda=false / head_tau_bias=false / head_cell_tau_bias=false（yaml:111,137,139） | 代码默认关 | RFC-0039 的原则：schema 默认故意不变，避免静默改变 smoke 等其它配置 | §9-74/76/78 实测 | §2.5-1 的转正提案 = 与 RFC-0039 R1 同构的操作（改本配置不改 schema 默认），需决策者确认 |

## 2.4 缺陷清单

### 已修复（6 项，全部有人工审计与验证）

| 缺陷 | 修法与证据 |
|---|---|
| mask 泄漏（遮盖通道等价「这里有事件」） | token 扩张 + 空格稀释；默认路径 mask_leak_tokens=0.00079（plan 04 §9-18） |
| RFC 文字 1/(1−r) 与自洽 1/r 的分歧 | losses.py 实现四种 ReweightMode、默认 hidden；分歧登记待 RFC |
| 事件项反向 1/λ 溢出（λ 下溢 → 反向 1e19→inf） | log 域孪生式（§9-84）；研究一闭式验证修复后梯度有界 |
| bf16 T=768+大K 前向溢出 | 非有限跳步护栏（§9-83）；研究一补充机制解释（P4） |
| **τ 先验不可达**（核心缺陷） | 根因：τ 位置编码只加在输入 token → 3 层 local 平均掉（训练后沿 τ 起伏 2.064→0.00000），head_skip=false 后头无第二条 τ 通路 ⇒ 无条件 τ 先验在装配上不可达。修法 head_tau_bias（192 参数，零初始化与关闭逐位同构）：被遮内 τ AUC 0.5009→**0.9522**（高于语料 τ 表自身 0.9292 ⇒ 学到的是条件排序）、val_ratio 0.6890→**0.5571@16k** 四点单调（§9-77/78） |
| 解码侧三缺陷 | RFC-0040：装饰线线轴错配、IR 格点吸附（duplicate_event）、窗口本地时间基准（跨速窗 p99 误差 2.44 拍 → 修复后 2.2e-13） |

### 未修复（7 项，按严重度；每项给程度论证）

| # | 缺陷 | 程度论证与证据 |
|---|---|---|
| 1 | **cell 分支监督稀疏（空间轴）** | 积分项对 cell 梯度恒 0（研究一机验）⇒ cell 梯度只在被遮事件格非零（1280 格 <10 个）；实测空间分布「又尖又错」：把模型输出在 token 内摊平 val_ratio 0.8867→0.7351（只摊 x → 0.6697），代价 0.19-0.28 nats/line；gap_space **58.58%** > gap_tau 42.46% 而 τ 侧已修 ⇒ 空间轴是剩余大头【实测】 |
| 2 | **解码端 hold 通道退化** | thinning 对 HOLD/HOLD_END 独立采样、无配对策略 ⇒ e2e 实测 665 个 hold 起点只配上 2、106 个零时长（§9-63⑧）；零时长 Hold 在真实语料基率为 **0/6128**（research REPORT §6.1）⇒ 产物 hold 通道实际不可用【实测】 |
| 3 | **训练/解码遮盖粒度不匹配** | 训练遮盖是 (k,τ) token 级均匀（masks.py:350 expand_to_tokens），解码揭示是 cell 级 top-k（sampling.py:214-229）⇒ 迭代解码的每个中间步输入分布（部分可见 token）在 event 粒度训练分布之外。同族：固定 r=0.5 使解码后段（高揭示比例）OOD。【推断·未实测；代码证据成立；与 MaskGIT「一步到位与训练分布不一致」同构】 |
| 4 | D1 peaks 解码未标定 | α=1 单窗 8.7-15.7 万场事件 vs 期望 0.02-2.96（10⁴× 过密）；α 翻倍只降 15-20% ⇒ α 可能不是正确旋钮（plan 05 M5.7 待办）【实测】 |
| 5 | 密度/同刻控制缺失 | 解码无最小间距、无同刻消解；same_instant_limit=None 只统计不拦截（legality.py:61-78）【代码】 |
| 6 | 消融维缺口 | r 无扫描（plan 04 §9-3 既定待办）；confidence 三候选/state_fill/schedule 无消融（M6 质量-速度曲线整条缺）；state_fill=binary 写 1.0 与 counts 语义的量纲差未量化【代码】 |
| 7 | 消融臂缺口 | B1 已实现未接线（heatmap_arm.py 858 行，G1 PASS，无训练入口、G3 基线未裁定）；B3/B4/B5 未实现；M6.8 人评未建——RFC-0029 §5.2「全部必须实现」未满足【代码】 |

## 2.5 改进选项（收益/代价/判据/裁定级别）

1. **head_tau_bias=true + mask_lambda=true 转正**（与 RFC-0039 R1 同构）：收益 = 已验证的 val_ratio 0.6890→0.5571（四点单调，−0.132 = 2.6× 本底）；代价 = 192 参数 + 单跑待重复（本底差 0.051）；裁定级别 = 超参提案（改本配置不改 schema 默认）。
2. **head_cell_tau_bias=true 单臂（下一第一优先）**：理由 = 空间轴净值 58.58%>τ 轴；同构修法在 τ 轴已验证有效；预登记判据已写好（§9-78⑤：val_ratio<0.55 + 空间命中率）。裁定级别 = 超参提案。
3. **occlusion_granularity=block（限定目标：修质量校准）**：pred/true 0.70→**0.98**（唯一证据）；对定位无帮助（τ AUC 0.5198 FAIL）。若总数校准（0.59-0.70）是当前主差距，这是唯一直接手段；代价 = Hold 收口的格子级补遮会抬高实际 r（未量化）。裁定级别 = 超参提案。
4. **解码 hold 配对策略**：修 hold 通道（当前 665:2）；需要设计（成对采样或解码后配对+兜底）。裁定级别 = 结构提案（decoder 侧，无损失语义变化）。
5. **B1 接线 / B5 采样器 / B4 AR 上界 / B3 GOCT 复现**：RFC-0029 §5.2 既定计划，非新提案；B1 缺训练入口与 G3 基线裁定（§9-20 未裁定不得报数）。
6. **ZIP-NLL 对照**（EBC-ZIP 同族）：本仓 mask_lambda 是「π→确定性 0-1」的硬约束版（已验证），ZIP 是软化版——作对照臂而非替代。裁定级别 = RFC（改目标）。

---

# 第三部分 事实变更与机制矩阵

## 3.1 数据损失（2026-11-08 现场核实【实测】）

**丢失**：`data/processed/` 整体——8551 张 RPE / 42.8 GB 音频 / MERT 特征缓存 / pairs.json 清单 / .dataset_index / fetch_report.json。仅存 data/examples|fixtures|raw（osu 时代夹具）。窗口缓存已弃用（§3.2），395 GB 重建不再需要。

**幸存**：`runs/` 全部（probe 与主 run 的日志/checkpoint——研究一/二的证据链完整）、`tests/e2e-val/outputs/`（13 个产物含实机问题谱 chart-t.json）、`research/kipphi-rpejson/`（最后一轮调研全部产物含语料基率 JSON）、docs、git。

**三层后果**：
1. 一切训练侧实验挂起在数据重建上；
2. 历史 val/ratio 与语料统计（占用率 1.3e-6、τ 吸附 95.86%、不可见 note 19.03% 等）绑定旧语料 ⇒ 新语料上必须重测，跨数据集不可比；
3. pairs.json 丢失 ⇒ 旧语料身份清单不可恢复；重抓必然漂移（Phira 曲谱增删改）⇒ 应把重建物视为**新数据集**并重建基线（G1-G4 + val 组成），而非「恢复原数据」。

**重建方案**（成本为仓库已实测值或显式标注待标定）：fetch（选择性下载，HTTP Range 省 ~90%，全量直抓约 76 GB【代码 scripts/fetch_phira.py + RFC-0029 §4.1】）→ 三级质检 + provenance 清单 → 索引（36.5 min @12 jobs【实测】）→ MERT 特征离线提取（全库墙钟未记载，需小样本标定后估算【存疑】）→ **跳过窗口缓存**（已弃用）。训练步时回到解析路径口径 ≈0.2 s（§9-52 前后对照），20k 步约 1.1 h。

## 3.2 窗口缓存弃用（用户更正，代码佐证）

dataset.py:570-573 写明 scorable_target=True 与窗口缓存**互斥**（缓存计数按旧口径物化）⇒ 最后一轮开 scorable 口径即弃用缓存。影响：训练走解析路径；本报告 §2.5-3 中「block 粒度不必重建 353 GB」升级为「缓存已不存在，粒度切换无缓存包袱」。

## 3.3 最后一轮筛选工作现状（对照 research/kipphi-rpejson/notes/REPORT-for-main-agent.md §8 的 A-E 请求）

| 项 | 内容 | 状态 |
|---|---|---|
| A | e2e LineFilter 判据 =「有**可计分** note」 | ✅ 已提交（RFC-0040） |
| B | λ 场线轴 = real_lines；装饰线原样封存/插回（往返校验逐位一致） | ✅ 已提交（RFC-0040） |
| C | dataset 目标口径 = note 级 scorable（非 fake ∧ 命中时线可见，判据单一实现 note_is_scorable） | ✅ 已提交（dataset.py:_apply_scorable_target；config 仍 false；§9-80 负结果有线轴混杂，干净重跑未做） |
| D' | **最终时刻资格复检**（吸附后 ≤1 格的淡入边界泄漏，实测 5/633 枚） | ⚠️ **已实现未提交**：keep_scorable_notes 双接线（decode_field + generate_chart）+ 5 项测试**全过**（本轮实测 2.61 s） |
| D | 红线 6 增补（零时长 Hold FATAL / 补洞哨兵禁写 / 可见贴线 >5s / 背面下半线） | ❌ 未实现（beatmorph 侧；research/.../rpejson_kit gate 已有对应实现） |
| E | 表演 note 暂不生成 | ✅ 决策已定【裁定】 |
| 语义裁定 | F 文档 R1（chartTime 语义）/ R3（表演层是否属于生成目标）/ R4（/48 量化对继承表演层）/ R5（训练侧装饰线旁路） | ❌ 待 RFC |

**「完善筛选」的真实缺口** = ①提交 D'；②D/F1/F2 落进 legality.py 与 writer（纯代码，可用幸存产物 + research tools 验收）；③RFC 裁定 R1/R3/R4/R5；④干净目标上的重跑——§9-80 的负结果是「目标口径 × 线轴 K 26→5」两个混杂的合成，不能据此认定「去表演无用」。

## 3.4 机制覆盖矩阵（mechanism-sweep）：完备性论证 + Q1 发现

**方法**：把「未知的表演/有效性机制」从开放枚举收敛为有限审计——遍历 prpr 运行时决定「渲染 → 接近 → 判定 → 计分」的全部代码路径（37 条：判定 10 / 计分 3 / 渲染 16 / 解析 7 / 包级 1），对 RPEJSON 83 条属性逐个分类「运行时是否消费 → 影响什么 → 筛选是否覆盖 → 基率 → 状态」。prpr（GPL-3.0）仅作行为规范事实分类，无代码移植。

**完备性论证**：prpr 消费面 = serde 结构体白名单（rpe.rs:142-196）⇒ 白名单外字段不可能影响有效性。判定最小字段集 = type/startTime/endTime/positionX/judgeArea/isFake/线几何/META.offset/BPMList（9 项，judge.rs 全量核对）。4 条证据缺口如实登记（快照版本、官方客户端闭源 + KPA 扩展、info.json/extra.json 包级输入、kipphi 非玩家证词）。附带：skewControl 在 prpr 零消费；pose_at 父线 alpha 链口径与 prpr「只用自身层」（rpe.rs:680）不一致（第二处语义分歧）。

### 3.4.1 Q1 发现（本研究唯一挑战现行人工决策的条目——完整证据组）

**被挑战的决策**：L2「命中时线可见 ⇒ 可计分」——来自决策者对 20260930-002922 产物实机问题的裁定链（决策者原话：「如果使用模板生成，则直接对原谱的 note 进行统计，计分的 note 所对应的判定线必然是真线…」；落地为 A/B/C 三项改动 + §9-79/80 去表演口径）。其原始证据：真实语料 45 张 53,007 note 中「落在装饰线上的可计分 note = 0」（旁证）；产物 23 枚 note（5.6%）被放到表演线（现象）。

**新证据【代码·A 级 file:line】**：
- line.rs:237——线 alpha≥0 时只决定**线贴图**透明度；
- note.rs:217——note 可见性 = note.alpha × 全局首尾淡入淡出 × alphaControl，**从不乘线 alpha**；
- line.rs:365-367——仅当层求和 <0 才整线连 note 一起消失；rpe.rs:933——RPEJSON 路径 pe_alpha_extension 恒 false。

**冲突量化**：L2 在 alpha==0（含无 alphaEvents 轨）情形把语料 **19.03%**（45 张口径）/ **22.81%**（无轨口径）的 note 判为「不可计分=表演」，而 prpr 认为它们可见、可判定、可计分。

**本报告的立场（三句话）**：
1. 这**不是**对 L2 的翻转请求——官方客户端闭源，prpr 只是一份运行时证词；且 L2 作为**目标卫生决策**可能仍然正确（把「线消失处仍在下落的 note」排除出目标，可能有利于学习信号）。
2. 但 L2 的**原始论证链里有一条语义假设已被 A 级证据动摇**（「看不见 ⇒ 不可判定」），必须做裁决实验后才能继续扩大其使用面（当前 yaml scorable_target=false，尚无生产影响；数据重建恰好给了零成本的重裁定窗口）。
3. 裁决实验 = 实机探针 E/F（REPORT §10-1 已登记：其余全同、只切线在命中时刻的可见性），判读 = 「alpha==0 线上的 note 在实机是否可判定/计分」。无论结果如何，L2 的目标卫生语义与运行时语义应作为**两个独立配置**管理（Q8）。

**附带分歧**：pose_at 的父线 alpha 链口径（phigros.py:735-751）与 prpr「只用自身层」不一致——登记为第二处语义分歧，与 RFC-0030 登记的位置合成问题同族。

### 3.4.2 未知-未测机制清单（U1-U7，按证据强度×分歧风险排序）

| # | 机制 | 量级/出处 | 测法 |
|---|---|---|---|
| U1 | 线 alpha==0 语义分歧（=Q1） | 19-23% note | perf.py 把「命中时不可见」拆 <0 / ==0 两桶 + 实机探针 E/F |
| U2 | judgeArea 直接缩放命中 X 窗（judge.rs:583/753） | 13.5% note 携带；产物恒写 1.0 ⇒ 分布分歧 | pernote.py 加直方图 |
| U3 | attachUI 线上的 note（chart.rs:44-56 剔出渲染序 ⇒ 永久不可见但照常判定计分） | 51 线 / 0.88%，线上 note 未测 | 一次 CPU 扫描 |
| U4 | isCover≠1 = show_below（fake note 命中后不消失 =「永久表演元素」新形态） | 1.86% 线 | glue_kind_agg 加交叉列 |
| U5 | speed 积分 legacy/modern 双模式（RPEVersion≥170 × info.useRPE170Speed） | 渲染层 | 待测 |
| U6 | alphaControl 贴线淡出用法 | 5792 线全有 Controls，用法未测 | perf.py 求值 x=0 |
| U7 | gate 缺口：father 死环、hitsound 缺失两条 prpr 拒载路径 | rpe.rs:915-931 / 553-575 | gate.py 加 ~20 行 |

## 3.5 未知机制的方法论（回应「仍不完善——尚有未知的机制」）

1. **运行时覆盖矩阵（有限性论证）**：见 §3.4——把开放枚举收敛为有限审计；矩阵将随 prpr 版本快照更新。
2. **正判据（可玩性不变量）替代负清单**：对每枚玩法 note 强制——存在区间：从屏内某处、非零相对速度、全程 alpha>0、全程在屏内、方向与该线其它 note 一致地接近判定线（Hold 正时长）。仪器现成（tools/replay.py 屏幕轨迹复演）。上轮 9 枚「贴线 11.8 s」note 在此不变量下无需知道「表演」是什么即被拦下。⚠️ 边界：不变量是**必要条件非充分条件**——挡「不可判定」，不回答「好不好玩/该不该生成」（F 文档 R3 议题）。
3. **基率证伪常设回路**：任何产物-语料分歧特征 → 基率测量 → 零基率进 FATAL、高基率进 INFO/记账（上轮 G2/G4/G5 被推翻正是本回路的成功案例）。

---

# 第四部分 统一路线图

> 每项给出：内容 / 理由 / 证据 / 预登记判据 / 代价 / 依赖 / 裁定级别。

## P0（无数据依赖，立即）
| # | 事项 | 理由与证据 | 判据 | 裁定级别 |
|---|---|---|---|---|
| P0-1 | 提交资格复检层（keep_scorable_notes） | 已实现、5 项测试全过（本轮实测）；堵 5/633 吸附边界泄漏 | 测试通过 + e2e 产物复检计数入 stats | 执行既定计划（RFC-0040 §6） |
| P0-2 | U1 裁定实验：perf.py 两桶测量 + 实机探针 E/F | §3.4.1 证据组；19-23% note 的口径归属未定 | 探针 E/F 实机判读；两桶分布 | **语义裁定请求（RFC）** |
| P0-3 | F1/F2 + U7：legality 增补（零时长 Hold FATAL、哨兵禁写、可见贴线 >5s）+ gate 补齐 | 基率 0/6128、0/60 张（零基率缺陷）；rpejson_kit 已有实现可移植判据（非代码） | 幸存产物上 FATAL 清零 | 执行既定计划（research REPORT §8-D） |
| P0-4 | R-A1 仪表 + R-A3 σ_token 探针 | 研究一 §1.6；零语义风险 | 仪表入 loss_history | 超参/仪表提案 |

## P0.5（数据重建，与 P0 并行）
fetch 选择性下载 → 质检+provenance → 索引 → MERT 特征（跳过缓存）→ 语料统计重测（占用率/τ 吸附/scorable 率，探针现成）→ G1-G4 门禁与 val 基线重建（RFC-0039 R2 的分层抽样在新语料上重跑）。理由：训练侧一切实验的前置；「新数据集」定位避免与历史数字伪比较。

## P1（训练侧，依赖 P0.5 + P0-2 的目标口径裁定）
按序：干净目标重跑 probe_taubias 基线（同配置重复，§9-78⑤ 自要求）→ head_cell_tau_bias 单臂（预登记判据 §9-78⑤）→ §2.5 其余项（block 粒度限质量校准目标、hold 配对、r~U(0,1) 消融）。理由：判据已预登记的项优先；目标口径先落定避免二次返工。

## P2（范式层，依赖 P1 产出）
D1/D2 对照出数（M5.7）→ M6 质量-速度曲线 → B1 接线 → B5/B4/B3（RFC-0029 §5.2 既定）→ H 文档 P2 项（条件降噪/分层报告/音频干预）→ 表演层生成目标（R3 裁定后）。

---

# 第五部分 与现行人工决策的关系总表

| 本报告建议 | 级别 | 是否挑战既有决策 |
|---|---|---|
| 提交资格复检层；F1/F2/U7；B1-B5 臂；数据重建 | 执行既定计划（RFC/REPORT 既有裁定） | 否 |
| head_tau_bias+mask_lambda 转正；head_cell_tau_bias 单臂；block 粒度（限质量校准）；warmup；clip 仪表化 | 超参提案（RFC 快速通道） | 否——与 RFC-0039 R1 的转正先例同构；依据均为仓库自己的预登记判据 |
| **L2 运行时语义裁定（U1+探针 E/F）** | **语义裁定请求（RFC）** | **是——本报告唯一挑战项**；以 A 级证据组 + 裁决实验呈报，明确不请求直接翻转，且区分「运行时语义」与「目标卫生」两个独立决定 |
| r~U(0,1) 消融维度；GOCT 措辞校准；Omi arXiv 号勘误 | 文档补记 | 否 |
| 空窗目标语义（R-A4） | RFC（改目标） | 否——RFC-0037 R2 的既定权衡的新证据 |

# 第六部分 存疑清单（汇总；完整版见各产物）

**研究一**：σ_token 塌缩未直接实测；「1.2 epoch」实为 1.1138；resume 源 checkpoint 无记录；重复步保留口径影响严重度读数；TB 未逐点对账。
**研究二**：Ogata 原文缺失（引文级）；粒度不匹配与 r 固定均为代码级推理未实验量化；head_tau_bias −0.132 单跑（本底 0.051）；block 读数组数少（92）且在 mask_lambda checkpoint 上量；scorable 负结果混杂；plan 07 数字源自不入库探针未独立复跑；ar5iv 抓取截断范围。
**机制矩阵**：prpr 快照版本对应关系；官方客户端闭源；包级输入（info.json/extra.json）未纳入；kipphi 非玩家证词。
**数据**：特征提取全库墙钟未记载；新语料漂移幅度未知（重抓后由 fetch_report 记账）。

# 附录 A 复现入口

- 研究一探针：`.venv/Scripts/python.exe runs/_research/q5_gradient_math_probe.py`（纯 CPU；产物 q5_gradient_math.json）；对账诊断 q5_dbg_grad.py / q5_dbg_fd.py / q5_dbg_iso.py。
- 日志考古：runs/_research/q5_scan_runs.py 等（明细 q5_grad_explosion.md）。
- 研究二机制矩阵：runs/_research/q6b_mechanism_matrix.md/.json。
- 最后一轮工具：research/kipphi-rpejson/tools/*.py（split_template/pernote/glue_visible/replay 等）与 rpejson_kit（33 项单测）。
- 文献核对：ar5iv/arxiv 直取（2202.04200 / 1905.09690 / 2506.19955 / 2510.03289 / 2311.13687 / 2607.14148 / 2202.12823）。

# 附录 B 产出物索引

runs/_research/q5_gradient_paths_report.md（研究一）；q5_grad_explosion.md（日志考古明细）；q6_sparsity_report.md（研究二，含 §7 事后补充）；q6b_mechanism_matrix.md/.json（机制矩阵）；research/kipphi-rpejson/notes/*（最后一轮调研）。

# 附录 C 撰写过程与可核验性说明

本报告由 lead 综合 5 个子 agent 的独立调研产出（各自回报原文保留在会话记录与 runs/_research/），所有「实测」数字均可在附录 A 入口复跑；所有【代码】断言给出 file:line；所有【文献A】引句为本轮逐字抓取。报告对现行人工决策的立场已在第五部分逐项分级；对唯一挑战项（L2/Q1）提供了完整证据组与裁决实验设计，并明确以裁定请求而非推翻请求的形式呈交决策者。
