# 数据集卡（Dataset Card）：`BeatMorph-Phira-3K-v1`（3,000 精选 Phigros 社区谱面数据集）

> 状态：**已冻结作 Volume-0 基础集**（2026-12-15 起生产训练已通过增量 `+2,800` 谱扩展为 **`BeatMorph-Phira-5.8K-v2`**，`CLEANING_VERSION=3`，见 [RFC-0054](../decisions/RFC-0054-incremental-5800-sieve-warmstart-and-triton-hotpath.md) 与 [docs/architecture/01-contracts-and-data.md](../architecture/01-contracts-and-data.md)） ｜ 编制与落地日期：2026-12-11 ~ 2026-12-12 ｜ `3K-v1` 规模：**3,000** 张精选 RPEJSON + 75 Hz MERT 音频配对
> 关联：[phira-dataset-survey.md](phira-dataset-survey.md) ｜ [phigros-format.md](phigros-format.md) ｜ [RFC-0041](../decisions/RFC-0041-phira-runtime-cleaning-and-censored-domain.md) ｜ [RFC-0048](../decisions/RFC-0048-stage-centric-cleaning-routing-and-epoch-stationarity.md) ｜ [RFC-0049](../decisions/RFC-0049-portable-compact-window-cache-v3-and-amd-training.md) ｜ [RFC-0051](../decisions/RFC-0051-spatially-aware-channel-head-and-controllable-style-conditioning.md)
> **事实纪律**：本文第 1–5 节包含设计规范与 **2026-12-12 实抽实测值**（均源自 `data/processed/curate_3000_report.json`、`pairs_3000_v1.json`、`verify_window_cache_manifest` 及 `runs/gates_3000_v3_standalone/20261211-192055/gates.txt`）。

---

## 1. 数据集身份、来源池与合规边界

| 字段 | 规范值 |
| :--- | :--- |
| **数据集标识** | `BeatMorph-Phira-3K-v1` |
| **样本粒度** | 整首曲目音频特征（75 Hz `MERT-v1-330M` 第 12 层，1024 维）+ 清洗后可用判定线 RPEJSON + 可控风格标签 |
| **本地候选总池**（实测） | 全站枚举 `meta.jsonl` **9,811** 张（`chart_id` `3..86659`）→ 本地完成解析与音频配对 **8,883** 张（`charts.jsonl`）→ **音频特征已就绪 8,797 张**（`8,313` 个独立 `audio_sha1` `.npz`，`100%` RPE 格式） |
| **目标抽选规模** | **3,000** 张精选谱面（`Train 2,600 / Val 200 / Test 200`） |
| **实测紧凑缓存体积** | **`36.97 GiB`**（`uint8_chan` `v3` + `static_occl=False(train)/True(val)`：Train `259,795` 窗 `34.21 GiB` + Val `21,066` 窗 `2.76 GiB`，合计 `280,861` 窗 / `550` shard） |
| **合规红线**（[BasePlan §4.4](../BasePlan.md)） | ① 原始音频/谱面与 `.npz` / `v3` 缓存一律 `.gitignore` 不入库；② 最终权重不公开发布；③ 每条清单保留逐张 `Provenance`（`chart_id` / 来源 URL / 查询口径 / 脚本版本） |

### 1.1 候选池实测基线统计（`n = 8,797` 特征就绪 RPE 谱，2026-12-11）

- **官方认证子集（Gold = `ranked ∨ stable`）**：共 **505** 张（`ranked=468`、`stable=500`），占候选池 `5.74%`。
- **创作时间分布（按 `created` 半年期分组）**：
  - `2023` 年 **1,073** 张（`12.2%`）：`H1=277`, `H2=796`
  - `2024` 年 **2,388** 张（`27.1%`）：`H1=1,170`, `H2=1,218`
  - `2025` 年 **2,674** 张（`30.4%`）：`H1=1,169`, `H2=1,505`
  - `2026` 年 **2,662** 张（`30.3%`）：`H1=1,439`, `H2=1,223`
- **原始定数分布（`difficulty`）**：
  - `<= 0`（未标定）：`152` 张 ｜ `0.1–11.9`：`506` 张 ｜ `12.0–13.9`：`1,126` 张 ｜ `14.0–14.9`：`1,754` 张 ｜ `15.0–15.9`：`2,690` 张 ｜ `16.0–16.9`：`1,611` 张 ｜ `>= 17.0`：`956` 张
- **原始物理结构分位（未经 `RFC-0048 R4` 归并前）**：
  - 原始线数 `n_lines`：`p50=25, p75=42, p90=66, p95=97.2, p99=177`
  - 原始平均密度 `NPS`：`p10=4.13, p50=7.24, p90=11.75, p99=20.39`
  - 原始 `max_simultaneous_onsets >= 7` 占比 **`27.7%`**（`2,437 / 8,797`），主要来源包括：视觉表演 `isFake` 装饰层未清洗前混入计数，以及部分多指/键盘/整活抽象谱。

### 1.2 Phira 实时接口字段约束（`GET /chart/multi-get`，A 级 + 实测）

2026-12-11 对 `https://api.phira.cn/chart` 与 `https://api.phira.cn/chart/multi-get?ids=...` 实测确认：

- **无公开下载量/游玩次数接口**：列表与详情响应均不返回游玩人次或下载量，唯一反映累计参与人数的字段是 **`ratingCount`**（独立打分人数）。
- **有效评分与状态字段**：`rating`（$\in [0, 1]$，当 `ratingCount == 0` 时服务端返回先验分约 `0.7713`）、`ratingCount`、`reviewed`、`stable`、`ranked`、`stableRequest`（申请上架评议中，高意愿精品弱信号）、`chartUpdated`（真实改谱时间戳，优于受评论更新影响的 `updated`）、`created`、`tags`、`description`、`hidden`。
- **本地元数据补全需求**：当前 `data/processed/meta.jsonl` 因 `PhiraChartMeta` Schema 过滤未持久化 `rating`、`ratingCount`、`reviewed`、`stableRequest`、`chartUpdated`、`description`、`hidden`。执行抽选前需先调用 `/chart/multi-get`（按 `100 ID/批` 约 `88` 次请求）一次性补齐为 `data/processed/meta_enriched.jsonl`。

---

## 2. 三层反“高分抽象谱 / 观赏谱”硬过滤门禁（Hard Gates）

> **核心原则**：社区 `rating` 高分不等于主流可玩质量（整活、愚人节、纯视觉特效、6K/8K 键盘弹幕谱在社区常获高点赞/高评分）；因此在计算任何质量排序分之前，必须依次通过以下三层物理与语义硬过滤。

### Gate L0+：元数据与显式非常规文本剔除
1. **平台状态拒绝**：`hidden == true`、`reviewed == false`（`Gold` 除外）、`division ∈ {"troll", "visual"}`、`type == 1`（`special`）。
2. **标签 / 简介 / 曲名 / 等级关键词黑名单**（不区分大小写匹配 `tags` ∪ `description` ∪ `name` ∪ `level`）：
   - `troll`、`visual`、`整活`、`抽象`、`粪谱`、`观赏`、`纯观赏`、`愚人节`、`愚人`、`测试`、`废案`、`AI生成`、`自动生成`、`键盘`、`6K`、`8K`、`10K`、`弹幕`。
   - **豁免说明**：诸如《赴大荒》（`id=15831`）简介中的 `"有些多指"`、常规曲风/活动标签（`6thpecjam`、`Vocaloid`、`底力`）**不在此阶段封杀**，由 Gate B 的**清洗后可玩多押物理指标**精确把关。

### Gate B：清洗后可玩几何合理性门禁（`RFC-0041` + `RFC-0048 R4` 后物理空间）

> ⚠️ **必须基于清洗并归并透明叠线后的真实可玩音符统计**，切勿直接用原始未清洗 `charts.jsonl`（避免无害视觉演出 `isFake` 装饰音符误杀正常高质量故事板谱）。

| 检验维度 | 允许区间 / 阈值（设计规范） | 拦截目标 |
| :--- | :--- | :--- |
| **虚假演出比 `fake_ratio`** | `<= 0.75`（清洗保留真实可玩音符数 `>= 60` 且 `<= 4,500`） | 纯动画 PV 观赏谱、空谱、超长串烧体力测试图 |
| **有效时长 `effective_duration_s`** | `45.0 s <= dur <= 420.0 s` | `<45s` 短片段梗谱、`>7min` 极端超长体力耐久图 |
| **等效定数范围 `difficulty_eff`** | `6.0 <= difficulty_eff <= 17.5`（含未标定谱按 NPS 回填后检验） | 极低白水练习谱与 `18+` 不可玩超纲谱 |
| **定数-密度一致性** | `1.0 <= playable_nps <= 22.0` 且 `0.35 <= playable_nps / median_nps(diff_bin) <= 2.50` | 标低定数塞超高密度的诈骗谱 / 高定数极稀异常谱 |
| **主流多指可玩性边界** | `playable_max_simultaneous_onsets <= 5` 且同拍 `>=3` 押占总拍数 `<= 0.12` | 双手以外键盘 6K–10K、全曲糊键弹幕谱（保留 2–4 指交互段） |
| **四键型结构均衡度** | `tap_ratio >= 0.20`、`drag_ratio <= 0.70`、`flick_ratio <= 0.45`、`hold_ratio <= 0.55` | 纯蛇（全 DRAG）、全划（全 FLICK）、纯长条（全 HOLD）单机制整活谱 |
| **归并后活性线预算** | `K_clean <= 48`（经历 `RFC-0048 R4` 归并后） | 防止百线超重尾占用过多轴向注意力算力，兼顾本地 8 GB `B=4` 安全下限（实测 `K=48, B=4` 峰值 `5.71 GiB`） |

### Gate C：`75 Hz` 音频-谱面互相关对齐质检（[RFC-0041 L1](../decisions/RFC-0041-phira-runtime-cleaning-and-censored-domain.md)）
- 全数执行 `check_audio_chart_alignment`，拒绝音频错配、严重 `offset` 漂移或未标注变速造成时间基错位的样本。

---

## 3. 去偏差质量评分公式（解决“唯评分论”与“新老谱曝光不公”）

通过 Gate L0+/B/C 的候选谱（预计约 `5,800–6,500` 张），**绝不**按全库裸 `rating` 或裸 `ratingCount` 截断，而是按 **`created` 半年期世代（Cohort：`2023-H1` .. `2026-H2`）内做同代归一化**：

1. **世代内经验贝叶斯缩水评分（Empirical-Bayes Rating）**：消除 `ratingCount` 极少样本（`n=0..3`）的虚高高分与新谱随机波动：
   $$R_{\text{EB}}(c) = \frac{n_c \cdot r_c + m_0 \cdot \mu_{\text{era}}}{n_c + m_0}, \quad m_0 = 15$$
   其中 $r_c = \text{rating}$，$n_c = \text{ratingCount}$，$\mu_{\text{era}}$ 为该半年期同代谱的平均评分。
   - **底线质量熔断**：要求 $R_{\text{EB}}(c) \ge 0.78$；且当 $n_c \ge 10$ 时，原始 `rating` 不得低于 `0.76`。
2. **同龄曝光速度分位（Age-Normalized Engagement Velocity）**：取代偏袒老谱的绝对 `ratingCount`：
   $$v(c) = \frac{\log(1 + n_c)}{\log\!\big(1 + \max(\text{age\_days}(c),\, 14)\big)}$$
   在所属半年期世代内将 $v(c)$ 转为经验分位秩 $V_{\text{era}}(c) \in [0, 1]$，使 2026 年上新 1 个月的佳作仅与 2026-H2 同代新作比热度。
3. **谱面内容新近度权重（Freshness）**：使用真实改谱时间戳 `chartUpdated`（而非评论刷新的 `updated`）：
   $$T_{\text{rec}}(c) = 2^{-\text{age\_days}(c) / 540}$$
   （半衰期 `540` 天 = 1.5 年，兼顾新潮流审美同时保留经典佳作基准）。
4. **综合质量排序分 $S(c)$**：
   $$S(c) = 0.45 \cdot \text{pct}_{\text{era}}\!\big(R_{\text{EB}}(c)\big) + 0.30 \cdot V_{\text{era}}(c) + 0.15 \cdot T_{\text{rec}}(c) + 0.10 \cdot \mathbb{I}[\text{stableRequest}(c)]$$

---

## 4. `3,000` 精选集配比与防垄断配额矩阵

### 4.1 层级构成（Tier Mix）
- **Gold 锚点集**：所有通过 Gate L0+/B/C 的官方 `ranked ∨ stable` 谱 **100% 全量入选**（按 candidates `505` 张估计，清洗后约 **`460–490` 张，占 `~16%`**），提供最稳固的官方级审美与采音对齐锚点。
- **Silver-Curated 精选集**：剩余名额（约 **`2,510–2,540` 张，占 `~84%`**）按 `(年代 × 定数)` 分层配额从同代 $S(c)$ 由高到低贪心抽取。

### 4.2 时效性倾斜（Temporal Mix —— `2025–2026` 近两年占 **65%**）

| 创作年份 (`created`) | 候选池原生占比 | **3K 精选目标占比** | **目标张数** | 采样倍率 / 选拔理由 |
| :---: | :---: | :---: | :---: | :--- |
| **`2026`** | `30.3%` (`2,662`) | **`38.0%`** | **`1,140`** | 最新审美与现代配置语言主力（入选率 `~43%`） |
| **`2025`** | `30.4%` (`2,674`) | **`27.0%`** | **`810`** | 兼具现代配置风格与充分社区验评（入选率 `~30%`） |
| **`2024`** | `27.1%` (`2,388`) | **`23.0%`** | **`690`** | 主力中期高口碑谱面，含大量 `Gold` 经典 |
| **`2023`** | `12.2%` (`1,073`) | **`12.0%`** | **`360`** | 精选经典老牌高评价作品（严格保留 Gold 与顶级常青谱） |
| **合计** | `100%` (`8,797`) | **`100%`** | **`3,000`** | **近两年占比 `65%`**，显著向现代主流审美倾斜 |

### 4.3 定数难度配比（Difficulty Mix —— 兼顾常规可读性与高难爆发段）

| 等效定数区间 (`difficulty_eff`) | 候选池可用量 | **目标占比** | **目标张数** | 训练集角色 |
| :---: | :---: | :---: | :---: | :--- |
| **`6.0 – 11.9` (HD / 稳健基底)** | `~506` | **`8.0%`** | **`240`** | 稳定音型采音与低 NPS 节拍基线 |
| **`12.0 – 13.9` (IN 下位)** | `1,126` | **`17.0%`** | **`510`** | 主流大众手癖与基础交互范式 |
| **`14.0 – 14.9` (IN 中上位)** | `1,754` | **`23.0%`** | **`690`** | Phigros 核心游玩舒适区 |
| **`15.0 – 15.9` (IN 巅峰 / AT 入门)** | `2,690` | **`30.0%`** | **`900`** | 社区创作精华最多、配置最丰富核心区 |
| **`16.0 – 17.5` (高难爆发)** | `~2,567`（含 `>=17` 截断前） | **`22.0%`** | **`660`** | 复杂复合键型、双押与技巧段学习 |
| **合计** | `~8,643` | **`100%`** | **`3,000`** | 无偏覆盖全实用难度梯度 |

### 4.4 防垄断与可控风格保底约束

1. **曲目去重上限**：同一 `audio_sha1` 或归一化 `song_key` 至多入选 **2 张**（不同谱师/高口碑不同难度），确保 3,000 张谱覆盖 **`>= 2,750` 首独立曲目**，防止热门单曲刷屏导致过拟合。
2. **谱师多样性上限**：同一 `charter`（按小写规范化）在 `Silver-Curated` 中最多入选 **25 张**（`Gold` 不受限），避免极少数高产谱师个人癖好主导模型分布。
3. **风格底限保底**（服务 [RFC-0051 R3](../decisions/RFC-0051-spatially-aware-channel-head-and-controllable-style-conditioning.md) `style_ratios` 学习）：在全部 3,000 张中强保底至少 **`15%`（`>= 450` 张）`flick_ratio >= 0.10`** 且至少 **`15%`（`>= 450` 张）`hold_ratio >= 0.16`** 的富少数键型谱，防止 `TAP` 先验压垮划键与长条学习信号。

---

## 5. 防泄漏切分方案（Train / Val / Test）

- **按曲目强隔离（Zero Audio/Song Leakage）**：按 `audio_sha1 ∪ song_key` 连通分量做分层组切分：
  - **`Train`：`2,600` 张（`86.7%`）**
  - **`Val`：`200` 张（`6.7%`）**（对年份 `2023..2026` 与定数 `5` 档双分层，支持 `RFC-0039 R2` `val_windows=512`）
  - **`Test`：`200` 张（`6.7%`）**（**显式锁定 `chart_id=15831`《赴大荒》归入 `test`**，确保所有端到端评测全程盲测无泄漏）

---

## 6. 实抽落盘清单、存疑项核实与云端交付状态（2026-12-12 实测）

依据 [AGENTS.md §5](../../AGENTS.md)，第 1–5 节预留的 3 项存疑边界均已由 [curate_phira_3k.py](../../scripts/curate_phira_3k.py) 全量扫描实证完结，结果记入 `data/processed/curate_3000_report.json` 与 `data/processed/pairs_3000_v1.json`：

### 6.1 门禁淘汰漏斗实测（`8,797 -> 3,000`）

1. **`/chart/multi-get` 元数据补全**：拉取 `8,794 / 8,797` 张落盘 `data/processed/meta_enriched.jsonl`。
2. **Gate L0+**：通过 **`8,293 / 8,797`**（淘汰 `unreviewed=180`、`blacklist:键盘=149`、`观赏=37`、`测试=31`、`愚人节=27`、`整活=24`、`抽象=18`、`6k=13`、`粪谱=12` 等）；成功解析并经 `RFC-0041/48` 清洗 **`8,258`** 张（`ValueError` `35` 张）。
3. **Gate B（清洗后可玩几何门禁）**：通过 **`6,178 / 8,258`**（主要拦截 `max_sim>5` `1,354`、`ge3_ratio>0.12` `750`、`diff_range` `459`、`tap<0.20` `124`、`nps_vs_diff_median` `84`、`dur_range` `78`、`notes_range` `77`、`drag>0.70` `46`、`fake_ratio>0.75` `45`、`nps_abs` `38`、`hold>0.55` `16`、`K_clean>48` 仅 **`8`**、`flick>0.45` `3`）。
4. **世代质量熔断 + Gate C（75 Hz L1 对齐）**：质量熔断淘汰 `164` 张 → `6,014` 张；L1 对齐淘汰 `182` 张（`audio_tempo_drift=151`、`audio_offset_mismatch=31`）→ 最终全合格候选池 **`5,832`** 张。

### 6.2 实得配比、多样性与原存疑项核实

- **切分与隔离**：`Train 2,600 / Val 200 / Test 200`（同曲跨谱泛化对 `89`；`chart_id=15831`《赴大荒》锁定在 `test`；`song_key` 与 `feature_key` 三集严格两两零重叠）。
- **层级与防垄断**：`Gold=443`（`14.8%`）/ `Silver=2,557`（`85.2%`）；独立音频 `audio_sha1` **`2,920`** 首、归一化曲目 **`2,723`** 首、独立曲师 **`2,396`** 位。
- **时效与定数实得分布**：
  - 年份：`2026: 1,124 (37.5%)` ｜ `2025: 826 (27.5%)`（**近两年合计 `65.0%`**）｜ `2024: 713 (23.8%)` ｜ `2023: 337 (11.2%)`；
  - 5 档定数精确命中目标 **`240 / 510 / 690 / 900 / 660`**；
  - 风格底限：`flick_ratio >= 0.10` **`642`** 张（`21.4%`），`hold_ratio >= 0.16` **`843`** 张（`28.1%`），**0 次强制换出**；
- **原 §6 三项存疑边界闭环**：
  1. **跨格溢出**：全库仅发生 **`39`** 张同定数向邻近更新年份溢出回补，难度配比与近两年 `65.0%` 时效斜率全部保真；
  2. **`2026-H2` 零评分占比**：最终入选的 `2026-H2` 谱面中 `ratingCount == 0` 实得为 **`0`** 张；
  3. **清洗后 `K_clean` 分布**：`K_clean > 48` 全库仅淘汰 `8 / 8,258` 张（`< 0.1%`），入选 `3,000` 张实测 `K_clean` 最大 **`38`**、中位数 **`4`**。

### 6.3 `v3` 便携缓存指纹、CUDA 门禁与私有分发路径

| 切分 | 缓存目录（`data/processed/window_cache/`） | 窗口数 / Shard | 磁盘体积 | 完整指纹 / 便携指纹 (`portable_fp`) |
| :--- | :--- | :---: | :---: | :--- |
| **`train`** | `train/abf1595ff2734694` | `259,795` / `508` | `34.21 GiB` | `abf1595ff273469495d1da43ed937becb1c4cad4` / `f274b7c1dcb963096f05c720e053e68638156c3d` |
| **`val`** | `val/7db14f478b103b8f` | `21,066` / `42` | `2.76 GiB` | `7db14f478b103b8fe88347c5e1e095bf1e7d345d` / `c54cb1e772c9a5af4a88d56a1611aa3741ee9c86` |

- **SHA-256 与独立读取**：`verify_window_cache_manifest` 两集均通过（`degraded_windows = 0`）；`ChartPairDataset(..., window_cache_standalone=True)` 直接就绪。
- **CUDA 独立门禁实跑（`phigros_masked_amd --gates-only`，`runs/gates_3000_v3_standalone/20261211-192055/gates.txt`）**：
  - `[PASS] G1 单batch过拟合`：`loss 342.939270 -> -1.057737`（300 步）
  - `[PASS] G3 常数基线`：模型 `-1.696440` vs 均值基线 `6.537797`
  - `[PASS] G4 帧率契约`：`1.20s × 75.0Hz = 90.0 帧`，实际 `90` 帧（差 `0.0`）
- **ModelScope 私有分发仓库**：`UnSultan/BeatMorph-Phira-3K-v1`（`--visibility private`，路径前缀 `v3_3000/`），清单与云端流式解压包 `v3_3000/manifests_and_unpack.tar` 已验证上传，分片 `.tar` 随 `upload_window_cache_ms.py` 后台持续同步。
