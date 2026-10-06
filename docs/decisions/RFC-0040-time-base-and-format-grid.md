# RFC-0040 — 生成侧时间基准唯一化：窗口本地 BPMList 取精确限制 + 事件时间落到格式格点

- 状态：**采纳**（决策者 2026-10-06 直接裁定通过）｜ 提出日期：2026-10-06 ｜ 决定日期：2026-10-06
- 提出者：主会话（实测与诊断见 plan 07 §9-85 / §9-86）
- 影响模块：`beatmorph/field/grid.py`、`beatmorph/data/dataset.py`、`beatmorph/data/window_cache.py`（不变量注释）、
  `beatmorph/decoder/pipeline.py`、`beatmorph/infra/e2e.py`、`tests/unit/field/test_local_bpm_points.py`、
  `tests/unit/decoder/test_format_grid_snap.py`、plan 07 §9-85、README 交接件

---

## 1. 背景（怎么发现的）

触发是一次**人工审阅**：决策者用最新 checkpoint 与 `best.pt` 各跑一次端到端生成，随后 `beatmorph-export-phira`
导出被拒 —— `duplicate_event`（与前面的事件完全相同）。产物是 e2e 自己校验过「0 违规」的，导出侧却拒收
⇒ 顺着「两个检查程序谁错了」这条线查，抓到**两个独立缺陷**，第二个比第一个严重得多。

### 1.1 缺陷 A：IR 允许格式表示不了的时间（第一个被抓到的）

- 生成事件的绝对时间是**连续**的：`decode_thinning` 在 `[τ_start, τ_end)` 上均匀采样（Ogata），
  `decode_peaks` 落在**格中心** `(k + 1/2)·Δτ`；而 RPE 的 beat 三元组只能表示 **1/48 拍**的格点。
- 于是 IR 里两枚 `t` 不相等的 note，写出来可能是**完全相同**的两条；`check_chart` 跑在 IR 上看不见它，
  **读回来**才判 `duplicate_event` ⇒ 产物自称「合法」，导出侧**正确地**拒绝（红线 6 想防的正是这件事，
  但防线开在了错误的一侧：校验的不是将要写出的那张谱面）。
- 实测（`tests/e2e-val/outputs/20261006-105635-step248000`）：第 30 条线上两枚 note 的
  `startTime / positionX / above / type` 全同；IR 侧 0 违规、读回侧 1 违规。
- 量化细节：`round` 用的是**银行家舍入** ⇒ `decode_peaks` 的格中心被推到相邻**偶数格**的边界，
  cell 1 与 cell 2 都落到格 2（实测）⇒ 静默丢事件。

### 1.2 缺陷 B：窗口本地时间基准（更严重，且完全不报错）

窗口网格（`PairSample.grid` / `SongWindows.window_grid`）的 `bpm_points` 是**单段** `[(0, bpm_eff)]`，
`bpm_eff = 60 / J(τ_start)`。它**只在窗口 BPM 纯**（窗内没有换速点）时等于真值：

| 路径 | 窗口从哪来 | BPM 纯？ |
|---|---|---|
| 训练 | `_plan_windows` + `_window_is_safe` 把换速点当**阻塞条件**（与 Hold 同级，记账 `skipped_bpm`） | ✅ 计划里全纯 |
| 生成（`SongWindows`） | 整首歌按 `t_window` **平铺**（不允许留空洞） | ❌ 真实语料 **2.44%** 的窗口跨换速点 |

实测（`runs/_probe_bpm_purity.py`：40 张谱 / 1107 窗 / 每窗 33 个 τ 采样点，对照「窗口单段换算 + 窗口起点」
与「全局分段换算」）：

| 分位 | 误差（拍） |
|---|---|
| 中位 | 3.5e-14（浮点噪声 ⇒ 纯窗口精确） |
| p90 | 1.1e-13 |
| **p99** | **2.44** |
| **最大** | **14.4**（120 BPM 下 7.2 秒） |

- 受影响的量：`pair_events` 的 `t_s`/`hold_time_s`、`filter_field_events_by_line` 里 alpha 的采样时刻、
  e2e 的 `origin + 窗内秒`。**每一个**跨速窗口解出的事件都被同一个因子缩放 ⇒ note 落点错位到整小节。
- 附带影响：模型从未在跨换速点的窗口上训练过（计划把它们跳过了），生成侧却会喂给它这样的窗口 ⇒ 分布外；
  而 `model.audio_align=true`（生产配置）用**窗口本地秒**取音频帧，与 `_slice_audio` 的**全局**切片不同基。

---

## 2. 裁定（三条，均已通过并落地）

### R1　窗口本地 BPMList = 谱面 BPMList 在窗口上的**精确限制**

新增 `beatmorph.field.grid.local_bpm_points(bpm_points, *, tau_start, tau_end)`（**唯一实现**）：

- 首段仍取 `60 / J(τ_start)`（**与旧写法逐位相同**）；
- 窗内每个**真正跳变**的换速点（同 BPM 的分段不算，避免无谓地改变网格身份）按 `τ - τ_start` 平移后附上新段 BPM。

`dataset._window_grid`、`dataset._window_subchart`（`bpm_eff=` 参数改成传整个列表）、`SongWindows.window_grid` 全部改用它。
**τ 是权威坐标**：窗口内 τ 与全局 τ 只差一个**加法**偏移 `τ_start`；任何「τ ↔ 秒」换算都必须用同一套 BPMList 完成。

### R2　事件时间在 IR 边界落到格式格点，口径 = **格起点**

`field.grid.quantize_tau(τ) = tau_bin_index(τ) · Δτ`（`tau_bin_index = floor(τ/Δτ)`，**与训练装箱同一套口径**），
`snap_seconds_to_grid(秒) = tau_to_seconds(quantize_tau(seconds_to_tau(秒)))`；
`decoder.pipeline.chart_from_events` 对每枚 note 的起点、以及 Hold 的终点各吸附一次（Hold 时长保持 ≥ 0）。

为什么取**格起点**而不是四舍五入到最近格点：格内的连续时间是格式**表示不了**的假精度；格起点与训练标签的格号
逐位一致；而且「不同格 ⇒ 不同点」——四舍五入会把相邻两格的格中心并到同一个偶数格边界（见 §1.1）。
吸附之后 `io/formats/rpejson/writer.beat_from_tau` 的取整退化为恒等（它不再是唯一的精度损失点）。

### R3　护栏：校验面对的必须是**将被写出的**那张谱面

- `generate_chart` 里 `restore_full_lines`（装饰线回插）与 R2 的吸附都发生在 `postprocess_chart` **之前**；
- 吸附把「写出来会塌缩成重复」的事件变成**真的重复** ⇒ `fix_chart` 按 `duplicate_event` 留痕删除，
  产物因此同时满足「IR 合法」与「读回来合法」（红线 6）；
- 装饰线口径（生成侧线轴必须与训练一致 + 导出时按原索引插回）是同一批改动的一部分。

---

## 3. 影响面清单（逐处，含「不受影响」的证明）

| 位置 | 改动 | 对训练样本 | 对 353 GB 窗口缓存 | 对产物 |
|---|---|---|---|---|
| `field/grid.py::local_bpm_points` | 新增（唯一实现） | 纯窗口结果**逐位不变** ⇒ 无影响 | 无影响（缓存只装训练计划的纯窗口） | 跨速窗口换算变精确 |
| `field/grid.py::quantize_tau` | 取整 → 格起点（floor） | 无（训练不使用它） | 无 | note 时间落到格式格点 |
| `data/dataset.py::_window_grid` | 单段 → 精确限制 | 纯窗口逐位相同（有测试钉住） | **不需要重建**（关键理由） | — |
| `data/dataset.py::_window_subchart` | `bpm_eff` → 整个列表 | 同上 | 同上 | — |
| `data/dataset.py::SongWindows` | 经 `_window_grid` 自动生效 | — | — | 跨速窗口的落点修正 |
| `data/window_cache.py` | 只加不变量注释（单段列表 = 精确限制的前提） | — | 无 | — |
| `decoder/pipeline.py::chart_from_events` | 吸附到格点（新增 `snap_notes_to_format_grid`） | 无（训练目标不经此路） | 无 | 与写出的谱面一致 |
| `decoder/events.py` | 口径不变（窗口网格本身已精确） | — | — | 时刻修正 |
| `infra/e2e.py` | 去表演线轴 + 装饰线回插（前一批）＋ 吸附在校验之前 | — | — | 导出可用 |

**为什么缓存不用重建**：`local_bpm_points` 对 BPM 纯窗口返回的列表与旧实现**逐位相同**（首段同为
`60 / J(τ_start)`、窗内无跳变点 ⇒ 不追加），而缓存里只可能有训练计划产出的窗口（`_window_is_safe` 是前置条件）。
这条不变性由 `tests/unit/field/test_local_bpm_points.py` 的第一项测试钉住。

---

## 4. 备选方案（及放弃理由）

1. **只做 R2（不修 R1）**：缺陷 A 会消失，但 2.44% 的窗口仍然错位到整小节，而且模型在这些分布外窗口上的输出本就不该采信。
2. **让生成侧窗口也「跳/移」以保持 BPM 纯**（照搬训练规划）：整首歌生成**不允许留空洞**，跳窗会在产物里留下没有音符的整段。
3. **吸附用四舍五入而不是格起点**：银行家舍入让 `decode_peaks` 的两格并成一个点（实测），静默丢事件。
4. **把 writer 改成对非格点 IR 直接报错**：波及一切非解码来源的 IR（smoke、测试、手写谱、读回来的谱面），
   而真正的问题是「校验的不是写出的那张」；writer 的取整保留为格式的最后一道，吸附后它是恒等。
5. **重建窗口缓存**：不必要（见 §3 末），代价却是 11.4 h 的 CPU 与训练停摆。
6. **把窗口网格身份（`grid_key`）改成整个 BPM 列表**：训练计划里不存在非纯窗口 ⇒ 现身份仍然充分，
   改成列表只会让热点路径每样本多算一次 `J`；已在 `grid_key` 的 docstring 里写明「为什么仍然充分」与前提。

---

## 5. 后果与遗留

- **训练侧无变化**：窗口缓存、既有样本、门禁、val 全部不受影响（§3 的逐位不变性）。
- **生成侧**：跨速窗口的 note 落点被修正；同一格内的多枚 thinning 事件会在 `fix_chart` 里被删除并如实留痕
  —— 这是格式分辨率（1/48 拍）的**固有**损失，不是缺陷。
- **仍未做（明确登记）**：`SongWindows` 的窗口规划不保证 BPM 纯（有意如此，因为生成不能留空洞），
  因此模型在跨速窗口上仍是**分布外**；若将来要让这些窗口进训练，需要另开 RFC 讨论「窗口规划是否放宽到跨速」。
- 关联：[RFC-0031](RFC-0031-tau-axis-endpoint.md)（τ 轴终点口径）、[RFC-0034](RFC-0034-data-supply-throughput.md)（取批计划层）、
  [RFC-0039](RFC-0039-training-baseline-val-and-e2e-artifacts.md)（e2e 人工审阅件）、plan 07 §9-85。
