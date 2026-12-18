# BeatMorph-Liner 运动与群对称 DSL 规范（v0.1）

> **阶段存档说明**：本规范描述早期 Step 1 节拍域 DSL 基线（`beatmorph_liner.dsl`）；当前收尾生产架构已升级为 Route B v3 物理秒级双轨 `ChoreoScene IR` 与 `StageCanvas` Python API，详见 [`../README.md`](../README.md) 与 [`../../docs/architecture/03-liner-choreography.md`](../../docs/architecture/03-liner-choreography.md)。

本文档定义 `beatmorph_liner.dsl` 的坐标系、事件层映射规则与群对称宏原语的数学展开语义。

---

## 1. 归一化舞台坐标系与物理派生映射

为了与分辨率无关并便于后续 LLM 生成，DSL 全部使用**无量纲归一化坐标**：

| DSL 字段 | 取值语义 | 编译期真实 RPE 映射（派生自 `beatmorph.core.contracts`） |
| :--- | :--- | :--- |
| `x_norm` | 舞台半宽归一坐标，`[-1, 1]` 对应屏幕左右边界 | `x_norm * RPE_STAGE_HALF_WIDTH` |
| `y_norm` | 舞台半高归一坐标，`[-1, 1]` 对应屏幕上下边界 | `y_norm * RPE_STAGE_HALF_HEIGHT` |
| `rotate_deg` | 判定线旋转角（度，顺时针为正） | `rotate_deg * 1.0` |
| `opacity` | 不透明度 `[0.0, 1.0]` | `opacity * RPE_ALPHA_MAX` |
| `speed` | 音符相对下落倍率 | `speed * 1.0` |
| `start_beat` / `end_beat` | 拍坐标（`>= 0.0`） | 经 `beat_from_tau(...)` 量化到 `1 / SUBDIVISIONS_PER_BEAT` 拍 |

---

## 2. RPE 事件层职责分工

RPE 格式中一条 `JudgeLine` 拥有最多 `5` 个普通事件层（`eventLayers[0..4]`），渲染时**跨层线性求和**。

- **`eventLayers[0]`（Layer 1A 工作线基座）**：承载宏观移动、旋转、透明度切换与流速控制；工作线默认 `is_cover = 1`。
- **`eventLayers[1]`（Layer 1B 音符微振动叠加层）**：只写入零均值冲击回弹（`move_x`、`move_y`）与预警摆振（`rotate`）。
  - **零漂移硬契约**：因为 `EventLayer` 实例化时会自动执行 `fill_gaps()` 并在末尾追加延续至 `RPE_EVENT_TAIL_BEATS` 的常量保持帧，Layer 1B 的**每一个脉冲段末尾关键帧的 `end` 值必须严格等于 `0.0`**，且各脉冲时间区间不得重叠。
  - **禁止写负 `alpha`**：`eventLayers[1]` 不触碰 `alpha` 轨，防止将工作线总 `alpha` 拉低至 `<= 0` 导致 `keep_scorable_notes` 误删音符。
- **Layer 2 表演线（独立 `JudgeLine`）**：每条表演线强制 `is_cover = 0`、`notes` 为空；仅使用 `eventLayers[0]`，在所属宏区间 `[start_beat, end_beat]` 之外 `opacity` 必须严格为 `0.0`。

---

## 3. Layer 1A 工作线原语

### `ScalarSegment`

描述单条标量轨在 `[start_beat, end_beat]` 内的缓动插值片段：
- `start_beat: float >= 0`
- `end_beat: float >= start_beat`
- `start_val: float`, `end_val: float`
- `easing_type: int`（经 `normalize_easing_type` 校验属于 RPE 标准缓动 `1..29`）

### `WorkingLineSpec`

- `slot_id`: 槽位编号（`>= 0`）
- `x_norm`, `y_norm`, `rotate_deg`, `opacity`, `speed`: 各为按时间严格非重叠排列的 `tuple[ScalarSegment, ...]`
- 阶跃（瞬移）由相邻两段在衔接拍处 `prev.end_val != next.start_val` 表达，避免零宽关键帧与 `fill_gaps` 冲突。

---

## 4. Layer 2 群对称宏原语（Group Macros）

### 4.1 `CyclicGroupMacro`（循环群 $C_m$ / 二面体群 $D_m$ 星芒与正多边形）

生成 $m$ 条（当 `mirror_chirality=False`）或 $2m$ 条（当 `mirror_chirality=True`，正反手性 $\chi \in \{+1, -1\}$ 成对展开）判定线：

对于第 $j \in \{0, \dots, m-1\}$ 个群元与手性 $\chi$，在采样拍 $\tau \in [\tau_0, \tau_1]$：
$$\phi_{j,\chi}(\tau) = \theta_{\text{base}} + \frac{360^\circ \cdot j}{m} + \chi \cdot \omega \cdot (\tau - \tau_0)$$
$$x_{j,\chi}(\tau) = c_x + r(\tau)\cos\phi_{j,\chi}(\tau), \qquad y_{j,\chi}(\tau) = c_y + r(\tau)\sin\phi_{j,\chi}(\tau)$$
$$\text{rot}_{j,\chi}(\tau) = \phi_{j,\chi}(\tau) + \chi \cdot \Delta\theta_{\text{tan}}$$

- $\Delta\theta_{\text{tan}} = 90^\circ$：所有线垂直于径向，包络出严格正 $m$ 边形；
- $\Delta\theta_{\text{tan}} = 0^\circ$：所有线沿径向发射，形成旋转星芒阵；
- 半径 $r$ 按 `RPE_STAGE_HALF_HEIGHT` 各向同性映射（与晶格法向间距 `spacing_norm` 同口径），保证在 `3:2` 舞台上呈现严格欧氏圆周/正多边形对称；
- 所有线的世界坐标质心恒等于 $(c_x, c_y)$，任意相邻角度差恒为 $360^\circ/m$。

### 4.2 `LatticeGridMacro`（平行晶格 / 对称菱形网格）

当 `paired_mirror_angle=True` 时同时生成 $+\alpha$ 与 $-\alpha$ 两族共 $2N$ 条平行扫描线（单族为 $N$ 条）。对于族方向 $\sigma \in \{+1, -1\}$（或 $\{+1\}$）与晶格序号 $i \in \{0, \dots, N-1\}$：

$$u_i(\tau) = \left(i - \frac{N - 1}{2}\right) \cdot s + \sigma \cdot v_{\text{drift}} \cdot (\tau - \tau_0)$$
$$x_{i,\sigma}(\tau) = u_i(\tau)\cos(\sigma\alpha + 90^\circ), \qquad y_{i,\sigma}(\tau) = u_i(\tau)\sin(\sigma\alpha + 90^\circ), \qquad \text{rot}_{i,\sigma}(\tau) = \sigma\alpha$$

典型参数 `angle_deg = 30.0, paired_mirror_angle = True` 可零误差生成《赴大荒》开场同款 `±30°` 对称菱形网格。

### 4.3 `PhaseWaveMacro`（等距相位波浪阵）

在水平区间 $[-x_{\text{span}}, +x_{\text{span}}]$ 上等距对称排列 $N$ 条判定线（对中心对称采用对称相位以保持视觉平衡）：

$$x_i = \left(\frac{2i}{N - 1} - 1\right) x_{\text{span}}, \qquad d_i = \left|i - \frac{N - 1}{2}\right|$$
$$y_i(\tau) = y_0 + A_y \sin\!\left(\frac{2\pi(\tau - \tau_0)}{P} + d_i \Delta\psi\right), \qquad \text{rot}_i(\tau) = A_\theta \cos\!\left(\frac{2\pi(\tau - \tau_0)}{P} + d_i \Delta\psi\right)$$

---

## 5. 自动视觉避让（Ducking）

在 `pipeline.assemble_final_chart` 阶段，统计每个 `MusicSection` 内的实际音符密度（NPB = notes per beat）：
- 高密度段（`NPB >= 1.5`）：表演线透明度乘算衰减系数 `0.30`；
- 中密度段（`0.5 <= NPB < 1.5`）：乘算衰减系数 `0.55`；
- 间奏/低密度段（`NPB < 0.5`）：保持 `0.90`～`1.0` 充分展示舞台演出。
