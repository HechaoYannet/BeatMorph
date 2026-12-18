# 评测体系与原生实时预览

> 覆盖模块：`beatmorph/eval/`、`beatmorph-liner/src/beatmorph_liner/{st_jefield,eval}.py`、`beatmorph-liner/src/beatmorph_liner/assets/eval_v3_reference.json`、`plugins/phira-preview/`

---

## 1. 音符生成评测体系（`beatmorph/eval/`）

### 1.1 训练期在线验证与判读红线（`val_metrics.py`）

训练循环在 512 窗密度分层固定验证集（4 非空密度层 + 空窗层，固定遮盖与零线置换）上计算统一测度读数（全部指标均按有效线数加权归约）：

| 指标 | 定义 | 作用 |
|---|---|---|
| **`val/ratio`** | `val_nll / val_nll_masked_constant`（同遮盖测度闭式常数场比值） | 综合验证主判据（`best.pt` 选模依据；须 `< 1.0`） |
| **`val/blind_ratio`** | `val_nll_full_event / val_nll_full_constant`（100% 全盲前向） | 盲态从零生成核心判据（`best_blind.pt` 选模依据，零额外 GPU 前向） |
| **`val/nll_shuffled_delta`** | 遮盖内**线内置换**标签 NLL 减真实 NLL | 防零信息红线（须 `> 0`） |
| **`cond/{audio_zero,audio_perm,track_zero}_delta`** | 音频置零 / 音频时间轴置换 / 事件轨置零的同批 NLL 差分 | 量化音频对齐与舞台轨道的边际条件价值 |
| **`val/nll_oracle_style_delta`** | 真实风格条件与无风格条件 NLL 差分 | 验证键型风格条件的可控性与有效性 |
| **`val/pred_over_true`** | `val_integral / val_events` | 全局事件数量校准度（接近 `1.0` 为佳） |

### 1.2 离线原始秒域谱面评测（`protocol.py` / `matching.py` / `metrics.py` / `breakdown.py` / `calibration.py` / `corruption.py` / `stats.py` / `report.py` / `pipeline.py`）

离线评测一律在**原始时间域（秒）**进行，禁止在帧索引域打分：

- **双容差 1-to-1 贪心匹配（`matching.py`）**：$O(n\log n)$ 一对一匹配（未匹配生成事件留在分母），同时报告 **`±20 ms`** 与 **`±50 ms`** 两个容差档位，以及 **Timing**（仅时间）与 **Event**（时间 + 键型 + 侧别）双家族 F1。
- **双维度聚合与偏移解耦（`metrics.py`, `protocol.py`）**：同时输出 Macro（按谱平均）与 Micro 汇总、全局固定偏移与每谱最优相位偏移（`±100 ms / 1 ms` 扫描）双栏对比、背面音符 Precision/Recall、`position_x` MAE（附 `dx/4` 理论量化下界）以及合法性统计。
- **细粒度切片（`breakdown.py`）**：按节拍时值组（`1/4`–`1/32` 含 `1/12`、`1/24` 三连音，独立于 `1/48` 网格）× 难度分层拆解。
- **指标隔离与准入检验（`calibration.py`, `corruption.py`, `stats.py`）**：
  - `primary_criterion` 仅接受事件级质量指标；泊松 NLL 被结构化隔离在 `CalibrationReadout`，音频能量相关性被隔离在 `ExploratoryReadout`。
  - `corruption.py` 以 7 类受控剂量损坏实验校验指标单调性，配纯 NumPy Spearman 相关与按曲目聚类的百分位 Bootstrap 置信区间。

---

## 2. 判定线与舞台表演双盲评测（`LinerEval v3.3`）

位于 [`beatmorph-liner/src/beatmorph_liner/st_jefield.py`](../../beatmorph-liner/src/beatmorph_liner/st_jefield.py) 与 [`eval.py`](../../beatmorph-liner/src/beatmorph_liner/eval.py)，纯 NumPy/SciPy 零 `sklearn` 依赖，对编排与微调模块实行严格双盲防火墙隔离。

### 2.1 编译器无关时空物理场（`ST-JEField`）

所有被测谱面先统一渲染为 **20 Hz 世界空间物理场**（对不同编辑器/编译器的关键帧烘焙粒度免疫）：

- 计算每条可见判定线在世界空间中的有限线段几何（结合 `scaleX` 与 Liang-Barsky 屏幕视口裁剪）、法向速度/角速度/加速度、主工作线与多线落键区射线穿越（ray-crossing）以及音符落点处的局部可读性。
- 检测 `prpr` 运行时关键边界（如 `RPEVersion == 0` 的 0 拍首帧缺失漏洞与多线初见杀）。

### 2.2 门控 × 四支柱 × 扩展工艺加分

最终综合评分由以下组件构成：

1. **零加分乘法可行性门控（`feasibility_gate ∈ [0.02, 1.0]`）**：覆盖格式合法性、首帧完整性、多线初见可读性与零射线穿越门禁；违规呈乘法重罚，合规不额外加分。
2. **四个正交核心支柱**：
   - **`s_sync`**：判定线运动冲量/转场与音频 75 Hz MERT 新颖度通量及节拍强拍的听觉同步度；
   - **`s_kinematics`**：线体平动/旋转速度与加速度的视觉舒适度与防抖动稳定性；
   - **`s_stage`**：舞台构图均衡性、主副线层级区分、视口覆盖与跨乐段装饰多样性（`decor_section_variety`）；
   - **`s_manifold`**：基于 463 首谱师隔离真实 Phira 高分谱标定的 **4-Center Diag-PPCA-GMM** 真实流形似然得分（参考参数固化于 [`assets/eval_v3_reference.json`](../../beatmorph-liner/src/beatmorph_liner/assets/eval_v3_reference.json)）。
3. **短板瓶颈与非惩罚性扩展加分**：四支柱经乘法短板项耦合后，对符合余光带/时长/呼应对称铁律的扩展轨给予 **`extended_craft_bonus ∈ [0.0, +3.0]`** 轻量工艺加分；纯经典谱得 `0.0` 加分且零扣分。

---

## 3. 原生 Phira 实时预览插件（`plugins/phira-preview/`）

[`plugins/phira-preview/`](../../plugins/phira-preview/)（`@local/phira-preview` v0.3.0，GPL-3.0-only）是面向 DeepSeek Harness（DSH）的本地谱面调试插件，直接以 Phira 的真实原生 Rust 渲染引擎 **`prpr`** 进行帧级渲染与交互排查，避免前端 Canvas 近似渲染偏差。

### 3.1 架构与安全隔离

```mermaid
flowchart LR
    UI["DSH 浏览器前端<br/>client.js (React 零外链)<br/>播放控制 / 拾取高亮 / 源码面板 / 截图"] <-->|"POST /__phira-preview/api"| Host["DSH 宿主插件<br/>index.js + lib/pez.js<br/>目录扫描 / 安全解压 / 进程托管"]
    Host -->|"非侵入暂存 .runtime/&lt;id&gt;/"| Engine["原生 Rust 渲染引擎<br/>phira-preview-engine (vendored prpr)<br/>127.0.0.1 随机端口 + 会话 Token"]
    Engine -->|"960x540 JPEG 热路径 (~7.5ms/帧)<br/>/frame /pick /layout /meta"| Host
```

- **真实 `prpr` 最小补丁引擎（`engine/`）**：基于 `prpr` 源码施加 248 行最小补丁（`patches/prpr-preview.patch`），新增 `GameScene::preview_mode`（隐藏结算 HUD 与干扰粒子）、`Note::source_index` 与线程局部 `PICK_BOXES` 命中框记录；内置独立 GPU 优选导出（`NvOptimusEnablement` / `AmdPowerXpressRequestHighPerformance`）与底向上 RGBA→顶向下 RGB 融合 JPEG 编码热路径。
- **零侵入只读暂存与回环鉴权（`index.js`, `lib/pez.js`）**：
  - `lib/pez.js` 为零依赖安全 ZIP 读取器（校验 CRC32，拒绝 ZIP64、加密包、路径穿越与超限包）；
  - 预览任意 `chart.json` 或 `.pez` 时仅在临时 `.runtime/<id>/` 暂存并自动补齐缺失贴图/静音音频，会话结束自动清理，绝不改动原谱文件；
  - 渲染引擎只绑定 `127.0.0.1` 临时端口并强制校验每次会话随机生成的 `token`。

### 3.2 谱面目录发现与交互调试能力

- **自动索引与手工路径打开**：左侧目录自动扫描精筛集（`data/processed/charts_clean_*.jsonl`）、训练生成产物（`runs/**/chart.json`）与 `.pez` 谱面包（`runs/**/*.pez`、`tests/e2e-val/outputs/**/*.pez`、`data/processed/charts/**/*.pez`）；也支持在路径框内直接打开工作区任意相对路径（包括 `beatmorph-liner` 导出的谱面）。
- **交互排查**：支持播放/暂停（`Space`）、`±0.1 s` 步进（`←`/`→`）、`0.25×–2×` 倍速、音频时钟同步（`audio.currentTime ≈ res.time + total_offset`）、画布点击拾取音符/判定线并展示原始 JSON 路径与字段片段，以及带选区标注的 PNG 截图复制与下载。
