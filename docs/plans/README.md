# 模块实施计划总索引（v3.1）

本目录收录主包 `beatmorph/` 各模块的实施计划（`00` – `08`）。

- **当前已落地的完整系统架构**请直接查阅 **[`docs/architecture/`](../architecture/README.md)**（纯描述性文档簇）。
- **判定线路径与谱面表演子包**（`beatmorph-liner/`）已研究收尾并合入 `main`，其文档见 [`beatmorph-liner/README.md`](../../beatmorph-liner/README.md) 与 [`docs/architecture/03-liner-choreography.md`](../architecture/03-liner-choreography.md)。
- **范式奠基与历次架构演进**见 [`docs/BasePlan.md`](../BasePlan.md) 与 [`docs/decisions/`](../decisions/README.md)（`RFC-0029` – `RFC-0057`）。

---

## 计划清单（00–08，共九份）

| 编号 | 模块 | 对应代码 | 对应架构文档 | 状态（2026-12-18） |
|---|---|---|---|---|
| 00 | [核心契约：判定线 / 音符 / 谱面 / 强度场张量](./00-core-contracts.md) | `beatmorph/core/contracts/` | [01-contracts-and-data](../architecture/01-contracts-and-data.md) | ✅ 已完成（RFC-0044/0050 扩展） |
| 01 | [Stage 0 音频编码器：MERT-v1-330M + Adapter](./01-audio-encoder.md) | `beatmorph/audio/` | [01-contracts-and-data](../architecture/01-contracts-and-data.md) | ✅ 主路径已完成（离线 75Hz 提取生产就绪） |
| 02 | [数据流水线：Phira 获取 + RPEJSON 解析 + 清洗 + 特征与窗口缓存](./02-data-pipeline.md) | `beatmorph/data/` | [01-contracts-and-data](../architecture/01-contracts-and-data.md) | ✅ 已完成（5.8K-v2 + `CLEANING_VERSION=3` + 双卷 v3 缓存） |
| 03 | [强度场模块（判定线局部系多线标记点过程）](./03-field.md) | `beatmorph/field/` | [01-contracts-and-data](../architecture/01-contracts-and-data.md) | ✅ 已完成（含 RFC-0040/0041/0054 扩展） |
| 04 | [生成主干：掩码补全 Encoder-Decoder](./04-generation.md) | `beatmorph/generation/` | [02-note-generation-model](../architecture/02-note-generation-model.md) | ✅ 生产主干已迭代至 RFC-0057 v3（`C6-v3`） |
| 05 | [解码与合法性后处理（强度场 → 离散事件 → RPEJSON）](./05-decoder-postprocess.md) | `beatmorph/decoder/`、`beatmorph/io/formats/rpejson/` | [02-note-generation-model](../architecture/02-note-generation-model.md) | ✅ 已完成（RFC-0050 + RFC-0057 Tier 0 无孤儿闭环） |
| 06 | [评估与实验设计（指标 / 协议 / 校准 / 损坏准入）](./06-eval.md) | `beatmorph/eval/` | [04-evaluation-and-preview](../architecture/04-evaluation-and-preview.md) | 🔵 指标库与在线验证（`val/ratio`, `val/blind_ratio`）已落地；大规模人评待开展 |
| 07 | [训练基础设施（原生 PyTorch / ROCm / G1·G3·G4 门禁 / 续训）](./07-infra-training.md) | `beatmorph/infra/`、`configs/` | [02-note-generation-model](../architecture/02-note-generation-model.md) / [05-operations](../architecture/05-operations-and-interfaces.md) | ✅ 生产训练栈已完成（CUDA + ROCm W7900D 长训闭环） |
| 08 | [CLI / API / 端到端入口](./08-cli-api.md) | `beatmorph/cli/`、`beatmorph/api/` | [05-operations-and-interfaces](../architecture/05-operations-and-interfaces.md) | 🔵 `train` / `export-phira` / `build_windows` 与 `beatmorph-liner` CLI 已落地；统一 `beatmorph-generate` 与 Web API 留待 Phase 3 |

**状态图例**：🟡 草案 → 🟠 评审中 → 🟢 已批准 → 🔵 实施中 → ✅ 已完成

---

## 跨模块硬性约束

1. **门禁先于扩规模**：任何超出冒烟上限的训练必须通过 **G1 / G3 / G4**（[`beatmorph/infra/sanity.py`](../../beatmorph/infra/sanity.py)：单 batch 过拟合 / 常数基线 / 帧率契约断言；原 G2 已随 [RFC-0037](../decisions/RFC-0037-remove-g2-and-per-event-loss.md) 删除，由 held-out `val/nll_shuffled_delta` 承担），生产损失采用条件测度无偏归一化（`loss_reduction="measure"`，[RFC-0043](../decisions/RFC-0043-unbiased-measure-loss-and-continuous-masking.md)）。
2. **物理常量一律派生**：帧率、舞台尺寸、网格桶宽、贴图宽度与拍细分必须写成派生式，并由 `derive.py` 与默认 CI 契约测试守卫，mock/fixture 不得固化物理常量。
3. **唯一时间换算面**：契约层 `PhigrosNote.t` 永远用秒；秒 ↔ `1/48` 拍 $\tau$ 换算与 Jacobian $J(\tau)=60/\mathrm{BPM}(\tau)$ 只在 [`beatmorph/field/grid.py`](../../beatmorph/field/grid.py) 实现。
4. **评估在原始时间域（秒）**：离线指标不得在帧索引域计算，统一换算回秒并双报 `±20ms` / `±50ms` 容差。
5. **100% 合法可导出与红线 3 解耦**：RPEJSON 与 `.pez` 导出受 `check_chart().is_legal` 门禁保护，后处理永不钳位 `position_x`。

---

## 变更与历史说明

- 实质性偏离或新跨模块契约须先在 [`docs/decisions/`](../decisions/README.md) 立案 RFC。
- 各份 `00` – `08` 计划文件保留了 v3.0 奠基阶段的详细契约拆分与早期里程碑；**如与后续采纳的 `RFC-0040` – `RFC-0057` 存在演进差异，以 [`docs/architecture/`](../architecture/README.md) 及对应 RFC 为准**。
- v2.x（osu!mania 4K）旧计划与资产已归档至 `archive/osu-mania` 分支，不在主路径维护。
