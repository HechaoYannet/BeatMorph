# `tests/e2e-val/` —— 端到端审阅产物的输入与目录约定

本目录用于存放训练期周期性 E2E 生成与模型人工试玩审阅所需的输入与本地产物。规则见 [RFC-0039](../../docs/decisions/RFC-0039-training-baseline-val-and-e2e-artifacts.md) §R3 与 [RFC-0057](../../docs/decisions/RFC-0057-train-inference-consistency.md) Tier 0。

## 目录约定

| 路径 | 入库 | 说明 |
|---|---|---|
| `meta.json` | ✅ | **指针清单**（唯一入库文件） |
| `audio/` | ❌ | 原始音频（红线 5：数据不得入库） |
| `feature/` | ❌ | MERT 特征缓存 `.npz` + 元数据 `.json` |
| `outputs/` | ❌ | 本地审阅产物（`<YYYYMMDD-HHMMSS>-step<N>/` 或多曲批量审计 `.pez` 目录） |

## `meta.json` 字段

```json
{
  "audio": "audio/fudahuang.mp3",
  "feature": "feature/fudahuang.npz",
  "feature_meta": "feature/fudahaung.json",
  "chart": null,
  "bpm": 120.0,
  "lines": 16,
  "difficulty": 15.0,
  "steps": 8
}
```

**条件来源解析顺序**（`chart` 缺省时，结果写入产物 `meta.json` 的 `template`）：

1. 按音频内容 **sha1** 在训练清单中找回对应谱面，提取判定线事件轨、BPMList 与定数（条件生成）；
2. 未命中时使用合成模板（`bpm` / `lines`，事件轨全空，记为 `template.source = "synthetic"`）。

## 产物与推理配置

当前端到端生成（[`beatmorph/infra/e2e.py`](../../beatmorph/infra/e2e.py)）默认启用 RFC-0057 Tier 0 无孤儿物理闭环（整曲向量化 `valid_domain_mask`、`SamplingConfig.phigros_stage(steps=8)` 配合 `holdsafe_counts`、`ThinningConfig.phigros_physical(chord_copula=True)`），单次输出包含：

- `chart.json`：RPEJSON，**仅在红线 6 合法性校验违规项为空时写出**；
- `meta.json`：步数、模板来源与 sha1、音频 sha1、网格与 $\tau$ 轴口径、采样/解码参数与合法性报告；
- `notes.txt`：一行摘要；
- 可选 `.pez`：经 `beatmorph-export-phira --from-e2e-artifact <dir>` 导出，可直接导入 Phira 或通过 [`plugins/phira-preview/`](../../plugins/phira-preview/README.md) 实时预览。

**E2E 产物不是门禁**：不产生 PASS/FAIL、不阻塞训练、不参与选模；失败仅记录 `e2e/failed = 1` 并继续训练（`run.e2e_every` 控制周期，0 = 关闭）。
