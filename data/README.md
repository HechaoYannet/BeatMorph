# `data/` 目录说明

本目录用于存放本地原始数据与离线预处理产物。依据 [CLAUDE.md](../CLAUDE.md) 红线 5 与 2026-08-05 数据合规裁定：

- **允许入库**：仅限微型合成/裁剪测试夹具（`data/fixtures/`、`data/examples/` 与本文件）。
- **禁止入库（已由 `.gitignore` 全局屏蔽）**：
  - `data/raw/`：Phira 原始谱面包与音频；
  - `data/processed/`：5 层清洗结果、MERT 特征缓存、精筛清单（如 `pairs_5800_v2.json`）与便携 `v3` 双卷窗口缓存。

数据拉取、清洗、特征提取与缓存构建流程见 [`docs/TRAINING.md`](../docs/TRAINING.md) 与 [`docs/architecture/01-contracts-and-data.md`](../docs/architecture/01-contracts-and-data.md)。
