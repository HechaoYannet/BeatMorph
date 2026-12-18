# 贡献指南

感谢参与 BeatMorph！开始开发前请先阅读 **[当前系统架构文档簇](architecture/README.md)**、[`BasePlan.md`](BasePlan.md) 与 [`../CLAUDE.md`](../CLAUDE.md)。

## 1. 环境搭建

需要 Python 3.11 与 [`uv`](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/HechaoYannet/BeatMorph.git BeatMorph && cd BeatMorph
uv sync --group dev
uv run pre-commit install
uv run pytest -m "not slow and not gpu and not e2e" -p no:cacheprovider
```

> Windows 用户推荐在 PowerShell 中直接使用 `uv run ...`；`Makefile` 供类 Unix 环境使用。

可选依赖组：`--extra audio`（MERT）、`--extra train`（训练/TensorBoard）、`--extra data`（Phira 拉取与清单元数据）、`--extra viz`（强度场可视化）。

## 2. 开发工作流

1. **确认归属与架构**：按 [`../AGENTS.md`](../AGENTS.md) §2 确认模块归属，先读 [`architecture/`](architecture/README.md) 与对应 [`plans/0X-*.md`](plans/README.md)。
2. **新建分支**：`git checkout -b feat/<module>-<topic>`（默认分支 `main`）。
3. **测试先行**：补充纯 CPU 契约与单元测试（参考 `tests/unit/core/test_phigros_contracts.py`、`tests/unit/core/test_derived_constants.py` 或 `beatmorph-liner/tests/`），不得依赖权重或 GPU，且 mock 不得固化物理常量。
4. **本地自检**：
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run mypy beatmorph
   uv run pytest -m "not slow and not gpu and not e2e" -p no:cacheprovider
   uv run python scripts/_check_text.py
   ```
   若修改 `beatmorph-liner/`，同步运行其独立纯 CPU 测试套件：
   ```bash
   uv run ruff check --no-cache beatmorph-liner
   uv run ruff format --check --no-cache beatmorph-liner
   PYTHONPATH=".;beatmorph-liner/src" uv run pytest -p no:cacheprovider -o addopts="" --import-mode=importlib beatmorph-liner/tests
   ```
5. **提交**：遵循 Conventional Commits（pre-commit commitizen 强制）：
   ```text
   feat(generation): 新增音频瞬态旁路正则开关 (RFC-0056)
   fix(decoder): 修复同纤维 Hold 端点截断边界
   docs(architecture): 更新 Route B v3 双轨编排文档
   ```

## 3. 代码与合规规范

- **类型标注**：主仓 `beatmorph/` 公共接口强制通过 `mypy --strict`。
- **日志**：统一使用 `from beatmorph.core.logging import get_logger`，禁止裸 `print` 进生产库路径。
- **契约与派生常量**：跨模块通信只走 `beatmorph.core.contracts`；所有物理常量必须写成派生式，且秒 ↔ $\tau$ 时间换算仅允许在 `beatmorph/field/grid.py` 实现。
- **子包与许可证隔离**：`beatmorph-liner/` 对主仓 `beatmorph/` 保持零侵入只读消费；`plugins/phira-preview/` 为独立 **GPL-3.0-only** 插件，严禁将其代码引入 Apache-2.0 主包。
- **数据与权重不入库**：原始谱面、音频、窗口缓存、训练日志与权重文件严禁提交（见 `.gitignore` 与 `CLAUDE.md` 红线 5）。

## 4. 架构决策与文档同步

- 实质偏离 `BasePlan.md` 或变更跨模块契约 → 先在 [`decisions/`](decisions/README.md) 立案 RFC 并更新总表。
- 完成模块变更 → 同步更新 [`architecture/`](architecture/README.md) 对应章节与相关 [`plans/`](plans/README.md)。
- 跨会话交接 → 按 [`../AGENTS.md`](../AGENTS.md) §6 整节重写 [`../README.md`](../README.md) 的「当前状态与下一步」。

## 5. 当前可参与方向

| 领域 | 代码目录 | 重点内容 |
|---|---|---|
| **音符生成主干与解码** | `beatmorph/{data,field,generation,decoder,eval,infra}/` | 盲态 `val/blind_ratio` 进一步突破、OOD 键型分布对齐、人工盲测与消融评测 |
| **判定线与谱面表演** | `beatmorph-liner/` | 对接最新 `C6-v3` 权重的一键生成 CLI、人类母题 RAG 扩充、多模态编排 Agent 提示词与本地 Q8 微调 |
| **端到端入口与预览** | `beatmorph/cli/`、`beatmorph/api/`、`plugins/phira-preview/` | 统一 `beatmorph-generate` 入口、预览目录自动扫描扩展与 Web/API 封装 |
