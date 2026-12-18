# 配置、CLI 入口、脚本与质量护栏

> 覆盖路径：`beatmorph/cli/`、`beatmorph-liner/src/beatmorph_liner/cli.py`、`configs/`、`scripts/`、`beatmorph-liner/scripts/`、`beatmorph/infra/{env_doctor,derive,sanity,gates}.py`

---

## 1. CLI 入口总览

### 1.1 主仓 `beatmorph` CLI

| 命令 | 实现模块 | 用途 |
|---|---|---|
| `uv run beatmorph-train --config-name <name> [overrides] [--gates \| --gates-only] [--resume latest\|<dir>]` | [`beatmorph/cli/train.py`](../../beatmorph/cli/train.py) | 环境自检 → G1/G3/G4 门禁 → 训练 / 断点续训 / 验证 / E2E 产物生成（退出码：`0` 正常、`2` 参数错、`3` 配置错、`4` 环境失败、`5` 门禁阻断、`6` 缺可选依赖、`7` 训练异常） |
| `uv run beatmorph-export-phira --from-e2e-artifact <dir> --out <path.pez>` | [`beatmorph/cli/export_phira.py`](../../beatmorph/cli/export_phira.py) | 从 E2E 产物目录或显式 `--chart/--music/--name/--composer` 打包经合法性门禁校验的 Phira `.pez` |
| `uv run python -m beatmorph.cli.build_windows --config-name <name> --split <train\|val> --jobs <N>` | [`beatmorph/cli/build_windows.py`](../../beatmorph/cli/build_windows.py) | 离线构建便携 `v3` 窗口预切缓存（支持 `--audio-encoding uint8_chan`、`--limit`） |

### 1.2 判定线与表演子包 `beatmorph-liner` CLI

统一通过 `python -m beatmorph_liner.cli <subcommand>` 调用（需确保 `beatmorph-liner/src` 在 `PYTHONPATH` 或已可编辑安装）：

| 子命令 | 用途 | 关键参数 |
|---|---|---|
| `route-b-direct` | Route B v3 多模态 Omni / 离线 MERT+RAG 导演规划，输出 `ChoreographyDirectorPlan` JSON | `--feature`、`--audio`、`--out-plan`、`--prompt`、`--rag-dir`、`--provider {offline,openai_compat,gemini_native,local_gguf}`、`--no-extended` |
| `route-b-edit` | 双语自然语言 Patch 局部编辑（报告 diff 与 `requires_stage1_redecode`） | `--plan`、`--instruction`、`--out-plan`、`--provider` |
| `agent-init` | 从既有 RPEJSON 谱面初始化监禁 FSM Agent 工作区 | `--chart`、`--work-dir`、`--feature`、`--director-plan`、`--rag-dir`、`--audio` |
| `agent-edit` | 启动多模态 FSM 视觉编排 Agent 闭环编辑并渲染审查预览 | `--work-dir`、`--instruction`、`--provider {deepseek,openai_compat,gemini_native,local_gguf}`、`--model`、`--cover-image`、`--max-steps`、`--no-vision`、`--no-extended` |
| `generate` | 零先验 `.pez` 生成入口（基础工作线模板 + Stage 1 推理导出） | `--checkpoint`、`--feature`、`--audio`、`--difficulty`、`--out-dir` |
| `decompile` | 将 RPEJSON 工作线曲线反编译为文本表示 | `--chart`、`--out-dsl` |

---

## 2. 配置文件与环境变量

### 2.1 配置文件（`configs/`）

所有训练配置均采用 OmegaConf 严格结构化 Schema（[`beatmorph/infra/config/schema.py`](../../beatmorph/infra/config/schema.py)），缺字段、多余字段、类型错误或缺少 `data.provenance` 均在启动期 1 秒内 fail-closed 报错，且配置内禁止写入任何派生物理常量。

| 配置文件 | 用途 |
|---|---|
| [`configs/phigros_masked_5800_rfc0057_v3_amd.yaml`](../../configs/phigros_masked_5800_rfc0057_v3_amd.yaml) | **当前默认生产配置（`C6-v3`）**：5.8K-v2 双卷 v3 缓存、`6L-256d (18.47M)`、$\mathbb{Z}_2$ 镜像、盲态校准、非对称 L2-SP、四路一致性训练、EMA 与双优快照 |
| [`configs/phigros_masked.yaml`](../../configs/phigros_masked.yaml) | 本地单卡（如 8 GB CUDA）训练模板 |
| [`configs/smoke.yaml`](../../configs/smoke.yaml) | 纯 CPU 合成数据门禁与冒烟配置（无权重、无网络、无 GPU） |
| [`configs/model/mert.yaml`](../../configs/model/mert.yaml) | Stage 0 MERT-v1-330M 参数配置（`frame_rate: null`，声明为派生量） |
| `configs/phigros_masked_*_amd.yaml`（其余变体） | 3K / 5.8K-v2 各阶段云端 ROCm W7900D 标定配置 |

### 2.2 常用环境变量（见 [`.env.example`](../../.env.example)）

| 变量 | 用途 |
|---|---|
| `BEATMORPH_DATA_DIR` / `BEATMORPH_RAW_DIR` | 预处理数据、特征缓存与原始谱面包根目录 |
| `BEATMORPH_RUNS_DIR` / `BEATMORPH_MODELS_DIR` / `BEATMORPH_CACHE_DIR` | 训练产物、预训练权重与通用缓存根目录 |
| `HF_HOME` / `MODELSCOPE_CACHE` | MERT 权重拉取缓存 |
| `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` / `OMP_NUM_THREADS` | GPU 设备选择与多 worker CPU 线程约束 |
| `BEATMORPH_OMNI_API_KEY` / `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` | `beatmorph-liner` 在线 Omni 导演与 FSM 视觉 Agent 鉴权 |

---

## 3. 运维与实验脚本地图

### 3.1 主仓脚本（`scripts/`）

| 类别 | 脚本 | 职责 |
|---|---|---|
| **获取与特征** | `fetch_phira.py`、`extract_features.py`、`verify_mert_frame_rate.py` | Phira API 枚举与 Range 选择性拉取、MERT-v1-330M 离线特征提取、三链帧率自检 |
| **清洗与精选** | `clean_dataset.py`、`curate_phira_3k.py`、`curate_phira_5800_v2.py` | 5 层 `prpr` 运行时清洗与对齐质检、3K-v1 / 5.8K-v2 防泄漏精选清单构建 |
| **双卷缓存与同步** | `build_v3_binary_patch.py`、`apply_v3_binary_patch.py`、`build_ext2800_cache.py`、`upload_window_cache_ms.py`、`upload_v4_incremental_ms.py` | Volume-0 二进制升级补丁、Volume-1 增补 2.8K 缓存构建、ModelScope 增量上传 |
| **健康巡检与卫生** | `training_health.py`、`scripts/_check_text.py` | 长跑训练遥测/漏存/供给瓶颈巡检、提交前 LF/行尾空白文本卫生检查 |

### 3.2 `beatmorph-liner` 脚本（`beatmorph-liner/scripts/`）

| 类别 | 脚本 | 职责 |
|---|---|---|
| **微调与评测** | `smoke_lfm3_finetune.py`、`train_lfm3_beatmorph.py`、`eval_lfm3_before_after.py`、`eval_deepseek_flash_vs_lfm3.py` | 本地 8 GB `Q8_0` LoRA/RLVR 四门禁冒烟、两阶段训练、三臂留出评测与 DeepSeek 对比 |
| **基准与展示** | `evaluate_liner_benchmark.py`、`run_deepseek_artistic_showcase.py`、`inspect_corpus_symmetry.py`、`benchmark_decompiler.py` | `LinerEval v3.3` 多臂基准、整曲艺术编排展示与语料分析工具 |

---

## 4. 工程质量护栏与运行产物契约

### 4.1 健全性门禁与静态防线

- **环境自检（`env_doctor.py`）**：启动前运行 E1–E5（`.venv` 归属、`pyvenv.cfg` 基解释器存在性、`uv.lock` 一致性、关键依赖三态探针、契约常量恒等式）。
- **物理常量静态防线（`derive.py` + `test_derived_constants.py`）**：AST 扫描 `beatmorph/` 与 `configs/`，拦截未经契约派生的硬编码物理字面量。
- **G1 / G3 / G4 三道健全性门禁（`sanity.py` / `gates.py`）**：任何超出冒烟上限的训练在启动前 fail-closed 执行（固定 `fp32`、有界 `gate_samples=200` 切片）：
  - **G1 单 batch 过拟合**：验证通路与梯度正常；
  - **G3 常数基线**：验证模型显著优于闭式最优常数场；
  - **G4 帧率契约**：验证音频帧数与派生帧率一致。
- **单次运行六件套（`artifacts.py`）**：每个运行目录固定产出 `config.yaml`、`gates.txt`、`data_provenance.json`、`checkpoints/`、`logs/`（含 `loss_history.jsonl`、`val_composition.json` 与 TensorBoard 事件）与 `metrics.json`。

### 4.2 日常本地自检命令

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy beatmorph
uv run pytest -m "not slow and not gpu and not e2e" -p no:cacheprovider
uv run python scripts/_check_text.py
```

`beatmorph-liner` 独立单测（纯 CPU，81 项）：

```bash
uv run ruff check --no-cache beatmorph-liner
uv run ruff format --check --no-cache beatmorph-liner
PYTHONPATH=".;beatmorph-liner/src" uv run pytest -p no:cacheprovider -o addopts="" --import-mode=importlib beatmorph-liner/tests
```
