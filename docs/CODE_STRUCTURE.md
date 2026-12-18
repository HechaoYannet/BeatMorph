# 代码结构详解

> **文档版本**：v3.1（2026-12-18，对齐当前仓库实际目录树与 [`docs/architecture/`](architecture/README.md)）
> 系统架构原理见 [`docs/architecture/`](architecture/README.md)，技术决策见 [`docs/decisions/`](decisions/README.md)，模块实施计划见 [`docs/plans/`](plans/README.md)。

---

## 1. 顶层目录布局

```text
BeatMorph/
├── beatmorph/                 # 主 Python 包：音符强度场生成系统（见 §2）
├── beatmorph-liner/           # 独立零侵入子包：判定线路径与谱面表演系统（见 §3）
├── plugins/phira-preview/     # DSH 本地原生 Phira (prpr) 实时预览插件（GPL-3.0-only，见 §4）
├── configs/                   # OmegaConf 严格结构化训练配置（见 §5）
├── scripts/                   # 数据拉取、特征提取、精选、双卷缓存与运维脚本（见 §6）
├── tests/                     # 单元测试 / 集成测试 / E2E 审阅指针 / 微型夹具（见 §7）
├── docs/                      # 文档库
│   ├── architecture/          # ★ 当前系统架构纯描述性文档簇（首推入口）
│   ├── BasePlan.md            # 技术奠基（范式权威，v3.1）
│   ├── CODE_STRUCTURE.md      # 本文件
│   ├── TRAINING.md            # 训练与导出操作手册
│   ├── CONTRIBUTING.md        # 贡献者指南
│   ├── glossary.md            # 术语表
│   ├── decisions/             # RFC 决策记录（RFC-0001 – RFC-0057）
│   ├── plans/                 # 各模块实施计划（00 – 08）
│   ├── knowledges/            # Phigros 格式 / 单位几何 / 数据集 / 文献事实库
│   ├── references/            # 标量读图参考（tensorboard-scalars.md）等
│   └── POSTMORTEM-* / RESEARCH-* / TRAINING_LOG_*  # 历史复盘与阶段研究记录
├── data/                      # 本地数据（git 忽略，仅 fixtures/examples/README.md 入库）
├── models/                    # 预训练权重缓存（git 忽略，仅 README.md/.gitkeep 入库）
├── pyproject.toml             # 项目元数据、依赖、ruff / mypy / pytest 配置
├── Makefile                   # 类 Unix 快捷命令（Windows 推荐直接运行 uv run ...）
├── CLAUDE.md                  # AI 协作宪法与七条红线
├── AGENTS.md                  # 子 agent 分工与交接约定
└── LICENSE                    # Apache-2.0（主仓）
```

### 1.1 工具链关键护栏

- **锚定排除路径**：`pyproject.toml` 中的 `[tool.ruff].extend-exclude`（`"/data"` 等）与 `[tool.mypy].exclude`（`"^(data|models|runs|outputs)/"`）均锚定仓库根，防止误跳过 `beatmorph/data/`。
- **物理常量防线**：`beatmorph/infra/derive.py` 与 `tests/unit/core/test_derived_constants.py` 通过 AST 静态扫描拦截 `beatmorph/` 与 `configs/` 中硬编码的物理常量字面量。

---

## 2. 主包结构（`beatmorph/`）

```text
beatmorph/
├── core/
│   ├── logging.py                    # 统一日志封装（禁止生产路径裸 print）
│   └── contracts/                    # ★ 唯一跨模块通信面（不依赖 PyTorch）
│       ├── phigros.py                # 舞台/网格/贴图根常量与派生式、Beat/JudgeLine/PhigrosNote/PhigrosChart
│       ├── field.py                  # ChartFieldSpec / FieldTarget / FieldPrediction / x_bin_index
│       ├── legality.py               # ViolationKind / EditKind（无 x 钳位）/ LegalityReport
│       └── tensors.py                # MERT 采样率、步长乘积、派生 75Hz 帧率与特征维度
├── audio/encoder/
│   └── mert.py                       # Stage 0：冻结 MERT-v1-330M (L12) + 可选 LoRA/MLP + 5s/1s 滑窗
├── data/
│   ├── parsers/                      # sniff.py（按内容嗅探）+ rpejson.py（RPEJSON -> PhigrosChart）
│   ├── phira/                        # client.py（Phira API/Range 拉取）+ package.py（.pez 读取）+ export.py（.pez 打包）
│   ├── pipeline/embed.py             # MERT 离线特征缓存读写与 FeatureCacheMeta
│   ├── audio_align_qc.py             # L1 75Hz Onset 互相关对齐质检
│   ├── qc.py                         # 谱面结构与音乐统计质检
│   ├── cleaning.py                   # 五层 prpr 运行时清洗、透明叠线宿主重绑、CLEANING_VERSION=3 右删失域
│   ├── tracks.py                     # 向量化世界系 5 维判定线轨迹采样（沿 father 链合成刚体变换）
│   ├── window_cache.py               # 便携 v3 mmap 窗口缓存（uint8_chan 音频）与双卷 CompositeWindowCacheReader
│   ├── window_build.py               # 离线窗口缓存并行构建器
│   ├── plan.py                       # 纯函数分层发牌（plan_epoch + window_shuffle 抖动）
│   └── dataset.py                    # ChartPairDataset（Epoch 重遮盖、线槽置换、稀疏混批）与 SongWindows
├── field/
│   ├── grid.py                       # ★ 唯一秒 <-> 1/48 拍 τ 换算、Jacobian、local_bpm_points、格式吸附
│   ├── target.py                     # (K, T, X, S, C) 桶装箱目标构建
│   ├── integrate.py                  # 双路径泊松积分与数值稳定 log_softplus_lambda
│   ├── loss.py                       # 泊松 NLL 与 G3 闭式常数基线
│   ├── collision.py                  # 共格碰撞分析
│   └── viz.py                        # 强度场诊断可视化
├── generation/
│   ├── batch.py                      # FieldBatch / SparseFieldTargets / FieldOutput 契约与断言
│   ├── model.py                      # MaskedFieldModel（6L-256d / 18.47M，Audio-ALiBi / 轴向跨线 / 舞台路由 / 结构化头）
│   ├── kernels.py                    # ROCm/Triton 融合核（RMSNorm / QK-RoPE / 带状 SDPA / 变长 Audio-ALiBi）
│   ├── masks.py                      # 混合遮盖（结构化 + MCAR + Hold 配对闭合）
│   ├── losses.py                     # 条件测度无偏泊松 NLL（loss_reduction="measure"）
│   ├── rollout_train.py              # RFC-0057 一致性训练路由（2 步展开 / DF 噪声前缀 / 噪声可见）与精确 Z2 镜像
│   ├── sampling.py                   # SamplingConfig.phigros_stage（8 步余弦分层揭示 + holdsafe_counts + CFG）
│   └── heatmap_arm.py                # 消融对照臂（非默认生产路径）
├── decoder/
│   ├── fieldops.py                   # 纯 NumPy 强度场适配器
│   ├── thinning.py                   # ThinningConfig.phigros_physical（亚泊松 + 硬核 NMS + Chord Copula + 耦合 Hold）
│   ├── peaks.py                      # D1 峰值解码对照臂
│   ├── events.py                     # 事件配对、可游玩子谱切分/复原、判前可视域检查
│   ├── pipeline.py                   # 解码 -> 配对 -> 1/48 拍格式吸附 -> 合法性后处理闭环
│   └── postprocess/legality.py       # 红线 6 校验与留痕修复（绝不钳位 position_x）
├── io/formats/rpejson/
│   └── writer.py                     # 确定性 RPEJSON 写出（强制红线 6 导出门禁）
├── eval/
│   ├── val_metrics.py                # 在线验证汇总（val/ratio, val/blind_ratio, 置换与条件干预对照）
│   ├── protocol.py / matching.py     # 秒域 ±20ms / ±50ms 双容差 1-to-1 贪心匹配与相位偏移扫描
│   ├── metrics.py / breakdown.py     # Timing/Event F1（Macro/Micro）、背面召回、时值×难度拆解
│   ├── calibration.py / stats.py     # NLL 校准隔离、纯 NumPy Spearman 与曲目聚类 Bootstrap
│   ├── corruption.py / report.py / pipeline.py  # 7 类受控损坏准入测试与报告落盘
├── infra/
│   ├── config/{schema,loading}.py    # OmegaConf 严格结构化配置与校验
│   ├── derive.py / env_doctor.py     # 派生常量扫描与 E1–E5 环境自检
│   ├── sanity.py / gates.py          # G1/G3/G4 健全性门禁与 fail-closed 执行器
│   ├── artifacts.py / checkpoint.py  # 六件套落盘、断点指纹校验、滚动与双优永久快照
│   ├── feature_cache.py / smoke.py   # 特征缓存校验与合成冒烟批构造
│   ├── train_loop.py                 # 生产训练循环（异步重排供给 / EMA / L2-SP / 一致性路由 / 在线 val）
│   ├── e2e.py                        # 整曲向量化合法域、Viterbi 相位对齐、重叠前缀续写与合法导出
│   └── lightning_module.py           # 可选 Lightning 封装（生产默认使用 torch 后端）
├── cli/
│   ├── train.py                      # beatmorph-train 主入口
│   ├── export_phira.py               # beatmorph-export-phira .pez 打包入口
│   └── build_windows.py              # python -m beatmorph.cli.build_windows 离线缓存构建入口
└── api/                              # Phase 3 服务接口占位
```

---

## 3. 判定线路径与谱面表演子包（`beatmorph-liner/`）

独立子包，对主仓 `beatmorph/` 零侵入，详见 [`beatmorph-liner/README.md`](../beatmorph-liner/README.md) 与 [`docs/architecture/03-liner-choreography.md`](architecture/03-liner-choreography.md)：

- **`src/beatmorph_liner/route_b/`**：`schema.py`、`scene_ir.py`、`decor_engine.py`、`expr_sandbox.py`、`rag_library.py`、`compiler.py`、`model.py`、`targets.py`、`pipeline.py`、`omni_client.py`、`omni_director.py`、`nl_editor.py`。
- **`src/beatmorph_liner/agent/`**：`canvas.py`（`StageCanvas`/`LineHandle`）、`workspace.py`（监禁工作区、45s 隔离编译、无头 PNG 预览）、`tools.py`、`fsm_agent.py`（7 状态多模态 FSM Agent）。
- **`src/beatmorph_liner/finetune/`**：`q8_gguf_loader.py`、`chunked_loss.py`、`chat_format.py`、`dataset_builder.py`、`rewards.py`（双盲防火墙）、`trainer.py`、`gguf_export.py`。
- **评测与共用工具**：`st_jefield.py`、`eval.py`、`assets/eval_v3_reference.json`（`LinerEval v3.3`）、`audio_tokens.py`、`cli.py`。
- **独立技能与脚本/测试**：`skills/phigros-choreography-editor/SKILL.md`、`scripts/`（10 个微调/评测/展示脚本）、`tests/`（15 个文件共 81 项纯 CPU 单测）。

---

## 4. 原生 Phira 实时预览插件（`plugins/phira-preview/`）

独立 DSH 插件（**GPL-3.0-only**），详见 [`plugins/phira-preview/README.md`](../plugins/phira-preview/README.md)：

- `index.js`（宿主 API、目录索引、`.runtime/` 非侵入暂存与引擎生命周期托管）、`lib/pez.js`（零依赖安全 ZIP 读取器）、`client.js`（React 零外链交互前端与点击拾取）。
- `engine/`：基于真实上游 `prpr` Rust 渲染器与 248 行最小补丁构建的无头引擎 `preview-engine`（编译产物落盘 `engine/bin/`，不入库）。

---

## 5. 配置结构（`configs/`）

```text
configs/
├── phigros_masked_5800_rfc0057_v3_amd.yaml  # ★ 当前默认生产配置（C6-v3，5.8K-v2 双卷）
├── phigros_masked.yaml                      # 本地单卡训练模板
├── smoke.yaml                               # 纯 CPU 合成数据门禁/冒烟配置
├── model/mert.yaml                          # Stage 0 MERT 参数（frame_rate: null 派生声明）
└── phigros_masked_*_amd.yaml                # 3K / 5.8K-v2 历代 ROCm 生产/消融配置
```

---

## 6. 运维脚本（`scripts/`）

| 脚本 | 职责 |
|---|---|
| `fetch_phira.py` / `extract_features.py` / `verify_mert_frame_rate.py` | Phira 拉取、MERT 离线提取、三链帧率契约校验 |
| `clean_dataset.py` / `curate_phira_3k.py` / `curate_phira_5800_v2.py` | 5 层清洗与 `3K-v1` / `5.8K-v2` 防泄漏精选 |
| `build_v3_binary_patch.py` / `apply_v3_binary_patch.py` / `build_ext2800_cache.py` | 双卷 `v3` 窗口缓存二进制升级与增量卷构建 |
| `upload_window_cache_ms.py` / `upload_v4_incremental_ms.py` | ModelScope 窗口缓存与增量包直传 |
| `training_health.py` / `_check_text.py` | 长跑训练遥测健康巡检与提交前文本卫生检查 |

---

## 7. 测试结构（`tests/`）

- `tests/unit/{core,audio,data,field,generation,decoder,io,eval,infra,cli,scripts}/`：与 `beatmorph/` 镜像对应的契约与单元测试（不依赖权重或 GPU）。
- `tests/integration/`：多模块串联集成测试（场管线、时间换算边界、解码到 RPEJSON、训练入口等）。
- `tests/fixtures/`：小型入库测试夹具（含伪装 `.json` 的 PEC 嗅探测试样例）。
- `tests/e2e-val/`：E2E 人工审阅指针清单（`meta.json` 入库，音频/特征/生成 `.pez` 仅本地落盘）。
- `beatmorph-liner/tests/`：判定线表演与微调子包独立纯 CPU 单测（81 项）。
