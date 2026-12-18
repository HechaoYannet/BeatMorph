# 训练、数据构建与导出操作手册

> 本手册给出 BeatMorph 当前生产管线的可复现操作步骤：环境自检 → 数据拉取/特征提取/5 层清洗与 `5.8K-v2` 精选 → 便携 `v3` 双卷窗口缓存 → `G1/G3/G4` 门禁 → 本地 CUDA / 云端 ROCm 训练与续训 → 端到端 `.pez` 导出与 `beatmorph-liner` 联动。
>
> 系统架构原理见 [`docs/architecture/`](architecture/README.md)；TensorBoard 读图见 [`docs/references/tensorboard-scalars.md`](references/tensorboard-scalars.md)。

---

## 0. 合规与硬件安全纪律（开跑前必读）

1. **数据与权重合规红线（[CLAUDE.md](../CLAUDE.md) 红线 5）**：谱面、音频、特征、窗口缓存与模型权重只允许本地或受控外部存储落盘，**严禁入库**，且**不公开发布模型权重**。
2. **门禁先于扩规模（红线 7）**：任何超出冒烟上限的训练必须先过 **G1 / G3 / G4** 三道门禁（`beatmorph-train --gates`），在线验证盯紧红线 `val/ratio < 1`、`val/nll_shuffled_delta > 0` 与盲态指标 `val/blind_ratio`。
3. **GPU 硬件安全三条禁令**（防驱动级 TDR / 宿主机重启）：
   - 严禁强制覆盖 PyTorch SDPA 注意力后端；
   - 严禁运行无界大批量 GPU 扫批脚本；
   - 同一张显卡同一时刻只运行一个 GPU 作业，并以驱动侧 `nvidia-smi` / `rocm-smi` 监控实际显存占用（勿仅看 `torch.cuda.max_memory_allocated()`）。

---

## 1. 环境准备与三项前置自检

```bash
git clone https://github.com/HechaoYannet/BeatMorph.git BeatMorph && cd BeatMorph
uv sync --group dev --extra audio --extra train --extra data --extra viz
```

验证环境与契约防线（全部纯 CPU、离线可跑）：

```bash
# 1. 环境自检 E1–E5（0 = 全 PASS）
uv run python -m beatmorph.infra.env_doctor

# 2. MERT 派生帧率三链复核（应输出 5s -> 374 帧 = 75Hz）
uv run python scripts/verify_mert_frame_rate.py

# 3. 合成数据门禁冒烟（数秒内跑通 G1/G3/G4 并在 runs/ 落盘六件套）
uv run beatmorph-train --config-name smoke --gates-only
```

---

## 2. 数据准备：`BeatMorph-Phira-5.8K-v2` 与双卷 `v3` 窗口缓存

### 2.1 拉取原始谱面与离线提取 MERT 特征

```bash
# 拉取 Phira 谱面包（落盘 data/raw/，不入库；支持断点续传与 Range 预筛）
uv run python scripts/fetch_phira.py --out-dir data/raw/phira

# 离线提取冻结 MERT-v1-330M 第 12 层 75Hz 特征（ModelScope 优先，HF 回退）
uv run python scripts/extract_features.py \
  --pairs data/processed/pairs.json \
  --out-dir data/processed/features \
  --device cuda
```

### 2.2 五层 `prpr` 运行时清洗与精选清单构建

```bash
# 五层清洗（L1 音频对齐 QC + Tier A/B 物理清洗 + 透明叠线宿主重绑 + CLEANING_VERSION=3 右删失域）
uv run python scripts/clean_dataset.py --help

# 构建冻结 3K-v1 与防泄漏增量 5.8K-v2 清单（5,400 Train / 200 Val / 200 Test）
uv run python scripts/curate_phira_3k.py --help
uv run python scripts/curate_phira_5800_v2.py --help
```

### 2.3 便携 `v3` 窗口缓存构建与双卷挂载

训练热路径只读 `mmap` 便携 `v3` 窗口缓存（`uint8_chan` 音频量化 + CSR 计数 + 位压缩 `valid_domain.npy`）：

```bash
# 构建单卷便携 v3 缓存
uv run python -m beatmorph.cli.build_windows \
  --config-name phigros_masked \
  --split train \
  --audio-encoding uint8_chan \
  --jobs 12

# 增量双卷（Volume 0 二进制补丁升级 CLEANING_VERSION=3 + Volume 1 增补 2,800 谱）
uv run python scripts/apply_v3_binary_patch.py --help
uv run python scripts/build_ext2800_cache.py --help
```

双卷缓存目录通过 `<split>/volumes.json` 由 `CompositeWindowCacheReader` 自动挂载，云端节点设置 `data.window_cache_standalone=true` 后无需回读原始谱面与音频文件。

---

## 3. 启动训练、断点续训与生产配置

### 3.1 当前默认生产配置（`C6-v3`，AMD W7900D 48G / ROCm）

生产配置为 [`configs/phigros_masked_5800_rfc0057_v3_amd.yaml`](../configs/phigros_masked_5800_rfc0057_v3_amd.yaml)（`6L-256d / 18.47M`，`5.8K-v2` 双卷，精准 $\mathbb{Z}_2$ 水平镜像 `0.50`，无偏条件测度损失，四路一致性训练 `14%/5%/9%`，非对称 L2-SP + fp32 EMA）：

```bash
# 首跑须带 --gates 跑通 G1/G3/G4 门禁
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run beatmorph-train \
  --config-name phigros_masked_5800_rfc0057_v3_amd \
  --gates \
  --device cuda

# 断点续训（自动校验 config_fingerprint / data_rev / gates_green）
uv run beatmorph-train \
  --config-name phigros_masked_5800_rfc0057_v3_amd \
  --resume latest \
  --device cuda
```

### 3.2 本地单卡训练模板（8 GB CUDA）

本地 8 GB 显卡使用 [`configs/phigros_masked.yaml`](../configs/phigros_masked.yaml)，可按显存与数据目录覆盖参数：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run beatmorph-train \
  --config-name phigros_masked \
  data.window_cache_dir=data/processed/window_cache_v3 \
  --gates \
  --device cuda
```

### 3.3 退出码语义（`beatmorph-train`）

| 退出码 | 含义 |
|---:|---|
| `0` | 正常完成（或平滑响应 `SIGINT/SIGTERM` / `max_wall_hours` 存盘退出） |
| `2` | CLI 参数错误 |
| `3` | 配置 Schema / 校验错误（缺字段、多余字段或 `data.provenance` 为空） |
| `4` | 环境自检 `env_doctor` 失败 |
| `5` | G1/G3/G4 门禁未通过或未运行门禁触发 fail-closed 阻断 |
| `6` | 缺少可选运行时依赖 |
| `7` | 训练循环内部异常 |

---

## 4. 监控、健康巡检与运行产物六件套

每次训练在 `runs/<experiment>/<YYYYMMDD-HHMMSS>/` 下固定落盘六件套：

- `config.yaml`：完整解析后的配置快照；
- `gates.txt`：G1 / G3 / G4 门禁结果（权威依据）；
- `data_provenance.json`：数据集来源、指纹与合规追溯记录；
- `checkpoints/`：最近 `keep_last=3` 个步级断点 + 永久不轮换的 **`best.pt`**（最低 `val/ratio`）与 **`best_blind.pt`**（最低 `val/blind_ratio`，均存 EMA 权重）；
- `logs/`：`loss_history.jsonl`（权威遥测）、`val_composition.json`（512 窗分层验证集指纹）与 TensorBoard 事件；
- `metrics.json`：最终指标摘要。

实时查看曲线与长跑巡检：

```bash
# TensorBoard 读图（详细定义见 docs/references/tensorboard-scalars.md）
uv run tensorboard --logdir runs

# 自动化健康巡检（检查漏存、data_share 瓶颈、非有限步、红线指标）
uv run python scripts/training_health.py --run-dir runs/<experiment>/<timestamp>
```

---

## 5. 端到端导出 `.pez`、表演编排与原生预览

### 5.1 导出可玩 Phira `.pez`

```bash
# 从训练期 E2E 审阅产物目录直接打包（强制红线 6 校验与往返自检）
uv run beatmorph-export-phira \
  --from-e2e-artifact tests/e2e-val/outputs/<run_dir> \
  --out tests/e2e-val/outputs/<run_dir>/chart.pez

# 或显式指定 RPEJSON 与音频
uv run beatmorph-export-phira \
  --chart path/to/chart.json \
  --music path/to/music.mp3 \
  --name "Song Title" --composer "Composer" \
  --out path/to/out.pez
```

### 5.2 结合 `beatmorph-liner` 进行判定线与双轨表演编排

完整用法见 [`beatmorph-liner/README.md`](../beatmorph-liner/README.md) 与 [`docs/architecture/03-liner-choreography.md`](architecture/03-liner-choreography.md)：

```bash
# 1. Route B v3 导演规划（支持 offline / deepseek / openai_compat / gemini_native / local_gguf）
PYTHONPATH=".;beatmorph-liner/src" uv run python -m beatmorph_liner.cli route-b-direct \
  --feature path/to/song_mert.npz \
  --audio path/to/song.wav \
  --out-plan path/to/plan.json \
  --prompt "史诗克制，高潮爆发，副歌后留白加冷青余光呼应"

# 2. 极简 FSM 视觉编排 Agent 精修（纯 CPU，音符 100% 冻结，自动渲染预览审查）
PYTHONPATH=".;beatmorph-liner/src" uv run python -m beatmorph_liner.cli agent-edit \
  --chart path/to/chart.json \
  --director-plan path/to/plan.json \
  --work-dir path/to/choreo_session \
  --instruction "将 45s-65s 替换为 4 线对称 PivotRig 旋转光环" \
  --provider deepseek --model deepseek-flash --max-steps 12
```

### 5.3 原生 `prpr` 实时预览调试

导出后的 `chart.json` 或 `.pez` 可直接通过 [`plugins/phira-preview/`](../plugins/phira-preview/README.md) 在 DSH 中调用 Phira 原生 Rust `prpr` 渲染器进行音画同步回放与点击源码拾取。
