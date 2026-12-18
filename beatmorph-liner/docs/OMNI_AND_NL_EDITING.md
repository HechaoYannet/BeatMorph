# Route B v3：全模态 Omni 音频导演与自然语言交互式编辑手册

> 覆盖模块：`route_b/omni_client.py`、`route_b/omni_director.py`、`route_b/nl_editor.py` 与 `cli.py`（`route-b-direct` / `route-b-edit`）。

---

## 1. 架构总览与双轨分离红线

Route B v3 导演与编辑链路严格围绕冻结契约 [`scene_ir.py`](../src/beatmorph_liner/route_b/scene_ir.py) 运行：

1. **经典轨（`VisualChannel.CLASSIC`）独立完备**：仅输出纯 `line.png`（无 `scaleX`/`scaleY`/`color_rgb`）建筑与编队算子（`PIVOT_RIBBON`、`DOMINO_CASCADE`、`PERSPECTIVE_FRAME`、`AFTERIMAGE_TRAIL`、`BLACKOUT_SHUTTER`、`KINETIC_SWEEP`、`HUMAN_RAG_CLIP`，以及 `frontier` 档位可选 `PARAMETRIC_EXPR`）。
2. **扩展轨（`VisualChannel.EXTENDED`）三大铁律 + 完美回退**：
   - 仅允许出现在 `identify_extended_windows()` 检出的两类时机：**高潮后休息段（`POST_CLIMAX_REST`，2.0–6.0 s）** 与 **能量爬升进行段（`RISING_PROGRESSION`）**，严禁出现在 `S1_SymClimax` / `S3_KineticBurst` 密集高潮段。
   - 强制声明时间轴呼应对称模式（`MIRROR_LR` / `MIRROR_UD` / `ROT_CW_CCW` / `EXPAND_CONTRACT` / `CALL_RESPONSE`）。
   - 单次脉冲时长硬上限 `<= 1.25 s`，且强制限定于外围余光走廊（`LEFT_RIGHT_EDGES` / `TOP_SKY_MARGIN` / `OUTER_CORNERS` / `TOP_BOTTOM_SHUTTER`），绝不侵入中央落键神圣区。
   - 关闭 `enable_extended=False`（或 CLI `--no-extended`）时物理剥离扩展轨，经典轨与工作线零改动。
3. **秒级局部重编边界**：`ChoreographyPatch.requires_stage1_redecode` 仅在修改工作线拓扑（`SET_SECTION_WORK_MODE`）或乐段原型（`SET_SECTION_ARCHETYPE`）时为 `True`；所有装饰增删、扩展轨开关/配色、镜头与密度调节均跳过 Stage-1 GPU 解码，音符 100% 冻结。

---

## 2. 统一多模态 Omni 后端配置（4 种模式）

`OmniClientConfig` + `UnifiedOmniClient` 零外部 HTTP/音频依赖（纯 Python 标准库 `urllib.request` + `wave` + `base64`）。密钥解析优先级：`config.api_key` → 环境变量 `BEATMORPH_OMNI_API_KEY` → 供应商默认环境变量（`OPENAI_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY`）。

### 2.1 商业 OpenAI 兼容原生音频 API（`OPENAI_COMPAT`，`frontier` 档位）

支持原生 `input_audio`（WAV 超预算自动多段代表性采样重封装，MP3 按上限透传）与 `PARAMETRIC_EXPR` 公式创新：

```python
from beatmorph_liner.route_b.omni_client import OmniClientConfig, OmniProvider
from beatmorph_liner.route_b.omni_director import direct_choreography_plan

cfg = OmniClientConfig(
    provider=OmniProvider.OPENAI_COMPAT,
    base_url="https://api.openai.com/v1",
    model="gpt-4o-audio-preview",
    max_audio_mb=6.0,
)
plan = direct_choreography_plan(
    structure,
    user_prompt="古风史诗感，克制但高潮爆发，副歌后留白用余光淡青渐变线束呼应",
    rag_matches=rag_matches,
    client_config=cfg,
    audio_path="song.wav",
)
```

### 2.2 Google Gemini 原生多模态音频 API（`GEMINI_NATIVE`，`frontier` 档位）

自动调用 `<base_url>/models/<model>:generateContent`（`x-goog-api-key` 头 + `inline_data` 音频 + `responseMimeType: "application/json"`）：

```python
cfg = OmniClientConfig(
    provider=OmniProvider.GEMINI_NATIVE,
    model="gemini-2.5-flash",
)
```

### 2.3 本地 GGUF Omni 服务（`LOCAL_GGUF`，`compact` 档位）

适配 `llama-server` 启动的 `LFM3-Omni-2B-GGUF` 或 `Qwen2.5-Omni`：

```bash
llama-server -m LFM3-Omni-2B-Q4_K_M.gguf --port 8080 --host 127.0.0.1
```

```python
cfg = OmniClientConfig(
    provider=OmniProvider.LOCAL_GGUF,
    base_url="http://127.0.0.1:8080/v1",
    model="LFM3-Omni-2B",
    strict=False,  # 本地服务未启动或超时时自动平滑回退至 offline_mert_rag
)
assert cfg.model_tier == "compact"
assert cfg.allow_parametric_expr is False  # 自动锁定 Tier-1 + RAG 紧凑预算
```

### 2.4 离线零 API Key 确定性兜底（`OFFLINE` / `client_config=None`）

无需任何外部服务即可基于 75 Hz MERT-SSM + RAG 检索 + 提示词审美关键词（经典回退、色板、克制/爆发倾向）生成孪生一致、100% 合法的 `ChoreographyDirectorPlan`。

---

## 3. 自然语言交互式编辑 Cookbook（中英双语）

`parse_nl_edit_to_patch` + `apply_choreography_patch` + `ChoreoEditSession` 支持离线双语规则编译与在线 Omni 语义编译，并内置 `undo()` / `redo()` / JSON 持久化：

| 指令示例（中 / 英） | 编译出的原子 Patch | `requires_stage1_redecode` |
|---|---|---|
| `关闭扩展轨` / `Switch to classic only` | `SET_EXTENDED_ENABLED(False)` | `False`（CPU 秒级） |
| `开启扩展轨` / `Enable extended track` | `SET_EXTENDED_ENABLED(True)` | `False` |
| `把扩展轨改成冷青配色` / `Change extended palette to warm gold` | `SET_THEME_PALETTE(...)` | `False` |
| `在 0:45 休息段加左右呼应余光光束` | `ADD_CUE(EXTENDED, PERIPHERAL_BEAM_PAIR, MIRROR_LR, LEFT_RIGHT_EDGES, <=0.65s)` | `False` |
| `在 0:50~1:05 加多米诺瀑布` | `ADD_CUE(CLASSIC, DOMINO_CASCADE)` | `False` |
| `在副歌加旋转光带` / `Add pivot ribbon in chorus` | `ADD_CUE(CLASSIC, PIVOT_RIBBON)` | `False` |
| `在前奏加纵深外框` / `Add perspective frame in intro` | `ADD_CUE(CLASSIC, PERSPECTIVE_FRAME)` | `False` |
| `在 45s-60s 加主线残影` | `ADD_CUE(CLASSIC, AFTERIMAGE_TRAIL)` | `False` |
| `在桥段加蓄力黑屏炸场` | `ADD_CUE(CLASSIC, BLACKOUT_SHUTTER)` | `False` |
| `用 RAG 人类参考片段替换 0:30~0:45 的装饰` | `REMOVE_CUES_IN_RANGE(CLASSIC)` + `ADD_CUE(CLASSIC, HUMAN_RAG_CLIP)` | `False` |
| `删除 0:30~0:45 的装饰` / `Clear decor in 30s-45s` | `REMOVE_CUES_IN_RANGE` | `False` |
| `整体更克制减少闪烁` / `More dynamic camera` | `SCALE_ACCENT_DENSITY(0.7)` / `SCALE_CAMERA_ENERGY(1.25)` | `False` |
| `把 0:52~1:05 改成天地线` | `SET_SECTION_WORK_MODE(TOP_BOTTOM)` | **`True`**（需重跑 Stage-1） |
| `把第3段改成左下右下 V 翼` | `SET_SECTION_WORK_MODE(CRADLE_V)` | **`True`** |
| `Change section 2 to orthogonal L` / `改成侧墙` / `改成单线接力` | `SET_SECTION_WORK_MODE(...)` | **`True`** |

> **段落编号约定**：中文 `第 N 段` 按自然序数 **1-based** 映射（`第1段` → `section_id=0`）；英文 `section N` 按程序索引 **0-based** 映射（`section 0` → `section_id=0`）。

---

## 4. CLI 快速上手

在仓库根目录执行（需将仓库根与 `beatmorph-liner/src` 加入 `PYTHONPATH`）：

```powershell
# 1. 生成 Route B v3 导演方案（离线 MERT+RAG；可选 --rag-dir 指定外部 RAG 索引目录）
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTHONPATH = "$PWD;$PWD\beatmorph-liner\src"
uv run python -m beatmorph_liner.cli route-b-direct `
  --feature path/to/song_mert.npz `
  --out-plan outputs/plan.json `
  --prompt "古风史诗感，副歌后留白用冷青余光呼应"

# 2. 纯经典模式（屏蔽扩展轨）
uv run python -m beatmorph_liner.cli route-b-direct `
  --feature path/to/song_mert.npz `
  --out-plan outputs/plan_classic.json `
  --no-extended

# 3. 对接本地 LFM3-Omni-2B-GGUF
uv run python -m beatmorph_liner.cli route-b-direct `
  --feature path/to/song_mert.npz `
  --audio path/to/song.wav `
  --provider local_gguf `
  --base-url http://127.0.0.1:8080/v1 `
  --model LFM3-Omni-2B `
  --out-plan outputs/plan_omni.json

# 4. 交互式自然语言编辑（输出 diff 与 requires_stage1_redecode 标记）
uv run python -m beatmorph_liner.cli route-b-edit `
  --plan outputs/plan.json `
  --instruction "在 0:50~1:05 加多米诺瀑布，并把扩展轨改成暖金配色" `
  --out-plan outputs/plan_v2.json
```

---

## 5. 存疑清单（Open Questions & Unverified Items）

1. **未实测真实在线音频推理端点**：所有商业 `OPENAI_COMPAT`（`gpt-4o-audio-preview`）、`GEMINI_NATIVE`（`gemini-2.5-flash`）及本地 `llama-server`（`LFM3-Omni-2B-GGUF` / `Qwen2.5-Omni`）协议均已通过 mock transport 严格校验请求结构、鉴权头、Base64 音频封装与 JSON 重试，但**未在真实云端 API 或本地 `llama-server` 进程上实测**，部分供应商对 `response_format={"type": "json_object"}` 与 `input_audio` 同时开启的兼容性需实跑确认（若某端点报错可将 `supports_json_mode=False`）。
2. **超预算 MP3 截断精度**：在零第三方解码库约束下，超过 `max_audio_mb` 的 `.wav` 支持精确多段代表性 PCM 重采样封装，而超过上限的 `.mp3` 目前按字节前缀截断以保持帧头合法，**无法在纯标准库下做多段 MP3 精准拼接**；长曲多段原生音频理解建议传入 `.wav` 或确保 `.mp3 <= max_audio_mb`。
3. **中英文乐段索引歧义**：离线规则解析器采用「中文 `第N段` 1-based / 英文 `section N` 0-based」约定，若用户混用中文语境但参照 JSON 里的 0-based `section_id`（如 `第0段` 会安全夹到 `0`），可能与预期偏移 1 段；建议生产交互优先使用 `MM:SS~MM:SS` 或直接展示带时间戳的乐段列表。
4. ✅ ~~`route-b-direct` CLI 尚未直连实时 RAG 索引库~~（**已解决**）：`cli.py` 已接入 `--rag-dir` 与 `--rag-top-k` 参数，自动加载 `HumanMotifRagIndex` 并在缺省时回退至 `default_builtin_rag_index()`。
