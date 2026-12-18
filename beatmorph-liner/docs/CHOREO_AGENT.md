# Minimal FSM Choreography Editing Agent (`beatmorph_liner.agent`)

## 1. Motivation & Design Philosophy

Natural-language choreography editing should **not** invent a rigid 10-enum JSON patch language that caps artistic expressiveness. Instead, any frontier multimodal LLM (or coding agent such as Antigravity / Claude Code / Codex) can author **exact, mathematically expressive Python choreography** directly against a clean, invariant-safe API (`StageCanvas`) while interacting with a jailed workspace through **7 minimal primitive tools** governed by an explicit **Finite-State Machine (FSM)** and a portable **`SKILL.md`**.

- **Zero framework bloat**: Pure Python stdlib (`urllib.request`, `subprocess`, `json`, `pathlib`, `re`) + existing repo dependencies (`pydantic`, `numpy`, `matplotlib`, `beatmorph`). No LangChain, LlamaIndex, or CrewAI.
- **CPU-only & safe**: Compilation runs in an isolated CPU-only subprocess (`CUDA_VISIBLE_DEVICES=""`, API keys stripped, default `45 s` timeout via `DEFAULT_COMPILE_TIMEOUT_S`) against frozen Stage-1 playable notes.
- **Universal**: Works with OpenAI-compatible commercial APIs, Google Gemini native API, local `llama-server` GGUF endpoints, AND directly as a standalone skill (`skills/phigros-choreography-editor/SKILL.md`) in any general coding agent.

---

## 2. Explicit FSM Architecture

```text
         load SKILL.md + overview
  INIT ───────────────────────────► INSPECT
                                       │
                                  edit_file()
                                       ▼
                     ┌──────────────► EDIT ◄──────────────────┐
                     │                 │                      │
           syntax / invariant    compile_and_check()    edit_file()
               failure                 │ (ok & legal)   (visual refine)
                     │                 ▼                      │
                     └────────────── VERIFY                   │
                                       │                      │
                                render_preview()              │
                                (PNG base64 vision)           │
                                       ▼                      │
                                 VISUAL_REVIEW ───────────────┘
                                       │
                                   finish()
                                (requires clean compile)
                                       ▼
                                     DONE

  (max_steps cap / transport error / consecutive duplicate guard -> FAILED + auto-rollback)
```

---

## 3. Module Map

| File | Responsibility |
|------|----------------|
| `src/beatmorph_liner/agent/canvas.py` | `StageCanvas` & chainable `LineHandle` Python API (`add_classic_line`, `add_pivot_rig`, `add_extended_line`, `mute_existing_decor_in_range`, `add_rag_clip`, `add_camera_offset`, `scale_x_for_px`). Enforces RPE v140, `[0, 0, 1]` full coverage, L1 no-`alpha`/`speed`, and bit-identical classic fallback when `enable_extended=False`. |
| `src/beatmorph_liner/agent/workspace.py` | Jailed `ChoreoWorkspace` (`base_chart.json`, `audio_outline.json`, `rag_catalog.json`, `choreography.py`, `.history/`, `previews/`), strict path jail, automatic numbered backup snapshots & `rollback()`, isolated subprocess `compile_and_check()`, and headless Phira-faithful PNG contact-sheet renderer (`render_preview`). |
| `src/beatmorph_liner/agent/tools.py` | `ToolResult` & `ChoreoToolRegistry` exporting OpenAI `tools` and Gemini `functionDeclarations` schemas for the 7 primitives (`read_file`, `grep_file`, `edit_file`, `inspect_audio`, `compile_and_check`, `render_preview`, `finish`). |
| `src/beatmorph_liner/agent/fsm_agent.py` | `ChoreographyFSMAgent`, `AgentState`, `AgentLLMConfig`, deterministic transition table `transition_state()`, provider-agnostic HTTP/SSE tool-calling (`deepseek` with SSE streaming & reasoning passback, `openai_compat`, `gemini_native`, `local_gguf` + JSON text fallback), multimodal PNG & `--cover-image` vision injection, duplicate-call guard, and failure rollback. |
| `skills/phigros-choreography-editor/SKILL.md` | Self-contained portable Phigros choreography skill (RPE physics, playability & peripheral extended laws, `StageCanvas` cookbook, 5-step workflow). |

---

## 4. Quickstart

### A. Programmatic Multi-Turn Agent Run
```python
from beatmorph_liner.agent import (
    AgentLLMConfig,
    AgentProvider,
    ChoreographyFSMAgent,
    ChoreoWorkspace,
)

ws = ChoreoWorkspace.init_from_chart(
    "outputs/choreo_edit_session",
    chart_path="outputs/route_b_demo/chart.json",
    director_plan_path="outputs/route_b_demo/director_plan.json",
    audio_path="outputs/route_b_demo/music.wav",  # optional; enables .pez export
)

cfg = AgentLLMConfig(
    provider=AgentProvider.OPENAI_COMPAT,   # or GEMINI_NATIVE / LOCAL_GGUF
    base_url="https://api.openai.com/v1",
    model="gpt-4o",
    max_steps=12,
    enable_vision=True,
    enable_extended=True,
)

agent = ChoreographyFSMAgent(ws, cfg)
result = agent.run(
    "Replace the 45s-65s chorus decor with a 4-line PivotRig orbital diamond "
    "plus subtle peripheral cyan/amber extended beam pairs on the 42s buildup."
)
print(result.state, result.final_chart_path, result.summary)
```

### B. CLI Usage (`agent-init` / `agent-edit`)
```bash
# 1. Initialize jailed workspace from any exported RPEJSON chart
python -m beatmorph_liner.cli agent-init \
  --chart outputs/liner_route_b_v2/fudahuang_v3_extended/chart.json \
  --director-plan outputs/liner_route_b_v2/fudahuang_v3_extended/director_plan.json \
  --rag-dir outputs/liner_rag_v3 \
  --work-dir outputs/choreo_edit_session

# 2. Run FSM editing loop with DeepSeek vision (`deepseek-flash`, SSE streaming + reasoning passback, reads $DEEPSEEK_API_KEY)
#    Optional flags: --cover-image <img.png> --max-tokens <N> --timeout-s <S> --reasoning-effort <level>
python -m beatmorph_liner.cli agent-edit \
  --work-dir outputs/choreo_edit_session \
  --instruction "将 45s-65s 替换为 4 线对称 PivotRig 旋转光环，并在 42s 铺垫加左右外围脉冲" \
  --provider deepseek --model deepseek-flash --max-steps 12

# Or with any OpenAI-compatible commercial multimodal API / local GGUF server
python -m beatmorph_liner.cli agent-edit \
  --work-dir outputs/choreo_edit_session \
  --instruction "将 45s-65s 替换为 4 线对称 PivotRig 旋转光环，并在 42s 铺垫加左右外围脉冲" \
  --provider openai_compat --model gpt-4o --max-steps 12
```

### C. Standalone Coding-Agent Usage (Antigravity / Claude Code / Codex)
1. Initialize a workspace via `ChoreoWorkspace.init_from_chart(...)`.
2. Load `beatmorph-liner/skills/phigros-choreography-editor/SKILL.md`.
3. Edit `choreography.py`, verify via `python -m beatmorph_liner.agent.workspace --compile <work_dir> --out-chart <work_dir>/compiled_chart.json --out-report <work_dir>/report.json`, and inspect `ws.render_preview([...])`.

---

## 5. Security & Safety Guarantees

1. **Path Jail**: `resolve_jailed_path` rejects absolute paths, `..` traversal, symlink escapes, edits to immutable JSON/meta files (`base_chart.json`, `audio_outline.json`, `rag_catalog.json`, `workspace_meta.json`, `compiled_chart.json`, `chart.json`), and writes into `.history/` or `previews/`.
2. **Rollback Safety**: Every `edit_file` writes a numbered backup `.history/v{NNN}_choreography.py`. If the FSM fails while `choreography.py` is dirty, it automatically restores the last known-good snapshot (`last_good_choreography.py` or `v000_choreography.py`).
3. **Subprocess Isolation**: `compile_and_check` executes user/LLM Python in a fresh CPU-only child process (`CUDA_VISIBLE_DEVICES=""`, secret API env vars stripped, default timeout `45 s` via `DEFAULT_COMPILE_TIMEOUT_S`).
4. **Hard Finish Guard**: `finish()` is rejected whenever `choreography.py` has uncompiled edits or failed any hard invariant (`legal`, `notes_preserved`, `rpe_version >= 140`, `all_tracks_start_at_zero`, `l1_no_alpha_speed`, `father_dag_acyclic`, `extended_classic_fallback_ok`).

---

## 6. 存疑清单（Open Questions）

1. **父线旋转符号约定（`father` rotation sign）**：`beatmorph.data.tracks.sample_world_tracks` 与 `JudgeLine.pose_at` 沿父链合成位移采用数学逆时针公式（`dx*cos - dy*sin, dx*sin + dy*cos`），而 RPE 局部旋转角度为屏幕顺时针正（见 `docs/knowledges/phigros-units-and-geometry.md` D1 及 RFC-0030 §6）。当前预览渲染器复用 `sample_world_tracks` 获取世界锚点并以顺时针角绘制线段；若后续主仓统一修正父线旋转符号，`workspace.py` 预览会自动随 `sample_world_tracks` 同步。
2. **子进程沙盒边界**：`compile_and_check` 当前采用独立 CPU-only 子进程 + 超时 + 剥离 API Key 环境变量实现轻量隔离，**并非** OS 级容器/seccomp 沙盒；在开放公网多租户部署前需补容器/OS 级隔离。
3. **非严格函数调用模型的文本 JSON 兼容度**：已内置 `{"tool": ..., "arguments": ...}` 文本回退解析器以适配不支持原生 `tool_calls` 的本地小模型，但超长多行 Python `edit_file` 字符串在 2B 级模型上的 JSON 转义稳定性仍需实机基准测验。
