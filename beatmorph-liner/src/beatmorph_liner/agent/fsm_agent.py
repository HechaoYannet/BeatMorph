"""Ultra-minimal explicit Finite-State Machine (FSM) Choreography Editing Agent.

Zero third-party agent frameworks (no LangChain / LlamaIndex / CrewAI).
Uses pure Python stdlib HTTP (`urllib.request`) + Pydantic config + the 7 jailed
workspace primitives (`tools.py`) + universal `SKILL.md` system prompt:

    INIT -> INSPECT -> EDIT -> VERIFY -> VISUAL_REVIEW -> DONE / FAILED
                        ^         |            |
                        |__ fix __|            |
                        |_______ refine _______|

Features:
- Deterministic FSM transitions & hard step cap (`max_steps`).
- Provider-agnostic tool calling: OpenAI-compatible (`/chat/completions`),
  Google Gemini native (`:generateContent`), and local `llama-server` GGUF,
  with automatic fallback JSON text parsing for models without strict tool calls.
- Multimodal PNG vision feedback: `render_preview` attaches rendered contact-sheet
  PNGs directly as `image_url` (OpenAI/GGUF) or `inline_data` (Gemini).
- Hard guards: rejects `finish` on dirty/unverified edits, detects consecutive
  duplicate tool calls, and rolls back to the last known-good snapshot on failure.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from beatmorph.core.logging import get_logger
from beatmorph_liner.agent.tools import TOOL_NAMES, ChoreoToolRegistry, ToolResult
from beatmorph_liner.agent.workspace import ChoreoWorkspace, encode_png_base64

logger = get_logger("liner.agent.fsm")

#: Injectable HTTP transport: `(url, headers, payload, timeout_s) -> dict | str | bytes`
AgentTransport = Callable[
    [str, dict[str, str], dict[str, Any], float],
    dict[str, Any] | str | bytes,
]

DEFAULT_PROVIDER_BASE_URLS: Final[dict[str, str]] = {
    "openai_compat": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "gemini_native": "https://generativelanguage.googleapis.com/v1beta",
    "local_gguf": "http://127.0.0.1:8080/v1",
}
DEFAULT_PROVIDER_MODELS: Final[dict[str, str]] = {
    "openai_compat": "gpt-4o",
    "deepseek": "deepseek-flash",
    "gemini_native": "gemini-2.5-flash",
    "local_gguf": "local-multimodal",
}


class AgentState(StrEnum):
    """Explicit FSM states for the choreography editing loop."""

    INIT = "INIT"
    INSPECT = "INSPECT"
    EDIT = "EDIT"
    VERIFY = "VERIFY"
    VISUAL_REVIEW = "VISUAL_REVIEW"
    DONE = "DONE"
    FAILED = "FAILED"


class AgentProvider(StrEnum):
    """Supported HTTP LLM backends (zero SDK bloat)."""

    OPENAI_COMPAT = "openai_compat"
    DEEPSEEK = "deepseek"
    GEMINI_NATIVE = "gemini_native"
    LOCAL_GGUF = "local_gguf"


class AgentLLMConfig(BaseModel):
    """Configuration for the minimal FSM choreography editing agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: AgentProvider = AgentProvider.OPENAI_COMPAT
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    max_steps: int = Field(default=12, ge=1, le=64)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=256, le=65536)
    enable_vision: bool = True
    timeout_s: float = Field(default=180.0, gt=0.0, le=600.0)
    reasoning_effort: str | None = None
    stream: bool | None = None
    skill_path: Path | None = None
    enable_extended: bool = True
    rollback_on_failure: bool = True
    max_duplicate_repeats: int = Field(default=2, ge=1, le=5)

    def resolved_base_url(self) -> str:
        if self.base_url.strip():
            return self.base_url.strip().rstrip("/")
        if self.provider is AgentProvider.DEEPSEEK:
            env_url = os.environ.get("DEEPSEEK_BASE_URL", "").strip()
            if env_url:
                return env_url.rstrip("/")
        return DEFAULT_PROVIDER_BASE_URLS[self.provider.value]

    def resolved_model(self) -> str:
        if self.model.strip():
            return self.model.strip()
        return DEFAULT_PROVIDER_MODELS[self.provider.value]

    def resolved_stream(self) -> bool:
        """Enable SSE streaming by default for DeepSeek thinking models to prevent idle drops."""
        if self.stream is not None:
            return bool(self.stream)
        return self.provider is AgentProvider.DEEPSEEK or (
            self.provider is AgentProvider.OPENAI_COMPAT
            and (
                "deepseek" in self.resolved_base_url().lower()
                or self.resolved_model().lower().startswith("deepseek")
            )
        )

    def resolved_api_key(self) -> str:
        if self.api_key.strip():
            return self.api_key.strip()
        env_order: list[str] = ["BEATMORPH_AGENT_API_KEY", "BEATMORPH_OMNI_API_KEY"]
        if self.provider is AgentProvider.DEEPSEEK:
            env_order.append("DEEPSEEK_API_KEY")
        elif self.provider is AgentProvider.OPENAI_COMPAT:
            is_deepseek = "deepseek" in self.resolved_base_url().lower() or (
                self.resolved_model().lower().startswith("deepseek")
            )
            if is_deepseek:
                env_order.append("DEEPSEEK_API_KEY")
            env_order.append("OPENAI_API_KEY")
        elif self.provider is AgentProvider.GEMINI_NATIVE:
            env_order.extend(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
        for key_name in env_order:
            val = os.environ.get(key_name, "").strip()
            if val:
                return val
        return ""


@dataclass(frozen=True, slots=True)
class ParsedToolCall:
    """Normalized tool invocation extracted from native tool_calls or JSON text fallback."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    from_text_fallback: bool = False


@dataclass(frozen=True, slots=True)
class AgentStepRecord:
    """Audit record for a single tool execution inside the FSM loop."""

    step: int
    state_before: AgentState
    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    state_after: AgentState
    output_summary: dict[str, Any]
    image_paths: tuple[Path, ...] = ()


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Final outcome of an FSM choreography editing session."""

    state: AgentState
    summary: str
    steps_used: int
    state_history: tuple[AgentState, ...]
    trace: tuple[AgentStepRecord, ...]
    final_chart_path: Path | None = None
    pez_path: Path | None = None
    last_compile_report: dict[str, Any] | None = None
    error: str | None = None
    rolled_back: bool = False


def default_skill_path() -> Path:
    """Locate bundled `skills/phigros-choreography-editor/SKILL.md` relative to package."""
    return (
        Path(__file__).resolve().parents[3] / "skills" / "phigros-choreography-editor" / "SKILL.md"
    )


def load_skill_prompt(skill_path: Path | None = None) -> str:
    """Load `SKILL.md` as the agent system prompt (stripping YAML frontmatter if present)."""
    target = Path(skill_path) if skill_path is not None else default_skill_path()
    raw = target.read_text(encoding="utf-8").strip()
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return raw


def transition_state(current: AgentState, tool_name: str, result: ToolResult) -> AgentState:
    """Pure deterministic FSM state transition table."""
    if tool_name == "edit_file":
        return AgentState.EDIT if result.ok else current
    if tool_name == "compile_and_check":
        passed = (
            result.ok
            and bool(result.output.get("legal"))
            and bool(result.output.get("notes_preserved"))
        )
        return AgentState.VERIFY if passed else AgentState.EDIT
    if tool_name == "render_preview":
        return AgentState.VISUAL_REVIEW if (result.ok and bool(result.image_paths)) else current
    if tool_name == "finish":
        return AgentState.DONE if (result.ok and bool(result.output.get("finished"))) else current
    return current


def _parse_openai_sse_stream(raw_lines: Iterable[bytes | str]) -> dict[str, Any]:  # noqa: PLR0912, PLR0915
    """Reassemble an OpenAI/DeepSeek SSE (`stream=True`) response into a standard completion dict."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    model_name = ""
    usage: dict[str, Any] | None = None

    for raw_line in raw_lines:
        line = (
            raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        ).strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        if chunk.get("model"):
            model_name = str(chunk["model"])
        if isinstance(chunk.get("usage"), dict):
            usage = dict(chunk["usage"])
        choices = chunk.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            continue
        c0 = choices[0]
        if c0.get("finish_reason") is not None:
            finish_reason = str(c0["finish_reason"])
        delta = c0.get("delta") or {}
        if not isinstance(delta, dict):
            continue
        if delta.get("content"):
            content_parts.append(str(delta["content"]))
        if delta.get("reasoning_content"):
            reasoning_parts.append(str(delta["reasoning_content"]))
        for tc in delta.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            idx = int(tc.get("index", 0))
            entry = tool_calls_by_idx.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc.get("id"):
                entry["id"] = str(tc["id"])
            if tc.get("type"):
                entry["type"] = str(tc["type"])
            fn = tc.get("function") or {}
            if isinstance(fn, dict):
                if fn.get("name"):
                    entry["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    entry["function"]["arguments"] += str(fn["arguments"])

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls_by_idx:
        msg["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    result: dict[str, Any] = {
        "model": model_name,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
    }
    if usage is not None:
        result["usage"] = usage
    return result


def _default_urllib_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    is_stream = bool(payload.get("stream"))
    req_headers = dict(headers)
    if is_stream:
        req_headers.setdefault("Connection", "close")
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.options |= getattr(ssl, "OP_IGNORE_UNEXPECTED_EOF", 0)
    last_exc: Exception | None = None
    for attempt in range(4):
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_ctx) as resp:
                if is_stream:
                    return _parse_openai_sse_stream(resp)
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise RuntimeError(
                    f"Expected JSON object response from {url}, got {type(parsed).__name__}"
                )
            return parsed
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:800]
            if attempt < 3 and exc.code in {429, 502, 503, 504}:
                last_exc = RuntimeError(f"HTTP {exc.code} from {url}: {detail}")
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            ConnectionResetError,
            TimeoutError,
            ssl.SSLError,
            OSError,
            urllib.error.URLError,
        ) as exc:
            last_exc = RuntimeError(f"Connection/stream error to {url}: {exc}")
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise last_exc from exc
    assert last_exc is not None
    raise last_exc


def _normalize_response_dict(raw: dict[str, Any] | str | bytes) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(
            f"LLM transport response must be a JSON object, got {type(parsed).__name__}"
        )
    return parsed


def _parse_json_arguments(raw: object) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            decoded = json.loads(stripped)
            return decoded if isinstance(decoded, dict) else {"_raw": decoded}
        except json.JSONDecodeError:
            return {"_raw_invalid_json": stripped}
    return {}


def _extract_json_objects_from_text(text: str) -> list[Any]:
    """Extract fenced or inline JSON objects/arrays representing fallback tool calls."""
    cleaned = text.strip()
    if not cleaned:
        return []
    candidates: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE):
        candidates.append(match.group(1).strip())
    if not candidates:
        candidates.append(cleaned)

    decoder = json.JSONDecoder()
    found: list[Any] = []
    for chunk in candidates:
        idx = 0
        n = len(chunk)
        while idx < n:
            while idx < n and chunk[idx] not in "{[":
                idx += 1
            if idx >= n:
                break
            try:
                obj, end = decoder.raw_decode(chunk, idx)
                found.append(obj)
                idx = end
            except json.JSONDecodeError:
                idx += 1
    return found


def _parse_text_fallback_tool_calls(text: str, step: int) -> list[ParsedToolCall]:
    calls: list[ParsedToolCall] = []
    allowed = set(TOOL_NAMES)
    raw_items: list[dict[str, Any]] = []
    for obj in _extract_json_objects_from_text(text):
        if isinstance(obj, dict):
            raw_items.append(obj)
        elif isinstance(obj, list):
            raw_items.extend(item for item in obj if isinstance(item, dict))

    for idx, item in enumerate(raw_items):
        name = item.get("tool") or item.get("name")
        if not isinstance(name, str) or name not in allowed:
            continue
        raw_args = item.get("arguments")
        if raw_args is None:
            raw_args = item.get("args", {})
        calls.append(
            ParsedToolCall(
                call_id=f"fallback_s{step}_{idx}",
                name=name,
                arguments=_parse_json_arguments(raw_args),
                from_text_fallback=True,
            )
        )
    return calls


def _parse_openai_response(
    resp: dict[str, Any], step: int
) -> tuple[str, list[ParsedToolCall], dict[str, Any]]:
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ValueError(f"OpenAI response missing choices[0]: {list(resp.keys())}")
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    text = str(content)
    calls: list[ParsedToolCall] = []

    raw_tcs = msg.get("tool_calls") or []
    for idx, tc in enumerate(raw_tcs):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        if not name:
            continue
        call_id = str(tc.get("id") or f"call_s{step}_{idx}")
        calls.append(
            ParsedToolCall(
                call_id=call_id,
                name=name,
                arguments=_parse_json_arguments(fn.get("arguments")),
                from_text_fallback=False,
            )
        )

    if not calls and isinstance(msg.get("function_call"), dict):
        fc = msg["function_call"]
        name = str(fc.get("name") or "")
        if name:
            calls.append(
                ParsedToolCall(
                    call_id=f"fc_s{step}_0",
                    name=name,
                    arguments=_parse_json_arguments(fc.get("arguments")),
                    from_text_fallback=False,
                )
            )

    if not calls and text:
        calls = _parse_text_fallback_tool_calls(text, step)

    return text, calls, msg


def _parse_gemini_response(
    resp: dict[str, Any], step: int
) -> tuple[str, list[ParsedToolCall], list[dict[str, Any]]]:
    candidates = resp.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        raise ValueError(f"Gemini response missing candidates[0]: {list(resp.keys())}")
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    text_chunks: list[str] = []
    calls: list[ParsedToolCall] = []

    for idx, part in enumerate(parts):
        if not isinstance(part, dict):
            continue
        if "text" in part and isinstance(part["text"], str):
            text_chunks.append(part["text"])
        if "functionCall" in part and isinstance(part["functionCall"], dict):
            fc = part["functionCall"]
            name = str(fc.get("name") or "")
            if name:
                calls.append(
                    ParsedToolCall(
                        call_id=f"gem_s{step}_{idx}",
                        name=name,
                        arguments=_parse_json_arguments(fc.get("args")),
                        from_text_fallback=False,
                    )
                )

    text = "\n".join(text_chunks)
    if not calls and text:
        calls = _parse_text_fallback_tool_calls(text, step)
    return text, calls, list(parts)


def _call_signature(calls: Sequence[ParsedToolCall]) -> str:
    items = [(c.name, json.dumps(c.arguments, sort_keys=True, ensure_ascii=False)) for c in calls]
    return json.dumps(items, ensure_ascii=False)


def _build_initial_user_message(
    instruction: str,
    overview: dict[str, Any],
    *,
    enable_extended: bool,
) -> str:
    return (
        "## Choreography Editing Request\n"
        f"{instruction.strip()}\n\n"
        "## Workspace Overview\n"
        f"- Chart: `{overview.get('chart_name')}` | Duration: `{overview.get('duration_s')} s` | "
        f"BPM: `{overview.get('bpm')}` | Playable Notes (FROZEN): `{overview.get('n_notes')}` | "
        f"Base Lines: `{overview.get('n_base_lines')}` (Core: `0..{int(overview.get('core_line_count', 4)) - 1}`)\n"
        f"- Extended channel enabled: `{enable_extended}`\n"
        f"- Workspace files: `{overview.get('files')}`\n"
        "- Editable script: `choreography.py` (all other JSON files are read-only).\n\n"
        "Follow the 5-step workflow: inspect audio & code -> edit `choreography.py` -> "
        "`compile_and_check` -> `render_preview` & visually critique -> `finish`."
    )


class ChoreographyFSMAgent:
    """Explicit Finite-State Machine agent editing Phigros choreography via 7 primitive tools."""

    def __init__(
        self,
        workspace: ChoreoWorkspace,
        config: AgentLLMConfig | None = None,
        *,
        transport: AgentTransport | None = None,
    ) -> None:
        self.workspace: ChoreoWorkspace = workspace
        self.config: AgentLLMConfig = config if config is not None else AgentLLMConfig()
        self.registry: ChoreoToolRegistry = ChoreoToolRegistry(workspace)
        self._transport: AgentTransport = (
            transport if transport is not None else _default_urllib_transport
        )

    def _call_llm_openai(
        self,
        messages: list[dict[str, Any]],
        step: int,
    ) -> tuple[str, list[ParsedToolCall], dict[str, Any]]:
        url = f"{self.config.resolved_base_url()}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = self.config.resolved_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload: dict[str, Any] = {
            "model": self.config.resolved_model(),
            "messages": messages,
            "tools": self.registry.openai_tools(),
            "tool_choice": "auto",
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
        if self.config.resolved_stream():
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        raw = self._transport(url, headers, payload, self.config.timeout_s)
        return _parse_openai_response(_normalize_response_dict(raw), step)

    def _call_llm_gemini(
        self,
        system_prompt: str,
        contents: list[dict[str, Any]],
        step: int,
    ) -> tuple[str, list[ParsedToolCall], list[dict[str, Any]]]:
        model = self.config.resolved_model()
        url = f"{self.config.resolved_base_url()}/models/{model}:generateContent"
        api_key = self.config.resolved_api_key()
        if api_key:
            url = f"{url}?key={api_key}"
        headers = {"Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "tools": self.registry.gemini_tools(),
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
            },
        }
        raw = self._transport(url, headers, payload, self.config.timeout_s)
        return _parse_gemini_response(_normalize_response_dict(raw), step)

    def _append_openai_tool_turn(
        self,
        messages: list[dict[str, Any]],
        raw_assistant_msg: dict[str, Any],
        assistant_text: str,
        executed: list[tuple[ParsedToolCall, ToolResult]],
    ) -> None:
        all_fallback = all(c.from_text_fallback for c, _ in executed)
        if all_fallback:
            fb_entry: dict[str, Any] = {"role": "assistant", "content": assistant_text}
            if raw_assistant_msg.get("reasoning_content") is not None:
                fb_entry["reasoning_content"] = raw_assistant_msg["reasoning_content"]
            messages.append(fb_entry)
            for call, res in executed:
                messages.append(
                    {
                        "role": "user",
                        "content": f"Tool `{call.name}` result:\n{res.to_json_text()}",
                    }
                )
        else:
            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": raw_assistant_msg.get("content") or "",
                "tool_calls": [
                    {
                        "id": call.call_id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call, _ in executed
                ],
            }
            if raw_assistant_msg.get("reasoning_content") is not None:
                assistant_entry["reasoning_content"] = raw_assistant_msg["reasoning_content"]
            messages.append(assistant_entry)
            for call, res in executed:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.call_id,
                        "name": call.name,
                        "content": res.to_json_text(),
                    }
                )

        if self.config.enable_vision:
            image_paths = [p for _, res in executed for p in res.image_paths if p.is_file()]
            if image_paths:
                content_parts: list[dict[str, Any]] = [
                    {
                        "type": "text",
                        "text": (
                            "Rendered Phira-faithful contact sheet attached for visual review. "
                            "Inspect golden working lines, falling notes, classic white lines, "
                            "and peripheral extended accents; call `edit_file` to refine or "
                            "`finish` if satisfied."
                        ),
                    }
                ]
                for img_p in image_paths:
                    b64 = encode_png_base64(img_p)
                    content_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        }
                    )
                messages.append({"role": "user", "content": content_parts})

    def _append_gemini_tool_turn(
        self,
        contents: list[dict[str, Any]],
        raw_parts: list[dict[str, Any]],
        assistant_text: str,
        executed: list[tuple[ParsedToolCall, ToolResult]],
    ) -> None:
        all_fallback = all(c.from_text_fallback for c, _ in executed)
        if all_fallback:
            contents.append({"role": "model", "parts": [{"text": assistant_text}]})
            user_parts: list[dict[str, Any]] = [
                {"text": f"Tool `{call.name}` result:\n{res.to_json_text()}"}
                for call, res in executed
            ]
        else:
            contents.append({"role": "model", "parts": raw_parts})
            user_parts = [
                {
                    "functionResponse": {
                        "name": call.name,
                        "response": {"ok": res.ok, **res.output},
                    }
                }
                for call, res in executed
            ]

        if self.config.enable_vision:
            image_paths = [p for _, res in executed for p in res.image_paths if p.is_file()]
            if image_paths:
                user_parts.append(
                    {
                        "text": (
                            "Rendered Phira-faithful contact sheet attached for visual review. "
                            "Call `edit_file` to refine or `finish` if satisfied."
                        )
                    }
                )
                for img_p in image_paths:
                    user_parts.append(
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": encode_png_base64(img_p),
                            }
                        }
                    )
        contents.append({"role": "user", "parts": user_parts})

    def _maybe_rollback_on_failure(self) -> bool:
        if not self.config.rollback_on_failure:
            return False
        if not self.workspace.dirty or self.workspace.last_good_snapshot is None:
            return False
        try:
            self.workspace.rollback(self.workspace.last_good_snapshot)
            return True
        except FileNotFoundError:
            return False

    def _fail_result(
        self,
        *,
        error: str,
        steps_used: int,
        state_history: list[AgentState],
        trace: list[AgentStepRecord],
    ) -> AgentRunResult:
        if state_history[-1] is not AgentState.FAILED:
            state_history.append(AgentState.FAILED)
        rolled_back = self._maybe_rollback_on_failure()
        return AgentRunResult(
            state=AgentState.FAILED,
            summary="",
            steps_used=steps_used,
            state_history=tuple(state_history),
            trace=tuple(trace),
            last_compile_report=self.workspace.last_compile_report,
            error=error,
            rolled_back=rolled_back,
        )

    def _append_tool_turn(
        self,
        *,
        is_gemini: bool,
        openai_messages: list[dict[str, Any]],
        gemini_contents: list[dict[str, Any]],
        raw_msg: dict[str, Any],
        raw_parts: list[dict[str, Any]],
        assistant_text: str,
        executed: list[tuple[ParsedToolCall, ToolResult]],
    ) -> None:
        if is_gemini:
            self._append_gemini_tool_turn(gemini_contents, raw_parts, assistant_text, executed)
        else:
            self._append_openai_tool_turn(openai_messages, raw_msg, assistant_text, executed)

    def _append_no_tool_nudge(
        self,
        *,
        is_gemini: bool,
        openai_messages: list[dict[str, Any]],
        gemini_contents: list[dict[str, Any]],
        assistant_text: str,
        raw_msg: dict[str, Any] | None = None,
    ) -> None:
        nudge = (
            "No tool call was detected. Call one of the 7 workspace tools "
            f"({', '.join(TOOL_NAMES)}) to proceed."
        )
        if is_gemini:
            gemini_contents.append({"role": "model", "parts": [{"text": assistant_text}]})
            gemini_contents.append({"role": "user", "parts": [{"text": nudge}]})
        else:
            entry: dict[str, Any] = {"role": "assistant", "content": assistant_text}
            if raw_msg and raw_msg.get("reasoning_content") is not None:
                entry["reasoning_content"] = raw_msg["reasoning_content"]
            openai_messages.append(entry)
            openai_messages.append({"role": "user", "content": nudge})

    def _execute_turn_calls(
        self,
        step: int,
        state: AgentState,
        calls: Sequence[ParsedToolCall],
        state_history: list[AgentState],
        trace: list[AgentStepRecord],
    ) -> tuple[AgentState, list[tuple[ParsedToolCall, ToolResult]], ToolResult | None]:
        executed: list[tuple[ParsedToolCall, ToolResult]] = []
        finish_result: ToolResult | None = None
        for call in calls:
            state_before = state
            res = self.registry.execute(call.name, call.arguments)
            state = transition_state(state_before, call.name, res)
            if state is not state_history[-1]:
                state_history.append(state)
            trace.append(
                AgentStepRecord(
                    step=step,
                    state_before=state_before,
                    tool_name=call.name,
                    arguments=dict(call.arguments),
                    ok=res.ok,
                    state_after=state,
                    output_summary=dict(res.output),
                    image_paths=res.image_paths,
                )
            )
            executed.append((call, res))
            if state is AgentState.DONE:
                finish_result = res
                break
        return state, executed, finish_result

    def run(  # noqa: PLR0915
        self,
        instruction: str,
        *,
        initial_images: Sequence[Path | str] = (),
    ) -> AgentRunResult:
        """Execute the explicit FSM editing loop for a natural-language user instruction.

        Args:
            instruction: Natural-language artistic / editing request.
            initial_images: Optional reference images (e.g. song cover illustration / 曲绘)
                attached directly to Turn 1 when `config.enable_vision` is True.
        """
        system_prompt = load_skill_prompt(self.config.skill_path)
        initial_user = _build_initial_user_message(
            instruction,
            self.workspace.overview(),
            enable_extended=self.config.enable_extended,
        )

        valid_init_imgs = [Path(p) for p in initial_images if Path(p).is_file()]
        is_gemini = self.config.provider is AgentProvider.GEMINI_NATIVE
        if self.config.enable_vision and valid_init_imgs:
            openai_user_content: str | list[dict[str, Any]] = [
                {"type": "text", "text": initial_user}
            ]
            gemini_user_parts: list[dict[str, Any]] = [{"text": initial_user}]
            for img_p in valid_init_imgs:
                suf = img_p.suffix.lower()
                mime = (
                    "image/jpeg"
                    if suf in {".jpg", ".jpeg"}
                    else ("image/webp" if suf == ".webp" else "image/png")
                )
                b64 = encode_png_base64(img_p)
                openai_user_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                )
                gemini_user_parts.append({"inline_data": {"mime_type": mime, "data": b64}})
        else:
            openai_user_content = initial_user
            gemini_user_parts = [{"text": initial_user}]

        openai_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": openai_user_content},
        ]
        gemini_contents: list[dict[str, Any]] = [{"role": "user", "parts": gemini_user_parts}]

        state = AgentState.INSPECT
        state_history: list[AgentState] = [AgentState.INIT, state]
        trace: list[AgentStepRecord] = []
        last_sig: str | None = None
        dup_streak = 0
        empty_streak = 0

        for step in range(1, self.config.max_steps + 1):
            try:
                if is_gemini:
                    assistant_text, calls, raw_parts = self._call_llm_gemini(
                        system_prompt, gemini_contents, step
                    )
                    raw_msg: dict[str, Any] = {}
                else:
                    assistant_text, calls, raw_msg = self._call_llm_openai(openai_messages, step)
                    raw_parts = []
            except Exception as exc:
                logger.warning("fsm_agent_llm_error", extra={"step": step, "error": str(exc)})
                return self._fail_result(
                    error=f"LLM transport error at step {step}: {exc}",
                    steps_used=step,
                    state_history=state_history,
                    trace=trace,
                )

            if not calls:
                empty_streak += 1
                if empty_streak >= 2:
                    return self._fail_result(
                        error="Model returned consecutive responses with no tool calls.",
                        steps_used=step,
                        state_history=state_history,
                        trace=trace,
                    )
                self._append_no_tool_nudge(
                    is_gemini=is_gemini,
                    openai_messages=openai_messages,
                    gemini_contents=gemini_contents,
                    assistant_text=assistant_text,
                    raw_msg=raw_msg,
                )
                continue

            empty_streak = 0
            sig = _call_signature(calls)
            if sig == last_sig:
                dup_streak += 1
                if dup_streak >= self.config.max_duplicate_repeats:
                    return self._fail_result(
                        error="Consecutive duplicate tool call guard triggered.",
                        steps_used=step,
                        state_history=state_history,
                        trace=trace,
                    )
                dup_err = ToolResult(
                    ok=False,
                    output={
                        "error": (
                            "Duplicate consecutive tool call blocked. Change arguments, "
                            "inspect the previous error, or proceed to the next step."
                        )
                    },
                )
                self._append_tool_turn(
                    is_gemini=is_gemini,
                    openai_messages=openai_messages,
                    gemini_contents=gemini_contents,
                    raw_msg=raw_msg,
                    raw_parts=raw_parts,
                    assistant_text=assistant_text,
                    executed=[(c, dup_err) for c in calls],
                )
                continue

            last_sig = sig
            dup_streak = 0
            state, executed, finish_result = self._execute_turn_calls(
                step, state, calls, state_history, trace
            )
            if state is AgentState.DONE and finish_result is not None:
                chart_raw = finish_result.output.get("chart_path")
                pez_raw = finish_result.output.get("pez_path")
                return AgentRunResult(
                    state=AgentState.DONE,
                    summary=str(finish_result.output.get("summary", "")),
                    steps_used=step,
                    state_history=tuple(state_history),
                    trace=tuple(trace),
                    final_chart_path=Path(chart_raw) if chart_raw else None,
                    pez_path=Path(pez_raw) if pez_raw else None,
                    last_compile_report=self.workspace.last_compile_report,
                )
            self._append_tool_turn(
                is_gemini=is_gemini,
                openai_messages=openai_messages,
                gemini_contents=gemini_contents,
                raw_msg=raw_msg,
                raw_parts=raw_parts,
                assistant_text=assistant_text,
                executed=executed,
            )

        return self._fail_result(
            error=f"Reached hard max_steps={self.config.max_steps} without calling `finish`.",
            steps_used=self.config.max_steps,
            state_history=state_history,
            trace=trace,
        )


__all__ = [
    "DEFAULT_PROVIDER_BASE_URLS",
    "DEFAULT_PROVIDER_MODELS",
    "AgentLLMConfig",
    "AgentProvider",
    "AgentRunResult",
    "AgentState",
    "AgentStepRecord",
    "AgentTransport",
    "ChoreographyFSMAgent",
    "ParsedToolCall",
    "default_skill_path",
    "load_skill_prompt",
    "transition_state",
]
