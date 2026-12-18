"""Minimal 7-tool primitive registry for the BeatMorph Choreography FSM Agent.

Exposes OpenAI Chat Completions `tools` schemas and Gemini `functionDeclarations`
from one single source of truth, dispatching strictly onto a jailed `ChoreoWorkspace`:
1. `read_file(path, start_line=1, end_line=120)`
2. `grep_file(pattern, path="choreography.py", max_matches=30)`
3. `edit_file(path, target, replacement)`
4. `inspect_audio(start_s, end_s)`
5. `compile_and_check(enable_extended=True)`
6. `render_preview(timestamps, show_notes=True)`
7. `finish(summary)`
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from beatmorph_liner.agent.workspace import ChoreoWorkspace, WorkspaceSecurityError

TOOL_NAMES: Final[tuple[str, ...]] = (
    "read_file",
    "grep_file",
    "edit_file",
    "inspect_audio",
    "compile_and_check",
    "render_preview",
    "finish",
)


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Result returned by a primitive choreography workspace tool."""

    ok: bool
    output: dict[str, Any]
    image_paths: tuple[Path, ...] = ()

    def to_json_text(self) -> str:
        payload = {"ok": self.ok, **self.output}
        return json.dumps(payload, ensure_ascii=False)


_TOOL_DEFINITIONS: Final[tuple[dict[str, Any], ...]] = (
    {
        "name": "read_file",
        "description": (
            "Read a 1-indexed line range from a file inside the jailed workspace "
            "(e.g. `choreography.py`, `audio_outline.json`, `rag_catalog.json`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path inside workspace.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-indexed first line to read (default 1).",
                    "default": 1,
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-indexed last line to read inclusive (default 120).",
                    "default": 120,
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "grep_file",
        "description": "Search a workspace file for a regex or literal text pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regex or literal substring to find.",
                },
                "path": {
                    "type": "string",
                    "description": "Relative file path inside workspace (default `choreography.py`).",
                    "default": "choreography.py",
                },
                "max_matches": {
                    "type": "integer",
                    "description": "Maximum number of matching lines to return (default 30).",
                    "default": 30,
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "edit_file",
        "description": (
            "Replace one exact unique substring in `choreography.py` (or another writable `.py` "
            "script). Automatically saves a numbered rollback snapshot in `.history/` before writing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Writable `.py` file path inside workspace (typically `choreography.py`).",
                },
                "target": {
                    "type": "string",
                    "description": "Exact existing text to replace (must occur exactly once).",
                },
                "replacement": {
                    "type": "string",
                    "description": "Drop-in replacement text.",
                },
            },
            "required": ["path", "target", "replacement"],
        },
    },
    {
        "name": "inspect_audio",
        "description": (
            "Inspect musical sections, 20 Hz onset peak timestamps, BPM, and note density "
            "within `[start_s, end_s]` seconds."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "start_s": {
                    "type": "number",
                    "description": "Start time in physical seconds (>= 0).",
                },
                "end_s": {
                    "type": "number",
                    "description": "End time in physical seconds (> start_s).",
                },
            },
            "required": ["start_s", "end_s"],
        },
    },
    {
        "name": "compile_and_check",
        "description": (
            "Execute `choreography.py` safely in an isolated subprocess, verify Phira/RPE v140 "
            "invariants, Stage-1 note preservation, multi-line playability, and lossless "
            "`enable_extended=False` classic fallback."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "enable_extended": {
                    "type": "boolean",
                    "description": "Whether to compile optional extended (`scaleX`/`scaleY`/`color`) lines (default true).",
                    "default": True,
                },
            },
            "required": [],
        },
    },
    {
        "name": "render_preview",
        "description": (
            "Render a Phira-faithful PNG contact sheet (up to 6 timestamps) showing golden "
            "working lines, falling notes with approach rays, classic `line.png`, and extended "
            "lines for visual critique."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "timestamps": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Up to 6 timestamps in physical seconds to render.",
                },
                "show_notes": {
                    "type": "boolean",
                    "description": "Overlay falling playable notes and approach rays (default true).",
                    "default": True,
                },
            },
            "required": ["timestamps"],
        },
    },
    {
        "name": "finish",
        "description": (
            "Finalize the choreography edit and export `chart.json` (plus `.pez` if audio exists). "
            "Rejected if edits have not passed `compile_and_check()` with `legal=True`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Concise summary of the choreography changes and visual review.",
                },
            },
            "required": ["summary"],
        },
    },
)


def _to_gemini_schema(node: object) -> object:
    """Convert JSON-Schema dict to Gemini `functionDeclarations` schema (strip `default`)."""
    if isinstance(node, dict):
        return {k: _to_gemini_schema(v) for k, v in node.items() if k != "default"}
    if isinstance(node, list):
        return [_to_gemini_schema(item) for item in node]
    return node


def _parse_arguments(arguments: dict[str, Any] | str | None) -> dict[str, Any]:
    if arguments is None:
        return {}
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        text = arguments.strip()
        if not text:
            return {}
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Tool arguments JSON must decode to an object, got {type(parsed).__name__}"
            )
        return parsed
    raise ValueError(f"Unsupported tool arguments type: {type(arguments).__name__}")


class ChoreoToolRegistry:
    """Schema exporter and safe executor for the 7 minimal choreography editing primitives."""

    def __init__(self, workspace: ChoreoWorkspace) -> None:
        self.workspace: ChoreoWorkspace = workspace

    def openai_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI Chat Completions `tools` list."""
        return [{"type": "function", "function": dict(spec)} for spec in _TOOL_DEFINITIONS]

    def gemini_tools(self) -> list[dict[str, Any]]:
        """Return Gemini native `tools` payload (`functionDeclarations`)."""
        decls = [
            {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": _to_gemini_schema(spec["parameters"]),
            }
            for spec in _TOOL_DEFINITIONS
        ]
        return [{"functionDeclarations": decls}]

    def _exec_read_file(self, args: dict[str, Any]) -> ToolResult:
        out = self.workspace.read_file(
            str(args["path"]),
            start_line=int(args.get("start_line", 1)),
            end_line=int(args.get("end_line", 120)),
        )
        return ToolResult(ok=True, output=out)

    def _exec_grep_file(self, args: dict[str, Any]) -> ToolResult:
        out = self.workspace.grep_file(
            str(args["pattern"]),
            path=str(args.get("path", "choreography.py")),
            max_matches=int(args.get("max_matches", 30)),
        )
        return ToolResult(ok=True, output=out)

    def _exec_edit_file(self, args: dict[str, Any]) -> ToolResult:
        out = self.workspace.edit_file(
            str(args["path"]),
            str(args["target"]),
            str(args["replacement"]),
        )
        return ToolResult(ok=True, output=out)

    def _exec_inspect_audio(self, args: dict[str, Any]) -> ToolResult:
        out = self.workspace.inspect_audio(
            float(args["start_s"]),
            float(args["end_s"]),
        )
        return ToolResult(ok=True, output=out)

    def _exec_compile_and_check(self, args: dict[str, Any]) -> ToolResult:
        report = self.workspace.compile_and_check(
            enable_extended=bool(args.get("enable_extended", True)),
        )
        return ToolResult(ok=bool(report.get("ok")), output=report)

    def _exec_render_preview(self, args: dict[str, Any]) -> ToolResult:
        raw_ts = args.get("timestamps")
        if not isinstance(raw_ts, list) or not raw_ts:
            return ToolResult(
                ok=False,
                output={"error": "`timestamps` must be a non-empty list of numbers in seconds."},
            )
        timestamps = [float(t) for t in raw_ts]
        preview = self.workspace.render_preview(
            timestamps,
            show_notes=bool(args.get("show_notes", True)),
        )
        return ToolResult(
            ok=True,
            output=preview.to_dict(),
            image_paths=(preview.image_path,),
        )

    def _exec_finish(self, args: dict[str, Any]) -> ToolResult:
        summary = str(args.get("summary", "")).strip()
        if not summary:
            return ToolResult(
                ok=False,
                output={"error": "`summary` must be a non-empty description of the edit."},
            )
        if not self.workspace.can_finish:
            return ToolResult(
                ok=False,
                output={
                    "error": (
                        "Cannot finish: `choreography.py` has unverified edits or failed "
                        "`compile_and_check()`. Run `compile_and_check()` and ensure "
                        "`legal=True` and `notes_preserved=True` before calling `finish`."
                    ),
                    "dirty": self.workspace.dirty,
                    "last_compile_ok": self.workspace.last_compile_ok,
                    "last_compile_legal": self.workspace.last_compile_legal,
                },
            )
        chart_path, pez_path = self.workspace.export_final()
        return ToolResult(
            ok=True,
            output={
                "finished": True,
                "summary": summary,
                "chart_path": str(chart_path),
                "pez_path": None if pez_path is None else str(pez_path),
            },
        )

    def execute(self, name: str, arguments: dict[str, Any] | str | None) -> ToolResult:
        """Execute a tool by name with JSON-safe error containment."""
        handlers = {
            "read_file": self._exec_read_file,
            "grep_file": self._exec_grep_file,
            "edit_file": self._exec_edit_file,
            "inspect_audio": self._exec_inspect_audio,
            "compile_and_check": self._exec_compile_and_check,
            "render_preview": self._exec_render_preview,
            "finish": self._exec_finish,
        }
        handler = handlers.get(name)
        if handler is None:
            return ToolResult(
                ok=False,
                output={"error": f"Unknown tool `{name}`. Allowed tools: {list(TOOL_NAMES)}"},
            )
        try:
            args = _parse_arguments(arguments)
            return handler(args)
        except WorkspaceSecurityError as exc:
            return ToolResult(ok=False, output={"error": str(exc), "error_type": "SecurityError"})
        except (KeyError, ValueError, TypeError, FileNotFoundError, json.JSONDecodeError) as exc:
            return ToolResult(
                ok=False,
                output={"error": f"{type(exc).__name__}: {exc}", "error_type": type(exc).__name__},
            )
        except Exception as exc:
            return ToolResult(
                ok=False,
                output={"error": f"{type(exc).__name__}: {exc}", "error_type": type(exc).__name__},
            )


__all__ = [
    "TOOL_NAMES",
    "ChoreoToolRegistry",
    "ToolResult",
]
