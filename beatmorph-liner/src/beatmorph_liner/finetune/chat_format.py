"""LFM3-Omni chat-template formatting, multi-turn assistant label masking, and tool parsing.

Matches `LiquidAI/LFM3-Omni-2B/chat_template.jinja` verbatim:
- Assistant turns begin with `<|im_start|>assistant\n<think></think>` (or `<think>...</think>`)
  and end with `<|im_end|>`.
- Native LFM3 tool calls use:
      <tool_call>
      <function=NAME>
      <parameter=KEY>
      VALUE
      </parameter>
      </function>
      </tool_call>
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL)
_FUNC_BLOCK_RE = re.compile(r"<function=([A-Za-z0-9_.\-]+)>\s*(.*?)\s*</function>", flags=re.DOTALL)
_PARAM_BLOCK_RE = re.compile(
    r"<parameter=([A-Za-z0-9_.\-]+)>\n?(.*?)\n?</parameter>", flags=re.DOTALL
)


@dataclass(frozen=True, slots=True)
class ParsedLFM3ToolCall:
    """One tool invocation decoded from LFM3's native XML-style `<tool_call>` syntax."""

    name: str
    arguments: dict[str, Any]


def _coerce_param_value(raw_val: str) -> Any:  # noqa: ANN401
    """Parse JSON scalars/lists/dicts cleanly while keeping multi-line code strings verbatim."""
    stripped = raw_val.strip()
    if stripped in ("true", "false", "null"):
        return json.loads(stripped)
    if stripped and stripped[0] in "[{":
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw_val
    if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", stripped):
        try:
            return int(stripped) if "." not in stripped else float(stripped)
        except ValueError:
            return raw_val
    return raw_val


def parse_lfm3_tool_calls(text: str) -> list[ParsedLFM3ToolCall]:
    """Parse native LFM3 `<tool_call><function=...><parameter=...>` blocks from assistant text."""
    calls: list[ParsedLFM3ToolCall] = []
    for block in _TOOL_CALL_BLOCK_RE.findall(text):
        for fn_name, fn_body in _FUNC_BLOCK_RE.findall(block):
            args: dict[str, Any] = {}
            for p_name, p_val in _PARAM_BLOCK_RE.findall(fn_body):
                args[p_name] = _coerce_param_value(p_val)
            calls.append(ParsedLFM3ToolCall(name=fn_name.strip(), arguments=args))
    return calls


def format_lfm3_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Format one tool call into exact LFM3 Jinja template syntax."""
    lines = ["<tool_call>", f"<function={name}>"]
    for key, val in arguments.items():
        if isinstance(val, str):
            rendered = val
        elif isinstance(val, bool):
            rendered = "true" if val else "false"
        elif val is None:
            rendered = "null"
        elif isinstance(val, (dict, list)):
            rendered = json.dumps(val, ensure_ascii=False)
        else:
            rendered = str(val)
        lines.append(f"<parameter={key}>")
        lines.append(rendered)
        lines.append("</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)


def _find_subsequence_positions(seq: Sequence[int], sub: Sequence[int]) -> list[int]:
    n_sub = len(sub)
    if n_sub == 0 or len(seq) < n_sub:
        return []
    hits: list[int] = []
    sub_list = list(sub)
    seq_list = list(seq)
    for i in range(len(seq_list) - n_sub + 1):
        if seq_list[i : i + n_sub] == sub_list:
            hits.append(i)
    return hits


def build_multiturn_assistant_labels(
    input_ids: Tensor,
    attention_mask: Tensor | None,
    *,
    assistant_header_ids: Sequence[int],
    end_turn_ids: Sequence[int],
    ignore_index: int = -100,
    supervise_last_turn_only: bool = False,
) -> Tensor:
    """Mask every token except assistant reply spans (including closing `<|im_end|>`).

    Works identically for single-turn Director JSON examples and multi-turn FSM agent
    conversations (unmasking every assistant tool-call/reply turn while masking system,
    user, audio/vision placeholders, and `<tool_response>` turns).
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids (B, T), got {tuple(input_ids.shape)}")
    labels = torch.full_like(input_ids, ignore_index)
    header_len = len(assistant_header_ids)
    end_len = len(end_turn_ids)
    if header_len == 0 or end_len == 0:
        raise ValueError("assistant_header_ids and end_turn_ids must be non-empty")

    for row_idx in range(input_ids.shape[0]):
        row_ids = input_ids[row_idx].tolist()
        starts = _find_subsequence_positions(row_ids, assistant_header_ids)
        if not starts:
            continue
        if supervise_last_turn_only:
            starts = [starts[-1]]
        end_hits = _find_subsequence_positions(row_ids, end_turn_ids)
        for st in starts:
            content_start = st + header_len
            # Locate the first `<|im_end|>` token after content_start
            next_ends = [pos for pos in end_hits if pos >= content_start]
            span_end = next_ends[0] + end_len if next_ends else len(row_ids)
            if content_start < span_end:
                labels[row_idx, content_start:span_end] = input_ids[row_idx, content_start:span_end]

    if attention_mask is not None:
        labels[attention_mask == 0] = ignore_index
    return labels


def resolve_lfm3_turn_markers(tokenizer: Any) -> tuple[list[int], list[int]]:  # noqa: ANN401
    """Resolve exact token-id markers for LFM3 assistant start and end turns."""
    header_with_empty_think = tokenizer.encode(
        "<|im_start|>assistant\n<think></think>", add_special_tokens=False
    )
    end_marker = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if not header_with_empty_think or not end_marker:
        raise RuntimeError("Tokenizer failed to encode LFM3 assistant turn markers")
    return list(header_with_empty_think), list(end_marker)


__all__ = [
    "ParsedLFM3ToolCall",
    "build_multiturn_assistant_labels",
    "format_lfm3_tool_call",
    "parse_lfm3_tool_calls",
    "resolve_lfm3_turn_markers",
]
