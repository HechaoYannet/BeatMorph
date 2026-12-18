"""Strictly blind verifiable rewards (RLVR) & GiGPO multi-turn credit assignment.

CHINESE WALL GUARANTEE:
    This module NEVER imports `beatmorph_liner.eval` or `beatmorph_liner.st_jefield`.
    All rewards are strictly verifiable structural, syntactic, sandbox-execution,
    prompt-adherence, and hard-physics invariants so blind `LinerEval v3.3` remains
    an uncontaminated held-out benchmark.

Three verifiable reward suites:
1. `score_director_completion`: Compact Omni Director JSON validity, catalog legality,
   calm-vs-climax variety, prompt steering obedience, and plan expansion sanity.
2. `score_python_code_completion`: Isolated subprocess Python AST + unit-test execution.
3. `score_fsm_agent_turn` / `score_fsm_agent_episode` + `compute_gigpo_advantages`:
   Multi-turn ChoreographyFSMAgent protocol, exact `edit_file` patch success, subprocess
   `compile_and_check` pass, programmatic edit verification, and GiGPO anchor-state
   step-level credit assignment (Feng et al., NeurIPS 2025, arXiv:2505.10978).
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beatmorph_liner.route_b.omni_director import NAMED_THEME_PALETTES
from beatmorph_liner.route_b.scene_ir import (
    ClassicSceneOp,
    ExtendedAccentOp,
    ExtendedPlacementPhase,
    PeripheralZone,
    RagMotifMatch,
    TemporalSymmetryMode,
    WorkStageOverride,
)
from beatmorph_liner.route_b.schema import GlobalControlSheet, StageArchetype

_VALID_CLASSIC_OPS: frozenset[str] = frozenset(
    op.value for op in ClassicSceneOp if op is not ClassicSceneOp.PARAMETRIC_EXPR
)
_VALID_EXTENDED_OPS: frozenset[str] = frozenset(
    op.value for op in ExtendedAccentOp if op is not ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR
)
_VALID_ZONES: frozenset[str] = frozenset(z.value for z in PeripheralZone)
_VALID_SYMS: frozenset[str] = frozenset(s.value for s in TemporalSymmetryMode)
_VALID_WORK_MODES: frozenset[str] = frozenset(m.value for m in WorkStageOverride)
_VALID_PALETTES: frozenset[str] = frozenset(NAMED_THEME_PALETTES.keys())
_ALL_ARCHETYPES: frozenset[str] = frozenset(a.value for a in StageArchetype)

_CALM_ARCHS: frozenset[str] = frozenset({"S0_NegativeSpace", "S4_FramedCalm"})
_CLIMAX_ARCHS: frozenset[str] = frozenset({"S1_SymClimax", "S3_KineticBurst"})

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n([\s\S]*?)```", flags=re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n?([\s\S]*?)```", flags=re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class VerifiableReward:
    """Decomposed scalar reward plus human-auditable sub-checks."""

    total: float
    passed: bool
    components: dict[str, float]
    notes: str = ""


def _extract_json_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Return `(parsed_dict, was_pure_raw_json)`."""
    stripped = text.strip()
    if not stripped:
        return None, False
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, True
    except json.JSONDecodeError:
        pass
    for m in _JSON_FENCE_RE.finditer(stripped):
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj, False
        except json.JSONDecodeError:
            continue
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last > first:
        try:
            obj = json.loads(stripped[first : last + 1])
            if isinstance(obj, dict):
                return obj, False
        except json.JSONDecodeError:
            return None, False
    return None, False


def _prompt_requests_disable_extended(prompt: str) -> bool:
    low = prompt.lower()
    cues = (
        "disable extended",
        "no extended",
        "without extended",
        "pure classic",
        "classic only",
        "禁用扩展",
        "关闭扩展",
        "纯经典",
        "不要扩展",
        "minimalist",
        "极简",
    )
    return any(tok in low for tok in cues)


def score_director_completion(  # noqa: PLR0912, PLR0915
    completion_text: str,
    *,
    control_sheet: GlobalControlSheet,
    extended_windows: Sequence[tuple[int, ExtendedPlacementPhase, float, float]] = (),
    rag_matches: Sequence[RagMotifMatch] = (),
    user_prompt: str = "",
    enable_extended: bool = True,
) -> VerifiableReward:
    """Score one compact Omni Director JSON completion with strictly blind verifiable rules."""
    data, is_raw_json = _extract_json_object(completion_text)
    if data is None:
        return VerifiableReward(
            total=-0.60,
            passed=False,
            components={"json_valid": -0.60},
            notes="unparseable JSON",
        )

    comps: dict[str, float] = {}
    comps["json_valid"] = 0.22 if is_raw_json else 0.10

    # 1. Artistic concept (non-empty, not placeholder text)
    concept = str(data.get("artistic_concept") or "").strip()
    has_placeholder = (
        "<" in completion_text and ">" in completion_text and "<classic_op>" in completion_text
    )
    if concept and not has_placeholder and len(concept) >= 12:
        comps["concept"] = 0.08
    else:
        comps["concept"] = -0.15 if has_placeholder else 0.0

    # 2. Palette & intensity validity
    pal = str(data.get("palette_name") or "").strip().lower()
    comps["palette"] = 0.06 if pal in _VALID_PALETTES else 0.0
    try:
        iscale = float(data.get("intensity_scale", 1.0))
        comps["intensity"] = 0.04 if 0.55 <= iscale <= 1.35 else -0.05
    except (TypeError, ValueError):
        comps["intensity"] = -0.05

    # 3. archetype_classic_ops coverage, catalog validity & calm-vs-climax contrast
    arch_ops_raw = data.get("archetype_classic_ops")
    valid_arch_ops: dict[str, str] = {}
    if isinstance(arch_ops_raw, dict):
        for k, v in arch_ops_raw.items():
            if k in _ALL_ARCHETYPES and isinstance(v, str) and v in _VALID_CLASSIC_OPS:
                valid_arch_ops[k] = v
    coverage_ratio = len(valid_arch_ops) / float(len(_ALL_ARCHETYPES))
    comps["arch_coverage"] = round(0.22 * coverage_ratio, 4)

    distinct_ops = len(set(valid_arch_ops.values()))
    calm_set = {valid_arch_ops[k] for k in _CALM_ARCHS if k in valid_arch_ops}
    climax_set = {valid_arch_ops[k] for k in _CLIMAX_ARCHS if k in valid_arch_ops}
    if distinct_ops >= 4 and calm_set and climax_set and calm_set.isdisjoint(climax_set):
        comps["contrast_variety"] = 0.16
    elif distinct_ops >= 3:
        comps["contrast_variety"] = 0.08
    else:
        comps["contrast_variety"] = -0.10

    # 4. archetype_work_modes validity
    work_raw = data.get("archetype_work_modes")
    if isinstance(work_raw, dict) and work_raw:
        n_valid_work = sum(
            1 for k, v in work_raw.items() if k in _ALL_ARCHETYPES and str(v) in _VALID_WORK_MODES
        )
        comps["work_modes"] = round(0.06 * (n_valid_work / max(1, len(work_raw))), 4)
    else:
        comps["work_modes"] = 0.0

    # 5. Highlight RAG picks validity (real sec_ids and real rag_ids from prompt)
    valid_sec_ids = {s.section_id for s in control_sheet.sections}
    valid_rag_ids = {m.motif.motif_id for m in rag_matches}
    picks_raw = data.get("highlight_rag_picks")
    if valid_rag_ids:
        if isinstance(picks_raw, list) and picks_raw:
            good_picks = 0
            bad_picks = 0
            for item in picks_raw:
                if not isinstance(item, dict):
                    bad_picks += 1
                    continue
                try:
                    sid = int(item.get("sec_id", -999))
                except (TypeError, ValueError):
                    bad_picks += 1
                    continue
                rid = str(item.get("rag_id") or "")
                if sid in valid_sec_ids and rid in valid_rag_ids:
                    good_picks += 1
                else:
                    bad_picks += 1
            if good_picks >= 2 and bad_picks == 0:
                comps["rag_grounding"] = 0.10
            elif good_picks >= 1:
                comps["rag_grounding"] = 0.04 - 0.03 * bad_picks
            else:
                comps["rag_grounding"] = -0.08
        else:
            comps["rag_grounding"] = -0.04
    else:
        comps["rag_grounding"] = 0.05

    # 6. Extended track schema + prompt steering obedience
    wants_off = (not enable_extended) or _prompt_requests_disable_extended(user_prompt)
    llm_ext = data.get("enable_extended")
    if wants_off:
        comps["extended_obedience"] = 0.16 if (llm_ext is False) else -0.25
    else:
        ext_style = data.get("extended_style")
        ext_ok = isinstance(llm_ext, bool) and llm_ext is True
        if isinstance(ext_style, dict):
            fields_ok = (
                str(ext_style.get("rest_op") or "") in _VALID_EXTENDED_OPS
                and str(ext_style.get("rest_zone") or "") in _VALID_ZONES
                and str(ext_style.get("rest_sym") or "") in _VALID_SYMS
                and str(ext_style.get("rise_op") or "") in _VALID_EXTENDED_OPS
                and str(ext_style.get("rise_zone") or "") in _VALID_ZONES
                and str(ext_style.get("rise_sym") or "") in _VALID_SYMS
            )
            comps["extended_obedience"] = (
                0.16 if (ext_ok and fields_ok) else (0.06 if ext_ok else -0.08)
            )
        else:
            comps["extended_obedience"] = 0.04 if (ext_ok or not extended_windows) else -0.08

    # 7. Prompt palette steering check (if user explicitly named a valid palette)
    low_prompt = user_prompt.lower()
    for p_name in _VALID_PALETTES:
        if p_name in low_prompt:
            comps["prompt_palette_match"] = 0.10 if pal == p_name else -0.10
            break

    total = round(sum(comps.values()), 4)
    passed = is_raw_json and coverage_ratio >= 0.75 and total >= 0.55 and not has_placeholder
    return VerifiableReward(total=total, passed=passed, components=comps)


def extract_python_code(text: str) -> str:
    """Extract Python source from markdown code fence or return raw text."""
    matches = _CODE_FENCE_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


def score_python_code_completion(
    completion_text: str,
    *,
    test_code: str,
    timeout_s: float = 5.0,
) -> VerifiableReward:
    """Execute generated Python code against unit tests in an isolated subprocess sandbox."""
    code = extract_python_code(completion_text)
    if not code:
        return VerifiableReward(
            total=-0.60, passed=False, components={"empty": -0.60}, notes="empty code"
        )
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return VerifiableReward(
            total=-0.50,
            passed=False,
            components={"syntax": -0.50},
            notes=f"SyntaxError: {exc.msg}",
        )

    combined = f"{code}\n\n# --- VERIFIER TESTS ---\n{test_code}\n"
    with tempfile.TemporaryDirectory(prefix="bm_rlvr_py_") as tmpdir:
        script_path = Path(tmpdir) / "solution_test.py"
        script_path.write_text(combined, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return VerifiableReward(
                total=-0.30,
                passed=False,
                components={"syntax": 0.15, "timeout": -0.45},
                notes="execution timeout",
            )

    if proc.returncode == 0:
        return VerifiableReward(
            total=1.0,
            passed=True,
            components={"syntax": 0.20, "tests_pass": 0.80},
            notes="all tests passed",
        )
    err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    reason = err_tail[-1][:180] if err_tail else f"exit={proc.returncode}"
    return VerifiableReward(
        total=0.05,
        passed=False,
        components={"syntax": 0.20, "tests_fail": -0.15},
        notes=reason,
    )


@dataclass(frozen=True, slots=True)
class FSMTurnOutcome:
    """Verifiable outcome of one assistant turn inside a ChoreographyFSMAgent rollout."""

    turn_index: int
    anchor_state: str
    tool_name: str | None
    parsed_ok: bool
    tool_ok: bool
    is_duplicate: bool
    compile_legal: bool | None = None
    step_reward: float = 0.0


@dataclass(frozen=True, slots=True)
class FSMEpisodeOutcome:
    """Verifiable episode outcome for one multi-turn ChoreographyFSMAgent trajectory."""

    prompt_id: str
    turns: tuple[FSMTurnOutcome, ...]
    episode_reward: float
    passed: bool
    final_state: str


def score_fsm_agent_turn(  # noqa: PLR0912
    *,
    turn_index: int,
    anchor_state: str,
    tool_name: str | None,
    allowed_tools: frozenset[str],
    tool_ok: bool,
    is_duplicate: bool,
    compile_legal: bool | None = None,
) -> FSMTurnOutcome:
    """Compute micro step-level verifiable reward for one FSM agent turn."""
    if tool_name is None or tool_name not in allowed_tools:
        return FSMTurnOutcome(
            turn_index=turn_index,
            anchor_state=anchor_state,
            tool_name=tool_name,
            parsed_ok=False,
            tool_ok=False,
            is_duplicate=is_duplicate,
            compile_legal=compile_legal,
            step_reward=-0.45,
        )

    reward = 0.05
    if is_duplicate:
        reward -= 0.40
    if tool_name == "edit_file":
        reward += 0.40 if tool_ok else -0.35
    elif tool_name == "compile_and_check":
        if tool_ok and compile_legal:
            reward += 0.50
        else:
            reward -= 0.20
    elif tool_name == "finish":
        if tool_ok:
            reward += 0.65 if anchor_state in ("VERIFY", "VISUAL_REVIEW") else 0.45
        else:
            reward -= 0.30
    elif tool_name in ("read_file", "grep_file", "inspect_audio"):
        # Reward initial inspection only; penalize redundant read spam after EDIT/VERIFY
        if anchor_state in ("INIT", "INSPECT") and not is_duplicate:
            reward += 0.08 if tool_ok else -0.15
        else:
            reward -= 0.25
    else:
        reward += 0.10 if tool_ok else -0.15

    return FSMTurnOutcome(
        turn_index=turn_index,
        anchor_state=anchor_state,
        tool_name=tool_name,
        parsed_ok=True,
        tool_ok=tool_ok,
        is_duplicate=is_duplicate,
        compile_legal=compile_legal,
        step_reward=round(reward, 4),
    )


def score_fsm_agent_episode(
    *,
    prompt_id: str,
    turns: Sequence[FSMTurnOutcome],
    final_state: str,
    last_compile_report: dict[str, Any] | None,
    rolled_back: bool,
    task_check_fn: Callable[[], bool] | None = None,
    max_efficient_steps: int = 5,
) -> FSMEpisodeOutcome:
    """Compute macro episode verifiable reward for a complete FSM choreography rollout."""
    total = 0.0
    compiled_ok = bool(
        last_compile_report
        and last_compile_report.get("legal")
        and last_compile_report.get("notes_preserved")
    )
    if compiled_ok:
        total += 0.45
        if int(last_compile_report.get("close_ray_crossings", 0) or 0) == 0:
            total += 0.10
    else:
        total -= 0.30

    task_passed = True
    if task_check_fn is not None:
        try:
            task_passed = bool(task_check_fn())
        except Exception:
            task_passed = False
        total += 0.35 if task_passed else -0.15

    if final_state == "DONE" and not rolled_back:
        total += 0.15
    elif rolled_back:
        total -= 0.25

    if len(turns) <= max_efficient_steps and final_state == "DONE":
        total += 0.05
    elif len(turns) > max_efficient_steps + 3:
        total -= 0.10

    passed = compiled_ok and task_passed and final_state == "DONE" and not rolled_back
    return FSMEpisodeOutcome(
        prompt_id=prompt_id,
        turns=tuple(turns),
        episode_reward=round(total, 4),
        passed=passed,
        final_state=final_state,
    )


def compute_gigpo_advantages(
    episodes: Sequence[FSMEpisodeOutcome],
    *,
    episode_weight: float = 0.65,
) -> list[list[float]]:
    """Compute GiGPO (NeurIPS 2025) hierarchical episode + anchor-state step advantages.

    Groups episodes by `prompt_id` for macro Dr.GRPO advantages `A_ep = R_ep - mean(R_ep)`,
    and groups turns sharing `(prompt_id, anchor_state)` for micro step-level advantages
    `A_step = r_t - mean(r_anchor)`. Returns per-episode, per-turn fused advantages.
    """
    ep_groups: dict[str, list[float]] = defaultdict(list)
    step_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for ep in episodes:
        ep_groups[ep.prompt_id].append(ep.episode_reward)
        for turn in ep.turns:
            step_groups[(ep.prompt_id, turn.anchor_state)].append(turn.step_reward)

    ep_means = {pid: sum(vals) / len(vals) for pid, vals in ep_groups.items()}
    step_means = {key: sum(vals) / len(vals) for key, vals in step_groups.items()}

    out: list[list[float]] = []
    w_ep = float(episode_weight)
    w_step = 1.0 - w_ep
    for ep in episodes:
        a_ep = ep.episode_reward - ep_means[ep.prompt_id]
        turn_advs: list[float] = []
        for turn in ep.turns:
            a_step = turn.step_reward - step_means[(ep.prompt_id, turn.anchor_state)]
            turn_advs.append(round(w_ep * a_ep + w_step * a_step, 6))
        out.append(turn_advs)
    return out


__all__ = [
    "FSMEpisodeOutcome",
    "FSMTurnOutcome",
    "VerifiableReward",
    "compute_gigpo_advantages",
    "extract_python_code",
    "score_director_completion",
    "score_fsm_agent_episode",
    "score_fsm_agent_turn",
    "score_python_code_completion",
]
