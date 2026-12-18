"""Live 6-task `《赴大荒》` Visual FSM Agent Benchmark: `deepseek-flash` vs local `LFM3-Omni-2B`.

Runs the EXACT same 6 strictly held-out `《赴大荒》` choreography editing & bug-repair tasks
as `eval_lfm3_before_after.py` using DeepSeek's native vision-multimodal model (`deepseek-flash`,
OpenAI-compatible `https://api.deepseek.com/v1`, reading `$DEEPSEEK_API_KEY` from the environment)
with `enable_vision=True` (attaching Phira-faithful `render_preview` PNG contact sheets) and full
production `SKILL.md`, then compares side-by-side against saved `Base_Q8_0` & `Stage2_DFT_RLVR_v2`
numbers in `outputs/liner_finetune_v2/eval_before_after.json`.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from beatmorph_liner.agent.fsm_agent import (
    AgentLLMConfig,
    AgentProvider,
    AgentState,
    ChoreographyFSMAgent,
    _default_urllib_transport,
)
from beatmorph_liner.agent.workspace import ChoreoWorkspace

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAG_DIR = Path("outputs/liner_rag_v3")
FUDAHUANG_DIR = Path("outputs/liner_route_b_v2/fudahuang_v3_extended")
V2_BENCHMARK_JSON = Path("outputs/liner_finetune_v2/eval_before_after.json")


def _find_fudahuang_assets() -> tuple[Path, Path | None, Path]:
    chart_p = FUDAHUANG_DIR / "chart.json"
    cand_audios = [
        Path(
            r"C:\Users\UnSultan\.gemini\antigravity\brain\fbfffd1d-7f0d-493e-b248-985f930463ff\scratch\fudahuang.mp3"
        ),
        FUDAHUANG_DIR / "audio.mp3",
    ]
    audio_p = next((p for p in cand_audios if p.is_file()), None)
    feat_p: Path | None = None
    base = Path(r"D:\otherProject\BeatMorph\data\processed")
    for manifest_name in ("charts_clean_600_v3.jsonl", "charts_clean.jsonl", "charts.jsonl"):
        mp = base / manifest_name
        if not mp.is_file():
            continue
        for ln in mp.read_text(encoding="utf-8").splitlines()[1:]:
            if "赴大荒" in ln:
                row = json.loads(ln)
                fk = row.get("feature_key")
                if fk and (base / "features" / f"{fk}.npz").is_file():
                    feat_p = base / "features" / f"{fk}.npz"
                    break
        if feat_p is not None:
            break
    if not chart_p.is_file():
        raise FileNotFoundError(f"Missing held-out chart: {chart_p}")
    if feat_p is None or not feat_p.is_file():
        raise FileNotFoundError("Could not locate held-out 《赴大荒》 MERT feature cache.")
    return chart_p, audio_p, feat_p


def run_deepseek_flash_suite(  # noqa: PLR0915
    *,
    out_dir: Path,
    model: str = "deepseek-flash",
    base_url: str = "",
    max_steps: int = 8,
    max_tokens: int = 16384,
    timeout_s: float = 240.0,
    reasoning_effort: str | None = None,
    enable_vision: bool = True,
    temperature: float = 0.1,
) -> dict[str, Any]:
    """Run all 6 held-out `《赴大荒》` FSM Agent tasks on `deepseek-flash` with live PNG vision."""
    cfg_probe = AgentLLMConfig(
        provider=AgentProvider.DEEPSEEK,
        base_url=base_url,
        model=model,
        max_steps=max_steps,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_vision=enable_vision,
        timeout_s=timeout_s,
        reasoning_effort=reasoning_effort,
    )
    if not cfg_probe.resolved_api_key():
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set in the process environment. "
            "Export `$env:DEEPSEEK_API_KEY` (or configure `BEATMORPH_AGENT_API_KEY`) before running."
        )

    fudahuang_chart, fudahuang_audio, fudahuang_feat = _find_fudahuang_assets()
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_export_dir = out_dir / "previews"
    preview_export_dir.mkdir(parents=True, exist_ok=True)
    script_export_dir = out_dir / "scripts"
    script_export_dir.mkdir(parents=True, exist_ok=True)

    def _valid_ast_and(d: Path, *patterns: str) -> bool:
        src = (d / "choreography.py").read_text(encoding="utf-8")
        try:
            ast.parse(src)
        except SyntaxError:
            return False
        return all(re.search(pat, src, flags=re.DOTALL) is not None for pat in patterns)

    anchor = (
        "    _ = context\n"
        "    # Existing decor from base_chart.json is preserved by default.\n"
        "    # Add custom choreography or surgical range replacements below."
    )
    tasks: list[tuple[str, str, str | None, Any]] = [
        (
            "edit_pivot_orbital",
            "Add a 4-spoke classic PivotRig orbital rotating 360 degrees from 45.0s to 55.0s, compile to verify, render a preview to visually check spacing, and call finish.",
            None,
            lambda d: _valid_ast_and(d, r"add_pivot_rig\s*\("),
        ),
        (
            "edit_peripheral_beams",
            "Add a brief symmetric left-right peripheral extended beam pair around 38.0s outside the central note zone, verify via compile_and_check, inspect render_preview, and finish.",
            None,
            lambda d: _valid_ast_and(d, r"add_extended_line\s*\("),
        ),
        (
            "edit_domino_replace",
            "Mute existing decor in [20.0s, 26.0s] and add a 5-line staggered classic domino cascade sweep there, verify, render a preview, and finish.",
            None,
            lambda d: _valid_ast_and(d, r"mute_existing_decor_in_range\s*\("),
        ),
        (
            "bug_dedent_canvas",
            "Fix the broken `choreography.py` (currently failing compilation with a NameError/indentation bug) so `compile_and_check` passes, then finish.",
            "    _ = context\n    hub = canvas.add_pivot_rig('FDHHub', father=0)\ncanvas.add_classic_line('FDHSpoke', father=hub, z_order=-2)",
            lambda d: _valid_ast_and(d, r"add_classic_line\s*\(\s*['\"]FDHSpoke['\"]"),
        ),
        (
            "bug_classic_color",
            "Fix the compilation error in `choreography.py` caused by calling `.color()` on a classic line by switching it to an extended line, verify, and finish.",
            (
                "    _ = context\n"
                "    beam = canvas.add_classic_line('FDHBeam', father=-1, z_order=-5)\n"
                "    beam.pose(15.0, 15.6, x=0.86 * RPE_STAGE_HALF_WIDTH, y=0.0, rot=90.0)\n"
                "    beam.color(15.0, 15.6, DEFAULT_EXTENDED_PALETTE[0], DEFAULT_EXTENDED_PALETTE[1])\n"
                "    beam.fade_pulse(15.0, hold_s=0.2, fade_out_s=0.3, peak_alpha=140.0)"
            ),
            lambda d: _valid_ast_and(d, r"add_extended_line\s*\(", r"\.color\s*\("),
        ),
        (
            "bug_syntax_paren",
            "Fix the SyntaxError in `choreography.py`, verify via `compile_and_check`, and call `finish`.",
            (
                "    _ = context\n"
                "    ln = canvas.add_classic_line('FixPillar', father=-1, z_order=-3\n"
                "    ln.pose(8.0, 14.0, x=560.0, y=0.0, rot=90.0)\n"
                "    ln.fade_pulse(8.0, hold_s=5.0, fade_out_s=0.5, peak_alpha=120.0)"
            ),
            lambda d: _valid_ast_and(d, r"add_classic_line\s*\(\s*['\"]FixPillar['\"]"),
        ),
    ]

    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    edit_calls = 0
    edit_hits = 0
    vision_frames_reviewed = 0

    with tempfile.TemporaryDirectory(prefix="bm_eval_ds_flash_") as tmp_root:
        base_ws = Path(tmp_root) / "base_fdh"
        ChoreoWorkspace.init_from_chart(
            base_ws,
            chart_path=fudahuang_chart,
            audio_path=fudahuang_audio,
            feature_path=fudahuang_feat,
            rag_dir=RAG_DIR,
        )
        for tid, instr, broken_body, check_fn in tasks:
            t0 = time.perf_counter()
            run_ws = Path(tmp_root) / tid
            shutil.copytree(base_ws, run_ws)
            if broken_body is not None:
                cp = run_ws / "choreography.py"
                cp.write_text(
                    cp.read_text(encoding="utf-8").replace(anchor, broken_body, 1),
                    encoding="utf-8",
                )
            ws = ChoreoWorkspace(run_ws)
            usage_stats: dict[str, int] = {
                "api_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "reasoning_chars": 0,
            }

            def _tracking_transport(
                url: str,
                headers: dict[str, str],
                payload: dict[str, Any],
                req_timeout_s: float,
                *,
                stats: dict[str, int] = usage_stats,
            ) -> dict[str, Any]:
                resp = _default_urllib_transport(url, headers, payload, req_timeout_s)
                stats["api_calls"] += 1
                usage = resp.get("usage") or {}
                stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                comp_det = usage.get("completion_tokens_details") or {}
                stats["reasoning_tokens"] += int(comp_det.get("reasoning_tokens") or 0)
                choices = resp.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    rc = (choices[0].get("message") or {}).get("reasoning_content") or ""
                    stats["reasoning_chars"] += len(str(rc))
                return resp

            agent = ChoreographyFSMAgent(ws, cfg_probe, transport=_tracking_transport)
            res = agent.run(instr)
            shutil.copy2(run_ws / "choreography.py", script_export_dir / f"{tid}_choreography.py")

            saved_previews: list[str] = []
            for rec in res.trace:
                if rec.tool_name == "edit_file":
                    edit_calls += 1
                    if rec.ok:
                        edit_hits += 1
                for img_p in rec.image_paths:
                    if img_p.is_file():
                        vision_frames_reviewed += 1
                        dst = preview_export_dir / f"{tid}_s{rec.step}_{img_p.name}"
                        shutil.copy2(img_p, dst)
                        saved_previews.append(str(dst))

            task_ok = (
                (res.state is AgentState.DONE) and (not res.rolled_back) and bool(check_fn(run_ws))
            )
            row = {
                "task_id": tid,
                "state": res.state.value,
                "steps": res.steps_used,
                "rolled_back": res.rolled_back,
                "task_ok": task_ok,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "error": res.error,
                "tools": [rec.tool_name for rec in res.trace],
                "summary": res.summary[:240],
                "usage": usage_stats,
                "saved_previews": saved_previews,
            }
            results.append(row)
            print(
                f"  [{tid:22s}] state={row['state']:6s} ok={task_ok!s:5s} "
                f"steps={row['steps']} ({row['elapsed_s']:.1f}s) "
                f"tok(in={usage_stats['prompt_tokens']},out={usage_stats['completion_tokens']},think={usage_stats['reasoning_tokens']}) "
                f"tools={row['tools']}",
                flush=True,
            )

    n_pass = sum(1 for r in results if r["task_ok"])
    n_no_rb = sum(1 for r in results if not r["rolled_back"])
    summary: dict[str, Any] = {
        "provider": cfg_probe.provider.value,
        "base_url": cfg_probe.resolved_base_url(),
        "model": cfg_probe.resolved_model(),
        "enable_vision": enable_vision,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "n_tasks": len(results),
        "passed": n_pass,
        "pass_rate": round(n_pass / len(results), 4),
        "zero_rollback_rate": round(n_no_rb / len(results), 4),
        "edit_exact_match_rate": round(edit_hits / max(1, edit_calls), 4),
        "edit_calls": edit_calls,
        "edit_hits": edit_hits,
        "vision_previews_attached": vision_frames_reviewed,
        "mean_steps": round(sum(r["steps"] for r in results) / len(results), 2),
        "details": results,
    }

    comparison: dict[str, Any] = {"deepseek_flash_full_skill_vision": summary}
    if V2_BENCHMARK_JSON.is_file():
        v2 = json.loads(V2_BENCHMARK_JSON.read_text(encoding="utf-8"))
        for arm in ("Base_Q8_0", "Stage1_DFT", "Stage2_DFT_RLVR"):
            if arm in v2:
                comparison[f"lfm3_{arm}_full_skill"] = {
                    k: v2[arm]["fsm_agent_full_skill"][k]
                    for k in (
                        "passed",
                        "n_tasks",
                        "pass_rate",
                        "zero_rollback_rate",
                        "edit_exact_match_rate",
                        "mean_steps",
                    )
                }
                comparison[f"lfm3_{arm}_compact"] = {
                    k: v2[arm]["fsm_agent_compact"][k]
                    for k in (
                        "passed",
                        "n_tasks",
                        "pass_rate",
                        "zero_rollback_rate",
                        "edit_exact_match_rate",
                        "mean_steps",
                    )
                }

    out_json = out_dir / "eval_deepseek_flash_vs_lfm3.json"
    out_json.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[DeepSeek Flash Summary] pass={n_pass}/{len(results)} ({summary['pass_rate']:.1%}), "
        f"edit_hit={edit_hits}/{edit_calls} ({summary['edit_exact_match_rate']:.1%}), "
        f"no_rollback={summary['zero_rollback_rate']:.1%}, vision_previews={vision_frames_reviewed}, "
        f"mean_steps={summary['mean_steps']} -> {out_json}",
        flush=True,
    )
    return comparison


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run live 6-task 《赴大荒》 Visual FSM Agent benchmark on deepseek-flash"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/liner_eval_deepseek_flash"))
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument("--base-url", type=str, default=os.environ.get("DEEPSEEK_BASE_URL", ""))
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--timeout-s", type=float, default=240.0)
    parser.add_argument("--reasoning-effort", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--no-vision", action="store_true", default=False)
    args = parser.parse_args()

    run_deepseek_flash_suite(
        out_dir=args.out_dir,
        model=args.model,
        base_url=args.base_url,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
        reasoning_effort=args.reasoning_effort,
        enable_vision=not args.no_vision,
        temperature=args.temperature,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
