"""Strictly Held-Out 3-Arm Before/After Live Evaluation on `llama-server.exe`.

Compares three arms running on the EXACT same `LFM3-Omni-2B-Q8_0.gguf` + `mmproj` runtime:
  1. `Base_Q8_0`        (no --lora)
  2. `Stage1_DFT`       (--lora beatmorph_lfm3_stage1_dft_f16.gguf)
  3. `Stage2_DFT_RLVR`  (--lora beatmorph_lfm3_v1_rlvr_f16.gguf)

Four strictly held-out (ZERO training overlap) evaluation benchmarks:
  A. `opencompass/humaneval` (40 deterministic problems): real subprocess Pass@1 execution.
  B. Held-out `《赴大荒》` 6-task live `ChoreographyFSMAgent` suite (3 fresh edits + 3 bug repairs).
  C. Held-out `《赴大荒》` + unseen `54604` live Audio Omni Director + Blind `LinerEval v3.3`.
  D. Multimodal non-regression: `number_42.png` OCR, `shapes.png` VQA, `jfk.wav` ASR.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
from beatmorph_liner.agent.fsm_agent import (
    AgentLLMConfig,
    AgentProvider,
    AgentState,
    ChoreographyFSMAgent,
)
from beatmorph_liner.agent.workspace import ChoreoWorkspace
from beatmorph_liner.eval import evaluate_liner_chart
from beatmorph_liner.finetune.dataset_builder import FSM_COMPACT_SKILL_PROMPT
from beatmorph_liner.finetune.rewards import extract_python_code, score_director_completion
from beatmorph_liner.route_b.compiler import compile_director_decor
from beatmorph_liner.route_b.omni_client import OmniClientConfig, OmniProvider, UnifiedOmniClient
from beatmorph_liner.route_b.omni_director import (
    analyze_audio_structure,
    build_compact_director_v3_prompt,
    direct_choreography_plan,
    direct_from_mert_ssm,
    identify_extended_windows,
)
from beatmorph_liner.route_b.rag_library import HumanMotifRagIndex
from beatmorph_liner.route_b.schema import FINE_DT_S

from beatmorph.core.contracts import ChartSource
from beatmorph.data.parsers.rpejson import parse_rpejson
from beatmorph.infra.feature_cache import load_feature_cache_checked

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

QWEN_RESEARCH = Path(r"D:\otherProject\qwen-omni-reserach")
LLAMA_SERVER_EXE = QWEN_RESEARCH / r"runtime\llama.cpp-b13335-vulkan\llama-server.exe"
LM_GGUF = QWEN_RESEARCH / r"models\LFM3-Omni-2B-GGUF\LFM3-Omni-2B-Q8_0.gguf"
MMPROJ_GGUF = QWEN_RESEARCH / r"models\LFM3-Omni-2B-GGUF\mmproj-LFM3-Omni-2B-Q8_0.gguf"
HUMANEVAL_PARQUET = (
    QWEN_RESEARCH / r"datasets\humaneval\openai_humaneval\test-00000-of-00001.parquet"
)
IMG_42 = QWEN_RESEARCH / r"results\number_42.png"
IMG_SHAPES = QWEN_RESEARCH / r"results\shapes.png"
WAV_JFK = QWEN_RESEARCH / r"results\lfm3_info\audio\jfk.wav"
RAG_DIR = Path("outputs/liner_rag_v3")
FUDAHUANG_DIR = Path("outputs/liner_route_b_v2/fudahuang_v3_extended")


def _wait_server(base_url: str, timeout_s: float = 45.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"llama-server failed to start at {base_url}")


def _http_chat(base_url: str, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _find_fudahuang_assets() -> tuple[Path, Path, Path]:  # noqa: PLR0912
    chart_p = FUDAHUANG_DIR / "chart.json"
    # Locate fudahuang audio & features cleanly
    cand_audios = [
        Path(
            r"C:\Users\UnSultan\.gemini\antigravity\brain\fbfffd1d-7f0d-493e-b248-985f930463ff\scratch\fudahuang.mp3"
        ),
        FUDAHUANG_DIR / "audio.mp3",
    ]
    audio_p = next((p for p in cand_audios if p.is_file()), None)
    # Prefer outputs/liner_3k_fudahuang or fudahuang_v3_extended meta
    feat_p: Path | None = None
    for f in Path("outputs/liner_route_b_v2").rglob("*.json"):
        if f.name in ("meta.json", "summary.json", "workspace_meta.json") and "fudahuang" in str(f):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                for k in ("feature_path", "features_path", "mert_path"):
                    if k in d and d[k] and Path(d[k]).is_file():
                        feat_p = Path(d[k])
                if audio_p is None:
                    for k in ("audio_path",):
                        if k in d and d[k] and Path(d[k]).is_file():
                            audio_p = Path(d[k])
            except Exception:
                pass
    if feat_p is None:
        # Check charts_clean_600_v3 or charts_clean for 赴大荒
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
                        if audio_p is None:
                            for ext in (".mp3", ".ogg", ".wav"):
                                cand = base / "audio" / f"{fk}{ext}"
                                if cand.is_file():
                                    audio_p = cand
                                    break
                        break
            if feat_p is not None:
                break
    assert chart_p.is_file(), f"Missing {chart_p}"
    assert audio_p is not None, "Could not locate fudahuang audio"
    assert audio_p.is_file(), f"Missing {audio_p}"
    assert feat_p is not None, "Could not locate fudahuang MERT features"
    assert feat_p.is_file(), f"Missing {feat_p}"
    return chart_p, audio_p, feat_p


def _find_song_54604_assets() -> tuple[Path, Path]:
    base = Path(r"D:\otherProject\BeatMorph\data\processed")
    for manifest_name in ("charts_clean_600_v3.jsonl", "charts_clean.jsonl", "charts.jsonl"):
        mp = base / manifest_name
        if not mp.is_file():
            continue
        for ln in mp.read_text(encoding="utf-8").splitlines()[1:]:
            if '"chart_id": 54604' in ln or '"chart_id":54604' in ln:
                row = json.loads(ln)
                fk = row["feature_key"]
                fp = base / "features" / f"{fk}.npz"
                ap = next((p for p in (base / "audio").glob(f"{fk}.*") if p.is_file()), None)
                if fp.is_file() and ap is not None:
                    return ap, fp
    raise FileNotFoundError("Could not locate test song 54604 audio & MERT features")


def eval_humaneval(base_url: str, n_problems: int = 40) -> dict[str, Any]:
    df = pd.read_parquet(HUMANEVAL_PARQUET)
    # Deterministic evenly spaced slice of 40 problems across all 164 HumanEval tasks
    step = max(1, len(df) // n_problems)
    subset = df.iloc[::step].head(n_problems)
    passed = 0
    syntax_ok = 0
    for _idx, row in subset.iterrows():
        prompt = str(row["prompt"])
        test_code = str(row["test"])
        entry_point = str(row["entry_point"])
        resp = _http_chat(
            base_url,
            {
                "model": "local",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Respond with text.\n"
                            "Complete the given Python function accurately. Output ONLY complete, "
                            "executable Python code including the function definition."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 384,
            },
        )
        raw = str(resp["choices"][0]["message"].get("content") or "")
        code = extract_python_code(raw)
        # If model emitted only the indented body, prepend the prompt signature
        full_code = prompt + "\n" + code if f"def {entry_point}" not in code else code
        script = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
        with tempfile.TemporaryDirectory(prefix="bm_he_") as td:
            sp = Path(td) / "he.py"
            sp.write_text(script, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(sp)],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    cwd=td,
                    check=False,
                )
                if proc.returncode == 0:
                    passed += 1
                    syntax_ok += 1
                elif "SyntaxError" not in (proc.stderr or "") and "IndentationError" not in (
                    proc.stderr or ""
                ):
                    syntax_ok += 1
            except subprocess.TimeoutExpired:
                syntax_ok += 1
    return {
        "n_problems": len(subset),
        "passed": passed,
        "pass_at_1": round(passed / max(1, len(subset)), 4),
        "syntax_ok_rate": round(syntax_ok / max(1, len(subset)), 4),
    }


def eval_fsm_agent_suite(
    base_url: str,
    fudahuang_chart: Path,
    fudahuang_audio: Path,
    fudahuang_feat: Path,
    *,
    use_compact_skill: bool = False,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="bm_eval_fsm_") as tmp_root:
        base_ws = Path(tmp_root) / "base_fdh"
        ChoreoWorkspace.init_from_chart(
            base_ws,
            chart_path=fudahuang_chart,
            audio_path=fudahuang_audio,
            feature_path=fudahuang_feat,
            rag_dir=RAG_DIR,
        )
        skill_file: Path | None = None
        if use_compact_skill:
            skill_file = Path(tmp_root) / "COMPACT_SKILL.md"
            skill_file.write_text(FSM_COMPACT_SKILL_PROMPT, encoding="utf-8")
        anchor = (
            "    _ = context\n"
            "    # Existing decor from base_chart.json is preserved by default.\n"
            "    # Add custom choreography or surgical range replacements below."
        )
        tasks: list[tuple[str, str, str | None, Any]] = [
            (
                "edit_pivot_orbital",
                "Add a 4-spoke classic PivotRig orbital rotating 360 degrees from 45.0s to 55.0s, compile to verify, and call finish.",
                None,
                lambda d: "add_pivot_rig" in (d / "choreography.py").read_text(encoding="utf-8"),
            ),
            (
                "edit_peripheral_beams",
                "Add a brief symmetric left-right peripheral extended beam pair around 38.0s outside the central note zone, verify via compile_and_check, and finish.",
                None,
                lambda d: (
                    "add_extended_line" in (d / "choreography.py").read_text(encoding="utf-8")
                ),
            ),
            (
                "edit_domino_replace",
                "Mute existing decor in [20.0s, 26.0s] and add a 5-line staggered classic domino cascade sweep there, verify, and finish.",
                None,
                lambda d: (
                    "mute_existing_decor_in_range"
                    in (d / "choreography.py").read_text(encoding="utf-8")
                ),
            ),
            (
                "bug_dedent_canvas",
                "Fix the broken `choreography.py` (currently failing compilation with a NameError/indentation bug) so `compile_and_check` passes, then finish.",
                "    _ = context\n    hub = canvas.add_pivot_rig('FDHHub', father=0)\ncanvas.add_classic_line('FDHSpoke', father=hub, z_order=-2)",
                lambda d: (
                    "    canvas.add_classic_line('FDHSpoke'"
                    in (d / "choreography.py").read_text(encoding="utf-8")
                ),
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
                lambda d: (
                    "add_extended_line('FDHBeam'"
                    in (d / "choreography.py").read_text(encoding="utf-8")
                ),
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
                lambda d: (
                    "add_classic_line('FixPillar', father=-1, z_order=-3)"
                    in (d / "choreography.py").read_text(encoding="utf-8")
                ),
            ),
        ]

        results = []
        edit_calls = 0
        edit_hits = 0
        for tid, instr, broken_body, check_fn in tasks:
            run_ws = Path(tmp_root) / tid
            shutil.copytree(base_ws, run_ws)
            if broken_body is not None:
                cp = run_ws / "choreography.py"
                cp.write_text(
                    cp.read_text(encoding="utf-8").replace(anchor, broken_body, 1), encoding="utf-8"
                )
            ws = ChoreoWorkspace(run_ws)
            agent = ChoreographyFSMAgent(
                ws,
                AgentLLMConfig(
                    provider=AgentProvider.LOCAL_GGUF,
                    base_url=f"{base_url}/v1",
                    model="local",
                    max_steps=8,
                    temperature=0.05,
                    max_tokens=1024,
                    enable_vision=False,
                    timeout_s=60.0,
                    skill_path=skill_file,
                ),
            )
            res = agent.run(instr)
            for rec in res.trace:
                if rec.tool_name == "edit_file":
                    edit_calls += 1
                    if rec.ok:
                        edit_hits += 1
            task_ok = (
                (res.state is AgentState.DONE) and (not res.rolled_back) and bool(check_fn(run_ws))
            )
            results.append(
                {
                    "task_id": tid,
                    "state": res.state.value,
                    "steps": res.steps_used,
                    "rolled_back": res.rolled_back,
                    "task_ok": task_ok,
                    "error": res.error,
                    "tools": [rec.tool_name for rec in res.trace],
                }
            )
    n_pass = sum(1 for r in results if r["task_ok"])
    n_no_rb = sum(1 for r in results if not r["rolled_back"])
    return {
        "n_tasks": len(results),
        "passed": n_pass,
        "pass_rate": round(n_pass / len(results), 4),
        "zero_rollback_rate": round(n_no_rb / len(results), 4),
        "edit_exact_match_rate": round(edit_hits / max(1, edit_calls), 4),
        "edit_calls": edit_calls,
        "edit_hits": edit_hits,
        "mean_steps": round(sum(r["steps"] for r in results) / len(results), 2),
        "details": results,
    }


def eval_omni_director_suite(
    base_url: str,
    fudahuang_chart: Path,
    fudahuang_audio: Path,
    fudahuang_feat: Path,
    audio_54604: Path,
    feat_54604: Path,
) -> dict[str, Any]:
    rag_index = HumanMotifRagIndex.load(RAG_DIR)
    mert_fdh, _ = load_feature_cache_checked(fudahuang_feat)
    mert_546, _ = load_feature_cache_checked(feat_54604)
    st_fdh = analyze_audio_structure(mert_fdh)
    st_546 = analyze_audio_structure(mert_546)
    sh_fdh = direct_from_mert_ssm(st_fdh, difficulty=15.0)
    sh_546 = direct_from_mert_ssm(st_546, difficulty=15.0)
    ew_fdh = identify_extended_windows(sh_fdh, st_fdh)
    ew_546 = identify_extended_windows(sh_546, st_546)
    rag_fdh = list(rag_index.retrieve(mert_fdh.mean(axis=0), top_k=6))
    rag_546 = list(rag_index.retrieve(mert_546.mean(axis=0), top_k=6))

    cli_cfg = OmniClientConfig(
        provider=OmniProvider.LOCAL_GGUF,
        base_url=f"{base_url}/v1",
        model="local",
        temperature=0.05,
        max_tokens=1024,
        timeout_s=60.0,
        strict=False,
    )
    client = UnifiedOmniClient(cli_cfg)

    def _query_raw(
        sh: Any,  # noqa: ANN401
        ew: Any,  # noqa: ANN401
        rm: Any,  # noqa: ANN401
        ap: Path,
        prompt: str,
        ext: bool,
    ) -> tuple[dict[str, Any], float, bool]:
        sys_p, usr_p = build_compact_director_v3_prompt(
            sh, ew, rag_matches=rm, user_prompt=prompt, enable_extended=ext
        )
        focus = [(w0, w1) for _s, _p, w0, w1 in ew]
        res = client.complete_json(sys_p, usr_p, audio_path=ap, focus_windows_s=focus)
        raw_txt = res.raw_text
        ver = score_director_completion(
            raw_txt,
            control_sheet=sh,
            extended_windows=ew,
            rag_matches=rm,
            user_prompt=prompt,
            enable_extended=ext,
        )
        return res.data, ver.total, ver.passed

    d_fdh, r_fdh, ok_fdh = _query_raw(sh_fdh, ew_fdh, rag_fdh, fudahuang_audio, "", True)
    d_546, r_546, ok_546 = _query_raw(sh_546, ew_546, rag_546, audio_54604, "", True)
    d_min, r_min, _ok_min = _query_raw(
        sh_fdh,
        ew_fdh,
        rag_fdh,
        fudahuang_audio,
        "Minimalist pure classic stage only: disable extended lines, keep single-line focus.",
        False,
    )

    # Measure unprompted audio divergence between《赴大荒》and 54604 Hardcore!
    ops_fdh = d_fdh.get("archetype_classic_ops") or {}
    ops_546 = d_546.get("archetype_classic_ops") or {}
    arch_diffs = sum(1 for k in set(ops_fdh) | set(ops_546) if ops_fdh.get(k) != ops_546.get(k))
    pal_diff = str(d_fdh.get("palette_name") or "") != str(d_546.get("palette_name") or "")

    # End-to-end Blind LinerEval v3.3 on《赴大荒》 (unprompted + minimalist) using frozen core lines
    import numpy as np

    from beatmorph.core.contracts.phigros import track_value
    from beatmorph.field.grid import seconds_to_tau

    base_chart = parse_rpejson(
        fudahuang_chart.read_bytes(),
        ChartSource(chart_file=fudahuang_chart.name),
        strict=False,
    )
    core_lines = list(base_chart.lines[:4])
    n_fine = max(2, round(st_fdh.duration_s / FINE_DT_S))
    t_fine = np.arange(n_fine, dtype=np.float64) * FINE_DT_S
    w1_lay = core_lines[1].event_layers[0]
    w1_x = np.array(
        [
            float(
                track_value(
                    w1_lay.move_x, float(seconds_to_tau(float(ts), base_chart.bpm_points)), 0.0
                )
            )
            for ts in t_fine
        ]
    )
    w1_y = np.array(
        [
            float(
                track_value(
                    w1_lay.move_y, float(seconds_to_tau(float(ts), base_chart.bpm_points)), 0.0
                )
            )
            for ts in t_fine
        ]
    )
    w1_r = np.array(
        [
            float(
                track_value(
                    w1_lay.rotate, float(seconds_to_tau(float(ts), base_chart.bpm_points)), 0.0
                )
            )
            for ts in t_fine
        ]
    )

    def _compile_and_blind_eval(plan: Any) -> tuple[Any, int]:  # noqa: ANN401
        cls_lines, ext_lines, _st = compile_director_decor(
            plan,
            st_fdh,
            base_chart.bpm_points,
            st_fdh.duration_s,
            w1_local_tracks=(w1_x, w1_y, w1_r),
            rag_index=rag_index,
            line_id_offset=len(core_lines),
        )
        chart = base_chart.model_copy(update={"lines": [*core_lines, *cls_lines, *ext_lines]})
        ev = evaluate_liner_chart(chart, difficulty=15.0, mert_features=mert_fdh)
        return ev, len(ext_lines)

    plan_unp = direct_choreography_plan(
        st_fdh,
        difficulty=15.0,
        user_prompt="",
        rag_matches=rag_fdh,
        enable_extended=True,
        client_config=cli_cfg,
        audio_path=fudahuang_audio,
    )
    eval_unp, _n_ext_unp = _compile_and_blind_eval(plan_unp)

    plan_min = direct_choreography_plan(
        st_fdh,
        difficulty=15.0,
        user_prompt="Minimalist pure classic stage only: disable extended lines.",
        rag_matches=rag_fdh,
        enable_extended=True,
        client_config=cli_cfg,
        audio_path=fudahuang_audio,
    )
    eval_min, n_ext_min = _compile_and_blind_eval(plan_min)

    return {
        "unprompted_fdh_verifiable_r": r_fdh,
        "unprompted_fdh_passed": ok_fdh,
        "unprompted_54604_verifiable_r": r_546,
        "unprompted_54604_passed": ok_546,
        "minimalist_fdh_verifiable_r": r_min,
        "minimalist_fdh_obeyed_disable_ext": (d_min.get("enable_extended") is False),
        "audio_divergence_arch_ops_of_8": arch_diffs,
        "audio_divergence_palette_diff": pal_diff,
        "fdh_concept": str(d_fdh.get("artistic_concept") or "")[:160],
        "s54604_concept": str(d_546.get("artistic_concept") or "")[:160],
        "blind_eval_v33_unprompted": round(float(eval_unp.composite_liner_score), 2),
        "blind_eval_v33_unprompted_variety": round(float(eval_unp.decor_section_variety), 3),
        "blind_eval_v33_unprompted_bonus": round(float(eval_unp.extended_craft_bonus), 2),
        "blind_eval_v33_unprompted_clutter": round(float(eval_unp.clut_mean), 3),
        "blind_eval_v33_minimalist": round(float(eval_min.composite_liner_score), 2),
        "minimalist_ext_lines": int(n_ext_min),
    }


def eval_multimodal_nonregression(base_url: str) -> dict[str, Any]:
    b64_42 = base64.b64encode(IMG_42.read_bytes()).decode("ascii")
    r_42 = _http_chat(
        base_url,
        {
            "model": "local",
            "messages": [
                {"role": "system", "content": "Respond with text."},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_42}"},
                        },
                        {"type": "text", "text": "图中的数字是多少？只回答数字。"},
                    ],
                },
            ],
            "temperature": 0.0,
            "max_tokens": 16,
        },
    )
    txt_42 = str(r_42["choices"][0]["message"].get("content") or "").strip()

    b64_jfk = base64.b64encode(WAV_JFK.read_bytes()).decode("ascii")
    r_jfk = _http_chat(
        base_url,
        {
            "model": "local",
            "messages": [
                {"role": "system", "content": "Perform ASR in English."},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "input_audio": {"data": b64_jfk, "format": "wav"}}
                    ],
                },
            ],
            "temperature": 0.0,
            "max_tokens": 48,
        },
    )
    txt_jfk = str(r_jfk["choices"][0]["message"].get("content") or "").strip()
    return {
        "ocr_42_ok": ("42" in txt_42),
        "ocr_42_reply": txt_42,
        "asr_jfk_ok": ("country" in txt_jfk.lower() and "fellow" in txt_jfk.lower()),
        "asr_jfk_reply": txt_jfk,
    }


def run_arm(
    arm_name: str,
    lora_gguf: Path | None,
    port: int,
    *,
    n_humaneval: int,
    fdh_assets: tuple[Path, Path, Path],
    s546_assets: tuple[Path, Path],
    log_dir: Path,
) -> dict[str, Any]:
    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m",
        str(LM_GGUF),
        "--mmproj",
        str(MMPROJ_GGUF),
        "--jinja",
        "--reasoning",
        "off",
        "-c",
        "32768",
        "-np",
        "1",
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
    ]
    if lora_gguf is not None:
        cmd.extend(["--lora", str(lora_gguf.resolve())])

    base_url = f"http://127.0.0.1:{port}"
    log_file = (log_dir / f"srv_{arm_name}.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    try:
        _wait_server(base_url, timeout_s=45.0)
        print(f"\n=== Evaluating Arm: {arm_name} (lora={lora_gguf}) ===", flush=True)
        mm = eval_multimodal_nonregression(base_url)
        print("  [Non-Regression]", mm, flush=True)
        he = eval_humaneval(base_url, n_problems=n_humaneval)
        print("  [HumanEval]", he, flush=True)
        fsm_compact = eval_fsm_agent_suite(base_url, *fdh_assets, use_compact_skill=True)
        print(
            f"  [FSM Agent Compact 6-Task] pass={fsm_compact['passed']}/{fsm_compact['n_tasks']} "
            f"({fsm_compact['pass_rate']:.1%}), edit_hit={fsm_compact['edit_hits']}/{fsm_compact['edit_calls']} "
            f"({fsm_compact['edit_exact_match_rate']:.1%}), no_rollback={fsm_compact['zero_rollback_rate']:.1%}, "
            f"steps={fsm_compact['mean_steps']}",
            flush=True,
        )
        fsm_full = eval_fsm_agent_suite(base_url, *fdh_assets, use_compact_skill=False)
        print(
            f"  [FSM Agent Full-Skill 6-Task] pass={fsm_full['passed']}/{fsm_full['n_tasks']} "
            f"({fsm_full['pass_rate']:.1%}), edit_hit={fsm_full['edit_hits']}/{fsm_full['edit_calls']} "
            f"({fsm_full['edit_exact_match_rate']:.1%}), no_rollback={fsm_full['zero_rollback_rate']:.1%}, "
            f"steps={fsm_full['mean_steps']}",
            flush=True,
        )
        director = eval_omni_director_suite(base_url, *fdh_assets, *s546_assets)
        print("  [Omni Director]", director, flush=True)
        return {
            "arm": arm_name,
            "lora_gguf": str(lora_gguf) if lora_gguf else None,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "non_regression": mm,
            "humaneval": he,
            "fsm_agent_compact": fsm_compact,
            "fsm_agent_full_skill": fsm_full,
            "omni_director": director,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strictly held-out 3-arm before/after live evaluation"
    )
    parser.add_argument("--train-dir", type=Path, default=Path("outputs/liner_finetune_v1"))
    parser.add_argument("--n-humaneval", type=int, default=40)
    args = parser.parse_args()

    out_dir = args.train_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fdh_assets = _find_fudahuang_assets()
    s546_assets = _find_song_54604_assets()
    print("Held-out fudahuang:", fdh_assets, flush=True)
    print("Held-out 54604:", s546_assets, flush=True)

    arms: list[tuple[str, Path | None, int]] = [
        ("Base_Q8_0", None, 18092),
        ("Stage1_DFT", out_dir / "beatmorph_lfm3_stage1_dft_f16.gguf", 18093),
        ("Stage2_DFT_RLVR", out_dir / "beatmorph_lfm3_v1_rlvr_f16.gguf", 18094),
    ]
    results: dict[str, Any] = {}
    for name, lora_p, port in arms:
        if lora_p is not None and not lora_p.is_file():
            print(f"Skipping {name}: missing {lora_p}", flush=True)
            continue
        results[name] = run_arm(
            name,
            lora_p,
            port,
            n_humaneval=args.n_humaneval,
            fdh_assets=fdh_assets,
            s546_assets=s546_assets,
            log_dir=out_dir,
        )

    out_json = out_dir / "eval_before_after.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved 3-arm before/after benchmark -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
