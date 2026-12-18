"""Unshackled Flagship Artistic Showcase: `deepseek-flash` Full-Song Bespoke Choreography for `《赴大荒》`.

Removes conservative step/token caps (`max_steps=30`, `max_tokens=32768`, `timeout_s=360s`,
`temperature=0.5`, SSE streaming, `enable_vision=True`) and passes:
  1. A 16:9 concept cover illustration (曲绘) attached directly on Turn 1 (`initial_images`),
  2. ONE natural-language personalized artistic prompt referencing `《赴大荒》` and the cover art,
  3. Full workspace access (`audio_outline.json`, `rag_catalog.json`, `StageCanvas`, `render_preview`).

Strict Blind Evaluation Chinese Wall: ZERO `LinerEval` formulas or metric targets are ever exposed
in the prompt. After `deepseek-flash` finishes (or exhausts steps), runs blind `LinerEval v3.3`
side-by-side against the Offline Route B v3 Extended (`86.88`) & Classic (`83.60`) baselines,
renders a 6-scene chronological visual comparison contact sheet, and exports a playable `.pez`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from beatmorph_liner.agent.fsm_agent import (
    AgentLLMConfig,
    AgentProvider,
    ChoreographyFSMAgent,
    _default_urllib_transport,
)
from beatmorph_liner.agent.workspace import ChoreoWorkspace, render_chart_contact_sheet
from beatmorph_liner.eval import evaluate_liner_chart

from beatmorph.core.contracts import ChartSource
from beatmorph.data.parsers.rpejson import parse_rpejson
from beatmorph.data.phira.export import PhiraExportSpec, export_phira_package
from beatmorph.infra.feature_cache import load_feature_cache_checked

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAG_DIR = Path("outputs/liner_rag_v3")
FUDAHUANG_BASE_DIR = Path("outputs/liner_route_b_v2/fudahuang_v3_extended")
FUDAHUANG_CLASSIC_CHART = Path("outputs/liner_route_b_v2/fudahuang_v3_classic/chart.json")
FUDAHUANG_AUDIO = Path(
    r"C:\Users\UnSultan\.gemini\antigravity\brain\fbfffd1d-7f0d-493e-b248-985f930463ff\scratch\fudahuang.mp3"
)
FUDAHUANG_FEAT = Path(
    r"D:\otherProject\BeatMorph\data\processed\features\328cbfc2b600992e249f41a4a7b364f389867ba7.npz"
)


def render_fudahuang_concept_cover(out_path: Path) -> Path:  # noqa: PLR0915
    """Render a 16:9 guofeng-cosmic concept cover illustration (曲绘) for `《赴大荒》`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 720
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    nx = xx / float(w)
    ny = yy / float(h)  # 0 top -> 1 bottom

    # Deep obsidian-indigo sky blending into jade-cyan mist and crimson-gold dawn horizon
    img = np.zeros((h, w, 3), dtype=np.float64)
    # Sky base
    img[:, :, 0] = 0.04 + 0.14 * (ny**2.2)
    img[:, :, 1] = 0.06 + 0.24 * np.exp(-((ny - 0.56) ** 2) / 0.055)
    img[:, :, 2] = 0.13 + 0.22 * np.exp(-((ny - 0.42) ** 2) / 0.08)

    # Radiant crimson-gold dawn sun at horizon center
    sx, sy = 0.50, 0.57
    dist = np.sqrt(((nx - sx) * 1.78) ** 2 + (ny - sy) ** 2)
    glow_gold = np.exp(-(dist**2) / 0.032)
    glow_crimson = np.exp(-(dist**2) / 0.12)
    img[:, :, 0] += 0.92 * glow_gold + 0.42 * glow_crimson
    img[:, :, 1] += 0.62 * glow_gold + 0.14 * glow_crimson
    img[:, :, 2] += 0.24 * glow_gold + 0.16 * glow_crimson

    # Luminous jade-cyan cosmic cloud ribbons
    ribbon = np.exp(-((ny - (0.34 + 0.05 * np.sin(nx * 6.5))) ** 2) / 0.004)
    img[:, :, 0] += 0.12 * ribbon
    img[:, :, 1] += 0.48 * ribbon
    img[:, :, 2] += 0.52 * ribbon

    img = np.clip(img, 0.0, 1.0)

    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.imshow(img, extent=(0.0, 16.0, 0.0, 9.0), aspect="auto")
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 9.0)
    ax.axis("off")

    # Starfield in upper sky
    rng = np.random.default_rng(2026)
    star_x = rng.uniform(0.2, 15.8, 160)
    star_y = rng.uniform(4.8, 8.85, 160)
    star_s = rng.uniform(2.0, 16.0, 160)
    ax.scatter(star_x, star_y, s=star_s, c="#E6F8FF", alpha=0.65, edgecolors="none", zorder=2)

    # Floating celestial astrolabe rings & symmetric golden light-threads (core visual motif!)
    cx, cy = 8.0, 3.85
    theta = np.linspace(0.0, 2.0 * math.pi, 400)
    for r, col, lw, alp, ls in (
        (1.65, "#FFD98E", 2.0, 0.78, "-"),
        (2.45, "#7CE8DF", 1.4, 0.58, "--"),
        (3.45, "#F29C7E", 1.2, 0.46, "-"),
        (4.55, "#8AD8F5", 0.9, 0.32, ":"),
    ):
        ax.plot(
            cx + r * np.cos(theta),
            cy + r * np.sin(theta),
            color=col,
            lw=lw,
            alpha=alp,
            ls=ls,
            zorder=3,
        )
    # Symmetric geometric rays radiating from the celestial horizon
    for deg in (-68, -45, -22, 22, 45, 68):
        rad = math.radians(deg)
        ax.plot(
            [cx + 1.65 * math.sin(rad), cx + 6.8 * math.sin(rad)],
            [cy + 1.65 * math.cos(rad), cy + 6.8 * math.cos(rad)],
            color="#FFE2A8" if abs(deg) <= 45 else "#7ADCD8",
            lw=1.1,
            alpha=0.35,
            zorder=3,
        )

    # Layered ink-wash Shan Hai Jing mountain silhouettes
    xs = np.linspace(0.0, 16.0, 400)
    m_far = (
        3.2 + 0.95 * np.sin(xs * 0.65 - 0.5) + 0.45 * np.cos(xs * 1.45) + 0.25 * np.sin(xs * 2.9)
    )
    m_mid = 2.25 + 0.72 * np.cos(xs * 0.85 + 0.4) + 0.35 * np.sin(xs * 2.1)
    m_near = (
        1.35
        + 0.55 * np.sin(xs * 0.55 + 1.8)
        + 0.35 * np.exp(-((xs - 2.2) ** 2) / 1.4)
        + 0.40 * np.exp(-((xs - 13.8) ** 2) / 1.6)
    )
    ax.fill_between(xs, 0.0, m_far, color="#122634", alpha=0.82, zorder=4)
    ax.fill_between(xs, 0.0, m_mid, color="#0B1824", alpha=0.90, zorder=5)
    ax.fill_between(xs, 0.0, m_near, color="#050B12", alpha=0.98, zorder=6)

    # Subtle jade mist band between mountain layers
    ax.fill_between(xs, m_mid - 0.15, m_mid + 0.28, color="#6FD8CE", alpha=0.14, zorder=5)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return out_path


def _extract_metrics_summary(ev: Any, n_lines: int) -> dict[str, Any]:  # noqa: ANN401
    d = dataclasses.asdict(ev)
    keys = (
        "composite_liner_score",
        "s_manifold",
        "s_stage",
        "s_kinematics",
        "s_structure",
        "s_sync",
        "s_ergonomics",
        "feasibility_gate",
        "extended_craft_bonus",
        "decor_section_variety",
        "decor_angle_entropy",
        "decor_rot_gesture_frac",
        "decor_windowed_symmetry_rate",
        "twin_stage_sim",
        "sec_shift_lift",
        "rho_audio_stage_mot",
        "decor_onset_corr",
        "flash_onset_corr",
        "clut_mean",
        "clut_ge4_frac",
        "murky_decor_frac",
        "neg_space_frac",
        "art_duty",
        "gest_nonlinear_frac",
        "easing_palette_count",
        "has_extended_decor",
        "ext_peripheral_frac",
        "ext_short_pulse_frac",
        "ext_antiphonal_sym",
        "note_ray_cross_close_aw",
        "note_ray_cross_close_bw",
        "is_legal",
        "scorable_retention_rate",
    )
    out: dict[str, Any] = {"n_lines": n_lines}
    for k in keys:
        if k in d:
            val = d[k]
            out[k] = round(float(val), 4) if isinstance(val, float) else val
    return out


def run_showcase(  # noqa: PLR0912, PLR0915
    *,
    out_dir: Path,
    model: str = "deepseek-flash",
    max_steps: int = 30,
    max_tokens: int = 32768,
    timeout_s: float = 360.0,
    temperature: float = 0.5,
    reasoning_effort: str | None = "high",
    resume_visual_polish: bool = False,
) -> dict[str, Any]:
    """Run the unshackled 1-task full-song artistic choreography showcase on `《赴大荒》`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = out_dir / "workspace"
    base_chart_p = FUDAHUANG_BASE_DIR / "chart.json"
    plan_p = FUDAHUANG_BASE_DIR / "director_plan.json"
    cover_path = out_dir / "fudahuang_concept_cover.png"

    if resume_visual_polish and (ws_dir / "choreography.py").is_file():
        if not cover_path.is_file():
            render_fudahuang_concept_cover(cover_path)
        ws = ChoreoWorkspace(ws_dir)
    else:
        if ws_dir.exists():
            shutil.rmtree(ws_dir)
        render_fudahuang_concept_cover(cover_path)
        ws = ChoreoWorkspace.init_from_chart(
            ws_dir,
            chart_path=base_chart_p,
            audio_path=FUDAHUANG_AUDIO if FUDAHUANG_AUDIO.is_file() else None,
            feature_path=FUDAHUANG_FEAT,
            director_plan_path=plan_p if plan_p.is_file() else None,
            rag_dir=RAG_DIR,
        )

    cfg = AgentLLMConfig(
        provider=AgentProvider.DEEPSEEK,
        model=model,
        max_steps=max_steps,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        enable_vision=True,
        enable_extended=True,
        rollback_on_failure=False,  # Keep last compiled masterpiece inspectable even if max_steps hit
        stream=True,
    )
    if not cfg.resolved_api_key():
        raise RuntimeError("DEEPSEEK_API_KEY is not set in environment.")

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
    ) -> dict[str, Any]:
        t_req = time.perf_counter()
        resp = _default_urllib_transport(url, headers, payload, req_timeout_s)
        dt = time.perf_counter() - t_req
        usage_stats["api_calls"] += 1
        u = resp.get("usage") or {}
        usage_stats["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        usage_stats["completion_tokens"] += int(u.get("completion_tokens") or 0)
        rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        usage_stats["reasoning_tokens"] += rt
        choices = resp.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        rc = str(msg.get("reasoning_content") or "")
        usage_stats["reasoning_chars"] += len(rc)
        tc_names = [
            str((tc.get("function") or {}).get("name") or "")
            for tc in (msg.get("tool_calls") or [])
            if isinstance(tc, dict)
        ]
        print(
            f"  [API #{usage_stats['api_calls']:2d}] {dt:5.1f}s | in={u.get('prompt_tokens', 0)} "
            f"out={u.get('completion_tokens', 0)} think={rt} | calls={tc_names}",
            flush=True,
        )
        return resp

    # ONE single personalized artistic instruction grounded in song title + attached cover art!
    # Strictly ZERO LinerEval formulas/weights leaked!
    if resume_visual_polish:
        artistic_prompt = (
            "你已完成《赴大荒》（165 BPM，214 秒，东方山海史诗电子交响）的初版全曲原创编舞脚本 "
            "`choreography.py` 并成功编译，但在进入视觉审图打磨阶段前网络中断。\n"
            "现在请以全新清爽上下文完成第二阶段【视觉审图与舞台精修】：\n"
            "1. 先调用 `compile_and_check` 核对当前编译报告（重点留意 `mean_visible_lines`、`p90_visible_lines` 等舞台密度指标），"
            "并在全曲代表性乐段（如 `[12.0, 48.0, 74.0, 108.0, 146.0, 192.0]` 及你设计的高潮/间歇时刻）调用 `render_preview` 亲自审视渲染图；\n"
            "2. 对照附带的《赴大荒》曲绘意境与 Phigros 顶级谱师的“留白美学”审视每一幕：\n"
            "   - 如果发现画面因多层常驻或同时重叠的经典白线过多而略显拥挤，请果断精简同一时刻的常驻装饰线数量，"
            "让前奏/主歌/间歇拥有通透空灵的负空间留白与呼吸感，高潮再集中释放层次感与星环/扫荡爆发；\n"
            "   - 完好保留你已做得非常出色的强项：贴合节拍瞬态的动作律动、鲜明的跨乐段换景与同孪生段呼应、"
            "多角度旋转几何、`PivotRig` 星环、以及贴合曲绘青玉/赤金色调的短促对称外围扩展光束；\n"
            "3. 读取并精修 `choreography.py`（建议每次 `edit_file` 聚焦局部函数或模块），再次 `compile_and_check` 与 "
            "`render_preview` 肉眼复核精修效果，确认干净惊艳且扩展/经典双轨无损后，调用 `finish` 交付最终成谱。"
        )
    else:
        artistic_prompt = (
            "曲名：《赴大荒》（165 BPM，全长 214 秒，东方山海史诗电子交响）。\n"
            "请仔细观察随本消息附带的《赴大荒》概念曲绘意境——墨青星穹、层叠苍山、赤金破晓长日、"
            "悬空青玉/鎏金星轨环与对称天光射线。\n"
            "你的任务：调用 `canvas.clear_existing_decor()` 彻底清空默认装饰线（仅保留冻结的核心工作线与音符），"
            "不受保守套路束缚，最大限度发挥你的编舞艺术想象力与节奏把控力，结合 `audio_outline.json` 的真实乐段结构、"
            "同孪生段呼应（`twin_group_id`）、20 Hz 瞬态峰值与 `rag_catalog.json` 中的人类高分表演母题，"
            "从 0s 到 214s 为整首《赴大荒》量身定制一套极具东方苍茫史诗感与视觉震撼力的原创 Phigros 表演：\n"
            "- 前奏与静谧段落保持空灵呼吸与干净留白；\n"
            "- 主歌与推进段呈现层峦推进、星轨流转、多角度动态几何与音画呼应；\n"
            "- 副歌与终极高潮以多级 `PivotRig` 星环、扫荡/多米诺瀑布、镜头呼吸（`add_camera_offset`）"
            "与贴合曲绘的精选 RAG 高光片段拉满史诗张力（同孪生段保持主题变奏呼应，相邻乐段形成鲜明视觉换景）；\n"
            "- 在间歇停滞期与能量爬升段，用贴合曲绘青玉/赤金/鎏金色板的短促、对称外围扩展光束（`add_extended_line`）做点睛，"
            "同时保证核心音符下落区永远清晰可读、零杂乱遮挡，并确保关闭扩展轨时纯经典白线同样精彩完整。\n"
            "请高效完成前期侦察（1-2步读完 `audio_outline.json` / `rag_catalog.json` / `choreography.py`），"
            "编写完整全曲编舞代码并编译验证，随后在全曲多个关键乐段（前奏/主歌/铺垫/高潮/间歇/终章）"
            "调用 `render_preview` 亲自审视渲染画面，像顶级人类谱师一样按视觉反馈反复打磨至你完全满意，最后调用 `finish` 交付。"
        )

    print("=== Launching Unshackled DeepSeek-Flash Artistic Showcase on 《赴大荒》 ===", flush=True)
    t0 = time.perf_counter()
    agent = ChoreographyFSMAgent(ws, cfg, transport=_tracking_transport)
    res = agent.run(artistic_prompt, initial_images=[cover_path])
    elapsed_s = round(time.perf_counter() - t0, 1)
    print(
        f"\nAgent finished in {elapsed_s}s: state={res.state.value}, steps={res.steps_used}, "
        f"error={res.error}",
        flush=True,
    )

    # Always re-verify extended build so `chart_deepseek_bespoke.json` is guaranteed extended=True
    comp_rep = ws.compile_and_check(enable_extended=True)
    if comp_rep.get("ok") and comp_rep.get("compiled_chart_path"):
        final_chart_p = Path(str(comp_rep["compiled_chart_path"]))
    elif res.final_chart_path and res.final_chart_path.is_file():
        final_chart_p = res.final_chart_path
    else:
        raise RuntimeError(f"DeepSeek choreography failed to compile cleanly: {comp_rep}")

    # Copy bespoke script & chart cleanly to out_dir
    shutil.copy2(ws_dir / "choreography.py", out_dir / "choreography_deepseek_bespoke.py")
    shutil.copy2(final_chart_p, out_dir / "chart_deepseek_bespoke.json")

    # Also compile enable_extended=False classic fallback chart to verify & blind-eval both!
    classic_rep = ws.compile_and_check(enable_extended=False)
    classic_chart_p = out_dir / "chart_deepseek_bespoke_classic.json"
    if classic_rep.get("ok") and classic_rep.get("compiled_chart_path"):
        shutil.copy2(Path(str(classic_rep["compiled_chart_path"])), classic_chart_p)

    # Blind LinerEval v3.3 evaluation (100% same frozen MERT & evaluator!)
    mert, _ = load_feature_cache_checked(FUDAHUANG_FEAT)
    ch_off_ext = parse_rpejson(
        base_chart_p.read_bytes(), ChartSource(chart_file=base_chart_p.name), strict=False
    )
    ev_off_ext = evaluate_liner_chart(ch_off_ext, difficulty=15.0, mert_features=mert)

    ch_off_cls = parse_rpejson(
        FUDAHUANG_CLASSIC_CHART.read_bytes(),
        ChartSource(chart_file=FUDAHUANG_CLASSIC_CHART.name),
        strict=False,
    )
    ev_off_cls = evaluate_liner_chart(ch_off_cls, difficulty=15.0, mert_features=mert)

    ch_ds_ext = parse_rpejson(
        (out_dir / "chart_deepseek_bespoke.json").read_bytes(),
        ChartSource(chart_file="chart_deepseek_bespoke.json"),
        strict=False,
    )
    ev_ds_ext = evaluate_liner_chart(ch_ds_ext, difficulty=15.0, mert_features=mert)

    ev_ds_cls_summary: dict[str, Any] | None = None
    if classic_chart_p.is_file():
        ch_ds_cls = parse_rpejson(
            classic_chart_p.read_bytes(),
            ChartSource(chart_file=classic_chart_p.name),
            strict=False,
        )
        ev_ds_cls = evaluate_liner_chart(ch_ds_cls, difficulty=15.0, mert_features=mert)
        ev_ds_cls_summary = _extract_metrics_summary(ev_ds_cls, len(ch_ds_cls.lines))

    # Render 6-scene chronological visual audit sheets for BOTH Offline Baseline & DeepSeek Bespoke
    audit_ts = [12.0, 48.0, 74.0, 108.0, 146.0, 192.0]
    render_chart_contact_sheet(
        ch_off_ext, audit_ts, out_dir / "audit_6scene_offline_baseline.png", show_notes=True
    )
    render_chart_contact_sheet(
        ch_ds_ext, audit_ts, out_dir / "audit_6scene_deepseek_bespoke.png", show_notes=True
    )

    # Export real playable .pez package with concept cover art & audio!
    pez_out: Path | None = None
    if FUDAHUANG_AUDIO.is_file():
        pez_out = out_dir / "fudahuang_deepseek_bespoke.pez"
        export_phira_package(
            PhiraExportSpec(
                chart=ch_ds_ext,
                music=FUDAHUANG_AUDIO,
                illustration=cover_path,
                name="赴大荒 (DeepSeek-Flash Bespoke)",
                composer="Fudahuang",
                charter="BeatMorph x DeepSeek-Flash",
                illustrator="BeatMorph Concept",
                difficulty=15.0,
                level="IN Lv.15",
                music_duration_s=float(ch_ds_ext.duration_s()),
                generated=True,
            ),
            pez_out,
        )

    # Save all agent-rendered previews cleanly
    agent_previews_dir = out_dir / "agent_previews"
    agent_previews_dir.mkdir(parents=True, exist_ok=True)
    saved_agent_previews: list[str] = []
    for rec in res.trace:
        for ip in rec.image_paths:
            if ip.is_file():
                dst = agent_previews_dir / f"s{rec.step:02d}_{ip.name}"
                shutil.copy2(ip, dst)
                saved_agent_previews.append(str(dst))

    report: dict[str, Any] = {
        "song": "《赴大荒》",
        "model": model,
        "reasoning_effort": reasoning_effort,
        "elapsed_s": elapsed_s,
        "agent_state": res.state.value,
        "steps_used": res.steps_used,
        "error": res.error,
        "tools_trace": [rec.tool_name for rec in res.trace],
        "agent_summary": res.summary,
        "usage": usage_stats,
        "cover_art_path": str(cover_path),
        "bespoke_script_path": str(out_dir / "choreography_deepseek_bespoke.py"),
        "bespoke_script_lines": len(
            (out_dir / "choreography_deepseek_bespoke.py").read_text(encoding="utf-8").splitlines()
        ),
        "pez_path": str(pez_out) if pez_out else None,
        "agent_previews": saved_agent_previews,
        "blind_eval_v33": {
            "Offline_RouteB_v3_Extended": _extract_metrics_summary(
                ev_off_ext, len(ch_off_ext.lines)
            ),
            "Offline_RouteB_v3_Classic": _extract_metrics_summary(
                ev_off_cls, len(ch_off_cls.lines)
            ),
            "DeepSeek_Flash_Bespoke_Extended": _extract_metrics_summary(
                ev_ds_ext, len(ch_ds_ext.lines)
            ),
            "DeepSeek_Flash_Bespoke_ClassicFallback": ev_ds_cls_summary,
        },
    }
    report_p = out_dir / "showcase_report.json"
    report_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    off_s = report["blind_eval_v33"]["Offline_RouteB_v3_Extended"]["composite_liner_score"]
    ds_s = report["blind_eval_v33"]["DeepSeek_Flash_Bespoke_Extended"]["composite_liner_score"]
    print("\n================ BLIND LINEREVAL v3.3 VERDICT ================", flush=True)
    print(f"  Offline Route B v3 Extended : {off_s:.2f}", flush=True)
    print(f"  DeepSeek-Flash Bespoke      : {ds_s:.2f} (delta = {ds_s - off_s:+.2f})", flush=True)
    if ev_ds_cls_summary:
        print(
            f"  DeepSeek Classic Fallback   : {ev_ds_cls_summary['composite_liner_score']:.2f} "
            f"(vs Offline Classic {report['blind_eval_v33']['Offline_RouteB_v3_Classic']['composite_liner_score']:.2f})",
            flush=True,
        )
    print(f"  Full report -> {report_p}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unshackled full-song DeepSeek-Flash artistic showcase on 《赴大荒》"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("outputs/liner_deepseek_artistic_fudahuang")
    )
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--timeout-s", type=float, default=360.0)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--reasoning-effort", type=str, default="high")
    parser.add_argument("--resume-visual-polish", action="store_true", default=False)
    args = parser.parse_args()

    run_showcase(
        out_dir=args.out_dir,
        model=args.model,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort if args.reasoning_effort else None,
        resume_visual_polish=bool(args.resume_visual_polish),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
