"""BeatMorph-Liner 统一命令行入口（零先验生成 `.pez` 与工作线 DSL 反编译）。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import ChartFormat, ChartSource
from beatmorph.data.parsers.rpejson import parse_rpejson
from beatmorph.infra.feature_cache import load_feature_cache_checked
from beatmorph_liner.agent.fsm_agent import (
    AgentLLMConfig,
    AgentProvider,
    AgentState,
    ChoreographyFSMAgent,
)
from beatmorph_liner.agent.workspace import ChoreoWorkspace
from beatmorph_liner.decompiler import decompile_working_lines
from beatmorph_liner.inference import (
    DEFAULT_3K_CHECKPOINT,
    LinerInferenceConfig,
    export_zero_prior_artifacts,
    generate_zero_prior_chart,
    load_stage1_checkpoint,
)
from beatmorph_liner.route_b.nl_editor import (
    apply_choreography_patch,
    parse_nl_edit_to_patch,
)
from beatmorph_liner.route_b.omni_client import OmniClientConfig, OmniProvider
from beatmorph_liner.route_b.omni_director import (
    analyze_audio_structure,
    direct_choreography_plan,
)
from beatmorph_liner.route_b.rag_library import HumanMotifRagIndex, default_builtin_rag_index
from beatmorph_liner.route_b.scene_ir import ChoreographyDirectorPlan, RagMotifMatch
from beatmorph_liner.route_b.schema import STYLE_PRESETS
from beatmorph_liner.serializer import estimate_dsl_tokens, program_to_text


def build_parser() -> argparse.ArgumentParser:
    """构造 BeatMorph-Liner CLI 参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="beatmorph-liner",
        description="Phigros 判定线条件生成、微振动、群对称演出与 DSL 反编译工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="零先验纯音频/MERT 特征生成完整谱面与 .pez")
    gen.add_argument("--checkpoint", type=Path, default=DEFAULT_3K_CHECKPOINT)
    gen.add_argument("--feature", type=Path, required=True)
    gen.add_argument("--feature-meta", type=Path, default=None)
    gen.add_argument("--audio", type=Path, default=None)
    gen.add_argument("--difficulty", type=float, default=15.0)
    gen.add_argument("--bpm", type=float, default=None)
    gen.add_argument("--offset-s", type=float, default=None)
    gen.add_argument("--name", type=str, default="BeatMorph-Liner")
    gen.add_argument("--composer", type=str, default="Unknown")
    gen.add_argument("--out-dir", type=Path, required=True)
    gen.add_argument("--device", type=str, default="cuda")
    gen.add_argument("--steps", type=int, default=8)
    gen.add_argument("--overlap-beats", type=int, default=0)
    gen.add_argument("--seed", type=int, default=0)

    dec = sub.add_parser("decompile", help="将现有 RPEJSON 的 Layer 1A 工作线反编译为 DSL 文本")
    dec.add_argument("--chart", type=Path, required=True)
    dec.add_argument("--out-dsl", type=Path, default=None)

    rb_dir = sub.add_parser(
        "route-b-direct",
        help="Route B v3 全模态 Omni / MERT+RAG 导演：从 MERT 特征生成 ChoreographyDirectorPlan JSON",
    )
    rb_dir.add_argument("--feature", type=Path, required=True, help="75 Hz MERT 特征 (.npz / .npy)")
    rb_dir.add_argument("--feature-meta", type=Path, default=None)
    rb_dir.add_argument("--audio", type=Path, default=None, help="可选原始音频 (.wav / .mp3)")
    rb_dir.add_argument("--out-plan", type=Path, required=True, help="输出导演方案 JSON 路径")
    rb_dir.add_argument("--style-preset", type=str, default="balanced", choices=list(STYLE_PRESETS))
    rb_dir.add_argument("--difficulty", type=float, default=15.0)
    rb_dir.add_argument("--duration-s", type=float, default=None)
    rb_dir.add_argument("--prompt", type=str, default="", help="自然语言艺术风格提示词")
    rb_dir.add_argument(
        "--rag-dir",
        type=Path,
        default=None,
        help="可选人类高分表演 RAG 目录（含 human_motif_rag.json 与 embeddings .npz）",
    )
    rb_dir.add_argument("--rag-top-k", type=int, default=6, help="RAG 召回候选表演片段数")
    rb_dir.add_argument(
        "--provider",
        type=str,
        default=OmniProvider.OFFLINE.value,
        choices=[p.value for p in OmniProvider],
        help="导演后端供应商（offline / openai_compat / gemini_native / local_gguf）",
    )
    rb_dir.add_argument("--base-url", type=str, default=None)
    rb_dir.add_argument("--model", type=str, default="")
    rb_dir.add_argument("--api-key", type=str, default="")
    rb_dir.add_argument("--strict", action="store_true", default=False)
    rb_dir.add_argument(
        "--no-extended",
        action="store_true",
        default=False,
        help="物理屏蔽扩展轨，纯经典 line.png 完美回退",
    )

    rb_edit = sub.add_parser(
        "route-b-edit",
        help="Route B v3 自然语言交互式 Patch 编辑器：对已保存的导演方案执行中英双语编辑",
    )
    rb_edit.add_argument(
        "--plan", type=Path, required=True, help="输入 ChoreographyDirectorPlan JSON"
    )
    rb_edit.add_argument("--instruction", type=str, required=True, help="中/英文自然语言编辑指令")
    rb_edit.add_argument(
        "--out-plan",
        type=Path,
        default=None,
        help="输出更新后的方案 JSON（默认原地写回 --plan）",
    )
    rb_edit.add_argument(
        "--provider",
        type=str,
        default=OmniProvider.OFFLINE.value,
        choices=[p.value for p in OmniProvider],
    )
    rb_edit.add_argument("--base-url", type=str, default=None)
    rb_edit.add_argument("--model", type=str, default="")
    rb_edit.add_argument("--api-key", type=str, default="")
    rb_edit.add_argument("--strict", action="store_true", default=False)
    _add_agent_subparsers(sub)
    return parser


def _add_agent_subparsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """注册极简 FSM 编舞 Agent 的 `agent-init` 与 `agent-edit` 子命令。"""
    ag_init = sub.add_parser(
        "agent-init",
        help="初始化极简 FSM 编舞 Agent 的隔离工作区（base_chart / audio_outline / choreography.py）",
    )
    ag_init.add_argument("--chart", type=Path, required=True, help="基础 RPEJSON 谱面路径")
    ag_init.add_argument("--work-dir", type=Path, required=True, help="输出隔离工作区目录")
    ag_init.add_argument("--feature", type=Path, default=None, help="可选 75 Hz MERT 特征路径")
    ag_init.add_argument("--feature-meta", type=Path, default=None)
    ag_init.add_argument("--director-plan", type=Path, default=None, help="可选导演方案 JSON")
    ag_init.add_argument("--rag-dir", type=Path, default=None, help="可选人类表演 RAG 目录")
    ag_init.add_argument("--audio", type=Path, default=None, help="可选音频文件（供导出 .pez）")

    ag_edit = sub.add_parser(
        "agent-edit",
        help="运行极简状态机多模态编舞 Agent（通用商业 API / 本地 GGUF + 视觉渲染自检）",
    )
    ag_edit.add_argument("--work-dir", type=Path, required=True, help="隔离编舞工作区目录")
    ag_edit.add_argument("--instruction", type=str, required=True, help="自然语言编舞修改需求")
    ag_edit.add_argument(
        "--chart",
        type=Path,
        default=None,
        help="若工作区尚未初始化，从此 RPEJSON 自动初始化后再执行编辑",
    )
    ag_edit.add_argument("--feature", type=Path, default=None)
    ag_edit.add_argument("--feature-meta", type=Path, default=None)
    ag_edit.add_argument("--director-plan", type=Path, default=None)
    ag_edit.add_argument("--rag-dir", type=Path, default=None)
    ag_edit.add_argument("--audio", type=Path, default=None)
    ag_edit.add_argument(
        "--provider",
        type=str,
        default=AgentProvider.OPENAI_COMPAT.value,
        choices=[p.value for p in AgentProvider],
        help="多模态模型后端（openai_compat / deepseek / gemini_native / local_gguf）",
    )
    ag_edit.add_argument("--base-url", type=str, default="")
    ag_edit.add_argument("--model", type=str, default="")
    ag_edit.add_argument("--api-key", type=str, default="")
    ag_edit.add_argument("--max-steps", type=int, default=12)
    ag_edit.add_argument("--max-tokens", type=int, default=None)
    ag_edit.add_argument("--timeout-s", type=float, default=None)
    ag_edit.add_argument("--reasoning-effort", type=str, default=None)
    ag_edit.add_argument("--temperature", type=float, default=0.1)
    ag_edit.add_argument("--skill", type=Path, default=None, help="自定义 SKILL.md 路径")
    ag_edit.add_argument(
        "--cover-image",
        type=Path,
        default=None,
        help="可选曲绘/视觉参考图路径（开启视觉时将在首轮附带给多模态模型）",
    )
    ag_edit.add_argument("--no-vision", action="store_true", default=False)
    ag_edit.add_argument("--no-extended", action="store_true", default=False)


def _load_mert_for_route_b(
    feature_path: Path,
    feature_meta_path: Path | None,
) -> tuple[NDArray[np.floating[Any]], float | None]:
    """加载 Route B 导演所需的 75 Hz MERT 特征数组（兼容标准特征缓存与裸 `.npy` / `.npz`）。"""
    suffix = feature_path.suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(feature_path), dtype=np.float32), None
    meta_candidate = (
        feature_meta_path
        if feature_meta_path is not None
        else feature_path.with_suffix(".meta.json")
    )
    if meta_candidate.is_file() or feature_meta_path is not None:
        arr, meta = load_feature_cache_checked(feature_path, feature_meta_path)
        return np.asarray(arr, dtype=np.float32), float(meta.duration_s)
    with np.load(feature_path) as data:
        for key in ("features", "embedding", "mert", "arr_0"):
            if key in data:
                return np.asarray(data[key], dtype=np.float32), None
        first_key = next(iter(data.files))
        return np.asarray(data[first_key], dtype=np.float32), None


def _build_omni_client_config(args: argparse.Namespace) -> OmniClientConfig | None:
    provider = OmniProvider(str(args.provider))
    if provider is OmniProvider.OFFLINE:
        return None
    return OmniClientConfig(
        provider=provider,
        base_url=args.base_url,
        model=str(args.model),
        api_key=str(args.api_key),
        strict=bool(args.strict),
    )


def _cmd_route_b_direct(args: argparse.Namespace) -> int:
    features, inferred_dur = _load_mert_for_route_b(args.feature, args.feature_meta)
    duration_s = float(args.duration_s) if args.duration_s is not None else inferred_dur
    structure = analyze_audio_structure(features, duration_s=duration_s)
    rag_matches: list[RagMotifMatch] = []
    if args.rag_dir is not None and Path(args.rag_dir).exists():
        rag_index = HumanMotifRagIndex.load(Path(args.rag_dir))
    else:
        rag_index = default_builtin_rag_index()
    song_vec = (
        np.mean(np.asarray(features, dtype=np.float32), axis=0) if features.ndim == 2 else None
    )
    rag_matches = rag_index.retrieve(
        audio_vec=song_vec,
        query_text=str(args.prompt),
        top_k=max(1, int(args.rag_top_k)),
    )
    plan = direct_choreography_plan(
        structure,
        style_preset=str(args.style_preset),
        difficulty=float(args.difficulty),
        user_prompt=str(args.prompt),
        rag_matches=rag_matches,
        enable_extended=not bool(args.no_extended),
        client_config=_build_omni_client_config(args),
        audio_path=args.audio,
    )
    out_path: Path = args.out_plan
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    report = {
        "out_plan": str(out_path),
        "plan_summary": plan.summary_stats(),
        "control_sheet_summary": plan.control_sheet.summary_stats(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_route_b_edit(args: argparse.Namespace) -> int:
    plan_path: Path = args.plan
    plan = ChoreographyDirectorPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    patch = parse_nl_edit_to_patch(
        plan,
        str(args.instruction),
        client_config=_build_omni_client_config(args),
    )
    new_plan, diff_lines = apply_choreography_patch(plan, patch)
    out_path: Path = args.out_plan if args.out_plan is not None else plan_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(new_plan.model_dump_json(indent=2), encoding="utf-8")
    report = {
        "instruction": patch.instruction,
        "parser_backend": patch.parser_backend,
        "requires_stage1_redecode": patch.requires_stage1_redecode,
        "n_ops": len(patch.ops),
        "diff": diff_lines,
        "out_plan": str(out_path),
        "plan_summary": new_plan.summary_stats(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_agent_init(args: argparse.Namespace) -> int:
    ws = ChoreoWorkspace.init_from_chart(
        args.work_dir,
        chart_path=args.chart,
        feature_path=args.feature,
        feature_meta_path=args.feature_meta,
        director_plan_path=args.director_plan,
        rag_dir=args.rag_dir,
        audio_path=args.audio,
    )
    print(json.dumps(ws.overview(), indent=2, ensure_ascii=False))
    return 0


def _cmd_agent_edit(args: argparse.Namespace) -> int:
    work_dir: Path = args.work_dir
    if not (work_dir / "base_chart.json").is_file():
        if args.chart is None:
            raise FileNotFoundError(
                f"Workspace {work_dir} is not initialized; pass --chart or run `agent-init` first."
            )
        ws = ChoreoWorkspace.init_from_chart(
            work_dir,
            chart_path=args.chart,
            feature_path=args.feature,
            feature_meta_path=args.feature_meta,
            director_plan_path=args.director_plan,
            rag_dir=args.rag_dir,
            audio_path=args.audio,
        )
    else:
        ws = ChoreoWorkspace(work_dir)

    provider = AgentProvider(str(args.provider))
    is_deepseek = provider is AgentProvider.DEEPSEEK or (
        str(args.model).lower().startswith("deepseek") or "deepseek" in str(args.base_url).lower()
    )
    resolved_max_tokens = (
        int(args.max_tokens) if args.max_tokens is not None else (16384 if is_deepseek else 4096)
    )
    resolved_timeout_s = (
        float(args.timeout_s) if args.timeout_s is not None else (240.0 if is_deepseek else 180.0)
    )
    cfg = AgentLLMConfig(
        provider=provider,
        base_url=str(args.base_url),
        model=str(args.model),
        api_key=str(args.api_key),
        max_steps=int(args.max_steps),
        max_tokens=resolved_max_tokens,
        timeout_s=resolved_timeout_s,
        reasoning_effort=args.reasoning_effort,
        temperature=float(args.temperature),
        enable_vision=not bool(args.no_vision),
        enable_extended=not bool(args.no_extended),
        skill_path=args.skill,
    )
    init_imgs = [args.cover_image] if args.cover_image is not None else []
    result = ChoreographyFSMAgent(ws, cfg).run(str(args.instruction), initial_images=init_imgs)
    report = {
        "state": result.state.value,
        "steps_used": result.steps_used,
        "state_history": [s.value for s in result.state_history],
        "summary": result.summary,
        "final_chart_path": str(result.final_chart_path) if result.final_chart_path else None,
        "pez_path": str(result.pez_path) if result.pez_path else None,
        "rolled_back": result.rolled_back,
        "error": result.error,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if result.state is AgentState.DONE else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口。"""
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        model, cfg, _ = load_stage1_checkpoint(args.checkpoint, device=args.device)
        infer_cfg = LinerInferenceConfig(
            difficulty=float(args.difficulty),
            bpm=args.bpm,
            offset_s=args.offset_s,
            steps=int(args.steps),
            overlap_beats=int(args.overlap_beats),
            seed=int(args.seed),
            device=str(args.device),
            name=str(args.name),
            composer=str(args.composer),
        )
        res = generate_zero_prior_chart(
            model,
            cfg,
            feature_path=args.feature,
            feature_meta_path=args.feature_meta,
            audio_path=args.audio,
            infer_config=infer_cfg,
        )
        summary = export_zero_prior_artifacts(res, args.out_dir, audio_path=args.audio)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "route-b-direct":
        return _cmd_route_b_direct(args)

    if args.command == "route-b-edit":
        return _cmd_route_b_edit(args)

    if args.command == "agent-init":
        return _cmd_agent_init(args)

    if args.command == "agent-edit":
        return _cmd_agent_edit(args)

    chart = parse_rpejson(
        args.chart.read_bytes(),
        ChartSource(format=ChartFormat.RPE, chart_file=args.chart.name),
        strict=False,
    )
    program, stats = decompile_working_lines(chart)
    dsl_text = program_to_text(program)
    if args.out_dsl is not None:
        args.out_dsl.parent.mkdir(parents=True, exist_ok=True)
        args.out_dsl.write_text(dsl_text, encoding="utf-8")
    payload = {
        "n_working_lines": stats.n_working_lines,
        "raw_keyframes": stats.raw_keyframes,
        "decompiled_segments": stats.decompiled_segments,
        "compression_ratio": stats.compression_ratio,
        "max_pos_err_rpe": stats.max_pos_err_rpe,
        "max_rot_err_deg": stats.max_rot_err_deg,
        "max_alpha_err_raw": stats.max_alpha_err_raw,
        "dsl_tokens": estimate_dsl_tokens(dsl_text),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
