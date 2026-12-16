"""BeatMorph-Liner 统一命令行入口（零先验生成 `.pez` 与工作线 DSL 反编译）。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from beatmorph.core.contracts import ChartFormat, ChartSource
from beatmorph.data.parsers.rpejson import parse_rpejson
from beatmorph_liner.decompiler import decompile_working_lines
from beatmorph_liner.inference import (
    DEFAULT_3K_CHECKPOINT,
    LinerInferenceConfig,
    export_zero_prior_artifacts,
    generate_zero_prior_chart,
    load_stage1_checkpoint,
)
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
    return parser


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
