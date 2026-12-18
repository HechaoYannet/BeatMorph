"""在真实 Phira 语料上基准测试 Layer 1A 曲线简化反编译器（Step 2 准备）。"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from beatmorph_liner.decompiler import decompile_working_lines
from beatmorph_liner.serializer import estimate_dsl_tokens, program_to_text

from beatmorph.core.contracts import ChartFormat, ChartSource
from beatmorph.data.parsers.rpejson import parse_rpejson

DEFAULT_MANIFEST = Path(r"D:\otherProject\BeatMorph\data\processed\charts_clean_3000_v1.jsonl")
DEFAULT_BASE_DIR = Path(r"D:\otherProject\BeatMorph\data\processed\charts")


def _load_rows(manifest: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            if obj.get("_record") == "provenance":
                continue
            if obj.get("format") == "rpe" and obj.get("chart_path"):
                rows.append(obj)
    return rows


def _eval_one(task: tuple[dict[str, Any], str]) -> dict[str, float] | None:
    row, base_dir_str = task
    chart_path = Path(base_dir_str) / str(row["chart_path"])
    if not chart_path.exists():
        return None
    try:
        chart = parse_rpejson(
            chart_path.read_bytes(),
            ChartSource(
                chart_id=int(row["chart_id"]) if row.get("chart_id") is not None else None,
                format=ChartFormat.RPE,
                chart_file=chart_path.name,
            ),
            strict=False,
        )
        program, stats = decompile_working_lines(chart)
        tokens = estimate_dsl_tokens(program_to_text(program))
        return {
            "n_work": float(stats.n_working_lines),
            "raw_kfs": float(stats.raw_keyframes),
            "dec_segs": float(stats.decompiled_segments),
            "ratio": float(stats.compression_ratio),
            "pos_err": float(stats.max_pos_err_rpe),
            "rot_err": float(stats.max_rot_err_deg),
            "alpha_err": float(stats.max_alpha_err_raw),
            "dsl_tokens": float(tokens),
        }
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="50 谱真实工作线曲线反编译压缩率与误差基准")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    rows = _load_rows(args.manifest)
    rng = random.Random(args.seed)
    sampled = rng.sample(rows, min(args.limit, len(rows)))
    tasks = [(row, str(args.base_dir)) for row in sampled]

    results: list[dict[str, float]] = []
    skipped = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_eval_one, tasks, chunksize=2):
            if res is None:
                skipped += 1
            else:
                results.append(res)

    def _p95(vals: list[float]) -> float:
        s = sorted(vals)
        idx = min(len(s) - 1, round(0.95 * (len(s) - 1)))
        return round(s[idx], 3)

    summary = {
        "n_charts": len(results),
        "skipped": skipped,
        "total_raw_keyframes": round(sum(r["raw_kfs"] for r in results)),
        "total_decompiled_segments": round(sum(r["dec_segs"] for r in results)),
        "global_compression_ratio": round(
            sum(r["raw_kfs"] for r in results) / max(1.0, sum(r["dec_segs"] for r in results)),
            2,
        ),
        "median_chart_ratio": round(statistics.median(r["ratio"] for r in results), 2),
        "median_pos_err_rpe": round(statistics.median(r["pos_err"] for r in results), 2),
        "p95_pos_err_rpe": _p95([r["pos_err"] for r in results]),
        "median_rot_err_deg": round(statistics.median(r["rot_err"] for r in results), 2),
        "p95_rot_err_deg": _p95([r["rot_err"] for r in results]),
        "median_dsl_tokens": round(statistics.median(r["dsl_tokens"] for r in results)),
        "p95_dsl_tokens": round(_p95([r["dsl_tokens"] for r in results])),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
