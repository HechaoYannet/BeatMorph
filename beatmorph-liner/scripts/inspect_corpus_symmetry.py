"""离线抽样真实 Phira RPE 语料，统计工作线缓动与装饰线空间对称群分布（Step 1）。"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from beatmorph_liner.symmetry import ChartSymmetryReport, analyze_chart_symmetry

from beatmorph.core.contracts import ChartFormat, ChartSource
from beatmorph.data.parsers.rpejson import parse_rpejson

DEFAULT_MANIFEST = Path(r"D:\otherProject\BeatMorph\data\processed\charts_clean_3000_v1.jsonl")
DEFAULT_BASE_DIR = Path(r"D:\otherProject\BeatMorph\data\processed\charts")


def _load_manifest_rows(manifest_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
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


def _process_row(task: tuple[dict[str, Any], str]) -> ChartSymmetryReport | None:
    row, base_dir_str = task
    chart_path = Path(base_dir_str) / str(row["chart_path"])
    if not chart_path.exists():
        return None
    payload = chart_path.read_bytes()
    cid = int(row["chart_id"]) if row.get("chart_id") is not None else None
    source = ChartSource(
        chart_id=cid,
        format=ChartFormat.RPE,
        sniff_evidence="manifest_rpe",
        chart_file=chart_path.name,
        chart_sha1="survey",
    )
    try:
        chart = parse_rpejson(payload, source, strict=False)
        return analyze_chart_symmetry(chart)
    except Exception:
        return None


def _summarize(reports: list[ChartSymmetryReport]) -> dict[str, Any]:
    total_charts = len(reports)
    total_lines = sum(r.total_lines for r in reports)
    total_work = sum(r.working_lines for r in reports)
    total_driver = sum(r.driver_only_lines for r in reports)
    total_decor = sum(r.decor_lines for r in reports)
    work_kfs = sum(r.working_keyframes_total for r in reports)
    work_nonlin = sum(r.working_nonlinear_keyframes for r in reports)
    decor_kfs = sum(r.decor_keyframes_total for r in reports)

    decor_father = sum(r.decor_father_tree_lines for r in reports)
    decor_rot = sum(r.decor_rotational_orbit_lines for r in reports)
    decor_lat = sum(r.decor_lattice_lines for r in reports)
    decor_mir = sum(r.decor_mirror_pair_lines for r in reports)
    decor_wave = sum(r.decor_phase_wave_lines for r in reports)
    decor_grouped = sum(r.decor_grouped_any_lines for r in reports)
    decor_win_grouped = sum(r.decor_windowed_grouped_lines for r in reports)
    decor_ungrouped = sum(r.decor_ungrouped_lines for r in reports)
    charts_with_decor = sum(1 for r in reports if r.decor_lines > 0)

    def _pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 2) if den > 0 else 0.0

    return {
        "n_charts": total_charts,
        "charts_with_decor": charts_with_decor,
        "charts_with_decor_pct": _pct(charts_with_decor, total_charts),
        "total_lines": total_lines,
        "working_lines": total_work,
        "driver_only_lines": total_driver,
        "decor_lines": total_decor,
        "decor_line_ratio_pct": _pct(total_decor, total_lines),
        "median_working_lines": statistics.median(r.working_lines for r in reports),
        "median_decor_lines": statistics.median(r.decor_lines for r in reports),
        "working_keyframes_total": work_kfs,
        "working_nonlinear_keyframes": work_nonlin,
        "working_nonlinear_pct": _pct(work_nonlin, work_kfs),
        "decor_keyframes_total": decor_kfs,
        "decor_father_tree_lines": decor_father,
        "decor_father_tree_pct": _pct(decor_father, total_decor),
        "decor_rotational_orbit_lines": decor_rot,
        "decor_rotational_orbit_pct": _pct(decor_rot, total_decor),
        "decor_lattice_lines": decor_lat,
        "decor_lattice_pct": _pct(decor_lat, total_decor),
        "decor_mirror_pair_lines": decor_mir,
        "decor_mirror_pair_pct": _pct(decor_mir, total_decor),
        "decor_phase_wave_lines": decor_wave,
        "decor_phase_wave_pct": _pct(decor_wave, total_decor),
        "decor_grouped_any_lines": decor_grouped,
        "decor_grouped_any_pct": _pct(decor_grouped, total_decor),
        "decor_windowed_grouped_lines": decor_win_grouped,
        "decor_windowed_grouped_pct": _pct(decor_win_grouped, total_decor),
        "decor_ungrouped_lines": decor_ungrouped,
        "decor_ungrouped_pct": _pct(decor_ungrouped, total_decor),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="勘探真实 Phira RPE 谱面的工作线与装饰线空间对称群分布"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    rows = _load_manifest_rows(args.manifest)
    rng = random.Random(args.seed)
    sampled_rows = rng.sample(rows, args.limit) if len(rows) > args.limit else rows
    tasks = [(row, str(args.base_dir)) for row in sampled_rows]

    reports: list[ChartSymmetryReport] = []
    skipped = 0
    if args.workers <= 1:
        for task in tasks:
            res = _process_row(task)
            if res is None:
                skipped += 1
            else:
                reports.append(res)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(_process_row, tasks, chunksize=4):
                if res is None:
                    skipped += 1
                else:
                    reports.append(res)

    summary = _summarize(reports)
    summary["skipped"] = skipped
    summary["seed"] = args.seed
    summary["manifest"] = str(args.manifest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
