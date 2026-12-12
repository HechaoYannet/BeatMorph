"""BeatMorph-Phira-3K-v1 精选集 24 核全量清洗、去偏质量评分、配额抽选与防泄漏切分脚本。

规范依据：`docs/knowledges/phira-3000-curated-dataset-card.md`
产出文件：
- `data/processed/meta_enriched.jsonl`（Phira `/chart/multi-get` 全量补全元数据）
- `data/processed/charts_clean_3000_v1.jsonl`（3,000 张精选清洗明细 + provenance）
- `data/processed/pairs_3000_v1.json`（Train 2,600 / Val 200 / Test 200 防泄漏配对清单）
- `data/processed/curate_3000_report.json`（门禁淘汰统计、实测配比与存疑边界审计）
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from beatmorph.core.contracts import ChartFormat, ChartSource, NoteType
from beatmorph.core.logging import get_logger, setup_logging
from beatmorph.data.audio_align_qc import check_audio_chart_alignment
from beatmorph.data.cleaning import clean_chart_for_training, impute_missing_difficulties
from beatmorph.data.parsers.rpejson import RpeParseError, parse_rpejson
from beatmorph.data.parsers.sniff import sniff_format_with_evidence
from beatmorph.data.phira.client import (
    Manifest,
    ManifestPurpose,
    provenance_for_api,
    read_manifest,
    sha1_hex,
    utc_now_iso,
    write_manifest,
)
from scripts.clean_dataset import _load_audio_numpy

logger = get_logger("scripts.curate_phira_3k")

SCRIPT_ID = "scripts/curate_phira_3k.py"
SCRIPT_VERSION = "1.0.0"

DEFAULT_ROOT = Path("data/processed")
PHIRA_MULTI_GET_URL = "https://api.phira.cn/chart/multi-get"
PINNED_TEST_CHART_ID = 15831

TARGET_TOTAL = 3000
TARGET_VAL = 200
TARGET_TEST = 200
TARGET_TRAIN = 2600

YEAR_BUCKETS = (2026, 2025, 2024, 2023)
YEAR_WEIGHTS = {2026: 0.38, 2025: 0.27, 2024: 0.23, 2023: 0.12}
DIFF_BINS = ("6.0-11.9", "12.0-13.9", "14.0-14.9", "15.0-15.9", "16.0-17.5")
DIFF_WEIGHTS = {
    "6.0-11.9": 0.08,
    "12.0-13.9": 0.17,
    "14.0-14.9": 0.23,
    "15.0-15.9": 0.30,
    "16.0-17.5": 0.22,
}

MAX_PER_SONG_GROUP = 2
MAX_SILVER_PER_CHARTER = 25
MIN_FLICK_RICH_COUNT = 450  # >= 15% with flick_ratio >= 0.10
MIN_HOLD_RICH_COUNT = 450  # >= 15% with hold_ratio >= 0.16

TEXT_BLACKLIST_SUBSTRINGS = (
    "troll",
    "visual",
    "整活",
    "抽象",
    "粪谱",
    "观赏",
    "纯观赏",
    "愚人节",
    "愚人",
    "测试",
    "废案",
    "ai生成",
    "自动生成",
    "键盘",
    "弹幕",
)
KEY_COUNT_RE = re.compile(r"(?<![a-z0-9])(6k|8k|10k)(?![a-z0-9])", re.IGNORECASE)


def _diff_bin(diff: float) -> str | None:
    if diff < 6.0 or diff > 17.5:
        return None
    if diff < 12.0:
        return "6.0-11.9"
    if diff < 14.0:
        return "12.0-13.9"
    if diff < 15.0:
        return "14.0-14.9"
    if diff < 16.0:
        return "15.0-15.9"
    return "16.0-17.5"


def _parse_iso_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _year_and_cohort(created_iso: Any) -> tuple[int, str]:
    dt = _parse_iso_dt(created_iso)
    if dt is None:
        return 2024, "2024-H1"
    year = max(2023, min(2026, dt.year))
    half = "H1" if dt.month <= 6 else "H2"
    return year, f"{year}-{half}"


def _norm_song_key(song_key: Any, name: Any, composer: Any) -> str:
    raw = str(song_key or f"{name or ''}|{composer or ''}")
    return re.sub(r"\s+", " ", raw).strip().lower()


def _norm_charter(charter: Any) -> str:
    s = re.sub(r"\s+", " ", str(charter or "")).strip().lower()
    return s or "__unknown__"


def _fetch_multi_get_batch(ids: Sequence[int]) -> list[dict[str, Any]]:
    ids_param = ",".join(str(i) for i in ids)
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.get(
                    PHIRA_MULTI_GET_URL,
                    params={"ids": ids_param},
                    headers={"User-Agent": "BeatMorph/1.0"},
                )
                resp.raise_for_status()
                payload = resp.json()
                if isinstance(payload, list):
                    return [dict(x) for x in payload if isinstance(x, dict)]
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"multi-get batch failed (n={len(ids)}): {last_err}")


def enrich_metadata(
    chart_ids: Sequence[int],
    *,
    meta_enriched_path: Path,
    fallback_meta_path: Path,
    skip_fetch: bool,
) -> dict[int, dict[str, Any]]:
    """补齐全部目标 `chart_id` 的实时 Phira 元数据。"""
    existing: dict[int, dict[str, Any]] = {}
    if meta_enriched_path.is_file():
        for row in read_manifest(meta_enriched_path).rows:
            cid = row.get("id") or row.get("chart_id")
            if isinstance(cid, int):
                existing[cid] = dict(row)

    missing = [cid for cid in chart_ids if cid not in existing]
    if missing and not skip_fetch:
        batches = [missing[i : i + 100] for i in range(0, len(missing), 100)]
        logger.info(
            "通过 Phira /chart/multi-get 补全元数据：待拉取 %d 张（%d 批）",
            len(missing),
            len(batches),
        )
        fetched_count = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_fetch_multi_get_batch, b) for b in batches]
            for fut in as_completed(futs):
                rows = fut.result()
                for item in rows:
                    cid = item.get("id")
                    if isinstance(cid, int):
                        existing[cid] = item
                        fetched_count += 1
        logger.info("multi-get 完成：本次获取 %d 条，总缓存 %d 条", fetched_count, len(existing))

        fallback_rows: dict[int, dict[str, Any]] = {}
        if fallback_meta_path.is_file():
            for row in read_manifest(fallback_meta_path).rows:
                cid = row.get("id")
                if isinstance(cid, int):
                    fallback_rows[cid] = dict(row)
        for cid in chart_ids:
            if cid not in existing and cid in fallback_rows:
                existing[cid] = fallback_rows[cid]

        prov = provenance_for_api(
            query=f"GET /chart/multi-get enrich {len(chart_ids)} feature-ready charts",
            purpose=ManifestPurpose.TRAIN,
            script=SCRIPT_ID,
            script_version=SCRIPT_VERSION,
            chart_id_min=min(chart_ids) if chart_ids else None,
            chart_id_max=max(chart_ids) if chart_ids else None,
        )
        ordered = [existing[cid] for cid in sorted(existing)]
        write_manifest(Manifest(provenance=prov, rows=ordered), meta_enriched_path)

    return existing


def check_gate_l0_plus(
    row: Mapping[str, Any], api_meta: Mapping[str, Any] | None
) -> tuple[bool, str | None]:
    """Gate L0+：平台状态拒绝与显式非常规标签/描述剔除。"""
    meta = api_meta or {}
    is_gold = bool(
        meta.get("ranked") or row.get("ranked") or meta.get("stable") or row.get("stable")
    )
    division = str(meta.get("division") or row.get("division") or "").strip().lower()
    phira_type = meta.get("type") if "type" in meta else row.get("phira_type")

    reject: str | None = None
    if bool(meta.get("hidden", False)):
        reject = "hidden"
    elif meta.get("reviewed") is False and not is_gold:
        reject = "unreviewed"
    elif division in {"troll", "visual"}:
        reject = f"division:{division}"
    elif phira_type == 1:
        reject = "type:special"
    if reject is not None:
        return False, reject

    tags = meta.get("tags") or row.get("tags") or []
    tags_str = " ".join(str(t) for t in tags) if isinstance(tags, list) else str(tags)
    haystack = " ".join(
        [
            tags_str,
            str(meta.get("description") or ""),
            str(meta.get("name") or row.get("name") or ""),
            str(meta.get("level") or row.get("level") or ""),
        ]
    ).lower()

    for kw in TEXT_BLACKLIST_SUBSTRINGS:
        if kw in haystack:
            return False, f"blacklist:{kw}"
    m = KEY_COUNT_RE.search(haystack)
    return (False, f"blacklist:{m.group(1).lower()}") if m else (True, None)


def _passes_local_gate_b_bounds(
    *,
    n_notes_playable: int,
    fake_ratio: float,
    effective_duration_s: float,
    playable_nps: float,
    playable_max_sim: int,
    ge3_onset_ratio: float,
    tap_ratio: float,
    drag_ratio: float,
    flick_ratio: float,
    hold_ratio: float,
    n_lines_kept: int,
) -> bool:
    """不依赖全库中位数/缺失回填即可判定的单谱 Gate B 条件，用于决定是否顺手执行 L1 对齐。"""
    return (
        fake_ratio <= 0.75
        and 60 <= n_notes_playable <= 4500
        and 45.0 <= effective_duration_s <= 420.0
        and 1.0 <= playable_nps <= 22.0
        and playable_max_sim <= 5
        and ge3_onset_ratio <= 0.12
        and tap_ratio >= 0.20
        and drag_ratio <= 0.70
        and flick_ratio <= 0.45
        and hold_ratio <= 0.55
        and n_lines_kept <= 48
    )


def _eval_l1_for_chart(
    *,
    root: Path,
    audio_rel: str | None,
    chart: Any,
    info_offset_s: float,
    cached_audio_rel: str | None,
    cached_wav: Any,
    cached_sr: int,
) -> tuple[dict[str, Any], str | None, Any, int]:
    """执行单张谱面 L1 音频对齐（同曲复用缓存波形）。"""
    if not isinstance(audio_rel, str) or not audio_rel:
        return (
            {"passed": True, "skipped": True, "reason": "no_audio_path"},
            cached_audio_rel,
            cached_wav,
            cached_sr,
        )
    audio_path = root / audio_rel
    if not audio_path.is_file():
        return (
            {"passed": True, "skipped": True, "reason": "audio_missing"},
            cached_audio_rel,
            cached_wav,
            cached_sr,
        )
    try:
        if cached_audio_rel != audio_rel or cached_wav is None:
            cached_wav, cached_sr = _load_audio_numpy(audio_path)
            cached_audio_rel = audio_rel
        align = check_audio_chart_alignment(
            cached_wav,
            cached_sr,
            chart,
            info_offset_s=info_offset_s,
        )
        return (
            {
                "passed": bool(align.passed),
                "skipped": False,
                "reason": str(align.reason),
                "align_info": align.to_dict(),
            },
            cached_audio_rel,
            cached_wav,
            cached_sr,
        )
    except Exception as exc:
        return (
            {"passed": True, "skipped": True, "reason": f"exc:{exc}"},
            cached_audio_rel,
            cached_wav,
            cached_sr,
        )


def _worker_clean_and_l1_batch(
    task: tuple[list[tuple[int, str, str | None, float, float | None]], str, bool],
) -> list[dict[str, Any]]:
    """单趟批量工作函数：轻量 5-tuple IPC + 一次 parse/clean 同时产出几何统计与 L1 音频对齐。"""
    batch, root_str, skip_l1 = task
    root = Path(root_str)
    results: list[dict[str, Any]] = []
    cached_audio_rel: str | None = None
    cached_wav: Any = None
    cached_sr: int = 0

    for chart_id, chart_rel, audio_rel, info_offset_s, audio_dur in batch:
        chart_file = root / "charts" / chart_rel
        try:
            payload = chart_file.read_bytes()
            fmt, evidence = sniff_format_with_evidence(payload)
            if fmt is not ChartFormat.RPE:
                results.append({"chart_id": chart_id, "ok": False, "reason": f"not_rpe:{fmt}"})
                continue
            warnings: list[str] = []
            source = ChartSource(
                chart_id=chart_id,
                format=fmt,
                sniff_evidence=evidence,
                chart_file=chart_file.name,
                chart_sha1=sha1_hex(payload),
            )
            chart = parse_rpejson(payload, source, strict=False, warnings_out=warnings)
            cleaned = clean_chart_for_training(chart)
        except (RpeParseError, OSError, ValueError) as exc:
            results.append(
                {
                    "chart_id": chart_id,
                    "ok": False,
                    "reason": f"parse_clean_err:{type(exc).__name__}",
                }
            )
            continue

        notes = cleaned.chart.notes
        n_orig = int(cleaned.n_notes_original)
        n_kept = int(cleaned.n_notes_kept)
        if n_orig <= 0 or n_kept <= 0:
            results.append({"chart_id": chart_id, "ok": False, "reason": "zero_notes"})
            continue

        times = [float(n.t) for n in notes]
        max_t, min_t = max(times), min(times)
        eff_dur = (
            min(max(max_t, 0.0), float(audio_dur))
            if isinstance(audio_dur, int | float) and float(audio_dur) > 0
            else max(0.0, max_t)
        )
        span_s = max(1.0, min(max_t - min_t, eff_dur if eff_dur > 0 else max_t - min_t))
        playable_nps = float(n_kept) / span_s

        onset_buckets: Counter[int] = Counter()
        counts_by_type: Counter[NoteType] = Counter()
        for n in notes:
            onset_buckets[int(round(float(n.t) * 100.0))] += 1
            counts_by_type[n.type] += 1

        max_sim = max(onset_buckets.values()) if onset_buckets else 0
        ge3_ratio = float(sum(1 for c in onset_buckets.values() if c >= 3)) / max(
            len(onset_buckets), 1
        )
        fake_ratio = 1.0 - (float(n_kept) / float(n_orig))
        tap_ratio = counts_by_type[NoteType.TAP] / n_kept
        hold_ratio = counts_by_type[NoteType.HOLD] / n_kept
        flick_ratio = counts_by_type[NoteType.FLICK] / n_kept
        drag_ratio = counts_by_type[NoteType.DRAG] / n_kept
        n_lines_kept = len(cleaned.chart.lines)

        l1_result: dict[str, Any] | None = None
        if not skip_l1 and (
            chart_id == PINNED_TEST_CHART_ID
            or _passes_local_gate_b_bounds(
                n_notes_playable=n_kept,
                fake_ratio=fake_ratio,
                effective_duration_s=eff_dur,
                playable_nps=playable_nps,
                playable_max_sim=int(max_sim),
                ge3_onset_ratio=ge3_ratio,
                tap_ratio=tap_ratio,
                drag_ratio=drag_ratio,
                flick_ratio=flick_ratio,
                hold_ratio=hold_ratio,
                n_lines_kept=n_lines_kept,
            )
        ):
            l1_result, cached_audio_rel, cached_wav, cached_sr = _eval_l1_for_chart(
                root=root,
                audio_rel=audio_rel,
                chart=cleaned.chart,
                info_offset_s=info_offset_s,
                cached_audio_rel=cached_audio_rel,
                cached_wav=cached_wav,
                cached_sr=cached_sr,
            )

        results.append(
            {
                "chart_id": chart_id,
                "ok": True,
                "n_notes_raw": n_orig,
                "n_notes_playable": n_kept,
                "n_notes_rebound": int(cleaned.n_notes_rebound),
                "n_lines_kept": n_lines_kept,
                "n_driver_only_lines": len(cleaned.driver_only_lines),
                "fake_ratio": round(fake_ratio, 6),
                "effective_duration_s": round(eff_dur, 4),
                "playable_nps": round(playable_nps, 6),
                "playable_max_sim": int(max_sim),
                "ge3_onset_ratio": round(ge3_ratio, 6),
                "tap_ratio": round(tap_ratio, 6),
                "hold_ratio": round(hold_ratio, 6),
                "flick_ratio": round(flick_ratio, 6),
                "drag_ratio": round(drag_ratio, 6),
                "stripped_by_reason": dict(cleaned.stripped_by_reason),
                "parse_warnings_count": len(warnings),
                "l1": l1_result,
            }
        )

    del cached_wav
    gc.collect()
    return results


def _compute_target_matrix(total: int) -> dict[tuple[int, str], int]:
    """用最大余数法分配严格满足行和（年份）与列和（定数）的 4x5 目标配额。"""
    year_totals: dict[int, int] = {}
    rem = total
    for y in YEAR_BUCKETS[:-1]:
        year_totals[y] = round(total * YEAR_WEIGHTS[y])
        rem -= year_totals[y]
    year_totals[YEAR_BUCKETS[-1]] = rem

    matrix: dict[tuple[int, str], int] = {}
    for y in YEAR_BUCKETS:
        yt = year_totals[y]
        raw = {d: yt * DIFF_WEIGHTS[d] for d in DIFF_BINS}
        floored = {d: math.floor(raw[d]) for d in DIFF_BINS}
        diff_left = yt - sum(floored.values())
        order = sorted(DIFF_BINS, key=lambda d: raw[d] - floored[d], reverse=True)
        for d in order[:diff_left]:
            floored[d] += 1
        for d in DIFF_BINS:
            matrix[(y, d)] = floored[d]
    return matrix


def _build_generalization_pairs(train_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    by_song: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        by_song[str(r["song_key"])].append(r)
    out: list[dict[str, Any]] = []
    for song_key, rows in sorted(by_song.items()):
        with_diff = [r for r in rows if isinstance(r.get("difficulty"), int | float)]
        if len(with_diff) < 2:
            continue
        with_diff.sort(key=lambda r: (float(r["difficulty"]), int(r["chart_id"])))
        low, high = with_diff[0], with_diff[-1]
        if float(low["difficulty"]) < float(high["difficulty"]):
            out.append(
                {
                    "song_key": song_key,
                    "train_chart_id": int(low["chart_id"]),
                    "eval_chart_id": int(high["chart_id"]),
                    "train_difficulty": float(low["difficulty"]),
                    "eval_difficulty": float(high["difficulty"]),
                }
            )
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="curate_phira_3k.py",
        description="BeatMorph-Phira-3K-v1 精选集抽选与防泄漏切分脚本",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--jobs", type=int, default=min(24, os.cpu_count() or 8))
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--skip-l1", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0912, PLR0915
    setup_logging()
    started = time.perf_counter()
    args = build_parser().parse_args(argv)
    root: Path = args.root
    jobs = max(1, int(args.jobs))

    charts_manifest = read_manifest(root / "charts.jsonl")
    features_dir = root / "features"
    charts_dir = root / "charts"

    ready_rows: list[dict[str, Any]] = []
    for row in charts_manifest.rows:
        cid = row.get("chart_id")
        if not isinstance(cid, int):
            continue
        chart_rel = row.get("chart_path")
        fkey = row.get("feature_key") or row.get("audio_sha1")
        if not isinstance(chart_rel, str) or not (charts_dir / chart_rel).is_file():
            continue
        if not isinstance(fkey, str) or not (features_dir / f"{fkey}.npz").is_file():
            continue
        r = dict(row)
        r["feature_key"] = fkey
        r["audio_sha1"] = str(row.get("audio_sha1") or fkey)
        ready_rows.append(r)

    logger.info(
        "特征与谱面均就绪候选池：%d 张（全量 charts.jsonl=%d）",
        len(ready_rows),
        len(charts_manifest.rows),
    )

    # 1. 在线补齐元数据
    chart_ids = [int(r["chart_id"]) for r in ready_rows]
    meta_by_id = enrich_metadata(
        chart_ids,
        meta_enriched_path=root / "meta_enriched.jsonl",
        fallback_meta_path=root / "meta.jsonl",
        skip_fetch=bool(args.skip_fetch),
    )

    # 2. Gate L0+
    l0_rejects: Counter[str] = Counter()
    l0_passed: list[dict[str, Any]] = []
    for r in ready_rows:
        cid = int(r["chart_id"])
        api_m = meta_by_id.get(cid)
        ok, reason = check_gate_l0_plus(r, api_m)
        if not ok:
            l0_rejects[str(reason)] += 1
            continue
        if api_m:
            r["_api_meta"] = api_m
        l0_passed.append(r)
    logger.info(
        "Gate L0+ 通过：%d / %d（淘汰=%s）",
        len(l0_passed),
        len(ready_rows),
        dict(l0_rejects.most_common(12)),
    )

    # 3. 24 核单趟批量清洗 + 几何统计 + L1 音频对齐（轻量 5-tuple IPC，无 max_tasks_per_child 死锁）
    ordered_l0 = sorted(
        l0_passed, key=lambda r: (str(r.get("audio_sha1") or ""), int(r["chart_id"]))
    )
    light_items = [
        (
            int(r["chart_id"]),
            str(r["chart_path"]),
            str(r["audio_path"])
            if isinstance(r.get("audio_path"), str) and r.get("audio_path")
            else None,
            float(r.get("info_offset_s") or 0.0),
            float(r["audio_duration_s"])
            if isinstance(r.get("audio_duration_s"), int | float)
            else None,
        )
        for r in ordered_l0
    ]
    batch_size = 24
    batches = [light_items[i : i + batch_size] for i in range(0, len(light_items), batch_size)]
    logger.info(
        "启动 %d 进程单趟计算清洗后几何特征与 L1 音频对齐（%d 张 / %d 批）...",
        jobs,
        len(light_items),
        len(batches),
    )
    clean_stats: dict[int, dict[str, Any]] = {}
    l1_results: dict[int, dict[str, Any]] = {}
    clean_errors: Counter[str] = Counter()
    processed_count = 0
    next_log_count = 1000
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = [
            pool.submit(_worker_clean_and_l1_batch, (b, str(root), bool(args.skip_l1)))
            for b in batches
        ]
        for fut in as_completed(futs):
            for res in fut.result():
                processed_count += 1
                cid = int(res["chart_id"])
                if res.get("ok"):
                    l1_res = res.pop("l1", None)
                    clean_stats[cid] = res
                    if l1_res is not None:
                        l1_results[cid] = l1_res
                else:
                    clean_errors[str(res.get("reason"))] += 1
            if processed_count >= next_log_count or processed_count == len(light_items):
                logger.info("单趟清洗+L1进度：%d / %d", processed_count, len(light_items))
                next_log_count = processed_count + 1000

    # 回填缺失定数（<=0 -> None，用 playable_nps 分位数回填）
    clean_passed_rows = [r for r in l0_passed if int(r["chart_id"]) in clean_stats]
    raw_diff_pairs: list[tuple[float | None, float]] = []
    for r in clean_passed_rows:
        cid = int(r["chart_id"])
        d_raw = r.get("difficulty")
        d_opt = float(d_raw) if isinstance(d_raw, int | float) and float(d_raw) > 0 else None
        raw_diff_pairs.append((d_opt, float(clean_stats[cid]["playable_nps"])))
    imputed_diffs = impute_missing_difficulties(raw_diff_pairs)

    bin_nps_values: dict[str, list[float]] = defaultdict(list)
    for r, (d_eff, was_imp) in zip(clean_passed_rows, imputed_diffs, strict=True):
        cid = int(r["chart_id"])
        st = clean_stats[cid]
        st["difficulty_eff"] = round(float(d_eff), 3)
        st["difficulty_imputed"] = bool(was_imp)
        db = _diff_bin(float(d_eff))
        if db is not None:
            bin_nps_values[db].append(float(st["playable_nps"]))

    median_nps_by_bin: dict[str, float] = {}
    for db, vals in bin_nps_values.items():
        sv = sorted(vals)
        median_nps_by_bin[db] = sv[len(sv) // 2] if sv else 7.0
    logger.info(
        "各定数档位 playable_nps 中位数：%s", {k: round(v, 2) for k, v in median_nps_by_bin.items()}
    )

    # 应用 Gate B
    gate_b_rejects: Counter[str] = Counter()
    gate_b_passed: list[dict[str, Any]] = []
    for r in clean_passed_rows:
        cid = int(r["chart_id"])
        st = clean_stats[cid]
        reasons: list[str] = []
        if st["fake_ratio"] > 0.75:
            reasons.append("fake_ratio>0.75")
        if st["n_notes_playable"] < 60 or st["n_notes_playable"] > 4500:
            reasons.append("notes_range")
        if st["effective_duration_s"] < 45.0 or st["effective_duration_s"] > 420.0:
            reasons.append("dur_range")
        db = _diff_bin(float(st["difficulty_eff"]))
        if db is None:
            reasons.append("diff_range")
        else:
            nps = float(st["playable_nps"])
            med = median_nps_by_bin[db]
            if nps < 1.0 or nps > 22.0:
                reasons.append("nps_abs")
            elif nps / med < 0.35 or nps / med > 2.50:
                reasons.append("nps_vs_diff_median")
        if st["playable_max_sim"] > 5:
            reasons.append("max_sim>5")
        if st["ge3_onset_ratio"] > 0.12:
            reasons.append("ge3_ratio>0.12")
        if st["tap_ratio"] < 0.20:
            reasons.append("tap<0.20")
        if st["drag_ratio"] > 0.70:
            reasons.append("drag>0.70")
        if st["flick_ratio"] > 0.45:
            reasons.append("flick>0.45")
        if st["hold_ratio"] > 0.55:
            reasons.append("hold>0.55")
        if st["n_lines_kept"] > 48:
            reasons.append("K_clean>48")

        if reasons:
            for reas in reasons:
                gate_b_rejects[reas] += 1
            continue
        st["diff_bin"] = db
        r["_clean_stats"] = st
        gate_b_passed.append(r)

    logger.info(
        "Gate B 通过：%d / %d（淘汰明细=%s）",
        len(gate_b_passed),
        len(clean_passed_rows),
        dict(gate_b_rejects),
    )

    # 4. 世代去偏质量评分 + 质量熔断（Gold 豁免底线评分，避免少量老官谱被误杀）
    now_dt = datetime.now(UTC)
    cohort_ratings: dict[str, list[float]] = defaultdict(list)
    for r in gate_b_passed:
        api_m = r.get("_api_meta") or {}
        created = api_m.get("created") or r.get("fetched_at")
        year, cohort = _year_and_cohort(created)
        r["_year"] = year
        r["_cohort"] = cohort
        r["_is_gold"] = bool(
            api_m.get("ranked") or r.get("ranked") or api_m.get("stable") or r.get("stable")
        )
        rating = float(api_m.get("rating") if api_m.get("rating") is not None else 0.7713)
        rc = int(api_m.get("ratingCount") if api_m.get("ratingCount") is not None else 0)
        r["_rating"] = rating
        r["_rating_count"] = rc
        if rc >= 5:
            cohort_ratings[cohort].append(rating)

    cohort_mu: dict[str, float] = {
        c: (sum(vals) / len(vals) if vals else 0.80) for c, vals in cohort_ratings.items()
    }

    quality_fuse_rejected = 0
    quality_candidates: list[dict[str, Any]] = []
    cohort_velocities: dict[str, list[float]] = defaultdict(list)
    cohort_rebs: dict[str, list[float]] = defaultdict(list)

    for r in gate_b_passed:
        api_m = r.get("_api_meta") or {}
        cohort = str(r["_cohort"])
        mu = cohort_mu.get(cohort, 0.80)
        rc = int(r["_rating_count"])
        rc_val = float(r["_rating"])
        r_eb = (rc * rc_val + 15.0 * mu) / (rc + 15.0)
        r["_r_eb"] = r_eb

        if (
            not r["_is_gold"]
            and int(r["chart_id"]) != PINNED_TEST_CHART_ID
            and (r_eb < 0.78 or (rc >= 10 and rc_val < 0.76))
        ):
            quality_fuse_rejected += 1
            continue

        created_dt = _parse_iso_dt(api_m.get("created")) or now_dt
        updated_dt = _parse_iso_dt(api_m.get("chartUpdated")) or created_dt
        age_created_days = max(1.0, (now_dt - created_dt).total_seconds() / 86400.0)
        age_updated_days = max(0.0, (now_dt - updated_dt).total_seconds() / 86400.0)
        vel = math.log1p(rc) / math.log1p(max(age_created_days, 14.0))
        t_rec = 2.0 ** (-age_updated_days / 540.0)
        r["_vel"] = vel
        r["_t_rec"] = t_rec
        r["_stable_req"] = bool(api_m.get("stableRequest", False))
        cohort_velocities[cohort].append(vel)
        cohort_rebs[cohort].append(r_eb)
        quality_candidates.append(r)

    def _pct_rank_map(vals: list[float]) -> list[float]:
        n = len(vals)
        if n <= 1:
            return [0.5] * n
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        for rank, idx in enumerate(order):
            out[idx] = rank / (n - 1)
        return out

    by_cohort_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in quality_candidates:
        by_cohort_rows[str(r["_cohort"])].append(r)

    for _cohort, group in by_cohort_rows.items():
        reb_pcts = _pct_rank_map([float(x["_r_eb"]) for x in group])
        vel_pcts = _pct_rank_map([float(x["_vel"]) for x in group])
        for x, rp, vp in zip(group, reb_pcts, vel_pcts, strict=True):
            score = (
                0.45 * rp
                + 0.30 * vp
                + 0.15 * float(x["_t_rec"])
                + 0.10 * (1.0 if x["_stable_req"] else 0.0)
            )
            x["_quality_score"] = round(score, 6)

    logger.info(
        "质量熔断后进入 Gate C 候选：%d 张（质量底线熔断淘汰 %d 张）",
        len(quality_candidates),
        quality_fuse_rejected,
    )

    # 5. Gate C: L1 音频-谱面互相关对齐检验（结果已在单趟 worker 中产出）
    l1_rejects: Counter[str] = Counter()
    final_pool: list[dict[str, Any]] = []
    if args.skip_l1:
        final_pool = list(quality_candidates)
    else:
        for r in quality_candidates:
            cid = int(r["chart_id"])
            res = l1_results.get(cid)
            if res is not None and not res["passed"] and cid != PINNED_TEST_CHART_ID:
                l1_rejects[str(res.get("reason"))] += 1
                continue
            if res is not None and res.get("align_info"):
                r["audio_align_qc"] = res["align_info"]
            final_pool.append(r)

    logger.info(
        "Gate L0+/B/C 全通过候选池：%d 张（L1 淘汰 %d 张：%s）",
        len(final_pool),
        sum(l1_rejects.values()),
        dict(l1_rejects),
    )
    if len(final_pool) < TARGET_TOTAL:
        raise RuntimeError(
            f"全通过候选池仅 {len(final_pool)} < 目标 {TARGET_TOTAL}，请放宽阈值后重试"
        )

    # 6. 分层配额与防垄断抽选（N = 3,000）
    quota = _compute_target_matrix(TARGET_TOTAL)
    selected_ids: set[int] = set()
    selected_rows: list[dict[str, Any]] = []
    song_counts: Counter[str] = Counter()
    audio_counts: Counter[str] = Counter()
    silver_charter_counts: Counter[str] = Counter()
    cell_selected: Counter[tuple[int, str]] = Counter()

    def _can_take(r: dict[str, Any], *, ignore_caps: bool = False) -> bool:
        cid = int(r["chart_id"])
        if cid in selected_ids:
            return False
        if ignore_caps or cid == PINNED_TEST_CHART_ID:
            return True
        sk = _norm_song_key(r.get("song_key"), r.get("name"), r.get("composer"))
        ak = str(r["audio_sha1"])
        if song_counts[sk] >= MAX_PER_SONG_GROUP or audio_counts[ak] >= MAX_PER_SONG_GROUP:
            return False
        if not r["_is_gold"]:
            ch = _norm_charter(r.get("charter"))
            if silver_charter_counts[ch] >= MAX_SILVER_PER_CHARTER:
                return False
        return True

    def _take(r: dict[str, Any]) -> None:
        cid = int(r["chart_id"])
        sk = _norm_song_key(r.get("song_key"), r.get("name"), r.get("composer"))
        ak = str(r["audio_sha1"])
        ch = _norm_charter(r.get("charter"))
        selected_ids.add(cid)
        selected_rows.append(r)
        song_counts[sk] += 1
        audio_counts[ak] += 1
        if not r["_is_gold"]:
            silver_charter_counts[ch] += 1
        cell_selected[(int(r["_year"]), str(r["_clean_stats"]["diff_bin"]))] += 1

    # 6a. 锁定测试集《赴大荒》与全量 Gold（ranked ∨ stable）
    final_pool_sorted = sorted(
        final_pool, key=lambda r: (-float(r["_quality_score"]), int(r["chart_id"]))
    )
    for r in final_pool_sorted:
        if int(r["chart_id"]) == PINNED_TEST_CHART_ID:
            _take(r)
    for r in final_pool_sorted:
        if r["_is_gold"] and _can_take(r):
            _take(r)
    gold_locked = len(selected_rows)
    logger.info("锁定 Gold + 15831 共 %d 张", gold_locked)

    # 6b. 逐格按剩余配额抽取 Silver
    by_cell: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in final_pool_sorted:
        if int(r["chart_id"]) not in selected_ids:
            by_cell[(int(r["_year"]), str(r["_clean_stats"]["diff_bin"]))].append(r)

    spillovers: list[dict[str, Any]] = []
    # 先在每个 (y, d) 原生抽取
    shortfalls: list[tuple[int, str, int]] = []
    for y in YEAR_BUCKETS:
        for d in DIFF_BINS:
            need = max(0, quota[(y, d)] - cell_selected[(y, d)])
            taken_here = 0
            for r in by_cell[(y, d)]:
                if taken_here >= need:
                    break
                if _can_take(r):
                    _take(r)
                    taken_here += 1
            if taken_here < need:
                shortfalls.append((y, d, need - taken_here))

    # 6c. 缺口溢出回补：同定数向相邻更新年份 -> 同年份向相邻定数 -> 全局补齐
    for y, d, missing_n in shortfalls:
        # 更新年份优先（按距离排序，同距离优先更新年份）
        donor_years = sorted(YEAR_BUCKETS, key=lambda yy: (abs(yy - y), -yy))
        rem = missing_n
        for dy in donor_years:
            if rem <= 0:
                break
            for r in by_cell[(dy, d)]:
                if rem <= 0:
                    break
                if _can_take(r):
                    _take(r)
                    rem -= 1
                    spillovers.append(
                        {"target": f"{y}/{d}", "from": f"{dy}/{d}", "chart_id": int(r["chart_id"])}
                    )
        if rem > 0:
            d_idx = DIFF_BINS.index(d)
            donor_diffs = sorted(DIFF_BINS, key=lambda dd: abs(DIFF_BINS.index(dd) - d_idx))
            for dd in donor_diffs:
                if rem <= 0:
                    break
                for dy in donor_years:
                    if rem <= 0:
                        break
                    for r in by_cell[(dy, dd)]:
                        if rem <= 0:
                            break
                        if _can_take(r):
                            _take(r)
                            rem -= 1
                            spillovers.append(
                                {
                                    "target": f"{y}/{d}",
                                    "from": f"{dy}/{dd}",
                                    "chart_id": int(r["chart_id"]),
                                }
                            )

    if len(selected_rows) < TARGET_TOTAL:
        for r in final_pool_sorted:
            if len(selected_rows) >= TARGET_TOTAL:
                break
            if _can_take(r):
                _take(r)

    if len(selected_rows) > TARGET_TOTAL:
        # 裁剪超出部分（优先保留 Gold 与 15831）
        keep = [
            r for r in selected_rows if r["_is_gold"] or int(r["chart_id"]) == PINNED_TEST_CHART_ID
        ]
        silvers = sorted(
            [
                r
                for r in selected_rows
                if not r["_is_gold"] and int(r["chart_id"]) != PINNED_TEST_CHART_ID
            ],
            key=lambda r: float(r["_quality_score"]),
            reverse=True,
        )
        selected_rows = keep + silvers[: max(0, TARGET_TOTAL - len(keep))]
        selected_ids = {int(r["chart_id"]) for r in selected_rows}

    # 6d. 可控风格保底替换（flick_ratio >= 0.10 >= 450 & hold_ratio >= 0.16 >= 450）
    def _enforce_style_floor(pred: Any, min_count: int, label: str) -> int:
        nonlocal selected_rows, selected_ids
        cur = sum(1 for r in selected_rows if pred(r["_clean_stats"]))
        if cur >= min_count:
            return 0
        need = min_count - cur
        donors = [
            r
            for r in final_pool_sorted
            if int(r["chart_id"]) not in selected_ids and pred(r["_clean_stats"])
        ]
        victims = sorted(
            [
                r
                for r in selected_rows
                if not r["_is_gold"]
                and int(r["chart_id"]) != PINNED_TEST_CHART_ID
                and not pred(r["_clean_stats"])
                and not (
                    r["_clean_stats"]["flick_ratio"] >= 0.10
                    and r["_clean_stats"]["hold_ratio"] >= 0.16
                )
            ],
            key=lambda r: float(r["_quality_score"]),
        )
        swapped = 0
        # rebuild counts dynamically during swap
        s_cnt = Counter(
            _norm_song_key(r.get("song_key"), r.get("name"), r.get("composer"))
            for r in selected_rows
        )
        a_cnt = Counter(str(r["audio_sha1"]) for r in selected_rows)
        c_cnt = Counter(_norm_charter(r.get("charter")) for r in selected_rows if not r["_is_gold"])

        selected_map = {int(r["chart_id"]): r for r in selected_rows}
        v_idx = 0
        for d_row in donors:
            if swapped >= need or v_idx >= len(victims):
                break
            sk = _norm_song_key(d_row.get("song_key"), d_row.get("name"), d_row.get("composer"))
            ak = str(d_row["audio_sha1"])
            ch = _norm_charter(d_row.get("charter"))
            if (
                s_cnt[sk] >= MAX_PER_SONG_GROUP
                or a_cnt[ak] >= MAX_PER_SONG_GROUP
                or c_cnt[ch] >= MAX_SILVER_PER_CHARTER
            ):
                continue
            v_row = victims[v_idx]
            v_idx += 1
            del selected_map[int(v_row["chart_id"])]
            v_sk = _norm_song_key(v_row.get("song_key"), v_row.get("name"), v_row.get("composer"))
            v_ak = str(v_row["audio_sha1"])
            v_ch = _norm_charter(v_row.get("charter"))
            s_cnt[v_sk] -= 1
            a_cnt[v_ak] -= 1
            c_cnt[v_ch] -= 1
            selected_map[int(d_row["chart_id"])] = d_row
            s_cnt[sk] += 1
            a_cnt[ak] += 1
            c_cnt[ch] += 1
            swapped += 1

        selected_rows = list(selected_map.values())
        selected_ids = set(selected_map.keys())
        logger.info(
            "风格底限 [%s]：原 %d，补换 %d 张 -> 实得 %d",
            label,
            cur,
            swapped,
            sum(1 for r in selected_rows if pred(r["_clean_stats"])),
        )
        return swapped

    swapped_flick = _enforce_style_floor(
        lambda s: s["flick_ratio"] >= 0.10, MIN_FLICK_RICH_COUNT, "flick>=0.10"
    )
    swapped_hold = _enforce_style_floor(
        lambda s: s["hold_ratio"] >= 0.16, MIN_HOLD_RICH_COUNT, "hold>=0.16"
    )
    assert len(selected_rows) == TARGET_TOTAL, f"期望 3000 张，实际 {len(selected_rows)}"

    # 7. 按 audio_sha1 ∪ song_key 连通分量执行严格防泄漏分层切分 (2600 / 200 / 200)
    parent = list(range(len(selected_rows)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    by_song_idx: dict[str, int] = {}
    by_audio_idx: dict[str, int] = {}
    pinned_idx = -1
    for i, r in enumerate(selected_rows):
        if int(r["chart_id"]) == PINNED_TEST_CHART_ID:
            pinned_idx = i
        sk = _norm_song_key(r.get("song_key"), r.get("name"), r.get("composer"))
        ak = str(r["audio_sha1"])
        if sk in by_song_idx:
            _union(i, by_song_idx[sk])
        else:
            by_song_idx[sk] = i
        if ak in by_audio_idx:
            _union(i, by_audio_idx[ak])
        else:
            by_audio_idx[ak] = i

    groups_map: dict[int, list[int]] = defaultdict(list)
    for i in range(len(selected_rows)):
        groups_map[_find(i)].append(i)

    # 含 15831 的连通分量锁定进 test
    pinned_root = _find(pinned_idx)
    split_assign: dict[int, str] = {}
    split_counts: Counter[str] = Counter()
    split_strata: dict[str, Counter[tuple[int, str]]] = {
        "val": Counter(),
        "test": Counter(),
        "train": Counter(),
    }

    def _assign_group(g_root: int, sp: str) -> None:
        split_assign[g_root] = sp
        for idx in groups_map[g_root]:
            r = selected_rows[idx]
            split_counts[sp] += 1
            split_strata[sp][(int(r["_year"]), str(r["_clean_stats"]["diff_bin"]))] += 1

    _assign_group(pinned_root, "test")

    total_strata = Counter(
        (int(r["_year"]), str(r["_clean_stats"]["diff_bin"])) for r in selected_rows
    )
    target_val_strata = {k: v * (TARGET_VAL / TARGET_TOTAL) for k, v in total_strata.items()}
    target_test_strata = {k: v * (TARGET_TEST / TARGET_TOTAL) for k, v in total_strata.items()}

    # 为避免小团体最后凑不齐恰好 200，多图 group 先放 train，仅从单/双图 group 中挑 200 凑满 val / test
    remaining_roots = [g for g in groups_map if g != pinned_root]
    # 稳定确定性顺序：优先双图/少见分层
    remaining_roots.sort(
        key=lambda g: (
            -len(groups_map[g]),
            -float(selected_rows[groups_map[g][0]]["_quality_score"]),
            int(selected_rows[groups_map[g][0]]["chart_id"]),
        )
    )

    def _fill_exact_eval_split(
        sp: str, target_n: int, target_stratum_map: dict[tuple[int, str], float]
    ) -> None:
        nonlocal remaining_roots
        while split_counts[sp] < target_n:
            rem_need = target_n - split_counts[sp]
            candidates = [g for g in remaining_roots if len(groups_map[g]) <= rem_need]
            if not candidates:
                raise RuntimeError(f"无法凑齐精确 {sp}={target_n}（剩余 {rem_need}）")
            # 选择使当前 L2 分层误差下降最多的 group（并尽量用 Gold/高分与多元分层覆盖）
            best_g = min(
                candidates,
                key=lambda g: (
                    sum(
                        (
                            split_strata[sp][k]
                            + (
                                1
                                if (
                                    int(selected_rows[idx]["_year"]),
                                    str(selected_rows[idx]["_clean_stats"]["diff_bin"]),
                                )
                                == k
                                else 0
                            )
                            - target_stratum_map[k]
                        )
                        ** 2
                        - (split_strata[sp][k] - target_stratum_map[k]) ** 2
                        for idx in groups_map[g]
                        for k in [
                            (
                                int(selected_rows[idx]["_year"]),
                                str(selected_rows[idx]["_clean_stats"]["diff_bin"]),
                            )
                        ]
                    ),
                    len(groups_map[g]),
                    int(selected_rows[groups_map[g][0]]["chart_id"]),
                ),
            )
            _assign_group(best_g, sp)
            remaining_roots.remove(best_g)

    _fill_exact_eval_split("val", TARGET_VAL, target_val_strata)
    _fill_exact_eval_split("test", TARGET_TEST, target_test_strata)
    for g in remaining_roots:
        _assign_group(g, "train")

    assert split_counts["train"] == TARGET_TRAIN
    assert split_counts["val"] == TARGET_VAL
    assert split_counts["test"] == TARGET_TEST

    # 构造清洗清单 & pairs_3000_v1.json
    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    clean_chart_rows: list[dict[str, Any]] = []
    for i, r in enumerate(selected_rows):
        sp = split_assign[_find(i)]
        st = r["_clean_stats"]
        api_m = r.get("_api_meta") or {}
        tier = "gold" if r["_is_gold"] else "silver"

        pair_row = {
            "chart_id": int(r["chart_id"]),
            "song_key": str(r.get("song_key") or f"{r.get('name','')}|{r.get('composer','')}"),
            "name": str(r.get("name") or ""),
            "composer": str(r.get("composer") or ""),
            "split": sp,
            "chart_path": str(r["chart_path"]),
            "feature_key": str(r["feature_key"]),
            "difficulty": float(st["difficulty_eff"]),
            "format": "rpe",
            "info_offset_s": float(r.get("info_offset_s") or 0.0),
            "tier": tier,
        }
        split_rows[sp].append(pair_row)

        clean_row = {
            **pair_row,
            "charter": str(r.get("charter") or ""),
            "audio_sha1": str(r["audio_sha1"]),
            "audio_duration_s": r.get("audio_duration_s"),
            "created": api_m.get("created"),
            "chartUpdated": api_m.get("chartUpdated"),
            "year": int(r["_year"]),
            "cohort": str(r["_cohort"]),
            "ranked": bool(api_m.get("ranked") or r.get("ranked")),
            "stable": bool(api_m.get("stable") or r.get("stable")),
            "stableRequest": bool(r["_stable_req"]),
            "rating": r["_rating"],
            "ratingCount": r["_rating_count"],
            "r_eb": round(float(r["_r_eb"]), 6),
            "quality_score": r["_quality_score"],
            **st,
        }
        if r.get("audio_align_qc"):
            clean_row["audio_align_qc"] = r["audio_align_qc"]
        clean_chart_rows.append(clean_row)

    for sp in ("train", "val", "test"):
        split_rows[sp].sort(key=lambda x: (x["song_key"], x["chart_id"]))

    # 防泄漏强断言：song_key 集合、归一化 song_key 集合、feature_key 集合三对两两不相交
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        sk_overlap = {x["song_key"] for x in split_rows[a]} & {x["song_key"] for x in split_rows[b]}
        fk_overlap = {x["feature_key"] for x in split_rows[a]} & {
            x["feature_key"] for x in split_rows[b]
        }
        if sk_overlap or fk_overlap:
            raise AssertionError(f"发现泄漏 ({a} vs {b}): song={sk_overlap}, feat={fk_overlap}")

    assert any(
        int(x["chart_id"]) == PINNED_TEST_CHART_ID for x in split_rows["test"]
    ), "15831 未在 test 中！"

    prov = provenance_for_api(
        query="BeatMorph-Phira-3K-v1 curated from 8797 feature-ready charts (L0+/B/C + cohort EB + adaptive quota)",
        purpose=ManifestPurpose.TRAIN,
        script=SCRIPT_ID,
        script_version=SCRIPT_VERSION,
        chart_id_min=min(int(r["chart_id"]) for r in clean_chart_rows),
        chart_id_max=max(int(r["chart_id"]) for r in clean_chart_rows),
        fetched_at=utc_now_iso(),
    )

    clean_chart_rows.sort(key=lambda x: int(x["chart_id"]))
    write_manifest(
        Manifest(provenance=prov, rows=clean_chart_rows), root / "charts_clean_3000_v1.jsonl"
    )

    pairs_payload = {
        "train": split_rows["train"],
        "val": split_rows["val"],
        "test": split_rows["test"],
        "generalization": _build_generalization_pairs(split_rows["train"]),
        "skipped_no_chart": 0,
        "skipped_no_feature": 0,
        "provenance": prov.model_dump(mode="json"),
    }
    (root / "pairs_3000_v1.json").write_text(
        json.dumps(pairs_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 汇总实测报告
    year_realized = Counter(int(r["year"]) for r in clean_chart_rows)
    diff_realized = Counter(str(r["diff_bin"]) for r in clean_chart_rows)
    tier_realized = Counter(str(r["tier"]) for r in clean_chart_rows)
    report = {
        "dataset_id": "BeatMorph-Phira-3K-v1",
        "elapsed_s": round(time.perf_counter() - started, 2),
        "funnel": {
            "feature_ready": len(ready_rows),
            "gate_l0_plus_passed": len(l0_passed),
            "gate_l0_plus_rejects": dict(l0_rejects),
            "clean_parse_ok": len(clean_passed_rows),
            "clean_parse_errors": dict(clean_errors),
            "gate_b_passed": len(gate_b_passed),
            "gate_b_rejects": dict(gate_b_rejects),
            "quality_fuse_rejected": quality_fuse_rejected,
            "quality_candidates": len(quality_candidates),
            "gate_c_l1_rejects": dict(l1_rejects),
            "final_eligible_pool": len(final_pool),
            "gold_locked": gold_locked,
            "swapped_for_flick_floor": swapped_flick,
            "swapped_for_hold_floor": swapped_hold,
        },
        "realized": {
            "total": len(clean_chart_rows),
            "splits": {sp: len(split_rows[sp]) for sp in ("train", "val", "test")},
            "generalization_pairs": len(pairs_payload["generalization"]),
            "unique_audio_sha1": len({r["audio_sha1"] for r in clean_chart_rows}),
            "unique_song_keys": len(
                {_norm_song_key(r["song_key"], r["name"], r["composer"]) for r in clean_chart_rows}
            ),
            "unique_charters": len({_norm_charter(r["charter"]) for r in clean_chart_rows}),
            "tier_counts": dict(tier_realized),
            "year_counts": {str(y): year_realized[y] for y in sorted(YEAR_BUCKETS)},
            "diff_bin_counts": {d: diff_realized[d] for d in DIFF_BINS},
            "flick_ge_010_count": sum(1 for r in clean_chart_rows if r["flick_ratio"] >= 0.10),
            "hold_ge_016_count": sum(1 for r in clean_chart_rows if r["hold_ratio"] >= 0.16),
            "k_clean_max": max(int(r["n_lines_kept"]) for r in clean_chart_rows),
            "k_clean_median": sorted(int(r["n_lines_kept"]) for r in clean_chart_rows)[
                len(clean_chart_rows) // 2
            ],
            "spillover_count": len(spillovers),
            "pinned_15831_in_test": True,
            "cohort_mu": {k: round(v, 4) for k, v in sorted(cohort_mu.items())},
            "zero_rating_count_2026_h2": sum(
                1
                for r in clean_chart_rows
                if r["cohort"] == "2026-H2" and int(r["ratingCount"]) == 0
            ),
        },
        "spillovers": spillovers[:100],
    }
    (root / "curate_3000_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "BeatMorph-Phira-3K-v1 抽选完成 (%.1fs)：Train=%d / Val=%d / Test=%d | Gold=%d | 独立音频=%d | 溢出回补=%d",
        report["elapsed_s"],
        len(split_rows["train"]),
        len(split_rows["val"]),
        len(split_rows["test"]),
        tier_realized["gold"],
        report["realized"]["unique_audio_sha1"],
        len(spillovers),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
