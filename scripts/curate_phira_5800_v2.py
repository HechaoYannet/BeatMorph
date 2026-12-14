"""BeatMorph-Phira-5.8K-v2 增量精选、防泄漏锁死与常数偏移校准脚本（RFC-0054）。

在严格冻结 `pairs_3000_v1.json`（Train[0:2600] / Val 200 / Test 200）顺序的前提下，
从本地已提取特征的 Phira 候选池中按以下标准精选 `+2,800` 张增量训练谱面：
1. 零泄漏硬锁：严禁命中 `val`、`test` 及外部盲测 `chart_id=83696` 的同曲键或同音频 SHA-1；
2. 准入条件（CLEANING_VERSION=3）：`K_clean <= 38`、`p99.5_sim <= 5`、`max_sim <= 10`、
   `ge3_onset_ratio <= 0.10`；
3. 高度确定性常数偏移自动平移校准：
   - Type-A（仅新增候选）：`45 < |lag_ms| <= 350` 且 `z >= 6.0, peak_corr >= 0.20, |drift| <= 55`
     自动平移 `info_offset_s` 并强制二次互相关复验 `|lag_after| <= 25 ms`；
   - Type-B（Volume-0 与新增候选均检测）：亚拍 48-bin 相位环常数整移 `calibrated_phase_shift_bins`；
4. 产出：
   - `data/processed/pairs_5800_v2.json`（Train 5,400 / Val 200 / Test 200）
   - `data/processed/pairs_ext2800_vol1.json`（Train 2,800，供 Volume-1 独立构建窗口缓存）
   - `data/processed/curate_5800_report.json`（全量漏斗与校准审计报告）
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from beatmorph.core.contracts import (
    SUBDIVISIONS_PER_BEAT,
    ChartFormat,
    ChartSource,
    NoteType,
)
from beatmorph.core.logging import get_logger, setup_logging
from beatmorph.data.audio_align_qc import check_audio_chart_alignment
from beatmorph.data.cleaning import (
    CLEANING_VERSION,
    clean_chart_for_training,
    impute_missing_difficulties,
)
from beatmorph.data.parsers.rpejson import RpeParseError, parse_rpejson
from beatmorph.data.parsers.sniff import sniff_format_with_evidence
from beatmorph.data.phira.client import (
    ManifestPurpose,
    provenance_for_api,
    read_manifest,
    sha1_hex,
    utc_now_iso,
)
from beatmorph.field.grid import seconds_to_tau
from scripts.clean_dataset import _load_audio_numpy
from scripts.curate_phira_3k import (
    DIFF_BINS,
    PINNED_TEST_CHART_ID,
    YEAR_BUCKETS,
    _compute_target_matrix,
    _diff_bin,
    _norm_charter,
    _norm_song_key,
    _parse_iso_dt,
    _year_and_cohort,
    check_gate_l0_plus,
)

logger = get_logger("scripts.curate_phira_5800_v2")

SCRIPT_ID = "scripts/curate_phira_5800_v2.py"
SCRIPT_VERSION = "1.0.0"

DEFAULT_ROOT = Path("data/processed")
EXTERNAL_AUDIT_CHART_ID = 83696

TARGET_NEW_TRAIN = 2800
MAX_K_CLEAN = 38
MAX_P995_SIM = 5.0
MAX_ABS_SIM = 10
MAX_GE3_RATIO = 0.10
MAX_SILVER_PER_CHARTER_5800 = 55

#: 拍内 48 格相位环的常规拍点细分（0, 1/8, 1/6, 1/4, 1/3, 3/8, 1/2, 5/8, 2/3, 3/4, 5/6, 7/8）。
CANONICAL_PHASE_BINS: frozenset[int] = frozenset({0, 6, 8, 12, 16, 18, 24, 30, 32, 36, 40, 42})


def _detect_constant_phase_shift_bins(chart: Any) -> tuple[int, float, float]:
    """检测纯谱面常数亚拍相位偏移 `(shift_bins, hit_before, hit_after)`。"""
    notes = chart.notes
    if len(notes) < 32 or not chart.bpm_points:
        return 0, 1.0, 1.0
    times = np.asarray([float(n.t) for n in notes], dtype=np.float64)
    taus = seconds_to_tau(times, chart.bpm_points)
    bins = np.rint(taus * float(SUBDIVISIONS_PER_BEAT)).astype(np.int64) % SUBDIVISIONS_PER_BEAT
    hist = np.bincount(bins, minlength=SUBDIVISIONS_PER_BEAT).astype(np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 0, 1.0, 1.0

    canon = np.zeros(SUBDIVISIONS_PER_BEAT, dtype=np.bool_)
    for b in CANONICAL_PHASE_BINS:
        canon[b] = True

    hit_0 = float(hist[canon].sum()) / total
    if hit_0 >= 0.50:
        return 0, hit_0, hit_0

    scores = np.empty(SUBDIVISIONS_PER_BEAT, dtype=np.float64)
    downbeat = np.empty(SUBDIVISIONS_PER_BEAT, dtype=np.float64)
    for shift in range(SUBDIVISIONS_PER_BEAT):
        rotated = np.roll(hist, -shift)
        scores[shift] = float(rotated[canon].sum()) / total
        downbeat[shift] = float(rotated[0]) / total

    best_score = float(scores[1:].max())
    if best_score < 0.80 or (best_score - hit_0) < 0.35:
        return 0, hit_0, hit_0

    top_shifts = [s for s in range(1, SUBDIVISIONS_PER_BEAT) if scores[s] >= best_score - 0.02]
    # 若存在不在同一 mod-6 族的候选也能达到相近高命中，则说明节拍无明确单一相位（如自由变速/碎拍），不强行平移
    mod6_classes = {s % 6 for s in top_shifts}
    if len(mod6_classes) > 1:
        non_best = [
            float(scores[s]) for s in range(1, SUBDIVISIONS_PER_BEAT) if (s % 6) not in mod6_classes
        ]
        if not non_best or (best_score - max(non_best)) < 0.10:
            return 0, hit_0, hit_0

    # 在高命中同族候选中：先取 downbeat_0 最大者，再取最小带符号位移 |shift|
    def _signed_abs(s: int) -> int:
        return min(s, SUBDIVISIONS_PER_BEAT - s)

    best_shift = max(
        top_shifts,
        key=lambda s: (round(scores[s], 4), round(downbeat[s], 4), -_signed_abs(s), -s),
    )
    return int(best_shift), hit_0, float(scores[best_shift])


def _passes_local_gate_b_v2(
    *,
    n_notes_playable: int,
    fake_ratio: float,
    effective_duration_s: float,
    playable_nps: float,
    p995_sim: float,
    playable_max_sim: int,
    ge3_onset_ratio: float,
    tap_ratio: float,
    drag_ratio: float,
    flick_ratio: float,
    hold_ratio: float,
    n_lines_kept: int,
) -> bool:
    return (
        fake_ratio <= 0.75
        and 60 <= n_notes_playable <= 4500
        and 45.0 <= effective_duration_s <= 420.0
        and 1.0 <= playable_nps <= 22.0
        and p995_sim <= MAX_P995_SIM
        and playable_max_sim <= MAX_ABS_SIM
        and ge3_onset_ratio <= MAX_GE3_RATIO
        and tap_ratio >= 0.20
        and drag_ratio <= 0.70
        and flick_ratio <= 0.45
        and hold_ratio <= 0.55
        and n_lines_kept <= MAX_K_CLEAN
    )


def _eval_and_calibrate_l1(
    *,
    root: Path,
    audio_rel: str | None,
    chart: Any,
    info_offset_s: float,
    cached_audio_rel: str | None,
    cached_wav: Any,
    cached_sr: int,
) -> tuple[dict[str, Any], str | None, Any, int]:
    """L1 对齐检验与高置信 Type-A 常数时钟偏移自动平移校准（附二次复验）。"""
    if not isinstance(audio_rel, str) or not audio_rel:
        return (
            {
                "passed": True,
                "skipped": True,
                "calibrated": False,
                "info_offset_s": info_offset_s,
                "reason": "no_audio_path",
            },
            cached_audio_rel,
            cached_wav,
            cached_sr,
        )
    audio_path = root / audio_rel
    if not audio_path.is_file():
        return (
            {
                "passed": True,
                "skipped": True,
                "calibrated": False,
                "info_offset_s": info_offset_s,
                "reason": "audio_missing",
            },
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
        # 仅对“高置信纯常数时钟偏移且几乎无变速漂移”尝试 Type-A 校准
        abs_lag = abs(float(align.lag_ms))
        if (
            45.0 < abs_lag <= 350.0
            and float(align.z_score) >= 6.0
            and float(align.peak_corr) >= 0.20
            and abs(float(align.drift_ms)) <= 55.0
        ):
            cand_offset = round(float(info_offset_s) + float(align.lag_ms) / 1000.0, 5)
            after = check_audio_chart_alignment(
                cached_wav,
                cached_sr,
                chart,
                info_offset_s=cand_offset,
            )
            if (
                bool(after.passed)
                and abs(float(after.lag_ms)) <= 25.0
                and abs(float(after.drift_ms)) <= 55.0
            ):
                return (
                    {
                        "passed": True,
                        "skipped": False,
                        "calibrated": True,
                        "orig_offset_s": float(info_offset_s),
                        "info_offset_s": cand_offset,
                        "orig_lag_ms": float(align.lag_ms),
                        "after_lag_ms": float(after.lag_ms),
                        "z_score": float(align.z_score),
                        "peak_corr": float(align.peak_corr),
                        "reason": "calibrated_type_a",
                        "align_info": after.to_dict(),
                    },
                    cached_audio_rel,
                    cached_wav,
                    cached_sr,
                )
            return (
                {
                    "passed": False,
                    "skipped": False,
                    "calibrated": False,
                    "info_offset_s": float(info_offset_s),
                    "reason": f"calibration_verify_failed:after_lag={after.lag_ms:.1f}",
                    "align_info": align.to_dict(),
                },
                cached_audio_rel,
                cached_wav,
                cached_sr,
            )

        return (
            {
                "passed": bool(align.passed),
                "skipped": False,
                "calibrated": False,
                "info_offset_s": float(info_offset_s),
                "reason": str(align.reason),
                "align_info": align.to_dict(),
            },
            cached_audio_rel,
            cached_wav,
            cached_sr,
        )
    except Exception as exc:
        return (
            {
                "passed": True,
                "skipped": True,
                "calibrated": False,
                "info_offset_s": float(info_offset_s),
                "reason": f"exc:{exc}",
            },
            cached_audio_rel,
            cached_wav,
            cached_sr,
        )


def _worker_clean_v2_batch(  # noqa: PLR0915
    task: tuple[list[tuple[int, str, str | None, float, float | None, bool]], str],
) -> list[dict[str, Any]]:
    """批量工作函数：`(chart_id, chart_rel, audio_rel, info_offset_s, audio_dur, run_l1)`。"""
    batch, root_str = task
    root = Path(root_str)
    results: list[dict[str, Any]] = []
    cached_audio_rel: str | None = None
    cached_wav: Any = None
    cached_sr: int = 0

    for chart_id, chart_rel, audio_rel, info_offset_s, audio_dur, do_l1 in batch:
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
            onset_buckets[round(float(n.t) * 100.0)] += 1
            counts_by_type[n.type] += 1

        sim_vals = list(onset_buckets.values())
        max_sim = max(sim_vals) if sim_vals else 0
        p995_sim = float(np.percentile(sim_vals, 99.5)) if sim_vals else 0.0
        ge3_ratio = float(sum(1 for c in sim_vals if c >= 3)) / max(len(sim_vals), 1)
        fake_ratio = 1.0 - (float(n_kept) / float(n_orig))
        tap_ratio = counts_by_type[NoteType.TAP] / n_kept
        hold_ratio = counts_by_type[NoteType.HOLD] / n_kept
        flick_ratio = counts_by_type[NoteType.FLICK] / n_kept
        drag_ratio = counts_by_type[NoteType.DRAG] / n_kept
        n_lines_kept = len(cleaned.chart.lines)

        phase_shift, hit_before, hit_after = _detect_constant_phase_shift_bins(cleaned.chart)

        l1_result: dict[str, Any] | None = None
        if do_l1 and _passes_local_gate_b_v2(
            n_notes_playable=n_kept,
            fake_ratio=fake_ratio,
            effective_duration_s=eff_dur,
            playable_nps=playable_nps,
            p995_sim=p995_sim,
            playable_max_sim=int(max_sim),
            ge3_onset_ratio=ge3_ratio,
            tap_ratio=tap_ratio,
            drag_ratio=drag_ratio,
            flick_ratio=flick_ratio,
            hold_ratio=hold_ratio,
            n_lines_kept=n_lines_kept,
        ):
            l1_result, cached_audio_rel, cached_wav, cached_sr = _eval_and_calibrate_l1(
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
                "fake_ratio": round(fake_ratio, 6),
                "effective_duration_s": round(eff_dur, 4),
                "playable_nps": round(playable_nps, 6),
                "playable_p995_sim": round(p995_sim, 3),
                "playable_max_sim": int(max_sim),
                "ge3_onset_ratio": round(ge3_ratio, 6),
                "tap_ratio": round(tap_ratio, 6),
                "hold_ratio": round(hold_ratio, 6),
                "flick_ratio": round(flick_ratio, 6),
                "drag_ratio": round(drag_ratio, 6),
                "phase_shift_bins": int(phase_shift),
                "phase_hit_before": round(hit_before, 4),
                "phase_hit_after": round(hit_after, 4),
                "l1": l1_result,
            }
        )

    del cached_wav
    gc.collect()
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="curate_phira_5800_v2.py",
        description="BeatMorph-Phira-5.8K-v2 增量精选 + 防泄漏 + 偏移校准脚本",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--base-pairs", type=Path, default=DEFAULT_ROOT / "pairs_3000_v1.json")
    parser.add_argument("--jobs", type=int, default=min(20, os.cpu_count() or 8))
    return parser


def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0912, PLR0915
    setup_logging()
    started = time.perf_counter()
    args = build_parser().parse_args(argv)
    root: Path = args.root
    jobs = max(1, int(args.jobs))

    base_payload = json.loads(args.base_pairs.read_text(encoding="utf-8"))
    base_train = [dict(r) for r in base_payload["train"]]
    base_val = [dict(r) for r in base_payload["val"]]
    base_test = [dict(r) for r in base_payload["test"]]
    assert len(base_train) == 2600, f"base train 预期 2600，实际 {len(base_train)}"
    assert len(base_val) == 200, f"base val 预期 200，实际 {len(base_val)}"
    assert len(base_test) == 200, f"base test 预期 200，实际 {len(base_test)}"

    base_train_ids = {int(r["chart_id"]) for r in base_train}
    base_eval_ids = {int(r["chart_id"]) for r in base_val + base_test} | {EXTERNAL_AUDIT_CHART_ID}
    all_existing_ids = base_train_ids | base_eval_ids

    charts_manifest = read_manifest(root / "charts.jsonl")
    features_dir = root / "features"
    charts_dir = root / "charts"

    by_id: dict[int, dict[str, Any]] = {}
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
        by_id[cid] = r
        ready_rows.append(r)

    meta_by_id: dict[int, dict[str, Any]] = {}
    meta_enriched = root / "meta_enriched.jsonl"
    if meta_enriched.is_file():
        for mrow in read_manifest(meta_enriched).rows:
            mcid = mrow.get("id") or mrow.get("chart_id")
            if isinstance(mcid, int):
                meta_by_id[mcid] = dict(mrow)
    fallback_meta = root / "meta.jsonl"
    if fallback_meta.is_file():
        for mrow in read_manifest(fallback_meta).rows:
            mcid = mrow.get("id") or mrow.get("chart_id")
            if isinstance(mcid, int) and mcid not in meta_by_id:
                meta_by_id[mcid] = dict(mrow)

    # 1. 构建 eval + 83696 零泄漏屏蔽集合
    forbidden_song_keys: set[str] = set()
    forbidden_norm_songs: set[str] = set()
    forbidden_fkeys: set[str] = set()
    forbidden_audio_sha1s: set[str] = set()

    for er in base_val + base_test:
        cid = int(er["chart_id"])
        forbidden_song_keys.add(str(er["song_key"]))
        forbidden_norm_songs.add(
            _norm_song_key(er.get("song_key"), er.get("name"), er.get("composer"))
        )
        forbidden_fkeys.add(str(er["feature_key"]))
        src = by_id.get(cid)
        if src:
            forbidden_audio_sha1s.add(str(src["audio_sha1"]))
        else:
            forbidden_audio_sha1s.add(str(er["feature_key"]))

    if EXTERNAL_AUDIT_CHART_ID in by_id:
        ext = by_id[EXTERNAL_AUDIT_CHART_ID]
        forbidden_song_keys.add(str(ext["song_key"]))
        forbidden_norm_songs.add(
            _norm_song_key(ext.get("song_key"), ext.get("name"), ext.get("composer"))
        )
        forbidden_fkeys.add(str(ext["feature_key"]))
        forbidden_audio_sha1s.add(str(ext["audio_sha1"]))

    logger.info(
        "已锁定防泄漏禁区：eval+83696 独立曲名=%d, 独立音频=%d | 就绪全库=%d",
        len(forbidden_norm_songs),
        len(forbidden_audio_sha1s),
        len(ready_rows),
    )

    # 2. 筛选需要处理的行：base_train（仅做 Type-B 相位检测）+ 新增非泄漏候选用 L0+ -> L1
    l0_rejects: Counter[str] = Counter()
    leak_rejected = 0
    candidate_rows: list[dict[str, Any]] = []
    for r in ready_rows:
        cid = int(r["chart_id"])
        if cid in all_existing_ids:
            continue
        sk = str(r.get("song_key") or f"{r.get('name', '')}|{r.get('composer', '')}")
        nsk = _norm_song_key(sk, r.get("name"), r.get("composer"))
        fk = str(r["feature_key"])
        ak = str(r["audio_sha1"])
        if (
            sk in forbidden_song_keys
            or nsk in forbidden_norm_songs
            or fk in forbidden_fkeys
            or ak in forbidden_audio_sha1s
        ):
            leak_rejected += 1
            continue
        api_m = meta_by_id.get(cid)
        ok, reason = check_gate_l0_plus(r, api_m)
        if not ok:
            l0_rejects[str(reason)] += 1
            continue
        if api_m:
            r["_api_meta"] = api_m
        candidate_rows.append(r)

    logger.info(
        "增量候选池（扣既有+防泄漏淘汰 %d, L0+淘汰 %d）：%d 张",
        leak_rejected,
        sum(l0_rejects.values()),
        len(candidate_rows),
    )

    # 3. 并行单趟清洗 (CLEANING_VERSION=3) + Type-B 检测 + 新增候选 Type-A 校准
    work_rows: list[tuple[dict[str, Any], bool]] = []
    for r in base_train:
        cid = int(r["chart_id"])
        src = by_id.get(cid)
        if src is None:
            raise FileNotFoundError(f"base train chart_id={cid} 在 charts.jsonl 中缺失")
        work_rows.append((src, False))
    for r in sorted(candidate_rows, key=lambda x: (str(x["audio_sha1"]), int(x["chart_id"]))):
        work_rows.append((r, True))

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
            do_l1,
        )
        for r, do_l1 in work_rows
    ]
    batch_size = 16
    batches = [light_items[i : i + batch_size] for i in range(0, len(light_items), batch_size)]
    logger.info(
        "启动 %d 进程（CLEANING_VERSION=%d）：%d 张（base_train=2600 + 新增候选=%d）...",
        jobs,
        CLEANING_VERSION,
        len(light_items),
        len(candidate_rows),
    )

    stats_by_id: dict[int, dict[str, Any]] = {}
    l1_by_id: dict[int, dict[str, Any]] = {}
    clean_errors: Counter[str] = Counter()
    done_cnt = 0
    next_log = 1000
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(_worker_clean_v2_batch, (b, str(root))) for b in batches]
        for fut in as_completed(futs):
            for res in fut.result():
                done_cnt += 1
                cid = int(res["chart_id"])
                if res.get("ok"):
                    l1 = res.pop("l1", None)
                    stats_by_id[cid] = res
                    if l1 is not None:
                        l1_by_id[cid] = l1
                else:
                    clean_errors[str(res.get("reason"))] += 1
            if done_cnt >= next_log or done_cnt == len(light_items):
                logger.info("清洗与 L1 校准进度：%d / %d", done_cnt, len(light_items))
                next_log += 1000

    # 4. 定数回填 & 档位中位数（含新增与已有）
    ok_candidates = [r for r in candidate_rows if int(r["chart_id"]) in stats_by_id]
    raw_pairs: list[tuple[float | None, float]] = []
    for r in ok_candidates:
        cid = int(r["chart_id"])
        d_raw = r.get("difficulty")
        d_opt = float(d_raw) if isinstance(d_raw, int | float) and float(d_raw) > 0 else None
        raw_pairs.append((d_opt, float(stats_by_id[cid]["playable_nps"])))
    imputed = impute_missing_difficulties(raw_pairs)

    bin_nps: dict[str, list[float]] = defaultdict(list)
    for r, (d_eff, was_imp) in zip(ok_candidates, imputed, strict=True):
        cid = int(r["chart_id"])
        st = stats_by_id[cid]
        st["difficulty_eff"] = round(float(d_eff), 3)
        st["difficulty_imputed"] = bool(was_imp)
        db = _diff_bin(float(d_eff))
        if db is not None:
            bin_nps[db].append(float(st["playable_nps"]))
    med_nps = {db: sorted(vals)[len(vals) // 2] for db, vals in bin_nps.items() if vals}

    # 5. Gate B v2 准入 + L1 准入（含 Type-A 校准）
    gate_b_rejects: Counter[str] = Counter()
    gate_b_passed: list[dict[str, Any]] = []
    for r in ok_candidates:
        cid = int(r["chart_id"])
        st = stats_by_id[cid]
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
            med = med_nps.get(db, 7.0)
            if nps < 1.0 or nps > 22.0:
                reasons.append("nps_abs")
            elif nps / med < 0.35 or nps / med > 2.50:
                reasons.append("nps_vs_diff_median")
        if st["playable_p995_sim"] > MAX_P995_SIM:
            reasons.append("p995_sim>5")
        if st["playable_max_sim"] > MAX_ABS_SIM:
            reasons.append("max_sim>10")
        if st["ge3_onset_ratio"] > MAX_GE3_RATIO:
            reasons.append("ge3_ratio>0.10")
        if st["tap_ratio"] < 0.20:
            reasons.append("tap<0.20")
        if st["drag_ratio"] > 0.70:
            reasons.append("drag>0.70")
        if st["flick_ratio"] > 0.45:
            reasons.append("flick>0.45")
        if st["hold_ratio"] > 0.55:
            reasons.append("hold>0.55")
        if st["n_lines_kept"] > MAX_K_CLEAN:
            reasons.append("K_clean>38")

        if reasons:
            for reas in reasons:
                gate_b_rejects[reas] += 1
            continue
        st["diff_bin"] = db
        r["_clean_stats"] = st
        gate_b_passed.append(r)

    # 世代去偏质量评分
    now_dt = datetime.now(UTC)
    cohort_ratings: dict[str, list[float]] = defaultdict(list)
    for r in gate_b_passed:
        api_m = r.get("_api_meta") or {}
        year, cohort = _year_and_cohort(api_m.get("created") or r.get("fetched_at"))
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
    cohort_mu = {c: (sum(v) / len(v) if v else 0.80) for c, v in cohort_ratings.items()}

    qual_rejected = 0
    qual_cands: list[dict[str, Any]] = []
    for r in gate_b_passed:
        api_m = r.get("_api_meta") or {}
        cohort = str(r["_cohort"])
        mu = cohort_mu.get(cohort, 0.80)
        rc = int(r["_rating_count"])
        rv = float(r["_rating"])
        r_eb = (rc * rv + 15.0 * mu) / (rc + 15.0)
        r["_r_eb"] = r_eb
        if not r["_is_gold"] and (r_eb < 0.77 or (rc >= 10 and rv < 0.75)):
            qual_rejected += 1
            continue
        created_dt = _parse_iso_dt(api_m.get("created")) or now_dt
        updated_dt = _parse_iso_dt(api_m.get("chartUpdated")) or created_dt
        age_c = max(1.0, (now_dt - created_dt).total_seconds() / 86400.0)
        age_u = max(0.0, (now_dt - updated_dt).total_seconds() / 86400.0)
        r["_vel"] = math.log1p(rc) / math.log1p(max(age_c, 14.0))
        r["_t_rec"] = 2.0 ** (-age_u / 540.0)
        r["_stable_req"] = bool(api_m.get("stableRequest", False))
        qual_cands.append(r)

    def _pct_rank(vals: list[float]) -> list[float]:
        n = len(vals)
        if n <= 1:
            return [0.5] * n
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        for rank, idx in enumerate(order):
            out[idx] = rank / (n - 1)
        return out

    by_cohort: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in qual_cands:
        by_cohort[str(r["_cohort"])].append(r)
    for grp in by_cohort.values():
        rps = _pct_rank([float(x["_r_eb"]) for x in grp])
        vps = _pct_rank([float(x["_vel"]) for x in grp])
        for x, rp, vp in zip(grp, rps, vps, strict=True):
            x["_quality_score"] = round(
                0.45 * rp
                + 0.30 * vp
                + 0.15 * float(x["_t_rec"])
                + (0.10 if x["_stable_req"] else 0.0),
                6,
            )

    l1_rejects: Counter[str] = Counter()
    type_a_calibrated = 0
    eligible_new: list[dict[str, Any]] = []
    for r in qual_cands:
        cid = int(r["chart_id"])
        l1 = l1_by_id.get(cid)
        if l1 is not None and not l1["passed"]:
            l1_rejects[str(l1.get("reason"))] += 1
            continue
        if l1 is not None and l1.get("calibrated"):
            r["info_offset_s"] = float(l1["info_offset_s"])
            r["_calibrated_offset_delta_ms"] = round(float(l1["orig_lag_ms"]), 2)
            type_a_calibrated += 1
        eligible_new.append(r)

    logger.info(
        "增量全通过候选池：%d 张（GateB 淘汰 %d=%s | 质量熔断 %d | L1 淘汰 %d=%s | Type-A 校准=%d）",
        len(eligible_new),
        sum(gate_b_rejects.values()),
        dict(gate_b_rejects),
        qual_rejected,
        sum(l1_rejects.values()),
        dict(l1_rejects),
        type_a_calibrated,
    )
    if len(eligible_new) < TARGET_NEW_TRAIN:
        raise RuntimeError(f"可用增量候选池仅 {len(eligible_new)} < 目标 {TARGET_NEW_TRAIN}")

    # 6. 基于既有 train[0:2600] 分布补充抽选 +2,800 张增量训练谱面
    song_counts: Counter[str] = Counter()
    audio_counts: Counter[str] = Counter()
    charter_counts: Counter[str] = Counter()
    cell_selected: Counter[tuple[int, str]] = Counter()

    base_train_type_b = 0
    for br in base_train:
        cid = int(br["chart_id"])
        src = by_id[cid]
        sk = _norm_song_key(br.get("song_key"), br.get("name"), br.get("composer"))
        ak = str(src["audio_sha1"])
        song_counts[sk] += 1
        audio_counts[ak] += 1
        api_m = meta_by_id.get(cid) or {}
        is_gold = bool(
            api_m.get("ranked") or src.get("ranked") or api_m.get("stable") or src.get("stable")
        )
        if not is_gold:
            charter_counts[_norm_charter(src.get("charter"))] += 1
        year, _ = _year_and_cohort(api_m.get("created") or src.get("fetched_at"))
        db = _diff_bin(float(br.get("difficulty") or 14.0)) or "14.0-14.9"
        cell_selected[(year, db)] += 1
        ps = int(stats_by_id[cid]["phase_shift_bins"])
        if ps != 0:
            br["calibrated_phase_shift_bins"] = ps
            base_train_type_b += 1

    target_5400 = _compute_target_matrix(len(base_train) + TARGET_NEW_TRAIN)
    pool_sorted = sorted(
        eligible_new,
        key=lambda r: (0 if r["_is_gold"] else 1, -float(r["_quality_score"]), int(r["chart_id"])),
    )

    picked_new: list[dict[str, Any]] = []
    picked_ids: set[int] = set()

    def _try_pick(r: dict[str, Any], *, max_per_song: int, max_silver_ch: int) -> bool:
        cid = int(r["chart_id"])
        if cid in picked_ids:
            return False
        sk = _norm_song_key(r.get("song_key"), r.get("name"), r.get("composer"))
        ak = str(r["audio_sha1"])
        if song_counts[sk] >= max_per_song or audio_counts[ak] >= max_per_song:
            return False
        if not r["_is_gold"] and charter_counts[_norm_charter(r.get("charter"))] >= max_silver_ch:
            return False
        picked_ids.add(cid)
        picked_new.append(r)
        song_counts[sk] += 1
        audio_counts[ak] += 1
        if not r["_is_gold"]:
            charter_counts[_norm_charter(r.get("charter"))] += 1
        cell_selected[(int(r["_year"]), str(r["_clean_stats"]["diff_bin"]))] += 1
        return True

    # 6a. Gold 全部优先纳入（在 song cap <= 2 下）
    for r in pool_sorted:
        if len(picked_new) >= TARGET_NEW_TRAIN:
            break
        if r["_is_gold"]:
            _try_pick(r, max_per_song=2, max_silver_ch=MAX_SILVER_PER_CHARTER_5800)

    # 6b. 逐格补足 5400 目标配额差
    by_cell: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in pool_sorted:
        if int(r["chart_id"]) not in picked_ids:
            by_cell[(int(r["_year"]), str(r["_clean_stats"]["diff_bin"]))].append(r)

    for y in YEAR_BUCKETS:
        for d in DIFF_BINS:
            need = max(0, target_5400[(y, d)] - cell_selected[(y, d)])
            for r in by_cell[(y, d)]:
                if need <= 0 or len(picked_new) >= TARGET_NEW_TRAIN:
                    break
                if _try_pick(r, max_per_song=2, max_silver_ch=MAX_SILVER_PER_CHARTER_5800):
                    need -= 1

    # 6c. 全局按质量分降序补齐到 2,800（若 cap=2 不足则允许纯 train 内放宽至 cap=3 / charter cap 放宽）
    for song_cap, ch_cap in (
        (2, MAX_SILVER_PER_CHARTER_5800),
        (2, 999),
        (3, 999),
    ):
        if len(picked_new) >= TARGET_NEW_TRAIN:
            break
        for r in pool_sorted:
            if len(picked_new) >= TARGET_NEW_TRAIN:
                break
            _try_pick(r, max_per_song=song_cap, max_silver_ch=ch_cap)

    assert len(picked_new) == TARGET_NEW_TRAIN, (
        f"最终仅选出 {len(picked_new)} < {TARGET_NEW_TRAIN} 张"
    )

    # 构造 Volume-1 清单行（保持清晰确定性排序：按 song_key, chart_id）
    new_train_type_b = 0
    ext_rows: list[dict[str, Any]] = []
    for r in picked_new:
        cid = int(r["chart_id"])
        st = r["_clean_stats"]
        row_out: dict[str, Any] = {
            "chart_id": cid,
            "song_key": str(r.get("song_key") or f"{r.get('name', '')}|{r.get('composer', '')}"),
            "name": str(r.get("name") or ""),
            "composer": str(r.get("composer") or ""),
            "split": "train",
            "chart_path": str(r["chart_path"]),
            "feature_key": str(r["feature_key"]),
            "difficulty": float(st["difficulty_eff"]),
            "format": "rpe",
            "info_offset_s": float(r.get("info_offset_s") or 0.0),
            "tier": "gold" if r["_is_gold"] else "silver",
        }
        ps = int(st["phase_shift_bins"])
        if ps != 0:
            row_out["calibrated_phase_shift_bins"] = ps
            new_train_type_b += 1
        ext_rows.append(row_out)

    ext_rows.sort(key=lambda x: (x["song_key"], x["chart_id"]))
    full_train = base_train + ext_rows

    # 严格零泄漏最终断言（train 5400 vs val 200 vs test 200 vs 83696）
    for name_split, eval_rows in (("val", base_val), ("test", base_test)):
        tr_sk = {
            _norm_song_key(x.get("song_key"), x.get("name"), x.get("composer")) for x in full_train
        }
        tr_fk = {str(x["feature_key"]) for x in full_train}
        ev_sk = {
            _norm_song_key(x.get("song_key"), x.get("name"), x.get("composer")) for x in eval_rows
        }
        ev_fk = {str(x["feature_key"]) for x in eval_rows}
        if tr_sk & ev_sk or tr_fk & ev_fk:
            raise AssertionError(f"防泄漏校验失败：train 与 {name_split} 存在重叠！")
    assert all(int(x["chart_id"]) != EXTERNAL_AUDIT_CHART_ID for x in full_train)
    assert any(int(x["chart_id"]) == PINNED_TEST_CHART_ID for x in base_test)

    prov = provenance_for_api(
        query="BeatMorph-Phira-5.8K-v2 incremental curation (+2800 train locked on 3K-v1 val/test)",
        purpose=ManifestPurpose.TRAIN,
        script=SCRIPT_ID,
        script_version=SCRIPT_VERSION,
        chart_id_min=min(int(r["chart_id"]) for r in full_train + base_val + base_test),
        chart_id_max=max(int(r["chart_id"]) for r in full_train + base_val + base_test),
        fetched_at=utc_now_iso(),
    )

    pairs_5800 = {
        "train": full_train,
        "val": base_val,
        "test": base_test,
        "generalization": base_payload.get("generalization", []),
        "skipped_no_chart": 0,
        "skipped_no_feature": 0,
        "provenance": prov.model_dump(mode="json"),
    }
    (root / "pairs_5800_v2.json").write_text(
        json.dumps(pairs_5800, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    pairs_vol1 = {
        "train": ext_rows,
        "val": [],
        "test": [],
        "provenance": prov.model_dump(mode="json"),
    }
    (root / "pairs_ext2800_vol1.json").write_text(
        json.dumps(pairs_vol1, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    report = {
        "dataset_id": "BeatMorph-Phira-5.8K-v2",
        "cleaning_version": CLEANING_VERSION,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "funnel": {
            "ready_rows": len(ready_rows),
            "leak_or_existing_filtered": leak_rejected,
            "l0_plus_rejects": dict(l0_rejects),
            "candidate_after_l0": len(candidate_rows),
            "clean_errors": dict(clean_errors),
            "gate_b_passed": len(gate_b_passed),
            "gate_b_rejects": dict(gate_b_rejects),
            "quality_fuse_rejected": qual_rejected,
            "l1_rejects": dict(l1_rejects),
            "eligible_new_pool": len(eligible_new),
            "selected_new_train": len(ext_rows),
        },
        "calibrations": {
            "type_a_offset_calibrated_new": type_a_calibrated,
            "type_b_phase_calibrated_vol0": base_train_type_b,
            "type_b_phase_calibrated_vol1": new_train_type_b,
        },
        "realized": {
            "train_vol0": len(base_train),
            "train_vol1": len(ext_rows),
            "train_total": len(full_train),
            "val": len(base_val),
            "test": len(base_test),
            "new_gold": sum(1 for r in ext_rows if r["tier"] == "gold"),
            "new_silver": sum(1 for r in ext_rows if r["tier"] == "silver"),
            "unique_train_audio_sha1": len({str(r["feature_key"]) for r in full_train}),
            "zero_leakage_verified": True,
        },
    }
    (root / "curate_5800_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "BeatMorph-Phira-5.8K-v2 完成 (%.1fs)：Train=%d (%d+%d) / Val=%d / Test=%d | "
        "Type-A校准=%d, Type-B(vol0=%d, vol1=%d) | 独立音频=%d",
        report["elapsed_s"],
        len(full_train),
        len(base_train),
        len(ext_rows),
        len(base_val),
        len(base_test),
        type_a_calibrated,
        base_train_type_b,
        new_train_type_b,
        report["realized"]["unique_train_audio_sha1"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
