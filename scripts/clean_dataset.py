"""五层训练数据清洗 CLI（RFC-0041 L0–L4）。

用法::

    uv run python scripts/clean_dataset.py --root data/processed
    uv run python scripts/clean_dataset.py --root data/processed --audit-checkpoint runs/phigros_masked/checkpoints/latest.pt

流程：
1. L0：仅隔离显式非玩法分类（``troll``/``visual``/``special``），**保留全部 ``unstable`` 常规谱面**；
   按 ``ranked`` / ``stable`` 标记 ``tier="gold"``，其余常规谱面标记 ``tier="silver"``；
2. L2/L3：``parse_rpejson(..., strict=False)`` + ``clean_chart_for_training``
   （保留 ``self_alpha_raw == 0`` 隐线真音符、剥离胶水与舞台外表演元素、记账右删失区间）；
3. L4：密度异常筛查（``playable == 0``、``nps > 35.0``、``difficulty >= 12 and playable < 15``）；
4. L1：75 Hz 频谱通量 Onset 互相关对齐 QC（检出严重 offset 失配或变速漂移）；
5. 落盘 ``charts_clean.jsonl``、更新 ``quarantine.jsonl``、输出 ``clean_report.json``、
   并经 ``build_pairs`` 重建 ``pairs.json``；
6. 可选 ``--audit-checkpoint``：以 ``gold`` 锚点分布评估每张谱面的条件测度 NLL 与 z 分数异常值。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from beatmorph.core.contracts import ChartFormat, ChartSource, PhigrosChart
from beatmorph.core.logging import get_logger, setup_logging
from beatmorph.data.audio_align_qc import check_audio_chart_alignment
from beatmorph.data.cleaning import (
    CleanChartResult,
    clean_chart_for_training,
    impute_missing_difficulties,
)
from beatmorph.data.parsers.rpejson import RpeParseError, parse_rpejson
from beatmorph.data.parsers.sniff import sniff_format_with_evidence
from beatmorph.data.phira.client import (
    Manifest,
    ManifestPurpose,
    Provenance,
    read_manifest,
    sha1_hex,
    utc_now_iso,
    write_manifest,
)
from beatmorph.data.pipeline.embed import build_pairs
from beatmorph.data.qc import QuarantineRecord, QuarantineStage
from scripts.fetch_phira import classify_phira_meta_l0

logger = get_logger("scripts.clean_dataset")

SCRIPT_ID = "scripts/clean_dataset.py"
SCRIPT_VERSION = "1.0.0"

DEFAULT_ROOT = Path("data/processed")
MAX_SANE_NPS: float = 35.0
HIGH_DIFF_THRESHOLD: float = 12.0
HIGH_DIFF_MIN_NOTES: int = 15

EXIT_OK = 0
EXIT_DATA = 3


def _load_audio_numpy(path: Path) -> tuple[Any, int]:
    """加载音频为 `(一维 float32 ndarray, 采样率)`。"""
    import numpy as np

    try:
        import soundfile

        data, sr = soundfile.read(str(path), dtype="float32", always_2d=True)
        mono = data[:, 0] if data.shape[1] > 0 else data.reshape(-1)
        return np.ascontiguousarray(mono, dtype=np.float32), int(sr)
    except Exception:
        pass
    import torchaudio

    wav, sr = torchaudio.load(str(path))
    return wav[0].detach().cpu().numpy().astype(np.float32), int(sr)


def _merge_quarantine(
    path: Path, provenance: Provenance, new_records: Sequence[QuarantineRecord]
) -> None:
    """将本轮新隔离记录合并写回 `quarantine.jsonl`（保留既有记录并按 `chart_id` 去重）。"""
    existing_rows: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    if path.is_file():
        for row in read_manifest(path).rows:
            cid = row.get("chart_id")
            if isinstance(cid, int) and not isinstance(cid, bool):
                seen_ids.add(cid)
            existing_rows.append(dict(row))
    for record in new_records:
        if record.chart_id is not None and record.chart_id in seen_ids:
            continue
        if record.chart_id is not None:
            seen_ids.add(record.chart_id)
        existing_rows.append(record.to_dict())
    write_manifest(Manifest(provenance=provenance, rows=existing_rows), path)


def _density_rejection(chart: PhigrosChart, difficulty: Any) -> str | None:
    """L4 物理密度合理性检验。"""
    notes = chart.notes
    if not notes:
        return "L4 隔离：清洗后可玩音符数为 0"
    times = [float(note.t) for note in notes]
    span_s = max(1.0, max(times) - min(times))
    nps = float(len(notes)) / span_s
    if nps > MAX_SANE_NPS:
        return f"L4 隔离：可玩密度 nps={nps:.1f} 超过阈值 {MAX_SANE_NPS:.0f}"
    if (
        isinstance(difficulty, int | float)
        and not isinstance(difficulty, bool)
        and float(difficulty) >= HIGH_DIFF_THRESHOLD
        and len(notes) < HIGH_DIFF_MIN_NOTES
    ):
        return (
            f"L4 隔离：高定数 diff={float(difficulty):.1f} 仅余 "
            f"{len(notes)} < {HIGH_DIFF_MIN_NOTES} 个可玩音符"
        )
    return None


def _quarantine_tuple(
    chart_id: int | None,
    stage: QuarantineStage,
    fmt: ChartFormat,
    reason: str,
    *,
    evidence: str = "",
    cleaned: CleanChartResult | None = None,
    warnings: list[str] | None = None,
) -> tuple[None, QuarantineRecord, CleanChartResult | None, list[str]]:
    return (
        None,
        QuarantineRecord(
            chart_id=chart_id,
            stage=stage,
            fmt=fmt,
            reasons=[reason],
            evidence=evidence,
        ),
        cleaned,
        [] if warnings is None else warnings,
    )


def _check_l1_audio_alignment(
    row: Mapping[str, Any],
    cleaned: CleanChartResult,
    *,
    root: Path,
    chart_id: int | None,
    skip_audio_qc: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    """L1 音频对齐检验，返回 `(align_info, fail_reason)`。"""
    audio_rel = row.get("audio_path")
    if skip_audio_qc or not isinstance(audio_rel, str) or not audio_rel:
        return None, None
    audio_path = root / audio_rel
    if not audio_path.is_file():
        return None, None
    try:
        wav_np, sr = _load_audio_numpy(audio_path)
        align = check_audio_chart_alignment(
            wav_np,
            sr,
            cleaned.chart,
            info_offset_s=float(row.get("info_offset_s") or 0.0),
        )
    except Exception as exc:
        logger.warning("L1 音频对齐检测跳过 chart_id=%s：%s", chart_id, exc)
        return None, None
    align_info = align.to_dict()
    if align.passed:
        return align_info, None
    fail_reason = (
        f"L1 隔离：{align.reason} "
        f"(lag={align.lag_ms:.1f}ms, z={align.z_score:.2f}, drift={align.drift_ms:.1f}ms)"
    )
    return align_info, fail_reason


def _load_and_clean_rpe(
    chart_file: Path,
    *,
    chart_id: int | None,
) -> tuple[CleanChartResult | None, QuarantineRecord | None, list[str], str]:
    """嗅探、解析并清洗单个谱面文件；成功返回 `(cleaned, None, warnings, evidence)`。"""
    payload = chart_file.read_bytes()
    fmt, evidence = sniff_format_with_evidence(payload)
    if fmt is not ChartFormat.RPE:
        return (
            None,
            QuarantineRecord(
                chart_id=chart_id,
                stage=QuarantineStage.SNIFF,
                fmt=fmt,
                reasons=[f"L0 隔离：非 RPE 格式 {fmt}"],
                evidence=evidence,
            ),
            [],
            evidence,
        )
    warnings: list[str] = []
    source = ChartSource(
        chart_id=chart_id,
        format=fmt,
        sniff_evidence=evidence,
        chart_file=chart_file.name,
        chart_sha1=sha1_hex(payload),
    )
    try:
        chart = parse_rpejson(payload, source, strict=False, warnings_out=warnings)
        cleaned = clean_chart_for_training(chart)
    except (RpeParseError, ValueError) as exc:
        return (
            None,
            QuarantineRecord(
                chart_id=chart_id,
                stage=QuarantineStage.CLEAN,
                fmt=fmt,
                reasons=[f"L2 隔离：{exc}"],
                evidence=evidence,
            ),
            warnings,
            evidence,
        )
    return cleaned, None, warnings, evidence


def _clean_single_row(
    row: Mapping[str, Any],
    *,
    root: Path,
    skip_audio_qc: bool,
) -> tuple[dict[str, Any] | None, QuarantineRecord | None, CleanChartResult | None, list[str]]:
    """对单条清单行执行 L0–L4 清洗，返回 `(清洗后行或 None, 隔离记录或 None, CleanResult, 警告)`。"""
    raw_id = row.get("chart_id")
    chart_id = int(raw_id) if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None

    keep_l0, tier, l0_reason = classify_phira_meta_l0(row)
    if not keep_l0:
        return _quarantine_tuple(chart_id, QuarantineStage.META, ChartFormat.UNKNOWN, l0_reason)

    rel_chart = str(row.get("chart_path") or "")
    chart_file = root / "charts" / rel_chart
    if not rel_chart or not chart_file.is_file():
        return _quarantine_tuple(
            chart_id,
            QuarantineStage.CLEAN,
            ChartFormat.UNKNOWN,
            f"L2 隔离：谱面文件不存在 {chart_file}",
        )

    cleaned, parse_q, warnings, evidence = _load_and_clean_rpe(chart_file, chart_id=chart_id)
    if parse_q is not None or cleaned is None:
        return None, parse_q, None, warnings

    density_err = _density_rejection(cleaned.chart, row.get("difficulty"))
    if density_err is not None:
        return _quarantine_tuple(
            chart_id,
            QuarantineStage.CLEAN,
            ChartFormat.RPE,
            density_err,
            evidence=evidence,
            cleaned=cleaned,
            warnings=warnings,
        )

    align_info, align_err = _check_l1_audio_alignment(
        row, cleaned, root=root, chart_id=chart_id, skip_audio_qc=skip_audio_qc
    )
    if align_err is not None:
        return _quarantine_tuple(
            chart_id,
            QuarantineStage.CLEAN,
            ChartFormat.RPE,
            align_err,
            evidence=evidence,
            cleaned=cleaned,
            warnings=warnings,
        )

    out_row = dict(row)
    times = [float(note.t) for note in cleaned.chart.notes]
    span_s = max(1.0, max(times) - min(times)) if times else 1.0
    out_row["tier"] = str(row.get("tier") or tier)
    out_row["info_offset_s"] = float(row.get("info_offset_s") or 0.0)
    out_row["n_notes_raw"] = cleaned.n_notes_original
    out_row["n_notes_playable"] = cleaned.n_notes_kept
    out_row["n_notes_rebound"] = cleaned.n_notes_rebound
    out_row["playable_nps"] = round(float(cleaned.n_notes_kept) / span_s, 4)
    out_row["n_lines_kept"] = len(cleaned.chart.lines)
    out_row["n_driver_only_lines"] = len(cleaned.driver_only_lines)
    out_row["stripped_by_reason"] = dict(cleaned.stripped_by_reason)
    out_row["parse_warnings_count"] = len(warnings)
    if align_info is not None:
        out_row["audio_align_qc"] = align_info
    return out_row, None, cleaned, warnings


def _audit_with_checkpoint(
    checkpoint_path: Path,
    *,
    root: Path,
    pairs_path: Path,
    device_str: str,
    max_windows_per_chart: int = 4,
) -> dict[str, Any]:
    """L4 离线模型审计：计算每张谱面的条件测度 NLL 并对照 `gold` 锚点分布标记离群。"""
    import torch

    from beatmorph.data.dataset import ChartPairDataset, DatasetConfig, collate_field_batch
    from beatmorph.data.pipeline.embed import SPLIT_NAMES
    from beatmorph.field.grid import FieldGrid
    from beatmorph.generation.losses import masked_poisson_loss
    from beatmorph.infra.config.loading import config_from_mapping
    from beatmorph.infra.train_loop import model_from_config

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    meta_cfg = payload["meta"]["config"]
    cfg = config_from_mapping(meta_cfg)
    device = torch.device(device_str)
    init_grid = FieldGrid(x_bins=cfg.data.x_bins, t_bins=cfg.data.t_window)
    model = model_from_config(cfg, init_grid, seed=cfg.optim.seed).to(device)
    model.load_state_dict(dict(payload["model_state"]))
    model.eval()

    tier_by_cid: dict[int, str] = {}
    scores: dict[int, list[float]] = {}
    with torch.no_grad():
        for split in SPLIT_NAMES:
            ds_cfg = DatasetConfig(
                manifest_path=pairs_path,
                chart_dir=root / "charts",
                feature_dir=root / "features",
                t_window=cfg.data.t_window,
                split=split,
                x_bins=cfg.data.x_bins,
                k_max=cfg.model.k_max,
                occlusion_ratio=cfg.data.occlusion_ratio,
                occlusion_schedule="fixed",
                clean_chart=True,
                world_space_tracks=True,
                index_cache=False,
            )
            dataset = ChartPairDataset(ds_cfg)
            rows = dataset.rows()
            for r in rows:
                if r.chart_id is not None:
                    tier_by_cid[r.chart_id] = r.tier
            counts_seen: Counter[int] = Counter()
            for idx in range(len(dataset)):
                row_idx = dataset.window_row_index(idx)
                cid = rows[row_idx].chart_id
                key = row_idx if cid is None else cid
                if counts_seen[key] >= max_windows_per_chart:
                    continue
                counts_seen[key] += 1
                sample = dataset[idx]
                batch = collate_field_batch([sample], k_max=cfg.model.k_max).to(device)
                out = model(batch, compute_loss=False)
                nll = masked_poisson_loss(out, batch, reduction="measure")
                val = float(nll.item())
                if math.isfinite(val):
                    scores.setdefault(key, []).append(val)

    per_chart = {cid: float(statistics.fmean(vals)) for cid, vals in scores.items() if vals}
    gold_vals = [val for cid, val in per_chart.items() if tier_by_cid.get(cid) == "gold"]
    ref_vals = gold_vals if len(gold_vals) >= 3 else list(per_chart.values())
    if len(ref_vals) >= 2:
        ref_mean = float(statistics.fmean(ref_vals))
        ref_std = max(float(statistics.pstdev(ref_vals)), 1e-6)
    else:
        ref_mean = float(ref_vals[0]) if ref_vals else 0.0
        ref_std = 1.0
    outliers = [
        {
            "chart_id": cid,
            "tier": tier_by_cid.get(cid, "silver"),
            "nll": round(val, 4),
            "z": round((val - ref_mean) / ref_std, 3),
        }
        for cid, val in sorted(per_chart.items())
        if (val - ref_mean) / ref_std > 4.0
    ]
    return {
        "checkpoint": str(checkpoint_path),
        "audited_charts": len(per_chart),
        "gold_reference_count": len(gold_vals),
        "reference_mean_nll": round(ref_mean, 4),
        "reference_std_nll": round(ref_std, 4),
        "outliers_z_gt_4": outliers,
    }


def _default_clean_jobs() -> int:
    return min(24, max(1, os.cpu_count() or 1))


def _default_cache_jobs() -> int:
    return min(16, max(1, (os.cpu_count() or 1) * 2 // 3))


def _clean_row_worker(
    task: tuple[dict[str, Any], Path, bool],
) -> tuple[
    dict[str, Any] | None,
    QuarantineRecord | None,
    int,
    int,
    int,
    int,
    dict[str, int],
    int,
]:
    """多进程清洗单行：返回轻量统计量避免跨进程序列化完整谱面对象。"""
    row, root, skip_audio_qc = task
    out_row, q_rec, cleaned, warnings = _clean_single_row(
        row, root=root, skip_audio_qc=skip_audio_qc
    )
    if cleaned is None:
        return out_row, q_rec, 0, 0, 0, 0, {}, len(warnings)
    return (
        out_row,
        q_rec,
        cleaned.n_notes_kept,
        cleaned.n_notes_original,
        cleaned.n_notes_rebound,
        len(cleaned.driver_only_lines),
        dict(cleaned.stripped_by_reason),
        len(warnings),
    )


def _build_split_caches(
    pairs_path: Path,
    *,
    root: Path,
    cache_root: Path,
    config_name: str,
    jobs: int,
    audio_encoding: str | None = None,
) -> dict[str, Any]:
    """为 `train` / `val` 切分一次性构建 v3 二进制/稀疏窗口缓存（RFC-0046/0049）。"""
    from beatmorph.data.dataset import DatasetConfig, load_pairs
    from beatmorph.data.window_build import build_window_cache
    from beatmorph.infra.config.loading import configs_dir, load_config
    from beatmorph.infra.env_doctor import repo_root

    cfg = load_config(config_name=config_name, directory=configs_dir(repo_root()))
    data = cfg.data
    cache_jobs = max(1, int(jobs))
    summary: dict[str, Any] = {}
    for split in (data.split_train, data.split_val):
        rows = load_pairs(pairs_path, split)
        if not rows:
            logger.warning("split=%s 为空，跳过窗口缓存构建", split)
            continue
        schedule = "fixed" if split == data.split_val else data.occlusion_schedule
        ds_cfg = DatasetConfig(
            manifest_path=pairs_path,
            chart_dir=root / "charts",
            feature_dir=root / "features",
            split=split,
            t_window=int(data.t_window),
            tau_end_s=data.tau_end_s,
            tau_end_policy=data.tau_end_policy,
            x_bins=int(data.x_bins),
            k_max=int(data.k_max),
            occlusion_ratio=float(data.occlusion_ratio),
            occlusion_schedule=schedule,
            occlusion_granularity=data.occlusion_granularity,  # type: ignore[arg-type]
            scorable_target=bool(data.scorable_target),
            clean_chart=bool(data.clean_chart),
            world_space_tracks=bool(data.world_space_tracks),
            allow_full_mask=bool(cfg.model.mask_lambda),
            window_cache_audio_encoding=str(
                audio_encoding if audio_encoding is not None else data.window_cache_audio_encoding
            ),
            seed=int(cfg.optim.seed),
            limit=data.max_samples,
            chart_cache_size=2,
            feature_cache_size=1,
            index_jobs=min(24, cache_jobs),
        )
        if ds_cfg.scorable_target:
            logger.warning("split=%s 启用了 scorable_target=True，跳过窗口缓存构建", split)
            continue
        report = build_window_cache(
            ds_cfg,
            root=cache_root,
            seed=int(cfg.optim.seed),
            jobs=cache_jobs,
        )
        logger.info("%s", report.describe())
        summary[split] = {
            "directory": str(report.directory),
            "fingerprint": report.fingerprint,
            "n_windows": int(report.n_windows),
            "n_shards": int(report.n_shards),
            "seconds": round(float(report.seconds), 2),
        }
    return summary


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="clean_dataset.py",
        description="RFC-0041 五层 Phira (prpr) 数据清洗与配对重建",
    )
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help="数据根目录（默认 data/processed）"
    )
    parser.add_argument(
        "--charts-in", type=Path, default=None, help="输入清单（默认 <root>/charts.jsonl）"
    )
    parser.add_argument(
        "--charts-out", type=Path, default=None, help="清洗后清单（默认 <root>/charts_clean.jsonl）"
    )
    parser.add_argument(
        "--pairs-out", type=Path, default=None, help="重建切分清单（默认 <root>/pairs.json）"
    )
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-missing-features", action="store_true")
    parser.add_argument(
        "--skip-audio-qc", action="store_true", help="跳过需要原始音频文件的 L1 onset QC"
    )
    parser.add_argument(
        "--audit-checkpoint", type=Path, default=None, help="可选：用训练模型执行 L4 锚点离群审计"
    )
    parser.add_argument("--device", default="cpu", help="审计模型运行设备（cpu / cuda）")
    parser.add_argument(
        "--config-name",
        default="phigros_masked",
        help="用于推导窗口缓存参数（t_window/clean_chart/seed 等）的配置名",
    )
    parser.add_argument(
        "--window-cache-dir",
        type=Path,
        default=None,
        help="二进制/稀疏窗口缓存输出目录（默认 <root>/window_cache）",
    )
    parser.add_argument(
        "--no-window-cache",
        action="store_true",
        help="跳过无压缩二进制/稀疏窗口缓存构建",
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="不重跑 L0-L4 与 pairs.json，仅基于现有 pairs.json 构建窗口缓存（保持 SHA-1 不变）",
    )
    parser.add_argument(
        "--clean-jobs",
        type=int,
        default=_default_clean_jobs(),
        help="L0–L4 谱面清洗与音频对齐 QC 并发进程数",
    )
    parser.add_argument(
        "--cache-jobs",
        type=int,
        default=_default_cache_jobs(),
        help="窗口缓存构建并发进程数",
    )
    parser.add_argument(
        "--audio-encoding",
        choices=["uint8_chan", "float16", "float32"],
        default=None,
        help="v3 窗口缓存音频编码（默认取配置 data.window_cache_audio_encoding）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0915
    """脚本入口：返回退出码。"""
    setup_logging()
    args = build_parser().parse_args(argv)
    root = Path(args.root)
    charts_in = Path(args.charts_in) if args.charts_in else (root / "charts.jsonl")
    charts_out = Path(args.charts_out) if args.charts_out else (root / "charts_clean.jsonl")
    pairs_out = Path(args.pairs_out) if args.pairs_out else (root / "pairs.json")
    cache_root = Path(args.window_cache_dir) if args.window_cache_dir else (root / "window_cache")
    quarantine_path = root / "quarantine.jsonl"
    report_path = root / "clean_report.json"

    if args.cache_only:
        if not pairs_out.is_file():
            logger.error("输入配对清单不存在：%s（退出码 %d）", pairs_out, EXIT_DATA)
            return EXIT_DATA
        cache_summary = _build_split_caches(
            pairs_out,
            root=root,
            cache_root=cache_root,
            config_name=str(args.config_name),
            jobs=int(args.cache_jobs),
            audio_encoding=args.audio_encoding,
        )
        logger.info("仅构建窗口缓存完成（未修改 %s）：%s", pairs_out, cache_summary)
        return EXIT_OK

    if not charts_in.is_file():
        logger.error("输入清单不存在：%s（退出码 %d）", charts_in, EXIT_DATA)
        return EXIT_DATA

    manifest = read_manifest(charts_in)
    kept_rows: list[dict[str, Any]] = []
    quarantined: list[QuarantineRecord] = []
    tier_counts: Counter[str] = Counter()
    reason_totals: Counter[str] = Counter()
    quarantine_stages: Counter[str] = Counter()
    notes_kept_total = 0
    notes_original_total = 0
    notes_rebound_total = 0
    driver_lines_total = 0
    parse_warnings_total = 0

    clean_jobs = max(1, int(args.clean_jobs))
    tasks = [(dict(row), root, bool(args.skip_audio_qc)) for row in manifest.rows]
    total_rows = len(tasks)

    def _consume_cleaned(
        items: Any,
    ) -> None:
        nonlocal notes_kept_total, notes_original_total, notes_rebound_total
        nonlocal driver_lines_total, parse_warnings_total
        for done, (
            out_row,
            q_rec,
            n_kept,
            n_orig,
            n_rebound,
            n_driver,
            stripped,
            n_warn,
        ) in enumerate(items, start=1):
            parse_warnings_total += n_warn
            if q_rec is not None:
                quarantined.append(q_rec)
                quarantine_stages[str(q_rec.stage)] += 1
            elif out_row is not None:
                kept_rows.append(out_row)
                tier_counts[str(out_row["tier"])] += 1
                notes_kept_total += n_kept
                notes_original_total += n_orig
                notes_rebound_total += n_rebound
                driver_lines_total += n_driver
                for reason, cnt in stripped.items():
                    reason_totals[reason] += cnt
            if done % 100 == 0 or done == total_rows:
                logger.info("L0–L4 清洗进度 %d/%d", done, total_rows)

    if clean_jobs <= 1 or total_rows < 4:
        _consume_cleaned(map(_clean_row_worker, tasks))
    else:
        workers = min(clean_jobs, total_rows)
        chunksize = max(1, total_rows // (workers * 4))
        logger.info("启动多进程 L0–L4 清洗：%d 条 / %d 进程", total_rows, workers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            _consume_cleaned(pool.map(_clean_row_worker, tasks, chunksize=chunksize))

    imputed_pairs = impute_missing_difficulties(
        [
            (
                None
                if isinstance(row.get("difficulty"), bool)
                else (
                    float(row["difficulty"])
                    if isinstance(row.get("difficulty"), int | float)
                    else None
                ),
                float(row.get("playable_nps") or 0.0),
            )
            for row in kept_rows
        ]
    )
    difficulty_imputed_count = 0
    for row, (resolved_diff, was_imputed) in zip(kept_rows, imputed_pairs, strict=True):
        if was_imputed:
            row["difficulty_raw"] = row.get("difficulty")
            row["difficulty"] = resolved_diff
            row["difficulty_imputed"] = True
            difficulty_imputed_count += 1
        else:
            row["difficulty_imputed"] = False

    out_provenance = manifest.provenance.model_copy(
        update={
            "purpose": ManifestPurpose.TRAIN,
            "script": SCRIPT_ID,
            "script_version": SCRIPT_VERSION,
            "fetched_at": utc_now_iso(),
            "query": f"RFC-0041 clean from {charts_in.name} ({len(kept_rows)}/{len(manifest.rows)} kept)",
        },
    )
    write_manifest(Manifest(provenance=out_provenance, rows=kept_rows), charts_out)
    if quarantined:
        _merge_quarantine(quarantine_path, out_provenance, quarantined)

    splits = build_pairs(
        charts_out,
        root / "charts",
        root / "features",
        ratios=(float(args.ratios[0]), float(args.ratios[1]), float(args.ratios[2])),
        seed=int(args.seed),
        require_feature=not bool(args.allow_missing_features),
    )
    pairs_payload = splits.to_dict()
    pairs_payload["provenance"] = out_provenance.model_dump(mode="json")
    pairs_out.write_text(json.dumps(pairs_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    report: dict[str, Any] = {
        "provenance": out_provenance.model_dump(mode="json"),
        "total_in": len(manifest.rows),
        "kept_total": len(kept_rows),
        "kept_by_tier": dict(tier_counts),
        "quarantined_new": len(quarantined),
        "quarantined_by_stage": dict(quarantine_stages),
        "notes_original_total": notes_original_total,
        "notes_kept_total": notes_kept_total,
        "notes_rebound_total": notes_rebound_total,
        "notes_stripped_by_reason": dict(reason_totals),
        "difficulty_imputed_count": difficulty_imputed_count,
        "driver_only_lines_total": driver_lines_total,
        "parse_warnings_total": parse_warnings_total,
        "pairs": {
            "train": len(splits.train),
            "val": len(splits.val),
            "test": len(splits.test),
            "skipped_no_chart": splits.skipped_no_chart,
            "skipped_no_feature": splits.skipped_no_feature,
        },
    }
    if not args.no_window_cache:
        report["window_cache"] = _build_split_caches(
            pairs_out,
            root=root,
            cache_root=cache_root,
            config_name=str(args.config_name),
            jobs=int(args.cache_jobs),
            audio_encoding=args.audio_encoding,
        )
    if args.audit_checkpoint is not None:
        report["audit"] = _audit_with_checkpoint(
            Path(args.audit_checkpoint),
            root=root,
            pairs_path=pairs_out,
            device_str=str(args.device),
        )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "清洗完成：保留 %d/%d（tier=%s），新隔离 %d，音符 %d/%d，train/val/test=%d/%d/%d → %s",
        len(kept_rows),
        len(manifest.rows),
        dict(tier_counts),
        len(quarantined),
        notes_kept_total,
        notes_original_total,
        len(splits.train),
        len(splits.val),
        len(splits.test),
        pairs_out,
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
