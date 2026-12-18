"""BeatMorph-Liner × 3K Checkpoint 零先验端到端谱面生成与 Phira `.pez` 导出引擎。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    BpmPoint,
    ChartMeta,
    LegalityReport,
    PhigrosChart,
)
from beatmorph.core.logging import get_logger
from beatmorph.data.phira.export import PhiraExportReport, PhiraExportSpec, export_phira_package
from beatmorph.decoder import (
    PeakConfig,
    chart_from_events,
    keep_scorable_notes,
    merge_reports,
    postprocess_events,
)
from beatmorph.field.grid import FieldGrid
from beatmorph.infra.e2e import (
    MAX_DECODED_EVENTS,
    E2EInputs,
    LineFilter,
    _merge_pairing,
    _run_windows,
    build_e2e_windows,
)
from beatmorph.infra.feature_cache import load_feature_cache_checked
from beatmorph.io.formats.rpejson import dump_rpejson
from beatmorph_liner.audio_tokens import TempoEstimate, estimate_audio_tempo
from beatmorph_liner.compiler import compile_working_lines
from beatmorph_liner.dsl import ChoreographyProgram
from beatmorph_liner.pipeline import assemble_final_chart, build_working_template
from beatmorph_liner.serializer import program_to_text

if TYPE_CHECKING:
    import torch

    from beatmorph.generation.model import MaskedFieldModel
    from beatmorph.infra.config.schema import TrainConfig

logger = get_logger("liner.inference")

DEFAULT_3K_CHECKPOINT: Path = Path(
    r"D:\otherProject\BeatMorph\runs\phigros_masked_3k_20ep\20261213-remask-ep7\checkpoints\best.pt",
)


@dataclass(frozen=True, slots=True)
class LinerInferenceConfig:
    """零先验端到端推理配置。"""

    difficulty: float = 15.0
    bpm: float | None = None
    offset_s: float | None = None
    steps: int = 8
    method: str = "thinning"
    alpha: float = 1.0
    overlap_beats: int = 0
    seed: int = 0
    device: str = "cpu"
    precision: str | None = None
    style_ratios: tuple[float, float, float, float] | None = None
    max_events: int = MAX_DECODED_EVENTS
    name: str = "BeatMorph-Liner"
    composer: str = "Unknown"
    charter: str = "BeatMorph-Liner"
    max_duration_s: float | None = None
    enable_vibration: bool = True
    reuse_line_slots: bool = True


@dataclass(frozen=True, slots=True)
class LinerGenerationResult:
    """零先验端到端生成的完整中间与终态产物。"""

    working_template: PhigrosChart
    stage1_chart: PhigrosChart
    final_chart: PhigrosChart
    program: ChoreographyProgram
    report: LegalityReport
    tempo: TempoEstimate
    duration_s: float
    difficulty: float
    n_windows: int
    windows_done: int
    dropped_unscorable: int
    aborted: str | None
    elapsed_s: float
    decode_stats: dict[str, float]


def load_stage1_checkpoint(
    checkpoint_path: Path | str = DEFAULT_3K_CHECKPOINT,
    *,
    device: str | torch.device = "cpu",
) -> tuple[MaskedFieldModel, TrainConfig, dict[str, Any]]:
    """从主仓 checkpoint 严格载入 Stage 1 `MaskedFieldModel` 与对应 `TrainConfig`。"""
    import torch

    from beatmorph.infra.config.loading import config_from_mapping
    from beatmorph.infra.train_loop import model_from_config

    path = Path(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    meta = dict(payload.get("meta", {}))
    cfg = config_from_mapping(meta["config"])
    init_grid = FieldGrid(x_bins=int(cfg.data.x_bins), t_bins=int(cfg.data.t_window))
    model = model_from_config(cfg, init_grid, seed=int(cfg.optim.seed))
    model.load_state_dict(dict(payload["model_state"]), strict=True)
    model = model.to(torch.device(device)).eval()
    return model, cfg, meta


def generate_zero_prior_chart(
    model: MaskedFieldModel,
    cfg: TrainConfig,
    *,
    feature_path: Path | str,
    feature_meta_path: Path | str | None = None,
    audio_path: Path | str | None = None,
    infer_config: LinerInferenceConfig | None = None,
    program_override: ChoreographyProgram | None = None,
) -> LinerGenerationResult:
    """从纯 MERT 特征（+ 可选原始音频）零先验生成完整谱面（1A + Stage1 + 1B + 2）。"""
    import torch

    from beatmorph.generation.sampling import SamplingConfig

    started = time.perf_counter()
    infer = infer_config if infer_config is not None else LinerInferenceConfig()
    feat_p = Path(feature_path)
    meta_p = Path(feature_meta_path) if feature_meta_path is not None else None
    aud_p = Path(audio_path) if audio_path is not None else None
    audio_ok = aud_p is not None and aud_p.is_file()

    embedding, feature_meta = load_feature_cache_checked(feat_p, meta_p)
    duration_s = float(feature_meta.duration_s)
    if infer.max_duration_s is not None and 0.0 < float(infer.max_duration_s) < duration_s:
        duration_s = float(infer.max_duration_s)
        n_frames = max(1, round(duration_s * MERT_FRAME_RATE_HZ))
        embedding = embedding[:n_frames]

    if infer.bpm is None:
        tempo = estimate_audio_tempo(aud_p if audio_ok else None, embedding)
    else:
        tempo = TempoEstimate(
            bpm=float(infer.bpm),
            offset_s=float(infer.offset_s or 0.0),
            confidence=1.0,
            source="manual",
        )
    resolved_offset_s = tempo.offset_s if infer.offset_s is None else float(infer.offset_s)
    bpm_points = [BpmPoint(time_beats=0.0, bpm=float(tempo.bpm))]
    chart_meta = ChartMeta(
        name=infer.name,
        composer=infer.composer,
        charter=infer.charter,
        level_text=f"Lv.{round(infer.difficulty)}",
        difficulty=float(infer.difficulty),
        chart_time_s=duration_s,
    )

    if program_override is not None:
        program = program_override
        working_lines = compile_working_lines(program)
        working_template = PhigrosChart(
            meta=chart_meta,
            bpm_points=bpm_points,
            lines=working_lines,
            notes=[],
        )
    else:
        working_template, program = build_working_template(
            bpm_points,
            duration_s,
            difficulty=float(infer.difficulty),
            mert_features=embedding,
            meta=chart_meta,
            seed=int(infer.seed),
        )

    grid = FieldGrid(x_bins=int(cfg.data.x_bins)).for_chart(working_template, tau_end_s=duration_s)
    e2e_inputs = E2EInputs(
        directory=feat_p.parent,
        audio=aud_p if audio_ok and aud_p is not None else feat_p,
        feature=feat_p,
        feature_meta=meta_p,
        chart=None,
        bpm=float(tempo.bpm),
        lines=len(working_template.lines),
        difficulty=float(infer.difficulty),
        steps=int(infer.steps),
        method=str(infer.method),
        alpha=float(infer.alpha),
        seed=int(infer.seed),
        overlap_beats=int(infer.overlap_beats),
        auto_align_phase=audio_ok,
    )
    windows, _stride_bins, _overlap_bins, _transitions = build_e2e_windows(
        working_template,
        embedding=embedding,
        grid=grid,
        inputs=e2e_inputs,
        x_bins=int(cfg.data.x_bins),
        t_window=int(cfg.data.t_window),
        world_space=bool(getattr(cfg.data, "world_space_tracks", True)),
        offset_s=resolved_offset_s,
        style_ratios=infer.style_ratios,
    )
    allowed = frozenset(range(len(working_template.lines)))
    line_filter = LineFilter(
        chart=working_template,
        allowed_lines=allowed,
        strict_positive_alpha=True,
        kinematic_filter=True,
        speed_required_lines=allowed,
    )
    sampling = SamplingConfig.phigros_stage(steps=int(infer.steps), seed=int(infer.seed))
    peak = PeakConfig(alpha=float(infer.alpha))
    dev = torch.device(infer.device)
    prec = (
        infer.precision
        if infer.precision is not None
        else ("bf16-mixed" if dev.type == "cuda" else "fp32")
    )
    method_str = str(infer.method).lower()
    decode_method: Literal["peaks", "thinning"] = "peaks" if method_str == "peaks" else "thinning"
    run = _run_windows(
        model,
        windows,
        inputs=e2e_inputs,
        sampling=sampling,
        peak=peak,
        method=decode_method,
        max_events=int(infer.max_events),
        device=dev,
        precision=prec,
        line_filter=line_filter,
    )
    fixed, event_report = postprocess_events(run.events, pairing=_merge_pairing(run.pairings))
    last_s = max((ev.t_s + ev.hold_time_s for ev in fixed), default=0.0)
    raw_stage1 = chart_from_events(
        fixed,
        template=working_template,
        k=windows.n_lines(),
        bpm_points=grid.bpm_points,
        chart_time_s=max(float(grid.total_seconds), last_s),
        method=decode_method,
    )
    stage1_chart, dropped = keep_scorable_notes(
        raw_stage1,
        template=working_template,
        strict_positive_alpha=True,
        kinematic_filter=True,
    )
    final_chart, chart_report = assemble_final_chart(
        stage1_chart,
        program,
        enable_vibration=bool(infer.enable_vibration),
        reuse_line_slots=bool(infer.reuse_line_slots),
    )
    report = merge_reports(event_report, chart_report)

    elapsed = time.perf_counter() - started
    logger.info(
        "zero_prior_generated",
        extra={
            "bpm": tempo.bpm,
            "notes": len(final_chart.notes),
            "working_lines": len(working_template.lines),
            "total_lines": len(final_chart.lines),
            "elapsed_s": round(elapsed, 2),
        },
    )
    return LinerGenerationResult(
        working_template=working_template,
        stage1_chart=stage1_chart,
        final_chart=final_chart,
        program=program,
        report=report,
        tempo=tempo,
        duration_s=duration_s,
        difficulty=float(infer.difficulty),
        n_windows=windows.n_windows(),
        windows_done=run.windows_done,
        dropped_unscorable=dropped,
        aborted=run.aborted,
        elapsed_s=elapsed,
        decode_stats={str(k): float(v) for k, v in sorted(run.decode_stats.items())},
    )


def export_zero_prior_artifacts(
    result: LinerGenerationResult,
    out_dir: Path | str,
    *,
    audio_path: Path | str | None = None,
    pez_name: str = "chart.pez",
) -> dict[str, Any]:
    """落盘 RPEJSON、DSL 程序、生成元数据，并在提供音频时导出自检通过的 `.pez`。"""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    chart_path = target / "chart.json"
    dsl_path = target / "program.dsl.txt"
    meta_path = target / "liner_meta.json"

    dump_rpejson(result.final_chart, chart_path, report=result.report)
    dsl_path.write_text(program_to_text(result.program), encoding="utf-8")

    pez_report: PhiraExportReport | None = None
    if audio_path is not None and Path(audio_path).is_file():
        pez_path = target / pez_name
        spec = PhiraExportSpec(
            chart=result.final_chart,
            music=Path(audio_path),
            name=result.final_chart.meta.name or "BeatMorph-Liner",
            composer=result.final_chart.meta.composer or "Unknown",
            charter=result.final_chart.meta.charter or "BeatMorph-Liner",
            difficulty=float(result.difficulty),
            level=result.final_chart.meta.level_text or f"Lv.{round(result.difficulty)}",
            music_duration_s=float(result.duration_s),
            generated=True,
        )
        pez_report = export_phira_package(spec, pez_path)

    summary = {
        "tempo": {
            "bpm": result.tempo.bpm,
            "offset_s": result.tempo.offset_s,
            "confidence": result.tempo.confidence,
            "source": result.tempo.source,
        },
        "duration_s": result.duration_s,
        "difficulty": result.difficulty,
        "notes": len(result.final_chart.notes),
        "working_lines": len(result.working_template.lines),
        "total_lines": len(result.final_chart.lines),
        "windows_done": result.windows_done,
        "n_windows": result.n_windows,
        "dropped_unscorable": result.dropped_unscorable,
        "legal": result.report.is_legal,
        "aborted": result.aborted,
        "elapsed_s": round(result.elapsed_s, 3),
        "decode_stats": result.decode_stats,
        "pez_path": None if pez_report is None else str(pez_report.path),
        "pez_bytes": None if pez_report is None else int(pez_report.size_bytes),
    }
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


__all__ = [
    "DEFAULT_3K_CHECKPOINT",
    "LinerGenerationResult",
    "LinerInferenceConfig",
    "export_zero_prior_artifacts",
    "generate_zero_prior_chart",
    "load_stage1_checkpoint",
]
