"""BeatMorph-Liner 与主仓 Stage 1 / Decoder 的两阶段端到端流水线桥梁。

阶段一：``build_working_template`` 生成可作为 Stage 1 条件模板的工作判定线（Layer 1A）；
阶段二：Stage 1 解码填充离散 Note 后，``assemble_final_chart`` 依次叠加
        Layer 1B 物理微振动 + Layer 2 群对称表演线（含音符密度避让）+ 合法性后处理。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import (
    BpmPoint,
    ChartMeta,
    LegalityReport,
    PhigrosChart,
)
from beatmorph.core.logging import get_logger
from beatmorph.decoder import LegalityConfig, note_is_scorable, postprocess_chart
from beatmorph.field.grid import seconds_to_tau
from beatmorph_liner.compiler import DuckingWindow, compile_group_macros, compile_working_lines
from beatmorph_liner.dsl import ChoreographyProgram, MusicSection
from beatmorph_liner.hfsm import generate_hfsm_program
from beatmorph_liner.vibration import VibrationConfig, synthesize_micro_vibration

logger = get_logger("liner.pipeline")


def build_working_template(
    bpm_points: Sequence[BpmPoint],
    duration_s: float,
    *,
    difficulty: float = 14.0,
    mert_features: NDArray[np.floating[Any]] | None = None,
    meta: ChartMeta | None = None,
    seed: int = 42,
) -> tuple[PhigrosChart, ChoreographyProgram]:
    """从纯音频/时长/BPM 生成带工作线条件轨的空音符模板谱面。"""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s 必须大于 0，得到 {duration_s!r}")
    total_beats = max(1.0, float(seconds_to_tau(float(duration_s), bpm_points)))
    program = generate_hfsm_program(
        total_beats,
        bpm_points,
        difficulty=difficulty,
        mert_features=mert_features,
        seed=seed,
    )
    working_lines = compile_working_lines(program)
    resolved_meta = (
        meta
        if meta is not None
        else ChartMeta(
            name="BeatMorph-Liner",
            level_text=f"Lv.{round(difficulty)}",
            difficulty=float(difficulty),
            chart_time_s=float(duration_s),
        )
    )
    template = PhigrosChart(
        meta=resolved_meta,
        bpm_points=list(bpm_points),
        lines=working_lines,
        notes=[],
    )
    return template, program


def compute_ducking_windows(
    chart_with_notes: PhigrosChart,
    sections: Sequence[MusicSection],
) -> list[DuckingWindow]:
    """按各曲式段内的实际可玩音符密度（NPB）计算表演线透明度避让系数。"""
    note_beats = [
        float(seconds_to_tau(float(note.t), chart_with_notes.bpm_points))
        for note in chart_with_notes.notes
        if note_is_scorable(chart_with_notes, note)
    ]
    windows: list[DuckingWindow] = []
    for sec in sections:
        span = sec.end_beat - sec.start_beat
        count = sum(1 for tau in note_beats if sec.start_beat <= tau < sec.end_beat)
        npb = count / max(span, 1e-6)
        if npb >= 1.5:
            scale = 0.30
        elif npb >= 0.5:
            scale = 0.55
        else:
            scale = 0.95
        windows.append((sec.start_beat, sec.end_beat, scale))
    return windows


def assemble_final_chart(
    working_chart_with_notes: PhigrosChart,
    program: ChoreographyProgram,
    *,
    vibration_config: VibrationConfig | None = None,
    legality_config: LegalityConfig | None = None,
    enable_vibration: bool = True,
    reuse_line_slots: bool = True,
) -> tuple[PhigrosChart, LegalityReport]:
    """在带 Note 的工作谱面上叠加微振动（1B）与群对称表演线（2），并执行合法性后处理。"""
    n_work = len(program.working_lines)
    vibrated = (
        synthesize_micro_vibration(
            working_chart_with_notes,
            working_line_count=n_work,
            config=vibration_config,
        )
        if enable_vibration
        else working_chart_with_notes
    )
    ducking = compute_ducking_windows(vibrated, program.sections)
    decor_lines = compile_group_macros(
        program,
        line_id_offset=len(vibrated.lines),
        ducking_windows=ducking,
        reuse_line_slots=reuse_line_slots,
    )
    combined = vibrated.model_copy(update={"lines": [*vibrated.lines, *decor_lines]})
    post = postprocess_chart(combined, config=legality_config)
    logger.debug(
        "assembled_final_chart",
        extra={
            "n_working_lines": n_work,
            "n_decor_lines": len(decor_lines),
            "n_notes": len(post.chart.notes),
            "n_violations": len(post.report.violations),
        },
    )
    return post.chart, post.report


__all__ = [
    "assemble_final_chart",
    "build_working_template",
    "compute_ducking_windows",
]
