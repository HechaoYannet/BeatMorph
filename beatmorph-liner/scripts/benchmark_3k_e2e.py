"""使用 3K Checkpoint 对留出测试曲《赴大荒》执行零先验生成并与静态无编排基线 A/B 对比。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from beatmorph_liner.dsl import ChoreographyProgram, ScalarSegment, WorkingLineSpec
from beatmorph_liner.inference import (
    DEFAULT_3K_CHECKPOINT,
    LinerGenerationResult,
    LinerInferenceConfig,
    export_zero_prior_artifacts,
    generate_zero_prior_chart,
    load_stage1_checkpoint,
)

from beatmorph.core.contracts import BpmPoint, NoteType
from beatmorph.field.grid import seconds_to_tau

DEFAULT_E2E_DIR = Path(r"D:\otherProject\BeatMorph\tests\e2e-val")
DEFAULT_OUT_DIR = Path("outputs/liner_3k_fudahuang")


def _static_baseline_program(total_beats: float, n_lines: int) -> ChoreographyProgram:
    work_lines: list[WorkingLineSpec] = []
    for idx in range(n_lines):
        y0 = -0.58 if idx == 0 else 0.58
        rot0 = 0.0 if idx == 0 else 180.0
        op0 = 0.9 if idx == 0 else 0.0
        work_lines.append(
            WorkingLineSpec(
                slot_id=idx,
                name=f"StaticLine{idx}",
                x_norm=(
                    ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=0.0, end_val=0.0),
                ),
                y_norm=(
                    ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=y0, end_val=y0),
                ),
                rotate_deg=(
                    ScalarSegment(
                        start_beat=0.0, end_beat=total_beats, start_val=rot0, end_val=rot0
                    ),
                ),
                opacity=(
                    ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=op0, end_val=op0),
                ),
                speed=(
                    ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=1.0, end_val=1.0),
                ),
            ),
        )
    return ChoreographyProgram(total_beats=total_beats, working_lines=tuple(work_lines))


def _summarize_arm(res: LinerGenerationResult) -> dict[str, Any]:
    notes = res.final_chart.notes
    type_counts = Counter(NoteType(n.type).name for n in notes)
    line_counts = Counter(int(n.line_id) for n in notes)
    vib_layers = sum(1 for line in res.final_chart.lines if len(line.event_layers) > 1)
    return {
        "bpm": res.tempo.bpm,
        "offset_s": res.tempo.offset_s,
        "tempo_confidence": res.tempo.confidence,
        "tempo_source": res.tempo.source,
        "notes": len(notes),
        "note_types": dict(sorted(type_counts.items())),
        "notes_per_working_line": {str(k): v for k, v in sorted(line_counts.items())},
        "working_lines": len(res.working_template.lines),
        "total_lines": len(res.final_chart.lines),
        "lines_with_vibration_layer": vib_layers,
        "windows_done": res.windows_done,
        "n_windows": res.n_windows,
        "dropped_unscorable": res.dropped_unscorable,
        "legal": res.report.is_legal,
        "elapsed_s": round(res.elapsed_s, 2),
        "model_expected_events": round(res.decode_stats.get("model_expected_events", 0.0), 2),
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    audio_path = DEFAULT_E2E_DIR / "audio" / "fudahuang.mp3"
    feat_path = DEFAULT_E2E_DIR / "feature" / "fudahuang.npz"
    feat_meta = DEFAULT_E2E_DIR / "feature" / "fudahaung.json"

    model, cfg, meta = load_stage1_checkpoint(DEFAULT_3K_CHECKPOINT, device=device)

    infer_a = LinerInferenceConfig(
        difficulty=15.3,
        bpm=None,
        steps=8,
        seed=0,
        device=device,
        name="赴大荒 (BeatMorph-Liner 3K)",
        composer="Unknown",
        charter="BeatMorph-Liner",
    )
    res_a = generate_zero_prior_chart(
        model,
        cfg,
        feature_path=feat_path,
        feature_meta_path=feat_meta,
        audio_path=audio_path,
        infer_config=infer_a,
    )
    export_info = export_zero_prior_artifacts(
        res_a,
        DEFAULT_OUT_DIR,
        audio_path=audio_path,
        pez_name="fudahuang_liner_3k.pez",
    )

    total_beats = float(
        seconds_to_tau(res_a.duration_s, [BpmPoint(time_beats=0.0, bpm=res_a.tempo.bpm)]),
    )
    static_prog = _static_baseline_program(total_beats, len(res_a.working_template.lines))
    infer_b = LinerInferenceConfig(
        difficulty=15.3,
        bpm=res_a.tempo.bpm,
        offset_s=res_a.tempo.offset_s,
        steps=8,
        seed=0,
        device=device,
        name="StaticBaseline",
        composer="Unknown",
    )
    res_b = generate_zero_prior_chart(
        model,
        cfg,
        feature_path=feat_path,
        feature_meta_path=feat_meta,
        audio_path=audio_path,
        infer_config=infer_b,
        program_override=static_prog,
    )

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if device == "cuda" else 0.0
    )
    payload = {
        "checkpoint_step": meta.get("step"),
        "device": device,
        "peak_vram_mib": peak_vram_mib,
        "arm_a_liner": _summarize_arm(res_a),
        "arm_b_static": _summarize_arm(res_b),
        "exported": export_info,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
