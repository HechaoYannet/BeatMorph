"""BeatMorph-Liner：Phigros 判定线条件编排、音符微振动与群对称舞台表演引擎。"""

from beatmorph_liner.audio_tokens import (
    BeatAudioTokens,
    TempoEstimate,
    estimate_audio_tempo,
    estimate_tempo_from_flux,
    extract_beat_audio_tokens,
    mert_novelty_flux,
)
from beatmorph_liner.compiler import (
    DuckingWindow,
    compile_group_macro,
    compile_group_macros,
    compile_working_line,
    compile_working_lines,
)
from beatmorph_liner.decompiler import (
    CANDIDATE_EASINGS,
    DecompileConfig,
    DecompileStats,
    decompile_working_lines,
)
from beatmorph_liner.dsl import (
    ChoreographyProgram,
    CyclicGroupMacro,
    GroupMacro,
    LatticeGridMacro,
    MusicSection,
    PhaseWaveMacro,
    ScalarSegment,
    SectionKind,
    WorkingLineSpec,
)
from beatmorph_liner.eval import (
    LinerEvalMetrics,
    evaluate_liner_chart,
    summarize_benchmark,
    target_nps_for_difficulty,
)
from beatmorph_liner.hfsm import generate_hfsm_program, segment_music_structure
from beatmorph_liner.inference import (
    DEFAULT_3K_CHECKPOINT,
    LinerGenerationResult,
    LinerInferenceConfig,
    export_zero_prior_artifacts,
    generate_zero_prior_chart,
    load_stage1_checkpoint,
)
from beatmorph_liner.pipeline import (
    assemble_final_chart,
    build_working_template,
    compute_ducking_windows,
)
from beatmorph_liner.serializer import estimate_dsl_tokens, program_to_text, text_to_program
from beatmorph_liner.symmetry import ChartSymmetryReport, analyze_chart_symmetry
from beatmorph_liner.vibration import VibrationConfig, synthesize_micro_vibration

__all__ = [
    "CANDIDATE_EASINGS",
    "DEFAULT_3K_CHECKPOINT",
    "BeatAudioTokens",
    "ChartSymmetryReport",
    "ChoreographyProgram",
    "CyclicGroupMacro",
    "DecompileConfig",
    "DecompileStats",
    "DuckingWindow",
    "GroupMacro",
    "LatticeGridMacro",
    "LinerEvalMetrics",
    "LinerGenerationResult",
    "LinerInferenceConfig",
    "MusicSection",
    "PhaseWaveMacro",
    "ScalarSegment",
    "SectionKind",
    "TempoEstimate",
    "VibrationConfig",
    "WorkingLineSpec",
    "analyze_chart_symmetry",
    "assemble_final_chart",
    "build_working_template",
    "compile_group_macro",
    "compile_group_macros",
    "compile_working_line",
    "compile_working_lines",
    "compute_ducking_windows",
    "decompile_working_lines",
    "estimate_audio_tempo",
    "estimate_dsl_tokens",
    "estimate_tempo_from_flux",
    "evaluate_liner_chart",
    "export_zero_prior_artifacts",
    "extract_beat_audio_tokens",
    "generate_hfsm_program",
    "generate_zero_prior_chart",
    "load_stage1_checkpoint",
    "mert_novelty_flux",
    "program_to_text",
    "segment_music_structure",
    "summarize_benchmark",
    "synthesize_micro_vibration",
    "target_nps_for_difficulty",
    "text_to_program",
]
