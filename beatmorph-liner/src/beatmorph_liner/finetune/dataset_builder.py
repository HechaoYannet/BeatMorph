"""Zero-leakage multimodal dataset & live RLVR task builder for LFM3-Omni-2B.

Constructs four curated, verified training pillars (strictly excluding `《赴大荒》`,
test charts `{9668, 11616, 51352, 54604}`, and `opencompass/humaneval`):

1. **ModelScope Python Coding & Exact-Patch Debugging** (`CodeExercise-Python-27k`):
   - `ast.parse`-verified concise Python exercises (no long-CoT degradation on 2B).
   - Programmatically injected traceback-repair multi-turn `<tool_call>` episodes
     (`IndentationError`, dedented-line `NameError`, `SyntaxError`, off-by-one/arg bugs).
   - Verifiable self-contained Python unit-test RLVR prompts (disjoint from HumanEval).
2. **Real Audio-Conditioned Omni Director** (`charts_clean_600_v3.jsonl` non-test songs):
   - Real 16 kHz mono multi-clip highlight waveforms + real 75 Hz MERT structure +
     real human RAG motifs (`outputs/liner_rag_v3`).
   - Acoustic-property-grounded natural arcs + minimalist / dramatic / Chinese prompts,
     100% verified by `score_director_completion(..., passed=True)`.
3. **Real Multi-Turn `ChoreographyFSMAgent` Trajectories + Live GiGPO Workspaces**:
   - Actually executed inside real jailed `ChoreoWorkspace` instances with authentic
     `read_file`, `inspect_audio`, `edit_file`, `compile_and_check`, `render_preview` PNG,
     and `finish` tool outputs — covering both clean choreography authoring and live
     bug/traceback recovery.
4. **Anti-Forgetting Multimodal Replay**:
   - Synthetic non-test OCR/geometry images and clean Q&A anchors to prevent VQA/ASR drift.
"""

from __future__ import annotations

import ast
import json
import random
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import librosa
import numpy as np
from PIL import Image, ImageDraw

from beatmorph.core.contracts import (
    BpmPoint,
    NoteType,
    PhigrosNote,
    Side,
)
from beatmorph.infra.feature_cache import load_feature_cache_checked
from beatmorph.io.formats.rpejson import dump_rpejson
from beatmorph_liner.agent.fsm_agent import _build_initial_user_message
from beatmorph_liner.agent.tools import ChoreoToolRegistry
from beatmorph_liner.agent.workspace import ChoreoWorkspace
from beatmorph_liner.finetune.rewards import (
    score_director_completion,
    score_python_code_completion,
)
from beatmorph_liner.finetune.trainer import FSMRLVRTask, RLVRPromptItem, SFTExample
from beatmorph_liner.route_b.compiler import compile_final_chart, compile_working_rig
from beatmorph_liner.route_b.omni_director import (
    NAMED_THEME_PALETTES,
    analyze_audio_structure,
    build_compact_director_v3_prompt,
    direct_choreography_plan,
    direct_from_mert_ssm,
    identify_extended_windows,
)
from beatmorph_liner.route_b.rag_library import HumanMotifRagIndex
from beatmorph_liner.route_b.scene_ir import (
    ClassicSceneOp,
    ExtendedAccentOp,
    PeripheralZone,
    TemporalSymmetryMode,
    WorkStageOverride,
)
from beatmorph_liner.route_b.schema import RouteBPrediction, StageArchetype

#: Strictly excluded held-out evaluation songs (ZERO training / RLVR leakage!)
HELD_OUT_CHART_IDS: Final[frozenset[int]] = frozenset({9668, 11616, 51352, 54604})
HELD_OUT_NAME_SUBSTRINGS: Final[tuple[str, ...]] = ("赴大荒",)

#: Compact StageCanvas + Phigros physics prompt (~380 tokens) for 8 GB VRAM FSM SFT/RLVR.
FSM_COMPACT_SKILL_PROMPT: Final[str] = (
    "Respond with text.\n"
    "You are the BeatMorph Phigros Choreography Editing Agent editing `choreography.py` "
    "inside a jailed workspace.\n"
    "Stage Physics (RPE v140): x in [-675, +675] (RPE_STAGE_HALF_WIDTH), y in [-450, +450] "
    "(RPE_STAGE_HALF_HEIGHT), rot in clockwise degrees, alpha in [0, 255] (decor 110-165), "
    "timestamps in physical seconds.\n"
    "StageCanvas API inside `build_choreography(canvas, context)`:\n"
    "- `canvas.mute_existing_decor_in_range(t0, t1, fade_s=0.10)` / `canvas.clear_existing_decor()`\n"
    "- Classic (`line.png`, NO `.color()`/`.scale_x()`/`.scale_y()`): "
    "`canvas.add_classic_line(name, father=0, z_order=-2)`, "
    "`canvas.add_pivot_rig(name, father=0)`, `polar_offset(r, deg)`\n"
    "- Extended (peripheral ONLY `|x| >= 418.5` or `y >= 243`, brief <=1.25s, symmetric pairs): "
    "`canvas.add_extended_line(name, father=-1, z_order=-5)` with `.pose()`, `.scale_x(..., scale_x_for_px(px), ...)`, "
    "`.scale_y(...)`, `.color(..., DEFAULT_EXTENDED_PALETTE[0], DEFAULT_EXTENDED_PALETTE[1])`, `.fade_pulse(...)`\n"
    "- Camera & RAG: `canvas.add_camera_offset(t0, t1, dy=(...), drot=(...), easing=...)`, "
    "`canvas.add_rag_clip(context['rag_dir'], motif_id, start_s=..., duration_s=...)`\n"
    "Mandatory FSM Workflow: 1) `read_file`/`grep_file`/`inspect_audio` -> 2) surgical exact-match `edit_file` "
    "(keep 4-space indentation inside `build_choreography`; CRITICAL: `target` MUST be exact verbatim source lines "
    "from `read_file` WITHOUT line-number prefixes like `'47: '` and WITHOUT traceback carets) "
    "-> 3) `compile_and_check` (fix any traceback before finishing) "
    "-> 4) optional `render_preview` -> 5) `finish(summary)`."
)

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n([\s\S]*?)```", flags=re.IGNORECASE)

_PATCH_TOOLS: Final[list[dict[str, Any]]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a 1-indexed line range from a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 120},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace one exact unique substring in a Python file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
]


@dataclass(frozen=True, slots=True)
class SongAsset:
    """Verified non-test Phigros song asset with audio, 75 Hz MERT, and RPEJSON chart."""

    chart_id: int
    name: str
    difficulty: float
    audio_path: Path
    features_path: Path
    chart_path: Path


def _is_held_out(chart_id: int, name: str) -> bool:
    if chart_id in HELD_OUT_CHART_IDS:
        return True
    return any(sub in name for sub in HELD_OUT_NAME_SUBSTRINGS)


def discover_nontest_songs(
    processed_dir: Path = Path(r"D:\otherProject\BeatMorph\data\processed"),
    *,
    manifest_name: str = "charts_clean_600_v3.jsonl",
    seed: int = 42,
) -> list[SongAsset]:
    """Return deterministically shuffled non-test songs with audio + MERT + RPEJSON chart."""
    manifest = processed_dir / manifest_name
    lines = manifest.read_text(encoding="utf-8").splitlines()[1:]
    audio_by_stem = {p.stem: p for p in (processed_dir / "audio").iterdir() if p.is_file()}
    feat_by_stem = {
        p.stem: p
        for p in (processed_dir / "features").iterdir()
        if p.is_file() and p.suffix == ".npz"
    }

    songs: list[SongAsset] = []
    seen_ids: set[int] = set()
    for ln in lines:
        row = json.loads(ln)
        cid = int(row["chart_id"])
        name = str(row.get("name") or "")
        if cid in seen_ids or _is_held_out(cid, name):
            continue
        fk = str(row.get("feature_key") or "")
        cp = processed_dir / "charts" / str(row.get("chart_path") or "")
        ap = audio_by_stem.get(fk)
        fp = feat_by_stem.get(fk)
        if ap is not None and fp is not None and cp.is_file():
            seen_ids.add(cid)
            songs.append(
                SongAsset(
                    chart_id=cid,
                    name=name,
                    difficulty=float(row.get("difficulty") or 15.0),
                    audio_path=ap,
                    features_path=fp,
                    chart_path=cp,
                )
            )
    rng = random.Random(seed)
    rng.shuffle(songs)
    return songs


def extract_highlight_wav_16k(
    audio_path: Path,
    *,
    total_duration_s: float = 12.0,
    n_clips: int = 3,
    sr: int = 16_000,
) -> tuple[np.ndarray, dict[str, float]]:
    """Extract multi-clip 16 kHz mono highlight audio + simple acoustic descriptors."""
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
    dur_s = float(len(y)) / float(sr)
    if dur_s <= total_duration_s:
        clip = y.astype(np.float32)
    else:
        seg_len = int((total_duration_s / float(n_clips)) * sr)
        anchors = [0.12, 0.48, 0.78] if n_clips == 3 else np.linspace(0.10, 0.80, n_clips).tolist()
        parts: list[np.ndarray] = []
        for frac in anchors:
            start = max(0, min(len(y) - seg_len, int(frac * len(y))))
            parts.append(y[start : start + seg_len])
        clip = np.concatenate(parts).astype(np.float32)

    rms = float(np.sqrt(np.mean(clip**2) + 1e-12))
    cent = float(np.mean(librosa.feature.spectral_centroid(y=clip, sr=sr)))
    onset_env = librosa.onset.onset_strength(y=clip, sr=sr)
    onset_mean = float(np.mean(onset_env))
    dyn_range = float(np.percentile(np.abs(clip), 95) / (np.percentile(np.abs(clip), 30) + 1e-5))
    return clip, {
        "rms": rms,
        "centroid_hz": cent,
        "onset_mean": onset_mean,
        "dyn_range": dyn_range,
        "full_dur_s": dur_s,
    }


def _build_acoustic_director_target(  # noqa: PLR0915
    *,
    control_sheet: Any,  # noqa: ANN401
    rag_matches: list[Any],
    acoustics: dict[str, float],
    medians: dict[str, float],
    arm: str,
    rng: random.Random,
) -> tuple[str, dict[str, Any], bool]:
    """Generate an acoustically grounded, verified compact director JSON + user prompt.

    Uses empirical dataset medians across 8 balanced acoustic octants `(bright, fast, dynamic)`
    so distinct tracks genuinely diverge in palette, classic ops, work modes, and artistic concept.
    """
    cent = acoustics["centroid_hz"]
    onset = acoustics["onset_mean"]
    dyn = acoustics["dyn_range"]

    is_bright = cent >= medians["centroid_hz"]
    is_fast = onset >= medians["onset_mean"]
    is_dynamic = dyn >= medians["dyn_range"]
    octant = (4 if is_bright else 0) + (2 if is_fast else 0) + (1 if is_dynamic else 0)

    n_secs = len(control_sheet.sections)
    n_climax = sum(
        1
        for s in control_sheet.sections
        if s.archetype in (StageArchetype.S1_SYM_CLIMAX, StageArchetype.S3_KINETIC_BURST)
    )

    # 8 balanced acoustic octant profiles -> genuinely distinct palettes & artistic voices
    octant_profiles: tuple[tuple[str, str, float], ...] = (
        (
            "warm_gold",
            f"Intimate, warm low-register ballad spanning {n_secs} sections with steady breathing lines and gentle symmetric bloom.",
            0.86,
        ),
        (
            "soft_violet",
            f"Deep atmospheric narrative across {n_secs} sections with wide dynamic swells rising into {n_climax} luminous climax peaks.",
            0.94,
        ),
        (
            "crimson",
            f"Dark, percussive bass-driven groove with tight rhythmic cascades and punchy chorus framing across {n_secs} sections.",
            1.08,
        ),
        (
            "crimson",
            f"Explosive low-end dramatic contrast pitting hushed verses against relentless {n_climax}-peak kinetic bursts.",
            1.14,
        ),
        (
            "jade_epic",
            f"Airy, crystalline melodic phrasing across {n_secs} sections with clean geometric framing and poised negative space.",
            0.90,
        ),
        (
            "jade_epic",
            f"Soaring bright orchestral-electronic arc balancing translucent calm interludes against sweeping {n_climax}-peak vistas.",
            1.00,
        ),
        (
            "cool_cyan",
            f"High-velocity bright electronic pulse with razor-sharp rhythmic sweeps and taut dual-line drive across {n_secs} sections.",
            1.10,
        ),
        (
            "soft_violet",
            f"Electrifying hyper-dynamic cyberpunk anthem contrasting crisp minimalist drops with dazzling {n_climax}-peak orbital climaxes.",
            1.16,
        ),
    )
    nat_pal, mood_desc, nat_scale = octant_profiles[octant]

    valid_pals = [p for p in sorted(NAMED_THEME_PALETTES.keys()) if p != "default"]
    calm_ops = [
        ClassicSceneOp.PERSPECTIVE_FRAME.value,
        ClassicSceneOp.BLACKOUT_SHUTTER.value,
        ClassicSceneOp.AFTERIMAGE_TRAIL.value,
    ]
    mid_ops = [
        ClassicSceneOp.AFTERIMAGE_TRAIL.value,
        ClassicSceneOp.PIVOT_RIBBON.value,
        ClassicSceneOp.KINETIC_SWEEP.value,
        ClassicSceneOp.PERSPECTIVE_FRAME.value,
    ]
    climax_ops = [
        ClassicSceneOp.DOMINO_CASCADE.value,
        ClassicSceneOp.KINETIC_SWEEP.value,
        ClassicSceneOp.PIVOT_RIBBON.value,
    ]

    ext_ops = [
        op.value for op in ExtendedAccentOp if op is not ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR
    ]
    zones = [z.value for z in PeripheralZone]
    syms = [s.value for s in TemporalSymmetryMode]

    # Pick 3-4 real RAG highlights anchored to actual high-energy / distinct sections
    ranked_secs = sorted(
        control_sheet.sections,
        key=lambda s: s.camera_energy + s.accent_density,
        reverse=True,
    )
    rag_picks: list[dict[str, Any]] = []
    if rag_matches:
        for idx, sec in enumerate(ranked_secs[: min(4, len(ranked_secs))]):
            same_arch = [m for m in rag_matches if m.motif.archetype_hint == sec.archetype]
            chosen_m = (
                same_arch[idx % len(same_arch)]
                if same_arch
                else rag_matches[idx % len(rag_matches)]
            )
            rag_picks.append({"sec_id": sec.section_id, "rag_id": chosen_m.motif.motif_id})

    # Distinct per-octant op permutations so different audio signatures choose distinct choreography
    shift_c = octant % len(calm_ops)
    shift_k = (octant * 3 + (1 if is_fast else 0)) % len(mid_ops)
    shift_x = (octant + (1 if is_dynamic else 0)) % len(climax_ops)

    climax_w1_cycle = [
        WorkStageOverride.TOP_BOTTOM.value,
        WorkStageOverride.CRADLE_V.value,
        WorkStageOverride.SIDEWALL_DUAL.value,
        WorkStageOverride.ORTHOGONAL_L.value,
    ]

    if arm == "natural":
        user_prompt = ""
        enable_ext = True
        pal = nat_pal
        iscale = nat_scale
        arch_classic = {
            StageArchetype.S0_NEGATIVE_SPACE.value: calm_ops[shift_c],
            StageArchetype.S4_FRAMED_CALM.value: calm_ops[(shift_c + 1) % len(calm_ops)],
            StageArchetype.S2_LAYERED_CAMERA.value: mid_ops[shift_k],
            StageArchetype.S5_ANTICIPATION_BRIDGE.value: mid_ops[(shift_k + 1) % len(mid_ops)],
            StageArchetype.S6_DUAL_CAMERA_DRIVE.value: mid_ops[(shift_k + 2) % len(mid_ops)],
            StageArchetype.S7_ANGLED_DIALOGUE.value: mid_ops[(shift_k + 3) % len(mid_ops)],
            StageArchetype.S1_SYM_CLIMAX.value: climax_ops[shift_x],
            StageArchetype.S3_KINETIC_BURST.value: climax_ops[(shift_x + 1) % len(climax_ops)],
        }
        work_modes = {
            StageArchetype.S1_SYM_CLIMAX.value: climax_w1_cycle[octant % len(climax_w1_cycle)],
            StageArchetype.S3_KINETIC_BURST.value: climax_w1_cycle[
                (octant + 2) % len(climax_w1_cycle)
            ],
            StageArchetype.S6_DUAL_CAMERA_DRIVE.value: WorkStageOverride.SOLO_HANDOFF.value
            if is_fast
            else WorkStageOverride.SINGLE_W1.value,
            StageArchetype.S7_ANGLED_DIALOGUE.value: WorkStageOverride.ORTHOGONAL_L.value
            if is_dynamic
            else WorkStageOverride.SINGLE_W1.value,
        }
        concept = mood_desc
    elif arm == "minimalist":
        pal = rng.choice(valid_pals)
        user_prompt = (
            f"Minimalist pure classic stage only: disable extended lines, keep single-line focus "
            f"with clean geometric framing and {pal} atmosphere."
        )
        enable_ext = False
        iscale = 0.80
        arch_classic = {
            StageArchetype.S0_NEGATIVE_SPACE.value: calm_ops[0],
            StageArchetype.S4_FRAMED_CALM.value: calm_ops[min(1, len(calm_ops) - 1)],
            StageArchetype.S2_LAYERED_CAMERA.value: mid_ops[0],
            StageArchetype.S5_ANTICIPATION_BRIDGE.value: mid_ops[min(1, len(mid_ops) - 1)],
            StageArchetype.S6_DUAL_CAMERA_DRIVE.value: mid_ops[min(2, len(mid_ops) - 1)],
            StageArchetype.S7_ANGLED_DIALOGUE.value: calm_ops[0],
            StageArchetype.S1_SYM_CLIMAX.value: climax_ops[0],
            StageArchetype.S3_KINETIC_BURST.value: climax_ops[min(1, len(climax_ops) - 1)],
        }
        work_modes = {
            StageArchetype.S1_SYM_CLIMAX.value: WorkStageOverride.SINGLE_W1.value,
            StageArchetype.S3_KINETIC_BURST.value: WorkStageOverride.SINGLE_W1.value,
            StageArchetype.S6_DUAL_CAMERA_DRIVE.value: WorkStageOverride.SOLO_HANDOFF.value,
            StageArchetype.S7_ANGLED_DIALOGUE.value: WorkStageOverride.SINGLE_W1.value,
        }
        concept = "Restrained minimalist pure-classic presentation with crisp negative space and zero extended clutter."
    elif arm == "dramatic":
        pal = rng.choice(valid_pals)
        user_prompt = (
            f"Dramatic emotional contrast with bold dual-line climax (TOP_BOTTOM / SIDEWALL_DUAL), "
            f"rich RAG highlights, and symmetric peripheral accents in {pal} palette."
        )
        enable_ext = True
        iscale = 1.15
        arch_classic = {
            StageArchetype.S0_NEGATIVE_SPACE.value: calm_ops[0],
            StageArchetype.S4_FRAMED_CALM.value: calm_ops[-1],
            StageArchetype.S2_LAYERED_CAMERA.value: mid_ops[(shift_k + 1) % len(mid_ops)],
            StageArchetype.S5_ANTICIPATION_BRIDGE.value: mid_ops[(shift_k + 2) % len(mid_ops)],
            StageArchetype.S6_DUAL_CAMERA_DRIVE.value: climax_ops[0],
            StageArchetype.S7_ANGLED_DIALOGUE.value: mid_ops[0],
            StageArchetype.S1_SYM_CLIMAX.value: climax_ops[-1],
            StageArchetype.S3_KINETIC_BURST.value: climax_ops[(shift_k + 1) % len(climax_ops)],
        }
        work_modes = {
            StageArchetype.S1_SYM_CLIMAX.value: WorkStageOverride.TOP_BOTTOM.value,
            StageArchetype.S3_KINETIC_BURST.value: WorkStageOverride.SIDEWALL_DUAL.value,
            StageArchetype.S6_DUAL_CAMERA_DRIVE.value: WorkStageOverride.CRADLE_V.value,
            StageArchetype.S7_ANGLED_DIALOGUE.value: WorkStageOverride.ORTHOGONAL_L.value,
        }
        concept = f"High-contrast theatrical arc contrasting austere openings against explosive {pal} dual-line choruses."
    else:  # bilingual Chinese steering
        pal = rng.choice(valid_pals)
        wants_no_ext = rng.random() < 0.30
        if wants_no_ext:
            user_prompt = (
                f"纯经典判定线表演，禁用扩展轨，开场留白克制，副歌干净利落，主色调参考 {pal}。"
            )
            enable_ext = False
            iscale = 0.85
            concept = "克制的纯经典舞台编排，主歌保留充足留白，副歌采用干净利落的几何呼应。"
        else:
            user_prompt = f"主歌冷静克制，高潮采用强烈对称爆发与双线舞台对比，间歇期与进行段在外围加入短促对称光束，配色 {pal}。"
            enable_ext = True
            iscale = 1.05
            concept = f"随音乐起伏强化的双通道舞台编排，主歌克制呼吸、高潮对称爆发，并以外围短促呼应点缀 {pal} 氛围。"
        arch_classic = {
            StageArchetype.S0_NEGATIVE_SPACE.value: calm_ops[shift_c % len(calm_ops)],
            StageArchetype.S4_FRAMED_CALM.value: calm_ops[(shift_c + 1) % len(calm_ops)],
            StageArchetype.S2_LAYERED_CAMERA.value: mid_ops[0],
            StageArchetype.S5_ANTICIPATION_BRIDGE.value: mid_ops[(shift_k + 1) % len(mid_ops)],
            StageArchetype.S6_DUAL_CAMERA_DRIVE.value: mid_ops[(shift_k + 2) % len(mid_ops)],
            StageArchetype.S7_ANGLED_DIALOGUE.value: mid_ops[(shift_k + 3) % len(mid_ops)],
            StageArchetype.S1_SYM_CLIMAX.value: climax_ops[shift_k % len(climax_ops)],
            StageArchetype.S3_KINETIC_BURST.value: climax_ops[(shift_k + 1) % len(climax_ops)],
        }
        work_modes = {
            StageArchetype.S1_SYM_CLIMAX.value: WorkStageOverride.TOP_BOTTOM.value,
            StageArchetype.S3_KINETIC_BURST.value: WorkStageOverride.CRADLE_V.value,
            StageArchetype.S6_DUAL_CAMERA_DRIVE.value: WorkStageOverride.SOLO_HANDOFF.value,
            StageArchetype.S7_ANGLED_DIALOGUE.value: WorkStageOverride.SINGLE_W1.value,
        }

    ext_style = {
        "rest_op": ext_ops[shift_c % len(ext_ops)],
        "rest_zone": zones[0],  # LEFT_RIGHT_EDGES
        "rest_sym": syms[0],  # MIRROR_LR
        "rise_op": ext_ops[(shift_k + 1) % len(ext_ops)],
        "rise_zone": zones[1 % len(zones)],  # TOP_SKY_MARGIN
        "rise_sym": syms[-1],  # CALL_RESPONSE
    }
    target_obj: dict[str, Any] = {
        "artistic_concept": concept,
        "enable_extended": enable_ext,
        "palette_name": pal,
        "intensity_scale": round(iscale, 2),
        "archetype_classic_ops": arch_classic,
        "archetype_work_modes": work_modes,
        "highlight_rag_picks": rag_picks,
        "extended_style": ext_style,
    }
    return user_prompt, target_obj, enable_ext


def build_audio_director_dataset(
    songs: list[SongAsset],
    rag_dir: Path = Path("outputs/liner_rag_v3"),
    *,
    n_sft_songs: int = 28,
    n_rlvr_songs: int = 8,
    seed: int = 42,
) -> tuple[list[SFTExample], list[RLVRPromptItem]]:
    """Build real audio-conditioned Omni Director SFT examples + disjoint RLVR prompts."""
    rng = random.Random(seed)
    rag_index = HumanMotifRagIndex.load(rag_dir)
    sft_examples: list[SFTExample] = []
    rlvr_prompts: list[RLVRPromptItem] = []

    selected_sft = songs[:n_sft_songs]
    selected_rlvr = songs[n_sft_songs : n_sft_songs + n_rlvr_songs]

    # Pre-scan SFT songs to compute true empirical acoustic medians (prevents octant collapse!)
    prepared_sft: list[tuple[SongAsset, np.ndarray, dict[str, float], Any, Any, list[Any]]] = []
    for song in selected_sft:
        try:
            mert_feats, _meta = load_feature_cache_checked(song.features_path)
            wav_16k, acoustics = extract_highlight_wav_16k(song.audio_path, total_duration_s=7.5)
            structure = analyze_audio_structure(mert_feats, duration_s=acoustics["full_dur_s"])
            sheet = direct_from_mert_ssm(structure, difficulty=song.difficulty)
            ext_windows = identify_extended_windows(sheet, structure)
            audio_vec = np.asarray(mert_feats, dtype=np.float32).mean(axis=0)
            rag_matches = list(rag_index.retrieve(audio_vec, top_k=6))
            prepared_sft.append((song, wav_16k, acoustics, sheet, ext_windows, rag_matches))
        except Exception:
            continue

    if prepared_sft:
        medians = {
            "centroid_hz": float(np.median([x[2]["centroid_hz"] for x in prepared_sft])),
            "onset_mean": float(np.median([x[2]["onset_mean"] for x in prepared_sft])),
            "dyn_range": float(np.median([x[2]["dyn_range"] for x in prepared_sft])),
        }
    else:
        medians = {"centroid_hz": 2200.0, "onset_mean": 1.35, "dyn_range": 5.5}

    steered_cycle = ("minimalist", "dramatic", "bilingual_zh")
    for s_idx, (_song, wav_16k, acoustics, sheet, ext_windows, rag_matches) in enumerate(
        prepared_sft
    ):
        arms_for_song = ("natural", steered_cycle[s_idx % len(steered_cycle)])
        for arm in arms_for_song:
            user_prompt, target_obj, eff_ext = _build_acoustic_director_target(
                control_sheet=sheet,
                rag_matches=rag_matches,
                acoustics=acoustics,
                medians=medians,
                arm=arm,
                rng=rng,
            )
            sys_prompt, user_msg = build_compact_director_v3_prompt(
                sheet,
                ext_windows,
                rag_matches=rag_matches,
                user_prompt=user_prompt,
                enable_extended=eff_ext,
            )
            target_json = json.dumps(target_obj, ensure_ascii=False)
            ver = score_director_completion(
                target_json,
                control_sheet=sheet,
                extended_windows=ext_windows,
                rag_matches=rag_matches,
                user_prompt=user_prompt,
                enable_extended=eff_ext,
            )
            if not ver.passed:
                continue
            sft_examples.append(
                SFTExample(
                    tag=f"director_{arm}",
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "audio", "audio": wav_16k},
                                {"type": "text", "text": user_msg},
                            ],
                        },
                        {"role": "assistant", "content": target_json},
                    ],
                )
            )

    rlvr_prompt_specs = [
        ("", True),
        ("Minimalist pure classic stage only, disable extended lines, clean framing.", False),
        ("Dramatic high-contrast dual-line climax with symmetric peripheral beams.", True),
        ("主歌克制留白，高潮强烈对称爆发，外围短促呼应光束。", True),
    ]
    for idx, song in enumerate(selected_rlvr):
        try:
            mert_feats, _meta = load_feature_cache_checked(song.features_path)
            wav_16k, acoustics = extract_highlight_wav_16k(song.audio_path, total_duration_s=7.5)
            structure = analyze_audio_structure(mert_feats, duration_s=acoustics["full_dur_s"])
            sheet = direct_from_mert_ssm(structure, difficulty=song.difficulty)
            ext_windows = identify_extended_windows(sheet, structure)
            audio_vec = np.asarray(mert_feats, dtype=np.float32).mean(axis=0)
            rag_matches = list(rag_index.retrieve(audio_vec, top_k=6))
        except Exception:
            continue
        u_prompt, eff_ext = rlvr_prompt_specs[idx % len(rlvr_prompt_specs)]
        sys_prompt, user_msg = build_compact_director_v3_prompt(
            sheet,
            ext_windows,
            rag_matches=rag_matches,
            user_prompt=u_prompt,
            enable_extended=eff_ext,
        )

        def _make_reward(sh: Any, ew: Any, rm: Any, up: str, ex: bool) -> Any:  # noqa: ANN401
            return lambda txt: (
                score_director_completion(
                    txt,
                    control_sheet=sh,
                    extended_windows=ew,
                    rag_matches=rm,
                    user_prompt=up,
                    enable_extended=ex,
                ).total
            )

        rlvr_prompts.append(
            RLVRPromptItem(
                prompt_id=f"dir_rlvr_{song.chart_id}",
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": wav_16k},
                            {"type": "text", "text": user_msg},
                        ],
                    },
                ],
                reward_fn=_make_reward(sheet, ext_windows, rag_matches, u_prompt, eff_ext),
            )
        )

    return sft_examples, rlvr_prompts


def _extract_python_block(text: str) -> str | None:
    m = _CODE_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return None


def build_modelscope_python_and_patch_datasets(  # noqa: PLR0912, PLR0915
    jsonl_path: Path = Path(
        r"D:\otherProject\qwen-omni-reserach\datasets\code_exercise_py27k\CodeExercise-Python-27k.jsonl"
    ),
    *,
    n_code_qa: int = 200,
    n_patch_debug: int = 80,
    seed: int = 42,
) -> tuple[list[SFTExample], list[RLVRPromptItem]]:
    """Curate verified Python coding Q&A + exact-patch traceback debugging from ModelScope."""
    rng = random.Random(seed)
    pool: list[tuple[str, str, str]] = []  # (human, bot_full, pure_code)
    with jsonl_path.open(encoding="utf-8") as handle:
        for line_idx, raw_line in enumerate(handle):
            if line_idx > 10_000:
                break
            row = json.loads(raw_line)
            rounds = row.get("chat_rounds") or []
            if len(rounds) < 2:
                continue
            human = str(rounds[0].get("content") or "").strip()
            bot = str(rounds[1].get("content") or "").strip()
            if not (40 <= len(human) <= 550 and 100 <= len(bot) <= 1300):
                continue
            code = _extract_python_block(bot)
            if (
                not code
                or "def " not in code
                or len(code.splitlines()) < 4
                or len(code.splitlines()) > 32
            ):
                continue
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            pool.append((human, bot, code))

    rng.shuffle(pool)
    qa_examples: list[SFTExample] = []
    n_sig_comp = max(1, n_code_qa // 3)
    for human, _bot, code in pool[: n_code_qa - n_sig_comp]:
        qa_examples.append(
            SFTExample(
                tag="modelscope_python_qa",
                messages=[
                    {
                        "role": "system",
                        "content": "Respond with text.\nWrite clean, concise, bug-free Python code including any required imports.",
                    },
                    {"role": "user", "content": human},
                    {"role": "assistant", "content": f"```python\n{code}\n```"},
                ],
            )
        )

    # Signature-preserving function-completion examples mined strictly from CodeExercise-Python-27k
    # (teaches keeping top-level imports like `from typing import List` intact in executable completions!)
    sig_examples: list[SFTExample] = []
    for _human, _bot, code in pool[n_code_qa - n_sig_comp :]:
        if len(sig_examples) >= n_sig_comp:
            break
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if len(fn_nodes) != 1 or not fn_nodes[0].body:
            continue
        fn = fn_nodes[0]
        src_lines = code.splitlines()
        doc = ast.get_docstring(fn)
        if not doc:
            continue
        # Slice prompt up through end of docstring (preserving any imports above `def`)
        doc_node = fn.body[0]
        header_end = getattr(doc_node, "end_lineno", fn.lineno)
        if not header_end or header_end >= len(src_lines):
            continue
        sig_prompt = "\n".join(src_lines[:header_end]) + "\n"
        sig_examples.append(
            SFTExample(
                tag="modelscope_python_sig_complete",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Respond with text.\n"
                            "Complete the given Python function accurately. Output ONLY complete, "
                            "executable Python code including all imports and the function definition."
                        ),
                    },
                    {"role": "user", "content": sig_prompt},
                    {"role": "assistant", "content": f"```python\n{code}\n```"},
                ],
            )
        )
    qa_examples.extend(sig_examples)

    # Synthesize exact-patch traceback repair episodes (targeting LFM3's exact real failure modes!)
    patch_examples: list[SFTExample] = []
    bug_types = ("dedent_body", "missing_colon", "bad_indent", "wrong_var_name")
    for idx, (_human, _bot, code) in enumerate(pool[n_code_qa : n_code_qa + n_patch_debug * 2]):
        if len(patch_examples) >= n_patch_debug:
            break
        lines = code.splitlines()
        body_idxs = [
            i
            for i, ln in enumerate(lines)
            if i > 0
            and ln.startswith("    ")
            and ln.strip()
            and not ln.strip().startswith(("#", '"""', "'''"))
        ]
        if not body_idxs:
            continue
        bug_kind = bug_types[idx % len(bug_types)]
        li = body_idxs[0]
        orig_line = lines[li]
        broken_lines = list(lines)

        if bug_kind == "dedent_body":
            # Exact failure mode observed live on LFM3-Omni-2B: a body line lost 4 spaces!
            broken_lines[li] = orig_line.lstrip()
            err_msg = (
                f"IndentationError / NameError at line {li + 1}: `{orig_line.lstrip()}` was dedented "
                "outside the function scope. Restore the 4-space indentation inside the function body."
            )
        elif bug_kind == "missing_colon":
            def_idx = next(
                (
                    i
                    for i, ln in enumerate(lines)
                    if ln.startswith("def ") and ln.rstrip().endswith(":")
                ),
                None,
            )
            if def_idx is None:
                continue
            li = def_idx
            orig_line = lines[li]
            broken_lines[li] = orig_line.rstrip()[:-1]
            err_msg = f"SyntaxError: expected ':' at solution.py line {li + 1}"
        elif bug_kind == "bad_indent":
            broken_lines[li] = "  " + orig_line  # 6 spaces -> unexpected indent
            err_msg = f"IndentationError: unexpected indent at solution.py line {li + 1}"
        else:
            # Rename one identifier inside the line to trigger NameError
            if "return " not in orig_line:
                continue
            broken_lines[li] = orig_line.replace("return ", "return undefined_tmp_var + ", 1)
            err_msg = (
                f"NameError: name 'undefined_tmp_var' is not defined at solution.py line {li + 1}"
            )

        lo = max(0, li - 1)
        hi = min(len(lines), li + 2)
        target_block = "\n".join(broken_lines[lo:hi])
        replacement_block = "\n".join(lines[lo:hi])
        broken_code = "\n".join(broken_lines)
        if broken_code.count(target_block) != 1 or target_block == replacement_block:
            continue

        numbered = "\n".join(f"{k + 1}: {ln}" for k, ln in enumerate(broken_lines))
        patch_examples.append(
            SFTExample(
                tag=f"patch_debug_{bug_kind}",
                tools=_PATCH_TOOLS,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Respond with text.\n"
                            "You are a surgical Python debugging agent. Inspect the file with `read_file` "
                            "and apply an exact unique multi-line replacement with `edit_file`."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Fix the error in `solution.py`:\n{err_msg}",
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "read_file",
                                    "arguments": {
                                        "path": "solution.py",
                                        "start_line": 1,
                                        "end_line": len(broken_lines),
                                    },
                                }
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "content": json.dumps(
                            {"ok": True, "content": numbered}, ensure_ascii=False
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "edit_file",
                                    "arguments": {
                                        "path": "solution.py",
                                        "target": target_block,
                                        "replacement": replacement_block,
                                    },
                                }
                            }
                        ],
                    },
                    {"role": "tool", "content": '{"ok": true, "lines_changed": 1}'},
                    {
                        "role": "assistant",
                        "content": f"Fixed line {li + 1} in `solution.py` via exact indentation/syntax patch.",
                    },
                ],
            )
        )

    # 16 compact, verifiable Python unit-test RLVR prompts (100% disjoint from HumanEval!)
    py_rlvr_specs: list[tuple[str, str, str]] = [
        (
            "py_wrap_deg",
            "Write a Python function `wrap_deg(deg: float) -> float` wrapping any degree angle into `[-180.0, 180.0)`.",
            "assert abs(wrap_deg(0.0)) < 1e-6\nassert abs(wrap_deg(180.0) - (-180.0)) < 1e-6\nassert abs(wrap_deg(270.0) - (-90.0)) < 1e-6\nassert abs(wrap_deg(-270.0) - 90.0) < 1e-6",
        ),
        (
            "py_lerp_clamp",
            "Write `lerp_clamp(a: float, b: float, t: float) -> float` linearly interpolating from `a` to `b` with `t` clamped to `[0.0, 1.0]`.",
            "assert abs(lerp_clamp(10, 20, 0.5) - 15) < 1e-6\nassert abs(lerp_clamp(10, 20, -2.0) - 10) < 1e-6\nassert abs(lerp_clamp(10, 20, 3.0) - 20) < 1e-6",
        ),
        (
            "py_ease_out_quad",
            "Write `ease_out_quad(t: float) -> float` returning `1 - (1 - u)**2` where `u = max(0.0, min(1.0, t))`.",
            "assert abs(ease_out_quad(0.0)) < 1e-6\nassert abs(ease_out_quad(0.5) - 0.75) < 1e-6\nassert abs(ease_out_quad(1.5) - 1.0) < 1e-6",
        ),
        (
            "py_merge_intervals",
            "Write `merge_intervals(spans: list[tuple[float, float]]) -> list[tuple[float, float]]` merging overlapping or touching `[start, end]` intervals sorted by start.",
            "assert merge_intervals([(3, 5), (1, 3), (6, 8)]) == [(1, 5), (6, 8)]\nassert merge_intervals([]) == []",
        ),
        (
            "py_rle_encode",
            "Write `rle_encode(items: list[str]) -> list[tuple[str, int]]` run-length encoding consecutive identical strings.",
            "assert rle_encode(['a','a','b','a']) == [('a',2),('b',1),('a',1)]\nassert rle_encode([]) == []",
        ),
        (
            "py_polar_xy",
            "Write `polar_xy(radius: float, deg: float) -> tuple[float, float]` returning `(radius * cos(rad), radius * sin(rad))`.",
            "import math\nx, y = polar_xy(10.0, 90.0)\nassert abs(x) < 1e-6 and abs(y - 10.0) < 1e-6\nx2, y2 = polar_xy(5.0, 180.0)\nassert abs(x2 + 5.0) < 1e-6 and abs(y2) < 1e-6",
        ),
        (
            "py_dedup_order",
            "Write `dedup_preserve(nums: list[int]) -> list[int]` removing duplicates while preserving first-seen order.",
            "assert dedup_preserve([3,1,3,2,1,4]) == [3,1,2,4]\nassert dedup_preserve([]) == []",
        ),
        (
            "py_chunk_list",
            "Write `chunk_list(xs: list[int], size: int) -> list[list[int]]` splitting `xs` into chunks of length `size` (raise `ValueError` if `size <= 0`).",
            "assert chunk_list([1,2,3,4,5], 2) == [[1,2],[3,4],[5]]\ntry:\n    chunk_list([1], 0)\n    assert False\nexcept ValueError:\n    pass",
        ),
        (
            "py_mirror_clamp",
            "Write `mirror_clamp(xs: list[float], limit: float = 675.0) -> list[tuple[float, float]]` returning `[(c, -c)]` for each `x` clamped to `[-limit, limit]`.",
            "assert mirror_clamp([100.0, 900.0]) == [(100.0, -100.0), (675.0, -675.0)]\nassert mirror_clamp([-800.0], 500.0) == [(-500.0, 500.0)]",
        ),
        (
            "py_moving_avg",
            "Write `moving_avg(vals: list[float], k: int) -> list[float]` returning sliding window averages of length `len(vals) - k + 1` (or `[]` if `len(vals) < k` or `k <= 0`).",
            "assert [round(v, 4) for v in moving_avg([1, 2, 3, 4], 2)] == [1.5, 2.5, 3.5]\nassert moving_avg([1], 3) == []",
        ),
        (
            "py_parse_beat",
            "Write `beat_to_float(triple: tuple[int, int, int]) -> float` converting RPE beat `(i, n, d)` to `i + n / d` (raise `ValueError` if `d <= 0`).",
            "assert abs(beat_to_float((2, 1, 4)) - 2.25) < 1e-6\ntry:\n    beat_to_float((1, 0, 0))\n    assert False\nexcept ValueError:\n    pass",
        ),
        (
            "py_hex_to_rgb",
            "Write `hex_to_rgb(code: str) -> tuple[int, int, int]` converting `'#80d4f5'` or `'80D4F5'` into `(128, 212, 245)`.",
            "assert hex_to_rgb('#80d4f5') == (128, 212, 245)\nassert hex_to_rgb('FF0080') == (255, 0, 128)",
        ),
    ]
    py_rlvr_items: list[RLVRPromptItem] = []

    def _make_py_reward(tc: str) -> Any:  # noqa: ANN401
        return lambda out: score_python_code_completion(out, test_code=tc).total

    for pid, prompt_txt, test_txt in py_rlvr_specs:
        py_rlvr_items.append(
            RLVRPromptItem(
                prompt_id=pid,
                messages=[
                    {
                        "role": "system",
                        "content": "Respond with text.\nOutput ONLY clean Python code implementing the requested function.",
                    },
                    {"role": "user", "content": prompt_txt},
                ],
                reward_fn=_make_py_reward(test_txt),
            )
        )

    return qa_examples + patch_examples, py_rlvr_items


def _choreo_edit_recipes(duration_s: float) -> list[dict[str, Any]]:
    """Return diverse, invariant-safe StageCanvas Python recipes & bug-fix scenarios."""
    t_mid = round(max(12.0, min(duration_s - 18.0, duration_s * 0.35)), 1)
    t_hi = round(max(24.0, min(duration_s - 10.0, duration_s * 0.62)), 1)
    anchor_target = (
        "    _ = context\n"
        "    # Existing decor from base_chart.json is preserved by default.\n"
        "    # Add custom choreography or surgical range replacements below."
    )
    return [
        {
            "name": "pivot_orbital",
            "instruction": (
                f"Add a 4-spoke classic PivotRig orbital rotating 360 degrees from {t_mid}s to {t_mid + 8.0:.1f}s "
                "using pure classic lines, then compile and verify."
            ),
            "target": anchor_target,
            "replacement": (
                "    _ = context\n"
                f"    pivot = canvas.add_pivot_rig('ChorusHub', father=0)\n"
                f"    pivot.pose({t_mid}, {t_mid + 8.0:.1f}, x=0.0, y=30.0, rot=(0.0, 360.0), easing=EASE_IN_OUT_SINE)\n"
                "    for k in range(4):\n"
                "        spoke = canvas.add_classic_line(f'OrbitalSpoke_{k + 1}', father=pivot, z_order=-2)\n"
                "        ang = k * 90.0\n"
                "        ox, oy = polar_offset(260.0, ang)\n"
                f"        spoke.pose({t_mid}, {t_mid + 8.0:.1f}, x=ox, y=oy, rot=ang + 90.0)\n"
                f"        spoke.fade_pulse({t_mid}, hold_s=7.2, fade_out_s=0.65, peak_alpha=135.0)"
            ),
            "preview_ts": [t_mid + 1.0, t_mid + 4.0, t_mid + 6.5],
            "check_substr": "add_pivot_rig",
        },
        {
            "name": "domino_sweep",
            "instruction": (
                f"Replace existing decor in [{t_hi}s, {t_hi + 4.0:.1f}s] with a 5-line staggered classic "
                "domino cascade sweep, then verify compilation."
            ),
            "target": anchor_target,
            "replacement": (
                "    _ = context\n"
                f"    canvas.mute_existing_decor_in_range({t_hi}, {t_hi + 4.0:.1f}, fade_s=0.10)\n"
                "    hw, hh = RPE_STAGE_HALF_WIDTH, RPE_STAGE_HALF_HEIGHT\n"
                "    for k in range(5):\n"
                f"        t_on = {t_hi} + k * 0.08\n"
                "        ln = canvas.add_classic_line(f'Domino_{k + 1}', father=0, z_order=-2)\n"
                "        sx = (-0.75 + 0.375 * k) * hw\n"
                "        ln.move_x(t_on, t_on + 0.75, sx, sx + 0.16 * hw, easing=EASE_OUT_CIRC)\n"
                "        ln.move_y(t_on, t_on + 0.75, -0.65 * hh, 0.50 * hh, easing=EASE_OUT_CIRC)\n"
                "        ln.rotate(t_on, t_on + 0.75, -30.0 + 15.0 * k, 15.0 + 15.0 * k, easing=EASE_OUT_CIRC)\n"
                "        ln.fade_pulse(t_on, hold_s=0.25, fade_out_s=0.40, peak_alpha=145.0)"
            ),
            "preview_ts": [t_hi + 0.2, t_hi + 0.6, t_hi + 1.1],
            "check_substr": "mute_existing_decor_in_range",
        },
        {
            "name": "peripheral_antiphonal_beams",
            "instruction": (
                f"Add a brief symmetric left-right peripheral extended beam pair around {t_mid + 2.0:.1f}s "
                "outside the central note zone with call-and-response timing, then compile and verify."
            ),
            "target": anchor_target,
            "replacement": (
                "    _ = context\n"
                "    cyan = DEFAULT_EXTENDED_PALETTE[0]\n"
                "    amber = DEFAULT_EXTENDED_PALETTE[2]\n"
                "    for idx, side in enumerate((-1.0, 1.0)):\n"
                f"        t_on = {t_mid + 2.0:.1f} + idx * 0.45\n"
                "        beam = canvas.add_extended_line(f'PeriphBeam_{idx}', father=-1, z_order=-5)\n"
                "        beam.pose(t_on, t_on + 0.65, x=side * 0.86 * RPE_STAGE_HALF_WIDTH, y=(-200.0, 200.0), rot=side * 90.0)\n"
                "        beam.scale_x(t_on, t_on + 0.65, scale_x_for_px(130.0), scale_x_for_px(220.0), easing=EASE_OUT_CIRC)\n"
                "        beam.scale_y(t_on, t_on + 0.65, 2.0, 1.4, easing=EASE_IN_OUT_SINE)\n"
                "        beam.color(t_on, t_on + 0.65, cyan, amber)\n"
                "        beam.fade_pulse(t_on, hold_s=0.22, fade_out_s=0.35, peak_alpha=145.0)"
            ),
            "preview_ts": [t_mid + 2.2, t_mid + 2.65, t_mid + 3.0],
            "check_substr": "add_extended_line",
        },
        {
            "name": "rag_and_camera_punch",
            "instruction": (
                f"Insert a subtle vertical camera punch at {t_hi}s and a pair of breathing outer classic "
                "perspective framing pillars from 6.0s to 14.0s, then verify."
            ),
            "target": anchor_target,
            "replacement": (
                "    _ = context\n"
                "    for side in (-1.0, 1.0):\n"
                "        pillar = canvas.add_classic_line(f'Frame_{int(side)}', father=-1, z_order=-3)\n"
                "        x0 = side * 0.86 * RPE_STAGE_HALF_WIDTH\n"
                "        pillar.pose(6.0, 14.0, x=(x0, side * 0.80 * RPE_STAGE_HALF_WIDTH), y=0.0, rot=side * 90.0, easing=EASE_IN_OUT_SINE)\n"
                "        pillar.fade_pulse(6.0, hold_s=7.2, fade_out_s=0.60, peak_alpha=125.0)\n"
                f"    canvas.add_camera_offset({t_hi}, {t_hi + 0.5:.1f}, dy=(0.0, 24.0), drot=(0.0, 3.5), easing=EASE_OUT_CIRC)\n"
                f"    canvas.add_camera_offset({t_hi + 0.5:.1f}, {t_hi + 1.5:.1f}, dy=(24.0, 0.0), drot=(3.5, 0.0), easing=EASE_IN_OUT_SINE)"
            ),
            "preview_ts": [8.0, t_hi + 0.3, t_hi + 1.0],
            "check_substr": "add_camera_offset",
        },
    ]


def _synthesize_clean_route_b_chart(
    song: SongAsset,
    rag_index: HumanMotifRagIndex,
    out_chart_path: Path,
) -> float:
    """Compile a clean 4-core-line Route B v3 RPEJSON chart on CPU (~0.3s) for FSM editing."""
    mert_feats, _meta = load_feature_cache_checked(song.features_path)
    structure = analyze_audio_structure(mert_feats)
    dur_s = float(structure.duration_s)
    t_steps = int(structure.n_steps)
    bpm_points = [BpmPoint(time_beats=0.0, bpm=140.0)]

    vis = np.zeros((t_steps, 3), dtype=np.float32)
    vis[:, 0] = 1.0
    pred = RouteBPrediction(
        duration_s=dur_s,
        n_steps=t_steps,
        cam_pose=np.zeros((t_steps, 4), dtype=np.float32),
        work_pose=np.zeros((t_steps, 3, 3), dtype=np.float32),
        work_vis_prob=vis,
        work_active_prob=vis.copy(),
        g8_trigger_prob=np.zeros((t_steps,), dtype=np.float32),
        g8_params=np.zeros((t_steps, 4), dtype=np.float32),
    )
    audio_vec = np.asarray(mert_feats, dtype=np.float32).mean(axis=0)
    rag_matches = list(rag_index.retrieve(audio_vec, top_k=6))
    plan = direct_choreography_plan(
        structure,
        difficulty=song.difficulty,
        rag_matches=rag_matches,
        enable_extended=True,
    )
    rig = compile_working_rig(
        pred,
        plan.control_sheet,
        structure,
        bpm_points,
        meta=None,
        difficulty=song.difficulty,
    )
    # Place clean, well-spaced Tap notes on WorkLine_1 (line_id=1)
    n_notes = max(40, min(180, int((dur_s - 4.0) / 0.55)))
    notes = [
        PhigrosNote(
            line_id=1,
            t=round(2.0 + k * 0.55, 3),
            position_x=float(-360.0 + ((k * 137) % 720)),
            side=Side.FRONT,
            type=NoteType.TAP,
            speed=1.0,
        )
        for k in range(n_notes)
        if (2.0 + k * 0.55) < dur_s - 2.0
    ]
    stage1_chart = rig.model_copy(update={"notes": notes})
    final_chart, report, _stats = compile_final_chart(
        stage1_chart,
        pred,
        plan.control_sheet,
        structure,
        bpm_points,
        director_plan=plan,
        rag_index=rag_index,
    )
    dump_rpejson(final_chart, out_chart_path, report=report)
    return dur_s


def build_fsm_agent_trajectories_and_rlvr_tasks(  # noqa: PLR0912, PLR0915
    songs: list[SongAsset],
    workspace_cache_dir: Path,
    rag_dir: Path = Path("outputs/liner_rag_v3"),
    *,
    n_sft_songs: int = 8,
    n_rlvr_songs: int = 4,
) -> tuple[list[SFTExample], list[FSMRLVRTask]]:
    """Build AUTHENTIC executed ChoreographyFSMAgent trajectories + live GiGPO RLVR tasks."""
    skill_prompt = FSM_COMPACT_SKILL_PROMPT
    rag_index = HumanMotifRagIndex.load(rag_dir)
    sft_examples: list[SFTExample] = []
    rlvr_tasks: list[FSMRLVRTask] = []
    workspace_cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Executed authentic multi-turn SFT trajectories on non-test charts
    for s_idx, song in enumerate(songs[:n_sft_songs]):
        with tempfile.TemporaryDirectory(prefix=f"bm_fsm_sft_{song.chart_id}_") as tmp:
            base_ws_dir = Path(tmp) / "base_ws"
            clean_chart_p = Path(tmp) / "route_b_base.json"
            try:
                dur_s = _synthesize_clean_route_b_chart(song, rag_index, clean_chart_p)
                ChoreoWorkspace.init_from_chart(
                    base_ws_dir,
                    chart_path=clean_chart_p,
                    audio_path=None,
                    feature_path=song.features_path,
                    rag_dir=rag_dir,
                )
            except Exception:
                continue

            recipes = _choreo_edit_recipes(dur_s)
            for r_idx, recipe in enumerate(recipes):
                # --- A. Clean 4-turn or 5-turn (with vision render_preview) episode ---
                run_dir = Path(tmp) / f"clean_{r_idx}"
                shutil.copytree(base_ws_dir, run_dir)
                ws = ChoreoWorkspace(run_dir)
                reg = ChoreoToolRegistry(ws)
                tools_schema = reg.openai_tools()
                msgs: list[dict[str, Any]] = [
                    {"role": "system", "content": skill_prompt},
                    {
                        "role": "user",
                        "content": _build_initial_user_message(
                            recipe["instruction"], ws.overview(), enable_extended=True
                        ),
                    },
                ]

                # Turn 1: read_file("choreography.py") — NEVER truncate before `build_choreography`!
                args1 = {"path": "choreography.py", "start_line": 28, "end_line": 80}
                res1 = reg.execute("read_file", args1)
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "read_file", "arguments": args1}}],
                    }
                )
                msgs.append({"role": "tool", "content": res1.to_json_text()})

                # Turn 2: edit_file
                args2 = {
                    "path": "choreography.py",
                    "target": recipe["target"],
                    "replacement": recipe["replacement"],
                }
                res2 = reg.execute("edit_file", args2)
                if not res2.ok:
                    continue
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "edit_file", "arguments": args2}}],
                    }
                )
                msgs.append({"role": "tool", "content": res2.to_json_text()})

                # Turn 3: compile_and_check
                args3 = {"enable_extended": True}
                res3 = reg.execute("compile_and_check", args3)
                if not (
                    res3.ok and res3.output.get("legal") and res3.output.get("notes_preserved")
                ):
                    continue
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "compile_and_check", "arguments": args3}}
                        ],
                    }
                )
                msgs.append({"role": "tool", "content": res3.to_json_text()[:1400]})

                # Include real vision render_preview turn on 1 of every 2 songs to keep PNG critique sharp!
                include_vis = (s_idx % 2 == 0) and (r_idx == 0)
                if include_vis:
                    args_v = {"timestamps": recipe["preview_ts"][:2], "show_notes": True}
                    res_v = reg.execute("render_preview", args_v)
                    if res_v.ok and res_v.image_paths and res_v.image_paths[0].is_file():
                        # Downscale preview PNG cleanly for 8 GB VRAM efficiency (width <= 384)
                        im = Image.open(res_v.image_paths[0]).convert("RGB")
                        im.thumbnail((384, 216))
                        msgs.append(
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"function": {"name": "render_preview", "arguments": args_v}}
                                ],
                            }
                        )
                        msgs.append(
                            {
                                "role": "tool",
                                "content": [
                                    {"type": "text", "text": res_v.to_json_text()[:600]},
                                    {"type": "image", "image": im},
                                ],
                            }
                        )

                # Final turn: finish
                args_fin = {
                    "summary": (
                        f"Implemented {recipe['name']} in choreography.py, verified legal RPE v140 "
                        "compilation with zero note loss and clean stage readability."
                    )
                }
                res_fin = reg.execute("finish", args_fin)
                if not res_fin.ok:
                    continue
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "finish", "arguments": args_fin}}],
                    }
                )
                msgs.append({"role": "tool", "content": res_fin.to_json_text()})
                msgs.append({"role": "assistant", "content": args_fin["summary"]})

                sft_examples.append(
                    SFTExample(
                        tag=f"fsm_clean_{recipe['name']}" + ("_vis" if include_vis else ""),
                        tools=tools_schema,
                        messages=msgs,
                    )
                )

            # --- B. Authentic Self-Debugging / Traceback-Repair Episodes (3 per song!) ---
            bug_scenarios = [
                (
                    "dedent_canvas_nameerror",
                    "Fix the broken `choreography.py` so `compile_and_check` passes cleanly, then finish.",
                    (
                        "    _ = context\n"
                        "    pivot = canvas.add_pivot_rig('DebugHub', father=0)\n"
                        "canvas.add_classic_line('BrokenSpoke', father=pivot, z_order=-2)\n"
                    ),
                    "    pivot = canvas.add_pivot_rig('DebugHub', father=0)\ncanvas.add_classic_line('BrokenSpoke', father=pivot, z_order=-2)",
                    "    pivot = canvas.add_pivot_rig('DebugHub', father=0)\n    canvas.add_classic_line('BrokenSpoke', father=pivot, z_order=-2)",
                ),
                (
                    "classic_color_violation",
                    "The script fails compilation because a classic line calls `.color()`. Fix it so extended color works cleanly on an extended line, verify, and finish.",
                    (
                        "    _ = context\n"
                        "    beam = canvas.add_classic_line('SideBeam', father=-1, z_order=-5)\n"
                        "    beam.pose(12.0, 12.6, x=0.86 * RPE_STAGE_HALF_WIDTH, y=0.0, rot=90.0)\n"
                        "    beam.color(12.0, 12.6, DEFAULT_EXTENDED_PALETTE[0], DEFAULT_EXTENDED_PALETTE[1])\n"
                        "    beam.fade_pulse(12.0, hold_s=0.2, fade_out_s=0.3, peak_alpha=140.0)\n"
                    ),
                    "    beam = canvas.add_classic_line('SideBeam', father=-1, z_order=-5)",
                    "    beam = canvas.add_extended_line('SideBeam', father=-1, z_order=-5)",
                ),
                (
                    "syntax_unclosed_paren",
                    "Fix the SyntaxError in `choreography.py`, verify via `compile_and_check`, and call `finish`.",
                    (
                        "    _ = context\n"
                        "    ln = canvas.add_classic_line('PillarFix', father=-1, z_order=-3\n"
                        "    ln.pose(8.0, 14.0, x=560.0, y=0.0, rot=90.0)\n"
                        "    ln.fade_pulse(8.0, hold_s=5.0, fade_out_s=0.5, peak_alpha=120.0)\n"
                    ),
                    "    ln = canvas.add_classic_line('PillarFix', father=-1, z_order=-3",
                    "    ln = canvas.add_classic_line('PillarFix', father=-1, z_order=-3)",
                ),
            ]
            for b_name, b_instr, broken_body, fix_target, fix_repl in bug_scenarios:
                bug_dir = Path(tmp) / f"bug_{b_name}"
                shutil.copytree(base_ws_dir, bug_dir)
                choreo_p = bug_dir / "choreography.py"
                orig_txt = choreo_p.read_text(encoding="utf-8")
                anchor = (
                    "    _ = context\n"
                    "    # Existing decor from base_chart.json is preserved by default.\n"
                    "    # Add custom choreography or surgical range replacements below."
                )
                if anchor not in orig_txt:
                    continue
                choreo_p.write_text(
                    orig_txt.replace(anchor, broken_body.rstrip("\n"), 1), encoding="utf-8"
                )

                ws = ChoreoWorkspace(bug_dir)
                reg = ChoreoToolRegistry(ws)
                tools_schema = reg.openai_tools()
                msgs = [
                    {"role": "system", "content": skill_prompt},
                    {
                        "role": "user",
                        "content": _build_initial_user_message(
                            b_instr, ws.overview(), enable_extended=True
                        ),
                    },
                ]
                # Turn 1: compile_and_check to inspect exact traceback
                r1 = reg.execute("compile_and_check", {"enable_extended": True})
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "compile_and_check",
                                    "arguments": {"enable_extended": True},
                                }
                            }
                        ],
                    }
                )
                msgs.append({"role": "tool", "content": r1.to_json_text()[:1400]})

                # Turn 2: read_file around the broken body (FULL untruncated content!)
                r2 = reg.execute(
                    "read_file", {"path": "choreography.py", "start_line": 28, "end_line": 80}
                )
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "read_file",
                                    "arguments": {
                                        "path": "choreography.py",
                                        "start_line": 28,
                                        "end_line": 80,
                                    },
                                }
                            }
                        ],
                    }
                )
                msgs.append({"role": "tool", "content": r2.to_json_text()})

                # Turn 3: surgical exact-match edit_file fix (clean verbatim line, NO line numbers or carets!)
                r3 = reg.execute(
                    "edit_file",
                    {"path": "choreography.py", "target": fix_target, "replacement": fix_repl},
                )
                if not r3.ok:
                    continue
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "edit_file",
                                    "arguments": {
                                        "path": "choreography.py",
                                        "target": fix_target,
                                        "replacement": fix_repl,
                                    },
                                }
                            }
                        ],
                    }
                )
                msgs.append({"role": "tool", "content": r3.to_json_text()})

                # Turn 4: compile_and_check -> PASS!
                r4 = reg.execute("compile_and_check", {"enable_extended": True})
                if not (r4.ok and r4.output.get("legal") and r4.output.get("notes_preserved")):
                    continue
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "compile_and_check",
                                    "arguments": {"enable_extended": True},
                                }
                            }
                        ],
                    }
                )
                msgs.append({"role": "tool", "content": r4.to_json_text()[:1400]})

                # Turn 5: finish
                fin_args = {
                    "summary": f"Diagnosed and fixed `{b_name}` in choreography.py; verified legal compilation."
                }
                r5 = reg.execute("finish", fin_args)
                if not r5.ok:
                    continue
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "finish", "arguments": fin_args}}],
                    }
                )
                msgs.append({"role": "tool", "content": r5.to_json_text()})
                msgs.append({"role": "assistant", "content": fin_args["summary"]})

                sft_examples.append(
                    SFTExample(tag=f"fsm_debug_{b_name}", tools=tools_schema, messages=msgs)
                )

    # 2. Live persistent template workspaces for Stage-2 multi-turn GiGPO RLVR (disjoint songs!)
    for idx, song in enumerate(songs[n_sft_songs : n_sft_songs + n_rlvr_songs]):
        tpl_clean = workspace_cache_dir / f"rlvr_clean_{song.chart_id}"
        if tpl_clean.exists():
            shutil.rmtree(tpl_clean)
        clean_chart_p = workspace_cache_dir / f"route_b_base_{song.chart_id}.json"
        try:
            dur_s = _synthesize_clean_route_b_chart(song, rag_index, clean_chart_p)
            ChoreoWorkspace.init_from_chart(
                tpl_clean,
                chart_path=clean_chart_p,
                audio_path=None,
                feature_path=song.features_path,
                rag_dir=rag_dir,
            )
        except Exception:
            continue

        recipes = _choreo_edit_recipes(dur_s)
        rec = recipes[idx % len(recipes)]
        substr = rec["check_substr"]

        def _make_substr_check(sub: str) -> Any:  # noqa: ANN401
            return lambda d: sub in (d / "choreography.py").read_text(encoding="utf-8")

        rlvr_tasks.append(
            FSMRLVRTask(
                task_id=f"fsm_rlvr_edit_{song.chart_id}_{rec['name']}",
                template_workspace_dir=tpl_clean,
                instruction=rec["instruction"],
                system_prompt=skill_prompt,
                task_check_fn=_make_substr_check(substr),
            )
        )

        # Also create one injected-bug repair workspace per song!
        tpl_bug = workspace_cache_dir / f"rlvr_bug_{song.chart_id}"
        if tpl_bug.exists():
            shutil.rmtree(tpl_bug)
        shutil.copytree(tpl_clean, tpl_bug)
        cpath = tpl_bug / "choreography.py"
        txt = cpath.read_text(encoding="utf-8")
        anchor = (
            "    _ = context\n"
            "    # Existing decor from base_chart.json is preserved by default.\n"
            "    # Add custom choreography or surgical range replacements below."
        )
        if idx % 2 == 0:
            broken = (
                "    _ = context\n"
                "    hub = canvas.add_pivot_rig('FixHub', father=0)\n"
                "canvas.add_classic_line('FixSpoke', father=hub, z_order=-2)"
            )
            cpath.write_text(txt.replace(anchor, broken, 1), encoding="utf-8")
            rlvr_tasks.append(
                FSMRLVRTask(
                    task_id=f"fsm_rlvr_bug_dedent_{song.chart_id}",
                    template_workspace_dir=tpl_bug,
                    instruction="Fix the indentation/NameError bug in `choreography.py` so `compile_and_check` passes cleanly, then call `finish`.",
                    system_prompt=skill_prompt,
                    task_check_fn=lambda d: (
                        "    canvas.add_classic_line('FixSpoke'"
                        in (d / "choreography.py").read_text(encoding="utf-8")
                    ),
                )
            )
        else:
            broken = (
                "    _ = context\n"
                "    beam = canvas.add_classic_line('SideAccent', father=-1, z_order=-5)\n"
                "    beam.pose(10.0, 10.6, x=0.86 * RPE_STAGE_HALF_WIDTH, y=0.0, rot=90.0)\n"
                "    beam.color(10.0, 10.6, DEFAULT_EXTENDED_PALETTE[0], DEFAULT_EXTENDED_PALETTE[1])\n"
                "    beam.fade_pulse(10.0, hold_s=0.2, fade_out_s=0.3, peak_alpha=140.0)"
            )
            cpath.write_text(txt.replace(anchor, broken, 1), encoding="utf-8")
            rlvr_tasks.append(
                FSMRLVRTask(
                    task_id=f"fsm_rlvr_bug_color_{song.chart_id}",
                    template_workspace_dir=tpl_bug,
                    instruction="Fix the classic-line `.color()` compilation error in `choreography.py` by switching `SideAccent` to an extended line, verify via `compile_and_check`, and `finish`.",
                    system_prompt=skill_prompt,
                    task_check_fn=lambda d: (
                        "add_extended_line('SideAccent'"
                        in (d / "choreography.py").read_text(encoding="utf-8")
                    ),
                )
            )

    return sft_examples, rlvr_tasks


def build_multimodal_replay_examples(*, n_images: int = 16, seed: int = 42) -> list[SFTExample]:
    """Build synthetic non-test OCR/geometry vision anchors to prevent VQA/OCR forgetting."""
    rng = random.Random(seed)
    examples: list[SFTExample] = []
    # Distinct 2-digit numbers strictly excluding 42 (used in held-out vision check)
    nums = [n for n in range(11, 99) if n != 42]
    rng.shuffle(nums)
    for val in nums[: n_images // 2]:
        img = Image.new("RGB", (224, 140), color=(245, 245, 245))
        draw = ImageDraw.Draw(img)
        draw.text((82, 55), str(val), fill=(15, 15, 15))
        examples.append(
            SFTExample(
                tag="replay_ocr",
                messages=[
                    {"role": "system", "content": "Respond with text."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {
                                "type": "text",
                                "text": "What number is shown in the image? Reply with the number only.",
                            },
                        ],
                    },
                    {"role": "assistant", "content": str(val)},
                ],
            )
        )

    colors = [("red", (220, 40, 40)), ("blue", (40, 90, 220)), ("green", (40, 175, 70))]
    for idx in range(n_images - len(examples)):
        cname, rgb = colors[idx % len(colors)]
        shape = "circle" if idx % 2 == 0 else "rectangle"
        img = Image.new("RGB", (224, 160), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        if shape == "circle":
            draw.ellipse([72, 40, 152, 120], fill=rgb)
        else:
            draw.rectangle([62, 45, 162, 115], fill=rgb)
        examples.append(
            SFTExample(
                tag="replay_shape",
                messages=[
                    {"role": "system", "content": "Respond with text."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {
                                "type": "text",
                                "text": "Describe the shape and color in one short phrase.",
                            },
                        ],
                    },
                    {"role": "assistant", "content": f"A {cname} {shape} in the center."},
                ],
            )
        )
    return examples


__all__ = [
    "HELD_OUT_CHART_IDS",
    "HELD_OUT_NAME_SUBSTRINGS",
    "SongAsset",
    "build_audio_director_dataset",
    "build_fsm_agent_trajectories_and_rlvr_tasks",
    "build_modelscope_python_and_patch_datasets",
    "build_multimodal_replay_examples",
    "discover_nontest_songs",
    "extract_highlight_wav_16k",
]
