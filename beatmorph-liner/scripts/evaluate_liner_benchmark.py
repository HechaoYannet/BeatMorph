"""5 维量化制线评测基准脚本：全曲《赴大荒》对比 + 12 首留出测试谱 6 臂消融。"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from beatmorph_liner.audio_tokens import extract_beat_audio_tokens
from beatmorph_liner.dsl import (
    ChoreographyProgram,
    CyclicGroupMacro,
    ScalarSegment,
    WorkingLineSpec,
)
from beatmorph_liner.eval import (
    LinerEvalMetrics,
    evaluate_liner_chart,
    resolve_active_duration_s,
    summarize_benchmark,
)
from beatmorph_liner.hfsm import generate_hfsm_program
from beatmorph_liner.inference import (
    DEFAULT_3K_CHECKPOINT,
    LinerGenerationResult,
    LinerInferenceConfig,
    export_zero_prior_artifacts,
    generate_zero_prior_chart,
    load_stage1_checkpoint,
)
from beatmorph_liner.llm import AudioChoreographyLM, ChoreographyTokenizer, LinerLMConfig
from numpy.typing import NDArray

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    BpmPoint,
    ChartFormat,
    ChartSource,
    EventKeyframe,
    EventLayer,
    JudgeLine,
    PhigrosChart,
)
from beatmorph.data.parsers.rpejson import parse_rpejson
from beatmorph.decoder import note_is_scorable
from beatmorph.field.grid import seconds_to_tau
from beatmorph.infra.feature_cache import load_feature_cache_checked
from beatmorph.io.formats.rpejson.writer import beat_from_tau

if TYPE_CHECKING:
    from beatmorph.generation.model import MaskedFieldModel
    from beatmorph.infra.config.schema import TrainConfig

DEFAULT_E2E_DIR = Path(r"D:\otherProject\BeatMorph\tests\e2e-val")
DEFAULT_FUDAHUANG_HUMAN = Path(
    r"D:\otherProject\BeatMorph\data\processed\charts\15831\38153333.json"
)
DEFAULT_PAIRS_MANIFEST = Path(r"D:\otherProject\BeatMorph\data\processed\pairs_5800_v2.json")
DEFAULT_CHART_DIR = Path(r"D:\otherProject\BeatMorph\data\processed\charts")
DEFAULT_FEATURE_DIR = Path(r"D:\otherProject\BeatMorph\data\processed\features")
DEFAULT_LM_CKPT = Path("outputs/liner_sft_pilot/best_lm.pt")
DEFAULT_OUT_DIR = Path("outputs/liner_benchmark_12songs")
DEFAULT_FUDAHUANG_V03_DIR = Path("outputs/liner_3k_fudahuang_v03")
TOP12_RANKED_CIDS: tuple[int, ...] = (
    24101,
    11404,
    17479,
    54065,
    29071,
    11627,
    19365,
    30220,
    9668,
    55160,
    54729,
    30333,
)


def _load_pilot_lm(
    ckpt_path: Path, device: str
) -> tuple[AudioChoreographyLM, ChoreographyTokenizer]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m_cfg = LinerLMConfig(**dict(payload["model_config"]))
    model = AudioChoreographyLM(m_cfg)
    model.load_state_dict(dict(payload["model_state_dict"]), strict=True)
    model = model.to(torch.device(device)).eval()
    return model, ChoreographyTokenizer()


def _make_static_program(total_beats: float, *, speed: float = 10.0) -> ChoreographyProgram:
    tb = max(1.0, float(total_beats))
    return ChoreographyProgram(
        total_beats=tb,
        working_lines=(
            WorkingLineSpec(
                slot_id=0,
                name="StaticLine0",
                x_norm=(ScalarSegment(start_beat=0.0, end_beat=tb, start_val=0.0, end_val=0.0),),
                y_norm=(
                    ScalarSegment(start_beat=0.0, end_beat=tb, start_val=-0.58, end_val=-0.58),
                ),
                rotate_deg=(
                    ScalarSegment(start_beat=0.0, end_beat=tb, start_val=0.0, end_val=0.0),
                ),
                opacity=(ScalarSegment(start_beat=0.0, end_beat=tb, start_val=1.0, end_val=1.0),),
                speed=(ScalarSegment(start_beat=0.0, end_beat=tb, start_val=speed, end_val=speed),),
            ),
        ),
    )


def _make_random_working_program(total_beats: float, *, seed: int = 0) -> ChoreographyProgram:
    tb = max(4.0, float(total_beats))
    rng = random.Random(seed)
    step = 8.0
    boundaries: list[float] = [0.0]
    while boundaries[-1] + step < tb:
        boundaries.append(boundaries[-1] + step)
    boundaries.append(tb)

    lines: list[WorkingLineSpec] = []
    for slot in range(3):
        xs: list[ScalarSegment] = []
        ys: list[ScalarSegment] = []
        rots: list[ScalarSegment] = []
        spds: list[ScalarSegment] = []
        ops: list[ScalarSegment] = []
        cur_x = rng.uniform(-0.35, 0.35)
        cur_y = rng.uniform(-0.6, 0.6)
        cur_r = rng.uniform(-55.0, 55.0)
        cur_s = rng.uniform(2.0, 21.0)
        for idx in range(len(boundaries) - 1):
            st, et = boundaries[idx], boundaries[idx + 1]
            nx = rng.uniform(-0.45, 0.45)
            ny = rng.uniform(-0.65, 0.65)
            nr = rng.uniform(-75.0, 75.0)
            ns = rng.uniform(1.5, 22.0)
            xs.append(ScalarSegment(start_beat=st, end_beat=et, start_val=cur_x, end_val=nx))
            ys.append(ScalarSegment(start_beat=st, end_beat=et, start_val=cur_y, end_val=ny))
            rots.append(ScalarSegment(start_beat=st, end_beat=et, start_val=cur_r, end_val=nr))
            spds.append(ScalarSegment(start_beat=st, end_beat=et, start_val=cur_s, end_val=ns))
            ops.append(ScalarSegment(start_beat=st, end_beat=et, start_val=0.95, end_val=0.95))
            cur_x, cur_y, cur_r, cur_s = nx, ny, nr, ns
        lines.append(
            WorkingLineSpec(
                slot_id=slot,
                name=f"RandLine{slot}",
                x_norm=tuple(xs),
                y_norm=tuple(ys),
                rotate_deg=tuple(rots),
                opacity=tuple(ops),
                speed=tuple(spds),
            ),
        )
    return ChoreographyProgram(total_beats=tb, working_lines=tuple(lines))


def _attach_random_unstructured_decor(
    chart: PhigrosChart,
    *,
    total_beats: float,
    seed: int = 0,
) -> PhigrosChart:
    rng = random.Random(seed + 97)
    base_id = len(chart.lines)
    extra: list[JudgeLine] = []
    b0 = beat_from_tau(0.0)
    b1 = beat_from_tau(max(2.0, float(total_beats)))
    for i in range(6):
        extra.append(
            JudgeLine(
                line_id=base_id + i,
                name=f"RandDecor{i}",
                is_cover=0,
                event_layers=[
                    EventLayer(
                        layer_index=0,
                        move_x=[
                            EventKeyframe(
                                start_time=b0,
                                end_time=b1,
                                start=rng.uniform(-0.6, 0.6) * RPE_STAGE_HALF_WIDTH,
                                end=rng.uniform(-0.6, 0.6) * RPE_STAGE_HALF_WIDTH,
                            ),
                        ],
                        move_y=[
                            EventKeyframe(
                                start_time=b0,
                                end_time=b1,
                                start=rng.uniform(-0.6, 0.6) * RPE_STAGE_HALF_HEIGHT,
                                end=rng.uniform(-0.6, 0.6) * RPE_STAGE_HALF_HEIGHT,
                            ),
                        ],
                        rotate=[
                            EventKeyframe(
                                start_time=b0,
                                end_time=b1,
                                start=rng.uniform(-160.0, 160.0),
                                end=rng.uniform(-160.0, 160.0),
                            ),
                        ],
                        alpha=[
                            EventKeyframe(start_time=b0, end_time=b1, start=165.0, end=120.0),
                        ],
                    ),
                ],
            ),
        )
    return chart.model_copy(update={"lines": [*chart.lines, *extra]})


def _make_v01_program(
    total_beats: float,
    bpm_points: list[BpmPoint],
    mert: NDArray[np.floating[Any]],
    *,
    difficulty: float,
    seed: int,
) -> ChoreographyProgram:
    prog = generate_hfsm_program(
        total_beats,
        bpm_points,
        difficulty=difficulty,
        mert_features=mert,
        seed=seed,
    )
    slow_lines = tuple(
        w.model_copy(
            update={
                "speed": tuple(
                    s.model_copy(update={"start_val": 1.0, "end_val": 1.0}) for s in w.speed
                ),
            },
        )
        for w in prog.working_lines
    )
    return prog.model_copy(update={"working_lines": slow_lines})


def _make_neural_lm_program(
    lm: AudioChoreographyLM,
    tok: ChoreographyTokenizer,
    *,
    mert: NDArray[np.floating[Any]],
    bpm_points: list[BpmPoint],
    total_beats: float,
    difficulty: float,
    offset_s: float = 0.0,
) -> ChoreographyProgram:
    beat_tok = extract_beat_audio_tokens(
        mert,
        bpm_points,
        total_beats,
        subdivisions=2,
        offset_s=offset_s,
    )
    dev = next(lm.parameters()).device
    max_a = lm.cfg.max_audio_len
    mert_t = torch.from_numpy(beat_tok.pooled_mert[:max_a].astype(np.float32)).unsqueeze(0).to(dev)
    kin_t = torch.from_numpy(beat_tok.kinematics[:max_a].astype(np.float32)).unsqueeze(0).to(dev)
    mask_t = torch.ones(mert_t.shape[:2], dtype=torch.bool, device=dev)

    lm_prog, _ = lm.generate_program(
        mert_t,
        kin_t,
        mask_t,
        tokenizer=tok,
        difficulty=difficulty,
        total_beats=total_beats,
        max_new_tokens=384,
        temperature=0.85,
        top_k=24,
    )
    hfsm_ref = generate_hfsm_program(
        total_beats,
        bpm_points,
        difficulty=difficulty,
        mert_features=mert,
        seed=0,
    )
    # 保证生成的工作线流速在安全可玩范围，并保留曲式匹配的多层群对称视觉表演线
    fixed_work: list[WorkingLineSpec] = []
    for idx, w in enumerate(lm_prog.working_lines):
        fixed_spd = tuple(
            s.model_copy(
                update={
                    "start_val": max(7.0, min(14.0, s.start_val if s.start_val > 1.5 else 10.0)),
                    "end_val": max(7.0, min(14.0, s.end_val if s.end_val > 1.5 else 10.0)),
                },
            )
            for s in w.speed
        )
        fixed_work.append(w.model_copy(update={"slot_id": idx, "speed": fixed_spd}))

    return ChoreographyProgram(
        total_beats=hfsm_ref.total_beats,
        sections=lm_prog.sections if lm_prog.sections else hfsm_ref.sections,
        working_lines=tuple(fixed_work),
        group_macros=hfsm_ref.group_macros,
    )


def _clip_human_chart(
    chart: PhigrosChart,
    max_duration_s: float,
    *,
    active_dur_s: float | None = None,
) -> tuple[PhigrosChart, int]:
    base_dur = resolve_active_duration_s(chart) if active_dur_s is None else float(active_dur_s)
    dur = min(base_dur, float(max_duration_s))
    clipped_notes = [n for n in chart.notes if 0.0 <= float(n.t) <= dur]
    clipped = chart.model_copy(
        update={
            "notes": clipped_notes,
            "meta": chart.meta.model_copy(update={"chart_time_s": dur}),
        },
    )
    scorable_lids = {int(n.line_id) for n in clipped_notes if note_is_scorable(clipped, n)}
    return clipped, max(1, len(scorable_lids))


def evaluate_ranked_human_masterpieces(
    manifest_path: Path,
    chart_dir: Path,
    feature_dir: Path,
    *,
    chart_ids: tuple[int, ...] = TOP12_RANKED_CIDS,
) -> dict[str, Any]:
    """在 Phira 精选高赞上架真谱（Top-12 Ranked）上执行 LinerEval v2 人类校准检验。"""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_cid: dict[int, dict[str, Any]] = {}
    for split in ("train", "val", "test"):
        for row in raw.get(split, []):
            cid = row.get("chart_id")
            if cid is not None:
                by_cid[int(cid)] = dict(row)

    per_chart: list[dict[str, Any]] = []
    metrics_list: list[LinerEvalMetrics] = []
    for cid in chart_ids:
        row = by_cid.get(cid)
        if row is None:
            continue
        cpath = chart_dir / str(row["chart_path"])
        fkey = str(row.get("feature_key") or "")
        fpath = feature_dir / f"{fkey}.npz"
        fmeta_p = feature_dir / f"{fkey}.meta.json"
        if not (cpath.is_file() and fpath.is_file() and fmeta_p.is_file()):
            continue
        chart = parse_rpejson(
            cpath.read_bytes(),
            ChartSource(chart_id=cid, format=ChartFormat.RPE, chart_file=cpath.name),
            strict=False,
        )
        emb, _ = load_feature_cache_checked(fpath, fmeta_p)
        diff = float(row.get("difficulty_eff") or row.get("difficulty") or 15.0)
        m = evaluate_liner_chart(
            chart,
            difficulty=diff,
            mert_features=emb,
            reference_chart=chart,
            offset_s=None,
        )
        metrics_list.append(m)
        per_chart.append(
            {
                "chart_id": cid,
                "name": str(row.get("name") or cid),
                "difficulty": diff,
                "metrics": m.to_dict(),
            },
        )
    summary = summarize_benchmark({"Ranked-Human-Top12": metrics_list}).get(
        "Ranked-Human-Top12", {}
    )
    return {"summary": summary, "per_chart": per_chart}


def _sample_stratified_test_songs(
    manifest_path: Path,
    chart_dir: Path,
    feature_dir: Path,
    *,
    per_band: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    bands: dict[str, list[dict[str, Any]]] = {"easy": [], "mid": [], "hard": []}
    for row in raw["test"]:
        if row.get("format") != "rpe":
            continue
        cpath = chart_dir / str(row["chart_path"])
        fkey = str(row.get("feature_key") or "")
        if not (
            cpath.is_file()
            and (feature_dir / f"{fkey}.npz").is_file()
            and (feature_dir / f"{fkey}.meta.json").is_file()
        ):
            continue
        diff = float(row.get("difficulty_eff") or row.get("difficulty") or 14.0)
        if diff < 13.0:
            bands["easy"].append(dict(row))
        elif diff < 15.0:
            bands["mid"].append(dict(row))
        else:
            bands["hard"].append(dict(row))

    rng = random.Random(seed)
    picked: list[dict[str, Any]] = []
    for key in ("easy", "mid", "hard"):
        pool = bands[key]
        picked.extend(rng.sample(pool, min(per_band, len(pool))))
    return picked


def _run_fudahuang_full_experiment(
    stage1: MaskedFieldModel,
    stage1_cfg: TrainConfig,
    lm: AudioChoreographyLM,
    tok: ChoreographyTokenizer,
    *,
    device: str,
) -> dict[str, Any]:
    audio_path = DEFAULT_E2E_DIR / "audio" / "fudahuang.mp3"
    feat_path = DEFAULT_E2E_DIR / "feature" / "fudahuang.npz"
    feat_meta = DEFAULT_E2E_DIR / "feature" / "fudahaung.json"
    human_chart = parse_rpejson(
        DEFAULT_FUDAHUANG_HUMAN.read_bytes(),
        ChartSource(
            chart_id=15831, format=ChartFormat.RPE, chart_file=DEFAULT_FUDAHUANG_HUMAN.name
        ),
        strict=False,
    )
    emb, fmeta = load_feature_cache_checked(feat_path, feat_meta)
    dur_s = float(fmeta.duration_s)
    diff = 15.3

    # v0.3 HFSM (盲估 BPM, 导出一份可游玩 .pez)
    cfg_v03 = LinerInferenceConfig(
        difficulty=diff,
        bpm=None,
        steps=8,
        seed=0,
        device=device,
        name="赴大荒 (BeatMorph-Liner v0.3)",
        composer="Unknown",
        charter="BeatMorph-Liner v0.3",
    )
    res_v03 = generate_zero_prior_chart(
        stage1,
        stage1_cfg,
        feature_path=feat_path,
        feature_meta_path=feat_meta,
        audio_path=audio_path,
        infer_config=cfg_v03,
    )
    export_v03 = export_zero_prior_artifacts(
        res_v03,
        DEFAULT_FUDAHUANG_V03_DIR,
        audio_path=audio_path,
        pez_name="fudahuang_liner_v03.pez",
    )
    bpm_pts = [BpmPoint(time_beats=0.0, bpm=float(res_v03.tempo.bpm))]
    total_beats = float(seconds_to_tau(dur_s, bpm_pts))

    # Arm Static-Dead
    prog_static = _make_static_program(total_beats, speed=10.0)
    res_static = generate_zero_prior_chart(
        stage1,
        stage1_cfg,
        feature_path=feat_path,
        feature_meta_path=feat_meta,
        audio_path=audio_path,
        infer_config=LinerInferenceConfig(
            difficulty=diff,
            bpm=res_v03.tempo.bpm,
            offset_s=res_v03.tempo.offset_s,
            steps=8,
            seed=0,
            device=device,
            enable_vibration=False,
        ),
        program_override=prog_static,
    )

    # Arm Degenerate-P3 (死工作线 + 后置 Layer 1B 微振动 + 16 组粘贴 Cyclic8 表演宏)
    p3_macros = tuple(
        CyclicGroupMacro(
            order_m=8,
            mirror_chirality=True,
            start_beat=float(b),
            end_beat=float(min(total_beats, b + 24.0)),
            radius_norm_start=0.35,
            radius_norm_end=0.65,
            spin_deg_per_beat=12.0,
            opacity_peak=0.45,
        )
        for b in np.linspace(8.0, max(12.0, total_beats - 32.0), 16)
    )
    prog_p3 = prog_static.model_copy(update={"group_macros": p3_macros})
    res_p3 = generate_zero_prior_chart(
        stage1,
        stage1_cfg,
        feature_path=feat_path,
        feature_meta_path=feat_meta,
        audio_path=audio_path,
        infer_config=LinerInferenceConfig(
            difficulty=diff,
            bpm=res_v03.tempo.bpm,
            offset_s=res_v03.tempo.offset_s,
            steps=8,
            seed=0,
            device=device,
            enable_vibration=True,
        ),
        program_override=prog_p3,
    )

    # Arm Liner-v0.1 (复现 speed=1.0 且不池化槽位)
    prog_v01 = _make_v01_program(total_beats, bpm_pts, emb, difficulty=diff, seed=0)
    res_v01 = generate_zero_prior_chart(
        stage1,
        stage1_cfg,
        feature_path=feat_path,
        feature_meta_path=feat_meta,
        audio_path=audio_path,
        infer_config=LinerInferenceConfig(
            difficulty=diff,
            bpm=res_v03.tempo.bpm,
            offset_s=res_v03.tempo.offset_s,
            steps=8,
            seed=0,
            device=device,
            reuse_line_slots=False,
        ),
        program_override=prog_v01,
    )

    # Arm Liner-v0.3-Neural-LM
    prog_lm = _make_neural_lm_program(
        lm,
        tok,
        mert=emb,
        bpm_points=bpm_pts,
        total_beats=total_beats,
        difficulty=diff,
        offset_s=res_v03.tempo.offset_s,
    )
    res_lm = generate_zero_prior_chart(
        stage1,
        stage1_cfg,
        feature_path=feat_path,
        feature_meta_path=feat_meta,
        audio_path=audio_path,
        infer_config=LinerInferenceConfig(
            difficulty=diff,
            bpm=res_v03.tempo.bpm,
            offset_s=res_v03.tempo.offset_s,
            steps=8,
            seed=0,
            device=device,
            reuse_line_slots=True,
        ),
        program_override=prog_lm,
    )

    def _eval(res: LinerGenerationResult) -> dict[str, Any]:
        return evaluate_liner_chart(
            res.final_chart,
            difficulty=diff,
            working_line_count=len(res.program.working_lines),
            program=res.program,
            mert_features=emb,
            reference_chart=human_chart,
            offset_s=res.tempo.offset_s,
        ).to_dict()

    human_eval = evaluate_liner_chart(
        human_chart,
        difficulty=diff,
        mert_features=emb,
        reference_chart=human_chart,
        offset_s=None,
    ).to_dict()

    return {
        "tempo_v03": asdict(res_v03.tempo),
        "v03_pez_export": export_v03,
        "arms": {
            "Static-Dead": _eval(res_static),
            "Degenerate-P3": _eval(res_p3),
            "Liner-v0.1": _eval(res_v01),
            "Liner-v0.3-HFSM": _eval(res_v03),
            "Liner-v0.3-Neural-LM": _eval(res_lm),
            "Human-Oracle": human_eval,
        },
    }


def _evaluate_one_test_song(
    row: dict[str, Any],
    *,
    stage1: MaskedFieldModel,
    stage1_cfg: TrainConfig,
    lm: AudioChoreographyLM,
    tok: ChoreographyTokenizer,
    chart_dir: Path,
    feature_dir: Path,
    clip_s: float,
    device: str,
    arms_collect: dict[str, list[LinerEvalMetrics]],
) -> dict[str, Any]:
    cid = int(row["chart_id"])
    diff = float(row.get("difficulty_eff") or row.get("difficulty") or 14.0)
    cpath = chart_dir / str(row["chart_path"])
    fkey = str(row["feature_key"])
    fpath = feature_dir / f"{fkey}.npz"
    fmeta_p = feature_dir / f"{fkey}.meta.json"

    human_full = parse_rpejson(
        cpath.read_bytes(),
        ChartSource(chart_id=cid, format=ChartFormat.RPE, chart_file=cpath.name),
        strict=False,
    )
    emb_full, fmeta = load_feature_cache_checked(fpath, fmeta_p)
    human_active_s = resolve_active_duration_s(human_full, mert_features=emb_full)
    used_dur_s = min(float(clip_s), float(fmeta.duration_s), human_active_s)
    emb = emb_full[: max(1, round(used_dur_s * MERT_FRAME_RATE_HZ))]
    human_clip, n_human_work = _clip_human_chart(
        human_full,
        used_dur_s,
        active_dur_s=human_active_s,
    )

    res_v03 = generate_zero_prior_chart(
        stage1,
        stage1_cfg,
        feature_path=fpath,
        feature_meta_path=fmeta_p,
        infer_config=LinerInferenceConfig(
            difficulty=diff,
            bpm=None,
            steps=6,
            seed=0,
            device=device,
            max_duration_s=used_dur_s,
        ),
    )
    bpm_pts = [BpmPoint(time_beats=0.0, bpm=float(res_v03.tempo.bpm))]
    total_beats = float(seconds_to_tau(used_dur_s, bpm_pts))

    res_static = generate_zero_prior_chart(
        stage1,
        stage1_cfg,
        feature_path=fpath,
        feature_meta_path=fmeta_p,
        infer_config=LinerInferenceConfig(
            difficulty=diff,
            bpm=res_v03.tempo.bpm,
            offset_s=res_v03.tempo.offset_s,
            steps=6,
            seed=0,
            device=device,
            max_duration_s=used_dur_s,
            enable_vibration=False,
        ),
        program_override=_make_static_program(total_beats, speed=10.0),
    )

    prog_rand = _make_random_working_program(total_beats, seed=cid)
    res_rand = generate_zero_prior_chart(
        stage1,
        stage1_cfg,
        feature_path=fpath,
        feature_meta_path=fmeta_p,
        infer_config=LinerInferenceConfig(
            difficulty=diff,
            bpm=res_v03.tempo.bpm,
            offset_s=res_v03.tempo.offset_s,
            steps=6,
            seed=0,
            device=device,
            max_duration_s=used_dur_s,
            enable_vibration=False,
        ),
        program_override=prog_rand,
    )
    rand_chart = _attach_random_unstructured_decor(
        res_rand.final_chart,
        total_beats=total_beats,
        seed=cid,
    )

    prog_v01 = _make_v01_program(total_beats, bpm_pts, emb, difficulty=diff, seed=0)
    res_v01 = generate_zero_prior_chart(
        stage1,
        stage1_cfg,
        feature_path=fpath,
        feature_meta_path=fmeta_p,
        infer_config=LinerInferenceConfig(
            difficulty=diff,
            bpm=res_v03.tempo.bpm,
            offset_s=res_v03.tempo.offset_s,
            steps=6,
            seed=0,
            device=device,
            max_duration_s=used_dur_s,
            reuse_line_slots=False,
        ),
        program_override=prog_v01,
    )

    prog_lm = _make_neural_lm_program(
        lm,
        tok,
        mert=emb,
        bpm_points=bpm_pts,
        total_beats=total_beats,
        difficulty=diff,
        offset_s=res_v03.tempo.offset_s,
    )
    res_lm = generate_zero_prior_chart(
        stage1,
        stage1_cfg,
        feature_path=fpath,
        feature_meta_path=fmeta_p,
        infer_config=LinerInferenceConfig(
            difficulty=diff,
            bpm=res_v03.tempo.bpm,
            offset_s=res_v03.tempo.offset_s,
            steps=6,
            seed=0,
            device=device,
            max_duration_s=used_dur_s,
            reuse_line_slots=True,
        ),
        program_override=prog_lm,
    )

    arm_outputs: dict[str, tuple[PhigrosChart, int, ChoreographyProgram | None]] = {
        "Arm-0 Static-Dead": (
            res_static.final_chart,
            len(res_static.program.working_lines),
            res_static.program,
        ),
        "Arm-1 Unstructured-Random": (rand_chart, len(prog_rand.working_lines), prog_rand),
        "Arm-2 Liner-v0.1": (
            res_v01.final_chart,
            len(res_v01.program.working_lines),
            res_v01.program,
        ),
        "Arm-3 Liner-v0.3-HFSM": (
            res_v03.final_chart,
            len(res_v03.program.working_lines),
            res_v03.program,
        ),
        "Arm-4 Liner-v0.3-Neural-LM": (
            res_lm.final_chart,
            len(res_lm.program.working_lines),
            res_lm.program,
        ),
        "Ref Human-Oracle": (human_clip, n_human_work, None),
    }

    song_scores: dict[str, dict[str, Any]] = {}
    for arm_name, (chart_obj, n_work, prog_obj) in arm_outputs.items():
        metrics = evaluate_liner_chart(
            chart_obj,
            difficulty=diff,
            working_line_count=n_work,
            program=prog_obj,
            mert_features=emb,
            reference_chart=human_clip,
            offset_s=res_v03.tempo.offset_s if arm_name != "Ref Human-Oracle" else None,
        )
        arms_collect[arm_name].append(metrics)
        song_scores[arm_name] = metrics.to_dict()

    return {
        "chart_id": cid,
        "name": str(row.get("name") or cid),
        "difficulty": diff,
        "clip_duration_s": round(used_dur_s, 2),
        "blind_tempo": asdict(res_v03.tempo),
        "arms": song_scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BeatMorph-Liner 五维量化跨臂评测基准")
    parser.add_argument("--lm-ckpt", type=Path, default=DEFAULT_LM_CKPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--per-band", type=int, default=4)
    parser.add_argument("--clip-s", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    stage1, stage1_cfg, _ = load_stage1_checkpoint(DEFAULT_3K_CHECKPOINT, device=device)
    lm, tok = _load_pilot_lm(args.lm_ckpt, device=device)

    ranked_res = evaluate_ranked_human_masterpieces(
        DEFAULT_PAIRS_MANIFEST,
        DEFAULT_CHART_DIR,
        DEFAULT_FEATURE_DIR,
    )
    fudahuang_res = _run_fudahuang_full_experiment(stage1, stage1_cfg, lm, tok, device=device)

    songs = _sample_stratified_test_songs(
        DEFAULT_PAIRS_MANIFEST,
        DEFAULT_CHART_DIR,
        DEFAULT_FEATURE_DIR,
        per_band=args.per_band,
        seed=args.seed,
    )
    arms_collect: dict[str, list[LinerEvalMetrics]] = {
        "Arm-0 Static-Dead": [],
        "Arm-1 Unstructured-Random": [],
        "Arm-2 Liner-v0.1": [],
        "Arm-3 Liner-v0.3-HFSM": [],
        "Arm-4 Liner-v0.3-Neural-LM": [],
        "Ref Human-Oracle": [],
    }
    per_song = [
        _evaluate_one_test_song(
            row,
            stage1=stage1,
            stage1_cfg=stage1_cfg,
            lm=lm,
            tok=tok,
            chart_dir=DEFAULT_CHART_DIR,
            feature_dir=DEFAULT_FEATURE_DIR,
            clip_s=args.clip_s,
            device=device,
            arms_collect=arms_collect,
        )
        for row in songs
    ]
    summary = summarize_benchmark(arms_collect)
    peak_mib = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "eval_version": "LinerEval-v2",
        "device": device,
        "peak_cuda_mib": peak_mib,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_test_songs": len(per_song),
        "clip_duration_s": args.clip_s,
        "ranked_human_masterpieces": ranked_res,
        "fudahuang_full_song": fudahuang_res,
        "test_split_summary": summary,
        "test_split_per_song": per_song,
    }
    report_path = args.out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "ranked_human": ranked_res["summary"],
                "fudahuang": fudahuang_res["arms"],
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
