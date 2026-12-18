"""LinerEval v3 编译无关、无循环评判体系与 ST-JEField 单元测试（纯 CPU 契约级）。"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from beatmorph_liner.compiler import compile_working_lines
from beatmorph_liner.dsl import (
    ChoreographyProgram,
    CyclicGroupMacro,
    ScalarSegment,
    WorkingLineSpec,
)
from beatmorph_liner.eval import (
    _score_stage_v3,
    evaluate_liner_chart,
    summarize_benchmark,
    target_nps_for_difficulty,
)
from beatmorph_liner.hfsm import generate_hfsm_program
from beatmorph_liner.pipeline import assemble_final_chart, build_working_template
from beatmorph_liner.st_jefield import extract_st_jefield

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    Beat,
    BpmPoint,
    ChartFormat,
    ChartMeta,
    ChartSource,
    EventKeyframe,
    EventLayer,
    ExtendedLayer,
    JudgeLine,
    NoteType,
    PhigrosChart,
    PhigrosNote,
    Side,
    above_from_side,
)
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.field.grid import seconds_to_tau, tau_to_seconds


def _b16(beat_val: float) -> Beat:
    ticks = round(beat_val * 16.0)
    return Beat(i=ticks // 16, n=ticks % 16, d=16)


def _build_dummy_notes(
    bpm: tuple[BpmPoint, ...],
    line_ids: list[int],
    *,
    step_beats: float = 0.5,
) -> list[PhigrosNote]:
    notes: list[PhigrosNote] = []
    for idx, lid in enumerate(line_ids):
        beat = 2.0 + step_beats * idx
        notes.append(
            PhigrosNote(
                line_id=lid,
                t=float(tau_to_seconds(beat, bpm)),
                type=NoteType.TAP,
                position_x=float(((idx % 5) - 2) * 110.0),
                side=Side.FRONT,
                speed=1.0,
            ),
        )
    return notes


def _build_structured_mert(bpm: tuple[BpmPoint, ...], total_beats: float) -> np.ndarray:
    """构造带真实拍点瞬态尖峰与 A-B-A 复现乐段结构的合成 75 Hz MERT 序列。"""
    dur_s = float(tau_to_seconds(total_beats, bpm))
    n_mert = max(64, round(dur_s * float(MERT_FRAME_RATE_HZ)))
    rng = np.random.default_rng(101)
    sec_a = rng.normal(0.0, 1.0, size=32).astype(np.float32)
    sec_b = rng.normal(0.0, 1.0, size=32).astype(np.float32)
    sec_a /= float(np.linalg.norm(sec_a)) + 1e-6
    sec_b /= float(np.linalg.norm(sec_b)) + 1e-6

    emb = np.zeros((n_mert, 32), dtype=np.float32)
    for f in range(n_mert):
        t_s = float(f) / float(MERT_FRAME_RATE_HZ)
        b = float(seconds_to_tau(t_s, bpm))
        base = sec_a if (b < 24.0 or b >= 48.0) else sec_b
        emb[f] = 0.85 * base + 0.08 * rng.normal(0.0, 1.0, size=32).astype(np.float32)
    # 在整拍与 2 拍重音注入瞬态能量脉冲（供 20 Hz 音画因果检验）
    for beat_i in range(0, int(total_beats), 2):
        t_s = float(tau_to_seconds(float(beat_i), bpm))
        f0 = round(t_s * float(MERT_FRAME_RATE_HZ))
        if 0 <= f0 < n_mert - 1:
            emb[f0] += 1.6
            emb[f0 + 1] += 0.6
    return emb


def _handoff_alpha_track(slot: int, total_beats: float) -> tuple[EventKeyframe, ...]:
    """按每 8 拍接力节律生成工作线亮暗过渡轨（活跃段 255，休息段 90 避免穿线遮挡）。"""
    kfs: list[EventKeyframe] = []
    for turn in range(int(total_beats // 8) + 1):
        a_bs = _b16(max(0.0, 2.0 + turn * 8.0 - 0.5) if turn > 0 else 0.0)
        a_be = _b16(min(total_beats + 4.0, 2.0 + (turn + 1) * 8.0 - 0.5))
        if a_be.to_beats() <= a_bs.to_beats():
            continue
        is_my_turn = (turn % 2 == 0) if slot == 1 else (turn % 2 == 1)
        al_v = RPE_ALPHA_MAX if is_my_turn else 90.0
        kfs.append(
            EventKeyframe(start_time=a_bs, end_time=a_be, start=al_v, end=al_v, easing_type=1),
        )
    return tuple(kfs)


def _build_human_like_cinematic_chart(
    bpm: tuple[BpmPoint, ...],
    total_beats: float,
    *,
    extra_murky_decor: int = 0,
    speed_val: float = 10.0,
    ceiling_rotate: float = 0.0,
) -> PhigrosChart:
    """构造贴近真实 Phira Ranked 工艺的合成谱：虚拟摄像机父线 + 2 条接力工作线 + G8 急停扫线。"""
    dur_s = float(tau_to_seconds(total_beats, bpm))
    t0, t1 = _b16(0.0), _b16(total_beats + 4.0)

    # Line 0: 不可见虚拟摄像机父线（4-DOF 推拉摇移，驱动两条工作线与一条框景装饰线）
    cam_mx: list[EventKeyframe] = []
    cam_my: list[EventKeyframe] = []
    cam_rot: list[EventKeyframe] = []
    n_bars = int(total_beats // 4)
    for bar in range(n_bars):
        bs, be = _b16(bar * 4.0), _b16((bar + 1) * 4.0)
        amp = 1.0 if (bar < 6 or bar >= 12) else 1.8
        sgn = 1.0 if bar % 2 == 0 else -1.0
        cam_mx.append(
            EventKeyframe(
                start_time=bs,
                end_time=be,
                start=sgn * 45.0 * amp,
                end=-sgn * 45.0 * amp,
                easing_type=8,
            ),
        )
        cam_my.append(
            EventKeyframe(
                start_time=bs,
                end_time=be,
                start=sgn * 28.0 * amp,
                end=-sgn * 28.0 * amp,
                easing_type=4,
            ),
        )
        cam_rot.append(
            EventKeyframe(
                start_time=bs,
                end_time=be,
                start=sgn * 5.0 * amp,
                end=-sgn * 5.0 * amp,
                easing_type=6,
            ),
        )
    cam_line = JudgeLine(
        line_id=0,
        name="CameraRig",
        father=-1,
        event_layers=(
            EventLayer(
                move_x=tuple(cam_mx),
                move_y=tuple(cam_my),
                rotate=tuple(cam_rot),
                alpha=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                speed=(EventKeyframe(start_time=t0, end_time=t1, start=speed_val, end=speed_val),),
            ),
        ),
    )

    # Line 1 & Line 2: 两条跟随摄像机父线、带非线性呼吸与平滑亮暗接力的工作线（非活跃段退至 alpha=90 避免穿线遮挡）
    work_lines: list[JudgeLine] = []
    for slot in (1, 2):
        y_base = -240.0 if slot == 1 else -190.0
        w_my: list[EventKeyframe] = []
        w_rot: list[EventKeyframe] = []
        for beat_i in range(0, int(total_beats), 2):
            bs, bm, be = _b16(float(beat_i)), _b16(beat_i + 1.0), _b16(beat_i + 2.0)
            kick = 45.0 if slot == 1 else -40.0
            w_my.append(
                EventKeyframe(
                    start_time=bs, end_time=bm, start=y_base, end=y_base + kick, easing_type=8
                ),
            )
            w_my.append(
                EventKeyframe(
                    start_time=bm, end_time=be, start=y_base + kick, end=y_base, easing_type=5
                ),
            )
            w_rot.append(
                EventKeyframe(
                    start_time=bs,
                    end_time=be,
                    start=ceiling_rotate - 4.0,
                    end=ceiling_rotate + 4.0,
                    easing_type=6,
                ),
            )
        work_lines.append(
            JudgeLine(
                line_id=slot,
                name=f"Work{slot}",
                father=0,
                rotate_with_father=True,
                event_layers=(
                    EventLayer(
                        move_x=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                        move_y=tuple(w_my),
                        rotate=tuple(w_rot),
                        alpha=_handoff_alpha_track(slot, total_beats),
                        speed=(
                            EventKeyframe(
                                start_time=t0, end_time=t1, start=speed_val, end=speed_val
                            ),
                        ),
                    ),
                ),
            ),
        )

    # Line 3 & Line 4: 两条随乐段起伏（主歌柔和/副歌爆发）的 G8 法向急停消散扫线
    decor_lines: list[JudgeLine] = []
    for d_idx, lid in enumerate((3, 4)):
        d_my: list[EventKeyframe] = []
        d_al: list[EventKeyframe] = []
        y_dir = 1.0 if d_idx == 0 else -1.0
        for beat_i in range(0, int(total_beats), 2):
            bs = _b16(float(beat_i))
            b_mid = _b16(beat_i + 1.25)
            be = _b16(beat_i + 2.0)
            in_chorus = 24 <= beat_i < 48
            active_beat = in_chorus or (d_idx == 0 and beat_i % 4 == 0)
            peak_a = 215.0 if in_chorus else (140.0 if active_beat else 0.0)
            y_end = y_dir * (310.0 if in_chorus else 220.0)
            d_my.append(
                EventKeyframe(
                    start_time=bs,
                    end_time=b_mid,
                    start=y_dir * 40.0,
                    end=y_end,
                    easing_type=8,
                ),
            )
            d_my.append(
                EventKeyframe(
                    start_time=b_mid,
                    end_time=be,
                    start=y_end,
                    end=y_end,
                    easing_type=1,
                ),
            )
            d_al.append(
                EventKeyframe(
                    start_time=bs,
                    end_time=b_mid,
                    start=peak_a,
                    end=0.0,
                    easing_type=5,
                ),
            )
            d_al.append(
                EventKeyframe(start_time=b_mid, end_time=be, start=0.0, end=0.0, easing_type=1),
            )
        decor_lines.append(
            JudgeLine(
                line_id=lid,
                name=f"G8Sweep{lid}",
                father=0,
                rotate_with_father=True,
                event_layers=(
                    EventLayer(
                        move_x=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                        move_y=tuple(d_my),
                        rotate=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                        alpha=tuple(d_al),
                        speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
                    ),
                ),
            ),
        )

    # 可选注入灰雾污染装饰线（用于检验反 Goodhart 遮挡与灰雾惩罚）
    murky_lines: list[JudgeLine] = []
    for m_i in range(extra_murky_decor):
        lid = 5 + m_i
        mx0 = ((m_i % 5) - 2) * 0.20 * RPE_STAGE_HALF_WIDTH
        my0 = ((m_i // 5) - 1) * 0.20 * RPE_STAGE_HALF_HEIGHT
        murky_lines.append(
            JudgeLine(
                line_id=lid,
                name=f"MurkyFog{m_i}",
                father=-1,
                event_layers=(
                    EventLayer(
                        move_x=(EventKeyframe(start_time=t0, end_time=t1, start=mx0, end=-mx0),),
                        move_y=(EventKeyframe(start_time=t0, end_time=t1, start=my0, end=-my0),),
                        rotate=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=180.0),),
                        alpha=(EventKeyframe(start_time=t0, end_time=t1, start=42.0, end=42.0),),
                        speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
                    ),
                ),
            ),
        )

    # 音符在 Line 1 与 Line 2 之间每 8 拍自然接力（贴合真实 Ranked ~12/min 接力节律）
    line_seq = [1 if ((idx // 16) % 2 == 0) else 2 for idx in range(int(total_beats * 2 - 4))]
    notes = _build_dummy_notes(bpm, line_seq, step_beats=0.5)
    return PhigrosChart(
        source=ChartSource(chart_id=700, format=ChartFormat.RPE),
        meta=ChartMeta(chart_time_s=dur_s),
        bpm_points=bpm,
        lines=(cam_line, *work_lines, *decor_lines, *murky_lines),
        notes=tuple(notes),
    )


def _bake_chart_to_linear_kipphi(chart: PhigrosChart, dur_s: float) -> PhigrosChart:
    """将任意谱面展平为 Kipphi 式 1/16 拍纯线性 easingType=1 烘焙版本。"""
    max_beat = max(4.0, float(seconds_to_tau(dur_s + 0.5, chart.bpm_points)))
    n_steps = max(2, math.ceil(max_beat / 0.0625))
    taus = np.linspace(0.0, max_beat, n_steps + 1, dtype=np.float64)
    tr = sample_world_tracks(chart, taus).numpy().astype(np.float64)
    alpha_world = tr[:, :, 3].copy()
    for lid, line in enumerate(chart.lines):
        if line.father != -1:
            for anc in line.ancestry(chart)[1:]:
                alpha_world[lid] += tr[anc.line_id, :, 3]

    baked_lines: list[JudgeLine] = []
    for lid, orig in enumerate(chart.lines):
        vals_map = {
            "move_x": tr[lid, :, 0],
            "move_y": tr[lid, :, 1],
            "rotate": tr[lid, :, 2],
            "alpha": alpha_world[lid],
            "speed": tr[lid, :, 4],
        }
        kfs_map: dict[str, tuple[EventKeyframe, ...]] = {}
        for name, arr in vals_map.items():
            kfs: list[EventKeyframe] = []
            for i in range(n_steps):
                v0, v1 = float(arr[i]), float(arr[i + 1])
                if (
                    kfs
                    and abs(v0 - float(kfs[-1].end)) < 1e-4
                    and abs(v1 - v0) < 1e-4
                    and abs(float(kfs[-1].start) - v0) < 1e-4
                ):
                    prev = kfs[-1]
                    kfs[-1] = EventKeyframe(
                        start_time=prev.start_time,
                        end_time=_b16(float(taus[i + 1])),
                        start=v0,
                        end=v1,
                        easing_type=1,
                    )
                else:
                    kfs.append(
                        EventKeyframe(
                            start_time=_b16(float(taus[i])),
                            end_time=_b16(float(taus[i + 1])),
                            start=v0,
                            end=v1,
                            easing_type=1,
                        ),
                    )
            kfs_map[name] = tuple(kfs)
        baked_lines.append(
            JudgeLine(
                line_id=lid,
                name=orig.name,
                father=-1,
                rotate_with_father=True,
                attach_ui=orig.attach_ui,
                extended=orig.extended,
                event_layers=(
                    EventLayer(
                        move_x=kfs_map["move_x"],
                        move_y=kfs_map["move_y"],
                        rotate=kfs_map["rotate"],
                        alpha=kfs_map["alpha"],
                        speed=kfs_map["speed"],
                    ),
                ),
            ),
        )
    return PhigrosChart(
        source=chart.source,
        meta=chart.meta,
        bpm_points=chart.bpm_points,
        lines=tuple(baked_lines),
        notes=chart.notes,
    )


def _build_static_program(total_beats: float, *, speed: float = 10.0) -> ChoreographyProgram:
    return ChoreographyProgram(
        total_beats=total_beats,
        working_lines=(
            WorkingLineSpec(
                slot_id=0,
                name="StaticDead0",
                x_norm=(
                    ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=0.0, end_val=0.0),
                ),
                y_norm=(
                    ScalarSegment(
                        start_beat=0.0,
                        end_beat=total_beats,
                        start_val=-0.58,
                        end_val=-0.58,
                    ),
                ),
                rotate_deg=(
                    ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=0.0, end_val=0.0),
                ),
                opacity=(
                    ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=1.0, end_val=1.0),
                ),
                speed=(
                    ScalarSegment(
                        start_beat=0.0,
                        end_beat=total_beats,
                        start_val=speed,
                        end_val=speed,
                    ),
                ),
            ),
        ),
    )


def test_eval_v3_backward_compat_and_separates_clean_choreo_from_static() -> None:
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 72.0
    duration_s = float(tau_to_seconds(total_beats, bpm))
    mert = _build_structured_mert(bpm, total_beats)

    good_chart = _build_human_like_cinematic_chart(bpm, total_beats)
    m_good = evaluate_liner_chart(
        good_chart,
        difficulty=14.0,
        working_line_count=2,
        mert_features=mert,
    )

    static_prog = _build_static_program(total_beats, speed=10.0)
    static_chart = PhigrosChart(
        source=ChartSource(chart_id=10, format=ChartFormat.RPE),
        meta=ChartMeta(chart_time_s=duration_s),
        bpm_points=bpm,
        lines=tuple(compile_working_lines(static_prog)),
        notes=tuple(_build_dummy_notes(bpm, [0] * 130)),
    )
    m_static = evaluate_liner_chart(
        static_chart,
        difficulty=14.0,
        working_line_count=1,
        mert_features=mert,
    )

    assert m_good.eval_version == "v3"
    assert m_good.is_legal
    assert m_good.effective_active_lines > 1.8
    assert m_good.cam_r2_mean > 0.30
    assert m_good.art_duty > 0.75
    assert m_good.gest_g8_sweep_frac > 0.10
    assert m_good.clut_mean <= 3.0
    assert m_good.s_kinematics > m_static.s_kinematics + 50.0
    assert m_good.s_stage > m_static.s_stage + 40.0
    assert m_good.composite_liner_score > 60.0
    # 0 白送基础分：死单线不再靠 s_ergonomics 白拿 25 分
    assert m_static.s_ergonomics > 15.0
    assert m_static.composite_liner_score < 10.0
    assert m_good.composite_liner_score > m_static.composite_liner_score + 50.0
    assert target_nps_for_difficulty(15.0) > target_nps_for_difficulty(8.0)

    summary = summarize_benchmark({"good": [m_good], "static": [m_static]})
    assert (
        summary["good"]["composite_liner_score_mean"]
        > summary["static"]["composite_liner_score_mean"]
    )
    assert "s_sync_mean" in summary["good"]
    assert "s_manifold_mean" in summary["good"]
    assert "cam_r2_mean_mean" in summary["good"]


def test_eval_v3_blocks_murky_screensaver_and_degenerate_p3_anti_goodhart() -> None:
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 72.0
    duration_s = float(tau_to_seconds(total_beats, bpm))
    mert = _build_structured_mert(bpm, total_beats)

    clean_chart = _build_human_like_cinematic_chart(bpm, total_beats, extra_murky_decor=0)
    murky_chart = _build_human_like_cinematic_chart(bpm, total_beats, extra_murky_decor=12)
    m_clean = evaluate_liner_chart(clean_chart, difficulty=14.5, mert_features=mert)
    m_murky = evaluate_liner_chart(murky_chart, difficulty=14.5, mert_features=mert)

    # 关键反 Goodhart 检验：塞入 12 条低透明灰雾装饰线必须严厉拉低 s_stage 与总分（彻底根除 v2 clarity_fit 反转！）
    assert m_murky.clut_mean > 4.0
    assert m_murky.murky_decor_frac > 0.65
    assert m_murky.s_stage < m_clean.s_stage - 45.0
    assert m_murky.composite_liner_score < m_clean.composite_liner_score - 30.0

    # Degenerate-P3：1 条死工作线 + Layer 1B 微振动 + 16 条 Cyclic8 屏保宏
    static_prog = _build_static_program(total_beats, speed=10.0).model_copy(
        update={
            "group_macros": (
                CyclicGroupMacro(
                    order_m=8,
                    mirror_chirality=True,
                    start_beat=4.0,
                    end_beat=36.0,
                    radius_norm_start=0.30,
                    radius_norm_end=0.55,
                    spin_deg_per_beat=10.0,
                    opacity_peak=0.35,
                ),
                CyclicGroupMacro(
                    order_m=8,
                    mirror_chirality=True,
                    start_beat=36.0,
                    end_beat=68.0,
                    radius_norm_start=0.30,
                    radius_norm_end=0.55,
                    spin_deg_per_beat=10.0,
                    opacity_peak=0.35,
                ),
            ),
        },
    )
    static_raw = PhigrosChart(
        source=ChartSource(chart_id=20, format=ChartFormat.RPE),
        meta=ChartMeta(chart_time_s=duration_s),
        bpm_points=bpm,
        lines=tuple(compile_working_lines(static_prog)),
        notes=tuple(_build_dummy_notes(bpm, [0] * 130)),
    )
    assembled_p3, _ = assemble_final_chart(static_raw, static_prog, enable_vibration=True)
    m_p3 = evaluate_liner_chart(assembled_p3, difficulty=14.5, mert_features=mert)

    assert m_p3.art_duty < 0.10
    assert m_p3.s_kinematics < 5.0
    assert m_p3.s_stage < 12.0
    assert m_p3.composite_liner_score < 12.0

    # 校验旧版 HFSM 模板不会在 v3 上被虚高刷分至 80+
    template, hfsm_prog = build_working_template(
        bpm,
        duration_s,
        difficulty=14.5,
        mert_features=mert,
        seed=3,
    )
    n_work = len(hfsm_prog.working_lines)
    assembled_hfsm, _ = assemble_final_chart(
        template.model_copy(
            update={"notes": _build_dummy_notes(bpm, [i % n_work for i in range(130)])}
        ),
        hfsm_prog,
    )
    m_hfsm = evaluate_liner_chart(assembled_hfsm, difficulty=14.5, mert_features=mert)
    assert m_hfsm.composite_liner_score < 50.0


def test_eval_v3_compiler_invariance_under_kipphi_linear_baking() -> None:
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 64.0
    duration_s = float(tau_to_seconds(total_beats, bpm))
    mert = _build_structured_mert(bpm, total_beats)

    orig_chart = _build_human_like_cinematic_chart(bpm, total_beats)
    baked_chart = _bake_chart_to_linear_kipphi(orig_chart, duration_s)

    m_orig = evaluate_liner_chart(orig_chart, difficulty=14.0, mert_features=mert)
    m_baked = evaluate_liner_chart(baked_chart, difficulty=14.0, mert_features=mert)

    # 原始 JSON 缓动种类归零，但 v3 物理支柱与总分高度不变！
    assert m_orig.easing_palette_count >= 3
    assert m_baked.easing_palette_count == 0
    assert abs(m_orig.composite_liner_score - m_baked.composite_liner_score) <= 2.5
    assert abs(m_orig.s_kinematics - m_baked.s_kinematics) <= 5.0
    assert abs(m_orig.s_stage - m_baked.s_stage) <= 3.0
    assert abs(m_orig.s_manifold - m_baked.s_manifold) <= 5.0


def test_eval_v3_handles_fake_notes_line_permutation_and_inflated_duration() -> None:
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 64.0
    mert = _build_structured_mert(bpm, total_beats)

    clean_chart = _build_human_like_cinematic_chart(bpm, total_beats)
    m_clean = evaluate_liner_chart(clean_chart, difficulty=14.0, mert_features=mert)

    # 在前部插入 6 条不可见缓冲线，重编号父子链与音符，追加叠放 is_fake 音符，并把 chart_time_s 膨胀至 250000s
    b0, b1 = _b16(0.0), _b16(total_beats)
    front_hidden = [
        JudgeLine(
            line_id=idx,
            name=f"FrontHidden{idx}",
            is_cover=0,
            event_layers=(
                EventLayer(
                    layer_index=0,
                    alpha=(EventKeyframe(start_time=b0, end_time=b1, start=0.0, end=0.0),),
                ),
            ),
        )
        for idx in range(6)
    ]
    shift = len(front_hidden)
    shifted_lines = front_hidden + [
        line.model_copy(
            update={
                "line_id": line.line_id + shift,
                "father": (line.father + shift) if line.father >= 0 else -1,
            },
        )
        for line in clean_chart.lines
    ]
    fake_stack = [
        PhigrosNote(
            line_id=0,
            t=float(tau_to_seconds(8.0, bpm)),
            position_x=0.0,
            side=Side.FRONT,
            type=NoteType.TAP,
            is_fake=True,
            above_raw=above_from_side(Side.FRONT),
            type_raw=int(NoteType.TAP),
        )
        for _ in range(4)
    ]
    shifted_notes = [n.model_copy(update={"line_id": n.line_id + shift}) for n in clean_chart.notes]
    quirky_chart = clean_chart.model_copy(
        update={
            "lines": shifted_lines,
            "notes": [*shifted_notes, *fake_stack],
            "meta": clean_chart.meta.model_copy(update={"chart_time_s": 250000.0}),
        },
    )
    m_quirky = evaluate_liner_chart(quirky_chart, difficulty=14.0, mert_features=mert)

    assert m_quirky.is_legal
    assert m_quirky.scorable_retention_rate == 1.0
    assert m_quirky.working_line_count == m_clean.working_line_count
    assert abs(m_quirky.composite_liner_score - m_clean.composite_liner_score) <= 0.5


def test_eval_v3_zero_bonus_gate_penalizes_slow_speed_ceiling_and_zero_notes() -> None:
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 64.0
    mert = _build_structured_mert(bpm, total_beats)

    normal_chart = _build_human_like_cinematic_chart(bpm, total_beats, speed_val=10.0)
    slow_chart = _build_human_like_cinematic_chart(bpm, total_beats, speed_val=1.0)
    ceil_chart = _build_human_like_cinematic_chart(bpm, total_beats, ceiling_rotate=180.0)
    zero_chart = normal_chart.model_copy(update={"notes": ()})

    m_norm = evaluate_liner_chart(normal_chart, difficulty=14.0, mert_features=mert)
    m_slow = evaluate_liner_chart(slow_chart, difficulty=14.0, mert_features=mert)
    m_ceil = evaluate_liner_chart(ceil_chart, difficulty=14.0, mert_features=mert)
    m_zero = evaluate_liner_chart(zero_chart, difficulty=14.0, mert_features=mert)

    assert m_norm.feasibility_gate >= 0.95
    assert m_slow.feasibility_gate <= 0.30
    assert m_slow.composite_liner_score < 0.35 * m_norm.composite_liner_score
    assert m_ceil.frac_ceil > 0.70
    assert m_ceil.feasibility_gate < 0.50
    assert m_zero.n_notes == 0
    assert m_zero.feasibility_gate == 0.02
    assert m_zero.composite_liner_score < 2.0


def test_eval_v3_audio_free_fallback_and_waveform_input() -> None:
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 64.0
    duration_s = float(tau_to_seconds(total_beats, bpm))

    good_chart = _build_human_like_cinematic_chart(bpm, total_beats)
    static_prog = _build_static_program(total_beats, speed=10.0)
    static_chart = PhigrosChart(
        source=ChartSource(chart_id=12, format=ChartFormat.RPE),
        meta=ChartMeta(chart_time_s=duration_s),
        bpm_points=bpm,
        lines=tuple(compile_working_lines(static_prog)),
        notes=tuple(_build_dummy_notes(bpm, [0] * 110)),
    )

    # 无音频回退：不崩溃、不白送 100 分，且依然稳定区分好编排与死单线
    m_no_audio = evaluate_liner_chart(good_chart, difficulty=14.0)
    m_static_no_audio = evaluate_liner_chart(static_chart, difficulty=14.0)
    assert 0.0 < m_no_audio.s_sync <= 75.0
    assert m_no_audio.s_manifold <= 85.0
    assert m_static_no_audio.s_sync == 0.0
    assert m_static_no_audio.composite_liner_score < 5.0
    assert m_no_audio.composite_liner_score > m_static_no_audio.composite_liner_score + 30.0

    # 原始波形输入（无 MERT）：能提取 20 Hz 波形通量并正常打分
    sr = 22050
    n_samp = round(duration_s * sr)
    t_ax = np.arange(n_samp, dtype=np.float32) / float(sr)
    wf = np.zeros(n_samp, dtype=np.float32)
    for beat_i in range(0, int(total_beats), 2):
        t0 = float(tau_to_seconds(float(beat_i), bpm))
        i0 = round(t0 * sr)
        i1 = min(n_samp, i0 + round(0.08 * sr))
        if i1 > i0:
            wf[i0:i1] += np.sin(2.0 * math.pi * 220.0 * t_ax[i0:i1]).astype(np.float32)
    m_wf = evaluate_liner_chart(good_chart, difficulty=14.0, waveform=wf, sample_rate=sr)
    assert m_wf.s_sync > 15.0
    assert m_wf.composite_liner_score > 30.0


def test_eval_v3_pure_numpy_no_sklearn_and_reference_asset_contract() -> None:
    # 生产模块严禁导入 sklearn（防止 mypy 2.3.0 / sklearn 1.9.0 stub 崩溃）
    assert "sklearn" not in sys.modules
    asset_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "beatmorph_liner"
        / "assets"
        / "eval_v3_reference.json"
    )
    assert asset_path.is_file()
    assert asset_path.stat().st_size < 50 * 1024

    data = json.loads(asset_path.read_text(encoding="utf-8"))
    for key in ("gmm_full", "gmm_no_audio"):
        assert key in data
        assert len(data[key]["gmm_log_weights"]) == 4

    # 抽检 extract_st_jefield 确定性（重复调用逐位一致）
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    chart = _build_human_like_cinematic_chart(bpm, 32.0)
    r1 = extract_st_jefield(chart, float(tau_to_seconds(32.0, bpm)))
    r2 = extract_st_jefield(chart, float(tau_to_seconds(32.0, bpm)))
    assert r1.features == r2.features
    # 也验证 HFSM 退化输入不会触发异常
    hfsm_prog = generate_hfsm_program(32.0, bpm, difficulty=14.0, seed=2)
    assert len(hfsm_prog.working_lines) >= 1


def test_eval_v3_stage_clutter_penalty_is_smooth_and_monotonic_above_goldilocks() -> None:
    """回归单测：高灰雾下跨越 clut_mean=2.8 上界时 s_stage 必须严格单调不增且无上跳。"""
    base: dict[str, float] = {
        "cam_r2_mean": 0.40,
        "cam_r2_p90": 0.70,
        "decor_mot_mean": 1.2,
        "decor_mot_contrast": 1.6,
        "sym_cont_mean": 0.35,
        "alpha_contrast_mean": 0.10,
        "neg_space_frac": 0.15,
        "clut_ge4_frac": 0.50,
        "murky_decor_frac": 0.85,
        "murky_clut_mean": 2.4,
    }
    cluts = [0.8, 1.8, 2.75, 2.8, 2.85, 3.5, 4.0, 4.5, 7.0]
    scores = [_score_stage_v3({**base, "clut_mean": c}) for c in cluts]
    for prev, nxt in itertools.pairwise(scores):
        assert nxt <= prev + 1e-12
    assert scores[4] < scores[3]
    assert scores[-1] < scores[5]


def test_eval_v3_penalizes_parallel_bright_bar_stacking_and_idle_opaque_working_lines() -> None:
    """Round-3 单测：5 条同向高亮平行栏杆 + 空载常亮工作线被严厉惩罚，屏外/同位辅助线不误伤。"""
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 72.0
    mert = _build_structured_mert(bpm, total_beats)
    t0, t1 = _b16(0.0), _b16(total_beats + 4.0)

    clean_chart = _build_human_like_cinematic_chart(bpm, total_beats)
    m_clean = evaluate_liner_chart(clean_chart, difficulty=14.0, mert_features=mert)

    # 构造“5 平行栏杆”失败谱：3 条异位永久常亮水平工作线（每 16 拍慢切换导致大段空载常亮）
    # + 2 条高亮水平框景线，与 clean_chart 共用同一摄像机与 G8 扫线底座
    cam_line = clean_chart.lines[0]
    bar_work_ys = (-280.0, -140.0, 20.0)
    bar_work_lines: list[JudgeLine] = []
    for slot, y_base in enumerate(bar_work_ys, start=1):
        w_my: list[EventKeyframe] = []
        for beat_i in range(0, int(total_beats), 2):
            bs, bm, be = _b16(float(beat_i)), _b16(beat_i + 1.0), _b16(beat_i + 2.0)
            w_my.append(
                EventKeyframe(
                    start_time=bs, end_time=bm, start=y_base, end=y_base + 30.0, easing_type=8
                ),
            )
            w_my.append(
                EventKeyframe(
                    start_time=bm, end_time=be, start=y_base + 30.0, end=y_base, easing_type=5
                ),
            )
        bar_work_lines.append(
            JudgeLine(
                line_id=slot,
                name=f"PrisonWork{slot}",
                father=0,
                rotate_with_father=True,
                event_layers=(
                    EventLayer(
                        move_x=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                        move_y=tuple(w_my),
                        rotate=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                        alpha=(
                            EventKeyframe(
                                start_time=t0,
                                end_time=t1,
                                start=RPE_ALPHA_MAX,
                                end=RPE_ALPHA_MAX,
                            ),
                        ),
                        speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
                    ),
                ),
            ),
        )
    frame_lines = [
        JudgeLine(
            line_id=4 + idx,
            name=f"PrisonFrame{idx}",
            father=0,
            rotate_with_father=True,
            event_layers=(
                EventLayer(
                    move_x=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                    move_y=(EventKeyframe(start_time=t0, end_time=t1, start=y_fr, end=y_fr),),
                    rotate=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                    alpha=(EventKeyframe(start_time=t0, end_time=t1, start=235.0, end=235.0),),
                    speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
                ),
            ),
        )
        for idx, y_fr in enumerate((180.0, 330.0))
    ]
    shifted_decor = [
        ln.model_copy(update={"line_id": ln.line_id + 3}) for ln in clean_chart.lines[3:]
    ]
    # 3 条工作线每 24 拍（~10.3 s）慢轮换，确保任一时刻均有异位空载常亮工作线
    slow_seq = [1 + ((idx // 48) % 3) for idx in range(int(total_beats * 2 - 4))]
    bars_chart = PhigrosChart(
        source=clean_chart.source,
        meta=clean_chart.meta,
        bpm_points=bpm,
        lines=(cam_line, *bar_work_lines, *frame_lines, *shifted_decor),
        notes=tuple(_build_dummy_notes(bpm, slow_seq, step_beats=0.5)),
    )
    m_bars = evaluate_liner_chart(bars_chart, difficulty=14.0, mert_features=mert)

    assert m_clean.parallel_bright_ge4_frac <= 0.15
    assert m_bars.parallel_bright_ge4_frac >= 0.85
    assert m_bars.parallel_bright_max_mean >= 4.5
    assert m_bars.idle_bright_work_frac >= 0.75
    assert m_bars.s_stage < m_clean.s_stage - 45.0
    assert m_bars.composite_liner_score < m_clean.composite_liner_score - 30.0

    # 欧氏几何反误伤校验：屏外停泊（|y| > 900）与同位重合辅助线绝不被误判为 5 栏杆
    base_n = len(clean_chart.lines)
    offscreen_and_coincident = [
        JudgeLine(
            line_id=base_n + idx,
            name=f"OffscreenPark{idx}",
            father=-1,
            event_layers=(
                EventLayer(
                    move_x=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                    move_y=(EventKeyframe(start_time=t0, end_time=t1, start=y_off, end=y_off),),
                    rotate=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                    alpha=(
                        EventKeyframe(
                            start_time=t0,
                            end_time=t1,
                            start=RPE_ALPHA_MAX,
                            end=RPE_ALPHA_MAX,
                        ),
                    ),
                    speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
                ),
            ),
        )
        for idx, y_off in enumerate((-960.0, 960.0, 1200.0))
    ] + [
        clean_chart.lines[1].model_copy(
            update={"line_id": base_n + 3 + idx, "name": f"CoincidentHelper{idx}"},
        )
        for idx in range(2)
    ]
    helper_chart = clean_chart.model_copy(
        update={"lines": (*clean_chart.lines, *offscreen_and_coincident)},
    )
    m_helper = evaluate_liner_chart(helper_chart, difficulty=14.0, mert_features=mert)
    assert m_helper.parallel_bright_ge4_frac <= 0.15
    assert m_helper.parallel_bright_max_mean < 2.5


def test_eval_v3_penalizes_static_xcross_decor_monotony_vs_multi_motif_decor() -> None:
    """Round-3 单测：100% 静态固定 ±45° X 交叉装饰显著低于多朝向+旋转扇面编排，且抗烘焙。"""
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 72.0
    duration_s = float(tau_to_seconds(total_beats, bpm))
    mert = _build_structured_mert(bpm, total_beats)
    t0, t1 = _b16(0.0), _b16(total_beats + 4.0)

    base = _build_human_like_cinematic_chart(bpm, total_beats)
    cam_and_work = base.lines[:3]

    def _make_decor_pair(*, multi_motif: bool) -> list[JudgeLine]:
        motif_angles = (0.0, 90.0, 45.0, 135.0, 22.0, 112.0, 68.0, 158.0)
        lines: list[JudgeLine] = []
        for d_idx, lid in enumerate((3, 4)):
            d_mx: list[EventKeyframe] = []
            d_my: list[EventKeyframe] = []
            d_rot: list[EventKeyframe] = []
            d_al: list[EventKeyframe] = []
            for step, beat_i in enumerate(range(0, int(total_beats), 2)):
                bs = _b16(float(beat_i))
                b_mid = _b16(beat_i + 1.25)
                be = _b16(beat_i + 2.0)
                in_chorus = 24 <= beat_i < 48
                peak_a = 220.0 if in_chorus else 165.0
                if not multi_motif:
                    ang0 = 45.0 if d_idx == 0 else -45.0
                    ang1 = ang0
                else:
                    base_ang = motif_angles[(step + 3 * d_idx) % len(motif_angles)]
                    ang0 = base_ang
                    # 一半乐拍带真实 40° 旋转扇面，一半做多向急停扫线
                    ang1 = base_ang + (42.0 if d_idx == 0 else -42.0) if step % 2 == 0 else base_ang

                rad = math.radians(ang0)
                nx, ny = -math.sin(rad), math.cos(rad)
                sgn = 1.0 if d_idx == 0 else -1.0
                dist = 270.0 if in_chorus else 210.0
                d_mx.extend(
                    (
                        EventKeyframe(
                            start_time=bs,
                            end_time=b_mid,
                            start=sgn * 40.0 * nx,
                            end=sgn * dist * nx,
                            easing_type=8,
                        ),
                        EventKeyframe(
                            start_time=b_mid,
                            end_time=be,
                            start=sgn * dist * nx,
                            end=sgn * dist * nx,
                            easing_type=1,
                        ),
                    ),
                )
                d_my.extend(
                    (
                        EventKeyframe(
                            start_time=bs,
                            end_time=b_mid,
                            start=sgn * 40.0 * ny,
                            end=sgn * dist * ny,
                            easing_type=8,
                        ),
                        EventKeyframe(
                            start_time=b_mid,
                            end_time=be,
                            start=sgn * dist * ny,
                            end=sgn * dist * ny,
                            easing_type=1,
                        ),
                    ),
                )
                d_rot.extend(
                    (
                        EventKeyframe(
                            start_time=bs, end_time=b_mid, start=ang0, end=ang1, easing_type=8
                        ),
                        EventKeyframe(
                            start_time=b_mid, end_time=be, start=ang1, end=ang1, easing_type=1
                        ),
                    ),
                )
                d_al.extend(
                    (
                        EventKeyframe(
                            start_time=bs, end_time=b_mid, start=peak_a, end=0.0, easing_type=5
                        ),
                        EventKeyframe(
                            start_time=b_mid, end_time=be, start=0.0, end=0.0, easing_type=1
                        ),
                    ),
                )
            lines.append(
                JudgeLine(
                    line_id=lid,
                    name=f"Decor{'Multi' if multi_motif else 'XCross'}{lid}",
                    father=-1,
                    event_layers=(
                        EventLayer(
                            move_x=tuple(d_mx),
                            move_y=tuple(d_my),
                            rotate=tuple(d_rot),
                            alpha=tuple(d_al),
                            speed=(
                                EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),
                            ),
                        ),
                    ),
                ),
            )
        return lines

    xcross_chart = base.model_copy(
        update={"lines": (*cam_and_work, *_make_decor_pair(multi_motif=False))}
    )
    multi_chart = base.model_copy(
        update={"lines": (*cam_and_work, *_make_decor_pair(multi_motif=True))}
    )

    m_xcross = evaluate_liner_chart(xcross_chart, difficulty=14.0, mert_features=mert)
    m_multi = evaluate_liner_chart(multi_chart, difficulty=14.0, mert_features=mert)

    assert m_xcross.decor_angle_entropy < 0.35
    assert m_xcross.decor_rot_gesture_frac < 0.05
    assert m_multi.decor_angle_entropy > 0.65
    assert m_multi.decor_rot_gesture_frac >= 0.25
    assert m_multi.s_stage > m_xcross.s_stage + 20.0
    assert m_multi.composite_liner_score > m_xcross.composite_liner_score + 5.0

    # 验证多母题特征在 Kipphi 1/16 拍线性烘焙下同样保持编译无关
    baked_multi = _bake_chart_to_linear_kipphi(multi_chart, duration_s)
    m_multi_baked = evaluate_liner_chart(baked_multi, difficulty=14.0, mert_features=mert)
    assert abs(m_multi.decor_angle_entropy - m_multi_baked.decor_angle_entropy) <= 0.05
    assert abs(m_multi.composite_liner_score - m_multi_baked.composite_liner_score) <= 2.5


def test_eval_v3_detects_prpr_missing_beat0_parent_track_and_ignores_valid_rpe_version() -> None:
    """Round-3 单测：精准拦截 RPEVersion==0 父线缺 0 拍引导轨黑屏，绝不误伤合法 RPEVersion>=100。"""
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 64.0
    mert = _build_structured_mert(bpm, total_beats)
    t0, t1 = _b16(0.0), _b16(total_beats + 4.0)

    base = _build_human_like_cinematic_chart(bpm, total_beats)
    cam = base.lines[0]

    # 1) 故障谱：rpe_version == 0 且 father=0 的 Layer-1 move_x 从第 20 拍（~8.57s）才开始，且带虚拟 alpha/speed
    late_l1 = EventLayer(
        layer_index=1,
        move_x=(
            EventKeyframe(
                start_time=_b16(20.0), end_time=_b16(24.0), start=0.0, end=60.0, easing_type=8
            ),
            EventKeyframe(start_time=_b16(24.0), end_time=t1, start=60.0, end=0.0, easing_type=5),
        ),
        alpha=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
        speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
    )
    broken_cam = cam.model_copy(update={"event_layers": (*cam.event_layers, late_l1)})
    broken_chart = base.model_copy(
        update={
            "meta": base.meta.model_copy(update={"rpe_version": 0}),
            "lines": (broken_cam, *base.lines[1:]),
        },
    )

    # 2) 修复谱：在 Layer-1 move_x 补齐 [0, 0] 零拍引导帧
    fixed_l1 = late_l1.model_copy(
        update={
            "move_x": (
                EventKeyframe(
                    start_time=_b16(0.0), end_time=_b16(0.0), start=0.0, end=0.0, easing_type=1
                ),
                *late_l1.move_x,
            ),
        },
    )
    fixed_cam = cam.model_copy(update={"event_layers": (*cam.event_layers, fixed_l1)})
    fixed_chart = base.model_copy(
        update={
            "meta": base.meta.model_copy(update={"rpe_version": 0}),
            "lines": (fixed_cam, *base.lines[1:]),
        },
    )

    # 3) 合法真实 RPEVersion=140 谱：同样晚起 Layer-1 但属于合法 RPE 格式，绝不误罚
    rpe140_chart = broken_chart.model_copy(
        update={"meta": broken_chart.meta.model_copy(update={"rpe_version": 140})},
    )

    m_broken = evaluate_liner_chart(broken_chart, difficulty=14.0, mert_features=mert)
    m_fixed = evaluate_liner_chart(fixed_chart, difficulty=14.0, mert_features=mert)
    m_rpe140 = evaluate_liner_chart(rpe140_chart, difficulty=14.0, mert_features=mert)

    assert m_broken.prpr_early_track_gap_s > 6.0
    assert m_broken.feasibility_gate < 0.20
    assert m_broken.composite_liner_score < 0.25 * m_fixed.composite_liner_score
    assert m_fixed.prpr_early_track_gap_s == 0.0
    assert m_fixed.feasibility_gate >= 0.95
    assert m_rpe140.prpr_early_track_gap_s == 0.0
    assert m_rpe140.feasibility_gate >= 0.95


def _build_multiline_layout_chart(
    bpm: tuple[BpmPoint, ...],
    total_beats: float,
    bar_specs: list[tuple[float, float, float]],
    *,
    pos_x_scale: float = 110.0,
) -> PhigrosChart:
    """构造指定多线几何布局 + 多朝向旋转装饰线的合成测试谱（用于检验多线识读歧义门控）。"""
    duration_s = float(tau_to_seconds(total_beats, bpm))
    t0, t1 = _b16(0.0), _b16(total_beats + 4.0)
    work_lines: list[JudgeLine] = []
    for lid, (bx, by, brot) in enumerate(bar_specs):
        w_my: list[EventKeyframe] = []
        for beat_i in range(0, int(total_beats), 4):
            bs, bm, be = _b16(float(beat_i)), _b16(beat_i + 2.0), _b16(beat_i + 4.0)
            w_my.extend(
                (
                    EventKeyframe(
                        start_time=bs, end_time=bm, start=by, end=by + 18.0, easing_type=8
                    ),
                    EventKeyframe(
                        start_time=bm, end_time=be, start=by + 18.0, end=by, easing_type=5
                    ),
                ),
            )
        work_lines.append(
            JudgeLine(
                line_id=lid,
                name=f"LayoutWork{lid}",
                father=-1,
                event_layers=(
                    EventLayer(
                        move_x=(EventKeyframe(start_time=t0, end_time=t1, start=bx, end=bx),),
                        move_y=tuple(w_my),
                        rotate=(EventKeyframe(start_time=t0, end_time=t1, start=brot, end=brot),),
                        alpha=(
                            EventKeyframe(
                                start_time=t0,
                                end_time=t1,
                                start=RPE_ALPHA_MAX,
                                end=RPE_ALPHA_MAX,
                            ),
                        ),
                        speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
                    ),
                ),
            ),
        )

    shift = len(work_lines)
    motif_angles = (0.0, 90.0, 45.0, 135.0, 22.0, 112.0, 68.0, 158.0)
    decor_lines: list[JudgeLine] = []
    for d_idx in range(2):
        d_mx, d_my, d_rot, d_al = [], [], [], []
        for step, beat_i in enumerate(range(0, int(total_beats), 2)):
            bs, b_mid, be = _b16(float(beat_i)), _b16(beat_i + 1.25), _b16(beat_i + 2.0)
            ang0 = motif_angles[(step + 3 * d_idx) % len(motif_angles)]
            ang1 = ang0 + (40.0 if d_idx == 0 else -40.0) if step % 2 == 0 else ang0
            rad = math.radians(ang0)
            nx, ny = -math.sin(rad), math.cos(rad)
            sgn = 1.0 if d_idx == 0 else -1.0
            d_mx.extend(
                (
                    EventKeyframe(
                        start_time=bs,
                        end_time=b_mid,
                        start=sgn * 40.0 * nx,
                        end=sgn * 250.0 * nx,
                        easing_type=8,
                    ),
                    EventKeyframe(
                        start_time=b_mid,
                        end_time=be,
                        start=sgn * 250.0 * nx,
                        end=sgn * 250.0 * nx,
                        easing_type=1,
                    ),
                ),
            )
            d_my.extend(
                (
                    EventKeyframe(
                        start_time=bs,
                        end_time=b_mid,
                        start=sgn * 40.0 * ny,
                        end=sgn * 250.0 * ny,
                        easing_type=8,
                    ),
                    EventKeyframe(
                        start_time=b_mid,
                        end_time=be,
                        start=sgn * 250.0 * ny,
                        end=sgn * 250.0 * ny,
                        easing_type=1,
                    ),
                ),
            )
            d_rot.extend(
                (
                    EventKeyframe(
                        start_time=bs, end_time=b_mid, start=ang0, end=ang1, easing_type=8
                    ),
                    EventKeyframe(
                        start_time=b_mid, end_time=be, start=ang1, end=ang1, easing_type=1
                    ),
                ),
            )
            d_al.extend(
                (
                    EventKeyframe(
                        start_time=bs, end_time=b_mid, start=200.0, end=0.0, easing_type=5
                    ),
                    EventKeyframe(start_time=b_mid, end_time=be, start=0.0, end=0.0, easing_type=1),
                ),
            )
        decor_lines.append(
            JudgeLine(
                line_id=shift + d_idx,
                name=f"LayoutDecor{d_idx}",
                father=-1,
                event_layers=(
                    EventLayer(
                        move_x=tuple(d_mx),
                        move_y=tuple(d_my),
                        rotate=tuple(d_rot),
                        alpha=tuple(d_al),
                        speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
                    ),
                ),
            ),
        )

    n_bars = len(bar_specs)
    notes = [
        PhigrosNote(
            line_id=idx % n_bars,
            t=float(tau_to_seconds(2.0 + 0.5 * idx, bpm)),
            type=NoteType.TAP,
            position_x=float(((idx % 5) - 2) * pos_x_scale),
            side=Side.FRONT,
            speed=1.0,
        )
        for idx in range(int(total_beats * 2 - 4))
    ]
    return PhigrosChart(
        source=ChartSource(chart_id=740, format=ChartFormat.RPE),
        meta=ChartMeta(chart_time_s=duration_s, rpe_version=140),
        bpm_points=bpm,
        lines=(*work_lines, *decor_lines),
        notes=tuple(notes),
    )


def test_eval_v3_penalizes_multiline_scissor_and_ray_crossing_vs_clean_layouts() -> None:
    """Round-4 单测：中央 3 线锐角剪刀叉与进近射线穿线被严厉惩罚，经典高对比双线布局与同位叠线零误罚。"""
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 64.0
    duration_s = float(tau_to_seconds(total_beats, bpm))
    mert = _build_structured_mert(bpm, total_beats)

    # (a) 灾难构型：3 条高亮中央锐角剪刀叉（-15°/+5°/+25°，间距 ~80–160 px，同时交替下落音符）
    scissor_chart = _build_multiline_layout_chart(
        bpm,
        total_beats,
        [(-70.0, -180.0, -15.0), (0.0, -100.0, 5.0), (70.0, -20.0, 25.0)],
        pos_x_scale=60.0,
    )
    # (b1) 清洁经典构型：Cradle-V（±340, -190, ±24°，RPE 顺时针正角下法向内收，射线零穿线）
    cradle_chart = _build_multiline_layout_chart(
        bpm,
        total_beats,
        [(-340.0, -190.0, 24.0), (340.0, -190.0, -24.0)],
        pos_x_scale=80.0,
    )
    # (b2) 清洁经典构型：Top-Bottom Opposing（y=-290, 0° + y=+290, 180°，间距 580px > 225px）
    opposing_chart = _build_multiline_layout_chart(
        bpm,
        total_beats,
        [(0.0, -290.0, 0.0), (0.0, 290.0, 180.0)],
        pos_x_scale=100.0,
    )
    # (b3) 清洁经典构型：Orthogonal L（y=-290, 0° + x=+460, -90°，RPE 顺时针下法向朝左无穿线）
    ortho_chart = _build_multiline_layout_chart(
        bpm,
        total_beats,
        [(0.0, -290.0, 0.0), (460.0, 0.0, -90.0)],
        pos_x_scale=80.0,
    )
    # (c) 同位多流速辅助叠线免疫：4 条工作线两两重合在 Cradle-V 同一物理位置（<=4°, <=8px）
    coinc_chart = _build_multiline_layout_chart(
        bpm,
        total_beats,
        [
            (-340.0, -190.0, 24.0),
            (-340.0, -198.0, 26.0),
            (340.0, -190.0, -24.0),
            (340.0, -198.0, -26.0),
        ],
        pos_x_scale=80.0,
    )

    m_scis = evaluate_liner_chart(scissor_chart, difficulty=14.0, mert_features=mert)
    m_cradle = evaluate_liner_chart(cradle_chart, difficulty=14.0, mert_features=mert)
    m_opp = evaluate_liner_chart(opposing_chart, difficulty=14.0, mert_features=mert)
    m_ortho = evaluate_liner_chart(ortho_chart, difficulty=14.0, mert_features=mert)
    m_coinc = evaluate_liner_chart(coinc_chart, difficulty=14.0, mert_features=mert)

    # 3 线中央锐角剪刀叉必须触发高近程穿线率、高三线并发率与高剪刀叉占比，并重挫门控与总分
    assert m_scis.note_ray_cross_close_aw >= 0.25
    assert m_scis.simult_note_bars_ge3_frac >= 0.75
    assert m_scis.multiline_close_scissor_frac >= 0.75
    assert m_scis.feasibility_gate < 0.35

    # 全部 3 种经典清洁双线布局均保持零近程射线穿线与零剪刀叉歧义
    for clean_m in (m_cradle, m_opp, m_ortho):
        assert clean_m.note_ray_cross_close_aw == 0.0
        assert clean_m.note_ray_cross_close_bw == 0.0
        assert clean_m.simult_note_bars_ge3_frac == 0.0
        assert clean_m.multiline_close_scissor_frac == 0.0

    assert m_cradle.feasibility_gate >= 0.95
    assert m_cradle.composite_liner_score > m_scis.composite_liner_score + 20.0

    # 同位多流速辅助叠线（4 原始线 -> 2 物理线）不触发穿线、不触发 >=3 并发线、不触发剪刀叉
    assert m_coinc.note_ray_cross_close_aw == 0.0
    assert m_coinc.note_ray_cross_close_bw == 0.0
    assert m_coinc.simult_note_bars_ge3_frac == 0.0
    assert m_coinc.multiline_close_scissor_frac == 0.0
    assert m_coinc.feasibility_gate >= 0.95

    # Kipphi 1/16 拍线性烘焙下多线识读指标与总分保持编译无关
    baked_scis = _bake_chart_to_linear_kipphi(scissor_chart, duration_s)
    m_scis_baked = evaluate_liner_chart(baked_scis, difficulty=14.0, mert_features=mert)
    assert abs(m_scis.note_ray_cross_close_aw - m_scis_baked.note_ray_cross_close_aw) <= 0.03
    assert abs(m_scis.composite_liner_score - m_scis_baked.composite_liner_score) <= 2.5


def _build_peripheral_ext_lines(
    base_lid: int,
    total_beats: float,
) -> list[JudgeLine]:
    """构造 2 条边缘短 scaleX=0.025、0.54s 短脉冲、L↔R 交替呼应的着色扩展装饰线。"""
    t0, t1 = _b16(0.0), _b16(total_beats + 4.0)
    lines: list[JudgeLine] = []
    for idx, x_pos in enumerate((-540.0, 540.0)):
        a_kfs: list[EventKeyframe] = []
        # 左侧在 4, 12, 20... 拍闪 1.25 拍 (~0.54s)；右侧晚 2 拍 (~0.86s) 呼应
        offset_b = 4.0 if idx == 0 else 6.0
        cur_b = 0.0
        b_s = offset_b
        while b_s + 1.5 < total_beats:
            if b_s > cur_b:
                a_kfs.append(
                    EventKeyframe(
                        start_time=_b16(cur_b),
                        end_time=_b16(b_s),
                        start=0.0,
                        end=0.0,
                        easing_type=1,
                    ),
                )
            a_kfs.append(
                EventKeyframe(
                    start_time=_b16(b_s),
                    end_time=_b16(b_s + 1.25),
                    start=190.0,
                    end=0.0,
                    easing_type=5,
                ),
            )
            cur_b = b_s + 1.25
            b_s += 8.0
        a_kfs.append(
            EventKeyframe(start_time=_b16(cur_b), end_time=t1, start=0.0, end=0.0, easing_type=1),
        )
        lines.append(
            JudgeLine(
                line_id=base_lid + idx,
                name=f"ExtPeriphAccent{idx}",
                father=-1,
                event_layers=(
                    EventLayer(
                        move_x=(EventKeyframe(start_time=t0, end_time=t1, start=x_pos, end=x_pos),),
                        move_y=(EventKeyframe(start_time=t0, end_time=t1, start=310.0, end=310.0),),
                        rotate=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                        alpha=tuple(a_kfs),
                        speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
                    ),
                ),
                extended=ExtendedLayer(
                    scale_x=[EventKeyframe(start_time=t0, end_time=t1, start=0.025, end=0.025)],
                    color=[
                        EventKeyframe(
                            start_time=t0,
                            end_time=t1,
                            start=(110, 210, 255),
                            end=(110, 210, 255),
                        ),
                    ],
                ),
            ),
        )
    return lines


def _build_center_hex_ext_lines(base_lid: int, total_beats: float) -> list[JudgeLine]:
    """构造 6 条盘踞屏幕中央 (0, 0) 的常驻着色六边形扩展装饰线（scaleX=0.05，严重遮挡打击区）。"""
    t0, t1 = _b16(0.0), _b16(total_beats + 4.0)
    lines: list[JudgeLine] = []
    radius = 120.0
    for k in range(6):
        ang_deg = float(k * 60)
        rad = math.radians(ang_deg)
        cx = radius * math.cos(rad)
        cy = radius * math.sin(rad)
        rot_cw = 90.0 - ang_deg
        lines.append(
            JudgeLine(
                line_id=base_lid + k,
                name=f"CenterHex{k}",
                father=-1,
                event_layers=(
                    EventLayer(
                        move_x=(EventKeyframe(start_time=t0, end_time=t1, start=cx, end=cx),),
                        move_y=(EventKeyframe(start_time=t0, end_time=t1, start=cy, end=cy),),
                        rotate=(
                            EventKeyframe(start_time=t0, end_time=t1, start=rot_cw, end=rot_cw),
                        ),
                        alpha=(EventKeyframe(start_time=t0, end_time=t1, start=200.0, end=200.0),),
                        speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
                    ),
                ),
                extended=ExtendedLayer(
                    scale_x=[EventKeyframe(start_time=t0, end_time=t1, start=0.05, end=0.05)],
                    color=[
                        EventKeyframe(
                            start_time=t0,
                            end_time=t1,
                            start=(255, 80, 120),
                            end=(255, 80, 120),
                        ),
                    ],
                ),
            ),
        )
    return lines


def test_eval_v3_extended_craft_bonus_rewards_peripheral_brief_antiphonal_and_blocks_center_hex() -> (
    None
):
    """Round-5 单测：纯经典谱 0 扣分；边缘短脉冲对称扩展轨获 (0, +3] 封顶加分；中央着色六边形 0 加分且受遮挡惩罚。"""
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 64.0
    duration_s = float(tau_to_seconds(total_beats, bpm))
    mert = _build_structured_mert(bpm, total_beats)

    classic_chart = _build_human_like_cinematic_chart(bpm, total_beats)
    base_n = len(classic_chart.lines)
    ext_periph_chart = classic_chart.model_copy(
        update={"lines": (*classic_chart.lines, *_build_peripheral_ext_lines(base_n, total_beats))},
    )
    center_hex_chart = classic_chart.model_copy(
        update={"lines": (*classic_chart.lines, *_build_center_hex_ext_lines(base_n, total_beats))},
    )

    m_classic = evaluate_liner_chart(classic_chart, difficulty=14.0, mert_features=mert)
    m_ext = evaluate_liner_chart(ext_periph_chart, difficulty=14.0, mert_features=mert)
    m_hex = evaluate_liner_chart(center_hex_chart, difficulty=14.0, mert_features=mert)

    # 1) 纯经典谱绝无扩展轨惩罚
    assert not m_classic.has_extended_decor
    assert m_classic.extended_craft_bonus == 0.0

    # 2) 边缘短脉冲 L↔R 呼应扩展叠加：零中心遮挡膨胀 + 获 (0, +3] 封顶加分 + 抗 Kipphi 烘焙
    assert m_ext.has_extended_decor
    assert m_ext.ext_peripheral_frac >= 0.95
    assert m_ext.ext_short_pulse_frac >= 0.95
    assert m_ext.ext_antiphonal_sym >= 0.95
    assert 2.0 <= m_ext.extended_craft_bonus <= 3.0
    assert m_ext.clut_mean <= m_classic.clut_mean + 0.05
    delta_ext = m_ext.composite_liner_score - m_classic.composite_liner_score
    assert 0.0 < delta_ext <= 3.0

    baked_ext = _bake_chart_to_linear_kipphi(ext_periph_chart, duration_s)
    m_ext_baked = evaluate_liner_chart(baked_ext, difficulty=14.0, mert_features=mert)
    assert abs(m_ext.composite_liner_score - m_ext_baked.composite_liner_score) <= 2.5

    # 3) 中央巨型着色六边形：零扩展加分 + 真实计入中央打击区遮挡 + 综合分明显下跌
    assert m_hex.has_extended_decor
    assert m_hex.ext_peripheral_frac <= 0.15
    assert m_hex.extended_craft_bonus == 0.0
    assert m_hex.clut_mean > m_classic.clut_mean + 4.5
    assert m_hex.composite_liner_score < m_classic.composite_liner_score - 15.0


def test_eval_v3_finite_scalex_peripheral_ticks_avoid_clutter_and_parallel_bar_false_positives() -> (
    None
):
    """Round-5 单测：边缘有限短 scaleX 刻度不误触中心遮挡与平行栏杆堆叠；同位全长无限线则被精准拦截。"""
    bpm = (BpmPoint(time_beats=0.0, bpm=140.0),)
    total_beats = 64.0
    mert = _build_structured_mert(bpm, total_beats)
    t0, t1 = _b16(0.0), _b16(total_beats + 4.0)

    classic_chart = _build_human_like_cinematic_chart(bpm, total_beats)
    base_n = len(classic_chart.lines)
    tick_positions = [
        (-220.0, 275.0),
        (-220.0, 320.0),
        (-220.0, 365.0),
        (220.0, 275.0),
        (220.0, 320.0),
        (220.0, 365.0),
    ]

    def _make_ticks(scale_x_val: float | None) -> list[JudgeLine]:
        ext = (
            ExtendedLayer(
                scale_x=[
                    EventKeyframe(start_time=t0, end_time=t1, start=scale_x_val, end=scale_x_val)
                ],
            )
            if scale_x_val is not None
            else ExtendedLayer()
        )
        return [
            JudgeLine(
                line_id=base_n + idx,
                name=f"EdgeTick{idx}",
                father=-1,
                event_layers=(
                    EventLayer(
                        move_x=(EventKeyframe(start_time=t0, end_time=t1, start=tx, end=tx),),
                        move_y=(EventKeyframe(start_time=t0, end_time=t1, start=ty, end=ty),),
                        rotate=(EventKeyframe(start_time=t0, end_time=t1, start=0.0, end=0.0),),
                        alpha=(EventKeyframe(start_time=t0, end_time=t1, start=235.0, end=235.0),),
                        speed=(EventKeyframe(start_time=t0, end_time=t1, start=10.0, end=10.0),),
                    ),
                ),
                extended=ext,
            )
            for idx, (tx, ty) in enumerate(tick_positions)
        ]

    finite_ticks_chart = classic_chart.model_copy(
        update={"lines": (*classic_chart.lines, *_make_ticks(0.025))},
    )
    infinite_bars_chart = classic_chart.model_copy(
        update={"lines": (*classic_chart.lines, *_make_ticks(None))},
    )

    m_classic = evaluate_liner_chart(classic_chart, difficulty=14.0, mert_features=mert)
    m_ticks = evaluate_liner_chart(finite_ticks_chart, difficulty=14.0, mert_features=mert)
    m_inf = evaluate_liner_chart(infinite_bars_chart, difficulty=14.0, mert_features=mert)

    # 有限短 scaleX=0.025 (半长 101px) 上天区刻度不触碰中心打击盒，绝不误判为中央遮挡或平行栏杆
    assert m_ticks.clut_mean <= m_classic.clut_mean + 0.05
    assert m_ticks.parallel_bright_ge4_frac <= 0.10
    # 相同锚点若去掉 scaleX 变成经典全长横线，则中心遮挡增加且同向高亮栏杆立刻被精准抓出
    assert m_inf.clut_mean > m_classic.clut_mean + 1.5
    assert m_inf.parallel_bright_ge4_frac >= 0.85
    assert m_ticks.composite_liner_score > m_inf.composite_liner_score + 20.0
