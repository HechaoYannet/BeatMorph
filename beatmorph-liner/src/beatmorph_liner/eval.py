"""编译器无关、真实人类数据锚定的制线评测体系（LinerEval v3）。

核心设计（彻底消除 LinerEval v2 的 Goodhart 循环刷分与编译器敏感性）：
1. **0 附加白送分的乘法可玩性与可读性门控（``feasibility_gate`` in ``[0.02, 1.0]``）**：
   剥离 ``is_fake`` 后的合法率、可计保留率、运动学可达性、安全流速带 ``[4.5, 18.5]``、
   朝向可读性（``frac_ceil`` / ``frac_side`` 过载门控）、工作线硬切频次与打击角速度仅作纯乘法门控，
   **零白送基础分**；``s_ergonomics`` 仅保留为旧版诊断读数，不加和进总分；
2. **四大正交编译无关物理支柱（每项 ``0–100``，全部基于 20 Hz ``ST-JEField``，零原始 JSON 缓动/宏规则奖励）**：
   - ``s_sync``：真实秒 20 Hz 音画瞬态因果与曲式锁相（无音频时诚实回退至结构对比与自复现，绝不白送 100 分）；
   - ``s_kinematics``：工作线持续编排与速度包络非线性工艺（``art_duty``、``G8``/``G6`` 速度包络形状、
     平滑度、低硬切与克制偏离，100% 免疫 Kipphi 1/16 拍线性烘焙）；
   - ``s_stage``：4-DOF 虚拟摄像机相干度、**倒 U 黄金带打击区遮挡纪律**（最优 ``[0.8, 2.8]``，``>4.0`` 与
     ``clut_ge4_frac > 0.35`` 陡峭衰减）与**灰雾壁纸重罚**（严惩 ``murky_decor_frac > 0.65`` 与
     ``murky_clut_mean > 1.65``）；
   - ``s_manifold``：在真实 Phira 高水平人类谱面上离线拟合的 **4-Center Diag-PPCA-GMM** 流形真实度
     （纯 NumPy 推理，零 sklearn 导入；同时兼容现代运镜 Ranked 派与克制高同步经典派，重罚 OOD 屏保与死单线）；
3. **乘法几何瓶颈聚合（``composite_liner_score`` in ``[0, 100]``）**：
   任一支柱发生灾难性崩盘均触发瓶颈拖垮，杜绝单维刷分掩盖整体退化。
"""

from __future__ import annotations

import functools
import json
import math
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    RPE_ALPHA_MAX,
    RPE_EVENT_TAIL_BEATS,
    PhigrosChart,
    PhigrosNote,
    track_value,
)
from beatmorph.data.audio_align_qc import note_onset_envelope, onset_envelope_from_waveform
from beatmorph.decoder.events import (
    DecodedEvent,
    approach_speed_required_lines,
    point_is_kinematically_playable,
    scorable_note_mask,
)
from beatmorph.decoder.postprocess.legality import check_chart
from beatmorph.eval.matching import search_phase_offset
from beatmorph.eval.protocol import GENELIVE_TOLERANCE_S, PhaseSearchConfig
from beatmorph.field.grid import seconds_to_tau, tau_to_seconds
from beatmorph_liner.audio_tokens import mert_novelty_flux
from beatmorph_liner.dsl import ChoreographyProgram
from beatmorph_liner.st_jefield import extract_st_jefield
from beatmorph_liner.symmetry import analyze_chart_symmetry

_ERGONOMIC_SPEED_MIN: float = 4.5
_ERGONOMIC_SPEED_MAX: float = 18.5
_DEFAULT_LINE_SPEED: float = 10.0
_ANG_VEL_WINDOW_S: float = 0.10
_FAR_TAIL_DELTA_BEATS: float = 100.0
_TARGET_NPS_SLOPE: float = 0.55
_TARGET_NPS_OFFSET: float = 2.2
_TARGET_NPS_FLOOR: float = 0.8
_MAX_EXACT_KIN_CHECK_NOTES: int = 250
_PRPR_EARLY_TRACK_BEAT_TOL: float = 0.5
_PRPR_NOTE_COVER_MARGIN_S: float = 0.05
_REFERENCE_ASSET_PATH: Path = Path(__file__).resolve().parent / "assets" / "eval_v3_reference.json"


@dataclass(frozen=True, slots=True)
class LinerEvalMetrics:
    """单张谱面的量化评测读数（LinerEval v3，100% 向后兼容 v1/v2 全部字段）。"""

    # 维度一：下游制谱协同与音画节拍对齐
    n_notes: int
    nps: float
    target_nps: float
    density_calibration_ratio: float
    vs_human_count_ratio: float | None
    onset_peak_corr: float
    onset_align_lag_ms: float
    vs_human_onset_f1_50ms: float | None

    # 维度二：可玩性、合法性与人体工学识读度
    is_legal: bool
    scorable_retention_rate: float
    kinematic_playable_rate: float
    ergonomic_speed_in_band_rate: float
    hit_angular_vel_p95_deg_s: float

    # 维度三：多线协同路由与音乐结构响应度
    working_line_count: int
    effective_active_lines: float
    section_motion_contrast: float
    vibration_zero_drift_ok: bool
    vibration_pulse_count: int

    # 维度四：舞台表演群对称度与视觉避让
    decor_line_count: int
    decor_windowed_symmetry_rate: float
    ducking_attenuation_ratio: float

    # 综合制线质量分（LinerEval v3 乘法瓶颈聚合，0-100）
    composite_liner_score: float

    # v2 兼容字段（保留命名与语义，s_ergonomics 仅作诊断读数不白送加分）
    effective_duration_s: float = 0.0
    s_ergonomics: float = 0.0
    s_kinematics: float = 0.0
    s_structure: float = 0.0
    s_stage: float = 0.0
    feasibility_gate: float = 1.0
    macro_excursion_score: float = 0.0
    easing_palette_count: int = 0
    temporal_motif_recurrence_rate: float = 0.0
    stage_ensemble_symmetry_rate: float = 0.0

    # LinerEval v3 新增编译无关物理支柱与核心诊断字段
    eval_version: str = "v3"
    s_sync: float = 0.0
    s_manifold: float = 0.0
    gmm_log_density: float = 0.0
    cam_r2_mean: float = 0.0
    cam_r2_p90: float = 0.0
    art_duty: float = 0.0
    gest_g8_sweep_frac: float = 0.0
    gest_nonlinear_frac: float = 0.0
    clut_mean: float = 0.0
    clut_ge4_frac: float = 0.0
    murky_decor_frac: float = 0.0
    murky_clut_mean: float = 0.0
    neg_space_frac: float = 0.0
    playable_cuts_per_min: float = 0.0
    frac_ceil: float = 0.0
    frac_side: float = 0.0
    decor_onset_corr: float = 0.0
    flash_onset_corr: float = 0.0
    rho_audio_stage_mot: float = 0.0
    sec_shift_lift: float = 1.0
    twin_stage_sim: float = 0.0
    parallel_bright_ge4_frac: float = 0.0
    parallel_bright_max_mean: float = 0.0
    idle_bright_work_frac: float = 0.0
    decor_angle_entropy: float = 0.0
    decor_rot_gesture_frac: float = 0.0
    prpr_early_track_gap_s: float = 0.0
    note_ray_cross_close_aw: float = 0.0
    note_ray_cross_close_bw: float = 0.0
    simult_note_bars_ge3_frac: float = 0.0
    multiline_close_scissor_frac: float = 0.0
    decor_section_variety: float = 0.0
    has_extended_decor: bool = False
    ext_peripheral_frac: float = 0.0
    ext_short_pulse_frac: float = 0.0
    ext_antiphonal_sym: float = 0.0
    extended_craft_bonus: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """转为 JSON 友好字典。"""
        return asdict(self)


@functools.lru_cache(maxsize=1)
def _load_v3_reference_assets() -> dict[str, Any]:
    """惰性加载在真实 Phira 人类谱面上离线标定的多中心 PPCA-GMM 参考参数。"""
    raw = json.loads(_REFERENCE_ASSET_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "gmm_full" not in raw or "gmm_no_audio" not in raw:
        raise ValueError(f"损坏的 LinerEval v3 参考资产：{_REFERENCE_ASSET_PATH}")
    return raw


def _clip01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def target_nps_for_difficulty(difficulty: float) -> float:
    """由难度定数映射经验目标每秒音符密度（NPS）。"""
    return max(_TARGET_NPS_FLOOR, _TARGET_NPS_SLOPE * float(difficulty) - _TARGET_NPS_OFFSET)


def resolve_active_duration_s(
    chart: PhigrosChart,
    *,
    waveform: NDArray[np.floating[Any]] | None = None,
    sample_rate: int | None = None,
    mert_features: NDArray[np.floating[Any]] | None = None,
) -> float:
    """解析谱面真实音频/可玩活跃时长（秒），免疫损坏的 ``META.chartTime`` 膨胀。"""
    non_fake_end_s = max(
        (float(n.t) + float(n.hold_time) for n in chart.notes if not n.is_fake),
        default=0.0,
    )
    note_horizon_s = (non_fake_end_s + 2.0) if non_fake_end_s > 0.0 else 0.0

    audio_dur_s = 0.0
    if waveform is not None and sample_rate is not None and sample_rate > 0 and waveform.size > 0:
        audio_dur_s = float(waveform.size) / float(sample_rate)
    elif mert_features is not None and mert_features.size > 0:
        audio_dur_s = float(mert_features.shape[0]) / float(MERT_FRAME_RATE_HZ)

    meta_dur_s = float(chart.duration_s())
    if audio_dur_s > 1.0:
        if note_horizon_s > 2.0:
            return max(1.0, min(audio_dur_s, max(note_horizon_s, 0.5 * audio_dur_s)))
        return max(1.0, audio_dur_s)

    if note_horizon_s > 2.0 and (
        meta_dur_s <= 1.0 or meta_dur_s > max(note_horizon_s * 1.25 + 5.0, note_horizon_s + 30.0)
    ):
        return note_horizon_s
    return max(1.0, meta_dur_s if meta_dur_s > 1.0 else note_horizon_s)


def _chart_to_decoded_events(
    chart: PhigrosChart, *, scorable_only: bool = True
) -> list[DecodedEvent]:
    mask = (
        scorable_note_mask(chart, strict_positive_alpha=False)
        if scorable_only
        else [True] * len(chart.notes)
    )
    events: list[DecodedEvent] = []
    for note, ok in zip(chart.notes, mask, strict=True):
        if not ok:
            continue
        events.append(
            DecodedEvent(
                t_s=float(note.t),
                line_id=int(note.line_id),
                position_x=float(note.position_x),
                side=note.side,
                note_type=note.type,
                hold_time_s=float(note.hold_time),
                is_fake=bool(note.is_fake),
                confidence=1.0,
            ),
        )
    return events


def _onset_corr(
    play_chart: PhigrosChart,
    *,
    waveform: NDArray[np.floating[Any]] | None,
    sample_rate: int | None,
    mert_features: NDArray[np.floating[Any]] | None,
    offset_s: float,
) -> tuple[float, float]:
    audio_env: NDArray[np.float64] | None = None
    if waveform is not None and sample_rate is not None and sample_rate > 0 and waveform.size > 0:
        audio_env = onset_envelope_from_waveform(waveform, int(sample_rate))
    elif mert_features is not None and mert_features.size > 0:
        audio_env = mert_novelty_flux(mert_features)
    if audio_env is None or audio_env.size < 16:
        return 0.0, 0.0

    chart_env, n_onsets = note_onset_envelope(
        play_chart,
        int(audio_env.size),
        offset_s=float(offset_s),
    )
    if n_onsets < 4 or float(np.std(audio_env)) < 1e-8 or float(np.std(chart_env)) < 1e-8:
        return 0.0, 0.0

    max_lag_frames = max(1, round(0.25 * float(MERT_FRAME_RATE_HZ)))
    n = min(int(audio_env.size), int(chart_env.size))
    a = audio_env[:n]
    c = chart_env[:n]
    best_corr = -1.0
    best_lag = 0
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        if lag >= 0:
            a_s, c_s = a[lag:], c[: n - lag]
        else:
            sh = -lag
            a_s, c_s = a[: n - sh], c[sh:]
        corr = float(np.dot(a_s, c_s)) / float(max(1, int(a_s.size)))
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    lag_ms = 1000.0 * float(best_lag) / float(MERT_FRAME_RATE_HZ)
    return round(max(0.0, best_corr), 4), round(lag_ms, 2)


def _human_onset_f1(
    play_chart: PhigrosChart, reference_chart: PhigrosChart | None
) -> tuple[float | None, float | None]:
    if reference_chart is None or not reference_chart.notes:
        return None, None
    ref_play = reference_chart.model_copy(
        update={"notes": [n for n in reference_chart.notes if not n.is_fake]},
    )
    pred_ev = _chart_to_decoded_events(play_chart, scorable_only=True)
    gold_ev = _chart_to_decoded_events(ref_play, scorable_only=True)
    if not gold_ev:
        return None, None
    count_ratio = round(float(len(pred_ev)) / float(len(gold_ev)), 4)
    if not pred_ev:
        return 0.0, count_ratio
    outcome = search_phase_offset(
        pred_ev,
        gold_ev,
        tolerance_s=GENELIVE_TOLERANCE_S,
        search=PhaseSearchConfig(enabled=True, range_s=0.080, step_s=0.005),
    )
    return round(float(outcome.f1_after), 4), count_ratio


def _effective_active_lines(notes: Sequence[PhigrosNote]) -> float:
    counts = Counter(int(n.line_id) for n in notes)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    entropy = 0.0
    for cnt in counts.values():
        p = cnt / total
        if p > 0.0:
            entropy -= p * math.log(p)
    return round(math.exp(entropy), 4)


def _check_vibration_layer(chart: PhigrosChart, work_ids: Sequence[int]) -> tuple[bool, int]:
    max_finite_beat = 0.0
    pulse_count = 0
    for lid in work_ids:
        if not 0 <= lid < len(chart.lines):
            continue
        line = chart.lines[lid]
        if len(line.event_layers) <= 1:
            continue
        vib = line.event_layers[1]
        for track_name in ("move_x", "move_y", "rotate"):
            for kf in getattr(vib, track_name):
                et = kf.end_time.to_beats()
                if et < RPE_EVENT_TAIL_BEATS:
                    max_finite_beat = max(max_finite_beat, et)
                    pulse_count += 1
    far_beat = max_finite_beat + _FAR_TAIL_DELTA_BEATS
    for lid in work_ids:
        if not 0 <= lid < len(chart.lines):
            continue
        line = chart.lines[lid]
        if len(line.event_layers) <= 1:
            continue
        vib = line.event_layers[1]
        for track_name in ("move_x", "move_y", "rotate"):
            kfs = getattr(vib, track_name)
            if kfs and abs(track_value(kfs, far_beat, 0.0)) > 1e-4:
                return False, pulse_count
    return True, pulse_count


def _discover_line_roles(
    chart: PhigrosChart,
    scorable_notes: Sequence[PhigrosNote],
) -> tuple[Counter[int], list[int], set[int], list[int], list[int]]:
    """按实际可计音符与父线链内容自动划分角色，彻底杜绝 ``[:n]`` 硬切片错位。"""
    note_counts = Counter(int(n.line_id) for n in scorable_notes)
    work_ids = sorted(note_counts.keys())
    driver_ids: set[int] = set()
    for lid in work_ids:
        if 0 <= lid < len(chart.lines):
            for anc in chart.lines[lid].ancestry(chart)[1:]:
                driver_ids.add(anc.line_id)
    non_ui_ids = [idx for idx, line in enumerate(chart.lines) if line.attach_ui is None]
    show_ids = [idx for idx in non_ui_ids if idx not in note_counts and idx not in driver_ids]
    return note_counts, work_ids, driver_ids, non_ui_ids, show_ids


def _count_easing_palette_diagnostic(chart: PhigrosChart) -> int:
    """仅作遗留诊断字段统计，绝不参与 LinerEval v3 评分（保证 100% 编译器无关）。"""
    families: set[int] = set()
    for line in chart.lines:
        for layer in line.event_layers[:1]:
            for track_name in ("move_x", "move_y", "rotate"):
                for kf in getattr(layer, track_name):
                    if kf.end_time.to_beats() < RPE_EVENT_TAIL_BEATS and (
                        kf.easing_type != 1 or kf.bezier
                    ):
                        families.add(99 if kf.bezier else int(kf.easing_type))
    return len(families)


def _ergonomics_from_world_tracks(
    play_chart: PhigrosChart,
    scorable_notes: Sequence[PhigrosNote],
    tracks: NDArray[np.float64],
    taus: NDArray[np.float64],
) -> tuple[float, float, float, NDArray[np.float64]]:
    """复用 20 Hz 世界轨计算运动学可达率、安全流速带命中率与打击瞬间 P95 角速度。"""
    n_notes = len(scorable_notes)
    if n_notes == 0 or taus.size < 2 or tracks.shape[0] == 0:
        return 0.0, 0.0, 0.0, np.zeros(0, dtype=np.float64)

    speed_req = approach_speed_required_lines(play_chart, strict_positive_alpha=False)
    has_spd_line = [any(bool(ly.speed) for ly in ln.event_layers) for ln in play_chart.lines]
    note_hb = np.array(
        [float(seconds_to_tau(float(n.t), play_chart.bpm_points)) for n in scorable_notes],
        dtype=np.float64,
    )
    rot_deg = tracks[:, :, 2]

    # 小于等于 250 音符全量精检；超长高密谱采用确定性均匀抽样兼顾精度与抗烘焙耗时
    if n_notes <= _MAX_EXACT_KIN_CHECK_NOTES:
        kin_indices: set[int] = set(range(n_notes))
    else:
        kin_indices = set(
            np.rint(np.linspace(0, n_notes - 1, _MAX_EXACT_KIN_CHECK_NOTES)).astype(int).tolist(),
        )

    kin_ok = 0
    kin_checked = 0
    spd_ok = 0
    ang_vels: list[float] = []
    for idx, note in enumerate(scorable_notes):
        lid = int(note.line_id)
        if idx in kin_indices:
            kin_checked += 1
            if point_is_kinematically_playable(
                play_chart,
                line_id=lid,
                t_s=float(note.t),
                position_x=float(note.position_x),
                speed_required_lines=speed_req,
            ):
                kin_ok += 1

        raw_sp = (
            float(np.interp(note_hb[idx], taus, tracks[lid, :, 4]))
            if has_spd_line[lid]
            else _DEFAULT_LINE_SPEED
        )
        eff_spd = abs(raw_sp) * float(note.speed)
        if _ERGONOMIC_SPEED_MIN <= eff_spd <= _ERGONOMIC_SPEED_MAX:
            spd_ok += 1

        t_n = float(note.t)
        t_lo = max(0.0, t_n - _ANG_VEL_WINDOW_S)
        t_hi = t_n + _ANG_VEL_WINDOW_S
        b0 = float(seconds_to_tau(t_lo, play_chart.bpm_points))
        b1 = float(seconds_to_tau(t_hi, play_chart.bpm_points))
        rh = float(np.interp(note_hb[idx], taus, rot_deg[lid]))
        r0 = float(np.interp(b0, taus, rot_deg[lid]))
        r1 = float(np.interp(b1, taus, rot_deg[lid]))
        v_post = abs(r1 - rh) / max(1e-4, t_hi - t_n)
        v_pre = abs(rh - r0) / max(1e-4, t_n - t_lo) if (t_n - t_lo) > 1e-3 else v_post
        ang_vels.append(min(v_pre, v_post))

    ang_vels.sort()
    p95_idx = min(n_notes - 1, round(0.95 * (n_notes - 1)))
    return (
        round(kin_ok / float(max(1, kin_checked)), 4),
        round(spd_ok / float(n_notes), 4),
        round(ang_vels[p95_idx], 2),
        note_hb,
    )


def _compute_ducking_ratio(
    show_ids: Sequence[int],
    tracks: NDArray[np.float64],
    taus: NDArray[np.float64],
    note_hb: NDArray[np.float64],
) -> float:
    if not show_ids or note_hb.size == 0 or taus.size == 0:
        return 1.0
    show_alpha = np.mean(
        np.clip(tracks[list(show_ids), :, 3], 0.0, RPE_ALPHA_MAX) / RPE_ALPHA_MAX,
        axis=0,
    )
    win_half = 2.0
    counts = np.asarray(
        [int(np.sum((note_hb >= t - win_half) & (note_hb < t + win_half))) for t in taus],
        dtype=np.float64,
    )
    active_song = (taus >= float(np.min(note_hb))) & (taus <= float(np.max(note_hb)))
    nonzero_decor = (show_alpha > 0.02) & active_song
    if not np.any(nonzero_decor):
        return 1.0
    pos_counts = counts[nonzero_decor & (counts > 0)]
    if pos_counts.size < 2:
        return 1.0
    q75 = float(np.quantile(pos_counts, 0.75))
    q25 = float(np.quantile(pos_counts, 0.25))
    high_mask = nonzero_decor & (counts >= q75) & (counts > 0)
    low_mask = nonzero_decor & (counts <= q25)
    if not (np.any(high_mask) and np.any(low_mask)):
        return 1.0
    return round(
        float(np.mean(show_alpha[high_mask])) / max(1e-4, float(np.mean(show_alpha[low_mask]))),
        4,
    )


def _diagnostic_ergonomics_25(
    *,
    n_scorable: int,
    n_violations: int,
    scorable_retention: float,
    kin_rate: float,
    spd_rate: float,
    ang_p95: float,
    density_ratio: float,
    onset_corr: float,
    has_audio_ref: bool,
) -> float:
    """保留 v2 风格 0-25 人体工学诊断读数（仅供向后兼容检查，绝不加和进 v3 综合分）。"""
    if n_scorable <= 0:
        return 0.0
    legal_fit = math.exp(-35.0 * (float(n_violations) / float(max(1, n_scorable))))
    ang_comfort = max(0.0, min(1.0, (420.0 - max(45.0, ang_p95)) / 375.0))
    dens_fit = max(0.0, 1.0 - min(1.0, abs(math.log2(max(density_ratio, 1e-3))) / 1.5))
    align_fit = min(1.0, onset_corr / 0.38) if has_audio_ref else 0.5
    score = (
        4.5 * legal_fit
        + 3.5 * scorable_retention
        + 5.0 * kin_rate
        + 4.0 * spd_rate
        + 3.0 * ang_comfort
        + 5.0 * (0.45 * dens_fit + 0.55 * align_fit)
    )
    return round(score, 2)


def _father_max_late_gap_s(
    chart: PhigrosChart,
    parent_line_id: int,
    first_note_t: float,
) -> float:
    if not 0 <= parent_line_id < len(chart.lines):
        return 0.0
    worst = 0.0
    for layer in chart.lines[parent_line_id].event_layers:
        for track_name in ("move_x", "move_y", "rotate"):
            kfs = getattr(layer, track_name)
            if not kfs:
                continue
            min_beat = min(kf.start_time.to_beats() for kf in kfs)
            if min_beat > _PRPR_EARLY_TRACK_BEAT_TOL:
                gap_s = float(tau_to_seconds(min_beat, chart.bpm_points))
                if first_note_t < gap_s - _PRPR_NOTE_COVER_MARGIN_S:
                    worst = max(worst, gap_s)
    return worst


def _compute_prpr_early_track_gap_s(
    chart: PhigrosChart,
    scorable_notes: Sequence[PhigrosNote],
) -> float:
    """检测 Phira prpr 引擎下 RPEVersion==0 父线缺少 0 拍引导轨导致的开局黑屏时长（秒）。

    1,000 张真实 Phira 人类谱面实证表明全部真谱满足 ``rpe_version >= 105``，因此仅当
    ``rpe_version == 0`` 且携带（或驱动）可计音符的 ``father`` 父线存在首关键帧晚于 ``0.5`` 拍的
    非空 ``move_x``/``move_y``/``rotate`` 轨道、并在缺口区间内确有可计音符时才报告缺口时长。
    """
    if int(chart.meta.rpe_version) != 0 or not scorable_notes:
        return 0.0

    referenced_fathers = {
        anc.line_id
        for line in chart.lines
        if line.attach_ui is None and line.father >= 0
        for anc in line.ancestry(chart)[1:]
    }
    if not referenced_fathers:
        return 0.0

    father_earliest_note: dict[int, float] = {}
    for note in scorable_notes:
        lid = int(note.line_id)
        if not 0 <= lid < len(chart.lines):
            continue
        t_n = float(note.t)
        for anc in chart.lines[lid].ancestry(chart):
            if anc.line_id in referenced_fathers:
                prev = father_earliest_note.get(anc.line_id)
                if prev is None or t_n < prev:
                    father_earliest_note[anc.line_id] = t_n

    worst_gap_s = max(
        (_father_max_late_gap_s(chart, fid, t0) for fid, t0 in father_earliest_note.items()),
        default=0.0,
    )
    return round(worst_gap_s, 3)


def _multiline_sightread_gate(features: dict[str, float]) -> float:
    """多线同屏识读清晰度纯乘法门控（锚定于 calib_fit ranked_gold p95，光滑单调不增）。"""
    ray_aw = float(features.get("note_ray_cross_close_aw", 0.0))
    ray_bw = float(features.get("note_ray_cross_close_bw", 0.0))
    ge3_f = float(features.get("simult_note_bars_ge3_frac", 0.0))
    scis_f = float(features.get("multiline_close_scissor_frac", 0.0))
    aw_g = 0.35 + 0.65 * math.exp(-5.5 * (max(0.0, ray_aw - 0.035) ** 1.15))
    bw_g = 0.65 + 0.35 * math.exp(-3.5 * (max(0.0, ray_bw - 0.085) ** 1.15))
    ge3_g = 0.55 + 0.45 * math.exp(-3.2 * (max(0.0, ge3_f - 0.11) ** 1.15))
    scis_g = 0.40 + 0.60 * math.exp(-3.8 * (max(0.0, scis_f - 0.025) ** 1.15))
    return aw_g * bw_g * ge3_g * scis_g


def _compute_feasibility_gate(
    *,
    n_scorable: int,
    n_violations: int,
    scorable_retention: float,
    kin_rate: float,
    spd_rate: float,
    ang_p95: float,
    features: dict[str, float],
    prpr_early_track_gap_s: float = 0.0,
) -> float:
    """0 附加白送分的纯乘法可玩性与可读性门控（严格落在 ``[0.02, 1.0]``）。"""
    if n_scorable <= 0:
        return 0.02
    viol_rate = float(n_violations) / float(max(1, n_scorable))
    legal_g = math.exp(-14.0 * max(0.0, viol_rate - 0.0015))
    ret_g = min(1.0, max(0.0, scorable_retention) / 0.98) ** 1.5
    kin_eff = min(1.0, max(0.0, kin_rate) / 0.95)
    kin_g = 0.05 + 0.95 * (kin_eff**1.8)
    spd_eff = min(1.0, max(0.0, spd_rate) / 0.95)
    spd_g = 0.15 + 0.85 * (spd_eff**1.3)

    f_ceil = float(features.get("frac_ceil", 0.0))
    f_side = float(features.get("frac_side", 0.0))
    ex_orient = (
        max(0.0, f_ceil - 0.18) / 0.22
        + max(0.0, f_side - 0.22) / 0.24
        + 0.45 * max(0.0, f_ceil + f_side - 0.30) / 0.25
    )
    orient_g = 0.25 + 0.75 * math.exp(-0.90 * (ex_orient**1.35))

    cuts_pm = float(features.get("playable_cuts_per_min", 0.0))
    cuts_g = 0.70 + 0.30 * math.exp(-max(0.0, cuts_pm - 32.0) / 35.0)
    ang_g = 0.72 + 0.28 * math.exp(-max(0.0, ang_p95 - 240.0) / 300.0)
    prpr_g = (
        1.0
        if prpr_early_track_gap_s <= 0.5
        else (0.03 + 0.97 * math.exp(-0.30 * (prpr_early_track_gap_s - 0.5)))
    )
    sightread_g = _multiline_sightread_gate(features)
    raw_gate = legal_g * ret_g * kin_g * spd_g * orient_g * cuts_g * ang_g * prpr_g * sightread_g
    return float(min(1.0, max(0.02, raw_gate)))


def _score_sync_v3(
    features: dict[str, float],
    *,
    has_audio_flux: bool,
    has_audio_ssm: bool,
) -> float:
    """支柱一：20 Hz 音画瞬态因果与乐句结构（0-100，无音频时诚实回退且封顶 75）。"""
    art_duty = float(features.get("art_duty", 0.0))
    play_gpm = float(features.get("play_gestures_per_min", 0.0))
    choreo_act = _clip01(
        max(
            art_duty / 0.42,
            min(1.0, play_gpm / 35.0) * (0.25 + 0.75 * _clip01(art_duty / 0.25)),
        ),
    )

    if not has_audio_flux:
        c_con = _clip01((float(features.get("stage_mot_contrast_ratio", 1.0)) - 1.25) / 3.0)
        c_innov = _clip01((float(features.get("stage_innovation", 0.0)) - 1.0) / 2.0)
        c_rec = _clip01(float(features.get("choreo_self_recurrence", 0.0)) / 0.55)
        c_var = 0.5 * _clip01(float(features.get("decor_mot_contrast", 0.0)) / 1.5) + 0.5 * _clip01(
            float(features.get("play_mot_contrast", 0.0)) / 1.0,
        )
        return 75.0 * choreo_act * (0.30 * c_con + 0.25 * c_innov + 0.25 * c_rec + 0.20 * c_var)

    n_gest = float(features.get("n_gestures_total", 0.0))
    c_decor = _clip01(float(features.get("decor_onset_corr", 0.0)) / 0.14)
    c_flash = _clip01(float(features.get("flash_onset_corr", 0.0)) / 0.16)
    c_play = _clip01(float(features.get("play_onset_corr", 0.0)) / 0.09)
    c_gz = (
        _clip01((float(features.get("gest_start_onset_z", 0.0)) - 0.58) / 0.35)
        if n_gest >= 8.0
        else 0.0
    )
    c_asym = (
        _clip01((float(features.get("gest_easeout_onset_asym", 0.0)) + 0.01) / 0.18)
        if float(features.get("gest_easeout_decay_frac", 0.0)) > 0.02
        else 0.0
    )
    transient = min(
        1.0,
        0.36 * c_decor + 0.36 * c_flash + 0.08 * c_play + 0.12 * c_gz + 0.08 * c_asym,
    )

    c_rho = _clip01((float(features.get("rho_audio_stage_mot", 0.0)) + 0.02) / 0.30)
    if has_audio_ssm:
        c_sec = _clip01((float(features.get("sec_shift_lift", 1.0)) - 1.0) / 0.50)
        c_twin = _clip01((float(features.get("twin_stage_sim", 0.0)) + 0.02) / 0.28)
        macro = min(1.0, 0.42 * c_rho + 0.29 * c_sec + 0.29 * c_twin)
    else:
        macro = c_rho

    c_note = _clip01(float(features.get("note_onset_corr", 0.0)) / 0.32)
    soft_or = 1.0 - (1.0 - 0.92 * transient) * (1.0 - 0.88 * macro)
    coupled = 0.68 * soft_or + 0.32 * (0.60 * transient + 0.40 * macro)
    return 100.0 * _clip01(coupled * (0.30 + 0.70 * c_note) * (0.08 + 0.92 * choreo_act))


def _score_kinematics_v3(features: dict[str, float]) -> float:
    """支柱二：工作线持续编排与速度包络非线性工艺（0-100，100% 抗 Kipphi 烘焙）。"""
    art_duty = float(features.get("art_duty", 0.0))
    gpm = float(features.get("gestures_per_min", 0.0))
    k_art = _clip01(art_duty / 0.82)
    k_g8 = _clip01(float(features.get("gest_g8_sweep_frac", 0.0)) / 0.22)
    k_eoei = _clip01(
        (
            float(features.get("gest_easeout_decay_frac", 0.0))
            + 0.7 * float(features.get("gest_easein_build_frac", 0.0))
        )
        / 0.44,
    )
    k_nl = _clip01((float(features.get("gest_nonlinear_frac", 0.0)) - 0.40) / 0.50)
    k_g6 = _clip01(float(features.get("gest_g6_breath_frac", 0.0)) / 0.34)
    k_craft = _clip01(gpm / 45.0) * (0.38 * k_g8 + 0.27 * k_eoei + 0.20 * k_nl + 0.15 * k_g6)

    k_pose = _clip01(float(features.get("pose_bins_per_min", 0.0)) / 60.0)
    k_ho = _clip01(float(features.get("handoff_per_min", 0.0)) / 10.5)
    k_multi = _clip01(float(features.get("multi_play_frac", 0.0)) / 0.38)
    k_flow = 0.45 * k_pose + 0.35 * k_ho + 0.20 * k_multi

    k_smooth = _clip01(float(features.get("gest_smoothness_play", 0.0)) / 0.40)
    motion_gate = _clip01((0.60 * k_art + 0.40 * k_pose) / 0.35)

    p_dev = float(features.get("play_pose_dev_mean", 0.0))
    cuts_pm = float(features.get("playable_cuts_per_min", 0.0))
    k_restraint = 0.35 + 0.65 * math.exp(-1.4 * (max(0.0, p_dev - 0.55) ** 1.4))
    k_cut_clean = 0.65 + 0.35 * math.exp(-max(0.0, cuts_pm - 4.0) / 15.0)
    work_active_cap = 0.08 + 0.92 * _clip01((0.72 * k_art + 0.28 * k_pose) / 0.42)

    return (
        100.0
        * k_restraint
        * k_cut_clean
        * work_active_cap
        * (0.38 * k_art + 0.32 * k_craft + 0.20 * k_flow + 0.10 * k_smooth * motion_gate)
    )


def _stage_visual_clean_and_motif(features: dict[str, float]) -> tuple[float, float]:
    """计算倒 U 遮挡、灰雾重罚、平行高亮栏杆堆叠及装饰朝向单调性的联合视觉洁净度因子。"""
    clut = float(features.get("clut_mean", 0.0))
    clut_ge4 = float(features.get("clut_ge4_frac", 0.0))
    murky_f = float(features.get("murky_decor_frac", 0.0))
    murky_c = float(features.get("murky_clut_mean", 0.0))
    murky_w = _clip01(murky_f / 0.55)

    if clut < 0.8:
        clut_gold = 0.35 + 0.65 * (clut / 0.8)
    elif clut <= 2.8:
        clut_gold = 1.0
    elif clut <= 4.0:
        clut_gold = math.exp(-0.14 * ((clut - 2.8) ** 1.4))
    else:
        base_4 = math.exp(-0.14 * (1.2**1.4))
        floor_c = 0.26 * (1.0 - 0.75 * murky_w)
        slope = 0.22 + 0.45 * murky_w
        clut_gold = floor_c + (base_4 - floor_c) * math.exp(-slope * ((clut - 4.0) ** 1.25))

    ge4_pen = 0.35 + 0.65 * math.exp(
        -1.7 * (max(0.0, clut_ge4 - 0.35) ** 1.3) * (0.40 + 0.90 * murky_w),
    )
    murky_f_pen = 0.30 + 0.70 * math.exp(-5.0 * (max(0.0, murky_f - 0.65) ** 1.2))
    murky_c_pen = 0.28 + 0.72 * math.exp(-0.90 * (max(0.0, murky_c - 1.65) ** 1.25))

    # 同向高亮平行线堆叠与空载常亮工作线惩罚（起点严格锚定于屏幕内异位 Ranked p98 之上，98% 真神谱零扣分）
    par_ge4 = float(features.get("parallel_bright_ge4_frac", 0.0))
    par_max = float(features.get("parallel_bright_max_mean", 0.0))
    idle_bw = float(features.get("idle_bright_work_frac", 0.0))
    par_ge4_pen = 0.25 + 0.75 * math.exp(-3.2 * (max(0.0, par_ge4 - 0.18) ** 1.25))
    par_max_pen = 0.30 + 0.70 * math.exp(-0.95 * (max(0.0, par_max - 2.35) ** 1.25))
    idle_bw_pen = 0.50 + 0.50 * math.exp(-4.2 * (max(0.0, idle_bw - 0.70) ** 1.15))
    stack_clean = par_ge4_pen * par_max_pen * idle_bw_pen

    # 装饰线朝向多样性、旋转手势丰富度与跨乐段演化多样性（遏制 100% 静态固定角 X 交叉与重复模板刷分）
    d_ent = _clip01(float(features.get("decor_angle_entropy", 0.0)) / 0.65)
    d_rot = _clip01(float(features.get("decor_rot_gesture_frac", 0.0)) / 0.26)
    d_var = _clip01(float(features.get("decor_section_variety", 0.0)) / 0.75)
    st_motif = 0.50 * d_ent + 0.25 * d_rot + 0.25 * d_var
    decor_gpm = float(features.get("decor_gestures_per_min", 0.0))
    decor_reliance = _clip01((decor_gpm - 15.0) / 45.0)
    mono_def = _clip01((0.52 - st_motif) / 0.52)
    motif_clean = 1.0 - 0.52 * decor_reliance * (mono_def**1.15)
    return clut_gold * ge4_pen * murky_f_pen * murky_c_pen * stack_clean * motif_clean, st_motif


def _score_stage_v3(features: dict[str, float]) -> float:
    """支柱三：4-DOF 虚拟摄像机运镜、倒 U 黄金带遮挡纪律、平行堆叠与朝向多样性（0-100）。"""
    cam_m = float(features.get("cam_r2_mean", 0.0))
    cam_p90 = float(features.get("cam_r2_p90", 0.0))
    st_cam = min(1.0, 0.65 * _clip01(cam_m / 0.38) + 0.35 * _clip01(cam_p90 / 0.70))

    dmot = float(features.get("decor_mot_mean", 0.0))
    if dmot <= 1.10:
        st_dmot_lvl = _clip01(dmot / 1.10)
    elif dmot <= 2.40:
        st_dmot_lvl = 1.0
    else:
        st_dmot_lvl = math.exp(-0.55 * (dmot - 2.40))
    st_dmot_con = _clip01(float(features.get("decor_mot_contrast", 0.0)) / 1.65)
    st_sym = _clip01(float(features.get("sym_cont_mean", 0.0)) / 0.36)
    st_alpha = _clip01((float(features.get("alpha_contrast_mean", 0.0)) + 0.30) / 0.50)

    neg_sp = float(features.get("neg_space_frac", 0.0))
    if 0.05 <= neg_sp <= 0.36:
        st_breath = 1.0
    elif neg_sp < 0.05:
        st_breath = 0.75 + 0.25 * (neg_sp / 0.05)
    else:
        st_breath = max(0.05, math.exp(-3.4 * ((neg_sp - 0.36) ** 1.3)))

    visual_clean, st_motif = _stage_visual_clean_and_motif(features)
    content = (
        0.30 * st_cam
        + 0.14 * st_dmot_lvl
        + 0.12 * st_dmot_con
        + 0.12 * st_motif
        + 0.09 * st_sym
        + 0.11 * st_alpha
        + 0.12 * st_breath
    )
    stage_active = _clip01((st_cam + st_dmot_lvl + st_dmot_con + st_sym) / 0.80)
    return 100.0 * visual_clean * content * (0.12 + 0.88 * stage_active)


def _score_manifold_v3(
    features: dict[str, float],
    *,
    has_audio_flux: bool,
) -> tuple[float, float]:
    """支柱四：纯 NumPy 多中心 Diag-PPCA-GMM 人类流形真实度（0-100，零 sklearn 导入）。"""
    ref = _load_v3_reference_assets()
    bundle: dict[str, Any] = ref["gmm_full"] if has_audio_flux else ref["gmm_no_audio"]
    names: list[str] = bundle["feature_names"]
    x = np.array([float(features.get(k, 0.0)) for k in names], dtype=np.float64)
    center = np.asarray(bundle["scaler_center"], dtype=np.float64)
    scale = np.asarray(bundle["scaler_scale"], dtype=np.float64)
    clip_lo = -float(bundle["score_clip"])
    clip_hi = np.asarray(
        bundle.get("score_clip_hi", [float(bundle["score_clip"])] * len(names)),
        dtype=np.float64,
    )
    z = np.clip((x - center) / scale, clip_lo, clip_hi)

    pca_mean = np.asarray(bundle["pca_mean"], dtype=np.float64)
    comps = np.asarray(bundle["pca_components"], dtype=np.float64)
    z_c = z - pca_mean
    p = comps @ z_c
    orth_sq = float(np.sum((z_c - comps.T @ p) ** 2))

    d_orth = float(bundle["d_orth"])
    s2 = float(bundle["sigma2_orth"])
    ll_orth = -0.5 * (d_orth * math.log(2.0 * math.pi * s2) + orth_sq / s2)

    log_w = np.asarray(bundle["gmm_log_weights"], dtype=np.float64)
    means = np.asarray(bundle["gmm_means"], dtype=np.float64)
    inv_vars = np.asarray(bundle["gmm_inv_vars"], dtype=np.float64)
    log_nc = np.asarray(bundle["gmm_log_norm_consts"], dtype=np.float64)

    diff = p[None, :] - means
    maha2 = np.sum(diff * diff * inv_vars, axis=1)
    comp_lls = log_w + log_nc - 0.5 * maha2
    m_max = float(np.max(comp_lls))
    ll_total = float(m_max + math.log(float(np.sum(np.exp(comp_lls - m_max)))) + ll_orth)

    anchor = float(bundle["ll_ref_anchor"])
    ref_scale = max(1e-6, float(bundle["ll_ref_scale"]))
    deficit = max(0.0, anchor - ll_total) / ref_scale
    score = 100.0 * math.exp(-0.42 * (deficit**1.05))
    if not has_audio_flux:
        score = min(85.0, score)
    return float(min(100.0, max(0.0, score))), ll_total


def _compute_extended_craft_bonus(
    features: dict[str, float],
    *,
    feasibility_gate: float,
) -> float:
    """严格无扣分的扩展轨工艺封顶加分项（[0.0, +3.0]；纯经典谱恒为 0.0 零惩罚）。"""
    if float(features.get("has_extended_decor", 0.0)) < 0.5:
        return 0.0
    p_periph = _clip01((float(features.get("ext_peripheral_frac", 0.0)) - 0.35) / 0.55)
    p_brief = _clip01(float(features.get("ext_short_pulse_frac", 0.0)) / 0.70)
    p_sym = _clip01(float(features.get("ext_antiphonal_sym", 0.0)) / 0.45)
    craft_q = (p_periph**1.3) * (0.55 * p_brief + 0.45 * p_sym) * (0.25 + 0.75 * p_brief)
    return 3.0 * feasibility_gate * craft_q


def _fuse_v3_composite(
    *,
    feasibility_gate: float,
    s_sync: float,
    s_kinematics: float,
    s_stage: float,
    s_manifold: float,
    extended_craft_bonus: float = 0.0,
) -> float:
    """乘法几何均值 × 灾难性弱板瓶颈融合 + 可选无扣分扩展轨加分（0-100，零白送基础分）。"""
    eps = 0.005
    p_sync = max(eps, s_sync / 100.0)
    p_kin = max(eps, s_kinematics / 100.0)
    p_stage = max(eps, s_stage / 100.0)
    p_man = max(eps, s_manifold / 100.0)

    g_craft = (p_sync**0.28) * (p_kin**0.36) * (p_stage**0.36)
    g_total = (g_craft**0.72) * (p_man**0.28)
    weakest_eff = min(1.0, min(p_sync, p_kin, p_stage, p_man) / 0.42)
    bottleneck = 0.35 + 0.65 * (weakest_eff**0.80)
    base_score = 100.0 * feasibility_gate * g_total * bottleneck
    return round(min(100.0, max(0.0, base_score + max(0.0, extended_craft_bonus))), 2)


def evaluate_liner_chart(
    chart: PhigrosChart,
    *,
    difficulty: float,
    working_line_count: int | None = None,
    program: ChoreographyProgram | None = None,
    waveform: NDArray[np.floating[Any]] | None = None,
    sample_rate: int | None = None,
    mert_features: NDArray[np.floating[Any]] | None = None,
    reference_chart: PhigrosChart | None = None,
    offset_s: float | None = None,
) -> LinerEvalMetrics:
    """对任意谱面执行 LinerEval v3 编译器无关、无循环量化评测。"""
    del working_line_count, program  # 严禁先验角色/DSL 泄漏，完全由世界系渲染场驱动

    eff_offset_s = (float(chart.meta.offset_ms) / 1000.0) if offset_s is None else float(offset_s)
    dur_s = resolve_active_duration_s(
        chart,
        waveform=waveform,
        sample_rate=sample_rate,
        mert_features=mert_features,
    )

    non_fake_notes = [n for n in chart.notes if not n.is_fake]
    play_chart = chart.model_copy(update={"notes": non_fake_notes})
    mask = scorable_note_mask(play_chart, strict_positive_alpha=False)
    scorable_notes = [n for n, ok in zip(play_chart.notes, mask, strict=True) if ok]
    n_scorable = len(scorable_notes)
    scorable_retention = (
        round(float(n_scorable) / float(len(non_fake_notes)), 4) if non_fake_notes else 0.0
    )

    nps = round(float(n_scorable) / dur_s, 4)
    tgt_nps = round(target_nps_for_difficulty(float(difficulty)), 4)
    density_ratio = round(nps / max(1e-4, tgt_nps), 4)

    has_audio = (waveform is not None and sample_rate is not None and waveform.size > 0) or (
        mert_features is not None and mert_features.size > 0
    )
    onset_corr, onset_lag_ms = _onset_corr(
        play_chart,
        waveform=waveform,
        sample_rate=sample_rate,
        mert_features=mert_features,
        offset_s=eff_offset_s,
    )
    human_f1, vs_human_ratio = _human_onset_f1(play_chart, reference_chart)
    legal_rep = check_chart(play_chart)

    # 一次性提取 20 Hz 编译无关 ST-JEField 与世界系轨迹
    st = extract_st_jefield(
        chart,
        dur_s,
        waveform=waveform,
        sample_rate=sample_rate,
        mert_features=mert_features,
        offset_s=eff_offset_s,
    )
    feat = st.features

    _note_counts, work_ids, _driver_ids, _non_ui_ids, show_ids = _discover_line_roles(
        chart,
        scorable_notes,
    )
    kin_rate, spd_rate, ang_p95, note_hb = _ergonomics_from_world_tracks(
        play_chart,
        scorable_notes,
        st.world_tracks,
        st.taus,
    )
    eff_lines = _effective_active_lines(scorable_notes)
    vib_ok, vib_pulses = _check_vibration_layer(chart, work_ids)
    duck_ratio = _compute_ducking_ratio(show_ids, st.world_tracks, st.taus, note_hb)

    # 遗留诊断字段（不参与 v3 评分计算，保证零 Goodhart 与 100% 编译器无关）
    sym_rep = analyze_chart_symmetry(chart, max_duration_s=dur_s)
    decor_sym_rate = (
        round(sym_rep.decor_windowed_grouped_lines / float(sym_rep.decor_lines), 4)
        if sym_rep.decor_lines > 0
        else 0.0
    )
    s_ergo_diag = _diagnostic_ergonomics_25(
        n_scorable=n_scorable,
        n_violations=len(legal_rep.violations),
        scorable_retention=scorable_retention,
        kin_rate=kin_rate,
        spd_rate=spd_rate,
        ang_p95=ang_p95,
        density_ratio=density_ratio,
        onset_corr=onset_corr,
        has_audio_ref=has_audio,
    )

    prpr_gap_s = _compute_prpr_early_track_gap_s(chart, scorable_notes)
    gate = _compute_feasibility_gate(
        n_scorable=n_scorable,
        n_violations=len(legal_rep.violations),
        scorable_retention=scorable_retention,
        kin_rate=kin_rate,
        spd_rate=spd_rate,
        ang_p95=ang_p95,
        features=feat,
        prpr_early_track_gap_s=prpr_gap_s,
    )
    s_sync = _score_sync_v3(feat, has_audio_flux=st.has_audio_flux, has_audio_ssm=st.has_audio_ssm)
    s_kin = _score_kinematics_v3(feat)
    s_stage = _score_stage_v3(feat)
    s_man, gmm_ll = _score_manifold_v3(feat, has_audio_flux=st.has_audio_flux)
    ext_bonus = _compute_extended_craft_bonus(feat, feasibility_gate=gate)
    composite = _fuse_v3_composite(
        feasibility_gate=gate,
        s_sync=s_sync,
        s_kinematics=s_kin,
        s_stage=s_stage,
        s_manifold=s_man,
        extended_craft_bonus=ext_bonus,
    )

    recur_val = (
        float(feat.get("twin_stage_sim", 0.0))
        if st.has_audio_ssm
        else float(feat.get("choreo_self_recurrence", 0.0))
    )

    return LinerEvalMetrics(
        n_notes=n_scorable,
        nps=nps,
        target_nps=tgt_nps,
        density_calibration_ratio=density_ratio,
        vs_human_count_ratio=vs_human_ratio,
        onset_peak_corr=onset_corr,
        onset_align_lag_ms=onset_lag_ms,
        vs_human_onset_f1_50ms=human_f1,
        is_legal=legal_rep.is_legal,
        scorable_retention_rate=scorable_retention,
        kinematic_playable_rate=kin_rate,
        ergonomic_speed_in_band_rate=spd_rate,
        hit_angular_vel_p95_deg_s=ang_p95,
        working_line_count=len(work_ids),
        effective_active_lines=eff_lines,
        section_motion_contrast=round(float(feat.get("stage_mot_contrast_ratio", 1.0)), 4),
        vibration_zero_drift_ok=vib_ok,
        vibration_pulse_count=vib_pulses,
        decor_line_count=len(show_ids),
        decor_windowed_symmetry_rate=decor_sym_rate,
        ducking_attenuation_ratio=duck_ratio,
        composite_liner_score=composite,
        effective_duration_s=round(dur_s, 2),
        s_ergonomics=s_ergo_diag,
        s_kinematics=round(s_kin, 2),
        s_structure=round(s_sync, 2),
        s_stage=round(s_stage, 2),
        feasibility_gate=round(gate, 4),
        macro_excursion_score=round(float(feat.get("art_duty", 0.0)), 4),
        easing_palette_count=_count_easing_palette_diagnostic(chart),
        temporal_motif_recurrence_rate=round(recur_val, 4),
        stage_ensemble_symmetry_rate=round(float(feat.get("sym_cont_mean", 0.0)), 4),
        eval_version="v3",
        s_sync=round(s_sync, 2),
        s_manifold=round(s_man, 2),
        gmm_log_density=round(gmm_ll, 3),
        cam_r2_mean=round(float(feat.get("cam_r2_mean", 0.0)), 4),
        cam_r2_p90=round(float(feat.get("cam_r2_p90", 0.0)), 4),
        art_duty=round(float(feat.get("art_duty", 0.0)), 4),
        gest_g8_sweep_frac=round(float(feat.get("gest_g8_sweep_frac", 0.0)), 4),
        gest_nonlinear_frac=round(float(feat.get("gest_nonlinear_frac", 0.0)), 4),
        clut_mean=round(float(feat.get("clut_mean", 0.0)), 4),
        clut_ge4_frac=round(float(feat.get("clut_ge4_frac", 0.0)), 4),
        murky_decor_frac=round(float(feat.get("murky_decor_frac", 0.0)), 4),
        murky_clut_mean=round(float(feat.get("murky_clut_mean", 0.0)), 4),
        neg_space_frac=round(float(feat.get("neg_space_frac", 0.0)), 4),
        playable_cuts_per_min=round(float(feat.get("playable_cuts_per_min", 0.0)), 2),
        frac_ceil=round(float(feat.get("frac_ceil", 0.0)), 4),
        frac_side=round(float(feat.get("frac_side", 0.0)), 4),
        decor_onset_corr=round(float(feat.get("decor_onset_corr", 0.0)), 4),
        flash_onset_corr=round(float(feat.get("flash_onset_corr", 0.0)), 4),
        rho_audio_stage_mot=round(float(feat.get("rho_audio_stage_mot", 0.0)), 4),
        sec_shift_lift=round(float(feat.get("sec_shift_lift", 1.0)), 4),
        twin_stage_sim=round(float(feat.get("twin_stage_sim", 0.0)), 4),
        parallel_bright_ge4_frac=round(float(feat.get("parallel_bright_ge4_frac", 0.0)), 4),
        parallel_bright_max_mean=round(float(feat.get("parallel_bright_max_mean", 0.0)), 4),
        idle_bright_work_frac=round(float(feat.get("idle_bright_work_frac", 0.0)), 4),
        decor_angle_entropy=round(float(feat.get("decor_angle_entropy", 0.0)), 4),
        decor_rot_gesture_frac=round(float(feat.get("decor_rot_gesture_frac", 0.0)), 4),
        prpr_early_track_gap_s=prpr_gap_s,
        note_ray_cross_close_aw=round(float(feat.get("note_ray_cross_close_aw", 0.0)), 4),
        note_ray_cross_close_bw=round(float(feat.get("note_ray_cross_close_bw", 0.0)), 4),
        simult_note_bars_ge3_frac=round(float(feat.get("simult_note_bars_ge3_frac", 0.0)), 4),
        multiline_close_scissor_frac=round(
            float(feat.get("multiline_close_scissor_frac", 0.0)),
            4,
        ),
        decor_section_variety=round(float(feat.get("decor_section_variety", 0.0)), 4),
        has_extended_decor=bool(float(feat.get("has_extended_decor", 0.0)) >= 0.5),
        ext_peripheral_frac=round(float(feat.get("ext_peripheral_frac", 0.0)), 4),
        ext_short_pulse_frac=round(float(feat.get("ext_short_pulse_frac", 0.0)), 4),
        ext_antiphonal_sym=round(float(feat.get("ext_antiphonal_sym", 0.0)), 4),
        extended_craft_bonus=round(ext_bonus, 2),
    )


def summarize_benchmark(arms: dict[str, list[LinerEvalMetrics]]) -> dict[str, dict[str, float]]:
    """按评测臂汇总多首留出测试谱的各项均值与中位数。"""
    numeric_keys = (
        "n_notes",
        "nps",
        "density_calibration_ratio",
        "vs_human_count_ratio",
        "onset_peak_corr",
        "vs_human_onset_f1_50ms",
        "scorable_retention_rate",
        "kinematic_playable_rate",
        "ergonomic_speed_in_band_rate",
        "hit_angular_vel_p95_deg_s",
        "working_line_count",
        "effective_active_lines",
        "section_motion_contrast",
        "vibration_pulse_count",
        "decor_line_count",
        "decor_windowed_symmetry_rate",
        "ducking_attenuation_ratio",
        "s_ergonomics",
        "s_sync",
        "s_kinematics",
        "s_structure",
        "s_stage",
        "s_manifold",
        "gmm_log_density",
        "feasibility_gate",
        "macro_excursion_score",
        "temporal_motif_recurrence_rate",
        "stage_ensemble_symmetry_rate",
        "cam_r2_mean",
        "art_duty",
        "gest_g8_sweep_frac",
        "clut_mean",
        "murky_decor_frac",
        "murky_clut_mean",
        "decor_onset_corr",
        "flash_onset_corr",
        "rho_audio_stage_mot",
        "sec_shift_lift",
        "twin_stage_sim",
        "frac_ceil",
        "frac_side",
        "playable_cuts_per_min",
        "parallel_bright_ge4_frac",
        "parallel_bright_max_mean",
        "idle_bright_work_frac",
        "decor_angle_entropy",
        "decor_rot_gesture_frac",
        "prpr_early_track_gap_s",
        "note_ray_cross_close_aw",
        "note_ray_cross_close_bw",
        "simult_note_bars_ge3_frac",
        "multiline_close_scissor_frac",
        "decor_section_variety",
        "ext_peripheral_frac",
        "ext_short_pulse_frac",
        "ext_antiphonal_sym",
        "extended_craft_bonus",
        "composite_liner_score",
    )
    summary: dict[str, dict[str, float]] = {}
    for arm_name, items in arms.items():
        if not items:
            continue
        agg: dict[str, float] = {
            "n_songs": float(len(items)),
            "legal_rate": round(sum(1 for x in items if x.is_legal) / len(items), 4),
        }
        for key in numeric_keys:
            vals = [float(getattr(item, key)) for item in items if getattr(item, key) is not None]
            if vals:
                agg[f"{key}_mean"] = round(sum(vals) / len(vals), 4)
                agg[f"{key}_median"] = round(float(statistics.median(vals)), 4)
        summary[arm_name] = agg
    return summary


__all__ = [
    "LinerEvalMetrics",
    "evaluate_liner_chart",
    "resolve_active_duration_s",
    "summarize_benchmark",
    "target_nps_for_difficulty",
]
