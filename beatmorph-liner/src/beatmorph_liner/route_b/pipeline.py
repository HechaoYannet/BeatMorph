"""Route B v2 零先验端到端编排与谱面导出流水线。

流程：
1. 读取 75 Hz MERT 特征（`load_feature_cache_checked`），提取精确物理秒音频结构
   （`analyze_audio_structure`：4 Hz MERT + 20 Hz 瞬态包络 + SSM 边界 + 远距音频孪生）；
2. 调用冻结 Omni 导演（OpenAI 兼容 API）或确定性 MERT-SSM 导演产出 ``GlobalControlSheet``；
3. 全曲单次前向运行 ``RouteBChoreographer``（无滑窗）得到 4-DOF 虚拟摄像机、3 工作线与 `G8` 预测；
4. 编译 4 线 ``working_template``（Line 0 虚拟摄像机 + Lines 1..3 持续工作线，零漂移真实秒换算），
   调用主仓 Stage-1 ``MaskedFieldModel``（复用 ``DEFAULT_3K_CHECKPOINT``）在 Lines 1..3 上解码可玩音符；
5. 编译最终谱面（含 20 Hz 瞬态锁相 `G8` 急停消散扫线 + 外围框景 + 音符可见性保护 + 合法性后处理），
   支持一键导出 ``chart.json``、``control_sheet.json``、``route_b_meta.json`` 与可导入 Phira 的 ``.pez``。
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_WIDTH,
    BpmPoint,
    ChartMeta,
    LegalityReport,
    PhigrosChart,
    PhigrosNote,
    Side,
    above_from_side,
)
from beatmorph.core.logging import get_logger
from beatmorph.data.phira.export import PhiraExportReport, PhiraExportSpec, export_phira_package
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.decoder import (
    LegalityConfig,
    PeakConfig,
    chart_from_events,
    keep_scorable_notes,
    merge_reports,
    postprocess_events,
)
from beatmorph.field.grid import FieldGrid, seconds_to_tau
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
from beatmorph_liner.inference import DEFAULT_3K_CHECKPOINT, load_stage1_checkpoint
from beatmorph_liner.route_b.compiler import (
    DEFAULT_RPE_VERSION,
    STAGE_CRADLE_V,
    STAGE_ORTHO_L_LEFT,
    STAGE_ORTHO_L_RIGHT,
    CompiledRigStats,
    StageWindow,
    compile_final_chart,
    compile_working_rig,
    plan_stage_windows,
    rig_stats_to_dict,
)
from beatmorph_liner.route_b.decor_engine import build_default_v3_cues
from beatmorph_liner.route_b.model import RouteBChoreographer, RouteBModelConfig
from beatmorph_liner.route_b.omni_director import (
    OmniDirectorConfig,
    OpenAICompatOmniDirector,
    analyze_audio_structure,
    direct_from_mert_ssm,
)
from beatmorph_liner.route_b.rag_library import HumanMotifRagIndex
from beatmorph_liner.route_b.scene_ir import ChoreographyDirectorPlan
from beatmorph_liner.route_b.schema import (
    MAX_SEQ_STEPS,
    NUM_WORK_LINES,
    STEP_DT_S,
    AudioStructure,
    GlobalControlSheet,
    RouteBPrediction,
)

if TYPE_CHECKING:
    import torch

    from beatmorph.generation.model import MaskedFieldModel
    from beatmorph.infra.config.schema import TrainConfig

logger = get_logger("liner.route_b.pipeline")


@dataclass(frozen=True, slots=True)
class RouteBConfig:
    """Route B v2 端到端推理与导演控制配置。"""

    difficulty: float = 15.0
    style_preset: str = "balanced"
    bpm: float | None = None
    steps: int = 8
    method: str = "thinning"
    alpha: float = 1.0
    overlap_beats: int = 0
    seed: int = 0
    device: str = "cpu"
    precision: str | None = None
    style_ratios: tuple[float, float, float, float] | None = None
    max_events: int = MAX_DECODED_EVENTS
    name: str = "BeatMorph-RouteB-v2"
    composer: str = "Unknown"
    charter: str = "BeatMorph-RouteB-v2"
    max_duration_s: float | None = None
    director_config: OmniDirectorConfig | None = None
    use_v3_decor: bool = False
    enable_extended: bool = True
    user_prompt: str = ""
    rag_index_dir: Path | str | None = None


@dataclass(frozen=True, slots=True)
class RouteBGenerationResult:
    """Route B v2/v3 端到端生成全链路产物与物理遥测。"""

    control_sheet: GlobalControlSheet
    prediction: RouteBPrediction
    working_template: PhigrosChart
    stage1_chart: PhigrosChart
    final_chart: PhigrosChart
    report: LegalityReport
    rig_stats: CompiledRigStats
    tempo: TempoEstimate
    duration_s: float
    difficulty: float
    n_windows: int
    windows_done: int
    dropped_unscorable: int
    aborted: str | None
    elapsed_s: float
    decode_stats: dict[str, float]
    telemetry: dict[str, Any]
    structure: AudioStructure | None = None
    bpm_points: tuple[BpmPoint, ...] = ()
    director_plan: ChoreographyDirectorPlan | None = None
    decor_recompile_s: float | None = None


def load_route_b_checkpoint(
    checkpoint_path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> tuple[RouteBChoreographer, RouteBModelConfig, dict[str, Any]]:
    """安全载入 Route B v2 编排模型权重与结构配置。"""
    import torch

    path = Path(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg_dict = dict(payload.get("model_config", {}))
    cfg = RouteBModelConfig.from_dict(cfg_dict) if cfg_dict else RouteBModelConfig()
    model = RouteBChoreographer(cfg)
    model.load_state_dict(dict(payload["model_state"]), strict=True)
    model = model.to(torch.device(device)).eval()
    meta = dict(payload.get("meta", {}))
    return model, cfg, meta


def predict_choreography(
    choreo_model: RouteBChoreographer,
    mert_features: np.ndarray[Any, Any],
    *,
    duration_s: float | None = None,
    difficulty: float = 15.0,
    style_preset: str = "balanced",
    control_sheet: GlobalControlSheet | None = None,
    director_config: OmniDirectorConfig | None = None,
    device: str | torch.device = "cpu",
) -> tuple[GlobalControlSheet, RouteBPrediction, AudioStructure]:
    """从 75 Hz MERT 特征执行导演剧本规划与全曲稀疏注意力编排推理。"""
    structure = analyze_audio_structure(
        mert_features,
        duration_s=duration_s,
        max_steps=int(choreo_model.cfg.max_seq_steps),
    )
    if control_sheet is not None:
        resolved_sheet = control_sheet
    elif director_config is not None and director_config.base_url:
        resolved_sheet = OpenAICompatOmniDirector(director_config).direct(
            structure,
            difficulty=difficulty,
        )
    else:
        resolved_sheet = direct_from_mert_ssm(
            structure,
            style_preset=style_preset,
            difficulty=difficulty,
        )
    prediction = choreo_model.predict_song(
        structure,
        resolved_sheet,
        difficulty=difficulty,
        device=device,
    )
    return resolved_sheet, prediction, structure


def _remap_local_x(raw_x: float, lo: float, hi: float) -> float:
    """将全宽 `[-RPE_STAGE_HALF_WIDTH, +RPE_STAGE_HALF_WIDTH]` 线性单调映入安全翼区 `[lo, hi]`。"""
    half_w = float(RPE_STAGE_HALF_WIDTH)
    u = float(np.clip((raw_x + half_w) / (2.0 * half_w), 0.0, 1.0))
    return round(lo + u * (hi - lo), 2)


def _zone_bounds_for_note(mode: str, line_id: int) -> tuple[float, float] | None:
    if mode == STAGE_CRADLE_V:
        return (-260.0, 235.0) if line_id == 1 else ((-235.0, 260.0) if line_id == 2 else None)
    if mode == STAGE_ORTHO_L_RIGHT:
        return (-580.0, 300.0) if line_id == 1 else ((-155.0, 360.0) if line_id == 2 else None)
    if mode == STAGE_ORTHO_L_LEFT:
        return (-300.0, 580.0) if line_id == 1 else ((-360.0, 155.0) if line_id == 2 else None)
    return None


def apply_multiline_note_zone_guard(
    chart: PhigrosChart,
    stage_windows: Sequence[StageWindow],
) -> PhigrosChart:
    """高对比 2 线窗安全落点护栏：将 `CRADLE_V` / `ORTHOGONAL_L` 音符单调映入各自无交错半区。"""
    guarded_windows = [
        w
        for w in stage_windows
        if w.mode in {STAGE_CRADLE_V, STAGE_ORTHO_L_RIGHT, STAGE_ORTHO_L_LEFT}
    ]
    if not guarded_windows or not chart.notes:
        return chart

    updated_notes: list[PhigrosNote] = []
    changed = False
    front_above = above_from_side(Side.FRONT)
    for note in chart.notes:
        t_s = float(note.t)
        matched = next((w for w in guarded_windows if w.start_s <= t_s <= w.end_s), None)
        if matched is None:
            updated_notes.append(note)
            continue
        bounds = _zone_bounds_for_note(matched.mode, int(note.line_id))
        if bounds is None:
            updated_notes.append(note)
            continue
        new_x = _remap_local_x(float(note.position_x), bounds[0], bounds[1])
        updates: dict[str, Any] = {"position_x": new_x}
        if note.side is not Side.FRONT:
            updates["side"] = Side.FRONT
            updates["above_raw"] = front_above
        updated_notes.append(note.model_copy(update=updates))
        changed = True
    return chart.model_copy(update={"notes": updated_notes}) if changed else chart


def _ray_crosses_line(
    p0x: float,
    p0y: float,
    p1x: float,
    p1y: float,
    jx: float,
    jy: float,
    jrot_deg: float,
) -> bool:
    """判定近距下落射线线段 `[P0, P1]` 是否穿越 RPE 顺时针正角判定线 `j`。"""
    jrad = math.radians(jrot_deg)
    jnx, jny = math.sin(jrad), math.cos(jrad)
    d0 = (p0x - jx) * jnx + (p0y - jy) * jny
    d1 = (p1x - jx) * jnx + (p1y - jy) * jny
    return (d0 * d1 <= 0.0) and ((abs(d0) + abs(d1)) > 1e-6)


def _compute_note_rays_and_hits(
    notes: Sequence[PhigrosNote],
    w_notes: np.ndarray[Any, Any],
) -> tuple[
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
]:
    n_notes = len(notes)
    hx = np.empty(n_notes, dtype=np.float64)
    hy = np.empty(n_notes, dtype=np.float64)
    p0x = np.empty(n_notes, dtype=np.float64)
    p0y = np.empty(n_notes, dtype=np.float64)
    p1x = np.empty(n_notes, dtype=np.float64)
    p1y = np.empty(n_notes, dtype=np.float64)
    for i, note in enumerate(notes):
        lid = int(note.line_id)
        lx, ly, lrot = (
            float(w_notes[lid, i, 0]),
            float(w_notes[lid, i, 1]),
            float(w_notes[lid, i, 2]),
        )
        rad = math.radians(lrot)
        hx[i] = lx + float(note.position_x) * math.cos(rad)
        hy[i] = ly - float(note.position_x) * math.sin(rad)
        sgn = 1.0 if note.side is Side.FRONT else -1.0
        nx, ny = sgn * math.sin(rad), sgn * math.cos(rad)
        p0x[i], p0y[i] = hx[i] + 25.0 * nx, hy[i] + 25.0 * ny
        p1x[i], p1y[i] = hx[i] + 225.0 * nx, hy[i] + 225.0 * ny
    return hx, hy, p0x, p0y, p1x, p1y


def _max_visible_work_angular_vel(
    world: np.ndarray[Any, Any], work_end: int, dt_grid_s: float
) -> float:
    max_vel = 0.0
    inv_dt = 1.0 / max(dt_grid_s, 1e-6)
    for lid in range(1, work_end):
        alphas, rots = world[lid, :, 3], world[lid, :, 2]
        vis_pairs = (alphas[:-1] >= 40.0) & (alphas[1:] >= 40.0)
        if bool(np.any(vis_pairs)):
            dtheta = np.abs(((np.diff(rots)[vis_pairs] + 180.0) % 360.0) - 180.0) * inv_dt
            max_vel = max(max_vel, float(np.max(dtheta)))
    return max_vel


def _check_note_ray_crossings(
    idx: int,
    lid: int,
    active_set: set[int],
    work_end: int,
    w_notes: np.ndarray[Any, Any],
    ray_pts: tuple[float, float, float, float],
) -> tuple[bool, bool]:
    hit_bw = hit_aw = False
    p0x_i, p0y_i, p1x_i, p1y_i = ray_pts
    for j in range(1, work_end):
        if j == lid or float(w_notes[j, idx, 3]) < 40.0:
            continue
        if _ray_crosses_line(
            p0x_i,
            p0y_i,
            p1x_i,
            p1y_i,
            float(w_notes[j, idx, 0]),
            float(w_notes[j, idx, 1]),
            float(w_notes[j, idx, 2]),
        ):
            hit_bw = True
            if j in active_set:
                hit_aw = True
    return hit_aw, hit_bw


def compute_multiline_playability_metrics(
    chart: PhigrosChart,
    *,
    world_grid: np.ndarray[Any, Any] | None = None,
    dt_grid_s: float = STEP_DT_S,
) -> dict[str, float]:
    """基于纯几何世界轨迹计算单线主导度、近距射线穿越率、双线质心间距与显身角速度。"""
    work_end = min(len(chart.lines), 1 + NUM_WORK_LINES)
    if world_grid is None:
        dur_s = max(float(chart.meta.chart_time_s), STEP_DT_S)
        n_samples = max(4, min(MAX_SEQ_STEPS, round(dur_s * 4.0)))
        t_s = np.linspace(0.0, dur_s, n_samples, dtype=np.float64)
        dt_grid_s = float(t_s[1] - t_s[0]) if n_samples > 1 else STEP_DT_S
        world = (
            sample_world_tracks(chart, np.asarray(seconds_to_tau(t_s, chart.bpm_points)))
            .numpy()
            .astype(np.float64)
        )
    else:
        world = np.asarray(world_grid, dtype=np.float64)

    vis_work_counts = (
        np.sum(world[1:work_end, :, 3] >= 40.0, axis=0) if work_end > 1 else np.zeros(1)
    )
    vis_work_le1 = round(float(np.mean(vis_work_counts <= 1)), 4)
    vis_work_ge3 = round(float(np.mean(vis_work_counts >= 3)), 4)
    max_vis_ang_vel = round(_max_visible_work_angular_vel(world, work_end, dt_grid_s), 2)

    notes = sorted(
        (n for n in chart.notes if not n.is_fake and 1 <= int(n.line_id) < work_end),
        key=lambda n: float(n.t),
    )
    if not notes:
        return {
            "w35_single_line_frac": 1.0,
            "w35_two_bars_frac": 0.0,
            "w35_ge3_bars_frac": 0.0,
            "vis_work_le1_frac": vis_work_le1,
            "vis_work_ge3_frac": vis_work_ge3,
            "note_ray_cross_close_aw": 0.0,
            "note_ray_cross_close_bw": 0.0,
            "active_pair_d_hit_p50": 0.0,
            "max_visible_angular_vel_deg_s": max_vis_ang_vel,
        }

    note_ts = np.array([float(n.t) for n in notes], dtype=np.float64)
    w_notes = (
        sample_world_tracks(chart, np.asarray(seconds_to_tau(note_ts, chart.bpm_points)))
        .numpy()
        .astype(np.float64)
    )
    hx, hy, p0x, p0y, p1x, p1y = _compute_note_rays_and_hits(notes, w_notes)
    n_notes = len(notes)
    lids = [int(n.line_id) for n in notes]

    cnt_1 = cnt_2 = cnt_3p = cross_aw = cross_bw = 0
    pair_dists: list[float] = []
    lo = hi = 0
    for i in range(n_notes):
        ti = float(note_ts[i])
        while lo < n_notes and float(note_ts[lo]) < ti - 0.35:
            lo += 1
        while hi < n_notes and float(note_ts[hi]) <= ti + 0.35:
            hi += 1
        active_set = set(lids[lo:hi])
        n_act = len(active_set)
        cnt_1 += int(n_act == 1)
        cnt_2 += int(n_act == 2)
        cnt_3p += int(n_act >= 3)
        if n_act >= 2:
            centroids = [
                (
                    float(np.mean(hx[[k for k in range(lo, hi) if lids[k] == la]])),
                    float(np.mean(hy[[k for k in range(lo, hi) if lids[k] == la]])),
                )
                for la in sorted(active_set)
            ]
            for idx_a, (cxa, cya) in enumerate(centroids):
                for cxb, cyb in centroids[idx_a + 1 :]:
                    pair_dists.append(math.hypot(cxa - cxb, cya - cyb))

        hit_aw, hit_bw = _check_note_ray_crossings(
            i,
            lids[i],
            active_set,
            work_end,
            w_notes,
            (float(p0x[i]), float(p0y[i]), float(p1x[i]), float(p1y[i])),
        )
        cross_aw += int(hit_aw)
        cross_bw += int(hit_bw)

    return {
        "w35_single_line_frac": round(cnt_1 / n_notes, 4),
        "w35_two_bars_frac": round(cnt_2 / n_notes, 4),
        "w35_ge3_bars_frac": round(cnt_3p / n_notes, 4),
        "vis_work_le1_frac": vis_work_le1,
        "vis_work_ge3_frac": vis_work_ge3,
        "note_ray_cross_close_aw": round(cross_aw / n_notes, 4),
        "note_ray_cross_close_bw": round(cross_bw / n_notes, 4),
        "active_pair_d_hit_p50": round(float(np.median(pair_dists)), 1) if pair_dists else 0.0,
        "max_visible_angular_vel_deg_s": max_vis_ang_vel,
    }


def _check_rpe_track_invariants(chart: PhigrosChart) -> tuple[bool, bool]:
    track_names = ("move_x", "move_y", "rotate", "alpha", "speed")
    ext_track_names = ("scale_x", "scale_y", "color", "text", "gif", "incline")
    normal_ok = all(
        kfs[0].start_time.to_beats() == 0.0
        for line in chart.lines
        for layer in line.event_layers
        for name in track_names
        if (kfs := getattr(layer, name))
    )
    ext_ok = all(
        kfs[0].start_time.to_beats() == 0.0
        for line in chart.lines
        for name in ext_track_names
        if (kfs := getattr(line.extended, name))
    )
    l1_ok = all(
        not layer.alpha and not layer.speed
        for line in chart.lines
        for layer in line.event_layers
        if layer.layer_index >= 1
    )
    return normal_ok and ext_ok, l1_ok


def _v3_telemetry_fields(
    rig_stats: CompiledRigStats, decor_recompile_s: float | None
) -> dict[str, Any]:
    ds = rig_stats.decor_stats
    return {
        "n_classic_cues": ds.n_classic_cues if ds is not None else 0,
        "n_extended_cues": ds.n_extended_cues if ds is not None else 0,
        "extended_enabled": ds.extended_enabled if ds is not None else False,
        "n_rag_clips_used": ds.n_rag_clips_used if ds is not None else 0,
        "n_parametric_cues": ds.n_parametric_cues if ds is not None else 0,
        "n_extended_lines": ds.n_extended_lines if ds is not None else 0,
        "extended_peripheral_ok": ds.extended_peripheral_ok if ds is not None else True,
        "extended_max_pulse_s": ds.extended_max_pulse_s if ds is not None else 0.0,
        "decor_recompile_s": None if decor_recompile_s is None else round(decor_recompile_s, 4),
    }


def _compute_chart_physical_telemetry(
    chart: PhigrosChart,
    control_sheet: GlobalControlSheet,
    rig_stats: CompiledRigStats,
    report: LegalityReport,
    *,
    decor_recompile_s: float | None = None,
) -> dict[str, Any]:
    """基于契约世界系轨迹采样计算导出谱面的纯物理遥测（零评测依赖）。"""
    dur_s = max(float(chart.meta.chart_time_s), STEP_DT_S)
    n_samples = max(4, min(MAX_SEQ_STEPS, round(dur_s * 4.0)))
    t_s = np.linspace(0.0, dur_s, n_samples, dtype=np.float64)
    dt_s = float(t_s[1] - t_s[0]) if n_samples > 1 else STEP_DT_S
    taus = np.asarray(seconds_to_tau(t_s, chart.bpm_points), dtype=np.float64)
    world = sample_world_tracks(chart, taus).numpy().astype(np.float64)
    ml_metrics = compute_multiline_playability_metrics(chart, world_grid=world, dt_grid_s=dt_s)

    # 统计工作线（Lines 1..3）世界角度与可读姿态分布
    work_end = min(len(chart.lines), 1 + NUM_WORK_LINES)
    work_rots: list[float] = []
    for lid in range(1, work_end):
        vis = world[lid, :, 3] / float(RPE_ALPHA_MAX) > 0.1
        if bool(np.any(vis)):
            wrapped = np.abs(((world[lid, vis, 2] + 180.0) % 360.0) - 180.0)
            work_rots.extend(wrapped.tolist())

    if work_rots:
        rot_arr = np.asarray(work_rots, dtype=np.float64)
        work_rot_p50 = round(float(np.percentile(rot_arr, 50.0)), 2)
        work_rot_p95 = round(float(np.percentile(rot_arr, 95.0)), 2)
        work_rot_max = round(float(np.max(rot_arr)), 2)
        frac_steep_gt60 = round(float(np.mean(rot_arr > 60.0)), 4)
    else:
        work_rot_p50 = work_rot_p95 = work_rot_max = frac_steep_gt60 = 0.0

    # 统计可见总线条数分布与并发平行高亮线检查（alpha >= 140 且 Δθ <= 12° mod 180°）
    vis_all = (world[:, :, 3] / float(RPE_ALPHA_MAX)) >= 0.08
    vis_all[0, :] = False  # Line 0 CameraRig 始终不可见
    vis_counts = np.sum(vis_all, axis=0)
    decor_counts = (
        np.sum(vis_all[work_end:, :], axis=0)
        if len(chart.lines) > work_end
        else np.zeros(n_samples)
    )
    parallel_bright = np.zeros(n_samples, dtype=np.int64)
    for t_idx in range(n_samples):
        bright_lids = [lid for lid in range(1, len(chart.lines)) if world[lid, t_idx, 3] >= 140.0]
        if not bright_lids:
            continue
        angs = [float(world[lid, t_idx, 2]) % 180.0 for lid in bright_lids]
        best_cluster = 1
        for a in angs:
            cnt = sum(1 for b in angs if min(abs(a - b), 180.0 - abs(a - b)) <= 12.0)
            best_cluster = max(best_cluster, cnt)
        parallel_bright[t_idx] = best_cluster

    w1_y_vals = world[1, :, 1] if len(chart.lines) > 1 else np.zeros(1)
    w1_rot_vals = (
        np.abs(((world[1, :, 2] + 180.0) % 360.0) - 180.0) if len(chart.lines) > 1 else np.zeros(1)
    )
    all_tracks_start_at_zero, l1_no_alpha_speed = _check_rpe_track_invariants(chart)
    notes_per_line: dict[str, int] = {}
    notes_on_non_work = 0
    for note in chart.notes:
        lid = int(note.line_id)
        notes_per_line[str(lid)] = notes_per_line.get(str(lid), 0) + 1
        if not 1 <= lid <= NUM_WORK_LINES:
            notes_on_non_work += 1

    return {
        "total_notes": len(chart.notes),
        "notes_per_line": notes_per_line,
        "notes_on_non_work_lines": notes_on_non_work,
        "total_lines": len(chart.lines),
        "rpe_version": int(chart.meta.rpe_version),
        "all_tracks_start_at_zero": all_tracks_start_at_zero,
        "l1_has_no_alpha_or_speed": l1_no_alpha_speed,
        "legal": bool(report.is_legal),
        "n_violations": len(report.violations),
        "n_edits": len(report.edits),
        "work_world_rot_p50_deg": work_rot_p50,
        "work_world_rot_p95_deg": work_rot_p95,
        "work_world_rot_max_deg": work_rot_max,
        "work1_world_rot_max_deg": round(float(np.max(w1_rot_vals)), 2),
        "work1_world_y_range_px": [
            round(float(np.min(w1_y_vals)), 1),
            round(float(np.max(w1_y_vals)), 1),
        ],
        "work_frac_steep_gt60": frac_steep_gt60,
        "mean_visible_lines": round(float(np.mean(vis_counts)), 3),
        "p90_visible_lines": round(float(np.percentile(vis_counts, 90.0)), 3),
        "mean_visible_decor_lines": round(float(np.mean(decor_counts)), 3),
        "p90_visible_decor_lines": round(float(np.percentile(decor_counts, 90.0)), 3),
        "neg_space_frac_le2": round(float(np.mean(vis_counts <= 2)), 4),
        "max_simultaneous_parallel_bright": int(np.max(parallel_bright)),
        "p99_simultaneous_parallel_bright": round(float(np.percentile(parallel_bright, 99.0)), 2),
        "frac_parallel_bright_gt2": round(float(np.mean(parallel_bright > 2)), 4),
        **ml_metrics,
        **_v3_telemetry_fields(rig_stats, decor_recompile_s),
        "rig": rig_stats_to_dict(rig_stats),
        "control_sheet": control_sheet.summary_stats(),
    }


def _resolve_plan_and_rag(
    cfg: RouteBConfig,
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    prediction: RouteBPrediction,
    *,
    director_plan_override: ChoreographyDirectorPlan | None,
    rag_index: HumanMotifRagIndex | None,
) -> tuple[ChoreographyDirectorPlan | None, HumanMotifRagIndex | None]:
    if director_plan_override is not None:
        return director_plan_override, rag_index
    if not cfg.use_v3_decor:
        return None, rag_index
    resolved_rag = (
        rag_index
        if rag_index is not None
        else HumanMotifRagIndex.load_or_builtin(cfg.rag_index_dir)
    )
    plan = build_default_v3_cues(
        control_sheet,
        structure,
        prediction,
        rag_index=resolved_rag,
        enable_extended=bool(cfg.enable_extended),
        user_prompt=cfg.user_prompt,
    )
    return plan, resolved_rag


def generate_route_b_chart(
    stage1_model: MaskedFieldModel,
    stage1_cfg: TrainConfig,
    choreo_model: RouteBChoreographer,
    *,
    feature_path: Path | str,
    feature_meta_path: Path | str | None = None,
    audio_path: Path | str | None = None,
    config: RouteBConfig | None = None,
    control_sheet_override: GlobalControlSheet | None = None,
    director_plan_override: ChoreographyDirectorPlan | None = None,
    rag_index: HumanMotifRagIndex | None = None,
) -> RouteBGenerationResult:
    """从纯 MERT 特征（+ 可选音频）端到端生成 Route B v2/v3 完整合法谱面。"""
    import torch

    from beatmorph.generation.sampling import SamplingConfig

    started = time.perf_counter()
    cfg = config if config is not None else RouteBConfig()
    feat_p = Path(feature_path)
    meta_p = Path(feature_meta_path) if feature_meta_path is not None else None
    aud_p = Path(audio_path) if audio_path is not None else None
    audio_ok = aud_p is not None and aud_p.is_file()

    embedding, feature_meta = load_feature_cache_checked(feat_p, meta_p)
    duration_s = float(feature_meta.duration_s)
    max_model_s = float(choreo_model.cfg.max_seq_steps) * STEP_DT_S
    if duration_s > max_model_s:
        duration_s = max_model_s
        embedding = embedding[: max(1, round(duration_s * float(MERT_FRAME_RATE_HZ)))]
    if cfg.max_duration_s is not None and 0.0 < float(cfg.max_duration_s) < duration_s:
        duration_s = float(cfg.max_duration_s)
        embedding = embedding[: max(1, round(duration_s * float(MERT_FRAME_RATE_HZ)))]

    # 估计 Stage-1 拍网 BPM；关键：编排与音频严格锁死物理秒 offset_s = 0.0，彻底零累积漂移！
    if cfg.bpm is None:
        tempo = estimate_audio_tempo(aud_p if audio_ok else None, embedding)
    else:
        tempo = TempoEstimate(
            bpm=float(cfg.bpm),
            offset_s=0.0,
            confidence=1.0,
            source="manual",
        )
    bpm_points = [BpmPoint(time_beats=0.0, bpm=float(tempo.bpm))]
    chart_meta = ChartMeta(
        name=cfg.name,
        rpe_version=DEFAULT_RPE_VERSION,
        composer=cfg.composer,
        charter=cfg.charter,
        level_text=f"Lv.{round(cfg.difficulty)}",
        difficulty=float(cfg.difficulty),
        chart_time_s=duration_s,
        offset_ms=0.0,
    )

    # 1. 导演剧本 + 全曲稀疏注意力编排预测
    sheet_override = (
        director_plan_override.control_sheet
        if director_plan_override is not None
        else control_sheet_override
    )
    control_sheet, prediction, structure = predict_choreography(
        choreo_model,
        embedding,
        duration_s=duration_s,
        difficulty=float(cfg.difficulty),
        style_preset=cfg.style_preset,
        control_sheet=sheet_override,
        director_config=cfg.director_config,
        device=cfg.device,
    )
    resolved_plan, resolved_rag = _resolve_plan_and_rag(
        cfg,
        control_sheet,
        structure,
        prediction,
        director_plan_override=director_plan_override,
        rag_index=rag_index,
    )
    work_overrides = resolved_plan.work_mode_overrides if resolved_plan is not None else None

    # 2. 编译 4 线 Stage-1 条件骨架（Line 0 摄像机 + Lines 1..3 工作线）
    working_template = compile_working_rig(
        prediction,
        control_sheet,
        structure,
        bpm_points,
        meta=chart_meta,
        difficulty=float(cfg.difficulty),
        work_mode_overrides=work_overrides,
    )

    # 3. Stage-1 迭代并行解码（仅允许 Lines 1..3 承载可计分音符，Line 0 仅作父刚体驱动）
    grid = FieldGrid(x_bins=int(stage1_cfg.data.x_bins)).for_chart(
        working_template,
        tau_end_s=duration_s,
    )
    e2e_inputs = E2EInputs(
        directory=feat_p.parent,
        audio=aud_p if audio_ok and aud_p is not None else feat_p,
        feature=feat_p,
        feature_meta=meta_p,
        chart=None,
        bpm=float(tempo.bpm),
        lines=len(working_template.lines),
        difficulty=float(cfg.difficulty),
        steps=int(cfg.steps),
        method=str(cfg.method),
        alpha=float(cfg.alpha),
        seed=int(cfg.seed),
        overlap_beats=int(cfg.overlap_beats),
        auto_align_phase=audio_ok,
    )
    windows, _stride_bins, _overlap_bins, _transitions = build_e2e_windows(
        working_template,
        embedding=embedding,
        grid=grid,
        inputs=e2e_inputs,
        x_bins=int(stage1_cfg.data.x_bins),
        t_window=int(stage1_cfg.data.t_window),
        world_space=bool(getattr(stage1_cfg.data, "world_space_tracks", True)),
        offset_s=0.0,
        style_ratios=cfg.style_ratios,
    )
    work_line_ids = frozenset(range(1, 1 + NUM_WORK_LINES))
    line_filter = LineFilter(
        chart=working_template,
        allowed_lines=work_line_ids,
        strict_positive_alpha=True,
        kinematic_filter=True,
        speed_required_lines=work_line_ids,
    )
    sampling = SamplingConfig.phigros_stage(steps=int(cfg.steps), seed=int(cfg.seed))
    peak = PeakConfig(alpha=float(cfg.alpha))
    dev = torch.device(cfg.device)
    prec = (
        cfg.precision
        if cfg.precision is not None
        else ("bf16-mixed" if dev.type == "cuda" else "fp32")
    )
    decode_method: Literal["peaks", "thinning"] = (
        "peaks" if str(cfg.method).lower() == "peaks" else "thinning"
    )
    run = _run_windows(
        stage1_model,
        windows,
        inputs=e2e_inputs,
        sampling=sampling,
        peak=peak,
        method=decode_method,
        max_events=int(cfg.max_events),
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
    stage1_chart = apply_multiline_note_zone_guard(
        stage1_chart,
        plan_stage_windows(control_sheet, work_mode_overrides=work_overrides),
    )

    # 4. 终态编译（v2 多母题或 v3 ChoreoScene IR 表演引擎 + 音符紧致保护 + 合法性后处理）
    final_chart, chart_report, rig_stats = compile_final_chart(
        stage1_chart,
        prediction,
        control_sheet,
        structure,
        bpm_points,
        director_plan=resolved_plan,
        rag_index=resolved_rag,
    )
    report = merge_reports(event_report, chart_report)
    telemetry = _compute_chart_physical_telemetry(final_chart, control_sheet, rig_stats, report)
    elapsed = time.perf_counter() - started
    logger.info(
        "route_b_generated",
        extra={
            "style": cfg.style_preset,
            "v3_decor": resolved_plan is not None,
            "notes": len(final_chart.notes),
            "total_lines": len(final_chart.lines),
            "g8_accents": rig_stats.n_g8_accents,
            "legal": report.is_legal,
            "elapsed_s": round(elapsed, 2),
        },
    )
    return RouteBGenerationResult(
        control_sheet=control_sheet,
        prediction=prediction,
        working_template=working_template,
        stage1_chart=stage1_chart,
        final_chart=final_chart,
        report=report,
        rig_stats=rig_stats,
        tempo=tempo,
        duration_s=duration_s,
        difficulty=float(cfg.difficulty),
        n_windows=windows.n_windows(),
        windows_done=run.windows_done,
        dropped_unscorable=dropped,
        aborted=run.aborted,
        elapsed_s=elapsed,
        decode_stats={str(k): float(v) for k, v in sorted(run.decode_stats.items())},
        telemetry=telemetry,
        structure=structure,
        bpm_points=tuple(bpm_points),
        director_plan=resolved_plan,
        decor_recompile_s=None,
    )


def recompile_decor_only(
    base_result: RouteBGenerationResult,
    updated_plan: ChoreographyDirectorPlan,
    *,
    rag_index: HumanMotifRagIndex | None = None,
    legality_config: LegalityConfig | None = None,
) -> RouteBGenerationResult:
    """纯 CPU 秒级（`< 2s`）局部重编：完全跳过 Stage-1 GPU 解码，100% 冻结原谱音符。"""
    if base_result.structure is None:
        raise ValueError("base_result 缺少 structure，无法执行纯装饰秒级重编")
    t0 = time.perf_counter()
    bpm_points = (
        list(base_result.bpm_points)
        if base_result.bpm_points
        else list(base_result.stage1_chart.bpm_points)
    )
    final_chart, chart_report, rig_stats = compile_final_chart(
        base_result.stage1_chart,
        base_result.prediction,
        updated_plan.control_sheet,
        base_result.structure,
        bpm_points,
        legality_config=legality_config,
        director_plan=updated_plan,
        rag_index=rag_index,
    )
    recompile_s = time.perf_counter() - t0
    telemetry = _compute_chart_physical_telemetry(
        final_chart,
        updated_plan.control_sheet,
        rig_stats,
        chart_report,
        decor_recompile_s=recompile_s,
    )
    return RouteBGenerationResult(
        control_sheet=updated_plan.control_sheet,
        prediction=base_result.prediction,
        working_template=base_result.working_template,
        stage1_chart=base_result.stage1_chart,
        final_chart=final_chart,
        report=chart_report,
        rig_stats=rig_stats,
        tempo=base_result.tempo,
        duration_s=base_result.duration_s,
        difficulty=base_result.difficulty,
        n_windows=base_result.n_windows,
        windows_done=base_result.windows_done,
        dropped_unscorable=base_result.dropped_unscorable,
        aborted=base_result.aborted,
        elapsed_s=recompile_s,
        decode_stats=dict(base_result.decode_stats),
        telemetry=telemetry,
        structure=base_result.structure,
        bpm_points=tuple(bpm_points),
        director_plan=updated_plan,
        decor_recompile_s=recompile_s,
    )


def export_route_b_artifacts(
    result: RouteBGenerationResult,
    out_dir: Path | str,
    *,
    audio_path: Path | str | None = None,
    pez_name: str = "chart.pez",
) -> dict[str, Any]:
    """落盘 `chart.json`、`control_sheet.json`、`route_b_meta.json`，并在提供音频时导出 `.pez`。"""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    chart_path = target / "chart.json"
    sheet_path = target / "control_sheet.json"
    meta_path = target / "route_b_meta.json"

    dump_rpejson(result.final_chart, chart_path, report=result.report)
    sheet_path.write_text(
        result.control_sheet.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    if result.director_plan is not None:
        (target / "director_plan.json").write_text(
            result.director_plan.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

    pez_report: PhiraExportReport | None = None
    if audio_path is not None and Path(audio_path).is_file():
        pez_path = target / pez_name
        spec = PhiraExportSpec(
            chart=result.final_chart,
            music=Path(audio_path),
            name=result.final_chart.meta.name or "BeatMorph-RouteB-v2",
            composer=result.final_chart.meta.composer or "Unknown",
            charter=result.final_chart.meta.charter or "BeatMorph-RouteB-v2",
            difficulty=float(result.difficulty),
            level=result.final_chart.meta.level_text or f"Lv.{round(result.difficulty)}",
            music_duration_s=float(result.duration_s),
            generated=True,
        )
        pez_report = export_phira_package(spec, pez_path)

    summary: dict[str, Any] = {
        "stage1_checkpoint": str(DEFAULT_3K_CHECKPOINT),
        "tempo": {
            "bpm": result.tempo.bpm,
            "offset_s": 0.0,
            "estimated_offset_s": result.tempo.offset_s,
            "confidence": result.tempo.confidence,
            "source": result.tempo.source,
        },
        "duration_s": round(float(result.duration_s), 3),
        "difficulty": float(result.difficulty),
        "windows_done": result.windows_done,
        "n_windows": result.n_windows,
        "dropped_unscorable": result.dropped_unscorable,
        "aborted": result.aborted,
        "elapsed_s": round(float(result.elapsed_s), 3),
        "decode_stats": result.decode_stats,
        "telemetry": result.telemetry,
        "pez_path": None if pez_report is None else str(pez_report.path),
        "pez_bytes": None if pez_report is None else int(pez_report.size_bytes),
    }
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


__all__ = [
    "DEFAULT_3K_CHECKPOINT",
    "RouteBConfig",
    "RouteBGenerationResult",
    "apply_multiline_note_zone_guard",
    "compute_multiline_playability_metrics",
    "export_route_b_artifacts",
    "generate_route_b_chart",
    "load_route_b_checkpoint",
    "load_stage1_checkpoint",
    "predict_choreography",
    "recompile_decor_only",
]
