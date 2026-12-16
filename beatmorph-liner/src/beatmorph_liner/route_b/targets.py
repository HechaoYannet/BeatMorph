"""编译无关的真实人类 Phira 谱面 4 Hz 监督目标提取器（Route B v2）。

直接解析真实人类谱面并通过 ``beatmorph.data.tracks.sample_world_tracks`` 在真实物理秒
20 Hz 网格上求值世界系刚体轨迹（全跨层求和 + ``father`` SE(2) 递归），100% 免疫
Kipphi/KPA 线性烘焙与编辑器差异：
1. 拟合 4-DOF 虚拟摄像机总控轨 `(cam_x, cam_y, cam_rot, cam_zoom)`；
2. 选取 3 条持久槽位工作线并做精确 SE(2) 逆变换得到相机相对位姿 `(dx, dy, drot)` 及显隐/载键活跃度；
3. 检测装饰线上的真实人类 ``G8`` 重音急停消散扫线触发时刻与参数；
4. 按 MERT-SSM 乐段提取该人类谱面自身的段落级 ``GlobalControlSheet`` 条件序列（粗粒度段落级，
   无逐帧目标泄露，用于训练真正的导演条件可控性）。
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    PhigrosChart,
)
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.field.grid import seconds_to_tau
from beatmorph_liner.route_b.schema import (
    FINE_DT_S,
    FINE_RATE_HZ,
    FINE_SUBSTEPS,
    MAX_CLUTTER_CAP,
    NUM_WORK_LINES,
    ROT_NORM_DEG,
    STEP_RATE_HZ,
    AudioStructure,
    DirectorSection,
    GlobalControlSheet,
    RouteBTargets,
    StageArchetype,
)

# 虚拟摄像机安全幅值边界（按舞台半宽/半高比例派生）
_CAM_MAX_X_NORM: float = 0.55
_CAM_MAX_Y_NORM: float = 0.55
_CAM_MAX_ROT_DEG: float = 45.0
_CAM_MAX_ZOOM: float = 0.50
_CAM_LEAK_TAU_S: float = 6.0

# 瞬移硬切阈值（单帧 50ms 跳变超过舞台半宽的 35% 视为瞬移，不计入平滑摄像机速度）
_TELEPORT_JUMP_NORM: float = 0.35
# G8 瞬态消散扫线物理判定阈值（源自 Exp 1 实测）
_G8_MIN_DIST_NORM: float = 0.10
_G8_MIN_FRAMES: int = 3
_G8_MAX_FRAMES: int = 32
_G8_MIN_SPEED_NORM_PER_S: float = 0.25


def _wrap_deg_180(deg: NDArray[np.float64]) -> NDArray[np.float64]:
    """将角度折叠至 `[-180, 180)` 度，避免 360° 整周偏移。"""
    return ((deg + 180.0) % 360.0) - 180.0


def _smooth_1d_axis0(arr: NDArray[np.float64], sigma_frames: float) -> NDArray[np.float64]:
    """沿时间轴 0 的零相位高斯平滑。"""
    n = int(arr.shape[0])
    if n < 3 or sigma_frames <= 0.25:
        return arr.copy()
    half = max(1, min(n - 1, round(3.0 * sigma_frames)))
    grid = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma_frames) ** 2)
    kernel /= float(np.sum(kernel))
    if arr.ndim == 1:
        padded = np.pad(arr, (half, half), mode="edge")
        return np.convolve(padded, kernel, mode="valid").astype(np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    for col in range(arr.shape[1]):
        padded = np.pad(arr[:, col], (half, half), mode="edge")
        out[:, col] = np.convolve(padded, kernel, mode="valid")
    return out


def _build_real_note_activity(
    chart: PhigrosChart,
    n_fine: int,
    *,
    total_offset_s: float,
) -> tuple[NDArray[np.bool_], NDArray[np.int64], list[tuple[int, float, float]]]:
    """按每条线统计可计分真音符并构造 20 Hz 载键活跃掩码 `[-0.35s, +0.85s]`。"""
    k_lines = len(chart.lines)
    active = np.zeros((k_lines, n_fine), dtype=np.bool_)
    counts = np.zeros(k_lines, dtype=np.int64)
    min_t = np.full(k_lines, math.inf, dtype=np.float64)
    max_t = np.full(k_lines, -math.inf, dtype=np.float64)

    pre_bins = round(0.35 * FINE_RATE_HZ)
    post_bins = round(0.85 * FINE_RATE_HZ)
    for note in chart.notes:
        lid = int(note.line_id)
        if not 0 <= lid < k_lines:
            continue
        if bool(note.is_fake) or int(note.alpha) <= 0:
            continue
        if chart.lines[lid].attach_ui is not None:
            continue
        t_audio = float(note.t) + float(total_offset_s)
        t_end = t_audio + max(0.0, float(note.hold_time))
        if t_end < 0.0 or t_audio > float(n_fine) * FINE_DT_S:
            continue
        counts[lid] += 1
        min_t[lid] = min(min_t[lid], t_audio)
        max_t[lid] = max(max_t[lid], t_end)
        f0 = max(0, round(t_audio * FINE_RATE_HZ) - pre_bins)
        f1 = min(n_fine, round(t_end * FINE_RATE_HZ) + post_bins + 1)
        if f1 > f0:
            active[lid, f0:f1] = True

    spans: list[tuple[int, float, float]] = []
    for lid in range(k_lines):
        if counts[lid] > 0:
            spans.append((lid, float(min_t[lid]), float(max_t[lid])))
    return active, counts, spans


def _solve_frame_camera_4dof(
    xv: NDArray[np.float64],
    yv: NDArray[np.float64],
    vxv: NDArray[np.float64],
    vyv: NDArray[np.float64],
    vrotv: NDArray[np.float64],
    wt: NDArray[np.float64],
    reg: NDArray[np.float64],
) -> tuple[float, float, float, float, float]:
    n_act = int(wt.size)
    w_sum = float(np.sum(wt))
    if n_act == 1:
        return (
            0.45 * float(vxv[0]),
            0.45 * float(vyv[0]),
            0.35 * float(vrotv[0]),
            0.0,
            0.0,
        )

    sw = np.sqrt(wt)
    design = np.zeros((2 * n_act, 4), dtype=np.float64)
    rhs = np.empty(2 * n_act, dtype=np.float64)
    design[:n_act, 0] = sw
    design[:n_act, 2] = -yv * sw
    design[:n_act, 3] = xv * sw
    rhs[:n_act] = vxv * sw
    design[n_act:, 1] = sw
    design[n_act:, 2] = xv * sw
    design[n_act:, 3] = yv * sw
    rhs[n_act:] = vyv * sw

    sol = np.linalg.solve(design.T @ design + reg, design.T @ rhs)
    pred = design @ sol
    tot_var = float(np.sum((rhs - float(np.mean(rhs))) ** 2))
    r2 = 0.0
    if tot_var > 1e-4:
        r2 = max(0.0, min(1.0, 1.0 - float(np.sum((rhs - pred) ** 2)) / tot_var))

    fused_rot_s = 0.55 * math.degrees(float(sol[2])) + 0.45 * float(np.sum(wt * vrotv) / w_sum)
    return (
        float(np.clip(sol[0], -2.5, 2.5)),
        float(np.clip(sol[1], -2.5, 2.5)),
        float(np.clip(fused_rot_s, -90.0, 90.0)),
        float(np.clip(sol[3], -1.8, 1.8)),
        r2,
    )


def _fit_virtual_camera_4dof(
    x_norm: NDArray[np.float64],
    y_norm: NDArray[np.float64],
    rot_deg: NDArray[np.float64],
    vis: NDArray[np.float64],
    note_active: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """从全线 20 Hz 世界轨迹估计编译无关的 4-DOF 虚拟摄像机轨迹与 `cam_r2`。"""
    k_lines, n_fine = x_norm.shape
    cam_vel = np.zeros((n_fine, 4), dtype=np.float64)
    cam_r2 = np.zeros(n_fine, dtype=np.float64)
    if k_lines == 0 or n_fine < 2:
        return np.zeros((n_fine, 4), dtype=np.float64), cam_r2

    dx_f = np.diff(x_norm, axis=1, prepend=x_norm[:, :1])
    dy_f = np.diff(y_norm, axis=1, prepend=y_norm[:, :1])
    drot_f = _wrap_deg_180(np.diff(rot_deg, axis=1, prepend=rot_deg[:, :1]))

    in_stage = (np.abs(x_norm) <= 1.35) & (np.abs(y_norm) <= 1.35)
    no_jump = (np.hypot(dx_f, dy_f) <= _TELEPORT_JUMP_NORM) & (np.abs(drot_f) <= 35.0)
    weights = np.where(
        (vis >= 0.08) & in_stage & no_jump, vis * np.where(note_active, 2.2, 1.0), 0.0
    )

    vx_f = dx_f / FINE_DT_S
    vy_f = dy_f / FINE_DT_S
    vrot_f = drot_f / FINE_DT_S
    reg = np.diag([1e-3, 1e-3, 0.25, 0.25])

    for t in range(1, n_fine):
        active_idx = np.flatnonzero(weights[:, t] > 1e-4)
        if active_idx.size == 0:
            continue
        wt = weights[active_idx, t]
        if float(np.sum(wt)) <= 1e-6:
            continue
        vx_c, vy_c, vr_c, vz_c, r2 = _solve_frame_camera_4dof(
            x_norm[active_idx, t],
            y_norm[active_idx, t],
            vx_f[active_idx, t],
            vy_f[active_idx, t],
            vrot_f[active_idx, t],
            wt,
            reg,
        )
        cam_vel[t] = (vx_c, vy_c, vr_c, vz_c)
        cam_r2[t] = r2

    decay = math.exp(-FINE_DT_S / _CAM_LEAK_TAU_S)
    cam_pos = np.zeros((n_fine, 4), dtype=np.float64)
    for t in range(1, n_fine):
        cam_pos[t] = decay * cam_pos[t - 1] + FINE_DT_S * cam_vel[t]

    cam_smooth = _smooth_1d_axis0(cam_pos, sigma_frames=2.0)
    cam_smooth[:, 0] = np.clip(cam_smooth[:, 0], -_CAM_MAX_X_NORM, _CAM_MAX_X_NORM)
    cam_smooth[:, 1] = np.clip(cam_smooth[:, 1], -_CAM_MAX_Y_NORM, _CAM_MAX_Y_NORM)
    cam_smooth[:, 2] = np.clip(cam_smooth[:, 2], -_CAM_MAX_ROT_DEG, _CAM_MAX_ROT_DEG)
    cam_smooth[:, 3] = np.clip(cam_smooth[:, 3], -_CAM_MAX_ZOOM, _CAM_MAX_ZOOM)
    return cam_smooth, cam_r2


def _assign_working_slots(
    x_px: NDArray[np.float64],
    y_px: NDArray[np.float64],
    rot_deg: NDArray[np.float64],
    vis: NDArray[np.float64],
    note_active: NDArray[np.bool_],
    note_counts: NDArray[np.int64],
    note_spans: list[tuple[int, float, float]],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """将真谱全部载键线按非重叠区间复用映射到 3 条持久工作线槽位（保留连续轨迹）。"""
    k_lines, n_fine = x_px.shape
    slot_x = np.zeros((NUM_WORK_LINES, n_fine), dtype=np.float64)
    slot_y = np.full(
        (NUM_WORK_LINES, n_fine),
        -0.60 * float(RPE_STAGE_HALF_HEIGHT),
        dtype=np.float64,
    )
    slot_rot = np.zeros((NUM_WORK_LINES, n_fine), dtype=np.float64)
    slot_vis = np.zeros((NUM_WORK_LINES, n_fine), dtype=np.float64)
    slot_act = np.zeros((NUM_WORK_LINES, n_fine), dtype=np.float64)

    if k_lines == 0 or not note_spans:
        if k_lines > 0:
            slot_x[0] = x_px[0]
            slot_y[0] = y_px[0]
            slot_rot[0] = rot_deg[0]
            slot_vis[0] = vis[0]
        return slot_x, slot_y, slot_rot, slot_vis, slot_act

    # 按总音符数降序排列所有真实工作线
    ranked = sorted(note_spans, key=lambda item: int(note_counts[item[0]]), reverse=True)
    # 每个槽位记录已分配的 (line_id, start_frame, end_frame) 列表
    slot_intervals: list[list[tuple[int, int, int]]] = [[] for _ in range(NUM_WORK_LINES)]
    pad_frames = round(1.0 * FINE_RATE_HZ)

    for rank_idx, (lid, t0, t1) in enumerate(ranked):
        f0 = max(0, round(t0 * FINE_RATE_HZ) - pad_frames)
        f1 = min(n_fine, round(t1 * FINE_RATE_HZ) + pad_frames)
        if rank_idx < NUM_WORK_LINES:
            # Top-3 工作线各自独占主槽位作为优先基底
            slot_intervals[rank_idx].append((lid, 0, n_fine))
            continue
        # 其余工作线仅在某槽位当前活跃窗口为空且缓冲期无冲突时切入复用
        for s_idx in range(NUM_WORK_LINES):
            primary_lid = slot_intervals[s_idx][0][0]
            primary_busy = bool(np.any(note_active[primary_lid, f0:f1]))
            other_busy = any(
                not (f1 <= prev_f0 or f0 >= prev_f1)
                for _p_lid, prev_f0, prev_f1 in slot_intervals[s_idx][1:]
            )
            if not primary_busy and not other_busy:
                slot_intervals[s_idx].append((lid, f0, f1))
                break

    for s_idx in range(NUM_WORK_LINES):
        entries = slot_intervals[s_idx]
        if not entries:
            continue
        base_lid = entries[0][0]
        slot_x[s_idx] = x_px[base_lid]
        slot_y[s_idx] = y_px[base_lid]
        slot_rot[s_idx] = rot_deg[base_lid]
        slot_vis[s_idx] = vis[base_lid]
        slot_act[s_idx] = note_active[base_lid].astype(np.float64)
        for extra_lid, f0, f1 in entries[1:]:
            slot_x[s_idx, f0:f1] = x_px[extra_lid, f0:f1]
            slot_y[s_idx, f0:f1] = y_px[extra_lid, f0:f1]
            slot_rot[s_idx, f0:f1] = rot_deg[extra_lid, f0:f1]
            slot_vis[s_idx, f0:f1] = vis[extra_lid, f0:f1]
            slot_act[s_idx, f0:f1] = note_active[extra_lid, f0:f1].astype(np.float64)

    return slot_x, slot_y, slot_rot, slot_vis, slot_act


def _scan_line_g8_arcs(
    x_line: NDArray[np.float64],
    y_line: NDArray[np.float64],
    rot_line: NDArray[np.float64],
    vis_line: NDArray[np.float64],
    note_act_line: NDArray[np.bool_],
    *,
    n_steps: int,
) -> list[tuple[int, float, float, float]]:
    """扫描单条线上的全部 `G8` 重音法向急停消散扫线弧段。"""
    if float(np.max(vis_line)) < 0.15:
        return []
    n_fine = int(x_line.size)
    half_h = float(RPE_STAGE_HALF_HEIGHT)
    vx = np.diff(x_line, prepend=x_line[0]) / FINE_DT_S
    vy = np.diff(y_line, prepend=y_line[0]) / FINE_DT_S
    speed = np.hypot(vx, vy)
    rad = np.deg2rad(rot_line)
    v_perp = np.abs(-vx * np.sin(rad) + vy * np.cos(rad))
    moving = (vis_line >= 0.12) & (~note_act_line) & ((speed / half_h) >= _G8_MIN_SPEED_NORM_PER_S)

    found: list[tuple[int, float, float, float]] = []
    idx = 0
    while idx < n_fine:
        if not moving[idx]:
            idx += 1
            continue
        start = idx
        while idx < n_fine and moving[idx]:
            idx += 1
        end = idx
        length = end - start
        if not (_G8_MIN_FRAMES <= length <= _G8_MAX_FRAMES):
            continue
        dx_net = float(x_line[end - 1] - x_line[start])
        dy_net = float(y_line[end - 1] - y_line[start])
        dist_norm = math.hypot(dx_net, dy_net) / half_h
        if dist_norm < _G8_MIN_DIST_NORM:
            continue
        peak_frac = float(int(np.argmax(speed[start:end]))) / float(max(length - 1, 1))
        perp_ratio = float(np.sum(v_perp[start:end])) / max(float(np.sum(speed[start:end])), 1e-6)
        alpha_peak = float(np.max(vis_line[start:end]))
        alpha_after = float(np.min(vis_line[end - 1 : min(n_fine, end + 4)]))
        if (
            peak_frac > 0.55
            or perp_ratio < 0.45
            or (alpha_after > 0.72 * alpha_peak and alpha_after > 0.18)
        ):
            continue
        step_idx = min(n_steps - 1, start // FINE_SUBSTEPS)
        dir_angle = math.atan2(dy_net, dx_net)
        found.append(
            (
                step_idx,
                float(np.clip(dist_norm, 0.12, 1.5)),
                math.sin(dir_angle),
                math.cos(dir_angle),
            )
        )
    return found


def _extract_g8_targets(
    x_px: NDArray[np.float64],
    y_px: NDArray[np.float64],
    rot_deg: NDArray[np.float64],
    vis: NDArray[np.float64],
    note_active: NDArray[np.bool_],
    n_steps: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32], int]:
    """在 20 Hz 世界轨迹上检测真实人类的 `G8` 重音法向急停消散扫线事件。"""
    step_events: list[list[tuple[float, float, float]]] = [[] for _ in range(n_steps)]
    total_arcs = 0
    for lid in range(int(x_px.shape[0])):
        for step_idx, amp, d_sin, d_cos in _scan_line_g8_arcs(
            x_px[lid],
            y_px[lid],
            rot_deg[lid],
            vis[lid],
            note_active[lid],
            n_steps=n_steps,
        ):
            step_events[step_idx].append((amp, d_sin, d_cos))
            total_arcs += 1

    g8_trigger = np.zeros(n_steps, dtype=np.float32)
    g8_params = np.zeros((n_steps, 4), dtype=np.float32)
    g8_params[:, 2] = 1.0
    for t, evs in enumerate(step_events):
        if not evs:
            continue
        g8_trigger[t] = 1.0
        mean_sin = float(np.mean([e[1] for e in evs]))
        mean_cos = float(np.mean([e[2] for e in evs]))
        norm = math.hypot(mean_sin, mean_cos)
        if norm < 1e-6:
            mean_sin, mean_cos = 0.0, 1.0
        else:
            mean_sin /= norm
            mean_cos /= norm
        g8_params[t, 0] = float(np.median([e[0] for e in evs]))
        g8_params[t, 1] = mean_sin
        g8_params[t, 2] = mean_cos
        g8_params[t, 3] = float(min(len(evs), 4)) / 4.0
    return g8_trigger, g8_params, total_arcs


def _classify_human_section_archetype(
    *,
    neg_frac: float,
    mean_vis: float,
    mean_wrot_vel: float,
    mean_tilt: float,
    mean_cam_spd: float,
    antic_frac: float,
    mean_act: float,
    cam_energy: float,
) -> StageArchetype:
    arch = StageArchetype.S4_FRAMED_CALM
    if neg_frac >= 0.55 and mean_vis <= 2.4:
        arch = StageArchetype.S0_NEGATIVE_SPACE
    elif mean_wrot_vel >= 38.0 or (mean_tilt >= 42.0 and mean_cam_spd >= 0.9):
        arch = StageArchetype.S3_KINETIC_BURST
    elif antic_frac >= 0.22:
        arch = StageArchetype.S5_ANTICIPATION_BRIDGE
    elif mean_vis >= 6.0 and mean_act >= 1.9:
        arch = StageArchetype.S1_SYM_CLIMAX
    elif cam_energy >= 0.42 and mean_act >= 1.45 and mean_tilt <= 22.0:
        arch = StageArchetype.S6_DUAL_CAMERA_DRIVE
    elif cam_energy >= 0.34:
        arch = StageArchetype.S2_LAYERED_CAMERA
    elif mean_tilt >= 16.0:
        arch = StageArchetype.S7_ANGLED_DIALOGUE
    return arch


def _compute_anticipation_signal(
    slot_vis: NDArray[np.float64],
    slot_act: NDArray[np.float64],
) -> NDArray[np.float64]:
    n_fine = int(slot_vis.shape[1])
    anticipation = np.zeros(n_fine, dtype=np.float64)
    lead_lo = round(0.5 * FINE_RATE_HZ)
    lead_hi = round(1.8 * FINE_RATE_HZ)
    for s_idx in range(NUM_WORK_LINES):
        vis_now = (slot_vis[s_idx] >= 0.15) & (slot_act[s_idx] < 0.5)
        for f in np.flatnonzero(vis_now):
            lo = min(n_fine, int(f) + lead_lo)
            hi = min(n_fine, int(f) + lead_hi)
            if hi > lo and bool(np.any(slot_act[s_idx, lo:hi] > 0.5)):
                anticipation[int(f)] = 1.0
    return anticipation


def _extract_chart_control_sheet(
    structure: AudioStructure,
    cam_fine: NDArray[np.float64],
    cam_r2: NDArray[np.float64],
    vis_all: NDArray[np.float64],
    x_norm_all: NDArray[np.float64],
    y_norm_all: NDArray[np.float64],
    note_active_all: NDArray[np.bool_],
    slot_rot_world: NDArray[np.float64],
    slot_vis: NDArray[np.float64],
    slot_act: NDArray[np.float64],
    g8_trigger: NDArray[np.float32],
) -> GlobalControlSheet:
    """从真实人类谱面的乐段物理统计反演段落级 `GlobalControlSheet` 条件序列。"""
    bounds = structure.section_boundaries_s
    twins = structure.section_twin_groups
    n_fine, n_steps = int(vis_all.shape[1]), int(g8_trigger.shape[0])

    vis_mask = (vis_all >= 0.08) & (np.abs(x_norm_all) <= 1.05) & (np.abs(y_norm_all) <= 1.05)
    vis_count_f = np.sum(vis_mask, axis=0).astype(np.float64)
    decor_count_f = np.sum(vis_mask & (~note_active_all), axis=0).astype(np.float64)
    active_work_f = np.sum(slot_act > 0.5, axis=0).astype(np.float64)
    anticipation_f = _compute_anticipation_signal(slot_vis, slot_act)
    cam_speed_f = (
        np.hypot(
            np.diff(cam_fine[:, 0], prepend=cam_fine[0, 0]) / FINE_DT_S,
            np.diff(cam_fine[:, 1], prepend=cam_fine[0, 1]) / FINE_DT_S,
        )
        + np.abs(np.diff(cam_fine[:, 2], prepend=cam_fine[0, 2]) / FINE_DT_S) / 45.0
    )
    work_abs_rot = np.abs(_wrap_deg_180(slot_rot_world))
    work_rot_vel = (
        np.abs(_wrap_deg_180(np.diff(slot_rot_world, axis=1, prepend=slot_rot_world[:, :1])))
        / FINE_DT_S
    )

    sections: list[DirectorSection] = []
    for idx in range(max(1, len(bounds) - 1)):
        t0, t1 = float(bounds[idx]), float(bounds[idx + 1])
        f0 = max(0, min(n_fine - 1, round(t0 * FINE_RATE_HZ)))
        f1 = max(f0 + 1, min(n_fine, round(t1 * FINE_RATE_HZ)))
        s0 = max(0, min(n_steps - 1, round(t0 * STEP_RATE_HZ)))
        s1 = max(s0 + 1, min(n_steps, round(t1 * STEP_RATE_HZ)))

        mean_vis = float(np.mean(vis_count_f[f0:f1]))
        neg_frac = float(np.mean(vis_count_f[f0:f1] <= 2.0))
        mean_act = float(np.mean(np.maximum(1.0, active_work_f[f0:f1])))
        mean_cam_spd = float(np.mean(cam_speed_f[f0:f1]))
        act_mask_sec = slot_vis[:, f0:f1] >= 0.15
        mean_tilt = (
            float(np.mean(work_abs_rot[:, f0:f1][act_mask_sec]))
            if bool(np.any(act_mask_sec))
            else 0.0
        )
        mean_wrot_vel = (
            float(np.mean(work_rot_vel[:, f0:f1][act_mask_sec]))
            if bool(np.any(act_mask_sec))
            else 0.0
        )
        cam_energy = float(
            np.clip(
                0.55 * float(np.mean(cam_r2[f0:f1])) + 0.45 * min(1.0, mean_cam_spd / 1.1), 0.0, 1.0
            )
        )
        accent_density = float(
            np.clip(float(np.mean(g8_trigger[s0:s1])) * STEP_RATE_HZ / 1.25, 0.0, 1.0)
        )
        arch = _classify_human_section_archetype(
            neg_frac=neg_frac,
            mean_vis=mean_vis,
            mean_wrot_vel=mean_wrot_vel,
            mean_tilt=mean_tilt,
            mean_cam_spd=mean_cam_spd,
            antic_frac=float(np.mean(anticipation_f[f0:f1])),
            mean_act=mean_act,
            cam_energy=cam_energy,
        )
        sections.append(
            DirectorSection(
                section_id=idx,
                start_s=round(t0, 3),
                end_s=round(t1, 3),
                archetype=arch,
                camera_energy=round(cam_energy, 4),
                accent_density=round(accent_density, 4),
                clutter_cap=round(
                    float(np.clip(float(np.mean(decor_count_f[f0:f1])), 0.5, MAX_CLUTTER_CAP)), 4
                ),
                readability_floor=round(float(np.clip(1.0 - mean_tilt / 90.0, 0.5, 1.0)), 4),
                target_active_lines=round(float(np.clip(mean_act, 1.0, float(NUM_WORK_LINES))), 4),
                twin_group_id=int(twins[idx]),
                notes="extracted_from_human_chart",
            ),
        )
    return GlobalControlSheet(
        duration_s=round(float(structure.duration_s), 3),
        style_preset="human_extracted",
        director_source="human_chart_targets",
        sections=sections,
    )


def _inverse_camera_work_poses(
    slot_x: NDArray[np.float64],
    slot_y: NDArray[np.float64],
    slot_rot: NDArray[np.float64],
    slot_vis: NDArray[np.float64],
    slot_act: NDArray[np.float64],
    cam_fine: NDArray[np.float64],
    n_steps: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    half_w = float(RPE_STAGE_HALF_WIDTH)
    half_h = float(RPE_STAGE_HALF_HEIGHT)
    cam_x_px = cam_fine[:, 0] * half_w
    cam_y_px = cam_fine[:, 1] * half_h
    cam_rot_deg = cam_fine[:, 2]
    rad_c = np.deg2rad(cam_rot_deg)
    cos_c, sin_c = np.cos(rad_c), np.sin(rad_c)

    work_pose = np.zeros((n_steps, NUM_WORK_LINES, 3), dtype=np.float32)
    work_vis = np.zeros((n_steps, NUM_WORK_LINES), dtype=np.float32)
    work_act = np.zeros((n_steps, NUM_WORK_LINES), dtype=np.float32)
    for s_idx in range(NUM_WORK_LINES):
        rx = slot_x[s_idx] - cam_x_px
        ry = slot_y[s_idx] - cam_y_px
        rel_x = np.clip((rx * cos_c + ry * sin_c) / half_w, -1.25, 1.25)
        rel_y = np.clip((-rx * sin_c + ry * cos_c) / half_h, -1.25, 1.25)
        rel_r = np.clip(_wrap_deg_180(slot_rot[s_idx] - cam_rot_deg) / ROT_NORM_DEG, -2.5, 2.5)
        work_pose[:, s_idx, 0] = (
            rel_x.reshape(n_steps, FINE_SUBSTEPS).mean(axis=1).astype(np.float32)
        )
        work_pose[:, s_idx, 1] = (
            rel_y.reshape(n_steps, FINE_SUBSTEPS).mean(axis=1).astype(np.float32)
        )
        work_pose[:, s_idx, 2] = (
            rel_r.reshape(n_steps, FINE_SUBSTEPS).mean(axis=1).astype(np.float32)
        )
        work_vis[:, s_idx] = (
            slot_vis[s_idx].reshape(n_steps, FINE_SUBSTEPS).mean(axis=1).astype(np.float32)
        )
        work_act[:, s_idx] = (
            slot_act[s_idx].reshape(n_steps, FINE_SUBSTEPS).max(axis=1).astype(np.float32)
        )
    return work_pose, work_vis, work_act


def extract_route_b_targets(
    chart: PhigrosChart,
    structure: AudioStructure,
    *,
    chart_id: int = 0,
    difficulty: float | None = None,
    info_offset_s: float = 0.0,
) -> RouteBTargets:
    """从真实人类 Phira 谱面与对应 MERT 音频结构提取完整 4 Hz 训练目标。"""
    n_steps = int(structure.n_steps)
    n_fine = n_steps * FINE_SUBSTEPS
    half_w, half_h, alpha_max = (
        float(RPE_STAGE_HALF_WIDTH),
        float(RPE_STAGE_HALF_HEIGHT),
        float(RPE_ALPHA_MAX),
    )

    total_offset_s = float(chart.meta.offset_ms) / 1000.0 + float(info_offset_s)
    t_chart_fine = (np.arange(n_fine, dtype=np.float64) + 0.5) * FINE_DT_S - total_offset_s
    taus_fine = np.asarray(seconds_to_tau(t_chart_fine, chart.bpm_points), dtype=np.float64)

    world = sample_world_tracks(chart, taus_fine).numpy().astype(np.float64)
    x_px, y_px, rot_deg = world[:, :, 0], world[:, :, 1], world[:, :, 2]
    vis_all = np.clip(world[:, :, 3] / alpha_max, 0.0, 1.0)
    for lid, line in enumerate(chart.lines):
        if not line.has_self_alpha_track():
            vis_all[lid, t_chart_fine >= 0.0] = 1.0

    x_norm_all, y_norm_all = x_px / half_w, y_px / half_h
    note_active_all, note_counts, note_spans = _build_real_note_activity(
        chart,
        n_fine,
        total_offset_s=total_offset_s,
    )
    cam_fine, cam_r2 = _fit_virtual_camera_4dof(
        x_norm_all, y_norm_all, rot_deg, vis_all, note_active_all
    )
    slot_x, slot_y, slot_rot, slot_vis, slot_act = _assign_working_slots(
        x_px,
        y_px,
        rot_deg,
        vis_all,
        note_active_all,
        note_counts,
        note_spans,
    )
    work_pose_4hz, work_vis_4hz, work_act_4hz = _inverse_camera_work_poses(
        slot_x,
        slot_y,
        slot_rot,
        slot_vis,
        slot_act,
        cam_fine,
        n_steps,
    )
    cam_4hz = np.stack(
        [
            cam_fine[:, 0].reshape(n_steps, FINE_SUBSTEPS).mean(axis=1),
            cam_fine[:, 1].reshape(n_steps, FINE_SUBSTEPS).mean(axis=1),
            (cam_fine[:, 2] / ROT_NORM_DEG).reshape(n_steps, FINE_SUBSTEPS).mean(axis=1),
            cam_fine[:, 3].reshape(n_steps, FINE_SUBSTEPS).mean(axis=1),
        ],
        axis=-1,
    ).astype(np.float32)

    g8_trigger, g8_params, g8_arcs = _extract_g8_targets(
        x_px, y_px, rot_deg, vis_all, note_active_all, n_steps
    )
    control_sheet = _extract_chart_control_sheet(
        structure,
        cam_fine,
        cam_r2,
        vis_all,
        x_norm_all,
        y_norm_all,
        note_active_all,
        slot_rot,
        slot_vis,
        slot_act,
        g8_trigger,
    )
    resolved_diff = float(
        chart.meta.difficulty
        if difficulty is None and chart.meta.difficulty
        else (difficulty or 14.0),
    )
    stats = {
        "n_lines_raw": float(len(chart.lines)),
        "n_real_notes": float(np.sum(note_counts)),
        "n_note_lines": float(len(note_spans)),
        "cam_r2_mean": round(float(np.mean(cam_r2)), 4),
        "cam_xy_std": round(float(np.std(cam_4hz[:, :2])), 4),
        "cam_rot_std_deg": round(float(np.std(cam_4hz[:, 2]) * ROT_NORM_DEG), 3),
        "work0_vis_frac": round(float(np.mean(work_vis_4hz[:, 0] > 0.1)), 4),
        "g8_arcs": float(g8_arcs),
        "g8_step_rate": round(float(np.mean(g8_trigger)), 4),
    }
    return RouteBTargets(
        chart_id=int(chart_id),
        duration_s=float(structure.duration_s),
        difficulty=resolved_diff,
        n_steps=n_steps,
        cam_pose=cam_4hz,
        work_pose=work_pose_4hz,
        work_vis=work_vis_4hz,
        work_active=work_act_4hz,
        g8_trigger=g8_trigger,
        g8_params=g8_params,
        control_sheet=control_sheet,
        stats=stats,
    )


__all__ = [
    "extract_route_b_targets",
]
