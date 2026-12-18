"""真实/合成 Phigros 谱面的工作线缓动与装饰线时空对称群分析器（v3：向量化世界轨＋严格去假阳性）。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_EVENT_TAIL_BEATS,
    RPE_STAGE_HALF_HEIGHT,
    JudgeLine,
    PhigrosChart,
)
from beatmorph.data.cleaning import clean_chart_for_training
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.field.grid import seconds_to_tau

#: 空间位置匹配容差（与 RFC-0048 R4 宿主垂距口径同源，派生自舞台半高）
_POS_TOL_RPE: float = RPE_STAGE_HALF_HEIGHT / 18.0
_ANGLE_TOL_DEG: float = 6.0
_VISIBLE_ALPHA_RAW: float = RPE_ALPHA_MAX / 255.0
_MIN_OVERLAP_FRAMES: int = 3
_MIN_OVERLAP_RATIO: float = 0.50
_MIN_ORBIT_RADIUS_STRICT: float = RPE_STAGE_HALF_HEIGHT / 12.0
_MIN_ORBIT_RADIUS_GROUP: float = RPE_STAGE_HALF_HEIGHT / 20.0
_MAX_SAMPLE_POINTS: int = 64
_WINDOW_SAMPLE_SIZE: int = 8
_PHASE_WAVE_MIN_CORR: float = 0.84
_PHASE_WAVE_MIN_LAGS: tuple[int, ...] = (1, 2, 3, 4)


@dataclass(frozen=True, slots=True)
class ChartSymmetryReport:
    """单张谱面的工作线复杂度与装饰线时空对称群统计结果。"""

    chart_id: int | None
    total_lines: int
    working_lines: int
    driver_only_lines: int
    decor_lines: int
    working_keyframes_total: int
    working_nonlinear_keyframes: int
    decor_keyframes_total: int
    decor_father_tree_lines: int
    decor_rotational_orbit_lines: int
    decor_lattice_lines: int
    decor_mirror_pair_lines: int
    decor_grouped_any_lines: int
    decor_ungrouped_lines: int
    decor_phase_wave_lines: int = 0
    decor_windowed_grouped_lines: int = 0


def _angle_diff_deg(a: float, b: float, *, mod: float = 360.0) -> float:
    diff = (a - b) % mod
    if diff > 0.5 * mod:
        diff -= mod
    return abs(diff)


def _signed_angle_diff_deg(a: float, b: float) -> float:
    diff = (a - b) % 360.0
    if diff > 180.0:
        diff -= 360.0
    return diff


def _count_line_keyframes(line: JudgeLine) -> tuple[int, int]:
    """返回一条线（普通轨）的 (总非尾哨兵关键帧数, 非线性缓动帧数)。"""
    total = 0
    nonlinear = 0
    for layer in line.event_layers:
        for track_name in ("move_x", "move_y", "rotate", "alpha", "speed"):
            for kf in getattr(layer, track_name):
                if kf.end_time.to_beats() >= RPE_EVENT_TAIL_BEATS:
                    continue
                total += 1
                if kf.easing_type != 1 or kf.bezier:
                    nonlinear += 1
    return total, nonlinear


def resolve_chart_active_beats(
    chart: PhigrosChart,
    *,
    max_duration_s: float | None = None,
) -> float:
    """解析谱面真实有效活跃时长对应的拍数，隔离异常膨胀的 ``META.chartTime``。"""
    non_fake_end_s = max(
        (float(n.t) + float(n.hold_time) for n in chart.notes if not n.is_fake),
        default=0.0,
    )
    note_horizon_s = (non_fake_end_s + 2.0) if non_fake_end_s > 0.0 else 0.0
    meta_dur_s = float(chart.duration_s())

    if max_duration_s is not None and max_duration_s > 0.0:
        dur_s = float(max_duration_s)
    elif note_horizon_s > 2.0 and (
        meta_dur_s <= 1.0 or meta_dur_s > max(note_horizon_s * 1.25 + 5.0, note_horizon_s + 30.0)
    ):
        dur_s = note_horizon_s
    else:
        dur_s = max(1.0, meta_dur_s if meta_dur_s > 1.0 else note_horizon_s)

    horizon_beats = max(4.0, float(seconds_to_tau(dur_s, chart.bpm_points)))
    max_kf_beat = 0.0
    for line in chart.lines:
        for layer in line.event_layers:
            for track_name in ("move_x", "move_y", "rotate", "alpha"):
                for kf in getattr(layer, track_name):
                    et = kf.end_time.to_beats()
                    if et < RPE_EVENT_TAIL_BEATS:
                        max_kf_beat = max(max_kf_beat, et)
                    st = kf.start_time.to_beats()
                    if st < RPE_EVENT_TAIL_BEATS:
                        max_kf_beat = max(max_kf_beat, st)

    if any(not n.is_fake for n in chart.notes):
        return max(4.0, min(horizon_beats * 1.10, max(horizon_beats, max_kf_beat)))
    return max(4.0, horizon_beats, max_kf_beat)


@dataclass(frozen=True, slots=True)
class _SampledLine:
    line_id: int
    xs: NDArray[np.float64]
    ys: NDArray[np.float64]
    rots: NDArray[np.float64]
    active: NDArray[np.bool_]
    active_count: int


def _sample_lines_vectorized(
    chart: PhigrosChart,
    line_ids: Sequence[int],
    sample_beats: NDArray[np.float64],
) -> list[_SampledLine]:
    if not line_ids:
        return []
    tr = sample_world_tracks(chart, sample_beats).numpy().astype(np.float64)
    alpha_world = tr[:, :, 3].copy()
    for lid in line_ids:
        for anc in chart.lines[lid].ancestry(chart)[1:]:
            alpha_world[lid] += tr[anc.line_id, :, 3]

    sampled: list[_SampledLine] = []
    for lid in line_ids:
        act = alpha_world[lid] > _VISIBLE_ALPHA_RAW
        sampled.append(
            _SampledLine(
                line_id=lid,
                xs=tr[lid, :, 0],
                ys=tr[lid, :, 1],
                rots=tr[lid, :, 2],
                active=act,
                active_count=int(np.sum(act)),
            ),
        )
    return sampled


def _active_centroids(
    sampled: list[_SampledLine], n_frames: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    cxs = np.zeros(n_frames, dtype=np.float64)
    cys = np.zeros(n_frames, dtype=np.float64)
    if not sampled:
        return cxs, cys
    xs_mat = np.stack([line.xs for line in sampled], axis=0)
    ys_mat = np.stack([line.ys for line in sampled], axis=0)
    act_mat = np.stack([line.active for line in sampled], axis=0)
    counts = np.sum(act_mat, axis=0)
    valid = counts > 0
    cxs[valid] = np.sum(np.where(act_mat, xs_mat, 0.0), axis=0)[valid] / counts[valid]
    cys[valid] = np.sum(np.where(act_mat, ys_mat, 0.0), axis=0)[valid] / counts[valid]
    return cxs, cys


def _overlap_indices(
    a: _SampledLine,
    b: _SampledLine,
    *,
    lo: int = 0,
    hi: int | None = None,
    min_frames: int = _MIN_OVERLAP_FRAMES,
) -> list[int]:
    end = int(a.active.shape[0]) if hi is None else hi
    act_a = int(np.sum(a.active[lo:end]))
    act_b = int(np.sum(b.active[lo:end]))
    if act_a < min_frames or act_b < min_frames:
        return []
    overlap = [k for k in range(lo, end) if bool(a.active[k]) and bool(b.active[k])]
    min_active = min(act_a, act_b)
    if len(overlap) < min_frames or (len(overlap) / max(1, min_active)) < _MIN_OVERLAP_RATIO:
        return []
    return overlap


def _is_mirror_pair(a: _SampledLine, b: _SampledLine, overlap: list[int]) -> bool:
    """检测 X 镜像 / Y 镜像 / 原点中心反演三类双线对称关系。"""
    n = len(overlap)
    x_mir = 0
    y_mir = 0
    central = 0
    for k in overlap:
        xa, ya, ra = float(a.xs[k]), float(a.ys[k]), float(a.rots[k])
        xb, yb, rb = float(b.xs[k]), float(b.ys[k]), float(b.rots[k])
        if (
            abs(xa - xb) <= _POS_TOL_RPE
            and abs(ya + yb) <= _POS_TOL_RPE
            and _angle_diff_deg(ra, -rb, mod=180.0) <= _ANGLE_TOL_DEG
        ):
            x_mir += 1
        if (
            abs(xa + xb) <= _POS_TOL_RPE
            and abs(ya - yb) <= _POS_TOL_RPE
            and _angle_diff_deg(ra, -rb, mod=180.0) <= _ANGLE_TOL_DEG
        ):
            y_mir += 1
        if (
            abs(xa + xb) <= _POS_TOL_RPE
            and abs(ya + yb) <= _POS_TOL_RPE
            and _angle_diff_deg(ra, rb, mod=180.0) <= _ANGLE_TOL_DEG
        ):
            central += 1
    threshold = max(_MIN_OVERLAP_FRAMES, math.ceil(0.85 * n))
    return max(x_mir, y_mir, central) >= threshold


def _is_lattice_pair(a: _SampledLine, b: _SampledLine, overlap: list[int]) -> bool:
    """检测共角恒间距平行平移晶格或 ±θ 恒距对称菱形晶格（抑制随机直线误判）。"""
    if len(overlap) < _MIN_OVERLAP_FRAMES:
        return False
    idx = np.asarray(overlap, dtype=np.int64)
    dx = b.xs[idx] - a.xs[idx]
    dy = b.ys[idx] - a.ys[idx]
    dists = np.hypot(dx, dy)
    if float(np.mean(dists)) <= 0.5 * _POS_TOL_RPE:
        return False

    ra_arr = a.rots[idx]
    rb_arr = b.rots[idx]
    same_dir = all(
        _angle_diff_deg(float(ra), float(rb), mod=180.0) <= _ANGLE_TOL_DEG
        for ra, rb in zip(ra_arr, rb_arr, strict=True)
    )
    mirror_dir = all(
        _angle_diff_deg(float(ra), -float(rb), mod=180.0) <= _ANGLE_TOL_DEG
        for ra, rb in zip(ra_arr, rb_arr, strict=True)
    )
    if not (same_dir or mirror_dir):
        return False

    if same_dir:
        rads = np.radians(ra_arr)
        normal_dist = -dx * np.sin(rads) + dy * np.cos(rads)
        tangential_dist = dx * np.cos(rads) + dy * np.sin(rads)
        return (
            float(np.std(normal_dist)) <= 0.45 * _POS_TOL_RPE
            and float(np.std(tangential_dist)) <= 0.45 * _POS_TOL_RPE
        )
    return float(np.std(dists)) <= 0.25 * _POS_TOL_RPE and float(np.mean(dists)) >= _POS_TOL_RPE


def _orbit_delta_deg(
    a: _SampledLine,
    b: _SampledLine,
    overlap: list[int],
    cx_arr: NDArray[np.float64] | None,
    cy_arr: NDArray[np.float64] | None,
    *,
    min_radius: float,
    require_angle_lock: bool = False,
) -> float | None:
    """若 (a, b) 在 overlap 上围绕指定中心呈等半径恒角差旋转，返回角差 (deg)，否则 None。"""
    n = len(overlap)
    radii_match = 0
    deltas: list[float] = []
    rot_deltas: list[float] = []
    for k in overlap:
        cx = 0.0 if cx_arr is None else float(cx_arr[k])
        cy = 0.0 if cy_arr is None else float(cy_arr[k])
        ax, ay = float(a.xs[k]) - cx, float(a.ys[k]) - cy
        bx, by = float(b.xs[k]) - cx, float(b.ys[k]) - cy
        ra = math.hypot(ax, ay)
        rb = math.hypot(bx, by)
        tol = min(_POS_TOL_RPE, 0.18 * 0.5 * (ra + rb))
        if ra >= min_radius and rb >= min_radius and abs(ra - rb) <= tol:
            radii_match += 1
            phi_a = math.degrees(math.atan2(ay, ax))
            phi_b = math.degrees(math.atan2(by, bx))
            deltas.append(_signed_angle_diff_deg(phi_a, phi_b))
            rot_deltas.append(_signed_angle_diff_deg(float(a.rots[k]), float(b.rots[k])))
    if radii_match < max(_MIN_OVERLAP_FRAMES, math.ceil(0.85 * n)) or not deltas:
        return None
    ref = deltas[0]
    if abs(ref) < 12.0:
        return None
    if not all(_angle_diff_deg(d, ref, mod=360.0) <= 5.0 for d in deltas):
        return None
    if require_angle_lock:
        tangential_lock = all(
            _angle_diff_deg(rd, ref, mod=180.0) <= 2.0 * _ANGLE_TOL_DEG for rd in rot_deltas
        )
        parallel_lock = all(
            _angle_diff_deg(rd, 0.0, mod=180.0) <= _ANGLE_TOL_DEG for rd in rot_deltas
        )
        if not (tangential_lock or parallel_lock):
            return None
    return abs(ref)


def _is_rotational_orbit_pair(
    a: _SampledLine,
    b: _SampledLine,
    overlap: list[int],
    cxs: NDArray[np.float64],
    cys: NDArray[np.float64],
    *,
    min_radius: float,
    require_angle_lock: bool = False,
) -> tuple[bool, bool]:
    """检测绕原点或质心的等半径旋转轨道，返回 ``(is_orbit, is_antipodal_180)``。"""
    delta_origin = _orbit_delta_deg(
        a,
        b,
        overlap,
        None,
        None,
        min_radius=min_radius,
        require_angle_lock=require_angle_lock,
    )
    if delta_origin is not None:
        return True, abs(delta_origin - 180.0) <= _ANGLE_TOL_DEG
    delta_cent = _orbit_delta_deg(
        a,
        b,
        overlap,
        cxs,
        cys,
        min_radius=min_radius,
        require_angle_lock=True,
    )
    if delta_cent is not None:
        return True, False
    return False, False


def _has_oscillation(arr: NDArray[np.float64], std_val: float) -> bool:
    """要求序列存在至少 1 次显著导数变号（拐点），彻底拒绝单调随机直线。"""
    diffs = np.diff(arr)
    sig_steps = diffs[np.abs(diffs) > 0.15 * std_val]
    if sig_steps.size < 3:
        return False
    signs = np.sign(sig_steps)
    return int(np.sum(signs[1:] != signs[:-1])) >= 1


def _max_lagged_corr(sa: NDArray[np.float64], sb: NDArray[np.float64], *, min_std: float) -> bool:
    std_a = float(np.std(sa))
    std_b = float(np.std(sb))
    if std_a < min_std or std_b < min_std:
        return False
    if not (_has_oscillation(sa, std_a) and _has_oscillation(sb, std_b)):
        return False
    n = int(sa.size)
    for lag in _PHASE_WAVE_MIN_LAGS:
        if n - lag < 5:
            continue
        for x, y in ((sa[:-lag], sb[lag:]), (sa[lag:], sb[:-lag])):
            xc = x - float(np.mean(x))
            yc = y - float(np.mean(y))
            denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
            if denom > 1e-8 and float(np.dot(xc, yc)) / denom >= _PHASE_WAVE_MIN_CORR:
                return True
    return False


def _is_phase_wave_pair(a: _SampledLine, b: _SampledLine, overlap: list[int]) -> bool:
    """检测空间分离、真实振荡且存在非零时间相位延迟的高相关波浪线对。"""
    if len(overlap) < 6:
        return False
    idx = np.asarray(overlap, dtype=np.int64)
    dists = np.hypot(a.xs[idx] - b.xs[idx], a.ys[idx] - b.ys[idx])
    if float(np.mean(dists)) <= 0.5 * _POS_TOL_RPE:
        return False
    if _max_lagged_corr(a.ys[idx], b.ys[idx], min_std=8.0):
        return True
    return _max_lagged_corr(a.rots[idx], b.rots[idx], min_std=4.0)


def _split_kept_and_decor_lines(chart: PhigrosChart) -> tuple[set[int], int, int]:
    """区分保留工作线/父线与纯装饰线，返回 (kept_set, n_work, n_driver)。"""
    if chart.notes:
        try:
            cleaned = clean_chart_for_training(chart)
            kept_set = set(cleaned.kept_line_ids)
            n_driver = len(cleaned.driver_only_lines)
            return kept_set, len(kept_set) - n_driver, n_driver
        except ValueError:
            pass
    kept_set = {idx for idx, line in enumerate(chart.lines) if line.is_cover == 1}
    return kept_set, len(kept_set), 0


def _collect_pulse_signatures(
    sampled: list[_SampledLine],
    *,
    lo: int,
    n_frames: int,
) -> dict[tuple[bool, ...], list[int]]:
    span = max(0, n_frames - lo)
    pulse_sigs: dict[tuple[bool, ...], list[int]] = {}
    if span < 4:
        return pulse_sigs
    for line in sampled:
        seg = line.active[lo:n_frames]
        act_cnt = int(np.sum(seg))
        if 1 <= act_cnt <= (span - 1):
            sig = tuple(bool(v) for v in seg)
            pulse_sigs.setdefault(sig, []).append(line.line_id)
    return pulse_sigs


def _pair_symmetry_sets(
    sampled: list[_SampledLine],
    cxs: NDArray[np.float64],
    cys: NDArray[np.float64],
    *,
    lo: int = 0,
    hi: int | None = None,
    require_multinode_in_window: bool = False,
) -> tuple[set[int], set[int], set[int], set[int]]:
    """两两比对采样轨迹，识别旋转轨道、晶格、镜像与相位延迟波集合。"""
    n_frames = (int(sampled[0].active.shape[0]) if sampled else 0) if hi is None else hi
    span = max(0, n_frames - lo)
    min_ov = 6 if (require_multinode_in_window and span >= 6) else _MIN_OVERLAP_FRAMES
    min_rad = (
        _MIN_ORBIT_RADIUS_GROUP if not require_multinode_in_window else _MIN_ORBIT_RADIUS_STRICT
    )

    rotational_set: set[int] = set()
    lattice_set: set[int] = set()
    mirror_set: set[int] = set()
    wave_set: set[int] = set()
    orb_adj: dict[int, set[int]] = {s.line_id: set() for s in sampled}
    lat_adj: dict[int, set[int]] = {s.line_id: set() for s in sampled}

    for i in range(len(sampled)):
        for j in range(i + 1, len(sampled)):
            a, b = sampled[i], sampled[j]
            overlap = _overlap_indices(a, b, lo=lo, hi=hi, min_frames=min_ov)
            if not overlap:
                continue
            _classify_pair(
                a,
                b,
                overlap=overlap,
                cxs=cxs,
                cys=cys,
                min_rad=min_rad,
                require_multinode_in_window=require_multinode_in_window,
                rotational_set=rotational_set,
                lattice_set=lattice_set,
                mirror_set=mirror_set,
                wave_set=wave_set,
                orb_adj=orb_adj,
                lat_adj=lat_adj,
            )

    for adj, target_set in ((orb_adj, rotational_set), (lat_adj, lattice_set)):
        for lid, nbrs in adj.items():
            if len(nbrs) >= 2:
                target_set.add(lid)
                target_set.update(nbrs)

    for members in _collect_pulse_signatures(sampled, lo=lo, n_frames=n_frames).values():
        if len(members) >= 3:
            lattice_set.update(members)

    return rotational_set, lattice_set, mirror_set, wave_set


def _classify_pair(
    a: _SampledLine,
    b: _SampledLine,
    *,
    overlap: list[int],
    cxs: NDArray[np.float64],
    cys: NDArray[np.float64],
    min_rad: float,
    require_multinode_in_window: bool,
    rotational_set: set[int],
    lattice_set: set[int],
    mirror_set: set[int],
    wave_set: set[int],
    orb_adj: dict[int, set[int]],
    lat_adj: dict[int, set[int]],
) -> None:
    is_orb, is_antipodal = _is_rotational_orbit_pair(
        a,
        b,
        overlap,
        cxs,
        cys,
        min_radius=min_rad,
        require_angle_lock=require_multinode_in_window,
    )
    if is_orb:
        if not require_multinode_in_window or is_antipodal:
            rotational_set.update((a.line_id, b.line_id))
        else:
            orb_adj[a.line_id].add(b.line_id)
            orb_adj[b.line_id].add(a.line_id)
    if _is_lattice_pair(a, b, overlap):
        if not require_multinode_in_window or len(overlap) >= 10:
            lattice_set.update((a.line_id, b.line_id))
        else:
            lat_adj[a.line_id].add(b.line_id)
            lat_adj[b.line_id].add(a.line_id)
    if _is_mirror_pair(a, b, overlap):
        mirror_set.update((a.line_id, b.line_id))
    if _is_phase_wave_pair(a, b, overlap):
        wave_set.update((a.line_id, b.line_id))


def compute_stage_ensemble_symmetry(
    chart: PhigrosChart,
    *,
    eval_line_ids: Sequence[int],
    candidate_line_ids: Sequence[int],
    total_beats: float,
) -> float:
    """计算 ``eval_line_ids`` 在全域候选舞台线集合中参与有组织编组/对称表演的比例。"""
    if not eval_line_ids or not candidate_line_ids:
        return 0.0

    cand_list = list(dict.fromkeys(int(lid) for lid in candidate_line_ids))
    cand_set = set(cand_list)
    organized: set[int] = set()

    for lid in cand_list:
        line = chart.lines[lid]
        has_ext = any(
            any(
                kf.end_time.to_beats() < RPE_EVENT_TAIL_BEATS
                for kf in getattr(line.extended, field_name)
            )
            for field_name in ("scale_x", "scale_y", "color", "text", "incline")
        )
        if (line.father >= 0 and line.father in cand_set) or has_ext:
            organized.add(lid)
            if line.father >= 0 and line.father in cand_set:
                organized.add(line.father)
        elif line.texture not in ("line.png", ""):
            organized.add(lid)

    n_samples = min(_MAX_SAMPLE_POINTS, max(16, math.ceil(total_beats / 2.0)))
    sample_beats = np.linspace(0.0, max(4.0, float(total_beats)), n_samples, dtype=np.float64)
    sampled = _sample_lines_vectorized(chart, cand_list, sample_beats)
    cxs, cys = _active_centroids(sampled, n_samples)

    g_rot, g_lat, g_mir, g_wave = _pair_symmetry_sets(
        sampled,
        cxs,
        cys,
        require_multinode_in_window=False,
    )
    organized |= g_rot | g_lat | g_mir | g_wave

    for w_lo in range(0, n_samples, _WINDOW_SAMPLE_SIZE):
        w_hi = min(n_samples, w_lo + _WINDOW_SAMPLE_SIZE)
        if w_hi - w_lo < 4:
            continue
        w_rot, w_lat, w_mir, w_wave = _pair_symmetry_sets(
            sampled,
            cxs,
            cys,
            lo=w_lo,
            hi=w_hi,
            require_multinode_in_window=True,
        )
        organized |= w_rot | w_lat | w_mir | w_wave

    eval_set = {int(lid) for lid in eval_line_ids}
    return len(organized & eval_set) / float(len(eval_set))


def analyze_chart_symmetry(
    chart: PhigrosChart,
    *,
    max_duration_s: float | None = None,
) -> ChartSymmetryReport:
    """分析单张 PhigrosChart 的工作线复杂度与装饰线时空对称群分布。"""
    total_lines = len(chart.lines)
    kept_set, n_work, n_driver = _split_kept_and_decor_lines(chart)

    work_kfs = 0
    work_nonlin = 0
    for lid in sorted(kept_set):
        tot, nl = _count_line_keyframes(chart.lines[lid])
        work_kfs += tot
        work_nonlin += nl

    decor_ids = [lid for lid in range(total_lines) if lid not in kept_set]
    decor_set = set(decor_ids)
    decor_kfs = sum(_count_line_keyframes(chart.lines[lid])[0] for lid in decor_ids)

    father_tree_set: set[int] = set()
    for lid in decor_ids:
        father = chart.lines[lid].father
        if father in decor_set:
            father_tree_set.update((lid, father))

    total_beats = resolve_chart_active_beats(chart, max_duration_s=max_duration_s)
    n_samples = min(_MAX_SAMPLE_POINTS, max(16, math.ceil(total_beats / 2.0)))
    sample_beats = np.linspace(0.0, total_beats, n_samples, dtype=np.float64)
    sampled = _sample_lines_vectorized(chart, decor_ids, sample_beats)
    cxs, cys = _active_centroids(sampled, n_samples)
    rotational_set, lattice_set, mirror_set, wave_set = _pair_symmetry_sets(
        sampled,
        cxs,
        cys,
        require_multinode_in_window=False,
    )

    windowed_grouped: set[int] = set(father_tree_set)
    for w_lo in range(0, n_samples, _WINDOW_SAMPLE_SIZE):
        w_hi = min(n_samples, w_lo + _WINDOW_SAMPLE_SIZE)
        if w_hi - w_lo < 4:
            continue
        w_rot, w_lat, w_mir, w_wave = _pair_symmetry_sets(
            sampled,
            cxs,
            cys,
            lo=w_lo,
            hi=w_hi,
            require_multinode_in_window=True,
        )
        windowed_grouped |= w_rot | w_lat | w_mir | w_wave

    grouped_any = father_tree_set | rotational_set | lattice_set | mirror_set | wave_set
    windowed_grouped |= grouped_any
    return ChartSymmetryReport(
        chart_id=chart.source.chart_id,
        total_lines=total_lines,
        working_lines=n_work,
        driver_only_lines=n_driver,
        decor_lines=len(decor_ids),
        working_keyframes_total=work_kfs,
        working_nonlinear_keyframes=work_nonlin,
        decor_keyframes_total=decor_kfs,
        decor_father_tree_lines=len(father_tree_set),
        decor_rotational_orbit_lines=len(rotational_set),
        decor_lattice_lines=len(lattice_set),
        decor_mirror_pair_lines=len(mirror_set),
        decor_grouped_any_lines=len(grouped_any),
        decor_ungrouped_lines=len(decor_ids) - len(grouped_any),
        decor_phase_wave_lines=len(wave_set),
        decor_windowed_grouped_lines=len(windowed_grouped),
    )


__all__ = [
    "ChartSymmetryReport",
    "analyze_chart_symmetry",
    "compute_stage_ensemble_symmetry",
    "resolve_chart_active_beats",
]
