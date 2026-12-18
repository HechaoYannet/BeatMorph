"""Route B v3 统一表演引擎（8 大经典建筑编队算子 + 5 大外围余光呼应扩展算子 + 槽位池复用）。

核心架构铁律：
1. **经典轨（`VisualChannel.CLASSIC`）与扩展轨（`VisualChannel.EXTENDED`）物理绝对隔离**：
   - 经典池最多 `2` 个隐藏 `PivotRig`（`alpha=0`）+ `<= 14` 条纯 `line.png` 装饰线
     （`scaleX=1, scaleY=1`，`ExtendedLayer()` 恒空）；
   - 扩展池独占 `<= 6` 条 `ExtAccent_*`（`z_order=-5, is_cover=0`），启用 `scaleX/scaleY/color`；
   - 当 `plan.enable_extended == False` 时**完全跳过扩展编译分支**，零扩展线输出，经典轨与工作线
     保持逐比特完全一致（完美回退）。
2. **扩展轨三大铁律编译期硬保证**：
   - 仅在 `POST_CLIMAX_REST`（高潮后间歇休息）与 `RISING_PROGRESSION`（能量爬升进行）出场；
   - 强制时间轴呼应对称（每条 cue 必成对发射 Call + 延迟镜像 Response，严禁孤立单侧闪现）；
   - 单次脉冲严格短促（`<= 1.25 s`，推荐 `0.35–0.75 s`）且全部坐标强制投影于声明的
     `PeripheralZone` 余光走廊，严禁侵入中央落键神圣区。
3. **Phira (`prpr`) 零黑屏引擎契约**：
   - 全部非空轨（含 `ExtendedLayer` 的 `scale_x` / `scale_y` / `color`）一律自 exact
     `Beat(0, 0, 1)` 无空洞连续覆盖至 `end_beat`；全部秒↔拍换算严格经 `seconds_to_tau` +
     `beat_from_tau`。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import (
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    Beat,
    BpmPoint,
    EventKeyframe,
    EventLayer,
    EventValue,
    ExtendedLayer,
    JudgeLine,
)
from beatmorph.core.contracts.phigros import normalize_easing_type
from beatmorph.field.grid import seconds_to_tau
from beatmorph.io.formats.rpejson.writer import beat_from_tau
from beatmorph_liner.route_b.expr_sandbox import (
    evaluate_parametric_spec,
    is_point_in_peripheral_zone,
    is_point_outside_sacred_center,
    project_to_peripheral_zone,
)
from beatmorph_liner.route_b.rag_library import (
    HumanMotifRagIndex,
    build_rag_clip_track_keyframes,
    default_builtin_rag_index,
)
from beatmorph_liner.route_b.scene_ir import (
    DEFAULT_EXTENDED_PALETTE,
    EXTENDED_MAX_ALPHA,
    EXTENDED_MAX_SINGLE_PULSE_S,
    ChoreographyDirectorPlan,
    ClassicSceneOp,
    DecorSceneCue,
    ExtendedAccentOp,
    ExtendedPlacementPhase,
    ParametricExprSpec,
    PeripheralZone,
    TemporalSymmetryMode,
    VisualChannel,
)
from beatmorph_liner.route_b.schema import (
    FINE_DT_S,
    STEP_DT_S,
    STEP_RATE_HZ,
    AudioStructure,
    DirectorSection,
    GlobalControlSheet,
    RouteBPrediction,
    StageArchetype,
)

_ZERO_BEAT: Final[Beat] = Beat(i=0, n=0, d=1)
_DEFAULT_SPEED: Final[float] = 10.0
_EASE_LINEAR: Final[int] = 1
_EASE_OUT_QUAD: Final[int] = 4
_EASE_IN_QUAD: Final[int] = 5
_EASE_IN_OUT_SINE: Final[int] = 6
_EASE_OUT_CUBIC: Final[int] = 8
_EASE_IN_CUBIC: Final[int] = 9
_EASE_OUT_CIRC: Final[int] = 18

#: 槽位池硬容量上限（防线数膨胀且物理分池）
MAX_CLASSIC_PIVOT_RIGS: Final[int] = 2
MAX_PIVOT_CHILD_SLOTS: Final[tuple[int, int]] = (4, 2)
MAX_CLASSIC_FREE_SLOTS: Final[int] = 8  # 6 pivot children + 8 free = 14 classic visual lines max
MAX_EXTENDED_SLOTS: Final[int] = 6
_SLOT_MIN_GAP_S: Final[float] = 0.08
_WHITE_RGB: Final[tuple[int, int, int]] = (255, 255, 255)


@dataclass(frozen=True, slots=True)
class DecorCompileStats:
    """Route B v3 表演引擎编译遥测（经典轨与扩展轨分项审计）。"""

    n_classic_cues: int
    n_extended_cues: int
    extended_enabled: bool
    n_classic_lines: int
    n_pivot_rigs: int
    n_extended_lines: int
    n_rag_clips_used: int
    n_parametric_cues: int
    extended_peripheral_ok: bool
    extended_max_pulse_s: float
    n_antiphonal_pairs: int
    peak_simultaneous_classic: int
    classic_op_counts: tuple[tuple[str, int], ...] = ()
    extended_op_counts: tuple[tuple[str, int], ...] = ()
    n_g4_rotating_accents: int = 0


@dataclass(slots=True)
class _TrackEpisode:
    """单个槽位上的一段非重叠演出区间。"""

    start_s: float
    end_s: float
    x: list[EventKeyframe]
    y: list[EventKeyframe]
    rot: list[EventKeyframe]
    alpha: list[EventKeyframe]
    scale_x: list[EventKeyframe] = field(default_factory=list)
    scale_y: list[EventKeyframe] = field(default_factory=list)
    color: list[EventKeyframe] = field(default_factory=list)


class _IntervalSlotPool:
    """基于区间图的贪心槽位复用池（同槽位严禁时间重叠）。"""

    def __init__(self, capacity: int, *, min_gap_s: float = _SLOT_MIN_GAP_S) -> None:
        self.capacity = capacity
        self.min_gap_s = min_gap_s
        self.slots: list[list[_TrackEpisode]] = [[] for _ in range(capacity)]
        self.intervals: list[tuple[float, float]] = []

    def _slot_free(self, slot_idx: int, start_s: float, end_s: float) -> bool:
        g = self.min_gap_s
        return all(
            end_s + g <= ep.start_s or start_s >= ep.end_s + g for ep in self.slots[slot_idx]
        )

    def allocate(self, episode: _TrackEpisode) -> int | None:
        if not episode.alpha or episode.end_s <= episode.start_s + 0.04:
            return None
        for idx in range(self.capacity):
            if self._slot_free(idx, episode.start_s, episode.end_s):
                self.slots[idx].append(episode)
                self.intervals.append((episode.start_s, episode.end_s))
                return idx
        return None

    def peak_simultaneous(self) -> int:
        if not self.intervals:
            return 0
        events: list[tuple[float, int]] = []
        for a, b in self.intervals:
            events.append((a, 1))
            events.append((b, -1))
        events.sort(key=lambda pair: (pair[0], pair[1]))
        peak = cur = 0
        for _t, d in events:
            cur += d
            peak = max(peak, cur)
        return peak


def _beat_at(t_s: float, bpm_points: Sequence[BpmPoint]) -> Beat:
    return beat_from_tau(max(0.0, float(seconds_to_tau(max(0.0, float(t_s)), bpm_points))))


def _const_value_track(value: EventValue, end_beat: Beat) -> list[EventKeyframe]:
    resolved_end = end_beat if end_beat.to_beats() > 0.0 else Beat(i=1, n=0, d=1)
    return [
        EventKeyframe(
            start_time=_ZERO_BEAT,
            end_time=resolved_end,
            start=value,
            end=value,
            easing_type=_EASE_LINEAR,
        )
    ]


def _ensure_full_coverage_any(
    kfs: Sequence[EventKeyframe],
    *,
    start_val: EventValue,
    end_beat: Beat,
) -> list[EventKeyframe]:
    """统一无空洞覆盖守卫（同时支持浮点数值轨与 RGB 三元组 `color` 轨）。"""
    resolved_end = end_beat if end_beat.to_beats() > 0.0 else Beat(i=1, n=0, d=1)
    if not kfs:
        return _const_value_track(start_val, resolved_end)
    ordered = sorted(kfs, key=lambda kf: (kf.start_time.to_beats(), kf.end_time.to_beats()))
    out: list[EventKeyframe] = []
    if ordered[0].start_time.to_beats() > 0.0:
        out.append(
            EventKeyframe(
                start_time=_ZERO_BEAT,
                end_time=ordered[0].start_time,
                start=start_val,
                end=start_val,
                easing_type=_EASE_LINEAR,
            )
        )
    for kf in ordered:
        cur = kf
        if out:
            prev = out[-1]
            pb, cb = prev.end_time.to_beats(), cur.start_time.to_beats()
            if cb > pb:
                out.append(
                    EventKeyframe(
                        start_time=prev.end_time,
                        end_time=cur.start_time,
                        start=prev.end,
                        end=prev.end,
                        easing_type=_EASE_LINEAR,
                    )
                )
            elif cb < pb:
                cur = cur.model_copy(update={"start_time": prev.end_time})
        if cur.end_time.to_beats() > cur.start_time.to_beats():
            out.append(cur)
    if not out:
        return _const_value_track(start_val, resolved_end)
    last = out[-1]
    if last.end_time.to_beats() < resolved_end.to_beats():
        out.append(
            EventKeyframe(
                start_time=last.end_time,
                end_time=resolved_end,
                start=last.end,
                end=last.end,
                easing_type=_EASE_LINEAR,
            )
        )
    return out


def _make_kf(
    t0: float,
    t1: float,
    v0: EventValue,
    v1: EventValue,
    easing: int,
    bpm_points: Sequence[BpmPoint],
) -> EventKeyframe | None:
    if t1 <= t0 + 0.015:
        return None
    b0 = _ZERO_BEAT if t0 <= 1e-6 else _beat_at(t0, bpm_points)
    b1 = _beat_at(t1, bpm_points)
    if b1.to_beats() <= b0.to_beats():
        return None
    return EventKeyframe(
        start_time=b0,
        end_time=b1,
        start=v0,
        end=v1,
        easing_type=normalize_easing_type(easing),
    )


def _append_kf(
    target: list[EventKeyframe],
    t0: float,
    t1: float,
    v0: EventValue,
    v1: EventValue,
    easing: int,
    bpm_points: Sequence[BpmPoint],
) -> None:
    kf = _make_kf(t0, t1, v0, v1, easing, bpm_points)
    if kf is not None:
        target.append(kf)


def _build_fade_alpha(
    t0: float,
    t1: float,
    peak_alpha: float,
    bpm_points: Sequence[BpmPoint],
    *,
    in_frac: float = 0.20,
    out_frac: float = 0.25,
    ease_in: int = _EASE_OUT_QUAD,
    ease_out: int = _EASE_IN_CUBIC,
) -> list[EventKeyframe]:
    dur = t1 - t0
    if dur <= 0.05:
        return []
    t_in = min(t1 - 0.03, t0 + max(0.04, dur * in_frac))
    t_out = max(t_in + 0.01, t1 - max(0.05, dur * out_frac))
    kfs: list[EventKeyframe] = []
    _append_kf(kfs, t0, t_in, 0.0, round(peak_alpha, 1), ease_in, bpm_points)
    if t_out > t_in + 0.02:
        _append_kf(
            kfs, t_in, t_out, round(peak_alpha, 1), round(peak_alpha, 1), _EASE_LINEAR, bpm_points
        )
    _append_kf(kfs, t_out, t1, round(peak_alpha, 1), 0.0, ease_out, bpm_points)
    return kfs


def _polyline_to_kfs(
    t_abs: NDArray[np.float64],
    vals: NDArray[np.float64],
    easing: int,
    bpm_points: Sequence[BpmPoint],
    *,
    decimals: int = 2,
) -> list[EventKeyframe]:
    kfs: list[EventKeyframe] = []
    n = int(t_abs.size)
    for i in range(n - 1):
        _append_kf(
            kfs,
            float(t_abs[i]),
            float(t_abs[i + 1]),
            round(float(vals[i]), decimals),
            round(float(vals[i + 1]), decimals),
            easing,
            bpm_points,
        )
    return kfs


def _finalize_slot_episodes(
    episodes: Sequence[_TrackEpisode],
    *,
    line_id: int,
    name: str,
    father: int,
    z_order: int,
    end_beat: Beat,
    is_extended: bool,
) -> JudgeLine:
    ordered = sorted(episodes, key=lambda ep: ep.start_s)
    xs = [kf for ep in ordered for kf in ep.x]
    ys = [kf for ep in ordered for kf in ep.y]
    rs = [kf for ep in ordered for kf in ep.rot]
    alphas = [kf for ep in ordered for kf in ep.alpha]

    def _first_num(kfs: list[EventKeyframe], default: float = 0.0) -> float:
        if kfs and isinstance(kfs[0].start, int | float):
            return float(kfs[0].start)
        return default

    layer0 = EventLayer(
        layer_index=0,
        move_x=_ensure_full_coverage_any(xs, start_val=_first_num(xs), end_beat=end_beat),
        move_y=_ensure_full_coverage_any(ys, start_val=_first_num(ys), end_beat=end_beat),
        rotate=_ensure_full_coverage_any(rs, start_val=_first_num(rs), end_beat=end_beat),
        alpha=_ensure_full_coverage_any(alphas, start_val=0.0, end_beat=end_beat),
        speed=_const_value_track(_DEFAULT_SPEED, end_beat),
    )

    if not is_extended:
        return JudgeLine(
            line_id=line_id,
            name=name,
            father=father,
            rotate_with_father=(father >= 0),
            is_cover=0,
            z_order=z_order,
            event_layers=[layer0],
        )

    sxs = [kf for ep in ordered for kf in ep.scale_x]
    sys_ = [kf for ep in ordered for kf in ep.scale_y]
    cols = [kf for ep in ordered for kf in ep.color]
    ext_layer = ExtendedLayer(
        scale_x=_ensure_full_coverage_any(sxs, start_val=1.0, end_beat=end_beat),
        scale_y=_ensure_full_coverage_any(sys_, start_val=1.0, end_beat=end_beat),
        color=_ensure_full_coverage_any(cols, start_val=_WHITE_RGB, end_beat=end_beat),
    )
    return JudgeLine(
        line_id=line_id,
        name=name,
        father=father,
        rotate_with_father=(father >= 0),
        is_cover=0,
        z_order=z_order,
        event_layers=[layer0],
        extended=ext_layer,
    )


# ══════════════════════════════════════════════════════════════════════════════
# §1. 8 大经典建筑与编队算子编译（VisualChannel.CLASSIC，纯 line.png）
# ══════════════════════════════════════════════════════════════════════════════


def _compile_pivot_ribbon(
    cue: DecorSceneCue,
    bpm_points: Sequence[BpmPoint],
    pivot_busy: list[list[tuple[float, float]]],
    pivot_tracks: list[tuple[list[EventKeyframe], list[EventKeyframe], list[EventKeyframe]]],
    pivot_child_pools: list[_IntervalSlotPool],
) -> tuple[int, int]:
    """`PIVOT_RIBBON`：隐藏 PivotRig 旋转轴驱动 2–4 条疏朗切线/轨道光带（8–24 拍）。"""
    t0, t1 = float(cue.start_s), float(cue.end_s)
    chosen_p: int | None = None
    for p_idx in range(MAX_CLASSIC_PIVOT_RIGS):
        if all(
            t1 + _SLOT_MIN_GAP_S <= a or t0 >= b + _SLOT_MIN_GAP_S for a, b in pivot_busy[p_idx]
        ):
            chosen_p = p_idx
            break
    if chosen_p is None:
        return 0, 0

    spin = float(cue.spin_deg) if abs(float(cue.spin_deg)) >= 20.0 else 180.0
    p_x, p_y, p_r = pivot_tracks[chosen_p]
    _append_kf(
        p_x, t0, t1, round(cue.anchor_x_px, 1), round(cue.anchor_x_px, 1), _EASE_LINEAR, bpm_points
    )
    _append_kf(
        p_y, t0, t1, round(cue.anchor_y_px, 1), round(cue.anchor_y_px, 1), _EASE_LINEAR, bpm_points
    )
    _append_kf(p_r, t0, t1, 0.0, round(spin, 1), cue.easing_in, bpm_points)
    pivot_busy[chosen_p].append((t0, t1))

    pool = pivot_child_pools[chosen_p]
    n_child = max(2, min(int(cue.n_lines), pool.capacity))
    peak_a = min(float(cue.alpha_peak), 136.0)
    r_base = float(np.clip(cue.radius_px, 160.0, 0.62 * float(RPE_STAGE_HALF_WIDTH)))
    t_mid = 0.5 * (t0 + t1)

    emitted = 0
    for k in range(n_child):
        ang = 2.0 * math.pi * float(k) / float(n_child)
        cos_a, sin_a = math.cos(ang), math.sin(ang)
        r_mid = r_base * (1.16 if k % 2 == 0 else 0.86)
        rot_local = round(math.degrees(ang) + 90.0, 1)

        xk: list[EventKeyframe] = []
        yk: list[EventKeyframe] = []
        rk: list[EventKeyframe] = []
        _append_kf(
            xk,
            t0,
            t_mid,
            round(r_base * cos_a, 1),
            round(r_mid * cos_a, 1),
            _EASE_IN_OUT_SINE,
            bpm_points,
        )
        _append_kf(
            xk,
            t_mid,
            t1,
            round(r_mid * cos_a, 1),
            round(r_base * cos_a, 1),
            _EASE_IN_OUT_SINE,
            bpm_points,
        )
        _append_kf(
            yk,
            t0,
            t_mid,
            round(r_base * sin_a, 1),
            round(r_mid * sin_a, 1),
            _EASE_IN_OUT_SINE,
            bpm_points,
        )
        _append_kf(
            yk,
            t_mid,
            t1,
            round(r_mid * sin_a, 1),
            round(r_base * sin_a, 1),
            _EASE_IN_OUT_SINE,
            bpm_points,
        )
        _append_kf(rk, t0, t1, rot_local, rot_local, _EASE_LINEAR, bpm_points)
        ak = _build_fade_alpha(
            t0,
            t1,
            peak_a,
            bpm_points,
            in_frac=0.18,
            out_frac=0.22,
            ease_in=_EASE_OUT_QUAD,
            ease_out=cue.easing_out,
        )
        if pool.allocate(_TrackEpisode(t0, t1, xk, yk, rk, ak)) is not None:
            emitted += 1
    return emitted, emitted if abs(spin) >= 20.0 else 0


def _compile_domino_cascade(
    cue: DecorSceneCue,
    bpm_points: Sequence[BpmPoint],
    pool: _IntervalSlotPool,
) -> tuple[int, int]:
    """`DOMINO_CASCADE`：4–8 线相位错峰多米诺扫幕（`OutCirc(18)` 落位 + `InCubic(9)` 消散）。"""
    t0, t1 = float(cue.start_s), float(cue.end_s)
    dur = t1 - t0
    half_w, half_h = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    n_lines = max(3, min(int(cue.n_lines), pool.capacity))
    stagger = float(np.clip(cue.stagger_s, 0.045, min(0.14, 0.40 * dur / max(n_lines, 1))))
    peak_a = min(float(cue.alpha_peak), 136.0)
    emitted = n_rot = 0

    for k in range(n_lines):
        ks = t0 + float(k) * stagger
        ke = min(t1, ks + max(0.55, dur - float(n_lines - 1) * stagger))
        if ke - ks < 0.30:
            continue
        frac = float(k) / float(max(n_lines - 1, 1))
        side = -1.0 if k % 2 == 0 else 1.0
        sx = round((-0.88 + 1.76 * frac) * half_w, 1)
        ex = round(float(np.clip(sx + side * 0.24 * half_w, -1.02 * half_w, 1.02 * half_w)), 1)
        sy = round((-0.78 if k % 2 == 0 else 0.78) * half_h, 1)
        ey = round((0.46 if k % 2 == 0 else -0.46) * half_h, 1)
        s_rot = round(side * (26.0 + 44.0 * frac), 1)
        spin_step = float(cue.spin_deg) if abs(float(cue.spin_deg)) >= 18.0 else side * 36.0
        e_rot = round(s_rot + float(np.clip(spin_step, -120.0, 120.0)), 1)
        t_settle = ks + 0.42 * (ke - ks)

        xk: list[EventKeyframe] = []
        yk: list[EventKeyframe] = []
        rk: list[EventKeyframe] = []
        _append_kf(xk, ks, t_settle, sx, ex, cue.easing_in, bpm_points)
        _append_kf(xk, t_settle, ke, ex, round(ex * 1.08, 1), cue.easing_out, bpm_points)
        _append_kf(yk, ks, t_settle, sy, ey, cue.easing_in, bpm_points)
        _append_kf(yk, t_settle, ke, ey, round(ey * 1.12, 1), cue.easing_out, bpm_points)
        _append_kf(rk, ks, ke, s_rot, e_rot, cue.easing_in, bpm_points)
        ak = _build_fade_alpha(
            ks,
            ke,
            peak_a,
            bpm_points,
            in_frac=0.14,
            out_frac=0.32,
            ease_in=_EASE_OUT_QUAD,
            ease_out=cue.easing_out,
        )
        if pool.allocate(_TrackEpisode(ks, ke, xk, yk, rk, ak)) is not None:
            emitted += 1
            n_rot += int(abs(e_rot - s_rot) >= 20.0)
    return emitted, n_rot


def _subtract_blocked(
    t0: float, t1: float, blocked: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    cur = [(t0, t1)]
    for ba, bb in blocked:
        nxt: list[tuple[float, float]] = []
        for a, b in cur:
            if bb <= a or ba >= b:
                nxt.append((a, b))
            else:
                if a < ba - 0.15:
                    nxt.append((a, ba - 0.15))
                if bb + 0.15 < b:
                    nxt.append((bb + 0.15, b))
        cur = nxt
    return [(a, b) for a, b in cur if b - a >= 0.85]


def _compile_perspective_frame(
    cue: DecorSceneCue,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    wall_blocked: Sequence[tuple[float, float]],
    pool: _IntervalSlotPool,
) -> tuple[int, int]:
    """`PERSPECTIVE_FRAME`：8–24 拍纵深外框 / 影院正交侧柱（侧墙窗自动退让，随音频呼吸）。"""
    spans = _subtract_blocked(float(cue.start_s), float(cue.end_s), wall_blocked)
    if not spans:
        return 0, 0
    half_w = float(RPE_STAGE_HALF_WIDTH)
    n_pairs = 2 if int(cue.n_lines) >= 4 else 1
    peak_a = min(float(cue.alpha_peak), 136.0)
    emitted = 0

    for sa, sb in spans:
        n_pts = max(4, min(28, round((sb - sa) * 2.0) + 1))
        t_abs = np.linspace(sa, sb, n_pts, dtype=np.float64)
        e_vals = np.array(
            [
                float(
                    structure.audio_scalars[
                        min(structure.n_steps - 1, max(0, round(float(ts) * STEP_RATE_HZ))), 0
                    ]
                )
                for ts in t_abs
            ],
            dtype=np.float64,
        )
        for tier in range(n_pairs):
            x_frac = 0.88 - 0.08 * tier
            tilt = 90.0 if tier == 0 else 74.0
            a_tier = peak_a if tier == 0 else peak_a * 0.78
            for sgn in (-1.0, 1.0):
                x_arr = sgn * (x_frac - 0.045 * e_vals) * half_w
                y_arr = np.zeros(n_pts, dtype=np.float64)
                r_arr = sgn * (tilt - 5.5 * e_vals)
                xk = _polyline_to_kfs(t_abs, x_arr, _EASE_IN_OUT_SINE, bpm_points)
                yk = _polyline_to_kfs(t_abs, y_arr, _EASE_LINEAR, bpm_points)
                rk = _polyline_to_kfs(t_abs, r_arr, _EASE_IN_OUT_SINE, bpm_points)
                ak = _build_fade_alpha(sa, sb, a_tier, bpm_points, in_frac=0.15, out_frac=0.18)
                if pool.allocate(_TrackEpisode(sa, sb, xk, yk, rk, ak)) is not None:
                    emitted += 1
    return emitted, 0


def _compile_afterimage_trail(
    cue: DecorSceneCue,
    w1_local_tracks: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    bpm_points: Sequence[BpmPoint],
    pool: _IntervalSlotPool,
) -> tuple[int, int]:
    """`AFTERIMAGE_TRAIL`：3–4 阶延迟跟随主工作线的半透明残影拖尾（严格 `alpha < 135`）。"""
    t0, t1 = float(cue.start_s), float(cue.end_s)
    w1_x, w1_y, w1_r = w1_local_tracks
    n_steps = int(w1_x.size)
    if n_steps < 2:
        return 0, 0
    t_grid = np.arange(n_steps, dtype=np.float64) * STEP_DT_S
    n_echo = max(2, min(int(cue.n_lines), 4))
    dt_step = float(np.clip(cue.stagger_s, 0.055, 0.12))
    alpha_ladder = (124.0, 86.0, 56.0, 36.0)
    n_pts = max(5, min(48, round((t1 - t0) * STEP_RATE_HZ) + 1))
    t_abs = np.linspace(t0, t1, n_pts, dtype=np.float64)

    emitted = 0
    for j in range(n_echo):
        lag = dt_step * float(j + 1)
        t_src = np.clip(t_abs - lag, 0.0, float(t_grid[-1]))
        ex = np.interp(t_src, t_grid, w1_x)
        ey = np.interp(t_src, t_grid, w1_y)
        er = np.interp(t_src, t_grid, w1_r)
        a_peak = min(float(cue.alpha_peak), alpha_ladder[j])
        xk = _polyline_to_kfs(t_abs, ex, _EASE_IN_OUT_SINE, bpm_points)
        yk = _polyline_to_kfs(t_abs, ey, _EASE_IN_OUT_SINE, bpm_points)
        rk = _polyline_to_kfs(t_abs, er, _EASE_IN_OUT_SINE, bpm_points)
        ak = _build_fade_alpha(t0, t1, a_peak, bpm_points, in_frac=0.16, out_frac=0.22)
        if pool.allocate(_TrackEpisode(t0, t1, xk, yk, rk, ak)) is not None:
            emitted += 1
    return emitted, 0


def _compile_blackout_shutter(
    cue: DecorSceneCue,
    bpm_points: Sequence[BpmPoint],
    pool: _IntervalSlotPool,
) -> tuple[int, int]:
    """`BLACKOUT_SHUTTER`：高潮前 1–2 拍骤收暗场蓄力 + 重拍对称爆发扫幕。"""
    t0, t1 = float(cue.start_s), float(cue.end_s)
    dur = t1 - t0
    if dur < 0.60:
        return 0, 0
    t_drop = t0 + float(np.clip(0.32 * dur, 0.35, 1.15))
    half_w, half_h = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    emitted = n_rot = 0

    # Act 1: 骤收蓄力幕门（2 线向心收束至 t_drop 瞬暗）
    for sgn in (-1.0, 1.0):
        xk: list[EventKeyframe] = []
        yk: list[EventKeyframe] = []
        rk: list[EventKeyframe] = []
        _append_kf(
            xk,
            t0,
            t_drop,
            round(sgn * 0.94 * half_w, 1),
            round(sgn * 0.28 * half_w, 1),
            _EASE_IN_CUBIC,
            bpm_points,
        )
        _append_kf(yk, t0, t_drop, 0.0, 0.0, _EASE_LINEAR, bpm_points)
        _append_kf(
            rk, t0, t_drop, round(sgn * 88.0, 1), round(sgn * 62.0, 1), _EASE_IN_CUBIC, bpm_points
        )
        ak = _build_fade_alpha(
            t0,
            t_drop,
            min(float(cue.alpha_peak), 148.0),
            bpm_points,
            in_frac=0.20,
            out_frac=0.14,
            ease_in=_EASE_IN_QUAD,
            ease_out=_EASE_OUT_QUAD,
        )
        if pool.allocate(_TrackEpisode(t0, t_drop, xk, yk, rk, ak)) is not None:
            emitted += 1
            n_rot += 1

    # Act 2: 重拍爆发放射线（4–6 线非平行角度 OutCirc 炸开）
    n_burst = max(4, min(int(cue.n_lines), 6))
    peak_b = min(float(cue.alpha_peak), 138.0)
    t_b0 = min(t1 - 0.25, t_drop + 0.09)
    if t1 - t_b0 < 0.25:
        return emitted, n_rot
    for k in range(n_burst):
        ang_deg = 22.0 + (156.0 * float(k) / float(max(n_burst - 1, 1)))
        rad = math.radians(ang_deg)
        ex = round(math.cos(rad) * 0.88 * half_w, 1)
        ey = round(math.sin(rad) * 0.86 * half_h, 1)
        s_rot = round(ang_deg - 90.0, 1)
        e_rot = round(s_rot + (34.0 if k % 2 == 0 else -34.0), 1)
        bxk: list[EventKeyframe] = []
        byk: list[EventKeyframe] = []
        brk: list[EventKeyframe] = []
        _append_kf(bxk, t_b0, t1, 0.0, ex, _EASE_OUT_CIRC, bpm_points)
        _append_kf(byk, t_b0, t1, 0.0, ey, _EASE_OUT_CIRC, bpm_points)
        _append_kf(brk, t_b0, t1, s_rot, e_rot, _EASE_OUT_CIRC, bpm_points)
        ak = _build_fade_alpha(
            t_b0,
            t1,
            peak_b,
            bpm_points,
            in_frac=0.08,
            out_frac=0.45,
            ease_in=_EASE_OUT_QUAD,
            ease_out=_EASE_IN_CUBIC,
        )
        if pool.allocate(_TrackEpisode(t_b0, t1, bxk, byk, brk, ak)) is not None:
            emitted += 1
            n_rot += 1
    return emitted, n_rot


def _compile_kinetic_sweep(
    cue: DecorSceneCue,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    pool: _IntervalSlotPool,
) -> tuple[int, int]:
    """`KINETIC_SWEEP`：在 cue 窗内 20 Hz 瞬态峰发射 `OutCirc(18)/InCubic(9)` 多母题瞬态扫线。"""
    t0, t1 = float(cue.start_s), float(cue.end_s)
    flux = structure.fine_flux_20hz.astype(np.float64)
    f0 = max(2, round(t0 / FINE_DT_S))
    f1 = min(int(flux.size) - 2, round((t1 - 0.55) / FINE_DT_S))
    peaks: list[tuple[float, float]] = []
    last_t = -10.0
    min_gap = max(0.55, 1.35 - 0.70 * float(cue.intensity))
    for f in range(f0, max(f0, f1)):
        val = float(flux[f])
        if val >= 0.75 and val >= float(np.max(flux[f - 2 : f + 3])):
            ts = (float(f) + 0.5) * FINE_DT_S
            if ts - last_t >= min_gap:
                peaks.append((ts, val))
                last_t = ts
    if not peaks and (t1 - t0) >= 0.55:
        peaks = [(t0 + 0.08, 1.2)]

    half_w, half_h = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    emitted = n_rot = 0
    for hit_i, (ts, val) in enumerate(peaks[:6]):
        dur = float(np.clip(0.52 + 0.24 * float(cue.intensity), 0.45, 0.85))
        te = min(t1, ts + dur)
        if te - ts < 0.30:
            continue
        style = hit_i % 3  # 0: rotating fan G4, 1: curtain gates, 2: diagonal slash
        peak_a = min(float(cue.alpha_peak) + 20.0 * min(val / 2.0, 1.0), 176.0)
        if style == 1:
            peak_a = min(peak_a, 136.0)
        for side in (-1.0, 1.0):
            xk: list[EventKeyframe] = []
            yk: list[EventKeyframe] = []
            rk: list[EventKeyframe] = []
            if style == 0:
                sr, er = side * 32.0, side * 76.0
                _append_kf(
                    xk,
                    ts,
                    te,
                    round(side * 0.22 * half_w, 1),
                    round(side * 0.72 * half_w, 1),
                    _EASE_OUT_CIRC,
                    bpm_points,
                )
                _append_kf(
                    yk,
                    ts,
                    te,
                    round(-0.20 * half_h, 1),
                    round(0.45 * half_h, 1),
                    _EASE_OUT_CIRC,
                    bpm_points,
                )
                _append_kf(rk, ts, te, sr, er, _EASE_OUT_CIRC, bpm_points)
            elif style == 1:
                sr = er = side * 90.0
                _append_kf(
                    xk,
                    ts,
                    te,
                    round(side * 0.36 * half_w, 1),
                    round(side * 0.96 * half_w, 1),
                    _EASE_OUT_CIRC,
                    bpm_points,
                )
                _append_kf(yk, ts, te, 0.0, 0.0, _EASE_LINEAR, bpm_points)
                _append_kf(rk, ts, te, sr, er, _EASE_LINEAR, bpm_points)
            else:
                sr, er = side * 58.0, side * 34.0
                _append_kf(
                    xk,
                    ts,
                    te,
                    round(side * 0.80 * half_w, 1),
                    round(side * 0.24 * half_w, 1),
                    _EASE_OUT_CUBIC,
                    bpm_points,
                )
                _append_kf(
                    yk,
                    ts,
                    te,
                    round(0.52 * half_h, 1),
                    round(-0.38 * half_h, 1),
                    _EASE_OUT_CUBIC,
                    bpm_points,
                )
                _append_kf(rk, ts, te, sr, er, _EASE_OUT_CUBIC, bpm_points)
            ak = _build_fade_alpha(
                ts,
                te,
                peak_a,
                bpm_points,
                in_frac=0.10,
                out_frac=0.55,
                ease_in=_EASE_OUT_QUAD,
                ease_out=_EASE_IN_CUBIC,
            )
            if pool.allocate(_TrackEpisode(ts, te, xk, yk, rk, ak)) is not None:
                emitted += 1
                n_rot += int(abs(er - sr) >= 20.0)
    return emitted, n_rot


def _compile_classic_parametric(
    cue: DecorSceneCue,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    pool: _IntervalSlotPool,
) -> tuple[int, int]:
    """`PARAMETRIC_EXPR`：通过 AST 沙盒编译纯经典数学公式编队（严格零扩展轨）。"""
    assert cue.parametric is not None
    t0, t1 = float(cue.start_s), float(cue.end_s)
    bpm_approx = float(bpm_points[0].bpm) if bpm_points else 120.0

    def _energy_at(t_rel: NDArray[np.float64]) -> NDArray[np.float64]:
        idxs = np.clip(
            np.round((t0 + t_rel) * STEP_RATE_HZ).astype(np.int64), 0, structure.n_steps - 1
        )
        return np.asarray(structure.audio_scalars[idxs, 0], dtype=np.float64)

    tracks = evaluate_parametric_spec(
        cue.parametric,
        duration_s=t1 - t0,
        bpm_approx=bpm_approx,
        energy_fn=_energy_at,
        channel=VisualChannel.CLASSIC,
        alpha_cap=min(float(cue.alpha_peak), 136.0),
    )
    t_abs = t0 + tracks.t_rel_s
    n_emit = min(int(cue.parametric.n_lines), pool.capacity)
    emitted = n_rot = 0
    for k in range(n_emit):
        a_arr = tracks.alpha[k].copy()
        a_arr[0] = 0.0
        a_arr[-1] = 0.0
        xk = _polyline_to_kfs(t_abs, tracks.x_px[k], cue.parametric.easing_type, bpm_points)
        yk = _polyline_to_kfs(t_abs, tracks.y_px[k], cue.parametric.easing_type, bpm_points)
        rk = _polyline_to_kfs(t_abs, tracks.rot_deg[k], cue.parametric.easing_type, bpm_points)
        ak = _polyline_to_kfs(t_abs, a_arr, _EASE_LINEAR, bpm_points, decimals=1)
        if pool.allocate(_TrackEpisode(t0, t1, xk, yk, rk, ak)) is not None:
            emitted += 1
            n_rot += int(float(np.ptp(tracks.rot_deg[k])) >= 20.0)
    return emitted, n_rot


def _compile_human_rag_clip(
    cue: DecorSceneCue,
    bpm_points: Sequence[BpmPoint],
    rag_index: HumanMotifRagIndex,
    pool: _IntervalSlotPool,
) -> tuple[int, int, bool]:
    """`HUMAN_RAG_CLIP`：从 550 首人类高分原谱库检索并安全移植经典多线片段。"""
    clip = rag_index.get_clip(cue.rag_motif_id or "")
    if clip is None:
        fallback = default_builtin_rag_index()
        clip = fallback.get_clip(cue.rag_motif_id or "") or (
            rag_index.clips()[0] if len(rag_index) > 0 else fallback.clips()[0]
        )
    t0, t1 = float(cue.start_s), float(cue.end_s)
    x_mirror = -1.0 if bool(cue.extra_params.get("mirror_x", False)) else 1.0
    max_a = min(float(cue.alpha_peak), 136.0 if len(clip.lines) >= 3 else 162.0)
    segs = build_rag_clip_track_keyframes(
        clip,
        start_s=t0,
        duration_s=t1 - t0,
        bpm_points=bpm_points,
        alpha_scale=0.82 * float(cue.intensity),
        max_alpha=max_a,
        x_mirror=x_mirror,
        max_lines=min(int(cue.n_lines), 6),
    )
    emitted = n_rot = 0
    for xk, yk, rk, ak in segs:
        if pool.allocate(_TrackEpisode(t0, t1, xk, yk, rk, ak)) is not None:
            emitted += 1
            if clip.summary.max_spin_deg >= 20.0:
                n_rot += 1
    return emitted, n_rot, emitted > 0


# ══════════════════════════════════════════════════════════════════════════════
# §2. 5 大扩展轨余光呼应对称算子编译（VisualChannel.EXTENDED，严守三大铁律）
# ══════════════════════════════════════════════════════════════════════════════


def _resolve_cue_colors(
    cue: DecorSceneCue,
    palette: tuple[tuple[int, int, int], ...],
    cue_idx: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    pal = palette if palette else DEFAULT_EXTENDED_PALETTE
    c0 = cue.color_rgb if cue.color_rgb is not None else pal[cue_idx % len(pal)]
    c1 = cue.color_end_rgb if cue.color_end_rgb is not None else pal[(cue_idx + 1) % len(pal)]
    return c0, c1


def _build_antiphonal_pulse_pairs(
    cue: DecorSceneCue,
) -> list[tuple[float, float, float, float]]:
    """生成严格遵守短脉冲上限与时间轴呼应对称的 `(call_s, call_e, resp_s, resp_e)` 列表。"""
    t0, t1 = float(cue.start_s), float(cue.end_s)
    win_dur = t1 - t0
    pulse_s = float(min(cue.single_pulse_dur_s, EXTENDED_MAX_SINGLE_PULSE_S))
    pulse_s = min(pulse_s, max(0.14, 0.48 * win_dur))
    delay_s = float(np.clip(cue.antiphonal_delay_s, 0.10, max(0.12, win_dur - pulse_s)))
    if t0 + delay_s + pulse_s > t1:
        delay_s = max(0.08, win_dur - pulse_s)

    pair_span = delay_s + pulse_s
    pairs: list[tuple[float, float, float, float]] = []
    cur = t0
    max_cycles = 2 if win_dur >= 2.8 * pair_span else 1
    while len(pairs) < max_cycles and cur + pair_span <= t1 + 1e-4:
        c_s = cur
        c_e = min(t1, c_s + pulse_s)
        r_s = min(t1 - 0.10, c_s + delay_s)
        r_e = min(t1, r_s + pulse_s)
        if c_e > c_s + 0.08 and r_e > r_s + 0.08:
            pairs.append((c_s, c_e, r_s, r_e))
        cur += max(pair_span + 0.45, 0.55 * win_dur)
    return pairs


def _build_ext_pulse_episode(
    t0: float,
    t1: float,
    *,
    sx: float,
    ex: float,
    sy: float,
    ey: float,
    srot: float,
    erot: float,
    scale_x_0: float,
    scale_x_1: float,
    scale_y_0: float,
    scale_y_1: float,
    peak_alpha: float,
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    zone: PeripheralZone,
    bpm_points: Sequence[BpmPoint],
) -> tuple[_TrackEpisode, bool]:
    """构造单次扩展轨脉冲并强制执行余光走廊投影与自检。"""
    pts_x, pts_y, pts_r = project_to_peripheral_zone(
        np.array([[sx, ex]], dtype=np.float64),
        np.array([[sy, ey]], dtype=np.float64),
        np.array([[srot, erot]], dtype=np.float64),
        zone,
    )
    px0, px1 = float(pts_x[0, 0]), float(pts_x[0, 1])
    py0, py1 = float(pts_y[0, 0]), float(pts_y[0, 1])
    pr0, pr1 = float(pts_r[0, 0]), float(pts_r[0, 1])
    periph_ok = (
        is_point_in_peripheral_zone(px0, py0, zone)
        and is_point_in_peripheral_zone(px1, py1, zone)
        and is_point_outside_sacred_center(px0, py0)
        and is_point_outside_sacred_center(px1, py1)
    )

    xk: list[EventKeyframe] = []
    yk: list[EventKeyframe] = []
    rk: list[EventKeyframe] = []
    sxk: list[EventKeyframe] = []
    syk: list[EventKeyframe] = []
    ck: list[EventKeyframe] = []
    _append_kf(xk, t0, t1, round(px0, 1), round(px1, 1), _EASE_OUT_CIRC, bpm_points)
    _append_kf(yk, t0, t1, round(py0, 1), round(py1, 1), _EASE_OUT_CIRC, bpm_points)
    _append_kf(rk, t0, t1, round(pr0, 1), round(pr1, 1), _EASE_OUT_CUBIC, bpm_points)
    _append_kf(sxk, t0, t1, round(scale_x_0, 4), round(scale_x_1, 4), _EASE_OUT_CIRC, bpm_points)
    _append_kf(syk, t0, t1, round(scale_y_0, 3), round(scale_y_1, 3), _EASE_OUT_QUAD, bpm_points)
    _append_kf(ck, t0, t1, c0, c1, _EASE_IN_OUT_SINE, bpm_points)
    ak = _build_fade_alpha(
        t0,
        t1,
        min(float(peak_alpha), float(EXTENDED_MAX_ALPHA)),
        bpm_points,
        in_frac=0.22,
        out_frac=0.68,
        ease_in=_EASE_OUT_QUAD,
        ease_out=_EASE_IN_CUBIC,
    )
    return _TrackEpisode(t0, t1, xk, yk, rk, ak, sxk, syk, ck), periph_ok


def _compile_extended_beam_or_ticks(
    cue: DecorSceneCue,
    pairs: Sequence[tuple[float, float, float, float]],
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    bpm_points: Sequence[BpmPoint],
    pool: _IntervalSlotPool,
) -> tuple[int, bool, float]:
    assert cue.peripheral_zone is not None
    zone = cue.peripheral_zone
    hw, hh = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    is_ticks = cue.extended_op is ExtendedAccentOp.EDGE_SPECTRUM_TICKS
    sx_val = float(cue.scale_x) if cue.scale_x is not None else (0.030 if is_ticks else 0.052)
    sy_val = float(cue.scale_y) if cue.scale_y is not None else (1.9 if is_ticks else 2.4)
    n_sub = 2 if (is_ticks and cue.n_lines >= 4) else 1
    peak_a = min(float(cue.alpha_peak), 136.0, float(EXTENDED_MAX_ALPHA))
    n_pairs = 0
    all_ok = True
    max_p = 0.0

    for c_s, c_e, r_s, r_e in pairs:
        max_p = max(max_p, c_e - c_s, r_e - r_s)
        pair_ok_cnt = 0
        for side_idx, (ta, tb, sgn) in enumerate(((c_s, c_e, -1.0), (r_s, r_e, 1.0))):
            col_a, col_b = (c0, c1) if side_idx == 0 else (c1, c0)
            for k in range(n_sub):
                y_off = (0.34 - 0.68 * float(k)) * hh if n_sub > 1 else -0.25 * hh
                if zone is PeripheralZone.TOP_SKY_MARGIN:
                    bx0, bx1 = sgn * (0.30 + 0.25 * k) * hw, sgn * (0.78 - 0.10 * k) * hw
                    by0 = by1 = (0.72 + 0.12 * k) * hh
                    r0, r1 = sgn * (72.0 - 10.0 * k), sgn * (58.0 - 8.0 * k)
                else:
                    bx0 = bx1 = sgn * (0.86 - 0.05 * k) * hw
                    by0, by1 = y_off, float(np.clip(y_off + sgn * 0.42 * hh, -0.80 * hh, 0.80 * hh))
                    r0 = r1 = sgn * 90.0
                ep, ok = _build_ext_pulse_episode(
                    ta,
                    tb,
                    sx=bx0,
                    ex=bx1,
                    sy=by0,
                    ey=by1,
                    srot=r0,
                    erot=r1,
                    scale_x_0=sx_val * 0.55,
                    scale_x_1=sx_val,
                    scale_y_0=sy_val,
                    scale_y_1=sy_val * 0.85,
                    peak_alpha=peak_a,
                    c0=col_a,
                    c1=col_b,
                    zone=zone,
                    bpm_points=bpm_points,
                )
                all_ok = all_ok and ok
                if pool.allocate(ep) is not None:
                    pair_ok_cnt += 1
        if pair_ok_cnt >= 2:
            n_pairs += 1
    return n_pairs, all_ok, max_p


def _compile_extended_corner_or_shutter(
    cue: DecorSceneCue,
    pairs: Sequence[tuple[float, float, float, float]],
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    bpm_points: Sequence[BpmPoint],
    pool: _IntervalSlotPool,
) -> tuple[int, bool, float]:
    assert cue.peripheral_zone is not None
    zone = cue.peripheral_zone
    hw, hh = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    is_shutter = cue.extended_op is ExtendedAccentOp.CINEMA_SHUTTER_BREATH
    peak_a = min(float(cue.alpha_peak), 115.0 if is_shutter else float(EXTENDED_MAX_ALPHA))
    n_pairs = 0
    all_ok = True
    max_p = 0.0

    for c_s, c_e, r_s, r_e in pairs:
        max_p = max(max_p, c_e - c_s, r_e - r_s)
        if is_shutter:
            ep_top, ok1 = _build_ext_pulse_episode(
                c_s,
                c_e,
                sx=0.0,
                ex=0.0,
                sy=0.95 * hh,
                ey=0.90 * hh,
                srot=0.0,
                erot=0.0,
                scale_x_0=float(cue.scale_x or 0.28),
                scale_x_1=float(cue.scale_x or 0.32),
                scale_y_0=float(cue.scale_y or 6.0),
                scale_y_1=float(cue.scale_y or 7.2),
                peak_alpha=peak_a,
                c0=c0,
                c1=c1,
                zone=zone,
                bpm_points=bpm_points,
            )
            ep_bot, ok2 = _build_ext_pulse_episode(
                r_s,
                r_e,
                sx=0.0,
                ex=0.0,
                sy=-0.95 * hh,
                ey=-0.90 * hh,
                srot=0.0,
                erot=0.0,
                scale_x_0=float(cue.scale_x or 0.28),
                scale_x_1=float(cue.scale_x or 0.32),
                scale_y_0=float(cue.scale_y or 6.0),
                scale_y_1=float(cue.scale_y or 7.2),
                peak_alpha=peak_a,
                c0=c1,
                c1=c0,
                zone=zone,
                bpm_points=bpm_points,
            )
            all_ok = all_ok and ok1 and ok2
            ok_alloc = (pool.allocate(ep_top) is not None) and (pool.allocate(ep_bot) is not None)
            n_pairs += int(ok_alloc)
        else:
            # 四角余光折角对位呼应：Call=左上+右下，Response=右上+左下
            sx_v = float(cue.scale_x or 0.034)
            sy_v = float(cue.scale_y or 2.0)
            call_corners = ((-1.0, 1.0, 38.0), (1.0, -1.0, 38.0))
            resp_corners = ((1.0, 1.0, -38.0), (-1.0, -1.0, -38.0))
            emitted_here = 0
            for phase_i, (ta, tb, corners) in enumerate(
                ((c_s, c_e, call_corners), (r_s, r_e, resp_corners))
            ):
                col_a, col_b = (c0, c1) if phase_i == 0 else (c1, c0)
                for sx_s, sy_s, ang in corners:
                    ep, ok = _build_ext_pulse_episode(
                        ta,
                        tb,
                        sx=sx_s * 0.88 * hw,
                        ex=sx_s * 0.78 * hw,
                        sy=sy_s * 0.80 * hh,
                        ey=sy_s * 0.70 * hh,
                        srot=ang,
                        erot=ang * 0.72,
                        scale_x_0=sx_v * 0.65,
                        scale_x_1=sx_v,
                        scale_y_0=sy_v,
                        scale_y_1=sy_v,
                        peak_alpha=peak_a,
                        c0=col_a,
                        c1=col_b,
                        zone=zone,
                        bpm_points=bpm_points,
                    )
                    all_ok = all_ok and ok
                    if pool.allocate(ep) is not None:
                        emitted_here += 1
            if emitted_here >= 2:
                n_pairs += 1
    return n_pairs, all_ok, max_p


def _compile_extended_parametric(
    cue: DecorSceneCue,
    pairs: Sequence[tuple[float, float, float, float]],
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    pool: _IntervalSlotPool,
) -> tuple[int, bool, float]:
    assert cue.parametric is not None
    assert cue.peripheral_zone is not None
    zone = cue.peripheral_zone
    bpm_approx = float(bpm_points[0].bpm) if bpm_points else 120.0
    n_emit = min(int(cue.parametric.n_lines), 3)
    n_pairs = 0
    all_ok = True
    max_p = 0.0

    for c_s, c_e, r_s, r_e in pairs:
        pulse_dur = min(c_e - c_s, r_e - r_s)
        max_p = max(max_p, c_e - c_s, r_e - r_s)

        def _energy_at(t_rel: NDArray[np.float64], t_base: float = c_s) -> NDArray[np.float64]:
            idxs = np.clip(
                np.round((t_base + t_rel) * STEP_RATE_HZ).astype(np.int64), 0, structure.n_steps - 1
            )
            return np.asarray(structure.audio_scalars[idxs, 0], dtype=np.float64)

        tracks = evaluate_parametric_spec(
            cue.parametric,
            duration_s=pulse_dur,
            bpm_approx=bpm_approx,
            energy_fn=_energy_at,
            channel=VisualChannel.EXTENDED,
            peripheral_zone=zone,
            alpha_cap=min(float(cue.alpha_peak), 136.0, float(EXTENDED_MAX_ALPHA)),
        )
        assert tracks.scale_x is not None
        assert tracks.scale_y is not None

        mirror_x = -1.0 if cue.temporal_symmetry is not TemporalSymmetryMode.MIRROR_UD else 1.0
        mirror_y = -1.0 if cue.temporal_symmetry is TemporalSymmetryMode.MIRROR_UD else 1.0
        resp_x, resp_y, resp_r = project_to_peripheral_zone(
            tracks.x_px * mirror_x,
            tracks.y_px * mirror_y,
            tracks.rot_deg * mirror_x,
            zone,
        )

        emitted_here = 0
        for _phase_i, (t_base, px_m, py_m, pr_m, col_a, col_b) in enumerate(
            (
                (c_s, tracks.x_px, tracks.y_px, tracks.rot_deg, c0, c1),
                (r_s, resp_x, resp_y, resp_r, c1, c0),
            )
        ):
            t_abs = t_base + tracks.t_rel_s
            for k in range(n_emit):
                for j in range(px_m.shape[1]):
                    all_ok = all_ok and is_point_in_peripheral_zone(
                        float(px_m[k, j]), float(py_m[k, j]), zone
                    )
                a_arr = tracks.alpha[k].copy()
                a_arr[0] = 0.0
                a_arr[-1] = 0.0
                xk = _polyline_to_kfs(t_abs, px_m[k], cue.parametric.easing_type, bpm_points)
                yk = _polyline_to_kfs(t_abs, py_m[k], cue.parametric.easing_type, bpm_points)
                rk = _polyline_to_kfs(t_abs, pr_m[k], cue.parametric.easing_type, bpm_points)
                ak = _polyline_to_kfs(t_abs, a_arr, _EASE_LINEAR, bpm_points, decimals=1)
                sxk = _polyline_to_kfs(
                    t_abs, tracks.scale_x[k], _EASE_OUT_QUAD, bpm_points, decimals=4
                )
                syk = _polyline_to_kfs(
                    t_abs, tracks.scale_y[k], _EASE_OUT_QUAD, bpm_points, decimals=3
                )
                ck: list[EventKeyframe] = []
                _append_kf(
                    ck,
                    float(t_abs[0]),
                    float(t_abs[-1]),
                    col_a,
                    col_b,
                    _EASE_IN_OUT_SINE,
                    bpm_points,
                )
                if (
                    pool.allocate(
                        _TrackEpisode(
                            float(t_abs[0]), float(t_abs[-1]), xk, yk, rk, ak, sxk, syk, ck
                        )
                    )
                    is not None
                ):
                    emitted_here += 1
        if emitted_here >= 2:
            n_pairs += 1
    return n_pairs, all_ok, max_p


# ══════════════════════════════════════════════════════════════════════════════
# §3. 统一编译入口：严格物理分离 Classic 池与 Extended 池
# ══════════════════════════════════════════════════════════════════════════════


def _dispatch_classic_cue(
    cue: DecorSceneCue,
    *,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    w1_local_tracks: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    wall_blocked: Sequence[tuple[float, float]],
    rag_index: HumanMotifRagIndex,
    pivot_busy: list[list[tuple[float, float]]],
    pivot_tracks: list[tuple[list[EventKeyframe], list[EventKeyframe], list[EventKeyframe]]],
    pivot_child_pools: list[_IntervalSlotPool],
    free_pool: _IntervalSlotPool,
) -> tuple[int, int, int, int]:
    """分派单条经典 cue，返回 `(emitted, n_rot, rag_inc, param_inc)`。"""
    op = cue.classic_op
    assert op is not None
    rag_inc = param_inc = 0
    if op is ClassicSceneOp.PIVOT_RIBBON:
        e, r = _compile_pivot_ribbon(cue, bpm_points, pivot_busy, pivot_tracks, pivot_child_pools)
    elif op is ClassicSceneOp.DOMINO_CASCADE:
        e, r = _compile_domino_cascade(cue, bpm_points, free_pool)
    elif op is ClassicSceneOp.PERSPECTIVE_FRAME:
        e, r = _compile_perspective_frame(cue, structure, bpm_points, wall_blocked, free_pool)
    elif op is ClassicSceneOp.AFTERIMAGE_TRAIL:
        e, r = _compile_afterimage_trail(cue, w1_local_tracks, bpm_points, free_pool)
    elif op is ClassicSceneOp.BLACKOUT_SHUTTER:
        e, r = _compile_blackout_shutter(cue, bpm_points, free_pool)
    elif op is ClassicSceneOp.KINETIC_SWEEP:
        e, r = _compile_kinetic_sweep(cue, structure, bpm_points, free_pool)
    elif op is ClassicSceneOp.PARAMETRIC_EXPR:
        e, r = _compile_classic_parametric(cue, structure, bpm_points, free_pool)
        param_inc = int(e > 0)
    else:
        e, r, used = _compile_human_rag_clip(cue, bpm_points, rag_index, free_pool)
        rag_inc = int(used)
    return e, r, rag_inc, param_inc


def _assemble_classic_lines(
    pivot_tracks: Sequence[tuple[list[EventKeyframe], list[EventKeyframe], list[EventKeyframe]]],
    pivot_child_pools: Sequence[_IntervalSlotPool],
    free_pool: _IntervalSlotPool,
    *,
    line_id_offset: int,
    end_beat: Beat,
) -> tuple[list[JudgeLine], int]:
    lines: list[JudgeLine] = []
    n_pivots = 0
    for p_idx in range(MAX_CLASSIC_PIVOT_RIGS):
        child_pool = pivot_child_pools[p_idx]
        if not any(child_pool.slots):
            continue
        pivot_id = line_id_offset + len(lines)
        p_x, p_y, p_r = pivot_tracks[p_idx]
        lines.append(
            JudgeLine(
                line_id=pivot_id,
                name=f"ClassicPivot_{p_idx + 1}",
                father=0,
                rotate_with_father=True,
                is_cover=0,
                z_order=-6,
                event_layers=[
                    EventLayer(
                        layer_index=0,
                        move_x=_ensure_full_coverage_any(p_x, start_val=0.0, end_beat=end_beat),
                        move_y=_ensure_full_coverage_any(p_y, start_val=0.0, end_beat=end_beat),
                        rotate=_ensure_full_coverage_any(p_r, start_val=0.0, end_beat=end_beat),
                        alpha=_const_value_track(0.0, end_beat),
                        speed=_const_value_track(_DEFAULT_SPEED, end_beat),
                    )
                ],
            )
        )
        n_pivots += 1
        for c_idx, eps in enumerate(child_pool.slots):
            if eps:
                lines.append(
                    _finalize_slot_episodes(
                        eps,
                        line_id=line_id_offset + len(lines),
                        name=f"ClassicPivotChild_{p_idx + 1}_{c_idx + 1}",
                        father=pivot_id,
                        z_order=-3,
                        end_beat=end_beat,
                        is_extended=False,
                    )
                )
    for s_idx, eps in enumerate(free_pool.slots):
        if eps:
            lines.append(
                _finalize_slot_episodes(
                    eps,
                    line_id=line_id_offset + len(lines),
                    name=f"ClassicDecor_{s_idx + 1}",
                    father=0,
                    z_order=-3,
                    end_beat=end_beat,
                    is_extended=False,
                )
            )
    return lines, n_pivots


def _compile_classic_pool(
    plan: ChoreographyDirectorPlan,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    duration_s: float,
    w1_local_tracks: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    wall_blocked: Sequence[tuple[float, float]],
    rag_index: HumanMotifRagIndex,
    *,
    line_id_offset: int,
) -> tuple[list[JudgeLine], int, int, int, int, int, dict[str, int]]:
    end_beat = _beat_at(duration_s, bpm_points)
    pivot_busy: list[list[tuple[float, float]]] = [[] for _ in range(MAX_CLASSIC_PIVOT_RIGS)]
    pivot_tracks: list[tuple[list[EventKeyframe], list[EventKeyframe], list[EventKeyframe]]] = [
        ([], [], []) for _ in range(MAX_CLASSIC_PIVOT_RIGS)
    ]
    pivot_child_pools = [_IntervalSlotPool(cap) for cap in MAX_PIVOT_CHILD_SLOTS]
    free_pool = _IntervalSlotPool(MAX_CLASSIC_FREE_SLOTS)

    op_counts: dict[str, int] = {}
    n_rag_used = n_param = n_g4_rot = 0
    for cue in sorted(plan.classic_cues, key=lambda c: c.start_s):
        if cue.start_s >= duration_s - 0.12:
            continue
        clamped = (
            cue.model_copy(update={"end_s": min(cue.end_s, duration_s)})
            if cue.end_s > duration_s
            else cue
        )
        if clamped.end_s <= clamped.start_s + 0.08 or clamped.classic_op is None:
            continue
        emitted, rot_cnt, r_inc, p_inc = _dispatch_classic_cue(
            clamped,
            structure=structure,
            bpm_points=bpm_points,
            w1_local_tracks=w1_local_tracks,
            wall_blocked=wall_blocked,
            rag_index=rag_index,
            pivot_busy=pivot_busy,
            pivot_tracks=pivot_tracks,
            pivot_child_pools=pivot_child_pools,
            free_pool=free_pool,
        )
        if emitted > 0:
            op_key = clamped.classic_op.value
            op_counts[op_key] = op_counts.get(op_key, 0) + 1
            n_g4_rot += rot_cnt
            n_rag_used += r_inc
            n_param += p_inc

    lines, n_pivots = _assemble_classic_lines(
        pivot_tracks, pivot_child_pools, free_pool, line_id_offset=line_id_offset, end_beat=end_beat
    )
    peak_sim = free_pool.peak_simultaneous() + sum(p.peak_simultaneous() for p in pivot_child_pools)
    return lines, n_pivots, n_rag_used, n_param, n_g4_rot, peak_sim, op_counts


def _compile_extended_pool(
    plan: ChoreographyDirectorPlan,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    duration_s: float,
    *,
    line_id_offset: int,
) -> tuple[list[JudgeLine], int, bool, float, int, dict[str, int]]:
    if not plan.enable_extended or not plan.extended_cues:
        return [], 0, True, 0.0, 0, {}

    end_beat = _beat_at(duration_s, bpm_points)
    ext_pool = _IntervalSlotPool(MAX_EXTENDED_SLOTS)
    op_counts: dict[str, int] = {}
    total_pairs = n_param = 0
    all_periph_ok = True
    max_pulse_s = 0.0

    for idx, cue in enumerate(sorted(plan.extended_cues, key=lambda c: c.start_s)):
        if cue.start_s >= duration_s - 0.20:
            continue
        clamped = (
            cue.model_copy(update={"end_s": min(cue.end_s, duration_s)})
            if cue.end_s > duration_s
            else cue
        )
        if clamped.end_s <= clamped.start_s + 0.16:
            continue
        pairs = _build_antiphonal_pulse_pairs(clamped)
        if not pairs:
            continue
        c0, c1 = _resolve_cue_colors(clamped, plan.theme_palette, idx)
        op = clamped.extended_op
        assert op is not None
        if op in {ExtendedAccentOp.PERIPHERAL_BEAM_PAIR, ExtendedAccentOp.EDGE_SPECTRUM_TICKS}:
            np_here, ok_here, mp = _compile_extended_beam_or_ticks(
                clamped, pairs, c0, c1, bpm_points, ext_pool
            )
        elif op in {ExtendedAccentOp.CORNER_BRACKET_PULSE, ExtendedAccentOp.CINEMA_SHUTTER_BREATH}:
            np_here, ok_here, mp = _compile_extended_corner_or_shutter(
                clamped, pairs, c0, c1, bpm_points, ext_pool
            )
        else:
            np_here, ok_here, mp = _compile_extended_parametric(
                clamped, pairs, c0, c1, structure, bpm_points, ext_pool
            )
            n_param += int(np_here > 0)
        all_periph_ok = all_periph_ok and ok_here
        max_pulse_s = max(max_pulse_s, mp)
        if np_here > 0:
            total_pairs += np_here
            op_counts[op.value] = op_counts.get(op.value, 0) + 1

    ext_lines: list[JudgeLine] = []
    for s_idx, eps in enumerate(ext_pool.slots):
        if not eps:
            continue
        ext_lines.append(
            _finalize_slot_episodes(
                eps,
                line_id=line_id_offset + len(ext_lines),
                name=f"ExtAccent_{s_idx + 1}",
                father=0,
                z_order=-5,
                end_beat=end_beat,
                is_extended=True,
            )
        )
    return ext_lines, total_pairs, all_periph_ok, round(max_pulse_s, 3), n_param, op_counts


def compile_director_decor(
    plan: ChoreographyDirectorPlan,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    duration_s: float,
    *,
    w1_local_tracks: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    wall_blocked: Sequence[tuple[float, float]] = (),
    rag_index: HumanMotifRagIndex | None = None,
    line_id_offset: int = 4,
) -> tuple[list[JudgeLine], list[JudgeLine], DecorCompileStats]:
    """统一编译 Route B v3 经典轨与扩展轨（物理严格隔离，`enable_extended=False` 零副作用）。"""
    resolved_rag = rag_index if rag_index is not None else HumanMotifRagIndex.load_or_builtin()
    classic_lines, n_pivots, n_rag_used, n_c_param, n_g4_rot, peak_classic, c_counts = (
        _compile_classic_pool(
            plan,
            structure,
            bpm_points,
            duration_s,
            w1_local_tracks,
            wall_blocked,
            resolved_rag,
            line_id_offset=line_id_offset,
        )
    )
    ext_lines, n_pairs, periph_ok, max_pulse_s, n_e_param, e_counts = _compile_extended_pool(
        plan,
        structure,
        bpm_points,
        duration_s,
        line_id_offset=line_id_offset + len(classic_lines),
    )
    stats = DecorCompileStats(
        n_classic_cues=len(plan.classic_cues),
        n_extended_cues=len(plan.active_extended_cues()),
        extended_enabled=bool(plan.enable_extended),
        n_classic_lines=len(classic_lines) - n_pivots,
        n_pivot_rigs=n_pivots,
        n_extended_lines=len(ext_lines),
        n_rag_clips_used=n_rag_used,
        n_parametric_cues=n_c_param + n_e_param,
        extended_peripheral_ok=periph_ok,
        extended_max_pulse_s=max_pulse_s,
        n_antiphonal_pairs=n_pairs,
        peak_simultaneous_classic=peak_classic,
        classic_op_counts=tuple(sorted(c_counts.items())),
        extended_op_counts=tuple(sorted(e_counts.items())),
        n_g4_rotating_accents=n_g4_rot,
    )
    return classic_lines, ext_lines, stats


# ══════════════════════════════════════════════════════════════════════════════
# §4. 零外部 API 默认 v3 创意自动编排器（MERT+RAG + 孪生一致 + 严守扩展三铁律）
# ══════════════════════════════════════════════════════════════════════════════


def _section_mert_vec(structure: AudioStructure, sec: DirectorSection) -> NDArray[np.float32]:
    s0 = max(0, min(structure.n_steps - 1, round(sec.start_s * STEP_RATE_HZ)))
    s1 = max(s0 + 1, min(structure.n_steps, round(sec.end_s * STEP_RATE_HZ)))
    vec = np.asarray(
        np.mean(structure.mert_4hz[s0:s1].astype(np.float32), axis=0), dtype=np.float32
    )
    norm = float(np.linalg.norm(vec))
    return np.asarray(vec / norm, dtype=np.float32) if norm > 1e-6 else vec


def _make_classic_parametric_spec(sec_idx: int) -> ParametricExprSpec:
    hw, hh = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    if sec_idx % 2 == 0:
        return ParametricExprSpec(
            n_lines=4,
            x_expr=f"({0.58 * hw:.1f}) * cos(2.0 * pi * (idx_norm + 0.35 * u))",
            y_expr=f"({0.48 * hh:.1f}) * sin(2.0 * pi * (idx_norm + 0.35 * u))",
            rot_expr="90.0 * idx_norm + 75.0 * sin(pi * u)",
            alpha_expr="145.0 * sin(pi * u) * (0.75 + 0.25 * energy)",
            sample_hz=6.0,
            easing_type=_EASE_IN_OUT_SINE,
            description="4-line harmonic orbital ribbon",
        )
    return ParametricExprSpec(
        n_lines=4,
        x_expr=f"({0.74 * hw:.1f}) * (2.0 * idx_norm - 1.0) * (0.65 + 0.35 * cos(2.0 * pi * u))",
        y_expr=f"({0.42 * hh:.1f}) * sin(pi * (u + idx_norm))",
        rot_expr="48.0 * (2.0 * idx_norm - 1.0) * cos(pi * u)",
        alpha_expr="150.0 * smoothstep(0.0, 0.2, u) * smoothstep(1.0, 0.78, u)",
        sample_hz=6.0,
        easing_type=_EASE_OUT_CUBIC,
        description="4-line symmetric harmonic wave",
    )


def _make_ext_parametric_spec() -> ParametricExprSpec:
    hw, hh = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    return ParametricExprSpec(
        n_lines=2,
        x_expr=f"({0.84 * hw:.1f}) * (2.0 * k - 1.0)",
        y_expr=f"({0.52 * hh:.1f}) * (2.0 * u - 1.0) * (2.0 * k - 1.0)",
        rot_expr="90.0 * (2.0 * k - 1.0)",
        alpha_expr="160.0 * sin(pi * u)",
        scale_x_expr="0.025 + 0.032 * sin(pi * u)",
        scale_y_expr="1.6 + 0.8 * energy",
        sample_hz=8.0,
        easing_type=_EASE_OUT_CIRC,
        description="Peripheral edge rising beam",
    )


def _append_climax_classic_cues(
    sec: DirectorSection,
    *,
    cid_prefix: str,
    structure: AudioStructure,
    rag_index: HumanMotifRagIndex,
    twin_rag_map: dict[int, str],
    used_rag_ids: set[str],
    classic_cues: list[DecorSceneCue],
    rag_citations: list[str],
) -> None:
    shutter_end = min(sec.end_s, sec.start_s + min(2.6, 0.42 * sec.duration_s))
    classic_cues.append(
        DecorSceneCue(
            cue_id=f"{cid_prefix}_shutter",
            channel=VisualChannel.CLASSIC,
            start_s=max(0.0, sec.start_s - 0.55),
            end_s=shutter_end,
            section_id=sec.section_id,
            twin_group_id=sec.twin_group_id,
            classic_op=ClassicSceneOp.BLACKOUT_SHUTTER,
            n_lines=5,
            intensity=0.92,
            alpha_peak=175.0,
        )
    )
    if sec.end_s - shutter_end >= 2.2:
        motif_id = _pick_twin_rag_motif(
            sec,
            structure,
            rag_index,
            twin_rag_map,
            used_rag_ids,
            query="orbital rotating symmetric",
        )
        rag_citations.append(motif_id)
        classic_cues.append(
            DecorSceneCue(
                cue_id=f"{cid_prefix}_rag",
                channel=VisualChannel.CLASSIC,
                start_s=shutter_end + 0.12,
                end_s=sec.end_s - 0.10,
                section_id=sec.section_id,
                twin_group_id=sec.twin_group_id,
                classic_op=ClassicSceneOp.HUMAN_RAG_CLIP,
                n_lines=4,
                intensity=0.88,
                alpha_peak=136.0,
                rag_motif_id=motif_id,
            )
        )


def _append_layered_classic_cues(
    sec: DirectorSection,
    *,
    cid_prefix: str,
    structure: AudioStructure,
    rag_index: HumanMotifRagIndex,
    twin_rag_map: dict[int, str],
    used_rag_ids: set[str],
    classic_cues: list[DecorSceneCue],
    rag_citations: list[str],
) -> None:
    motif_id = _pick_twin_rag_motif(
        sec, structure, rag_index, twin_rag_map, used_rag_ids, query="symmetric sweep layered"
    )
    rag_citations.append(motif_id)
    rag_end = min(sec.end_s - 0.1, sec.start_s + min(sec.duration_s * 0.62, 8.5))
    if rag_end - sec.start_s >= 1.8:
        classic_cues.append(
            DecorSceneCue(
                cue_id=f"{cid_prefix}_rag",
                channel=VisualChannel.CLASSIC,
                start_s=sec.start_s,
                end_s=rag_end,
                section_id=sec.section_id,
                twin_group_id=sec.twin_group_id,
                classic_op=ClassicSceneOp.HUMAN_RAG_CLIP,
                n_lines=4,
                intensity=0.78,
                alpha_peak=136.0,
                rag_motif_id=motif_id,
            )
        )
    if sec.end_s - rag_end >= 2.0:
        classic_cues.append(
            DecorSceneCue(
                cue_id=f"{cid_prefix}_sweep",
                channel=VisualChannel.CLASSIC,
                start_s=rag_end + 0.15,
                end_s=sec.end_s - 0.1,
                section_id=sec.section_id,
                twin_group_id=sec.twin_group_id,
                classic_op=ClassicSceneOp.KINETIC_SWEEP,
                n_lines=2,
                intensity=0.74,
                alpha_peak=172.0,
            )
        )


def _append_section_classic_cues(
    sec: DirectorSection,
    *,
    sec_idx: int,
    structure: AudioStructure,
    rag_index: HumanMotifRagIndex,
    twin_rag_map: dict[int, str],
    used_rag_ids: set[str],
    classic_cues: list[DecorSceneCue],
    rag_citations: list[str],
    is_mini: bool,
) -> None:
    arch = sec.archetype
    dur = sec.duration_s
    if dur < 1.2 or arch is StageArchetype.S0_NEGATIVE_SPACE:
        return
    cid_prefix = f"c_s{sec.section_id}"
    if is_mini:
        if arch in {StageArchetype.S2_LAYERED_CAMERA, StageArchetype.S4_FRAMED_CALM}:
            classic_cues.append(
                DecorSceneCue(
                    cue_id=f"{cid_prefix}_frame",
                    channel=VisualChannel.CLASSIC,
                    start_s=sec.start_s,
                    end_s=sec.end_s,
                    section_id=sec.section_id,
                    twin_group_id=sec.twin_group_id,
                    classic_op=ClassicSceneOp.PERSPECTIVE_FRAME,
                    n_lines=2,
                    intensity=0.45,
                    alpha_peak=124.0,
                )
            )
        return

    if arch in {StageArchetype.S1_SYM_CLIMAX, StageArchetype.S3_KINETIC_BURST}:
        _append_climax_classic_cues(
            sec,
            cid_prefix=cid_prefix,
            structure=structure,
            rag_index=rag_index,
            twin_rag_map=twin_rag_map,
            used_rag_ids=used_rag_ids,
            classic_cues=classic_cues,
            rag_citations=rag_citations,
        )
        return

    if arch is StageArchetype.S4_FRAMED_CALM:
        classic_cues.append(
            DecorSceneCue(
                cue_id=f"{cid_prefix}_frame",
                channel=VisualChannel.CLASSIC,
                start_s=sec.start_s,
                end_s=sec.end_s,
                section_id=sec.section_id,
                twin_group_id=sec.twin_group_id,
                classic_op=ClassicSceneOp.PERSPECTIVE_FRAME,
                n_lines=2,
                intensity=0.60,
                alpha_peak=132.0,
            )
        )
    elif arch is StageArchetype.S5_ANTICIPATION_BRIDGE:
        classic_cues.append(
            DecorSceneCue(
                cue_id=f"{cid_prefix}_domino",
                channel=VisualChannel.CLASSIC,
                start_s=sec.start_s,
                end_s=sec.end_s,
                section_id=sec.section_id,
                twin_group_id=sec.twin_group_id,
                classic_op=ClassicSceneOp.DOMINO_CASCADE,
                n_lines=5,
                intensity=0.78,
                alpha_peak=160.0,
                stagger_s=0.07,
                spin_deg=42.0 if sec_idx % 2 == 0 else -42.0,
            )
        )
    elif arch is StageArchetype.S7_ANGLED_DIALOGUE:
        classic_cues.append(
            DecorSceneCue(
                cue_id=f"{cid_prefix}_trail",
                channel=VisualChannel.CLASSIC,
                start_s=sec.start_s,
                end_s=sec.end_s,
                section_id=sec.section_id,
                twin_group_id=sec.twin_group_id,
                classic_op=ClassicSceneOp.AFTERIMAGE_TRAIL,
                n_lines=3,
                intensity=0.72,
                alpha_peak=124.0,
                stagger_s=0.065,
            )
        )
        if dur >= 4.5:
            classic_cues.append(
                DecorSceneCue(
                    cue_id=f"{cid_prefix}_param",
                    channel=VisualChannel.CLASSIC,
                    start_s=sec.start_s + 0.4,
                    end_s=sec.end_s - 0.3,
                    section_id=sec.section_id,
                    twin_group_id=sec.twin_group_id,
                    classic_op=ClassicSceneOp.PARAMETRIC_EXPR,
                    n_lines=4,
                    intensity=0.72,
                    alpha_peak=136.0,
                    parametric=_make_classic_parametric_spec(sec_idx),
                )
            )
    elif arch is StageArchetype.S6_DUAL_CAMERA_DRIVE:
        classic_cues.append(
            DecorSceneCue(
                cue_id=f"{cid_prefix}_pivot",
                channel=VisualChannel.CLASSIC,
                start_s=sec.start_s,
                end_s=sec.end_s,
                section_id=sec.section_id,
                twin_group_id=sec.twin_group_id,
                classic_op=ClassicSceneOp.PIVOT_RIBBON,
                n_lines=3,
                intensity=0.82,
                alpha_peak=136.0,
                spin_deg=210.0 if sec_idx % 2 == 0 else -210.0,
                radius_px=270.0,
            )
        )
        if dur >= 5.5:
            t_mid = sec.start_s + 0.52 * dur
            classic_cues.append(
                DecorSceneCue(
                    cue_id=f"{cid_prefix}_domino",
                    channel=VisualChannel.CLASSIC,
                    start_s=t_mid,
                    end_s=min(sec.end_s - 0.15, t_mid + 3.2),
                    section_id=sec.section_id,
                    twin_group_id=sec.twin_group_id,
                    classic_op=ClassicSceneOp.DOMINO_CASCADE,
                    n_lines=4,
                    intensity=0.80,
                    alpha_peak=162.0,
                    stagger_s=0.06,
                )
            )
    else:
        _append_layered_classic_cues(
            sec,
            cid_prefix=cid_prefix,
            structure=structure,
            rag_index=rag_index,
            twin_rag_map=twin_rag_map,
            used_rag_ids=used_rag_ids,
            classic_cues=classic_cues,
            rag_citations=rag_citations,
        )


def _pick_twin_rag_motif(
    sec: DirectorSection,
    structure: AudioStructure,
    rag_index: HumanMotifRagIndex,
    twin_rag_map: dict[int, str],
    used_rag_ids: set[str],
    *,
    query: str,
) -> str:
    if sec.twin_group_id >= 0 and sec.twin_group_id in twin_rag_map:
        return twin_rag_map[sec.twin_group_id]
    audio_vec = _section_mert_vec(structure, sec)
    hits = rag_index.retrieve(
        audio_vec,
        query_text=query,
        archetype=sec.archetype,
        top_k=4,
        exclude_ids=used_rag_ids if len(rag_index) > len(used_rag_ids) + 4 else None,
        target_section_id=sec.section_id,
    )
    picked = (
        hits[0].motif.motif_id if hits else default_builtin_rag_index().clips()[0].summary.motif_id
    )
    used_rag_ids.add(picked)
    if sec.twin_group_id >= 0:
        twin_rag_map[sec.twin_group_id] = picked
    return picked


def _append_disciplined_extended_cues(
    control_sheet: GlobalControlSheet,
    palette: tuple[tuple[int, int, int], ...],
    extended_cues: list[DecorSceneCue],
    *,
    is_mini: bool,
) -> None:
    """严格按三大铁律调度扩展轨：仅在 `POST_CLIMAX_REST` 与 `RISING_PROGRESSION` 放置外围呼应脉冲。"""
    sections = control_sheet.sections
    climax_archs = {StageArchetype.S1_SYM_CLIMAX, StageArchetype.S3_KINETIC_BURST}
    high_archs = climax_archs | {StageArchetype.S6_DUAL_CAMERA_DRIVE}

    for idx, sec in enumerate(sections):
        dur = sec.duration_s
        if dur < 1.4:
            continue
        prev_is_climax = idx > 0 and sections[idx - 1].archetype in climax_archs
        next_is_high = idx + 1 < len(sections) and sections[idx + 1].archetype in high_archs
        pal_c0 = palette[idx % len(palette)]
        pal_c1 = palette[(idx + 1) % len(palette)]

        # 时机 1：高潮爆发后的间歇停滞休息段（POST_CLIMAX_REST）
        if prev_is_climax and sec.archetype not in climax_archs:
            win_end = min(sec.end_s, sec.start_s + min(3.4, dur))
            if win_end - sec.start_s >= 1.2:
                op = (
                    ExtendedAccentOp.CINEMA_SHUTTER_BREATH
                    if (is_mini or idx % 2 == 0)
                    else ExtendedAccentOp.CORNER_BRACKET_PULSE
                )
                zone = (
                    PeripheralZone.TOP_BOTTOM_SHUTTER
                    if op is ExtendedAccentOp.CINEMA_SHUTTER_BREATH
                    else PeripheralZone.OUTER_CORNERS
                )
                extended_cues.append(
                    DecorSceneCue(
                        cue_id=f"e_rest_s{sec.section_id}",
                        channel=VisualChannel.EXTENDED,
                        start_s=round(sec.start_s + 0.15, 3),
                        end_s=round(win_end, 3),
                        section_id=sec.section_id,
                        twin_group_id=sec.twin_group_id,
                        extended_op=op,
                        placement_phase=ExtendedPlacementPhase.POST_CLIMAX_REST,
                        peripheral_zone=zone,
                        temporal_symmetry=TemporalSymmetryMode.MIRROR_UD
                        if op is ExtendedAccentOp.CINEMA_SHUTTER_BREATH
                        else TemporalSymmetryMode.MIRROR_LR,
                        single_pulse_dur_s=0.62,
                        antiphonal_delay_s=0.68,
                        n_lines=4 if op is ExtendedAccentOp.CORNER_BRACKET_PULSE else 2,
                        alpha_peak=112.0 if is_mini else 148.0,
                        color_rgb=pal_c0,
                        color_end_rgb=pal_c1,
                    )
                )
            continue

        # 时机 2：音乐能量爬升进行期（RISING_PROGRESSION：S5 桥段或高潮前蓄力尾窗）
        if is_mini:
            continue
        is_rising = sec.archetype is StageArchetype.S5_ANTICIPATION_BRIDGE or (
            next_is_high
            and sec.archetype in {StageArchetype.S2_LAYERED_CAMERA, StageArchetype.S4_FRAMED_CALM}
            and dur >= 3.5
        )
        if not is_rising:
            continue
        w_start = (
            sec.start_s
            if sec.archetype is StageArchetype.S5_ANTICIPATION_BRIDGE
            else max(sec.start_s, sec.end_s - 3.2)
        )
        w_end = min(sec.end_s - 0.10, w_start + 3.0)
        if w_end - w_start < 1.2:
            continue
        cycle = len(extended_cues) % 3
        if cycle == 0:
            extended_cues.append(
                DecorSceneCue(
                    cue_id=f"e_rise_s{sec.section_id}",
                    channel=VisualChannel.EXTENDED,
                    start_s=round(w_start, 3),
                    end_s=round(w_end, 3),
                    section_id=sec.section_id,
                    twin_group_id=sec.twin_group_id,
                    extended_op=ExtendedAccentOp.PERIPHERAL_BEAM_PAIR,
                    placement_phase=ExtendedPlacementPhase.RISING_PROGRESSION,
                    peripheral_zone=PeripheralZone.LEFT_RIGHT_EDGES,
                    temporal_symmetry=TemporalSymmetryMode.MIRROR_LR,
                    single_pulse_dur_s=0.48,
                    antiphonal_delay_s=0.52,
                    n_lines=2,
                    alpha_peak=162.0,
                    color_rgb=pal_c0,
                    color_end_rgb=pal_c1,
                )
            )
        elif cycle == 1:
            extended_cues.append(
                DecorSceneCue(
                    cue_id=f"e_rise_s{sec.section_id}",
                    channel=VisualChannel.EXTENDED,
                    start_s=round(w_start, 3),
                    end_s=round(w_end, 3),
                    section_id=sec.section_id,
                    twin_group_id=sec.twin_group_id,
                    extended_op=ExtendedAccentOp.EDGE_SPECTRUM_TICKS,
                    placement_phase=ExtendedPlacementPhase.RISING_PROGRESSION,
                    peripheral_zone=PeripheralZone.TOP_SKY_MARGIN,
                    temporal_symmetry=TemporalSymmetryMode.CALL_RESPONSE,
                    single_pulse_dur_s=0.42,
                    antiphonal_delay_s=0.46,
                    n_lines=4,
                    alpha_peak=154.0,
                    color_rgb=pal_c0,
                    color_end_rgb=pal_c1,
                )
            )
        else:
            extended_cues.append(
                DecorSceneCue(
                    cue_id=f"e_rise_s{sec.section_id}",
                    channel=VisualChannel.EXTENDED,
                    start_s=round(w_start, 3),
                    end_s=round(w_end, 3),
                    section_id=sec.section_id,
                    twin_group_id=sec.twin_group_id,
                    extended_op=ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR,
                    placement_phase=ExtendedPlacementPhase.RISING_PROGRESSION,
                    peripheral_zone=PeripheralZone.LEFT_RIGHT_EDGES,
                    temporal_symmetry=TemporalSymmetryMode.MIRROR_LR,
                    single_pulse_dur_s=0.50,
                    antiphonal_delay_s=0.55,
                    n_lines=2,
                    alpha_peak=156.0,
                    color_rgb=pal_c0,
                    color_end_rgb=pal_c1,
                    parametric=_make_ext_parametric_spec(),
                )
            )


def build_default_v3_cues(
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    prediction: RouteBPrediction,
    *,
    rag_index: HumanMotifRagIndex | None = None,
    enable_extended: bool = True,
    user_prompt: str = "",
    theme_palette: tuple[tuple[int, int, int], ...] = DEFAULT_EXTENDED_PALETTE,
) -> ChoreographyDirectorPlan:
    """无外部 Omni API 密钥时，基于 MERT 结构 + 人类 RAG 自动编排完整 v3 导演方案。"""
    _ = prediction  # 预留接口，供后续结合模型预测动态加权
    resolved_rag = rag_index if rag_index is not None else HumanMotifRagIndex.load_or_builtin()
    is_mini = control_sheet.style_preset.lower().strip() == "minimalist_calm"

    classic_cues: list[DecorSceneCue] = []
    extended_cues: list[DecorSceneCue] = []
    rag_citations: list[str] = []
    twin_rag_map: dict[int, str] = {}
    used_rag_ids: set[str] = set()

    for idx, sec in enumerate(control_sheet.sections):
        _append_section_classic_cues(
            sec,
            sec_idx=idx,
            structure=structure,
            rag_index=resolved_rag,
            twin_rag_map=twin_rag_map,
            used_rag_ids=used_rag_ids,
            classic_cues=classic_cues,
            rag_citations=rag_citations,
            is_mini=is_mini,
        )

    if enable_extended:
        _append_disciplined_extended_cues(
            control_sheet, theme_palette, extended_cues, is_mini=is_mini
        )

    return ChoreographyDirectorPlan(
        control_sheet=control_sheet,
        enable_extended=enable_extended,
        artistic_concept=(
            "Route B v3 auto-choreography combining architectural classic rigs, "
            "human-mined RAG motifs, parametric ribbons, and peripheral antiphonal accents."
        ),
        user_prompt=user_prompt,
        director_backend="offline_mert_rag",
        theme_palette=theme_palette,
        classic_cues=classic_cues,
        extended_cues=extended_cues,
        rag_citations=list(dict.fromkeys(rag_citations)),
    )


__all__ = [
    "MAX_CLASSIC_FREE_SLOTS",
    "MAX_CLASSIC_PIVOT_RIGS",
    "MAX_EXTENDED_SLOTS",
    "MAX_PIVOT_CHILD_SLOTS",
    "DecorCompileStats",
    "build_default_v3_cues",
    "compile_director_decor",
]
