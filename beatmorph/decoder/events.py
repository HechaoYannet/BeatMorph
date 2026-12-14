"""解码事件：场事件 -> （Hold 配对）-> `DecodedEvent` -> 契约 `PhigrosNote`（Plan 05 §3.2）。

时间口径（红线 7 / Plan 00 §3.8 I11）：`DecodedEvent` 的**唯一时间字段是秒**，
τ 只存在于解码器内部的 `FieldEvent`（配对需要它）；秒 -> τ 的全部换算经
`beatmorph/field/grid` 的权威接口，本模块不实现第二套 BPM 积分。

Hold 语义：目标场把 Hold 拆成 **hold 通道（起点）+ hold_end 通道（终点）**，
且两者落在**同一 `(k, i_x, s)` 纤维**（plan 03 §2 偏离 3）。因此解码侧的配对规则
就是该编码的逆：在同一线、同一 x 桶、同一侧的纤维内，把每个起点与**其后最近的**
终点配对（终点在起点之前 = 无法配对，退回 hold_time = 0 并计入 `PairingStats`）。
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from beatmorph.core.contracts.field import ChartFieldSpec
from beatmorph.core.contracts.phigros import (
    RPE_ALPHA_MAX,
    RPE_SPEED_UNIT_RPE_Y_PER_SEC,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    RPE_STAGE_HEIGHT,
    RPE_STAGE_WIDTH,
    JudgeLine,
    NoteType,
    PhigrosChart,
    PhigrosNote,
    Side,
    above_from_side,
)
from beatmorph.field.grid import FieldGrid, seconds_to_tau, tau_bin_index, tau_to_seconds
from beatmorph.field.target import CHANNEL_INDEX, HOLD_END_CHANNEL

#: 通道索引 -> 音符类型（hold_end 通道**不在**其中：它是标记通道，不是音符）。
CHANNEL_NOTE_TYPE: Final[dict[int, NoteType]] = {
    channel: note_type for note_type, channel in CHANNEL_INDEX.items()
}


@dataclass(frozen=True, slots=True)
class FieldEvent:
    """场上的一个**标记点**（decoder 内部中间态，不跨模块）。

    与 `DecodedEvent` 的分工：本类型还带 τ（Hold 配对需要），且**不区分**起点/终点
    （由 `channel` 表达）。构造 `PhigrosNote` 之后即丢弃。
    """

    line_id: int
    tau: float
    x_bin: int
    side: Side
    channel: int
    confidence: float = 0.0


@dataclass(frozen=True, slots=True)
class DecodedEvent:
    """解码出的一个**事件**（Plan 05 §3.2；构造 `PhigrosNote` 后即丢弃）。

    Attributes:
        t_s: 判定时刻（**秒**；公共接口不出现帧索引，Plan 00 §3.8 I11）。
        line_id: 所属判定线（`judgeLineList` 索引）。
        position_x: RPE 舞台系 x 坐标单位。
        side: `side_from_above` 得到的侧别（禁 truthiness 分支）。
        note_type: RPE 音符类型（`type_raw = int(note_type)`）。
        hold_time_s: 仅 HOLD 有意义；**非 HOLD 恒为 0.0**（格式事实：非 Hold 的
            `endTime == startTime`）。HOLD 配不到终点时同样为 0.0（计入配对统计），
            只有被注入的非法事件才可能为负——后处理据此报 `HOLD_REVERSED`。
        is_fake: 生成侧默认 False（`isFake` 是否作为生成目标未统计，plan 05 §9-10）。
        confidence: 供 plan 04 迭代重掩码使用的置信度（Plan 05 §4.1-5）。
    """

    t_s: float
    line_id: int
    position_x: float
    side: Side
    note_type: NoteType
    hold_time_s: float
    is_fake: bool
    confidence: float


@dataclass(frozen=True, slots=True)
class PairingStats:
    """Hold 配对的诊断计数（不丢弃、不改动，只报告）。"""

    n_starts: int
    n_ends: int
    n_paired: int
    #: 配不到终点的 Hold 起点：`hold_time = 0`，**保留不丢弃**（含痕在报告里）
    n_unpaired_starts: int
    #: 配不到起点的 Hold 终点：不产生音符，**丢弃**并计数
    n_orphan_ends: int
    #: 配对成功但 `end <= start`（零时长 Hold；格式允许 `endTime == startTime`）
    n_zero_length: int

    @property
    def as_stats(self) -> dict[str, float]:
        """转成报告统计字典（键名以 `hold_` 前缀分组）。"""
        return {
            "hold_starts": float(self.n_starts),
            "hold_ends": float(self.n_ends),
            "hold_paired": float(self.n_paired),
            "hold_unpaired_starts": float(self.n_unpaired_starts),
            "hold_orphan_ends": float(self.n_orphan_ends),
            "hold_zero_length": float(self.n_zero_length),
        }


def note_type_for_channel(channel: int) -> NoteType:
    """通道 -> 音符类型（hold_end 通道不属于音符，调用前必须已排除）。"""
    try:
        return CHANNEL_NOTE_TYPE[int(channel)]
    except KeyError as exc:
        raise ValueError(
            f"通道 {channel!r} 不是音符通道（合法值：{sorted(CHANNEL_NOTE_TYPE)}；"
            f"hold_end 通道 {HOLD_END_CHANNEL} 是标记通道）",
        ) from exc


def x_center(x_bin: int, spec: ChartFieldSpec) -> float:
    """x 桶 -> 桶中心坐标（**唯一的**反查路径；禁止各模块自行 floor / +0.5）。"""
    if not 0 <= x_bin < spec.x_bins:
        raise IndexError(f"x_bin={x_bin} 越界（X={spec.x_bins}）")
    return spec.x_min + (x_bin + 0.5) * spec.dx


def _first_valid_end(
    fiber: list[float],
    flags: list[bool],
    *,
    start_tau: float,
    start_bin: int,
    min_hold_bins: int,
    max_tau: float,
    use_bisect_left: bool,
) -> int | None:
    """在单条 `hold_end` 纤维上查找满足最低/最高时长门槛的最早未使用终点。"""
    index = bisect_left(fiber, start_tau) if use_bisect_left else bisect_right(fiber, start_tau)
    min_end_bin = start_bin + min_hold_bins
    while index < len(fiber):
        if flags[index]:
            index += 1
            continue
        if min_hold_bins > 0 and tau_bin_index(fiber[index]) < min_end_bin:
            index += 1
            continue
        if fiber[index] > max_tau:
            return None
        return index
    return None


def _match_hold_end(
    event: FieldEvent,
    ends: dict[tuple[int, int, int], list[float]],
    used: dict[tuple[int, int, int], list[bool]],
    *,
    tol_bins: int,
    min_hold_bins: int = 1,
    max_hold_beats: float | None = None,
) -> tuple[tuple[int, int, int], int] | None:
    """在 `(line_id, x_bin ± tol_bins, side)` 内寻找最早且未使用的 `hold_end` 索引。"""
    start_bin = tau_bin_index(event.tau)
    max_tau = float("inf") if max_hold_beats is None else float(event.tau) + float(max_hold_beats)
    use_bisect_left = min_hold_bins == 0 and tol_bins == 0

    exact_key = (event.line_id, event.x_bin, int(event.side))
    exact_fiber = ends.get(exact_key, [])
    exact_idx = _first_valid_end(
        exact_fiber,
        used.get(exact_key, []),
        start_tau=event.tau,
        start_bin=start_bin,
        min_hold_bins=min_hold_bins,
        max_tau=max_tau,
        use_bisect_left=use_bisect_left,
    )
    if exact_idx is not None:
        return exact_key, exact_idx
    if tol_bins == 0:
        return None

    best_rank: tuple[float, int] | None = None
    matched: tuple[tuple[int, int, int], int] | None = None
    for dist in range(1, tol_bins + 1):
        for cand_x in (event.x_bin - dist, event.x_bin + dist):
            cand_key = (event.line_id, cand_x, int(event.side))
            fiber = ends.get(cand_key)
            if not fiber:
                continue
            cand_idx = _first_valid_end(
                fiber,
                used[cand_key],
                start_tau=event.tau,
                start_bin=start_bin,
                min_hold_bins=min_hold_bins,
                max_tau=max_tau,
                use_bisect_left=False,
            )
            if cand_idx is not None:
                rank = (fiber[cand_idx], dist)
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    matched = (cand_key, cand_idx)
    return matched


def pair_events(  # noqa: PLR0912
    events: Sequence[FieldEvent],
    grid: FieldGrid,
    *,
    spec: ChartFieldSpec | None = None,
    hold_pair_x_tol_bins: int = 0,
    min_hold_bins: int = 1,
    max_hold_beats: float | None = None,
) -> tuple[list[DecodedEvent], PairingStats]:
    """场标记点 -> `DecodedEvent`（含 Hold 起点/终点配对），输出**确定性排序**。

    排序键 `(t_s, line_id, position_x, side, note_type)`：与
    `PhigrosChart.sorted_notes()` 同口径，保证同 seed 两次解码逐字段一致。
    `hold_pair_x_tol_bins > 0` 时，同 x 桶找不到终点时允许在 `±hold_pair_x_tol_bins`
    邻近桶内匹配最近终点；`min_hold_bins >= 1` 防止同拍格亚格配对在吸附后坍缩成 0 时长；
    `max_hold_beats` 限制最大配对跨度，防止无关残余终点跨曲形成超长鬼音符。
    """
    if grid.t_bins <= 0 or not grid.bpm_points:
        raise ValueError("pair_events 需要已绑定时间轴的网格（t_bins > 0 且 bpm_points 非空）")
    if hold_pair_x_tol_bins < 0:
        raise ValueError(f"hold_pair_x_tol_bins 必须 >= 0，得到 {hold_pair_x_tol_bins}")
    if min_hold_bins < 0:
        raise ValueError(f"min_hold_bins 必须 >= 0，得到 {min_hold_bins}")
    if max_hold_beats is not None and max_hold_beats <= 0.0:
        raise ValueError(f"max_hold_beats 必须 > 0，得到 {max_hold_beats}")
    bpm_points = grid.bpm_points
    if spec is None:
        k = max((event.line_id for event in events), default=0) + 1
        spec = grid.spec(k)

    ordered = sorted(
        events,
        key=lambda event: (event.line_id, event.tau, event.x_bin, int(event.side), event.channel),
    )
    ends: dict[tuple[int, int, int], list[float]] = {}
    starts: list[FieldEvent] = []
    for event in ordered:
        if event.channel == HOLD_END_CHANNEL:
            ends.setdefault((event.line_id, event.x_bin, int(event.side)), []).append(event.tau)
        else:
            starts.append(event)
    used: dict[tuple[int, int, int], list[bool]] = {
        key: [False] * len(values) for key, values in ends.items()
    }

    decoded: list[DecodedEvent] = []
    n_paired = 0
    n_unpaired = 0
    n_zero_length = 0
    for event in starts:
        note_type = note_type_for_channel(event.channel)
        hold_time = 0.0
        if note_type is NoteType.HOLD:
            matched = _match_hold_end(
                event,
                ends,
                used,
                tol_bins=hold_pair_x_tol_bins,
                min_hold_bins=min_hold_bins,
                max_hold_beats=max_hold_beats,
            )
            if matched is not None:
                m_key, m_idx = matched
                used[m_key][m_idx] = True
                n_paired += 1
                hold_time = float(
                    tau_to_seconds(ends[m_key][m_idx], bpm_points)
                    - tau_to_seconds(event.tau, bpm_points),
                )
                if hold_time <= 0.0:
                    n_zero_length += 1
            else:
                n_unpaired += 1
        decoded.append(
            DecodedEvent(
                t_s=float(tau_to_seconds(event.tau, bpm_points)),
                line_id=event.line_id,
                position_x=x_center(event.x_bin, spec),
                side=event.side,
                note_type=note_type,
                hold_time_s=hold_time,
                is_fake=False,
                confidence=float(event.confidence),
            ),
        )

    n_orphan = sum(1 for key, flags in used.items() for flag in flags if not flag)
    decoded.sort(key=event_sort_key)
    stats = PairingStats(
        n_starts=len(starts),
        n_ends=sum(len(values) for values in ends.values()),
        n_paired=n_paired,
        n_unpaired_starts=n_unpaired,
        n_orphan_ends=n_orphan,
        n_zero_length=n_zero_length,
    )
    return decoded, stats


def event_sort_key(event: DecodedEvent) -> tuple[float, int, float, int, int]:
    """`DecodedEvent` 的确定性排序键（与 `sorted_notes` 同口径 + 侧别/类型消歧）。"""
    return (
        event.t_s,
        event.line_id,
        event.position_x,
        int(event.side),
        int(event.note_type),
    )


def events_to_notes(events: Sequence[DecodedEvent]) -> list[PhigrosNote]:
    """`DecodedEvent` -> 契约 `PhigrosNote`（`*_raw` 双写口径）。

    映射全部经契约函数：`type_raw = int(note_type)`（RPE 枚举即 RPE 数字）、
    `above_raw = above_from_side(side)`（背面规范代表值 0）。

    Raises:
        ValueError: `hold_time_s < 0`（反向 Hold；应先经后处理检出并留痕，见
            `beatmorph.decoder.postprocess.legality`）。
    """
    notes: list[PhigrosNote] = []
    for event in events:
        if event.hold_time_s < 0.0:
            raise ValueError(
                f"反向 Hold（hold_time_s={event.hold_time_s}）不得进入契约层："
                "IR 的 hold_time 有 ge=0 约束，必须先由后处理按红线检出并留痕",
            )
        notes.append(
            PhigrosNote(
                line_id=event.line_id,
                t=float(event.t_s),
                position_x=float(event.position_x),
                side=event.side,
                type=event.note_type,
                hold_time=float(event.hold_time_s),
                is_fake=event.is_fake,
                above_raw=above_from_side(event.side),
                type_raw=int(event.note_type),
                is_fake_raw=1 if event.is_fake else 0,
            ),
        )
    return notes


def confidence_array(events: Sequence[DecodedEvent]) -> np.ndarray:
    """置信度数组（与 `events` 同序；供 plan 04 迭代重掩码与评估对齐）。"""
    return np.asarray([event.confidence for event in events], dtype=np.float64)


# ══════════════════════════════════════════════════════════════
# 判定线资格闸门（红线 6 的输入侧：不该被判定的线一个 note 都不该有）
# ══════════════════════════════════════════════════════════════

#: 闸门记账的稳定键（进 decode_stats / 产物 meta.json，便于事后审计）。
LINE_FILTER_KEYS: Final[tuple[str, ...]] = (
    "line_filter_allowed_lines",
    "line_filter_kept_events",
    "line_filter_dropped_empty_line",
    "line_filter_dropped_invisible",
    "line_filter_dropped_kinematic",
)

#: Tier-B 解码/导出运动学门禁常量（全部物理量引用契约常量）。
_KINEMATIC_STAGE_BOUNDS_FACTOR: Final[float] = 1.0
_KINEMATIC_MIN_SPEED: Final[float] = 0.1
_KINEMATIC_MAX_TELEPORT_SPEED: Final[float] = 80.0
_KINEMATIC_MIN_FLOOR_DISP: Final[float] = 1.0
_PRE_HIT_OFFSCREEN_CLEARANCE_RPE_Y: Final[float] = 2.0 * float(RPE_STAGE_WIDTH)
_PRE_HIT_MIN_READABLE_CLEARANCE_RPE_Y: Final[float] = 0.5 * float(RPE_STAGE_HEIGHT)
_PRE_HIT_MIN_READABLE_WINDOW_S: Final[float] = 0.25
_PRE_HIT_WALK_DT_S: Final[float] = 0.02


def _has_alpha_track(chart: PhigrosChart, line_id: int) -> bool:
    """该判定线**自身**是否包含非空 `alphaEvents`（A 级 prpr 语义：仅看本线，不继承 father）。"""
    return chart.lines[line_id].has_self_alpha_track()


def _line_has_speed_track(line: JudgeLine) -> bool:
    """该判定线自身是否包含非空 `speedEvents`。"""
    return any(bool(layer.speed) for layer in line.event_layers)


def _walk_pre_hit_floor(
    chart: PhigrosChart,
    line: JudgeLine,
    *,
    t_s: float,
    note_speed: float,
    eff_cur: float,
) -> tuple[bool, float | None]:
    """从命中时刻沿时间轴向前回溯累积 `floorPosition`，检查静止/反转过渡段后的可读视野。"""
    sgn = 1.0 if eff_cur >= 0.0 else -1.0
    v_cur = abs(eff_cur)
    t_cur = float(t_s)
    dy = 0.0
    while t_cur > 0.0 and dy < _PRE_HIT_OFFSCREEN_CLEARANCE_RPE_Y:
        t_prev = max(0.0, t_cur - _PRE_HIT_WALK_DT_S)
        b_prev = float(seconds_to_tau(t_prev, chart.bpm_points))
        v_prev = sgn * float(line.sum_track("speed", b_prev)) * float(note_speed)
        if v_prev < _KINEMATIC_MIN_SPEED:
            avail_t = float(t_s) - t_cur
            if (
                avail_t < _PRE_HIT_MIN_READABLE_WINDOW_S
                or dy < _PRE_HIT_MIN_READABLE_CLEARANCE_RPE_Y
            ):
                return False, None
            return True, round(avail_t, 4)
        dy += 0.5 * (v_cur + v_prev) * (t_cur - t_prev) * float(RPE_SPEED_UNIT_RPE_Y_PER_SEC)
        t_cur = t_prev
        v_cur = v_prev
    if t_s >= _PRE_HIT_MIN_READABLE_WINDOW_S and dy < _KINEMATIC_MIN_FLOOR_DISP:
        return False, None
    return True, None


def pre_hit_approach_horizon(
    chart: PhigrosChart,
    *,
    line_id: int,
    t_s: float,
    note_speed: float = 1.0,
    speed_required_lines: frozenset[int] | None = None,
) -> tuple[bool, float | None]:
    """沿命中时刻回溯累积 `floorPosition` 位移，判定可玩性并返回防提前悬停的 `visibleTime` 上界。

    在 `prpr` 运行时中，若判定线在 `speed=0`（或反向）表演段结束恢复下落时未插 `999` 高度壁垒，
    带 `visibleTime=999999` 的下游音符会提前几十秒静止悬停在表演线局部 Y 轴上。
    返回 `(是否可玩, 需钳位的 visible_time_s 或 None)`。
    """
    if not 0 <= line_id < len(chart.lines):
        return True, None
    line = chart.lines[line_id]
    if not _line_has_speed_track(line):
        return True, None
    beats = float(seconds_to_tau(t_s, chart.bpm_points))
    raw_line_speed = float(line.sum_track("speed", beats))
    if abs(raw_line_speed) > _KINEMATIC_MAX_TELEPORT_SPEED:
        return False, None
    need_speed = speed_required_lines is None or line_id in speed_required_lines
    if not need_speed:
        return True, None
    eff_cur = raw_line_speed * float(note_speed)
    if abs(eff_cur) < _KINEMATIC_MIN_SPEED:
        return False, None
    return _walk_pre_hit_floor(
        chart,
        line,
        t_s=t_s,
        note_speed=note_speed,
        eff_cur=eff_cur,
    )


def approach_speed_required_lines(
    chart: PhigrosChart,
    *,
    strict_positive_alpha: bool = False,
) -> frozenset[int]:
    """返回在解码/导出期要求具备正常下落速度（`|speed| >= 0.1`）的判定线集合。

    纯零速扫线玩法（某线带有 `speedEvents` 且其可计分音符命中时刻全部 `|speed| < 0.1`）
    会被豁免；既包含正常下落可玩音符又有零速表演段的混合线则必须检查 approach 速度。
    """
    has_speed_track = {lid for lid, line in enumerate(chart.lines) if _line_has_speed_track(line)}
    if not has_speed_track:
        return frozenset()
    mask = scorable_note_mask(chart, strict_positive_alpha=strict_positive_alpha)
    lines_with_scorable: set[int] = set()
    lines_with_nonzero_speed: set[int] = set()
    for note, ok in zip(chart.notes, mask, strict=True):
        if not ok:
            continue
        lid = int(note.line_id)
        lines_with_scorable.add(lid)
        if lid in has_speed_track:
            hb = float(seconds_to_tau(note.t, chart.bpm_points))
            if abs(float(chart.lines[lid].sum_track("speed", hb))) >= _KINEMATIC_MIN_SPEED:
                lines_with_nonzero_speed.add(lid)
    exempt_zero_speed_sweep = lines_with_scorable - lines_with_nonzero_speed
    return frozenset(has_speed_track - exempt_zero_speed_sweep)


def _hit_alpha_is_scorable(
    line: JudgeLine,
    beats: float,
    *,
    opacity_threshold: float,
    strict_positive_alpha: bool,
) -> bool:
    """命中时刻本线透明度是否满足可计分阈值。"""
    raw_alpha = float(line.self_alpha_raw_at(beats))
    if opacity_threshold > 0.0:
        return (raw_alpha / RPE_ALPHA_MAX) > float(opacity_threshold)
    if strict_positive_alpha and line.has_self_alpha_track():
        return raw_alpha > 0.0
    return raw_alpha >= 0.0


def point_is_kinematically_playable(
    chart: PhigrosChart,
    *,
    line_id: int,
    t_s: float,
    position_x: float,
    speed_required_lines: frozenset[int] | None = None,
    stage_bounds_factor: float = _KINEMATIC_STAGE_BOUNDS_FACTOR,
) -> bool:
    """判断生成音符在 `(line_id, t_s, position_x)` 处是否具备可玩运动学状态（Tier B 解码闸门）。"""
    if not 0 <= line_id < len(chart.lines):
        return True
    line = chart.lines[line_id]
    beats = float(seconds_to_tau(t_s, chart.bpm_points))
    pose = line.pose_at(beats, chart)
    rad = math.radians(pose.rotate_deg)
    wx = pose.x + float(position_x) * math.cos(rad)
    wy = pose.y + float(position_x) * math.sin(rad)
    if abs(wx) > float(stage_bounds_factor) * float(RPE_STAGE_HALF_WIDTH) or abs(wy) > float(
        stage_bounds_factor
    ) * float(RPE_STAGE_HALF_HEIGHT):
        return False

    ok, _vis = pre_hit_approach_horizon(
        chart,
        line_id=line_id,
        t_s=t_s,
        note_speed=1.0,
        speed_required_lines=speed_required_lines,
    )
    return ok


def note_is_scorable(
    chart: PhigrosChart,
    note: PhigrosNote,
    *,
    opacity_threshold: float = 0.0,
    unknown_alpha_is_visible: bool = True,
    strict_positive_alpha: bool = False,
    check_hold_span: bool = False,
) -> bool:
    """**唯一**的「这个 note 算不算可计分」判据（prpr 运行时 A 级语义 / RFC-0048 严格在场模式）。

    可计分条件：
    1. `not note.is_fake`；
    2. 所属 `line.attach_ui is None`（非 UI 挂载装饰线）；
    3. `note.alpha > 0` 且若 `visible_time` 有限则 `>= 0.05`；
    4. 命中时刻本线未钳位透明度满足：
       - 默认 (`strict_positive_alpha=False`, `opacity_threshold <= 0`): `raw_alpha >= 0.0`；
       - `strict_positive_alpha=True` (RFC-0048 R4，在且仅在带 `alphaEvents` 的线上检查): `raw_alpha > 0.0`；
       - `opacity_threshold > 0`: `(raw_alpha / RPE_ALPHA_MAX) > opacity_threshold`。
    5. `check_hold_span=True` 且为正时长 `HOLD` 时，中点与终点时刻本线 `raw_alpha >= 0.0`。
    """
    _ = unknown_alpha_is_visible  # prpr 下无 alphaEvents 求和为 0.0 >= 0.0，两侧统一无需分支
    line_id = int(note.line_id)
    if (
        bool(note.is_fake)
        or int(note.alpha) <= 0
        or (math.isfinite(float(note.visible_time)) and float(note.visible_time) < 0.05)
        or not 0 <= line_id < len(chart.lines)
    ):
        return False
    line = chart.lines[line_id]
    if line.attach_ui is not None:
        return False
    beats = float(seconds_to_tau(note.t, chart.bpm_points))
    if not _hit_alpha_is_scorable(
        line,
        beats,
        opacity_threshold=opacity_threshold,
        strict_positive_alpha=strict_positive_alpha,
    ):
        return False
    if (
        check_hold_span
        and note.is_hold()
        and float(note.hold_time) > 0.0
        and line.has_self_alpha_track()
    ):
        end_beats = float(seconds_to_tau(float(note.t) + float(note.hold_time), chart.bpm_points))
        mid_beats = 0.5 * (beats + end_beats)
        return (
            float(line.self_alpha_raw_at(mid_beats)) >= 0.0
            and float(line.self_alpha_raw_at(end_beats)) >= 0.0
        )
    return True


def scorable_note_mask(
    chart: PhigrosChart,
    *,
    opacity_threshold: float = 0.0,
    unknown_alpha_is_visible: bool = True,
    strict_positive_alpha: bool = False,
) -> list[bool]:
    """与 `chart.notes` **等长同序**的可计分掩码（目标过滤与台账都用它）。"""
    return [
        note_is_scorable(
            chart,
            note,
            opacity_threshold=opacity_threshold,
            unknown_alpha_is_visible=unknown_alpha_is_visible,
            strict_positive_alpha=strict_positive_alpha,
        )
        for note in chart.notes
    ]


def scorable_lines(
    chart: PhigrosChart,
    *,
    opacity_threshold: float = 0.0,
    strict_positive_alpha: bool = False,
) -> frozenset[int]:
    """允许承载 note 的判定线集合 = 「**有可计分 note**」的线（决策者 2026-09-30 裁定的口径）。

    为什么不是「有 note 的线」：旧口径是

    ```python
    frozenset(int(note.line_id) for note in template.notes)
    ```

    它只看**有没有 note**，于是模板里「只有假音符」或「命中时线不可见」的线也被当成能承载 note 的线。
    实测（调研任务 research/kipphi-rpejson 的报告 §1，模板 15831）：34 条线里旧口径放过 0/28/29
    三条**表演线**，产物在它们上面放了 23 个 note（5.6%）；而真实语料 45 张 / 53 007 个 note 里
    **落在装饰线上的可计分 note = 0** ⇒ 我们的产物是唯一的例外。

    本仓自己的 split 上同口径复核（`runs/_probe_scorable_share.py`，train 300 张 / 392 502 note）：
    命中时线不可见 **22.81%**（其中真线上 12.94%）、可计分 75.08%、**可计分落在装饰线上 = 0**。

    口径与 :func:`filter_field_events_by_line` 逐条一致：fake 不计分；线**没有 alpha 轨**时
    「可见性未知」⇒ **不因可见性剔除**（理由见 :func:`_has_alpha_track`）。
    """
    mask = scorable_note_mask(
        chart,
        opacity_threshold=opacity_threshold,
        strict_positive_alpha=strict_positive_alpha,
    )
    return frozenset(int(note.line_id) for note, ok in zip(chart.notes, mask, strict=True) if ok)


def subchart_line_order(
    chart: PhigrosChart,
    *,
    opacity_threshold: float = 0.0,
    unknown_alpha_is_visible: bool = False,
) -> list[int]:
    """`gameplay_subchart` 保留下来的**原线索引**（按原相对顺序）。

    单独暴露它的理由：调用方（e2e）必须把摘掉的装饰线**原样封存**、导出时按原索引插回
    （见 :func:`restore_full_lines`），而回插需要的正是这张映射表 —— 让调用方各自重算一遍
    「哪些线算真线」是这类口径最容易分叉的地方（本仓已为此付过代价）。
    """
    mask = scorable_note_mask(
        chart,
        opacity_threshold=opacity_threshold,
        unknown_alpha_is_visible=unknown_alpha_is_visible,
    )
    real = {int(note.line_id) for note, ok in zip(chart.notes, mask, strict=True) if ok}
    keep: set[int] = set(real)
    for line_id in real:
        keep |= {int(line.line_id) for line in chart.lines[line_id].ancestry(chart)}
    return [index for index in range(len(chart.lines)) if index in keep]


def restore_full_lines(
    chart: PhigrosChart,
    *,
    template: PhigrosChart,
    order: Sequence[int],
) -> PhigrosChart:
    """把「去表演子谱面」上生成的结果**按原索引插回**完整模板（装饰线原样写回）。

    为什么必须有它（决策者口径 2026-09-30 + `data.scorable_target`）：

    * 训练时线轴是**去表演后的真线集**（`gameplay_subchart`：真线 ∪ 祖先，重编号）；
    * 因此**生成侧也必须用同一条线轴**，否则「模型的第 k 条线」是训练里另一条线，
      line embedding 学到的一切都会错配，而产物照旧导出、**不报错**；
    * 导出时线集要回到**原谱面**（装饰线与它们的运动/透明度轨一字不改），note 的
      `line_id` 按 `order` 反查回原索引。

    Args:
        chart: 线轴 = 子谱面（`len(chart.lines) == len(order)`）的产物。
        template: **原**谱面（装饰线的唯一来源；逐字不改）。
        order: `subchart_line_order(template)` 的结果（严格递增的原线索引）。

    Raises:
        ValueError: 形状不匹配或索引越界（宁可不导出，也不导出错位的线身份）。
    """
    resolved = [int(value) for value in order]
    if resolved != sorted(resolved) or len(set(resolved)) != len(resolved):
        raise ValueError(f"order 必须是严格递增的原线索引：{order!r}")
    if len(chart.lines) != len(resolved):
        raise ValueError(
            f"子谱面有 {len(chart.lines)} 条线，order 有 {len(resolved)} 个索引：线轴不是同一套",
        )
    if any(not 0 <= index < len(template.lines) for index in resolved):
        raise ValueError(f"order 里有越界索引（模板 {len(template.lines)} 条线）：{order!r}")
    notes = [
        note.model_copy(update={"line_id": resolved[int(note.line_id)]}) for note in chart.notes
    ]
    return chart.model_copy(update={"lines": list(template.lines), "notes": notes})


def gameplay_subchart(
    chart: PhigrosChart,
    *,
    opacity_threshold: float = 0.0,
    unknown_alpha_is_visible: bool = False,
) -> PhigrosChart:
    """谱面 -> **只含可玩内容**的子谱面：真线（∪ 其祖先线）+ 只留可计分 note。

    决策者口径（2026-09-30）：「将谱面表演的所有成分去掉，包括不计分 note、装饰线、不可见线等，
    **train 和 val 口径必须相同**」。实测（`runs/_probe_line_strip.py`，各 300 张）：

    | | 全部线（中位） | 真线（中位） | 可计分 note |
    |---|---|---|---|
    | train | 26（p90 68，max 240） | **5**（p90 12） | 75.17% |
    | val | 25（p90 62，max 434） | **5**（p90 13） | 79.02% |

    ⇒ 线轴缩到约 **1/5**，k_max=128 的超限行从 2.0–2.7% 降到 **0**（覆盖变好），
    而模型不再需要把大部容量用在「这条线上 λ 恒为 0」上。

    **为什么必须连带祖先线**：`JudgeLine.pose_at` 会把父线的位移/旋转合成进来，
    真线的**几何**可能由一条自己没有可计分 note 的线驱动；摘掉它等于换了输入而不是去掉表演。
    实测代价极小：train 平均 **0.06** 条/谱（4.7% 的谱需要），val **0.17** 条/谱（5.4%）。

    线序与原索引**保持相对顺序**（`father` 与 `note.line_id` 一并重映射）；
    被摘掉的装饰线由调用方**原样封存**，导出时按原索引插回（本函数不负责回插）。
    `meta` 不动 ⇒ τ 轴与窗口集合不因去表演而改变。

    Raises:
        ValueError: 整张谱面没有任何可计分 note（调用方应据此跳过该行，而不是喂一张空谱）。
    """
    order = subchart_line_order(
        chart,
        opacity_threshold=opacity_threshold,
        unknown_alpha_is_visible=unknown_alpha_is_visible,
    )
    if not order:
        raise ValueError("谱面没有任何可计分 note：没有可玩内容（调用方应据此跳过该行）")
    mask = scorable_note_mask(
        chart,
        opacity_threshold=opacity_threshold,
        unknown_alpha_is_visible=unknown_alpha_is_visible,
    )
    remap = {old: new for new, old in enumerate(order)}
    lines = [
        chart.lines[old].model_copy(
            update={"line_id": remap[old], "father": remap.get(int(chart.lines[old].father), -1)},
        )
        for old in order
    ]
    notes = [
        note.model_copy(update={"line_id": remap[int(note.line_id)]})
        for note, ok in zip(chart.notes, mask, strict=True)
        if ok
    ]
    return chart.model_copy(update={"lines": lines, "notes": notes})


def filter_field_events_by_line(
    events: Sequence[FieldEvent],
    *,
    chart: PhigrosChart,
    window_grid: FieldGrid,
    origin_s: float,
    allowed_lines: frozenset[int] | None = None,
    opacity_threshold: float = 0.0,
    strict_positive_alpha: bool = False,
    kinematic_filter: bool = False,
    spec: ChartFieldSpec | None = None,
    speed_required_lines: frozenset[int] | None = None,
    stage_bounds_factor: float = _KINEMATIC_STAGE_BOUNDS_FACTOR,
) -> tuple[list[FieldEvent], dict[str, float]]:
    """丢掉「**此刻不该承载 note**」的判定线上的场事件（在配对之前）。

    三条判据：

    1. **不可见**（`alpha` 闸门）：该线在事件绝对时刻的不透明度低于门槛（仅当该线带
       `alphaEvents` 时判定）；
    2. **不该有 note 的线**（装饰 / 纯表演线）：不在 `allowed_lines` 中或挂载了 `attachUI`；
    3. **运动学不可玩状态**（`kinematic_filter=True`）：混合真线处于 `speed=0` 静止胶水/表演态、
       瞬移高速脉冲态、命中坐标飞出可见舞台或瞬时鞭打闪光态。

    为什么放在**配对之前**：Hold 的起点与终点落在同一纤维，先配对后过滤会制造孤儿端点；
    先过滤则两者一起消失，PairingStats 仍然自洽。

    Returns:
        (保留的事件, 记账)；记账键见 LINE_FILTER_KEYS。
    """
    kept: list[FieldEvent] = []
    dropped_empty = 0
    dropped_invisible = 0
    dropped_kinematic = 0
    opacity: dict[tuple[int, int], float] = {}
    kinematic_cache: dict[tuple[int, int, int], bool] = {}
    resolved_spec = spec if spec is not None else window_grid.spec(max(len(chart.lines), 1))
    resolved_speed_lines = (
        approach_speed_required_lines(chart, strict_positive_alpha=strict_positive_alpha)
        if kinematic_filter and speed_required_lines is None
        else speed_required_lines
    )
    for event in events:
        line_id = int(event.line_id)
        if allowed_lines is not None and line_id not in allowed_lines:
            dropped_empty += 1
            continue
        if 0 <= line_id < len(chart.lines) and chart.lines[line_id].attach_ui is not None:
            dropped_empty += 1
            continue
        t_bin = int(tau_bin_index(event.tau))
        absolute_s: float | None = None
        if 0 <= line_id < len(chart.lines) and _has_alpha_track(chart, line_id):
            key = (line_id, t_bin)
            raw_alpha = opacity.get(key)
            if raw_alpha is None:
                absolute_s = float(origin_s) + float(
                    tau_to_seconds(event.tau, window_grid.bpm_points),
                )
                beats = float(seconds_to_tau(absolute_s, chart.bpm_points))
                raw_alpha = float(chart.lines[line_id].self_alpha_raw_at(beats))
                opacity[key] = raw_alpha
            invisible = (
                (raw_alpha / RPE_ALPHA_MAX) <= float(opacity_threshold)
                if opacity_threshold > 0.0
                else (raw_alpha <= 0.0 if strict_positive_alpha else raw_alpha < 0.0)
            )
            if invisible:
                dropped_invisible += 1
                continue
        if kinematic_filter and 0 <= line_id < len(chart.lines):
            k_key = (line_id, t_bin, int(event.x_bin))
            playable = kinematic_cache.get(k_key)
            if playable is None:
                if absolute_s is None:
                    absolute_s = float(origin_s) + float(
                        tau_to_seconds(event.tau, window_grid.bpm_points),
                    )
                playable = point_is_kinematically_playable(
                    chart,
                    line_id=line_id,
                    t_s=absolute_s,
                    position_x=x_center(int(event.x_bin), resolved_spec),
                    speed_required_lines=resolved_speed_lines,
                    stage_bounds_factor=stage_bounds_factor,
                )
                kinematic_cache[k_key] = playable
            if not playable:
                dropped_kinematic += 1
                continue
        kept.append(event)
    allowed = float(len(allowed_lines)) if allowed_lines is not None else -1.0
    stats = {
        "line_filter_allowed_lines": allowed,
        "line_filter_kept_events": float(len(kept)),
        "line_filter_dropped_empty_line": float(dropped_empty),
        "line_filter_dropped_invisible": float(dropped_invisible),
        "line_filter_dropped_kinematic": float(dropped_kinematic),
    }
    return kept, stats


__all__ = [
    "CHANNEL_NOTE_TYPE",
    "LINE_FILTER_KEYS",
    "DecodedEvent",
    "FieldEvent",
    "PairingStats",
    "approach_speed_required_lines",
    "confidence_array",
    "event_sort_key",
    "events_to_notes",
    "filter_field_events_by_line",
    "gameplay_subchart",
    "note_is_scorable",
    "note_type_for_channel",
    "pair_events",
    "point_is_kinematically_playable",
    "pre_hit_approach_horizon",
    "restore_full_lines",
    "scorable_lines",
    "scorable_note_mask",
    "subchart_line_order",
    "x_center",
]
