"""Expressive, invariant-safe Python choreography API (`StageCanvas` / `LineHandle`).

Allows any frontier multimodal LLM or human charter to author and surgically edit
Phigros (RPEJSON v140) stage choreography in idiomatic Python while guaranteeing:

1. **Frozen Stage-1 Playability**: Line 0 (`CameraRig`) and core working lines
   (typically Lines 1..3 carrying all playable notes) keep their exact `line_id`s
   and note lists bit-for-bit intact.
2. **Classic / Extended Strict Separation**: Pure classic lines (`line.png`) forbid
   `scale_x` / `scale_y` / `color`; extended lines are automatically skipped when
   `enable_extended=False` for 100% lossless classic fallback.
3. **Phira (`prpr`) Zero-Blanking Invariants**: Every non-empty track (normal AND
   extended) starts at exact `Beat(0, 0, 1)` with zero gaps through `end_beat`,
   `META.RPEVersion >= 140`, and Layer >= 1 never emits `alpha` or `speed`.
4. **Derived Physical Units (CLAUDE.md Redline 7)**: All stage bounds and time
   conversions derive strictly from `beatmorph.core.contracts` and
   `beatmorph.field.grid.seconds_to_tau` + `beat_from_tau`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    RPE_STAGE_HEIGHT,
    RPE_STAGE_WIDTH,
    Beat,
    BpmPoint,
    EventKeyframe,
    EventLayer,
    EventValue,
    ExtendedLayer,
    JudgeLine,
    LegalityReport,
    PhigrosChart,
)
from beatmorph.core.contracts.phigros import normalize_easing_type, track_value
from beatmorph.decoder import LegalityConfig, postprocess_chart
from beatmorph.field.grid import seconds_to_tau
from beatmorph.io.formats.rpejson.writer import beat_from_tau
from beatmorph_liner.route_b.compiler import (
    DEFAULT_RPE_VERSION,
    DEFAULT_WORK_SPEED,
    verify_father_dag_acyclic,
)
from beatmorph_liner.route_b.rag_library import (
    HumanMotifRagIndex,
    build_rag_clip_track_keyframes,
)
from beatmorph_liner.route_b.scene_ir import (
    DEFAULT_EXTENDED_PALETTE,
    EXTENDED_MAX_ALPHA,
    EXTENDED_MAX_SINGLE_PULSE_S,
    PERIPHERAL_INNER_X_PX,
    PERIPHERAL_OUTER_X_PX,
    PERIPHERAL_SKY_Y_MAX_PX,
    PERIPHERAL_SKY_Y_MIN_PX,
    PRPR_DEFAULT_LINE_LENGTH_FACTOR,
    PRPR_LINE_BASE_HALF_LENGTH_PX,
)
from beatmorph_liner.route_b.schema import NUM_WORK_LINES

# ── RPE Easing Constants (A-grade: beatmorph.core.contracts.phigros.EASING_FUNCS) ──
EASE_LINEAR: Final[int] = 1
EASE_OUT_SINE: Final[int] = 2
EASE_IN_SINE: Final[int] = 3
EASE_OUT_QUAD: Final[int] = 4
EASE_IN_QUAD: Final[int] = 5
EASE_IN_OUT_SINE: Final[int] = 6
EASE_IN_OUT_QUAD: Final[int] = 7
EASE_OUT_CUBIC: Final[int] = 8
EASE_IN_CUBIC: Final[int] = 9
EASE_OUT_QUART: Final[int] = 10
EASE_IN_QUART: Final[int] = 11
EASE_IN_OUT_CUBIC: Final[int] = 12
EASE_OUT_EXPO: Final[int] = 16
EASE_IN_EXPO: Final[int] = 17
EASE_OUT_CIRC: Final[int] = 18
EASE_IN_CIRC: Final[int] = 19
EASE_OUT_BACK: Final[int] = 20
EASE_IN_BACK: Final[int] = 21
EASE_IN_OUT_CIRC: Final[int] = 22

_ZERO_BEAT: Final[Beat] = Beat(i=0, n=0, d=1)
_WHITE_RGB: Final[tuple[int, int, int]] = (255, 255, 255)
_MIN_SEG_S: Final[float] = 1e-4

LineChannel = Literal["classic", "pivot", "extended"]
ScalarOrPair = float | int | tuple[float | int, float | int]


def scale_x_for_px(half_len_px: float) -> float:
    """Convert desired line half-length in RPE stage units to RPE `scaleX`.

    Derived strictly from `PRPR_LINE_BASE_HALF_LENGTH_PX = 6.0 * RPE_STAGE_HALF_WIDTH`.
    """
    return max(1e-4, float(half_len_px) / float(PRPR_LINE_BASE_HALF_LENGTH_PX))


def _beat_at(t_s: float, bpm_points: Sequence[BpmPoint]) -> Beat:
    """Exact seconds -> RPE Beat triple via `seconds_to_tau` + `beat_from_tau`."""
    clamped = max(0.0, float(t_s))
    if clamped <= 1e-9:
        return _ZERO_BEAT
    tau = max(0.0, float(seconds_to_tau(clamped, bpm_points)))
    return beat_from_tau(tau)


def _const_track(value: EventValue, end_beat: Beat) -> list[EventKeyframe]:
    resolved_end = end_beat if end_beat.to_beats() > 0.0 else Beat(i=1, n=0, d=1)
    return [
        EventKeyframe(
            start_time=_ZERO_BEAT,
            end_time=resolved_end,
            start=value,
            end=value,
            easing_type=EASE_LINEAR,
        )
    ]


def _ensure_full_timeline_coverage(
    kfs: Sequence[EventKeyframe],
    *,
    start_val: EventValue,
    end_beat: Beat,
) -> list[EventKeyframe]:
    """Guarantee continuous `[0, 0, 1] -> end_beat` coverage with zero gaps or reversals."""
    resolved_end = end_beat if end_beat.to_beats() > 0.0 else Beat(i=1, n=0, d=1)
    if not kfs:
        return _const_track(start_val, resolved_end)

    ordered = sorted(kfs, key=lambda kf: (kf.start_time.to_beats(), kf.end_time.to_beats()))
    out: list[EventKeyframe] = []
    if ordered[0].start_time.to_beats() > 0.0:
        out.append(
            EventKeyframe(
                start_time=_ZERO_BEAT,
                end_time=ordered[0].start_time,
                start=start_val,
                end=start_val,
                easing_type=EASE_LINEAR,
            )
        )

    for kf in ordered:
        cur = kf
        if out:
            prev = out[-1]
            pb = prev.end_time.to_beats()
            cb = cur.start_time.to_beats()
            if cb > pb:
                out.append(
                    EventKeyframe(
                        start_time=prev.end_time,
                        end_time=cur.start_time,
                        start=prev.end,
                        end=prev.end,
                        easing_type=EASE_LINEAR,
                    )
                )
            elif cb < pb:
                cur = cur.model_copy(update={"start_time": prev.end_time})
        if cur.end_time.to_beats() > cur.start_time.to_beats():
            out.append(cur)

    if not out:
        return _const_track(start_val, resolved_end)
    last = out[-1]
    if last.end_time.to_beats() < resolved_end.to_beats():
        out.append(
            EventKeyframe(
                start_time=last.end_time,
                end_time=resolved_end,
                start=last.end,
                end=last.end,
                easing_type=EASE_LINEAR,
            )
        )
    return out


def _validate_rgb(rgb: Sequence[int]) -> tuple[int, int, int]:
    if len(rgb) != 3:
        raise ValueError(f"RGB color must be a 3-tuple of ints in 0..255, got {rgb!r}")
    vals = tuple(int(c) for c in rgb)
    if any(not 0 <= c <= 255 for c in vals):
        raise ValueError(f"RGB channels must be within 0..255, got {vals!r}")
    return (vals[0], vals[1], vals[2])


def _unpack_pair(val: ScalarOrPair) -> tuple[float, float]:
    if isinstance(val, tuple):
        return float(val[0]), float(val[1])
    v = float(val)
    return v, v


def _first_numeric(kfs: Sequence[EventKeyframe], default: float = 0.0) -> float:
    if kfs and isinstance(kfs[0].start, int | float):
        return float(kfs[0].start)
    return default


def _line_has_extended_tracks(line: JudgeLine) -> bool:
    ext = line.extended
    return any(
        bool(getattr(ext, name))
        for name in ("scale_x", "scale_y", "color", "text", "gif", "incline")
    )


def _normalize_existing_line(
    line: JudgeLine,
    *,
    new_line_id: int,
    new_father: int,
    end_beat: Beat,
) -> JudgeLine:
    """Re-index an existing `JudgeLine` and enforce `[0, 0, 1]` coverage + L1 safety."""
    norm_layers: list[EventLayer] = []
    for idx, layer in enumerate(line.event_layers):
        is_l0 = idx == 0 and layer.layer_index == 0
        mx = (
            _ensure_full_timeline_coverage(
                layer.move_x, start_val=_first_numeric(layer.move_x, 0.0), end_beat=end_beat
            )
            if layer.move_x
            else ([] if not is_l0 else _const_track(0.0, end_beat))
        )
        my = (
            _ensure_full_timeline_coverage(
                layer.move_y, start_val=_first_numeric(layer.move_y, 0.0), end_beat=end_beat
            )
            if layer.move_y
            else ([] if not is_l0 else _const_track(0.0, end_beat))
        )
        rot = (
            _ensure_full_timeline_coverage(
                layer.rotate, start_val=_first_numeric(layer.rotate, 0.0), end_beat=end_beat
            )
            if layer.rotate
            else ([] if not is_l0 else _const_track(0.0, end_beat))
        )
        if is_l0:
            alpha = (
                _ensure_full_timeline_coverage(
                    layer.alpha, start_val=_first_numeric(layer.alpha, 0.0), end_beat=end_beat
                )
                if layer.alpha
                else _const_track(0.0, end_beat)
            )
            speed = (
                _ensure_full_timeline_coverage(
                    layer.speed,
                    start_val=_first_numeric(layer.speed, DEFAULT_WORK_SPEED),
                    end_beat=end_beat,
                )
                if layer.speed
                else _const_track(DEFAULT_WORK_SPEED, end_beat)
            )
        else:
            alpha = []
            speed = []
        norm_layers.append(
            EventLayer(
                layer_index=idx,
                move_x=mx,
                move_y=my,
                rotate=rot,
                alpha=alpha,
                speed=speed,
            )
        )

    ext = line.extended
    norm_ext = ExtendedLayer(
        scale_x=(
            _ensure_full_timeline_coverage(ext.scale_x, start_val=1.0, end_beat=end_beat)
            if ext.scale_x
            else []
        ),
        scale_y=(
            _ensure_full_timeline_coverage(ext.scale_y, start_val=1.0, end_beat=end_beat)
            if ext.scale_y
            else []
        ),
        color=(
            _ensure_full_timeline_coverage(ext.color, start_val=_WHITE_RGB, end_beat=end_beat)
            if ext.color
            else []
        ),
        text=(
            _ensure_full_timeline_coverage(ext.text, start_val="", end_beat=end_beat)
            if ext.text
            else []
        ),
        gif=(
            _ensure_full_timeline_coverage(ext.gif, start_val=0.0, end_beat=end_beat)
            if ext.gif
            else []
        ),
        incline=(
            _ensure_full_timeline_coverage(ext.incline, start_val=0.0, end_beat=end_beat)
            if ext.incline
            else []
        ),
    )
    return line.model_copy(
        update={
            "line_id": new_line_id,
            "father": new_father,
            "event_layers": norm_layers,
            "extended": norm_ext,
        }
    )


def _mute_alpha_track_in_range(
    alpha_kfs: Sequence[EventKeyframe],
    *,
    start_s: float,
    end_s: float,
    fade_s: float,
    duration_s: float,
    bpm_points: Sequence[BpmPoint],
    end_beat: Beat,
) -> list[EventKeyframe]:
    """Surgically fade an alpha track to 0 inside `[start_s, end_s]` while keeping outside intact."""
    if not alpha_kfs or end_s <= start_s:
        return list(alpha_kfs)

    t_in0 = max(0.0, start_s - max(0.0, fade_s))
    t_in1 = max(t_in0, start_s)
    t_out0 = max(t_in1, end_s)
    t_out1 = min(max(duration_s, t_out0), end_s + max(0.0, fade_s))

    b_in0 = _beat_at(t_in0, bpm_points)
    b_in1 = _beat_at(t_in1, bpm_points)
    b_out0 = _beat_at(t_out0, bpm_points)
    b_out1 = _beat_at(t_out1, bpm_points)

    in0_b, out1_b = b_in0.to_beats(), b_out1.to_beats()
    if out1_b <= in0_b:
        return list(alpha_kfs)

    orig = list(alpha_kfs)
    a_before = round(max(0.0, min(float(RPE_ALPHA_MAX), track_value(orig, in0_b, 0.0))), 2)
    a_after = round(max(0.0, min(float(RPE_ALPHA_MAX), track_value(orig, out1_b, 0.0))), 2)

    kept: list[EventKeyframe] = []
    for kf in orig:
        st = kf.start_time.to_beats()
        et = kf.end_time.to_beats()
        if et <= in0_b or st >= out1_b:
            kept.append(kf)
        else:
            if st < in0_b:
                kept.append(
                    EventKeyframe(
                        start_time=kf.start_time,
                        end_time=b_in0,
                        start=kf.start,
                        end=a_before,
                        easing_type=EASE_LINEAR,
                    )
                )
            if et > out1_b:
                kept.append(
                    EventKeyframe(
                        start_time=b_out1,
                        end_time=kf.end_time,
                        start=a_after,
                        end=kf.end,
                        easing_type=EASE_LINEAR,
                    )
                )

    if b_in1.to_beats() > b_in0.to_beats():
        kept.append(
            EventKeyframe(
                start_time=b_in0,
                end_time=b_in1,
                start=a_before,
                end=0.0,
                easing_type=EASE_OUT_QUAD,
            )
        )
    if b_out0.to_beats() > b_in1.to_beats():
        kept.append(
            EventKeyframe(
                start_time=b_in1,
                end_time=b_out0,
                start=0.0,
                end=0.0,
                easing_type=EASE_LINEAR,
            )
        )
    if b_out1.to_beats() > b_out0.to_beats():
        kept.append(
            EventKeyframe(
                start_time=b_out0,
                end_time=b_out1,
                start=0.0,
                end=a_after,
                easing_type=EASE_IN_QUAD,
            )
        )

    start_val = 0.0 if in0_b <= 0.0 else _first_numeric(orig, 0.0)
    return _ensure_full_timeline_coverage(kept, start_val=start_val, end_beat=end_beat)


@dataclass
class _MuteRange:
    start_s: float
    end_s: float
    fade_s: float = 0.08
    include_names: tuple[str, ...] | None = None
    exclude_names: tuple[str, ...] = ()


@dataclass
class _CameraOffsetSeg:
    t0: float
    t1: float
    dx: tuple[float, float]
    dy: tuple[float, float]
    drot: tuple[float, float]
    easing: int


@dataclass
class LineHandle:
    """Chainable keyframe builder for a single choreographed judge line.

    All times are in **physical seconds** and converted strictly via
    `beatmorph.field.grid.seconds_to_tau` + `beat_from_tau`.
    """

    name: str
    channel: LineChannel
    _bpm_points: tuple[BpmPoint, ...]
    _duration_s: float
    father: int | LineHandle = 0
    rotate_with_father: bool = True
    z_order: int = -2
    is_cover: int = 0
    enabled: bool = True

    _move_x: list[EventKeyframe] = field(default_factory=list, repr=False)
    _move_y: list[EventKeyframe] = field(default_factory=list, repr=False)
    _rotate: list[EventKeyframe] = field(default_factory=list, repr=False)
    _alpha: list[EventKeyframe] = field(default_factory=list, repr=False)
    _scale_x: list[EventKeyframe] = field(default_factory=list, repr=False)
    _scale_y: list[EventKeyframe] = field(default_factory=list, repr=False)
    _color: list[EventKeyframe] = field(default_factory=list, repr=False)

    def _require_extended(self, method_name: str) -> None:
        if self.channel != "extended":
            raise ValueError(
                f"Cannot call `{method_name}()` on {self.channel} line `{self.name}`. "
                "Classic/pivot lines use pure `line.png`; call `canvas.add_extended_line()` "
                "for scale_x / scale_y / color."
            )

    def _append_kf(
        self,
        bucket: list[EventKeyframe],
        t0: float,
        t1: float,
        v0: EventValue,
        v1: EventValue,
        easing: int,
    ) -> None:
        if not self.enabled:
            return
        start_s = max(0.0, float(t0))
        end_s = max(0.0, float(t1))
        if end_s <= start_s + _MIN_SEG_S:
            return
        b0 = _beat_at(start_s, self._bpm_points)
        b1 = _beat_at(end_s, self._bpm_points)
        if b1.to_beats() <= b0.to_beats():
            return
        bucket.append(
            EventKeyframe(
                start_time=b0,
                end_time=b1,
                start=v0,
                end=v1,
                easing_type=normalize_easing_type(easing),
            )
        )

    def move_x(
        self,
        t0: float,
        t1: float,
        v0: float,
        v1: float | None = None,
        *,
        easing: int = EASE_IN_OUT_SINE,
    ) -> LineHandle:
        """Add an X-translation keyframe segment in RPE stage units (`[-675, +675]`)."""
        end_val = float(v0) if v1 is None else float(v1)
        self._append_kf(self._move_x, t0, t1, round(float(v0), 3), round(end_val, 3), easing)
        return self

    def move_y(
        self,
        t0: float,
        t1: float,
        v0: float,
        v1: float | None = None,
        *,
        easing: int = EASE_IN_OUT_SINE,
    ) -> LineHandle:
        """Add a Y-translation keyframe segment in RPE stage units (`[-450, +450]`)."""
        end_val = float(v0) if v1 is None else float(v1)
        self._append_kf(self._move_y, t0, t1, round(float(v0), 3), round(end_val, 3), easing)
        return self

    def rotate(
        self,
        t0: float,
        t1: float,
        deg0: float,
        deg1: float | None = None,
        *,
        easing: int = EASE_OUT_CIRC,
    ) -> LineHandle:
        """Add a rotation keyframe segment in degrees (CW-positive in RPE)."""
        end_val = float(deg0) if deg1 is None else float(deg1)
        self._append_kf(self._rotate, t0, t1, round(float(deg0), 3), round(end_val, 3), easing)
        return self

    def alpha(
        self,
        t0: float,
        t1: float,
        a0: float,
        a1: float | None = None,
        *,
        easing: int = EASE_LINEAR,
    ) -> LineHandle:
        """Add an opacity keyframe segment (`0..255`). Forbidden for non-zero on PivotRig."""
        end_raw = float(a0) if a1 is None else float(a1)
        if self.channel == "pivot" and (abs(float(a0)) > 1e-6 or abs(end_raw) > 1e-6):
            raise ValueError(
                f"PivotRig `{self.name}` must remain invisible (alpha=0); "
                "use `canvas.add_classic_line()` for visible lines."
            )
        v0 = round(max(0.0, min(float(RPE_ALPHA_MAX), float(a0))), 2)
        v1 = round(max(0.0, min(float(RPE_ALPHA_MAX), end_raw)), 2)
        self._append_kf(self._alpha, t0, t1, v0, v1, easing)
        return self

    def pose(
        self,
        t0: float,
        t1: float,
        *,
        x: ScalarOrPair | None = None,
        y: ScalarOrPair | None = None,
        rot: ScalarOrPair | None = None,
        alpha: ScalarOrPair | None = None,
        easing: int = EASE_OUT_CIRC,
        alpha_easing: int = EASE_LINEAR,
    ) -> LineHandle:
        """Convenience multi-track keyframe segment (`scalar` = hold, `(v0, v1)` = ease)."""
        if x is not None:
            x0, x1 = _unpack_pair(x)
            self.move_x(t0, t1, x0, x1, easing=easing)
        if y is not None:
            y0, y1 = _unpack_pair(y)
            self.move_y(t0, t1, y0, y1, easing=easing)
        if rot is not None:
            r0, r1 = _unpack_pair(rot)
            self.rotate(t0, t1, r0, r1, easing=easing)
        if alpha is not None:
            a0, a1 = _unpack_pair(alpha)
            self.alpha(t0, t1, a0, a1, easing=alpha_easing)
        return self

    def fade_pulse(
        self,
        t_on: float,
        hold_s: float,
        fade_out_s: float,
        *,
        peak_alpha: float = 155.0,
        fade_in_s: float = 0.06,
        ease_in: int = EASE_OUT_CIRC,
        ease_out: int = EASE_IN_CUBIC,
    ) -> LineHandle:
        """Add a crisp `0 -> peak -> hold -> 0` visibility envelope."""
        if self.channel == "pivot":
            raise ValueError(f"PivotRig `{self.name}` must remain invisible; cannot fade_pulse().")
        t_start = max(0.0, float(t_on))
        t_peak = t_start + max(0.015, float(fade_in_s))
        t_hold_end = t_peak + max(0.0, float(hold_s))
        t_end = t_hold_end + max(0.02, float(fade_out_s))
        peak = round(max(0.0, min(float(RPE_ALPHA_MAX), float(peak_alpha))), 2)
        self.alpha(t_start, t_peak, 0.0, peak, easing=ease_in)
        if t_hold_end > t_peak + 1e-3:
            self.alpha(t_peak, t_hold_end, peak, peak, easing=EASE_LINEAR)
        self.alpha(t_hold_end, t_end, peak, 0.0, easing=ease_out)
        return self

    def scale_x(
        self,
        t0: float,
        t1: float,
        s0: float,
        s1: float | None = None,
        *,
        easing: int = EASE_IN_OUT_SINE,
    ) -> LineHandle:
        """Extended-only: scale line length (`scale_x_for_px(half_len_px)` helper available)."""
        self._require_extended("scale_x")
        end_val = float(s0) if s1 is None else float(s1)
        v0 = round(max(1e-4, float(s0)), 5)
        v1 = round(max(1e-4, end_val), 5)
        self._append_kf(self._scale_x, t0, t1, v0, v1, easing)
        return self

    def scale_y(
        self,
        t0: float,
        t1: float,
        s0: float,
        s1: float | None = None,
        *,
        easing: int = EASE_IN_OUT_SINE,
    ) -> LineHandle:
        """Extended-only: scale line thickness (`1.0` = default line.png stroke)."""
        self._require_extended("scale_y")
        end_val = float(s0) if s1 is None else float(s1)
        v0 = round(max(0.05, float(s0)), 4)
        v1 = round(max(0.05, end_val), 4)
        self._append_kf(self._scale_y, t0, t1, v0, v1, easing)
        return self

    def color(
        self,
        t0: float,
        t1: float,
        rgb0: Sequence[int],
        rgb1: Sequence[int] | None = None,
        *,
        easing: int = EASE_LINEAR,
    ) -> LineHandle:
        """Extended-only: animate line tint RGB (`0..255` 3-tuple)."""
        self._require_extended("color")
        c0 = _validate_rgb(rgb0)
        c1 = c0 if rgb1 is None else _validate_rgb(rgb1)
        self._append_kf(self._color, t0, t1, c0, c1, easing)
        return self

    def _compile(self, *, line_id: int, father_id: int, end_beat: Beat) -> JudgeLine:
        alpha_track = (
            _const_track(0.0, end_beat)
            if self.channel == "pivot"
            else _ensure_full_timeline_coverage(self._alpha, start_val=0.0, end_beat=end_beat)
        )
        layer0 = EventLayer(
            layer_index=0,
            move_x=_ensure_full_timeline_coverage(
                self._move_x, start_val=_first_numeric(self._move_x, 0.0), end_beat=end_beat
            ),
            move_y=_ensure_full_timeline_coverage(
                self._move_y, start_val=_first_numeric(self._move_y, 0.0), end_beat=end_beat
            ),
            rotate=_ensure_full_timeline_coverage(
                self._rotate, start_val=_first_numeric(self._rotate, 0.0), end_beat=end_beat
            ),
            alpha=alpha_track,
            speed=_const_track(DEFAULT_WORK_SPEED, end_beat),
        )
        if self.channel != "extended":
            return JudgeLine(
                line_id=line_id,
                name=self.name,
                father=father_id,
                rotate_with_father=self.rotate_with_father if father_id >= 0 else True,
                is_cover=0,
                z_order=int(self.z_order),
                event_layers=[layer0],
            )
        ext = ExtendedLayer(
            scale_x=_ensure_full_timeline_coverage(self._scale_x, start_val=1.0, end_beat=end_beat),
            scale_y=_ensure_full_timeline_coverage(self._scale_y, start_val=1.0, end_beat=end_beat),
            color=_ensure_full_timeline_coverage(
                self._color, start_val=_WHITE_RGB, end_beat=end_beat
            ),
        )
        return JudgeLine(
            line_id=line_id,
            name=self.name,
            father=father_id,
            rotate_with_father=self.rotate_with_father if father_id >= 0 else True,
            is_cover=0,
            z_order=int(self.z_order),
            event_layers=[layer0],
            extended=ext,
        )


def _infer_core_line_count(base_chart: PhigrosChart) -> int:
    """Identify core line prefix (`0..core_end-1`) holding CameraRig + playable working lines."""
    n_lines = len(base_chart.lines)
    if n_lines <= 1:
        return n_lines

    max_note_lid = max((int(n.line_id) for n in base_chart.notes), default=0)
    # Route B standard: Line 0 CameraRig + Lines 1..3 WorkLine_1..3
    named_work = [
        idx
        for idx, ln in enumerate(base_chart.lines)
        if idx == 0 or ln.name.startswith("WorkLine") or ln.name == "CameraRig"
    ]
    named_max = max(named_work) if named_work else 0
    core_end = max(max_note_lid + 1, min(n_lines, 1 + NUM_WORK_LINES) if named_max > 0 else 1)
    core_end = min(n_lines, max(core_end, named_max + 1))

    # Ensure every ancestor of a core line is also inside the core prefix.
    expanded = True
    while expanded:
        expanded = False
        for lid in range(core_end):
            f_id = int(base_chart.lines[lid].father)
            if f_id >= core_end:
                core_end = min(n_lines, f_id + 1)
                expanded = True
    return core_end


class StageCanvas:
    """Editable Phigros choreography canvas preserving frozen Stage-1 playable notes.

    Example:
        ```python
        canvas = StageCanvas(base_chart)
        canvas.mute_existing_decor_in_range(45.0, 65.0)
        pivot = canvas.add_pivot_rig("ChorusHub", father=0)
        pivot.rotate(45.0, 65.0, 0.0, 360.0, easing=EASE_IN_OUT_SINE)
        for k in range(4):
            spoke = canvas.add_classic_line(f"Spoke_{k + 1}", father=pivot)
            ang = k * math.pi / 2.0
            spoke.pose(
                45.0,
                65.0,
                x=260.0 * math.cos(ang),
                y=260.0 * math.sin(ang),
                rot=k * 90.0 + 90.0,
            )
            spoke.fade_pulse(45.0, hold_s=19.2, fade_out_s=0.6, peak_alpha=140.0)
        chart, report = canvas.build()
        ```
    """

    def __init__(
        self,
        base_chart: PhigrosChart,
        *,
        bpm_points: Sequence[BpmPoint] | None = None,
        duration_s: float | None = None,
        enable_extended: bool = True,
        keep_existing_decor: bool = True,
        core_line_count: int | None = None,
        rag_dir: Path | str | None = None,
    ) -> None:
        self.base_chart: PhigrosChart = base_chart
        self.bpm_points: tuple[BpmPoint, ...] = tuple(
            bpm_points if bpm_points is not None else base_chart.bpm_points
        )
        inferred_dur = max(float(base_chart.duration_s()), 1.0)
        self.duration_s: float = (
            max(float(duration_s), 0.5) if duration_s is not None else inferred_dur
        )
        self.enable_extended: bool = bool(enable_extended)
        self.core_line_count: int = (
            int(core_line_count)
            if core_line_count is not None
            else _infer_core_line_count(base_chart)
        )
        self.rag_dir: Path | str | None = rag_dir

        self._keep_existing_decor: bool = bool(keep_existing_decor)
        self._excluded_decor_names: set[str] = set()
        self._excluded_decor_ids: set[int] = set()
        self._mute_ranges: list[_MuteRange] = []
        self._camera_offsets: list[_CameraOffsetSeg] = []
        self._handles: list[LineHandle] = []
        self._rag_cache: HumanMotifRagIndex | None = None

    @property
    def bpm(self) -> float:
        """Primary (initial) BPM of the chart."""
        return float(self.bpm_points[0].bpm)

    def describe_lines(self) -> list[dict[str, Any]]:
        """Return compact metadata for all lines in `base_chart`."""
        note_counts = self.base_chart.notes_per_line()
        out: list[dict[str, Any]] = []
        for idx, ln in enumerate(self.base_chart.lines):
            role = "core" if idx < self.core_line_count else "decor"
            out.append(
                {
                    "line_id": idx,
                    "name": ln.name,
                    "role": role,
                    "father": int(ln.father),
                    "z_order": int(ln.z_order),
                    "n_notes": int(note_counts[idx]),
                    "is_extended": _line_has_extended_tracks(ln),
                }
            )
        return out

    def clear_existing_decor(self) -> StageCanvas:
        """Remove all non-core decor lines from `base_chart` (working lines & notes stay frozen)."""
        self._keep_existing_decor = False
        return self

    def keep_existing_decor(
        self,
        *,
        exclude_names: Sequence[str] = (),
        exclude_ids: Sequence[int] = (),
    ) -> StageCanvas:
        """Preserve existing decor lines from `base_chart`, optionally excluding specific ones."""
        self._keep_existing_decor = True
        self._excluded_decor_names.update(str(n) for n in exclude_names)
        self._excluded_decor_ids.update(int(i) for i in exclude_ids)
        return self

    def mute_existing_decor_in_range(
        self,
        start_s: float,
        end_s: float,
        *,
        fade_s: float = 0.08,
        include_names: Sequence[str] | None = None,
        exclude_names: Sequence[str] = (),
    ) -> StageCanvas:
        """Surgically fade existing decor lines to alpha=0 during `[start_s, end_s]`.

        Leaves all other timestamps of the song completely untouched so the editor can
        replace a single section (e.g. 0:45-1:05) with custom choreography cleanly.
        """
        if float(end_s) <= float(start_s):
            return self
        self._mute_ranges.append(
            _MuteRange(
                start_s=max(0.0, float(start_s)),
                end_s=min(self.duration_s, float(end_s)),
                fade_s=max(0.0, float(fade_s)),
                include_names=tuple(include_names) if include_names is not None else None,
                exclude_names=tuple(exclude_names),
            )
        )
        return self

    def add_camera_offset(
        self,
        t0: float,
        t1: float,
        *,
        dx: ScalarOrPair = 0.0,
        dy: ScalarOrPair = 0.0,
        drot: ScalarOrPair = 0.0,
        easing: int = EASE_IN_OUT_SINE,
    ) -> StageCanvas:
        """Add an additive Layer-1 camera rig motion offset on Line 0 (`alpha`/`speed` untouched)."""
        if float(t1) <= float(t0) + _MIN_SEG_S:
            return self
        self._camera_offsets.append(
            _CameraOffsetSeg(
                t0=max(0.0, float(t0)),
                t1=min(self.duration_s, float(t1)),
                dx=_unpack_pair(dx),
                dy=_unpack_pair(dy),
                drot=_unpack_pair(drot),
                easing=normalize_easing_type(easing),
            )
        )
        return self

    def _validate_father_arg(self, father: int | LineHandle, *, child_channel: LineChannel) -> None:
        if isinstance(father, LineHandle):
            if father not in self._handles:
                raise ValueError(
                    f"Father LineHandle `{father.name}` does not belong to this canvas."
                )
            if child_channel != "extended" and father.channel == "extended":
                raise ValueError(
                    f"Classic/pivot line cannot attach to extended father `{father.name}` "
                    "(would break lossless classic fallback when enable_extended=False)."
                )
        elif not isinstance(father, int) or isinstance(father, bool):
            raise TypeError(f"father must be int or LineHandle, got {type(father).__name__}")
        elif father < -1:
            raise ValueError(f"father index must be >= -1, got {father}")

    def add_classic_line(
        self,
        name: str,
        *,
        father: int | LineHandle = 0,
        rotate_with_father: bool = True,
        z_order: int = -2,
    ) -> LineHandle:
        """Add a pure classic `line.png` decorative line (zero `extended` tracks)."""
        self._validate_father_arg(father, child_channel="classic")
        handle = LineHandle(
            name=str(name),
            channel="classic",
            _bpm_points=self.bpm_points,
            _duration_s=self.duration_s,
            father=father,
            rotate_with_father=bool(rotate_with_father),
            z_order=int(z_order),
            is_cover=0,
            enabled=True,
        )
        self._handles.append(handle)
        return handle

    def add_pivot_rig(
        self,
        name: str,
        *,
        father: int | LineHandle = 0,
    ) -> LineHandle:
        """Add an invisible rotating parent (`alpha=0, is_cover=0`) for orbital ensembles."""
        self._validate_father_arg(father, child_channel="pivot")
        handle = LineHandle(
            name=str(name),
            channel="pivot",
            _bpm_points=self.bpm_points,
            _duration_s=self.duration_s,
            father=father,
            rotate_with_father=True,
            z_order=-4,
            is_cover=0,
            enabled=True,
        )
        self._handles.append(handle)
        return handle

    def add_extended_line(
        self,
        name: str,
        *,
        father: int | LineHandle = 0,
        rotate_with_father: bool = True,
        z_order: int = -5,
    ) -> LineHandle:
        """Add an optional extended line (`scaleX/scaleY/color`).

        Automatically skipped when `canvas.enable_extended == False`, returning a silent
        no-op handle so scripts never fail during lossless classic fallback compilation.
        """
        self._validate_father_arg(father, child_channel="extended")
        handle = LineHandle(
            name=str(name),
            channel="extended",
            _bpm_points=self.bpm_points,
            _duration_s=self.duration_s,
            father=father,
            rotate_with_father=bool(rotate_with_father),
            z_order=int(z_order),
            is_cover=0,
            enabled=self.enable_extended,
        )
        self._handles.append(handle)
        return handle

    def _resolve_rag_index(
        self, rag_index: HumanMotifRagIndex | Path | str | None
    ) -> HumanMotifRagIndex:
        if isinstance(rag_index, HumanMotifRagIndex):
            return rag_index
        if rag_index is not None:
            return HumanMotifRagIndex.load_or_builtin(rag_index)
        if self._rag_cache is None:
            self._rag_cache = HumanMotifRagIndex.load_or_builtin(self.rag_dir)
        return self._rag_cache

    def add_rag_clip(
        self,
        rag_index: HumanMotifRagIndex | Path | str | None,
        motif_id: str,
        *,
        start_s: float,
        duration_s: float,
        alpha_scale: float = 0.85,
        max_alpha: float = 175.0,
        mirror_x: bool = False,
        father: int | LineHandle = 0,
        z_order: int = -3,
        max_lines: int | None = None,
    ) -> list[LineHandle]:
        """Transplant a human-mined pure-classic RAG motif directly onto this canvas."""
        index = self._resolve_rag_index(rag_index)
        clip = index.get_clip(motif_id)
        if clip is None:
            raise KeyError(f"RAG motif `{motif_id}` not found in index ({len(index)} motifs).")
        segs = build_rag_clip_track_keyframes(
            clip,
            start_s=float(start_s),
            duration_s=float(duration_s),
            bpm_points=self.bpm_points,
            alpha_scale=float(alpha_scale),
            max_alpha=float(max_alpha),
            x_mirror=-1.0 if mirror_x else 1.0,
            max_lines=max_lines,
        )
        created: list[LineHandle] = []
        for idx, (xk, yk, rk, ak) in enumerate(segs):
            handle = self.add_classic_line(
                f"Rag_{motif_id[:20]}_{idx + 1}",
                father=father,
                z_order=z_order,
            )
            handle._move_x.extend(xk)
            handle._move_y.extend(yk)
            handle._rotate.extend(rk)
            handle._alpha.extend(ak)
            created.append(handle)
        return created

    def _apply_camera_offsets(self, line0: JudgeLine, end_beat: Beat) -> JudgeLine:
        if not self._camera_offsets:
            return line0
        mx: list[EventKeyframe] = []
        my: list[EventKeyframe] = []
        mr: list[EventKeyframe] = []
        for seg in sorted(self._camera_offsets, key=lambda s: s.t0):
            b0 = _beat_at(seg.t0, self.bpm_points)
            b1 = _beat_at(seg.t1, self.bpm_points)
            if b1.to_beats() <= b0.to_beats():
                continue
            if abs(seg.dx[0]) > 1e-6 or abs(seg.dx[1]) > 1e-6:
                mx.append(
                    EventKeyframe(
                        start_time=b0,
                        end_time=b1,
                        start=round(seg.dx[0], 3),
                        end=round(seg.dx[1], 3),
                        easing_type=seg.easing,
                    )
                )
            if abs(seg.dy[0]) > 1e-6 or abs(seg.dy[1]) > 1e-6:
                my.append(
                    EventKeyframe(
                        start_time=b0,
                        end_time=b1,
                        start=round(seg.dy[0], 3),
                        end=round(seg.dy[1], 3),
                        easing_type=seg.easing,
                    )
                )
            if abs(seg.drot[0]) > 1e-6 or abs(seg.drot[1]) > 1e-6:
                mr.append(
                    EventKeyframe(
                        start_time=b0,
                        end_time=b1,
                        start=round(seg.drot[0], 3),
                        end=round(seg.drot[1], 3),
                        easing_type=seg.easing,
                    )
                )
        if not (mx or my or mr):
            return line0

        layers = list(line0.event_layers)
        next_idx = len(layers)
        if next_idx >= 5:
            # Merge into the last existing additive layer if already at RPE_MAX_EVENT_LAYERS.
            target = layers[-1]
            layers[-1] = EventLayer(
                layer_index=target.layer_index,
                move_x=_ensure_full_timeline_coverage(
                    [*target.move_x, *mx], start_val=0.0, end_beat=end_beat
                )
                if (target.move_x or mx)
                else [],
                move_y=_ensure_full_timeline_coverage(
                    [*target.move_y, *my], start_val=0.0, end_beat=end_beat
                )
                if (target.move_y or my)
                else [],
                rotate=_ensure_full_timeline_coverage(
                    [*target.rotate, *mr], start_val=0.0, end_beat=end_beat
                )
                if (target.rotate or mr)
                else [],
                alpha=[],
                speed=[],
            )
        else:
            layers.append(
                EventLayer(
                    layer_index=next_idx,
                    move_x=_ensure_full_timeline_coverage(mx, start_val=0.0, end_beat=end_beat)
                    if mx
                    else [],
                    move_y=_ensure_full_timeline_coverage(my, start_val=0.0, end_beat=end_beat)
                    if my
                    else [],
                    rotate=_ensure_full_timeline_coverage(mr, start_val=0.0, end_beat=end_beat)
                    if mr
                    else [],
                    alpha=[],
                    speed=[],
                )
            )
        return line0.model_copy(update={"event_layers": layers})

    def _collect_kept_decor_candidates(
        self,
    ) -> tuple[list[tuple[int, JudgeLine]], list[tuple[int, JudgeLine]]]:
        if not self._keep_existing_decor:
            return [], []
        classic_cands: list[tuple[int, JudgeLine]] = []
        ext_cands: list[tuple[int, JudgeLine]] = []
        for old_id in range(self.core_line_count, len(self.base_chart.lines)):
            ln = self.base_chart.lines[old_id]
            if old_id in self._excluded_decor_ids or ln.name in self._excluded_decor_names:
                continue
            if _line_has_extended_tracks(ln):
                if self.enable_extended:
                    ext_cands.append((old_id, ln))
            else:
                classic_cands.append((old_id, ln))
        return classic_cands, ext_cands

    def _materialize_kept_decor(
        self,
        candidates: Sequence[tuple[int, JudgeLine]],
        old_to_new: dict[int, int],
        end_beat: Beat,
    ) -> list[JudgeLine]:
        out: list[JudgeLine] = []
        for old_id, ln in candidates:
            new_id = old_to_new[old_id]
            old_f = int(ln.father)
            if old_f == -1:
                new_f = -1
            elif old_f in old_to_new:
                new_f = old_to_new[old_f]
            else:
                new_f = 0 if self.core_line_count > 0 else -1

            norm_line = _normalize_existing_line(
                ln, new_line_id=new_id, new_father=new_f, end_beat=end_beat
            )
            if self._mute_ranges:
                alpha_kfs = list(norm_line.event_layers[0].alpha)
                for mr in self._mute_ranges:
                    if mr.include_names is not None and norm_line.name not in mr.include_names:
                        continue
                    if norm_line.name in mr.exclude_names:
                        continue
                    alpha_kfs = _mute_alpha_track_in_range(
                        alpha_kfs,
                        start_s=mr.start_s,
                        end_s=mr.end_s,
                        fade_s=mr.fade_s,
                        duration_s=self.duration_s,
                        bpm_points=self.bpm_points,
                        end_beat=end_beat,
                    )
                layers = list(norm_line.event_layers)
                layers[0] = layers[0].model_copy(update={"alpha": alpha_kfs})
                norm_line = norm_line.model_copy(update={"event_layers": layers})
            out.append(norm_line)
        return out

    def build(
        self,
        *,
        legality_config: LegalityConfig | None = None,
    ) -> tuple[PhigrosChart, LegalityReport]:
        """Compile all core, kept-decor, classic, pivot, and extended lines into a legal chart."""
        end_beat = _beat_at(self.duration_s, self.bpm_points)

        # 1. Core lines (Line 0 CameraRig + playable working lines) preserved with exact IDs.
        core_lines: list[JudgeLine] = [
            _normalize_existing_line(
                self.base_chart.lines[lid],
                new_line_id=lid,
                new_father=int(self.base_chart.lines[lid].father),
                end_beat=end_beat,
            )
            for lid in range(self.core_line_count)
        ]
        if core_lines:
            core_lines[0] = self._apply_camera_offsets(core_lines[0], end_beat)

        # 2. Partition kept decor + authored handles strictly as:
        #    [core | kept_classic | authored_classic | kept_extended | authored_extended]
        #    so `enable_extended=False` drops only the tail and keeps all classic IDs bit-identical.
        kept_classic_cands, kept_ext_cands = self._collect_kept_decor_candidates()
        classic_handles = [h for h in self._handles if h.enabled and h.channel != "extended"]
        ext_handles = (
            [h for h in self._handles if h.enabled and h.channel == "extended"]
            if self.enable_extended
            else []
        )

        old_to_new: dict[int, int] = {i: i for i in range(self.core_line_count)}
        cursor = len(core_lines)
        for old_id, _ln in kept_classic_cands:
            old_to_new[old_id] = cursor
            cursor += 1

        handle_ids: dict[int, int] = {}
        for h in classic_handles:
            handle_ids[id(h)] = cursor
            cursor += 1

        for old_id, _ln in kept_ext_cands:
            old_to_new[old_id] = cursor
            cursor += 1

        for h in ext_handles:
            handle_ids[id(h)] = cursor
            cursor += 1

        total_lines = cursor

        def _compile_handle(h: LineHandle) -> JudgeLine:
            lid = handle_ids[id(h)]
            if isinstance(h.father, LineHandle):
                if id(h.father) not in handle_ids:
                    raise ValueError(
                        f"Line `{h.name}` references inactive/disabled father `{h.father.name}`."
                    )
                fid = handle_ids[id(h.father)]
            else:
                raw_f = int(h.father)
                if raw_f == -1:
                    fid = -1
                elif raw_f in old_to_new:
                    fid = old_to_new[raw_f]
                elif 0 <= raw_f < total_lines:
                    fid = raw_f
                else:
                    raise ValueError(
                        f"Line `{h.name}` has out-of-range father={raw_f} "
                        f"(total lines={total_lines})."
                    )
            return h._compile(line_id=lid, father_id=fid, end_beat=end_beat)

        all_lines: list[JudgeLine] = [
            *core_lines,
            *self._materialize_kept_decor(kept_classic_cands, old_to_new, end_beat),
            *(_compile_handle(h) for h in classic_handles),
            *self._materialize_kept_decor(kept_ext_cands, old_to_new, end_beat),
            *(_compile_handle(h) for h in ext_handles),
        ]

        if not verify_father_dag_acyclic(all_lines):
            raise ValueError("Compiled judge line father graph contains a cycle or invalid index.")

        resolved_meta = self.base_chart.meta.model_copy(
            update={
                "rpe_version": max(int(self.base_chart.meta.rpe_version), DEFAULT_RPE_VERSION),
                "chart_time_s": max(float(self.base_chart.meta.chart_time_s), self.duration_s),
            }
        )
        combined = self.base_chart.model_copy(
            update={
                "lines": all_lines,
                "bpm_points": list(self.bpm_points),
                "meta": resolved_meta,
            }
        )
        post = postprocess_chart(combined, config=legality_config)
        return post.chart, post.report


def polar_offset(radius_px: float, angle_deg: float) -> tuple[float, float]:
    """Convenience helper: polar `(r, deg)` -> RPE `(x, y)` in CW-positive stage coordinates."""
    rad = math.radians(float(angle_deg))
    return round(float(radius_px) * math.cos(rad), 2), round(-float(radius_px) * math.sin(rad), 2)


__all__ = [
    "DEFAULT_EXTENDED_PALETTE",
    "DEFAULT_RPE_VERSION",
    "DEFAULT_WORK_SPEED",
    "EASE_IN_BACK",
    "EASE_IN_CIRC",
    "EASE_IN_CUBIC",
    "EASE_IN_EXPO",
    "EASE_IN_OUT_CIRC",
    "EASE_IN_OUT_CUBIC",
    "EASE_IN_OUT_QUAD",
    "EASE_IN_OUT_SINE",
    "EASE_IN_QUAD",
    "EASE_IN_QUART",
    "EASE_IN_SINE",
    "EASE_LINEAR",
    "EASE_OUT_BACK",
    "EASE_OUT_CIRC",
    "EASE_OUT_CUBIC",
    "EASE_OUT_EXPO",
    "EASE_OUT_QUAD",
    "EASE_OUT_QUART",
    "EASE_OUT_SINE",
    "EXTENDED_MAX_ALPHA",
    "EXTENDED_MAX_SINGLE_PULSE_S",
    "PERIPHERAL_INNER_X_PX",
    "PERIPHERAL_OUTER_X_PX",
    "PERIPHERAL_SKY_Y_MAX_PX",
    "PERIPHERAL_SKY_Y_MIN_PX",
    "PRPR_DEFAULT_LINE_LENGTH_FACTOR",
    "PRPR_LINE_BASE_HALF_LENGTH_PX",
    "RPE_ALPHA_MAX",
    "RPE_STAGE_HALF_HEIGHT",
    "RPE_STAGE_HALF_WIDTH",
    "RPE_STAGE_HEIGHT",
    "RPE_STAGE_WIDTH",
    "LineChannel",
    "LineHandle",
    "StageCanvas",
    "polar_offset",
    "scale_x_for_px",
]
