"""紧凑 DSL 文本双向序列化器（Step 2/3 小型编排 LLM SFT 语料接口）。"""

from __future__ import annotations

import json
import shlex
from typing import Any

from beatmorph_liner.dsl import (
    ChoreographyProgram,
    CyclicGroupMacro,
    GroupMacro,
    LatticeGridMacro,
    MusicSection,
    PhaseWaveMacro,
    ScalarSegment,
    SectionKind,
    WorkingLineSpec,
)

_TRACK_NAMES: tuple[str, ...] = ("x_norm", "y_norm", "rotate_deg", "opacity", "speed")


def _fmt_float(val: float) -> str:
    return repr(float(val))


def _fmt_bool(val: bool) -> str:
    return "true" if val else "false"


def _parse_bool(raw: str) -> bool:
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ValueError(f"非法布尔词元：{raw!r}")


def _parse_kv(tokens: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in tokens:
        if "=" not in tok:
            raise ValueError(f"期望 key=value 词元，得到 {tok!r}")
        key, val = tok.split("=", 1)
        out[key] = val
    return out


def program_to_text(program: ChoreographyProgram) -> str:
    """将 ChoreographyProgram 无损序列化为紧凑行式 DSL 文本。"""
    lines: list[str] = [f"PROGRAM total_beats={_fmt_float(program.total_beats)}"]
    for sec in program.sections:
        lines.append(
            f"SECTION start={_fmt_float(sec.start_beat)} end={_fmt_float(sec.end_beat)} "
            f"kind={sec.kind.value} energy={_fmt_float(sec.energy)}",
        )
    for work in program.working_lines:
        lines.append(
            f"WORK slot={work.slot_id} name={json.dumps(work.name, ensure_ascii=False)} "
            f"is_cover={work.is_cover}",
        )
        for track in _TRACK_NAMES:
            segs: tuple[ScalarSegment, ...] = getattr(work, track)
            if not segs:
                continue
            lines.append(f"TRACK {track}")
            for seg in segs:
                lines.append(
                    f"SEG start={_fmt_float(seg.start_beat)} end={_fmt_float(seg.end_beat)} "
                    f"v0={_fmt_float(seg.start_val)} v1={_fmt_float(seg.end_val)} "
                    f"ease={seg.easing_type}",
                )
    for macro in program.group_macros:
        lines.append(_macro_to_line(macro))
    return "\n".join(lines) + "\n"


def _macro_to_line(macro: GroupMacro) -> str:
    if isinstance(macro, CyclicGroupMacro):
        return (
            f"MACRO cyclic name={json.dumps(macro.name, ensure_ascii=False)} "
            f"order_m={macro.order_m} mirror_chirality={_fmt_bool(macro.mirror_chirality)} "
            f"start_beat={_fmt_float(macro.start_beat)} end_beat={_fmt_float(macro.end_beat)} "
            f"center_x_norm={_fmt_float(macro.center_x_norm)} "
            f"center_y_norm={_fmt_float(macro.center_y_norm)} "
            f"radius_norm_start={_fmt_float(macro.radius_norm_start)} "
            f"radius_norm_end={_fmt_float(macro.radius_norm_end)} "
            f"base_angle_deg={_fmt_float(macro.base_angle_deg)} "
            f"spin_deg_per_beat={_fmt_float(macro.spin_deg_per_beat)} "
            f"tangent_offset_deg={_fmt_float(macro.tangent_offset_deg)} "
            f"opacity_peak={_fmt_float(macro.opacity_peak)} "
            f"pulse_period_beats={_fmt_float(macro.pulse_period_beats)} "
            f"step_beats={_fmt_float(macro.step_beats)} easing_type={macro.easing_type}"
        )
    if isinstance(macro, LatticeGridMacro):
        return (
            f"MACRO lattice name={json.dumps(macro.name, ensure_ascii=False)} "
            f"n_per_family={macro.n_per_family} "
            f"paired_mirror_angle={_fmt_bool(macro.paired_mirror_angle)} "
            f"start_beat={_fmt_float(macro.start_beat)} end_beat={_fmt_float(macro.end_beat)} "
            f"angle_deg={_fmt_float(macro.angle_deg)} spacing_norm={_fmt_float(macro.spacing_norm)} "
            f"drift_norm_per_beat={_fmt_float(macro.drift_norm_per_beat)} "
            f"opacity_peak={_fmt_float(macro.opacity_peak)} "
            f"pulse_period_beats={_fmt_float(macro.pulse_period_beats)} "
            f"step_beats={_fmt_float(macro.step_beats)}"
        )
    return (
        f"MACRO wave name={json.dumps(macro.name, ensure_ascii=False)} "
        f"n_lines={macro.n_lines} start_beat={_fmt_float(macro.start_beat)} "
        f"end_beat={_fmt_float(macro.end_beat)} x_span_norm={_fmt_float(macro.x_span_norm)} "
        f"base_y_norm={_fmt_float(macro.base_y_norm)} amp_y_norm={_fmt_float(macro.amp_y_norm)} "
        f"tilt_amp_deg={_fmt_float(macro.tilt_amp_deg)} period_beats={_fmt_float(macro.period_beats)} "
        f"phase_step_rad={_fmt_float(macro.phase_step_rad)} "
        f"opacity_peak={_fmt_float(macro.opacity_peak)} step_beats={_fmt_float(macro.step_beats)}"
    )


def _parse_macro(parts: list[str]) -> GroupMacro:
    kind = parts[1]
    kv = _parse_kv(parts[2:])
    if kind == "cyclic":
        return CyclicGroupMacro(
            name=kv["name"],
            order_m=int(kv["order_m"]),
            mirror_chirality=_parse_bool(kv["mirror_chirality"]),
            start_beat=float(kv["start_beat"]),
            end_beat=float(kv["end_beat"]),
            center_x_norm=float(kv["center_x_norm"]),
            center_y_norm=float(kv["center_y_norm"]),
            radius_norm_start=float(kv["radius_norm_start"]),
            radius_norm_end=float(kv["radius_norm_end"]),
            base_angle_deg=float(kv["base_angle_deg"]),
            spin_deg_per_beat=float(kv["spin_deg_per_beat"]),
            tangent_offset_deg=float(kv["tangent_offset_deg"]),
            opacity_peak=float(kv["opacity_peak"]),
            pulse_period_beats=float(kv["pulse_period_beats"]),
            step_beats=float(kv["step_beats"]),
            easing_type=int(kv["easing_type"]),
        )
    if kind == "lattice":
        return LatticeGridMacro(
            name=kv["name"],
            n_per_family=int(kv["n_per_family"]),
            paired_mirror_angle=_parse_bool(kv["paired_mirror_angle"]),
            start_beat=float(kv["start_beat"]),
            end_beat=float(kv["end_beat"]),
            angle_deg=float(kv["angle_deg"]),
            spacing_norm=float(kv["spacing_norm"]),
            drift_norm_per_beat=float(kv["drift_norm_per_beat"]),
            opacity_peak=float(kv["opacity_peak"]),
            pulse_period_beats=float(kv["pulse_period_beats"]),
            step_beats=float(kv["step_beats"]),
        )
    if kind == "wave":
        return PhaseWaveMacro(
            name=kv["name"],
            n_lines=int(kv["n_lines"]),
            start_beat=float(kv["start_beat"]),
            end_beat=float(kv["end_beat"]),
            x_span_norm=float(kv["x_span_norm"]),
            base_y_norm=float(kv["base_y_norm"]),
            amp_y_norm=float(kv["amp_y_norm"]),
            tilt_amp_deg=float(kv["tilt_amp_deg"]),
            period_beats=float(kv["period_beats"]),
            phase_step_rad=float(kv["phase_step_rad"]),
            opacity_peak=float(kv["opacity_peak"]),
            step_beats=float(kv["step_beats"]),
        )
    raise ValueError(f"未知 MACRO 类型：{kind!r}")


def text_to_program(text: str) -> ChoreographyProgram:
    """将紧凑 DSL 文本解析还原为 ChoreographyProgram。"""
    total_beats: float | None = None
    sections: list[MusicSection] = []
    work_builders: list[dict[str, Any]] = []
    cur_work: dict[str, Any] | None = None
    cur_track: str | None = None
    macros: list[GroupMacro] = []

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = shlex.split(stripped)
        tag = parts[0]
        if tag == "PROGRAM":
            kv = _parse_kv(parts[1:])
            total_beats = float(kv["total_beats"])
        elif tag == "SECTION":
            kv = _parse_kv(parts[1:])
            sections.append(
                MusicSection(
                    start_beat=float(kv["start"]),
                    end_beat=float(kv["end"]),
                    kind=SectionKind(kv["kind"]),
                    energy=float(kv["energy"]),
                ),
            )
        elif tag == "WORK":
            kv = _parse_kv(parts[1:])
            cur_work = {
                "slot_id": int(kv["slot"]),
                "name": kv["name"],
                "is_cover": int(kv["is_cover"]),
                **{name: [] for name in _TRACK_NAMES},
            }
            work_builders.append(cur_work)
            cur_track = None
        elif tag == "TRACK":
            if cur_work is None or parts[1] not in _TRACK_NAMES:
                raise ValueError(f"TRACK 出现在 WORK 之前或轨道名非法：{stripped!r}")
            cur_track = parts[1]
        elif tag == "SEG":
            if cur_work is None or cur_track is None:
                raise ValueError(f"SEG 缺少所属 TRACK：{stripped!r}")
            kv = _parse_kv(parts[1:])
            cur_work[cur_track].append(
                ScalarSegment(
                    start_beat=float(kv["start"]),
                    end_beat=float(kv["end"]),
                    start_val=float(kv["v0"]),
                    end_val=float(kv["v1"]),
                    easing_type=int(kv["ease"]),
                ),
            )
        elif tag == "MACRO":
            macros.append(_parse_macro(parts))
        else:
            raise ValueError(f"未知 DSL 指令：{tag!r}")

    if total_beats is None:
        raise ValueError("DSL 文本缺少 PROGRAM 头")

    working_lines = tuple(
        WorkingLineSpec(
            slot_id=item["slot_id"],
            name=item["name"],
            is_cover=item["is_cover"],
            x_norm=tuple(item["x_norm"]),
            y_norm=tuple(item["y_norm"]),
            rotate_deg=tuple(item["rotate_deg"]),
            opacity=tuple(item["opacity"]),
            speed=tuple(item["speed"]),
        )
        for item in work_builders
    )
    return ChoreographyProgram(
        total_beats=total_beats,
        sections=tuple(sections),
        working_lines=working_lines,
        group_macros=tuple(macros),
    )


def estimate_dsl_tokens(text: str) -> int:
    """估算紧凑 DSL 文本词元数量（按空格与等号切分）。"""
    count = 0
    for line in text.splitlines():
        for tok in line.strip().split():
            count += tok.count("=") + 1
    return count


__all__ = [
    "estimate_dsl_tokens",
    "program_to_text",
    "text_to_program",
]
