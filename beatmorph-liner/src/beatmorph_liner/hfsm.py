"""Layer 1A & Layer 2 音频曲式分割与分层有限状态机（HFSM）基线编排器。

v0.3 升级：
1. 工作线基础流速对齐 RPE 默认量纲 ``DEFAULT_RPE_FLOW_SPEED = 10.0``（匹配 RFC-0042 训练分布）；
2. 副线进场在上一乐句末提前 2 拍完成预淡入，消除段首音符踩在半透明边界的过滤损失；
3. 融合 75Hz MERT 帧能量与乐句余弦表征新颖度切分曲式段落。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import MERT_FRAME_RATE_HZ, BpmPoint
from beatmorph.core.logging import get_logger
from beatmorph.field.grid import tau_to_seconds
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

logger = get_logger("liner.hfsm")

#: RPE 编辑器默认标准流速基准（1.0 速度单位 ≈ 120.23 RPE-y/s；真实人类谱面工作线中位基准为 10.0）
DEFAULT_RPE_FLOW_SPEED: float = 10.0

_EASING_IN_OUT_CUBIC: int = 12
_EASING_OUT_EXPO: int = 16
_EASING_LINEAR: int = 1
_DEFAULT_PHRASE_BEATS: float = 16.0
_DROP_TOP_FRACTION: float = 0.35

_SLOT0_STATIC_POSES: dict[SectionKind, tuple[float, float, float, float, float]] = {
    SectionKind.INTRO: (0.0, -0.58, 0.0, 1.0, 0.98 * DEFAULT_RPE_FLOW_SPEED),
    SectionKind.PRE_CHORUS: (0.0, -0.50, 0.0, 1.0, 1.10 * DEFAULT_RPE_FLOW_SPEED),
    SectionKind.OUTRO: (0.0, -0.60, 0.0, 1.0, 0.95 * DEFAULT_RPE_FLOW_SPEED),
}


def _build_phrase_intervals(total_beats: float, phrase_beats: float) -> list[tuple[float, float]]:
    """把 [0, total_beats] 划分为对齐乐句的连续区间列表。"""
    if total_beats <= phrase_beats:
        return [(0.0, float(total_beats))]
    intervals: list[tuple[float, float]] = []
    cur = 0.0
    while cur < total_beats - 1e-6:
        nxt = min(total_beats, cur + phrase_beats)
        if total_beats - nxt < 0.5 * phrase_beats and total_beats > nxt:
            nxt = float(total_beats)
        intervals.append((cur, nxt))
        cur = nxt
    return intervals


def _cosine_novelties(mean_vecs: list[NDArray[np.float64]], n: int) -> list[float]:
    novelties = [0.0] * n
    if len(mean_vecs) != n:
        return novelties
    for idx in range(1, n):
        prev_v = mean_vecs[idx - 1]
        cur_v = mean_vecs[idx]
        denom = float(np.linalg.norm(prev_v) * np.linalg.norm(cur_v))
        if denom > 1e-8:
            novelties[idx] = max(0.0, 1.0 - float(np.dot(prev_v, cur_v)) / denom)
    max_nov = max(novelties)
    return [val / max_nov for val in novelties] if max_nov > 1e-8 else novelties


def _phrase_energies(
    intervals: Sequence[tuple[float, float]],
    bpm_points: Sequence[BpmPoint],
    mert_features: NDArray[np.floating[Any]] | None,
) -> list[float]:
    """提取各乐句归一化能量（无音频特征时退回经典曲式能量轮廓）。"""
    n = len(intervals)
    if mert_features is None or mert_features.size == 0:
        out: list[float] = []
        for idx in range(n):
            frac = idx / max(1, n - 1)
            if idx == 0 and n >= 3:
                out.append(0.28)
            elif idx == n - 1 and n >= 3:
                out.append(0.32)
            elif 0.35 <= frac <= 0.75:
                out.append(0.92 if idx % 2 == 1 else 0.78)
            else:
                out.append(0.55)
        return out

    arr = np.asarray(mert_features, dtype=np.float64)
    frame_energy = np.abs(arr) if arr.ndim == 1 else np.linalg.norm(arr, axis=-1)
    n_frames = int(frame_energy.shape[0])
    if n_frames == 0:
        return [0.5] * n

    raw: list[float] = []
    mean_vecs: list[NDArray[np.float64]] = []
    for sb, eb in intervals:
        s0 = float(tau_to_seconds(sb, bpm_points))
        s1 = float(tau_to_seconds(eb, bpm_points))
        f0 = max(0, min(n_frames - 1, round(s0 * MERT_FRAME_RATE_HZ)))
        f1 = max(f0 + 1, min(n_frames, round(s1 * MERT_FRAME_RATE_HZ)))
        raw.append(float(np.mean(frame_energy[f0:f1])))
        if arr.ndim >= 2:
            mean_vecs.append(np.mean(arr[f0:f1], axis=0))

    novelties = _cosine_novelties(mean_vecs, n)
    lo, hi = min(raw), max(raw)
    if hi - lo < 1e-9:
        return [0.5] * n
    return [
        min(1.0, 0.2 + 0.8 * (0.85 * ((val - lo) / (hi - lo)) + 0.15 * nov))
        for val, nov in zip(raw, novelties, strict=True)
    ]


def segment_music_structure(
    total_beats: float,
    bpm_points: Sequence[BpmPoint],
    *,
    mert_features: NDArray[np.floating[Any]] | None = None,
    phrase_beats: float = _DEFAULT_PHRASE_BEATS,
) -> tuple[MusicSection, ...]:
    """切分拍域乐句并识别曲式段落类型。"""
    intervals = _build_phrase_intervals(float(total_beats), float(phrase_beats))
    energies = _phrase_energies(intervals, bpm_points, mert_features)
    n = len(intervals)
    kinds: list[SectionKind] = [SectionKind.VERSE] * n

    if n == 1:
        kinds[0] = SectionKind.DROP
    elif n == 2:
        kinds[0] = SectionKind.INTRO
        kinds[1] = SectionKind.DROP
    else:
        kinds[0] = SectionKind.INTRO
        kinds[-1] = SectionKind.OUTRO
        mid_indices = list(range(1, n - 1))
        n_drops = max(1, math.ceil(len(mid_indices) * _DROP_TOP_FRACTION))
        ranked = sorted(mid_indices, key=lambda idx: energies[idx], reverse=True)
        drop_set = set(ranked[:n_drops])
        for idx in drop_set:
            kinds[idx] = SectionKind.DROP
        for idx in mid_indices:
            if idx in drop_set:
                continue
            if (idx + 1) in drop_set:
                kinds[idx] = SectionKind.PRE_CHORUS
            elif any(d < idx for d in drop_set) and energies[idx] < 0.55:
                kinds[idx] = SectionKind.BRIDGE
            else:
                kinds[idx] = SectionKind.VERSE

    return tuple(
        MusicSection(start_beat=sb, end_beat=eb, kind=kind, energy=round(energy, 4))
        for (sb, eb), kind, energy in zip(intervals, kinds, energies, strict=True)
    )


def _working_line_count_for_difficulty(difficulty: float) -> int:
    if difficulty < 12.0:
        return 2
    if difficulty <= 15.5:
        return 3
    return 4


def _target_pose_for_slot(
    slot_id: int,
    kind: SectionKind,
    *,
    section_idx: int,
    drop_flip: bool,
) -> tuple[float, float, float, float, float]:
    """返回第 slot_id 条工作线在该段落的目标 (x_norm, y_norm, rot_deg, opacity, speed)。"""
    alt = 1.0 if section_idx % 2 == 0 else -1.0
    if slot_id == 0:
        if kind in _SLOT0_STATIC_POSES:
            pose = _SLOT0_STATIC_POSES[kind]
        elif kind is SectionKind.VERSE:
            pose = (0.08 * alt, -0.56, 0.0, 1.0, 1.02 * DEFAULT_RPE_FLOW_SPEED)
        elif kind is SectionKind.BRIDGE:
            pose = (0.0, -0.36, 8.0 * alt, 1.0, 1.00 * DEFAULT_RPE_FLOW_SPEED)
        else:
            pose = (
                (0.0, 0.44, 180.0, 1.0, 1.18 * DEFAULT_RPE_FLOW_SPEED)
                if drop_flip
                else (0.0, -0.46, 0.0, 1.0, 1.18 * DEFAULT_RPE_FLOW_SPEED)
            )
        return pose

    if slot_id == 1:
        if kind is SectionKind.PRE_CHORUS:
            pose = (0.0, 0.54, 180.0, 1.0, 1.08 * DEFAULT_RPE_FLOW_SPEED)
        elif kind is SectionKind.DROP:
            pose = (
                (0.0, -0.46, 0.0, 1.0, 1.15 * DEFAULT_RPE_FLOW_SPEED)
                if drop_flip
                else (0.0, 0.46, 180.0, 1.0, 1.15 * DEFAULT_RPE_FLOW_SPEED)
            )
        elif kind is SectionKind.BRIDGE:
            pose = (0.0, 0.40, 180.0 - 8.0 * alt, 1.0, 1.00 * DEFAULT_RPE_FLOW_SPEED)
        else:
            pose = (0.0, 0.58, 180.0, 0.0, DEFAULT_RPE_FLOW_SPEED)
        return pose

    side_sign = -1.0 if slot_id == 2 else 1.0
    active = kind is SectionKind.DROP or (slot_id == 2 and kind is SectionKind.PRE_CHORUS)
    return (
        0.54 * side_sign if active else 0.62 * side_sign,
        0.0,
        90.0 * side_sign,
        1.0 if active else 0.0,
        (1.12 if active else 1.0) * DEFAULT_RPE_FLOW_SPEED,
    )


def _compile_slot_segments(
    slot_id: int,
    sections: Sequence[MusicSection],
    *,
    seed: int,
) -> WorkingLineSpec:
    """为单条工作线按曲式段生成连续平滑的 ScalarSegment 轨道（含副线提前预淡入）。"""
    _ = seed
    init_targets = _target_pose_for_slot(
        slot_id,
        sections[0].kind,
        section_idx=0,
        drop_flip=False,
    )
    cur = list(init_targets)
    tracks: list[list[ScalarSegment]] = [[], [], [], [], []]

    drop_flags: list[bool] = []
    drop_count = 0
    for sec in sections:
        if sec.kind is SectionKind.DROP:
            drop_count += 1
        drop_flags.append((drop_count % 2) == 1)

    poses = [
        _target_pose_for_slot(slot_id, sec.kind, section_idx=idx, drop_flip=drop_flags[idx])
        for idx, sec in enumerate(sections)
    ]

    for sec_idx, sec in enumerate(sections):
        targets = poses[sec_idx]
        span = sec.end_beat - sec.start_beat
        trans_len = min(2.0, 0.35 * span)
        t_mid = sec.start_beat + trans_len
        easing = _EASING_OUT_EXPO if sec.kind is SectionKind.DROP else _EASING_IN_OUT_CUBIC

        has_next = sec_idx + 1 < len(sections)
        next_targets = poses[sec_idx + 1] if has_next else targets
        need_prefade = has_next and targets[3] <= 0.0 and next_targets[3] > 0.0 and span > 4.0
        t_prefade = sec.end_beat - min(2.0, 0.25 * span) if need_prefade else sec.end_beat

        for k in range(5):
            tracks[k].append(
                ScalarSegment(
                    start_beat=sec.start_beat,
                    end_beat=t_mid,
                    start_val=cur[k],
                    end_val=targets[k],
                    easing_type=easing,
                ),
            )
            if t_prefade > t_mid + 1e-6:
                tracks[k].append(
                    ScalarSegment(
                        start_beat=t_mid,
                        end_beat=t_prefade,
                        start_val=targets[k],
                        end_val=targets[k],
                        easing_type=_EASING_LINEAR,
                    ),
                )
            if need_prefade and sec.end_beat > t_prefade + 1e-6:
                end_v = next_targets[k] if k == 3 else targets[k]
                tracks[k].append(
                    ScalarSegment(
                        start_beat=t_prefade,
                        end_beat=sec.end_beat,
                        start_val=targets[k],
                        end_val=end_v,
                        easing_type=_EASING_IN_OUT_CUBIC,
                    ),
                )
                cur[k] = end_v
            else:
                cur[k] = targets[k]

    names = ("MainLine", "MirrorLine", "FlankLeft", "FlankRight")
    return WorkingLineSpec(
        slot_id=slot_id,
        name=names[slot_id] if slot_id < len(names) else f"WorkLine{slot_id}",
        x_norm=tuple(tracks[0]),
        y_norm=tuple(tracks[1]),
        rotate_deg=tuple(tracks[2]),
        opacity=tuple(tracks[3]),
        speed=tuple(tracks[4]),
        is_cover=1,
    )


def _macros_for_sections(
    sections: Sequence[MusicSection],
    *,
    seed: int,
) -> tuple[GroupMacro, ...]:
    """为各曲式段落分配与之呼应的 Layer 2 对称群宏演出。"""
    macros: list[GroupMacro] = []
    for idx, sec in enumerate(sections):
        if sec.kind is SectionKind.INTRO:
            macros.append(
                LatticeGridMacro(
                    name=f"IntroLattice_{idx}",
                    n_per_family=5,
                    paired_mirror_angle=True,
                    start_beat=sec.start_beat,
                    end_beat=sec.end_beat,
                    angle_deg=30.0,
                    spacing_norm=0.28,
                    drift_norm_per_beat=0.04,
                    opacity_peak=0.52,
                ),
            )
        elif sec.kind in (SectionKind.PRE_CHORUS, SectionKind.BRIDGE):
            macros.append(
                PhaseWaveMacro(
                    name=f"WaveShow_{idx}",
                    n_lines=7,
                    start_beat=sec.start_beat,
                    end_beat=sec.end_beat,
                    x_span_norm=0.75,
                    base_y_norm=0.0,
                    amp_y_norm=0.22,
                    tilt_amp_deg=14.0,
                    opacity_peak=0.48,
                ),
            )
        elif sec.kind is SectionKind.DROP:
            order = 6 if (idx + seed) % 2 == 0 else 4
            macros.append(
                CyclicGroupMacro(
                    name=f"DropPolygon_{idx}",
                    order_m=order,
                    mirror_chirality=True,
                    start_beat=sec.start_beat,
                    end_beat=sec.end_beat,
                    radius_norm_start=0.45,
                    radius_norm_end=0.78,
                    base_angle_deg=0.0,
                    spin_deg_per_beat=15.0,
                    tangent_offset_deg=90.0,
                    opacity_peak=0.62,
                    easing_type=_EASING_IN_OUT_CUBIC,
                ),
            )
        elif sec.kind is SectionKind.OUTRO:
            macros.append(
                LatticeGridMacro(
                    name=f"OutroLattice_{idx}",
                    n_per_family=4,
                    paired_mirror_angle=True,
                    start_beat=sec.start_beat,
                    end_beat=sec.end_beat,
                    angle_deg=22.5,
                    spacing_norm=0.32,
                    drift_norm_per_beat=0.02,
                    opacity_peak=0.45,
                ),
            )
    return tuple(macros)


def generate_hfsm_program(
    total_beats: float,
    bpm_points: Sequence[BpmPoint],
    *,
    difficulty: float = 14.0,
    mert_features: NDArray[np.floating[Any]] | None = None,
    seed: int = 42,
) -> ChoreographyProgram:
    """从纯音频/BPM/难度生成完整 Layer 1A + Layer 2 编排程序。"""
    sections = segment_music_structure(
        total_beats,
        bpm_points,
        mert_features=mert_features,
    )
    n_work = _working_line_count_for_difficulty(float(difficulty))
    working_lines = tuple(
        _compile_slot_segments(slot_id, sections, seed=seed) for slot_id in range(n_work)
    )
    group_macros = _macros_for_sections(sections, seed=seed)
    logger.debug(
        "generated_hfsm_program",
        extra={
            "total_beats": total_beats,
            "n_sections": len(sections),
            "n_working_lines": n_work,
            "n_group_macros": len(group_macros),
        },
    )
    return ChoreographyProgram(
        total_beats=float(total_beats),
        sections=sections,
        working_lines=working_lines,
        group_macros=group_macros,
    )


__all__ = [
    "DEFAULT_RPE_FLOW_SPEED",
    "generate_hfsm_program",
    "segment_music_structure",
]
