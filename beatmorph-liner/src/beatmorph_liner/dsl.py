"""BeatMorph-Liner 运动与群对称编排 DSL 数据契约。

全部位置与透明度均采用无量纲归一化表示：
- ``x_norm``: ``[-1, 1]`` 对应 ``[-RPE_STAGE_HALF_WIDTH, +RPE_STAGE_HALF_WIDTH]``
- ``y_norm``: ``[-1, 1]`` 对应 ``[-RPE_STAGE_HALF_HEIGHT, +RPE_STAGE_HALF_HEIGHT]``
- ``opacity``: ``[0, 1]`` 对应 ``[0, RPE_ALPHA_MAX]``
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from beatmorph.core.contracts.phigros import normalize_easing_type


class SectionKind(StrEnum):
    """音乐曲式段落类型。"""

    INTRO = "intro"
    VERSE = "verse"
    PRE_CHORUS = "pre_chorus"
    DROP = "drop"
    BRIDGE = "bridge"
    OUTRO = "outro"


class MusicSection(BaseModel):
    """拍域上的音乐曲式分段。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_beat: float = Field(ge=0.0)
    end_beat: float = Field(gt=0.0)
    kind: SectionKind
    energy: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_interval(self) -> MusicSection:
        if self.end_beat <= self.start_beat:
            raise ValueError(
                f"MusicSection end_beat ({self.end_beat}) 必须大于 start_beat ({self.start_beat})",
            )
        return self


class ScalarSegment(BaseModel):
    """单条标量轨上的缓动插值片段。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_beat: float = Field(ge=0.0)
    end_beat: float = Field(ge=0.0)
    start_val: float
    end_val: float
    easing_type: int = 1

    @field_validator("easing_type", mode="before")
    @classmethod
    def _validate_easing(cls, value: object) -> int:
        return normalize_easing_type(value)

    @model_validator(mode="after")
    def _check_beats(self) -> ScalarSegment:
        if self.end_beat < self.start_beat:
            raise ValueError(
                f"ScalarSegment end_beat ({self.end_beat}) 不得小于 start_beat ({self.start_beat})",
            )
        return self


def _validate_monotonic_segments(segments: tuple[ScalarSegment, ...], track_name: str) -> None:
    """校验同一轨片段按时间非重叠单调排列。"""
    prev_end = -1.0
    for seg in segments:
        if seg.start_beat < prev_end - 1e-9:
            raise ValueError(
                f"轨道 {track_name} 存在重叠片段：start_beat={seg.start_beat} < prev_end={prev_end}",
            )
        prev_end = seg.end_beat


class WorkingLineSpec(BaseModel):
    """Layer 1A：承载可玩音符的工作判定线宏观编排规约。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot_id: int = Field(ge=0)
    name: str = "WorkLine"
    x_norm: tuple[ScalarSegment, ...] = ()
    y_norm: tuple[ScalarSegment, ...] = ()
    rotate_deg: tuple[ScalarSegment, ...] = ()
    opacity: tuple[ScalarSegment, ...] = ()
    speed: tuple[ScalarSegment, ...] = ()
    is_cover: int = 1

    @model_validator(mode="after")
    def _validate_tracks(self) -> WorkingLineSpec:
        for track_name in ("x_norm", "y_norm", "rotate_deg", "opacity", "speed"):
            _validate_monotonic_segments(getattr(self, track_name), track_name)
        return self


class CyclicGroupMacro(BaseModel):
    """Layer 2 循环群 / 二面体群宏原语（正多边形与旋转星芒）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["cyclic"] = "cyclic"
    name: str = "CyclicShow"
    order_m: int = Field(ge=2, le=32)
    mirror_chirality: bool = False
    start_beat: float = Field(ge=0.0)
    end_beat: float = Field(gt=0.0)
    center_x_norm: float = 0.0
    center_y_norm: float = 0.0
    radius_norm_start: float = Field(ge=0.0)
    radius_norm_end: float = Field(ge=0.0)
    base_angle_deg: float = 0.0
    spin_deg_per_beat: float = 0.0
    tangent_offset_deg: float = 90.0
    opacity_peak: float = Field(default=0.65, ge=0.0, le=1.0)
    pulse_period_beats: float = Field(default=2.0, gt=0.0)
    step_beats: float = Field(default=1.0, gt=0.0)
    easing_type: int = 1

    @field_validator("easing_type", mode="before")
    @classmethod
    def _validate_easing(cls, value: object) -> int:
        return normalize_easing_type(value)

    @model_validator(mode="after")
    def _check_interval(self) -> CyclicGroupMacro:
        if self.end_beat <= self.start_beat:
            raise ValueError("CyclicGroupMacro end_beat 必须大于 start_beat")
        return self


class LatticeGridMacro(BaseModel):
    """Layer 2 对称晶格 / 菱形网格宏原语（±θ 双族或单族平行扫描阵）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["lattice"] = "lattice"
    name: str = "LatticeShow"
    n_per_family: int = Field(ge=2, le=24)
    paired_mirror_angle: bool = True
    start_beat: float = Field(ge=0.0)
    end_beat: float = Field(gt=0.0)
    angle_deg: float = 30.0
    spacing_norm: float = Field(default=0.25, gt=0.0)
    drift_norm_per_beat: float = 0.04
    opacity_peak: float = Field(default=0.55, ge=0.0, le=1.0)
    pulse_period_beats: float = Field(default=4.0, gt=0.0)
    step_beats: float = Field(default=2.0, gt=0.0)

    @model_validator(mode="after")
    def _check_interval(self) -> LatticeGridMacro:
        if self.end_beat <= self.start_beat:
            raise ValueError("LatticeGridMacro end_beat 必须大于 start_beat")
        return self


class PhaseWaveMacro(BaseModel):
    """Layer 2 对称相位波浪阵宏原语。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["wave"] = "wave"
    name: str = "WaveShow"
    n_lines: int = Field(ge=2, le=24)
    start_beat: float = Field(ge=0.0)
    end_beat: float = Field(gt=0.0)
    x_span_norm: float = Field(default=0.75, gt=0.0)
    base_y_norm: float = 0.0
    amp_y_norm: float = Field(default=0.22, ge=0.0)
    tilt_amp_deg: float = 15.0
    period_beats: float = Field(default=4.0, gt=0.0)
    phase_step_rad: float = 0.45
    opacity_peak: float = Field(default=0.5, ge=0.0, le=1.0)
    step_beats: float = Field(default=0.5, gt=0.0)

    @model_validator(mode="after")
    def _check_interval(self) -> PhaseWaveMacro:
        if self.end_beat <= self.start_beat:
            raise ValueError("PhaseWaveMacro end_beat 必须大于 start_beat")
        return self


GroupMacro: TypeAlias = CyclicGroupMacro | LatticeGridMacro | PhaseWaveMacro


class ChoreographyProgram(BaseModel):
    """完整的拍域判定线编排程序（Layer 1A + Layer 2）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_beats: float = Field(gt=0.0)
    sections: tuple[MusicSection, ...] = ()
    working_lines: tuple[WorkingLineSpec, ...] = Field(min_length=1)
    group_macros: tuple[GroupMacro, ...] = ()


__all__ = [
    "ChoreographyProgram",
    "CyclicGroupMacro",
    "GroupMacro",
    "LatticeGridMacro",
    "MusicSection",
    "PhaseWaveMacro",
    "ScalarSegment",
    "SectionKind",
    "WorkingLineSpec",
]
