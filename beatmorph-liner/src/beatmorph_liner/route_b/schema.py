"""Route B v2 编排数据契约与 8 类人类舞台原型（`GlobalControlSheet` / `RouteBTargets`）。

全部舞台几何与音频帧率常量严格自 ``beatmorph.core.contracts`` 派生（CLAUDE.md 红线 7）；
时间网格锁定在真实物理秒域（`4.0 Hz` 宏步 + `20.0 Hz` 瞬态子帧），彻底消除盲测 BPM 累积漂移。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from beatmorph.core.contracts import (
    MERT_DEFAULT_FEAT_DIM,
    MERT_FRAME_RATE_HZ,
    RPE_ALPHA_MAX,
    RPE_EVENT_TAIL_BEATS,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    RPE_STAGE_HEIGHT,
    RPE_STAGE_WIDTH,
)

# ── 时间网格与模型拓扑常量（物理几何与音频帧率一律由契约派生）────────────────────
#: 编排宏时间网格频率（Hz）：0.25s 一步，全曲 256s <= 1024 步，无滑窗整曲建模。
STEP_RATE_HZ: Final[float] = 4.0
STEP_DT_S: Final[float] = 1.0 / STEP_RATE_HZ
#: 每宏步切分的精细音频瞬态子帧数（4 Hz * 5 = 20 Hz = 50 ms 瞬态锁相精度）。
FINE_SUBSTEPS: Final[int] = 5
FINE_RATE_HZ: Final[float] = STEP_RATE_HZ * float(FINE_SUBSTEPS)
FINE_DT_S: Final[float] = 1.0 / FINE_RATE_HZ
#: 派生音频帧比（75 Hz / 20 Hz = 3.75 帧每 50ms 瞬态子帧）。
MERT_FRAMES_PER_FINE_STEP: Final[float] = float(MERT_FRAME_RATE_HZ) / FINE_RATE_HZ
MERT_FRAMES_PER_MACRO_STEP: Final[float] = float(MERT_FRAME_RATE_HZ) / STEP_RATE_HZ

#: 持续工作线数量（Line 1..3，统一绑定 father=0 虚拟摄像机总控轨）。
NUM_WORK_LINES: Final[int] = 3
#: 可复用 `G8` 瞬态消散扫线 + 外围框景槽位上限（Line 4..11）。
MAX_G8_SLOTS: Final[int] = 8
#: 全曲单次前向支持的最大步数（1024 步 @ 4 Hz = 256 秒）。
MAX_SEQ_STEPS: Final[int] = 1024
#: 每个时间步关注的跨时间轴 MERT SSM 远距音频孪生连接数（|t_i - t_j| >= 16 s）。
AUDIO_TWIN_K: Final[int] = 4
AUDIO_TWIN_MIN_GAP_S: Final[float] = 16.0
AUDIO_TWIN_MIN_GAP_STEPS: Final[int] = round(AUDIO_TWIN_MIN_GAP_S * STEP_RATE_HZ)

#: 姿态角度归一化尺度（度）：温和倾角 ~10° 对应 ~0.22，保持数值在 O(1)。
ROT_NORM_DEG: Final[float] = 45.0
#: 打击区装饰线容忍上限（硬纪律 <= 2.5，杜绝屏保光污染）。
MAX_CLUTTER_CAP: Final[float] = 2.5
#: 高潮与爆发态全曲时长硬配额上限（来自千谱实测：S1 <= 12%、S3 <= 4%）。
MAX_S1_FRACTION: Final[float] = 0.12
MAX_S3_FRACTION: Final[float] = 0.04

#: 导演连续控制预算向量维度：`[cam_energy, accent_density, clutter_norm, readability, active_norm, boundary]`
CONTROL_BUDGET_DIM: Final[int] = 6
#: 每步音频标量维度：`[energy_norm, onset_peak_norm, ssm_novelty, song_progress]`
AUDIO_SCALAR_DIM: Final[int] = 4
#: MERT 默认特征维（由契约派生）。
MERT_FEAT_DIM: Final[int] = int(MERT_DEFAULT_FEAT_DIM)

STYLE_PRESETS: Final[tuple[str, ...]] = (
    "balanced",
    "cinematic_camera",
    "minimalist_calm",
)


class StageArchetype(StrEnum):
    """千谱无监督分解发现的 8 大人类舞台编排原型（`S0..S7`）。"""

    S0_NEGATIVE_SPACE = "S0_NegativeSpace"
    S1_SYM_CLIMAX = "S1_SymClimax"
    S2_LAYERED_CAMERA = "S2_LayeredCamera"
    S3_KINETIC_BURST = "S3_KineticBurst"
    S4_FRAMED_CALM = "S4_FramedCalm"
    S5_ANTICIPATION_BRIDGE = "S5_AnticipationBridge"
    S6_DUAL_CAMERA_DRIVE = "S6_DualCameraDrive"
    S7_ANGLED_DIALOGUE = "S7_AngledDialogue"


ARCHETYPE_ORDER: Final[tuple[StageArchetype, ...]] = (
    StageArchetype.S0_NEGATIVE_SPACE,
    StageArchetype.S1_SYM_CLIMAX,
    StageArchetype.S2_LAYERED_CAMERA,
    StageArchetype.S3_KINETIC_BURST,
    StageArchetype.S4_FRAMED_CALM,
    StageArchetype.S5_ANTICIPATION_BRIDGE,
    StageArchetype.S6_DUAL_CAMERA_DRIVE,
    StageArchetype.S7_ANGLED_DIALOGUE,
)
NUM_ARCHETYPES: Final[int] = len(ARCHETYPE_ORDER)
ARCHETYPE_TO_ID: Final[dict[StageArchetype, int]] = {
    arch: idx for idx, arch in enumerate(ARCHETYPE_ORDER)
}
ID_TO_ARCHETYPE: Final[dict[int, StageArchetype]] = dict(enumerate(ARCHETYPE_ORDER))


@dataclass(frozen=True, slots=True)
class ArchetypeBudgetPrior:
    """每个舞台原型对应的默认连续导演预算与可读性边界（源自 Exp 2 实测分布）。"""

    camera_energy: float
    accent_density: float
    clutter_cap: float
    readability_floor: float
    target_active_lines: float
    max_work_rot_deg: float
    max_cam_rot_deg: float


ARCHETYPE_PRIORS: Final[dict[StageArchetype, ArchetypeBudgetPrior]] = {
    StageArchetype.S0_NEGATIVE_SPACE: ArchetypeBudgetPrior(
        camera_energy=0.18,
        accent_density=0.06,
        clutter_cap=0.60,
        readability_floor=0.96,
        target_active_lines=1.0,
        max_work_rot_deg=12.0,
        max_cam_rot_deg=6.0,
    ),
    StageArchetype.S1_SYM_CLIMAX: ArchetypeBudgetPrior(
        camera_energy=0.72,
        accent_density=0.88,
        clutter_cap=2.40,
        readability_floor=0.74,
        target_active_lines=2.6,
        max_work_rot_deg=30.0,
        max_cam_rot_deg=18.0,
    ),
    StageArchetype.S2_LAYERED_CAMERA: ArchetypeBudgetPrior(
        camera_energy=0.64,
        accent_density=0.58,
        clutter_cap=1.75,
        readability_floor=0.88,
        target_active_lines=1.6,
        max_work_rot_deg=20.0,
        max_cam_rot_deg=15.0,
    ),
    StageArchetype.S3_KINETIC_BURST: ArchetypeBudgetPrior(
        camera_energy=0.90,
        accent_density=0.92,
        clutter_cap=2.20,
        readability_floor=0.66,
        target_active_lines=2.3,
        max_work_rot_deg=42.0,
        max_cam_rot_deg=24.0,
    ),
    StageArchetype.S4_FRAMED_CALM: ArchetypeBudgetPrior(
        camera_energy=0.30,
        accent_density=0.28,
        clutter_cap=1.60,
        readability_floor=0.92,
        target_active_lines=1.2,
        max_work_rot_deg=14.0,
        max_cam_rot_deg=9.0,
    ),
    StageArchetype.S5_ANTICIPATION_BRIDGE: ArchetypeBudgetPrior(
        camera_energy=0.52,
        accent_density=0.45,
        clutter_cap=1.60,
        readability_floor=0.84,
        target_active_lines=2.0,
        max_work_rot_deg=22.0,
        max_cam_rot_deg=14.0,
    ),
    StageArchetype.S6_DUAL_CAMERA_DRIVE: ArchetypeBudgetPrior(
        camera_energy=0.78,
        accent_density=0.68,
        clutter_cap=1.65,
        readability_floor=0.90,
        target_active_lines=2.1,
        max_work_rot_deg=16.0,
        max_cam_rot_deg=16.0,
    ),
    StageArchetype.S7_ANGLED_DIALOGUE: ArchetypeBudgetPrior(
        camera_energy=0.55,
        accent_density=0.48,
        clutter_cap=1.70,
        readability_floor=0.78,
        target_active_lines=2.0,
        max_work_rot_deg=32.0,
        max_cam_rot_deg=16.0,
    ),
}


class DirectorSection(BaseModel):
    """单个音乐段落的语义导演指令（时间基为精确物理秒）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    section_id: int = Field(ge=0)
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    archetype: StageArchetype
    camera_energy: float = Field(ge=0.0, le=1.0)
    accent_density: float = Field(ge=0.0, le=1.0)
    clutter_cap: float = Field(ge=0.5, le=MAX_CLUTTER_CAP)
    readability_floor: float = Field(ge=0.5, le=1.0)
    target_active_lines: float = Field(ge=1.0, le=float(NUM_WORK_LINES))
    twin_group_id: int = Field(default=-1, ge=-1)
    notes: str = Field(default="")

    @model_validator(mode="after")
    def _check_span(self) -> DirectorSection:
        if self.end_s <= self.start_s:
            raise ValueError(
                f"section {self.section_id} 必须满足 end_s > start_s，"
                f"得到 [{self.start_s}, {self.end_s}]",
            )
        return self

    @property
    def duration_s(self) -> float:
        return float(self.end_s - self.start_s)


class GlobalControlSheet(BaseModel):
    """整首歌的全局语义编排剧本（冻结 Omni 导演或 MERT-SSM 导演的统一契约输出）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    duration_s: float = Field(gt=0.0)
    style_preset: str = Field(default="balanced")
    director_source: str = Field(default="deterministic_mert_ssm")
    sections: list[DirectorSection] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_continuity(self) -> GlobalControlSheet:
        ordered = sorted(self.sections, key=lambda sec: sec.start_s)
        if abs(ordered[0].start_s) > 1e-3:
            raise ValueError(f"首段必须从 0.0s 起，得到 {ordered[0].start_s}")
        for prev, curr in pairwise(ordered):
            if abs(curr.start_s - prev.end_s) > 1e-2:
                raise ValueError(
                    f"段落存在缝隙或重叠：prev.end_s={prev.end_s}, curr.start_s={curr.start_s}",
                )
        if abs(ordered[-1].end_s - self.duration_s) > 0.25:
            raise ValueError(
                f"末段终点 {ordered[-1].end_s} 与曲长 {self.duration_s} 不一致",
            )
        return self

    def section_at(self, t_s: float) -> DirectorSection:
        """返回物理时间 `t_s` 所属的段落（越界夹到首/末段）。"""
        for sec in self.sections:
            if sec.start_s <= t_s < sec.end_s:
                return sec
        return self.sections[0] if t_s < self.sections[0].start_s else self.sections[-1]

    def to_step_conditioning(
        self,
        n_steps: int,
        *,
        step_rate_hz: float = STEP_RATE_HZ,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        """展开为逐 `4 Hz` 时间步的模型条件张量 `(archetype_ids[T], control_budgets[T, 6])`。"""
        if n_steps < 1:
            raise ValueError(f"n_steps 必须 >= 1，得到 {n_steps!r}")
        dt_s = 1.0 / float(step_rate_hz)
        arch_ids = np.zeros(n_steps, dtype=np.int64)
        budgets = np.zeros((n_steps, CONTROL_BUDGET_DIM), dtype=np.float32)

        boundary_steps: list[int] = []
        for idx, sec in enumerate(self.sections):
            s0 = max(0, min(n_steps, round(sec.start_s * step_rate_hz)))
            s1 = max(s0, min(n_steps, round(sec.end_s * step_rate_hz)))
            if idx == len(self.sections) - 1:
                s1 = n_steps
            if s1 <= s0 < n_steps:
                s1 = min(n_steps, s0 + 1)
            arch_ids[s0:s1] = ARCHETYPE_TO_ID[sec.archetype]
            budgets[s0:s1, 0] = float(sec.camera_energy)
            budgets[s0:s1, 1] = float(sec.accent_density)
            budgets[s0:s1, 2] = float(sec.clutter_cap) / MAX_CLUTTER_CAP
            budgets[s0:s1, 3] = float(sec.readability_floor)
            budgets[s0:s1, 4] = (float(sec.target_active_lines) - 1.0) / float(
                max(NUM_WORK_LINES - 1, 1),
            )
            if idx > 0:
                boundary_steps.append(s0)

        # 在曲式切换点写入高斯边界脉冲（σ ≈ 0.5 s = 2 步），让模型精准感知段落转场
        if boundary_steps:
            grid = np.arange(n_steps, dtype=np.float64)
            sigma_steps = max(1.0, 0.5 / dt_s)
            pulse = np.zeros(n_steps, dtype=np.float64)
            for b_step in boundary_steps:
                dist = (grid - float(b_step)) / sigma_steps
                pulse = np.maximum(pulse, np.exp(-0.5 * dist * dist))
            budgets[:, 5] = pulse.astype(np.float32)
        return arch_ids, budgets

    def summary_stats(self) -> dict[str, Any]:
        """统计各原型占比、平均杂乱上限与跨段孪生一致性。"""
        total = max(float(self.duration_s), 1e-6)
        by_arch: dict[str, float] = {arch.value: 0.0 for arch in ARCHETYPE_ORDER}
        twin_archs: dict[int, set[str]] = {}
        weighted_clutter = 0.0
        weighted_cam = 0.0
        weighted_accent = 0.0
        for sec in self.sections:
            dur = sec.duration_s
            by_arch[sec.archetype.value] += dur / total
            weighted_clutter += sec.clutter_cap * dur
            weighted_cam += sec.camera_energy * dur
            weighted_accent += sec.accent_density * dur
            if sec.twin_group_id >= 0:
                twin_archs.setdefault(sec.twin_group_id, set()).add(sec.archetype.value)
        twin_consistent = all(len(vals) == 1 for vals in twin_archs.values())
        return {
            "n_sections": len(self.sections),
            "duration_s": round(float(self.duration_s), 3),
            "style_preset": self.style_preset,
            "director_source": self.director_source,
            "archetype_fractions": {k: round(v, 4) for k, v in by_arch.items()},
            "s1_fraction": round(by_arch[StageArchetype.S1_SYM_CLIMAX.value], 4),
            "s3_fraction": round(by_arch[StageArchetype.S3_KINETIC_BURST.value], 4),
            "s0_fraction": round(by_arch[StageArchetype.S0_NEGATIVE_SPACE.value], 4),
            "mean_clutter_cap": round(weighted_clutter / total, 4),
            "mean_camera_energy": round(weighted_cam / total, 4),
            "mean_accent_density": round(weighted_accent / total, 4),
            "twin_groups": len(twin_archs),
            "twin_consistent": twin_consistent,
        }


@dataclass(frozen=True, slots=True)
class AudioStructure:
    """对齐真实物理秒网格的 MERT 特征、20 Hz 瞬态包络、曲式边界与音频孪生索引。"""

    duration_s: float
    n_steps: int
    #: 4 Hz 池化 MERT 特征，形状 `(T, D_mert)` float32。
    mert_4hz: NDArray[np.float32]
    #: 20 Hz 精细瞬态新颖度通量，形状 `(T, FINE_SUBSTEPS)` float32。
    fine_onset: NDArray[np.float32]
    #: 4 Hz 音频标量 `[energy_norm, onset_peak_norm, ssm_novelty, song_progress]`，`(T, 4)`。
    audio_scalars: NDArray[np.float32]
    #: 每步跨时间轴（|Δt| >= 16s）Top-4 音频孪生步索引，`(T, AUDIO_TWIN_K)` int64。
    twin_indices: NDArray[np.int64]
    #: 曲式段起止边界（秒），单调递增，以 `0.0` 起、`duration_s` 止。
    section_boundaries_s: tuple[float, ...]
    #: 每个段落对应的远距孪生组号（`-1` 表示无显著远距孪生段）。
    section_twin_groups: tuple[int, ...]
    #: 每个段落的归一化能量均值 `[0, 1]`。
    section_energies: tuple[float, ...]
    #: 完整展平的 20 Hz 瞬态新颖度包络，`(T * FINE_SUBSTEPS,)` float32。
    fine_flux_20hz: NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class RouteBTargets:
    """从真实人类高分 Phira 谱面提取的编译无关 4 Hz 监督目标。"""

    chart_id: int
    duration_s: float
    difficulty: float
    n_steps: int
    #: 4-DOF 虚拟摄像机轨 `(cam_x, cam_y, cam_rot, cam_zoom)`，`(T, 4)` float32。
    cam_pose: NDArray[np.float32]
    #: 3 条工作线相机相对姿态 `(dx, dy, drot)`，`(T, 3, 3)` float32。
    work_pose: NDArray[np.float32]
    #: 3 条工作线归一化透明度 `[0, 1]`，`(T, 3)` float32。
    work_vis: NDArray[np.float32]
    #: 3 条工作线实时载键活跃度 `[0, 1]`，`(T, 3)` float32。
    work_active: NDArray[np.float32]
    #: `G8` 瞬态急停消散扫线触发标签 `{0, 1}`，`(T,)` float32。
    g8_trigger: NDArray[np.float32]
    #: `G8` 扫线参数 `[amp, dir_sin, dir_cos, count_norm]`，`(T, 4)` float32。
    g8_params: NDArray[np.float32]
    #: 该谱面自身的段落级语义控制剧本（用于训练条件可控性）。
    control_sheet: GlobalControlSheet
    #: 目标提取统计（供数据质检，不含任何评测指标）。
    stats: dict[str, float]


@dataclass(frozen=True, slots=True)
class RouteBPrediction:
    """全曲稀疏注意力编排模型单次前向解码出的连续 4 Hz 预测轨。"""

    duration_s: float
    n_steps: int
    #: `(T, 4)` float32: `[cam_x_norm, cam_y_norm, cam_rot_norm, cam_zoom]`
    cam_pose: NDArray[np.float32]
    #: `(T, 3, 3)` float32: `[dx_norm, dy_norm, drot_norm]`
    work_pose: NDArray[np.float32]
    #: `(T, 3)` float32: 概率 `[0, 1]`
    work_vis_prob: NDArray[np.float32]
    #: `(T, 3)` float32: 概率 `[0, 1]`
    work_active_prob: NDArray[np.float32]
    #: `(T,)` float32: 概率 `[0, 1]`
    g8_trigger_prob: NDArray[np.float32]
    #: `(T, 4)` float32: `[amp_norm, dir_sin, dir_cos, count_norm]`
    g8_params: NDArray[np.float32]
    #: `(T, 4)` float32: 符号无关的 4-DOF 摄像机摆幅包络 `[|cx|, |cy|, |crot|, |czoom|]`
    cam_mag: NDArray[np.float32] | None = None
    #: `(T, 4)` float32: 摄像机与主工作线瞬时速率包络 `[v_cam_xy, v_cam_rot, v_w0_xy, v_w0_rot]`
    kin_speed: NDArray[np.float32] | None = None


def steps_for_duration(duration_s: float, *, max_steps: int = MAX_SEQ_STEPS) -> int:
    """由曲长（秒）计算 4 Hz 步数（钳位至 `[1, max_steps]`）。"""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s 必须 > 0，得到 {duration_s!r}")
    return max(1, min(int(max_steps), math.ceil(float(duration_s) * STEP_RATE_HZ)))


__all__ = [
    "ARCHETYPE_ORDER",
    "ARCHETYPE_PRIORS",
    "ARCHETYPE_TO_ID",
    "AUDIO_SCALAR_DIM",
    "AUDIO_TWIN_K",
    "AUDIO_TWIN_MIN_GAP_S",
    "AUDIO_TWIN_MIN_GAP_STEPS",
    "CONTROL_BUDGET_DIM",
    "FINE_DT_S",
    "FINE_RATE_HZ",
    "FINE_SUBSTEPS",
    "ID_TO_ARCHETYPE",
    "MAX_CLUTTER_CAP",
    "MAX_G8_SLOTS",
    "MAX_S1_FRACTION",
    "MAX_S3_FRACTION",
    "MAX_SEQ_STEPS",
    "MERT_FEAT_DIM",
    "MERT_FRAMES_PER_FINE_STEP",
    "MERT_FRAMES_PER_MACRO_STEP",
    "MERT_FRAME_RATE_HZ",
    "NUM_ARCHETYPES",
    "NUM_WORK_LINES",
    "ROT_NORM_DEG",
    "RPE_ALPHA_MAX",
    "RPE_EVENT_TAIL_BEATS",
    "RPE_STAGE_HALF_HEIGHT",
    "RPE_STAGE_HALF_WIDTH",
    "RPE_STAGE_HEIGHT",
    "RPE_STAGE_WIDTH",
    "STEP_DT_S",
    "STEP_RATE_HZ",
    "STYLE_PRESETS",
    "ArchetypeBudgetPrior",
    "AudioStructure",
    "DirectorSection",
    "GlobalControlSheet",
    "RouteBPrediction",
    "RouteBTargets",
    "StageArchetype",
    "steps_for_duration",
]
