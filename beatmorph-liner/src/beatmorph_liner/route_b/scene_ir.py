"""Route B v3 三层统一表演契约（`ChoreoScene IR` / `ChoreographyDirectorPlan` / `ChoreographyPatch`）。

核心架构红线（由二期设计评审锁定）：
1. **经典轨（CLASSIC）与扩展轨（EXTENDED）物理严格分离，支持屏蔽扩展轨的完美回退**：
   - `classic_cues` 仅使用纯 `line.png`（`scaleX=1, scaleY=1`、无染色），本身即构成完整高水准舞台表演；
   - `extended_cues` 独占独立 RPE 扩展槽位，关闭 `enable_extended=False` 时零损退回纯经典表演，
     不破坏任何主线或经典编队结构。
2. **扩展轨三大美学硬约束**（写入 Pydantic `model_validator` 强制校验）：
   - **仅出现在两类乐段时机**：高潮爆发后的间歇停滞/休息期（`POST_CLIMAX_REST`）与音乐能量爬升进行期
     （`RISING_PROGRESSION`）；
   - **时间轴呼应对称**：每次扩展轨演出须声明对称配对模式（`MIRROR_LR` / `MIRROR_UD` / `ROT_CW_CCW` /
     `EXPAND_CONTRACT` / `CALL_RESPONSE`）与对位延迟，禁止孤立单侧闪现；
   - **极短单次时长 + 仅驻留玩家余光区**：单次脉冲持续时长严格上限 `<= 1.25 s`（推荐 `0.25~0.85 s`），
     且必须限定在外围余光走廊（`LEFT_RIGHT_EDGES` / `TOP_SKY_MARGIN` / `OUTER_CORNERS` /
     `TOP_BOTTOM_SHUTTER`），严禁在屏幕中央落键区放置同心圆/大六边形等喧宾夺主物体。
3. **跨轨共享零侵入边界**：全部几何常量自 ``beatmorph.core.contracts`` 派生（红线 7），
   同时作为 Track 1（表演引擎 + RAG）、Track 2（全模态 Omni 导演 + 秒级自然语言 Patch 编辑器）的唯一共享契约。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
)
from beatmorph_liner.route_b.schema import GlobalControlSheet, StageArchetype

# ── 契约派生物理边界常量（严禁硬编码裸像素）────────────────────────────────────
#: Phira `prpr` 默认判定线半长（`ChartInfo.line_length = 6.0` × 半屏宽，A 级规范）
PRPR_DEFAULT_LINE_LENGTH_FACTOR: Final[float] = 6.0
PRPR_LINE_BASE_HALF_LENGTH_PX: Final[float] = PRPR_DEFAULT_LINE_LENGTH_FACTOR * float(
    RPE_STAGE_HALF_WIDTH
)
#: 玩家中央落键神圣区边界（扩展轨余光带必须避开 `|x| < 0.62*W_half 且 y ∈ [-0.78*H_half, +0.52*H_half]`）
PERIPHERAL_INNER_X_PX: Final[float] = 0.62 * float(RPE_STAGE_HALF_WIDTH)
PERIPHERAL_OUTER_X_PX: Final[float] = 0.96 * float(RPE_STAGE_HALF_WIDTH)
PERIPHERAL_SKY_Y_MIN_PX: Final[float] = 0.54 * float(RPE_STAGE_HALF_HEIGHT)
PERIPHERAL_SKY_Y_MAX_PX: Final[float] = 0.95 * float(RPE_STAGE_HALF_HEIGHT)

#: 扩展轨单次脉冲硬时长上限（秒）：极短不喧宾夺主
EXTENDED_MAX_SINGLE_PULSE_S: Final[float] = 1.25
EXTENDED_DEFAULT_PULSE_S: Final[float] = 0.45
#: 扩展轨单句/余光区最大并发线数与实度上限
EXTENDED_MAX_LINES_PER_CUE: Final[int] = 8
EXTENDED_MAX_ALPHA: Final[float] = float(RPE_ALPHA_MAX) * 0.78
#: 经典轨建筑/编队与公式算子的线数上限（兼顾震撼感与零糊屏）
CLASSIC_MAX_LINES_PER_CUE: Final[int] = 12
PARAMETRIC_MAX_EXPR_LEN: Final[int] = 220

#: 默认克制低饱和主题色板（仅用于扩展轨，避开高饱和跑马灯与黄金工作线主色冲突）
DEFAULT_EXTENDED_PALETTE: Final[tuple[tuple[int, int, int], ...]] = (
    (128, 212, 245),  # 淡青（主余光）
    (176, 196, 238),  # 雾蓝（静息呼吸）
    (235, 168, 132),  # 暖琥珀（爬升重音）
    (210, 232, 216),  # 浅玉（收束回响）
)


class VisualChannel(StrEnum):
    """视觉通道严格二分：经典纯 `line.png` 轨 vs 可屏蔽扩展轨。"""

    CLASSIC = "classic"
    EXTENDED = "extended"


class ClassicSceneOp(StrEnum):
    """经典轨（纯 `line.png`、`scaleX=1, scaleY=1`）建筑与编队算子。"""

    PIVOT_RIBBON = "PIVOT_RIBBON"  # 隐藏 PivotRig 驱动的疏朗旋转光带 / 几何切线框（8~32 拍）
    DOMINO_CASCADE = "DOMINO_CASCADE"  # 4~10 线相位错峰多米诺扫幕 / 瀑布波
    PERSPECTIVE_FRAME = "PERSPECTIVE_FRAME"  # 呼吸纵深外框 / 舞台幕墙（8~24 拍）
    AFTERIMAGE_TRAIL = "AFTERIMAGE_TRAIL"  # 跟随主工作线运镜的 3~4 阶淡出残影拖尾
    BLACKOUT_SHUTTER = "BLACKOUT_SHUTTER"  # 高潮前 1~3 拍骤收暗场蓄力 + 重拍爆发
    KINETIC_SWEEP = "KINETIC_SWEEP"  # 增强版 OutCirc(18)/InCubic(9) 瞬态扫线与旋翼
    PARAMETRIC_EXPR = "PARAMETRIC_EXPR"  # AST 沙盒声明式纯数学公式编队（商业 Omni 创新口）
    HUMAN_RAG_CLIP = "HUMAN_RAG_CLIP"  # 550 首人类高分原谱反编译 RAG 片段安全移植


class ExtendedAccentOp(StrEnum):
    """扩展轨（`scaleX / scaleY / color`）专用余光/呼应对称算子。"""

    PERIPHERAL_BEAM_PAIR = "PERIPHERAL_BEAM_PAIR"  # 左右/上下对位呼应渐变短光束
    EDGE_SPECTRUM_TICKS = "EDGE_SPECTRUM_TICKS"  # 侧边/天际线极短频谱刻度脉冲（能量爬升期）
    CORNER_BRACKET_PULSE = "CORNER_BRACKET_PULSE"  # 四角余光有限长折角瞬闪（呼应对称）
    CINEMA_SHUTTER_BREATH = "CINEMA_SHUTTER_BREATH"  # 高潮后间歇休息期极克制电影黑边/微光呼吸
    PERIPHERAL_PARAMETRIC_EXPR = "PERIPHERAL_PARAMETRIC_EXPR"  # 严格限定余光带的公式化扩展光效


class ExtendedPlacementPhase(StrEnum):
    """扩展轨合法出场时机（仅允许高潮后休息段与能量爬升进行段）。"""

    POST_CLIMAX_REST = "POST_CLIMAX_REST"
    RISING_PROGRESSION = "RISING_PROGRESSION"


class TemporalSymmetryMode(StrEnum):
    """扩展轨与编队的时间轴对称呼应模式。"""

    MIRROR_LR = "MIRROR_LR"  # 先左后右（或先右后左）水平镜像呼应
    MIRROR_UD = "MIRROR_UD"  # 先上后下（或先下后上）上下镜像呼应
    ROT_CW_CCW = "ROT_CW_CCW"  # 先顺时针后逆时针旋转呼应
    EXPAND_CONTRACT = "EXPAND_CONTRACT"  # 先外扩后收束呼应
    CALL_RESPONSE = "CALL_RESPONSE"  # 乐句前后拍位对位问答


class PeripheralZone(StrEnum):
    """扩展轨余光驻留走廊（严禁覆盖屏幕中央落键神圣区）。"""

    LEFT_RIGHT_EDGES = "LEFT_RIGHT_EDGES"
    TOP_SKY_MARGIN = "TOP_SKY_MARGIN"
    OUTER_CORNERS = "OUTER_CORNERS"
    TOP_BOTTOM_SHUTTER = "TOP_BOTTOM_SHUTTER"


class WorkStageOverride(StrEnum):
    """按乐段显式覆盖工作线舞台构型（供 Omni 导演与自然语言编辑精准指定）。"""

    AUTO = "AUTO"
    SINGLE_W1 = "SINGLE_W1"
    TOP_BOTTOM = "TOP_BOTTOM"
    CRADLE_V = "CRADLE_V"
    ORTHOGONAL_L = "ORTHOGONAL_L"
    SIDEWALL_DUAL = "SIDEWALL_DUAL"
    SOLO_HANDOFF = "SOLO_HANDOFF"


class ParametricExprSpec(BaseModel):
    """AST 沙盒声明式纯数学公式编队规格（商业 Omni 现场发明新几何装置的受限接口）。

    允许变量：`k`（线索引 `0..N-1`）、`N`（线总数）、`idx_norm`（`k / max(N-1,1)`）、
    `u`（归一化时间 `[0, 1]`）、`beat`（相对拍数）、`energy`（音频能量 `[0, 1]`）、`pi`。
    允许函数：`sin, cos, tan, abs, min, max, pow, sqrt, exp, clamp, lerp, smoothstep, sign`。
    严禁循环、导入、属性访问或任何副作用。
    """

    model_config = ConfigDict(extra="forbid")

    n_lines: int = Field(default=6, ge=2, le=CLASSIC_MAX_LINES_PER_CUE)
    x_expr: str = Field(..., min_length=1, max_length=PARAMETRIC_MAX_EXPR_LEN)
    y_expr: str = Field(..., min_length=1, max_length=PARAMETRIC_MAX_EXPR_LEN)
    rot_expr: str = Field(..., min_length=1, max_length=PARAMETRIC_MAX_EXPR_LEN)
    alpha_expr: str = Field(
        default="145.0 * sin(pi * u)",
        min_length=1,
        max_length=PARAMETRIC_MAX_EXPR_LEN,
    )
    scale_x_expr: str | None = Field(default=None, max_length=PARAMETRIC_MAX_EXPR_LEN)
    scale_y_expr: str | None = Field(default=None, max_length=PARAMETRIC_MAX_EXPR_LEN)
    sample_hz: float = Field(default=8.0, ge=2.0, le=16.0)
    easing_type: int = Field(default=6, ge=1, le=29)
    description: str = Field(default="", max_length=240)


class DecorSceneCue(BaseModel):
    """单条声明式舞台表演指令（经典轨与扩展轨严格分轨校验）。"""

    model_config = ConfigDict(extra="forbid")

    cue_id: str = Field(..., min_length=1, max_length=64)
    channel: VisualChannel
    start_s: float = Field(..., ge=0.0)
    end_s: float = Field(..., gt=0.0)
    section_id: int | None = Field(default=None, ge=0)
    twin_group_id: int = Field(default=-1, ge=-1)

    # 算子二选一（由 channel 硬约束）
    classic_op: ClassicSceneOp | None = None
    extended_op: ExtendedAccentOp | None = None

    # 通用编排参数
    n_lines: int = Field(default=4, ge=1, le=CLASSIC_MAX_LINES_PER_CUE)
    intensity: float = Field(default=0.70, ge=0.05, le=1.0)
    alpha_peak: float = Field(default=155.0, ge=20.0, le=float(RPE_ALPHA_MAX))
    spin_deg: float = Field(default=0.0, ge=-720.0, le=720.0)
    stagger_s: float = Field(default=0.06, ge=0.0, le=0.50)
    easing_in: int = Field(default=18, ge=1, le=29)  # 默认 OutCirc(18)
    easing_out: int = Field(default=9, ge=1, le=29)  # 默认 InCubic(9)
    anchor_x_px: float = Field(
        default=0.0,
        ge=-float(RPE_STAGE_HALF_WIDTH),
        le=float(RPE_STAGE_HALF_WIDTH),
    )
    anchor_y_px: float = Field(
        default=0.0,
        ge=-float(RPE_STAGE_HALF_HEIGHT),
        le=float(RPE_STAGE_HALF_HEIGHT),
    )
    radius_px: float = Field(default=220.0, ge=40.0, le=float(RPE_STAGE_HALF_WIDTH))

    # 扩展轨三大铁律专属字段（仅 channel == EXTENDED 时生效）
    placement_phase: ExtendedPlacementPhase | None = None
    peripheral_zone: PeripheralZone | None = None
    temporal_symmetry: TemporalSymmetryMode = TemporalSymmetryMode.MIRROR_LR
    single_pulse_dur_s: float = Field(
        default=EXTENDED_DEFAULT_PULSE_S,
        ge=0.12,
        le=EXTENDED_MAX_SINGLE_PULSE_S,
    )
    antiphonal_delay_s: float = Field(default=0.50, ge=0.10, le=4.0)
    scale_x: float | None = Field(default=None, gt=0.002, le=1.0)
    scale_y: float | None = Field(default=None, gt=0.1, le=24.0)
    color_rgb: tuple[int, int, int] | None = None
    color_end_rgb: tuple[int, int, int] | None = None

    # 可选公式算子 / RAG 片段绑定
    parametric: ParametricExprSpec | None = None
    rag_motif_id: str | None = Field(default=None, max_length=96)
    extra_params: dict[str, Any] = Field(default_factory=dict)

    def _validate_classic(self) -> None:
        if self.classic_op is None or self.extended_op is not None:
            raise ValueError(f"CLASSIC cue {self.cue_id} 必须且仅能指定 classic_op")
        if self.scale_x is not None or self.scale_y is not None or self.color_rgb is not None:
            raise ValueError(
                f"CLASSIC cue {self.cue_id} 严禁携带 scale_x / scale_y / color_rgb（确保完美纯经典回退）"
            )
        if self.classic_op is ClassicSceneOp.PARAMETRIC_EXPR:
            if self.parametric is None:
                raise ValueError(f"CLASSIC PARAMETRIC_EXPR cue {self.cue_id} 缺少 parametric")
            if self.parametric.scale_x_expr is not None or self.parametric.scale_y_expr is not None:
                raise ValueError(
                    f"CLASSIC PARAMETRIC_EXPR cue {self.cue_id} 严禁使用 scale_x_expr/scale_y_expr"
                )
        if self.classic_op is ClassicSceneOp.HUMAN_RAG_CLIP and not self.rag_motif_id:
            raise ValueError(f"HUMAN_RAG_CLIP cue {self.cue_id} 缺少 rag_motif_id")

    def _validate_extended(self) -> None:
        if self.extended_op is None or self.classic_op is not None:
            raise ValueError(f"EXTENDED cue {self.cue_id} 必须且仅能指定 extended_op")
        if self.placement_phase is None:
            raise ValueError(
                f"EXTENDED cue {self.cue_id} 必须声明 placement_phase (POST_CLIMAX_REST / RISING_PROGRESSION)"
            )
        if self.peripheral_zone is None:
            raise ValueError(
                f"EXTENDED cue {self.cue_id} 必须声明 peripheral_zone（严禁侵占中央落键区）"
            )
        if self.n_lines > EXTENDED_MAX_LINES_PER_CUE:
            raise ValueError(
                f"EXTENDED cue {self.cue_id} n_lines={self.n_lines} 超出余光上限 {EXTENDED_MAX_LINES_PER_CUE}"
            )
        self.alpha_peak = min(self.alpha_peak, EXTENDED_MAX_ALPHA)
        if (
            self.extended_op is ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR
            and self.parametric is None
        ):
            raise ValueError(
                f"EXTENDED PERIPHERAL_PARAMETRIC_EXPR cue {self.cue_id} 缺少 parametric"
            )
        for rgb in (self.color_rgb, self.color_end_rgb):
            if rgb is not None and any(not (0 <= int(c) <= 255) for c in rgb):
                raise ValueError(f"EXTENDED cue {self.cue_id} RGB 越界：{rgb}")

    @model_validator(mode="after")
    def _validate_channel_invariants(self) -> DecorSceneCue:
        if self.end_s <= self.start_s + 0.08:
            raise ValueError(f"cue {self.cue_id}: end_s ({self.end_s}) 必须大于 start_s + 0.08")
        if self.channel is VisualChannel.CLASSIC:
            self._validate_classic()
        else:
            self._validate_extended()
        return self


class RagMotifSummary(BaseModel):
    """人类高分原谱 RAG 表演片段元数据摘要（Track 1 挖掘，Track 2 检索并注入 Omni Prompt）。"""

    model_config = ConfigDict(extra="forbid")

    motif_id: str = Field(..., min_length=1, max_length=96)
    source_chart_id: int
    source_name: str
    source_rating: float = Field(ge=0.0, le=1.0)
    stratum: str = "ranked_gold"
    archetype_hint: StageArchetype = StageArchetype.S2_LAYERED_CAMERA
    duration_beats: float = Field(..., gt=0.0, le=64.0)
    n_lines: int = Field(..., ge=1, le=CLASSIC_MAX_LINES_PER_CUE)
    has_father_rig: bool = False
    has_cascade: bool = False
    max_spin_deg: float = 0.0
    peak_alpha: float = 160.0
    tags: tuple[str, ...] = ()
    semantic_caption: str = Field(default="", max_length=240)


class RagMotifMatch(BaseModel):
    """单次 RAG 检索命中项（支持声学 MERT 召回 + 文本语义召回混合排序）。"""

    model_config = ConfigDict(extra="forbid")

    motif: RagMotifSummary
    score: float
    audio_sim: float = 0.0
    text_sim: float = 0.0
    target_section_id: int | None = None


class ChoreographyDirectorPlan(BaseModel):
    """Route B v3 完整导演演出方案（100% 向下兼容 Phase-1 `GlobalControlSheet`）。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "route_b_v3"
    control_sheet: GlobalControlSheet
    enable_extended: bool = True
    artistic_concept: str = Field(default="", max_length=600)
    user_prompt: str = Field(default="", max_length=1200)
    director_backend: str = Field(default="offline_mert_rag", max_length=96)
    theme_palette: tuple[tuple[int, int, int], ...] = DEFAULT_EXTENDED_PALETTE
    work_mode_overrides: dict[int, WorkStageOverride] = Field(default_factory=dict)
    classic_cues: list[DecorSceneCue] = Field(default_factory=list)
    extended_cues: list[DecorSceneCue] = Field(default_factory=list)
    rag_citations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_plan(self) -> ChoreographyDirectorPlan:
        for cue in self.classic_cues:
            if cue.channel is not VisualChannel.CLASSIC:
                raise ValueError(f"classic_cues 不得混入 EXTENDED cue: {cue.cue_id}")
        for cue in self.extended_cues:
            if cue.channel is not VisualChannel.EXTENDED:
                raise ValueError(f"extended_cues 不得混入 CLASSIC cue: {cue.cue_id}")
        return self

    def without_extended(self) -> ChoreographyDirectorPlan:
        """完美纯经典回退：物理剥离全部扩展轨指令，经典轨与工作线零改动。"""
        return self.model_copy(update={"enable_extended": False, "extended_cues": []})

    def active_extended_cues(self) -> list[DecorSceneCue]:
        """仅在 `enable_extended=True` 时返回扩展轨指令，否则返回空列表。"""
        return list(self.extended_cues) if self.enable_extended else []

    def summary_stats(self) -> dict[str, Any]:
        classic_ops: dict[str, int] = {}
        for c in self.classic_cues:
            k = str(c.classic_op)
            classic_ops[k] = classic_ops.get(k, 0) + 1
        ext_ops: dict[str, int] = {}
        for c in self.active_extended_cues():
            k = str(c.extended_op)
            ext_ops[k] = ext_ops.get(k, 0) + 1
        return {
            "schema_version": self.schema_version,
            "director_backend": self.director_backend,
            "enable_extended": self.enable_extended,
            "n_classic_cues": len(self.classic_cues),
            "n_extended_cues": len(self.active_extended_cues()),
            "classic_op_counts": classic_ops,
            "extended_op_counts": ext_ops,
            "n_work_overrides": len(self.work_mode_overrides),
            "n_rag_citations": len(self.rag_citations),
        }


class PatchOpKind(StrEnum):
    """自然语言交互式编辑支持的原子 Patch 操作类型。"""

    ADD_CUE = "ADD_CUE"
    REMOVE_CUE = "REMOVE_CUE"
    REMOVE_CUES_IN_RANGE = "REMOVE_CUES_IN_RANGE"
    UPDATE_CUE = "UPDATE_CUE"
    SET_EXTENDED_ENABLED = "SET_EXTENDED_ENABLED"
    SET_THEME_PALETTE = "SET_THEME_PALETTE"
    SET_SECTION_ARCHETYPE = "SET_SECTION_ARCHETYPE"
    SET_SECTION_WORK_MODE = "SET_SECTION_WORK_MODE"
    SCALE_CAMERA_ENERGY = "SCALE_CAMERA_ENERGY"
    SCALE_ACCENT_DENSITY = "SCALE_ACCENT_DENSITY"


#: 会改变工作线拓扑（从而需要重跑 Stage-1 GPU 解码）的操作集合；其余操作均支持 CPU <2s 秒级重编！
STAGE1_REDECODE_PATCH_OPS: Final[frozenset[PatchOpKind]] = frozenset(
    {
        PatchOpKind.SET_SECTION_WORK_MODE,
        PatchOpKind.SET_SECTION_ARCHETYPE,
    }
)


class ChoreographyPatchOp(BaseModel):
    """单条可审计、可撤销的编排 Diff 原子操作。"""

    model_config = ConfigDict(extra="forbid")

    op: PatchOpKind
    cue: DecorSceneCue | None = None
    cue_id: str | None = None
    channel: VisualChannel | None = None
    start_s: float | None = Field(default=None, ge=0.0)
    end_s: float | None = Field(default=None, gt=0.0)
    section_id: int | None = Field(default=None, ge=0)
    archetype: StageArchetype | None = None
    work_mode: WorkStageOverride | None = None
    enable_extended: bool | None = None
    scale_factor: float | None = Field(default=None, gt=0.0, le=3.0)
    palette: tuple[tuple[int, int, int], ...] | None = None
    updates: dict[str, Any] = Field(default_factory=dict)


class ChoreographyPatch(BaseModel):
    """自然语言编辑请求编译出的完整结构化 Patch（支持撤销栈与秒级局部重编判别）。"""

    model_config = ConfigDict(extra="forbid")

    instruction: str = Field(..., min_length=1, max_length=1200)
    rationale: str = Field(default="", max_length=600)
    ops: list[ChoreographyPatchOp] = Field(default_factory=list)
    parser_backend: str = Field(default="offline_rule_parser", max_length=64)

    @property
    def requires_stage1_redecode(self) -> bool:
        """仅当修改工作线构型或乐段骨架时才需重跑 Stage-1；纯装饰/扩展/镜头调整零重解码！"""
        return any(item.op in STAGE1_REDECODE_PATCH_OPS for item in self.ops)


__all__ = [
    "CLASSIC_MAX_LINES_PER_CUE",
    "DEFAULT_EXTENDED_PALETTE",
    "EXTENDED_DEFAULT_PULSE_S",
    "EXTENDED_MAX_ALPHA",
    "EXTENDED_MAX_LINES_PER_CUE",
    "EXTENDED_MAX_SINGLE_PULSE_S",
    "PARAMETRIC_MAX_EXPR_LEN",
    "PERIPHERAL_INNER_X_PX",
    "PERIPHERAL_OUTER_X_PX",
    "PERIPHERAL_SKY_Y_MAX_PX",
    "PERIPHERAL_SKY_Y_MIN_PX",
    "PRPR_DEFAULT_LINE_LENGTH_FACTOR",
    "PRPR_LINE_BASE_HALF_LENGTH_PX",
    "STAGE1_REDECODE_PATCH_OPS",
    "ChoreographyDirectorPlan",
    "ChoreographyPatch",
    "ChoreographyPatchOp",
    "ClassicSceneOp",
    "DecorSceneCue",
    "ExtendedAccentOp",
    "ExtendedPlacementPhase",
    "ParametricExprSpec",
    "PatchOpKind",
    "PeripheralZone",
    "RagMotifMatch",
    "RagMotifSummary",
    "TemporalSymmetryMode",
    "VisualChannel",
    "WorkStageOverride",
]
