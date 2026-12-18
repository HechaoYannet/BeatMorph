"""Route B v3 中英双语交互式自然语言 Patch 编辑器（`ChoreoEditSession`）。

核心能力：
1. **秒级局部重编边界**：纯装饰、扩展轨、配色、密度与镜头能量调整均满足
   ``patch.requires_stage1_redecode == False``（音符 100% 冻结、CPU `<2s` 重编）；
   仅当修改工作线构型（`SET_SECTION_WORK_MODE`）或乐段原型（`SET_SECTION_ARCHETYPE`）时
   标记 ``requires_stage1_redecode == True``。
2. **双引擎 Patch 编译**：配置商业/本地 Omni 客户端时走语义 JSON 编译 + 硬不变量清洗；
   离线或未配置 API Key 时走覆盖全类舞台指令的确定性中英双语规则解析器。
3. **纯函数式应用 + 可撤销会话**：``apply_choreography_patch`` 不修改原方案并返回人类可读 Diff；
   ``ChoreoEditSession`` 提供完整 ``undo()`` / ``redo()`` / ``export_diff_summary()`` / JSON 读写。
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from beatmorph.core.contracts import RPE_ALPHA_MAX
from beatmorph.core.logging import get_logger
from beatmorph_liner.route_b.omni_client import (
    OmniClientConfig,
    OmniClientError,
    OmniTransport,
    UnifiedOmniClient,
)
from beatmorph_liner.route_b.omni_director import (
    _parse_raw_cue_dict,
    enforce_control_sheet_invariants,
    resolve_palette_from_text,
)
from beatmorph_liner.route_b.scene_ir import (
    DEFAULT_EXTENDED_PALETTE,
    EXTENDED_MAX_ALPHA,
    EXTENDED_MAX_LINES_PER_CUE,
    EXTENDED_MAX_SINGLE_PULSE_S,
    ChoreographyDirectorPlan,
    ChoreographyPatch,
    ChoreographyPatchOp,
    ClassicSceneOp,
    DecorSceneCue,
    ExtendedAccentOp,
    ExtendedPlacementPhase,
    PatchOpKind,
    PeripheralZone,
    RagMotifMatch,
    TemporalSymmetryMode,
    VisualChannel,
    WorkStageOverride,
)
from beatmorph_liner.route_b.schema import (
    ARCHETYPE_PRIORS,
    DirectorSection,
    GlobalControlSheet,
    StageArchetype,
)

logger = get_logger("liner.route_b.nl_editor")

# ── 正则：双语时间戳与段落范围解析 ────────────────────────────────────────────────
_RE_MMSS_RANGE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\d)(\d{1,2})\s*:\s*(\d{2}(?:\.\d+)?)\s*(?:[~～\-–—]|到|至|\bto\b)\s*"
    r"(\d{1,2})\s*:\s*(\d{2}(?:\.\d+)?)(?!\d)",
    re.IGNORECASE,
)
_RE_SEC_RANGE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:s|sec|秒)?\s*(?:[~～\-–—]|到|至|\bto\b)\s*"
    r"(\d+(?:\.\d+)?)\s*(?:s|sec|秒)(?![a-zA-Z0-9_])",
    re.IGNORECASE,
)
_RE_SINGLE_MMSS: Final[re.Pattern[str]] = re.compile(r"(?<!\d)(\d{1,2}):(\d{2}(?:\.\d+)?)(?!\d)")
_RE_SINGLE_SEC: Final[re.Pattern[str]] = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:s|sec|秒)(?![a-zA-Z0-9_])",
    re.IGNORECASE,
)
_RE_CN_SECTION: Final[re.Pattern[str]] = re.compile(r"第\s*(\d+)\s*段")
_RE_EN_SECTION: Final[re.Pattern[str]] = re.compile(
    r"\b(?:section|sec)\s*#?\s*(\d+)\b",
    re.IGNORECASE,
)
_RE_SCALE_NUM: Final[re.Pattern[str]] = re.compile(
    r"(?:到|为|至|\bby\b|\bto\b|x|\*)\s*(\d+(?:\.\d+)?)\s*(?:倍|x)?",
    re.IGNORECASE,
)

# ── 关键词词典（按优先级从具体到宽泛排序）────────────────────────────────────────
_DISABLE_EXT_WORDS: Final[tuple[str, ...]] = (
    "关闭扩展轨",
    "屏蔽扩展轨",
    "禁用扩展轨",
    "停用扩展轨",
    "去掉扩展轨",
    "移除扩展轨",
    "纯经典模式",
    "纯经典白线",
    "纯经典",
    "纯白线",
    "disable extended",
    "turn off extended",
    "hide extended",
    "no extended",
    "classic only",
    "classic-only",
)
_ENABLE_EXT_WORDS: Final[tuple[str, ...]] = (
    "开启扩展轨",
    "打开扩展轨",
    "启用扩展轨",
    "恢复扩展轨",
    "enable extended",
    "turn on extended",
    "restore extended",
)
_REMOVE_WORDS: Final[tuple[str, ...]] = (
    "删除",
    "清空",
    "移除",
    "清除",
    "去掉",
    "remove",
    "clear",
    "delete",
    "strip",
)
_REPLACE_WORDS: Final[tuple[str, ...]] = ("替换", "换成", "改为用", "replace", "swap")

_WORK_MODE_RULES: Final[tuple[tuple[tuple[str, ...], WorkStageOverride], ...]] = (
    (
        ("天地线", "上下双线", "top_bottom", "top-bottom", "top bottom"),
        WorkStageOverride.TOP_BOTTOM,
    ),
    (
        ("v翼", "v 翼", "v型", "左下右下", "cradle_v", "cradle v", "v-wing"),
        WorkStageOverride.CRADLE_V,
    ),
    (("正交l", "正交 l", "l型", "orthogonal_l", "orthogonal l"), WorkStageOverride.ORTHOGONAL_L),
    (("侧墙", "左右双墙", "sidewall_dual", "sidewall"), WorkStageOverride.SIDEWALL_DUAL),
    (
        ("单线接力", "接力", "solo_handoff", "solo handoff", "handoff"),
        WorkStageOverride.SOLO_HANDOFF,
    ),
    (("单线", "仅主线", "single_w1", "single line", "single-line"), WorkStageOverride.SINGLE_W1),
)

_EXTENDED_OP_RULES: Final[tuple[tuple[tuple[str, ...], ExtendedAccentOp], ...]] = (
    (("频谱", "刻度", "spectrum", "ticks", "tick"), ExtendedAccentOp.EDGE_SPECTRUM_TICKS),
    (("折角", "四角", "corner", "bracket"), ExtendedAccentOp.CORNER_BRACKET_PULSE),
    (("电影黑边", "黑边", "cinema", "shutter breath"), ExtendedAccentOp.CINEMA_SHUTTER_BREATH),
    (
        ("余光", "光束", "呼应", "扩展光效", "渐变线束", "peripheral", "beam", "antiphonal"),
        ExtendedAccentOp.PERIPHERAL_BEAM_PAIR,
    ),
)

_CLASSIC_OP_RULES: Final[tuple[tuple[tuple[str, ...], ClassicSceneOp], ...]] = (
    (
        ("rag", "人类参考", "原谱片段", "人类片段", "human clip", "human motif"),
        ClassicSceneOp.HUMAN_RAG_CLIP,
    ),
    (("多米诺", "瀑布", "扫幕", "domino", "cascade"), ClassicSceneOp.DOMINO_CASCADE),
    (("旋转光带", "枢纽框", "旋转框", "光带", "pivot", "ribbon"), ClassicSceneOp.PIVOT_RIBBON),
    (("残影", "拖尾", "afterimage", "trail"), ClassicSceneOp.AFTERIMAGE_TRAIL),
    (
        ("蓄力黑屏", "黑屏炸场", "黑屏", "骤收", "blackout", "blackout shutter"),
        ClassicSceneOp.BLACKOUT_SHUTTER,
    ),
    (
        ("纵深外框", "舞台外框", "外框", "幕墙", "perspective", "frame"),
        ClassicSceneOp.PERSPECTIVE_FRAME,
    ),
    (("扫线", "旋翼", "sweep", "kinetic"), ClassicSceneOp.KINETIC_SWEEP),
)

_PALETTE_CONTEXT_WORDS: Final[tuple[str, ...]] = (
    "配色",
    "色调",
    "颜色",
    "色板",
    "改成",
    "换成",
    "palette",
    "color",
    "colour",
    "theme",
)

_ACCENT_DOWN_WORDS: Final[tuple[str, ...]] = (
    "更克制",
    "克制一点",
    "减少闪烁",
    "减少装饰",
    "少一点装饰",
    "降低装饰",
    "减少光污染",
    "restrained",
    "less flicker",
    "reduce flicker",
    "less dense",
    "calmer accents",
    "more restrained",
)
_ACCENT_UP_WORDS: Final[tuple[str, ...]] = (
    "增加装饰",
    "更华丽",
    "更丰富",
    "加密装饰",
    "more accents",
    "denser accents",
    "more energetic decor",
)
_CAMERA_UP_WORDS: Final[tuple[str, ...]] = (
    "更动感",
    "加大运镜",
    "增强运镜",
    "镜头更强",
    "镜头更动感",
    "dynamic camera",
    "more camera",
    "increase camera",
    "stronger camera",
)
_CAMERA_DOWN_WORDS: Final[tuple[str, ...]] = (
    "镜头更稳",
    "减小运镜",
    "减弱运镜",
    "平稳镜头",
    "calmer camera",
    "reduce camera",
    "steady camera",
    "less camera",
)


@dataclass(frozen=True, slots=True)
class TimeScope:
    """从自然语言指令中解析出的作用时间区间与乐段上下文。"""

    start_s: float
    end_s: float
    section_ids: tuple[int, ...]
    is_global: bool
    label: str
    explicit_time: bool


def _overlapping_section_ids(
    sheet: GlobalControlSheet,
    start_s: float,
    end_s: float,
) -> tuple[int, ...]:
    ids = [
        sec.section_id
        for sec in sheet.sections
        if min(sec.end_s, end_s) - max(sec.start_s, start_s) > 0.05
    ]
    if ids:
        return tuple(ids)
    mid = 0.5 * (start_s + end_s)
    return (sheet.section_at(mid).section_id,)


def _pick_rest_section(sections: Sequence[DirectorSection]) -> tuple[DirectorSection, str]:
    climax_set = {StageArchetype.S1_SYM_CLIMAX, StageArchetype.S3_KINETIC_BURST}
    calm_set = {StageArchetype.S0_NEGATIVE_SPACE, StageArchetype.S4_FRAMED_CALM}
    for idx in range(1, len(sections)):
        if sections[idx - 1].archetype in climax_set and sections[idx].archetype in calm_set:
            return sections[idx], "post_climax_rest"
    calm = [s for s in sections if s.archetype in calm_set]
    pick = min(calm or sections, key=lambda s: s.camera_energy)
    return pick, "rest"


def _find_named_section(
    sheet: GlobalControlSheet, lowered: str
) -> tuple[DirectorSection, str] | None:
    sections = sheet.sections
    result: tuple[DirectorSection, str] | None = None
    if any(k in lowered for k in ("前奏", "开场", "intro")):
        result = (sections[0], "intro")
    elif any(k in lowered for k in ("结尾", "尾奏", "尾声", "outro")):
        result = (sections[-1], "outro")
    elif any(
        k in lowered for k in ("休息段", "间奏", "间歇", "留白", "rest", "interlude", "break")
    ):
        result = _pick_rest_section(sections)
    elif any(k in lowered for k in ("高潮", "climax", "drop")):
        s1 = [s for s in sections if s.archetype is StageArchetype.S1_SYM_CLIMAX]
        pick = (
            max(s1, key=lambda s: s.accent_density)
            if s1
            else max(sections, key=lambda s: s.camera_energy + s.accent_density)
        )
        result = (pick, "climax")
    elif any(k in lowered for k in ("副歌", "chorus")):
        chorus = [
            s
            for s in sections
            if s.archetype
            in {
                StageArchetype.S1_SYM_CLIMAX,
                StageArchetype.S6_DUAL_CAMERA_DRIVE,
                StageArchetype.S2_LAYERED_CAMERA,
            }
        ]
        pick = (
            max(chorus, key=lambda s: s.camera_energy + s.accent_density)
            if chorus
            else max(sections, key=lambda s: s.camera_energy)
        )
        result = (pick, "chorus")
    elif any(k in lowered for k in ("桥段", "过渡", "蓄力段", "bridge", "buildup")):
        bridges = [s for s in sections if s.archetype is StageArchetype.S5_ANTICIPATION_BRIDGE]
        result = (bridges[0] if bridges else sections[len(sections) // 2], "bridge")
    return result


def _parse_explicit_time_scope(sheet: GlobalControlSheet, instruction: str) -> TimeScope | None:
    dur = float(sheet.duration_s)
    m_mmss = _RE_MMSS_RANGE.search(instruction)
    m_sec = _RE_SEC_RANGE.search(instruction)
    if m_mmss or m_sec:
        if m_mmss:
            raw_a = int(m_mmss.group(1)) * 60.0 + float(m_mmss.group(2))
            raw_b = int(m_mmss.group(3)) * 60.0 + float(m_mmss.group(4))
        else:
            assert m_sec is not None
            raw_a, raw_b = float(m_sec.group(1)), float(m_sec.group(2))
        t0 = max(0.0, min(dur - 0.25, raw_a, raw_b))
        t1 = max(t0 + 0.25, min(dur, max(raw_a, raw_b)))
        return TimeScope(
            start_s=round(t0, 3),
            end_s=round(t1, 3),
            section_ids=_overlapping_section_ids(sheet, t0, t1),
            is_global=False,
            label=f"[{t0:.1f}s, {t1:.1f}s]",
            explicit_time=True,
        )

    m_pt_mmss = _RE_SINGLE_MMSS.search(instruction)
    m_pt_sec = _RE_SINGLE_SEC.search(instruction)
    if not (m_pt_mmss or m_pt_sec):
        return None
    t_pt = (
        int(m_pt_mmss.group(1)) * 60.0 + float(m_pt_mmss.group(2))
        if m_pt_mmss
        else float(m_pt_sec.group(1))  # type: ignore[union-attr]
    )
    t0 = max(0.0, min(dur - 0.5, t_pt))
    sec = sheet.section_at(t0)
    t1 = min(dur, max(t0 + 0.5, min(sec.end_s, t0 + 4.0)))
    if t1 <= t0 + 0.5:
        t1 = min(dur, t0 + 3.0)
    return TimeScope(
        start_s=round(t0, 3),
        end_s=round(t1, 3),
        section_ids=(sec.section_id,),
        is_global=False,
        label=f"@{t0:.1f}s..{t1:.1f}s",
        explicit_time=True,
    )


def _parse_section_scope(sheet: GlobalControlSheet, instruction: str) -> TimeScope | None:
    m_cn = _RE_CN_SECTION.search(instruction)
    if m_cn:
        raw_idx = int(m_cn.group(1))
        idx = max(0, min(len(sheet.sections) - 1, raw_idx - 1 if raw_idx >= 1 else 0))
        sec = sheet.sections[idx]
        return TimeScope(
            start_s=sec.start_s,
            end_s=sec.end_s,
            section_ids=(sec.section_id,),
            is_global=False,
            label=f"section#{sec.section_id}",
            explicit_time=False,
        )

    m_en = _RE_EN_SECTION.search(instruction)
    if m_en:
        idx = max(0, min(len(sheet.sections) - 1, int(m_en.group(1))))
        sec = sheet.sections[idx]
        return TimeScope(
            start_s=sec.start_s,
            end_s=sec.end_s,
            section_ids=(sec.section_id,),
            is_global=False,
            label=f"section#{sec.section_id}",
            explicit_time=False,
        )

    named = _find_named_section(sheet, instruction.lower())
    if named is not None:
        sec, tag = named
        return TimeScope(
            start_s=sec.start_s,
            end_s=sec.end_s,
            section_ids=(sec.section_id,),
            is_global=False,
            label=f"{tag}(sec {sec.section_id})",
            explicit_time=False,
        )
    return None


def resolve_time_scope(plan: ChoreographyDirectorPlan, instruction: str) -> TimeScope:
    """从自然语言指令中提取时间区间、乐段索引或全局作用域。"""
    sheet = plan.control_sheet
    explicit = _parse_explicit_time_scope(sheet, instruction)
    if explicit is not None:
        return explicit
    section_scope = _parse_section_scope(sheet, instruction)
    if section_scope is not None:
        return section_scope
    return TimeScope(
        start_s=0.0,
        end_s=round(float(sheet.duration_s), 3),
        section_ids=tuple(s.section_id for s in sheet.sections),
        is_global=True,
        label="global",
        explicit_time=False,
    )


def _next_unique_cue_id(plan: ChoreographyDirectorPlan, prefix: str) -> str:
    existing = {c.cue_id for c in plan.classic_cues} | {c.cue_id for c in plan.extended_cues}
    if prefix not in existing:
        return prefix[:64]
    idx = 2
    while f"{prefix}_{idx}" in existing:
        idx += 1
    return f"{prefix}_{idx}"[:64]


def _pick_rag_motif_id(
    instruction: str,
    scope: TimeScope,
    plan: ChoreographyDirectorPlan,
    rag_matches: Sequence[RagMotifMatch],
) -> str | None:
    lowered = instruction.lower()
    for match in rag_matches:
        if match.motif.motif_id.lower() in lowered:
            return match.motif.motif_id
    if rag_matches:
        target_secs = set(scope.section_ids)
        targeted = [m for m in rag_matches if m.target_section_id in target_secs]
        if targeted:
            return max(targeted, key=lambda m: m.score).motif.motif_id
        return max(rag_matches, key=lambda m: m.score).motif.motif_id
    if plan.rag_citations:
        return plan.rag_citations[0]
    return None


def _infer_extended_phase(lowered: str, sec: DirectorSection) -> ExtendedPlacementPhase:
    if any(k in lowered for k in ("休息", "间歇", "留白", "静息", "rest", "post_climax", "break")):
        return ExtendedPlacementPhase.POST_CLIMAX_REST
    if any(k in lowered for k in ("爬升", "蓄力", "推进", "过渡", "rising", "buildup")):
        return ExtendedPlacementPhase.RISING_PROGRESSION
    if sec.archetype in {StageArchetype.S0_NEGATIVE_SPACE, StageArchetype.S4_FRAMED_CALM}:
        return ExtendedPlacementPhase.POST_CLIMAX_REST
    return ExtendedPlacementPhase.RISING_PROGRESSION


def _infer_peripheral_zone(lowered: str, ext_op: ExtendedAccentOp) -> PeripheralZone:
    default_zones = {
        ExtendedAccentOp.EDGE_SPECTRUM_TICKS: PeripheralZone.TOP_SKY_MARGIN,
        ExtendedAccentOp.CORNER_BRACKET_PULSE: PeripheralZone.OUTER_CORNERS,
        ExtendedAccentOp.CINEMA_SHUTTER_BREATH: PeripheralZone.TOP_BOTTOM_SHUTTER,
    }
    if any(k in lowered for k in ("顶部", "天际", "上方", "sky", "top")):
        return PeripheralZone.TOP_SKY_MARGIN
    if any(k in lowered for k in ("四角", "角落", "corner")):
        return PeripheralZone.OUTER_CORNERS
    if any(k in lowered for k in ("上下黑边", "电影黑边", "黑边", "shutter")):
        return PeripheralZone.TOP_BOTTOM_SHUTTER
    return default_zones.get(ext_op, PeripheralZone.LEFT_RIGHT_EDGES)


def _infer_temporal_symmetry(lowered: str, ext_op: ExtendedAccentOp) -> TemporalSymmetryMode:
    if any(k in lowered for k in ("上下", "mirror_ud", "vertical")):
        return TemporalSymmetryMode.MIRROR_UD
    if any(k in lowered for k in ("旋转", "顺逆", "rot_cw", "spin")):
        return TemporalSymmetryMode.ROT_CW_CCW
    if any(k in lowered for k in ("外扩", "收束", "expand", "contract")):
        return TemporalSymmetryMode.EXPAND_CONTRACT
    if any(k in lowered for k in ("问答", "对位", "call", "response")):
        return TemporalSymmetryMode.CALL_RESPONSE
    if ext_op is ExtendedAccentOp.CINEMA_SHUTTER_BREATH:
        return TemporalSymmetryMode.MIRROR_UD
    return TemporalSymmetryMode.MIRROR_LR


def _build_extended_cue_from_instruction(
    instruction: str,
    scope: TimeScope,
    plan: ChoreographyDirectorPlan,
    ext_op: ExtendedAccentOp,
) -> DecorSceneCue:
    lowered = instruction.lower()
    sec = plan.control_sheet.section_at(0.5 * (scope.start_s + scope.end_s))
    phase = _infer_extended_phase(lowered, sec)
    zone = _infer_peripheral_zone(lowered, ext_op)
    sym = _infer_temporal_symmetry(lowered, ext_op)

    _pname, resolved_palette = resolve_palette_from_text(instruction, default=plan.theme_palette)
    palette = resolved_palette or DEFAULT_EXTENDED_PALETTE

    pulse_s = 0.55 if ext_op is ExtendedAccentOp.PERIPHERAL_BEAM_PAIR else 0.45
    if ext_op is ExtendedAccentOp.CINEMA_SHUTTER_BREATH:
        pulse_s = 0.62

    t0 = scope.start_s
    t1 = min(scope.end_s, t0 + 6.0)
    if t1 <= t0 + 0.25:
        t1 = min(float(plan.control_sheet.duration_s), t0 + 2.0)

    cue_id = _next_unique_cue_id(plan, f"nl_ext_{ext_op.value.lower()}")
    return DecorSceneCue(
        cue_id=cue_id,
        channel=VisualChannel.EXTENDED,
        start_s=round(t0, 3),
        end_s=round(t1, 3),
        section_id=sec.section_id,
        twin_group_id=sec.twin_group_id,
        extended_op=ext_op,
        n_lines=4,
        intensity=0.72,
        alpha_peak=round(min(EXTENDED_MAX_ALPHA, 165.0), 2),
        placement_phase=phase,
        peripheral_zone=zone,
        temporal_symmetry=sym,
        single_pulse_dur_s=pulse_s,
        antiphonal_delay_s=0.55,
        scale_x=0.06,
        scale_y=2.4,
        color_rgb=palette[0],
        color_end_rgb=palette[1 % len(palette)],
    )


def _build_classic_cue_from_instruction(
    instruction: str,
    scope: TimeScope,
    plan: ChoreographyDirectorPlan,
    classic_op: ClassicSceneOp,
    rag_matches: Sequence[RagMotifMatch],
) -> DecorSceneCue:
    sec = plan.control_sheet.section_at(0.5 * (scope.start_s + scope.end_s))
    rag_id: str | None = None
    actual_op = classic_op
    if classic_op is ClassicSceneOp.HUMAN_RAG_CLIP:
        rag_id = _pick_rag_motif_id(instruction, scope, plan, rag_matches)
        if rag_id is None:
            actual_op = ClassicSceneOp.PIVOT_RIBBON

    n_lines = (
        8
        if actual_op is ClassicSceneOp.DOMINO_CASCADE
        else (6 if actual_op is ClassicSceneOp.PIVOT_RIBBON else 4)
    )
    spin_deg = (
        90.0
        if actual_op is ClassicSceneOp.PIVOT_RIBBON
        else (45.0 if actual_op is ClassicSceneOp.DOMINO_CASCADE else 0.0)
    )
    cue_id = _next_unique_cue_id(plan, f"nl_cls_{actual_op.value.lower()}")
    return DecorSceneCue(
        cue_id=cue_id,
        channel=VisualChannel.CLASSIC,
        start_s=scope.start_s,
        end_s=scope.end_s,
        section_id=sec.section_id,
        twin_group_id=sec.twin_group_id,
        classic_op=actual_op,
        n_lines=n_lines,
        intensity=0.80,
        alpha_peak=175.0,
        spin_deg=spin_deg,
        stagger_s=0.08 if actual_op is ClassicSceneOp.DOMINO_CASCADE else 0.05,
        rag_motif_id=rag_id,
    )


def _detect_channel_filter(lowered: str) -> VisualChannel | None:
    has_ext = any(k in lowered for k in ("扩展", "余光", "光束", "extended", "peripheral"))
    has_cls = any(k in lowered for k in ("经典", "白线", "classic"))
    if has_ext and not has_cls:
        return VisualChannel.EXTENDED
    if has_cls and not has_ext:
        return VisualChannel.CLASSIC
    return None


def _extract_scale_factor(instruction: str, default: float) -> float:
    m = _RE_SCALE_NUM.search(instruction)
    if not m:
        return default
    val = float(m.group(1))
    return round(float(np.clip(val, 0.15, 2.5)), 3)


def _match_work_mode(lowered: str) -> WorkStageOverride | None:
    for keywords, mode in _WORK_MODE_RULES:
        if any(kw in lowered for kw in keywords):
            return mode
    return None


def _match_extended_op(lowered: str) -> ExtendedAccentOp | None:
    for keywords, op in _EXTENDED_OP_RULES:
        if any(kw in lowered for kw in keywords):
            return op
    return None


def _match_classic_op(lowered: str) -> ClassicSceneOp | None:
    for keywords, op in _CLASSIC_OP_RULES:
        if any(kw in lowered for kw in keywords):
            return op
    return None


def _append_topology_ops(
    lowered: str,
    scope: TimeScope,
    ops: list[ChoreographyPatchOp],
    reasons: list[str],
) -> None:
    work_mode = _match_work_mode(lowered)
    if work_mode is not None:
        for sec_id in scope.section_ids:
            ops.append(
                ChoreographyPatchOp(
                    op=PatchOpKind.SET_SECTION_WORK_MODE,
                    section_id=sec_id,
                    work_mode=work_mode,
                ),
            )
        reasons.append(
            f"Override working-line topology to {work_mode.value} on sections {list(scope.section_ids)}",
        )
    for arch in StageArchetype:
        if arch.value.lower() in lowered:
            for sec_id in scope.section_ids:
                ops.append(
                    ChoreographyPatchOp(
                        op=PatchOpKind.SET_SECTION_ARCHETYPE,
                        section_id=sec_id,
                        archetype=arch,
                    ),
                )
            reasons.append(f"Set section archetype to {arch.value} on {list(scope.section_ids)}")
            break


def _append_cue_ops(
    plan: ChoreographyDirectorPlan,
    text: str,
    lowered: str,
    scope: TimeScope,
    *,
    rag_matches: Sequence[RagMotifMatch],
    disables_ext: bool,
    ops: list[ChoreographyPatchOp],
    reasons: list[str],
) -> None:
    is_remove = any(kw in lowered for kw in _REMOVE_WORDS) and not disables_ext
    if is_remove:
        ch_filter = _detect_channel_filter(lowered)
        ops.append(
            ChoreographyPatchOp(
                op=PatchOpKind.REMOVE_CUES_IN_RANGE,
                channel=ch_filter,
                start_s=scope.start_s,
                end_s=scope.end_s,
            ),
        )
        reasons.append(
            f"Remove cues in {scope.label} (channel={ch_filter.value if ch_filter else 'all'})",
        )
        return

    ext_op = _match_extended_op(lowered)
    if ext_op is not None and not disables_ext:
        cue = _build_extended_cue_from_instruction(text, scope, plan, ext_op)
        ops.append(ChoreographyPatchOp(op=PatchOpKind.ADD_CUE, cue=cue))
        reasons.append(
            f"Add EXTENDED {ext_op.value} ({cue.peripheral_zone}, {cue.temporal_symmetry}) in {scope.label}",
        )

    classic_op = _match_classic_op(lowered)
    if classic_op is not None:
        if any(kw in lowered for kw in _REPLACE_WORDS):
            ops.append(
                ChoreographyPatchOp(
                    op=PatchOpKind.REMOVE_CUES_IN_RANGE,
                    channel=VisualChannel.CLASSIC,
                    start_s=scope.start_s,
                    end_s=scope.end_s,
                ),
            )
            reasons.append(f"Clear existing CLASSIC cues in {scope.label} before replacement")
        cue = _build_classic_cue_from_instruction(text, scope, plan, classic_op, rag_matches)
        ops.append(ChoreographyPatchOp(op=PatchOpKind.ADD_CUE, cue=cue))
        reasons.append(f"Add CLASSIC {cue.classic_op} in {scope.label}")


def _append_energy_scale_ops(
    text: str,
    lowered: str,
    scope: TimeScope,
    ops: list[ChoreographyPatchOp],
    reasons: list[str],
) -> None:
    scale_kwargs: dict[str, Any] = (
        {} if scope.is_global else {"start_s": scope.start_s, "end_s": scope.end_s}
    )
    if any(kw in lowered for kw in _ACCENT_DOWN_WORDS):
        factor = _extract_scale_factor(text, 0.70)
        ops.append(
            ChoreographyPatchOp(
                op=PatchOpKind.SCALE_ACCENT_DENSITY, scale_factor=factor, **scale_kwargs
            ),
        )
        reasons.append(f"Scale accent density by {factor} ({scope.label})")
    elif any(kw in lowered for kw in _ACCENT_UP_WORDS):
        factor = _extract_scale_factor(text, 1.30)
        ops.append(
            ChoreographyPatchOp(
                op=PatchOpKind.SCALE_ACCENT_DENSITY, scale_factor=factor, **scale_kwargs
            ),
        )
        reasons.append(f"Scale accent density by {factor} ({scope.label})")

    if any(kw in lowered for kw in _CAMERA_UP_WORDS):
        factor = _extract_scale_factor(text, 1.25)
        ops.append(
            ChoreographyPatchOp(
                op=PatchOpKind.SCALE_CAMERA_ENERGY, scale_factor=factor, **scale_kwargs
            ),
        )
        reasons.append(f"Scale camera energy by {factor} ({scope.label})")
    elif any(kw in lowered for kw in _CAMERA_DOWN_WORDS):
        factor = _extract_scale_factor(text, 0.75)
        ops.append(
            ChoreographyPatchOp(
                op=PatchOpKind.SCALE_CAMERA_ENERGY, scale_factor=factor, **scale_kwargs
            ),
        )
        reasons.append(f"Scale camera energy by {factor} ({scope.label})")


def _parse_offline_rule_patch(
    plan: ChoreographyDirectorPlan,
    instruction: str,
    *,
    rag_matches: Sequence[RagMotifMatch] = (),
) -> ChoreographyPatch:
    """中英双语确定性规则 Patch 编译器（覆盖 10 大原子操作，零网络依赖）。"""
    text = instruction.strip()
    lowered = text.lower()
    scope = resolve_time_scope(plan, text)
    ops: list[ChoreographyPatchOp] = []
    reasons: list[str] = []

    disables_ext = any(kw in lowered for kw in _DISABLE_EXT_WORDS)
    if disables_ext:
        ops.append(ChoreographyPatchOp(op=PatchOpKind.SET_EXTENDED_ENABLED, enable_extended=False))
        reasons.append("Disable extended track (pure classic fallback)")
    elif any(kw in lowered for kw in _ENABLE_EXT_WORDS):
        ops.append(ChoreographyPatchOp(op=PatchOpKind.SET_EXTENDED_ENABLED, enable_extended=True))
        reasons.append("Enable extended track")

    palette_name, palette_rgb = resolve_palette_from_text(text)
    if palette_name is not None and (
        any(k in lowered for k in _PALETTE_CONTEXT_WORDS)
        or "扩展" in lowered
        or "extended" in lowered
    ):
        ops.append(ChoreographyPatchOp(op=PatchOpKind.SET_THEME_PALETTE, palette=palette_rgb))
        reasons.append(f"Switch extended theme palette to {palette_name}")

    _append_topology_ops(lowered, scope, ops, reasons)
    _append_cue_ops(
        plan,
        text,
        lowered,
        scope,
        rag_matches=rag_matches,
        disables_ext=disables_ext,
        ops=ops,
        reasons=reasons,
    )
    _append_energy_scale_ops(text, lowered, scope, ops, reasons)

    return ChoreographyPatch(
        instruction=text[:1200],
        rationale="; ".join(reasons) if reasons else "No structured edit matched instruction",
        ops=ops,
        parser_backend="offline_rule_parser",
    )


def _build_nl_patch_prompt(
    plan: ChoreographyDirectorPlan,
    instruction: str,
    rag_matches: Sequence[RagMotifMatch],
) -> tuple[str, str]:
    system_prompt = (
        "You are a precision Route B v3 Phigros Choreography Patch Compiler. "
        "Translate the user's editing instruction into a single valid JSON object matching:\n"
        '{"rationale": "...", "ops": [{"op": "<PatchOpKind>", ...}]}\n'
        "Allowed op kinds: ADD_CUE, REMOVE_CUE, REMOVE_CUES_IN_RANGE, UPDATE_CUE, "
        "SET_EXTENDED_ENABLED, SET_THEME_PALETTE, SET_SECTION_ARCHETYPE, "
        "SET_SECTION_WORK_MODE, SCALE_CAMERA_ENERGY, SCALE_ACCENT_DENSITY.\n"
        "HARD RULES:\n"
        "- CLASSIC cues MUST NOT set scale_x, scale_y, or color_rgb.\n"
        f"- EXTENDED cues MUST set placement_phase (POST_CLIMAX_REST|RISING_PROGRESSION), "
        f"peripheral_zone (LEFT_RIGHT_EDGES|TOP_SKY_MARGIN|OUTER_CORNERS|TOP_BOTTOM_SHUTTER), "
        f"temporal_symmetry, and single_pulse_dur_s <= {EXTENDED_MAX_SINGLE_PULSE_S}.\n"
        "- Do NOT emit SET_SECTION_WORK_MODE or SET_SECTION_ARCHETYPE unless the user "
        "explicitly changes working-line topology or section archetype."
    )
    secs = [
        f"  sec {s.section_id}: [{s.start_s:.1f}s, {s.end_s:.1f}s] {s.archetype.value}"
        for s in plan.control_sheet.sections
    ]
    cues = [
        f"  {c.cue_id} ({c.channel.value}, {c.classic_op or c.extended_op}, "
        f"[{c.start_s:.1f}s, {c.end_s:.1f}s])"
        for c in (*plan.classic_cues[:12], *plan.extended_cues[:8])
    ]
    rags = [
        f"  {m.motif.motif_id}: {m.motif.source_name} ({m.motif.semantic_caption})"
        for m in rag_matches[:6]
    ]
    user_prompt = (
        f"Duration: {plan.control_sheet.duration_s:.2f}s | enable_extended={plan.enable_extended}\n"
        "Sections:\n"
        + "\n".join(secs)
        + "\nCurrent cues:\n"
        + ("\n".join(cues) if cues else "  (none)")
        + "\nAvailable RAG motifs:\n"
        + ("\n".join(rags) if rags else "  (none)")
        + f"\n\nUser edit instruction: {instruction}"
    )
    return system_prompt, user_prompt


def _parse_llm_add_cue(
    raw: dict[str, Any],
    plan: ChoreographyDirectorPlan,
    idx: int,
    allowed_rag_ids: set[str] | None,
) -> ChoreographyPatchOp | None:
    raw_cue = raw.get("cue")
    if not isinstance(raw_cue, dict):
        return None
    ch = VisualChannel(str(raw_cue.get("channel", VisualChannel.CLASSIC.value)))
    cue = _parse_raw_cue_dict(
        raw_cue,
        expected_channel=ch,
        idx=idx,
        fallback_palette=plan.theme_palette,
    )
    if cue is None:
        return None
    if (
        cue.classic_op is ClassicSceneOp.HUMAN_RAG_CLIP
        and allowed_rag_ids is not None
        and cue.rag_motif_id not in allowed_rag_ids
    ):
        return None
    return ChoreographyPatchOp(op=PatchOpKind.ADD_CUE, cue=cue)


def _parse_llm_palette_op(raw: dict[str, Any]) -> ChoreographyPatchOp | None:
    raw_pal = raw.get("palette")
    if not isinstance(raw_pal, list) or not raw_pal:
        return None
    pal = tuple(
        (
            max(0, min(255, int(rgb[0]))),
            max(0, min(255, int(rgb[1]))),
            max(0, min(255, int(rgb[2]))),
        )
        for rgb in raw_pal
        if isinstance(rgb, (list, tuple)) and len(rgb) == 3
    )
    return ChoreographyPatchOp(op=PatchOpKind.SET_THEME_PALETTE, palette=pal) if pal else None


def _parse_llm_cue_mutation_op(
    op_kind: PatchOpKind,
    raw: dict[str, Any],
    plan: ChoreographyDirectorPlan,
) -> ChoreographyPatchOp | None:
    if op_kind is PatchOpKind.REMOVE_CUE:
        cid = str(raw.get("cue_id") or "").strip()
        return ChoreographyPatchOp(op=op_kind, cue_id=cid) if cid else None
    if op_kind is PatchOpKind.REMOVE_CUES_IN_RANGE:
        ch_val = raw.get("channel")
        return ChoreographyPatchOp(
            op=op_kind,
            channel=VisualChannel(str(ch_val)) if ch_val else None,
            start_s=max(0.0, float(raw.get("start_s", 0.0))),
            end_s=max(0.1, float(raw.get("end_s", plan.control_sheet.duration_s))),
        )
    cid = str(raw.get("cue_id") or "").strip()
    upd = raw.get("updates")
    if not cid or not isinstance(upd, dict):
        return None
    return ChoreographyPatchOp(op=op_kind, cue_id=cid, updates=dict(upd))


def _parse_llm_section_or_scale_op(
    op_kind: PatchOpKind,
    raw: dict[str, Any],
) -> ChoreographyPatchOp | None:
    if op_kind is PatchOpKind.SET_SECTION_WORK_MODE:
        return ChoreographyPatchOp(
            op=op_kind,
            section_id=max(0, int(raw["section_id"])),
            work_mode=WorkStageOverride(str(raw["work_mode"])),
        )
    if op_kind is PatchOpKind.SET_SECTION_ARCHETYPE:
        return ChoreographyPatchOp(
            op=op_kind,
            section_id=max(0, int(raw["section_id"])),
            archetype=StageArchetype(str(raw["archetype"])),
        )
    factor = float(np.clip(float(raw.get("scale_factor", 1.0)), 0.1, 3.0))
    return ChoreographyPatchOp(
        op=op_kind,
        scale_factor=round(factor, 3),
        section_id=int(raw["section_id"]) if raw.get("section_id") is not None else None,
        start_s=float(raw["start_s"]) if raw.get("start_s") is not None else None,
        end_s=float(raw["end_s"]) if raw.get("end_s") is not None else None,
    )


def _parse_llm_patch_op(
    raw: dict[str, Any],
    plan: ChoreographyDirectorPlan,
    idx: int,
    allowed_rag_ids: set[str] | None,
) -> ChoreographyPatchOp | None:
    if not isinstance(raw, dict) or "op" not in raw:
        return None
    result: ChoreographyPatchOp | None = None
    try:
        op_kind = PatchOpKind(str(raw["op"]))
        if op_kind is PatchOpKind.ADD_CUE:
            result = _parse_llm_add_cue(raw, plan, idx, allowed_rag_ids)
        elif op_kind in {
            PatchOpKind.REMOVE_CUE,
            PatchOpKind.REMOVE_CUES_IN_RANGE,
            PatchOpKind.UPDATE_CUE,
        }:
            result = _parse_llm_cue_mutation_op(op_kind, raw, plan)
        elif op_kind is PatchOpKind.SET_EXTENDED_ENABLED:
            result = ChoreographyPatchOp(
                op=op_kind,
                enable_extended=bool(raw.get("enable_extended", True)),
            )
        elif op_kind is PatchOpKind.SET_THEME_PALETTE:
            result = _parse_llm_palette_op(raw)
        else:
            result = _parse_llm_section_or_scale_op(op_kind, raw)
    except (KeyError, TypeError, ValueError):
        return None
    return result


def parse_nl_edit_to_patch(
    plan: ChoreographyDirectorPlan,
    instruction: str,
    *,
    rag_matches: Sequence[RagMotifMatch] = (),
    client_config: OmniClientConfig | None = None,
    transport: OmniTransport | None = None,
) -> ChoreographyPatch:
    """将中英文自然语言编辑指令编译为结构化 ``ChoreographyPatch``。

    - 若提供 live ``client_config``，优先使用 ``UnifiedOmniClient`` 语义编译并做硬不变量清洗；
    - 离线或远程调用失败（``strict=False``）时平滑降级到覆盖全部 10 类操作的双语规则编译器。
    """
    cleaned = instruction.strip()
    if not cleaned:
        raise ValueError("自然语言编辑指令不能为空")

    if client_config is None or not client_config.is_live:
        return _parse_offline_rule_patch(plan, cleaned, rag_matches=rag_matches)

    sys_prompt, user_prompt = _build_nl_patch_prompt(plan, cleaned, rag_matches)
    client = UnifiedOmniClient(client_config, transport=transport)
    try:
        result = client.complete_json(sys_prompt, user_prompt)
        raw_ops = result.data.get("ops", [])
        if not isinstance(raw_ops, list):
            raise ValueError("LLM Patch 响应缺少列表字段 ops")
        allowed_rag_ids = (
            {m.motif.motif_id for m in rag_matches} | set(plan.rag_citations)
            if (rag_matches or plan.rag_citations)
            else None
        )
        ops = [
            parsed
            for idx, item in enumerate(raw_ops)
            if (parsed := _parse_llm_patch_op(item, plan, idx, allowed_rag_ids)) is not None
        ]
        if not ops and raw_ops:
            raise ValueError("LLM 返回的 ops 经安全校验后无合法操作")
        return ChoreographyPatch(
            instruction=cleaned[:1200],
            rationale=str(result.data.get("rationale", ""))[:600],
            ops=ops,
            parser_backend=f"{client_config.provider.value}:{client_config.resolved_model()}",
        )
    except (OmniClientError, ValueError, TypeError) as exc:
        if client_config.strict:
            raise RuntimeError(f"Omni 自然语言 Patch 编译失败：{exc}") from exc
        logger.warning(
            "nl_patch_omni_fallback",
            extra={"provider": client_config.provider.value, "error": str(exc)},
        )
        return _parse_offline_rule_patch(plan, cleaned, rag_matches=rag_matches)


def _section_matches_op(sec: DirectorSection, op: ChoreographyPatchOp) -> bool:
    if op.section_id is not None:
        return sec.section_id == op.section_id
    if op.start_s is not None and op.end_s is not None:
        return min(sec.end_s, op.end_s) - max(sec.start_s, op.start_s) > 0.05
    return True


def _cue_overlaps_range(cue: DecorSceneCue, start_s: float, end_s: float) -> bool:
    return min(cue.end_s, end_s) - max(cue.start_s, start_s) > 0.05


def _apply_update_cue(
    cues: list[DecorSceneCue],
    cue_id: str,
    updates: dict[str, Any],
) -> tuple[list[DecorSceneCue], bool]:
    out: list[DecorSceneCue] = []
    updated = False
    for cue in cues:
        if cue.cue_id != cue_id:
            out.append(cue)
            continue
        payload = cue.model_dump()
        for key, val in updates.items():
            if key in payload and key not in {"cue_id", "channel"}:
                payload[key] = val
        if cue.channel is VisualChannel.EXTENDED and "single_pulse_dur_s" in payload:
            payload["single_pulse_dur_s"] = min(
                EXTENDED_MAX_SINGLE_PULSE_S,
                max(0.12, float(payload["single_pulse_dur_s"])),
            )
            payload["n_lines"] = min(EXTENDED_MAX_LINES_PER_CUE, max(1, int(payload["n_lines"])))
            payload["alpha_peak"] = min(EXTENDED_MAX_ALPHA, max(20.0, float(payload["alpha_peak"])))
        else:
            payload["alpha_peak"] = min(
                float(RPE_ALPHA_MAX), max(20.0, float(payload["alpha_peak"]))
            )
        out.append(DecorSceneCue.model_validate(payload))
        updated = True
    return out, updated


def _apply_scale_sections(
    sections: list[DirectorSection],
    op: ChoreographyPatchOp,
    *,
    field: str,
) -> tuple[list[DirectorSection], int]:
    factor = float(op.scale_factor if op.scale_factor is not None else 1.0)
    updated_count = 0
    out: list[DirectorSection] = []
    for sec in sections:
        if _section_matches_op(sec, op):
            cur = float(getattr(sec, field))
            new_val = round(float(np.clip(cur * factor, 0.0, 1.0)), 4)
            out.append(sec.model_copy(update={field: new_val}))
            updated_count += 1
        else:
            out.append(sec)
    return out, updated_count


def _apply_op_add_cue(state: dict[str, Any], op: ChoreographyPatchOp) -> str:
    if op.cue is None:
        return "! ADD_CUE skipped missing cue"
    cue = op.cue
    existing_ids = {c.cue_id for c in state["classic_cues"]} | {
        c.cue_id for c in state["extended_cues"]
    }
    if cue.cue_id in existing_ids:
        idx = 2
        while f"{cue.cue_id}_{idx}" in existing_ids:
            idx += 1
        cue = cue.model_copy(update={"cue_id": f"{cue.cue_id}_{idx}"[:64]})
    if cue.channel is VisualChannel.CLASSIC:
        state["classic_cues"].append(cue)
        if cue.rag_motif_id and cue.rag_motif_id not in state["rag_citations"]:
            state["rag_citations"].append(cue.rag_motif_id)
        return f"+ CLASSIC {cue.classic_op} ({cue.cue_id}) [{cue.start_s:.1f}s, {cue.end_s:.1f}s]"
    state["extended_cues"].append(cue)
    return (
        f"+ EXTENDED {cue.extended_op} ({cue.cue_id}) [{cue.start_s:.1f}s, {cue.end_s:.1f}s] "
        f"zone={cue.peripheral_zone} sym={cue.temporal_symmetry} pulse={cue.single_pulse_dur_s}s"
    )


def _apply_op_remove_range(state: dict[str, Any], op: ChoreographyPatchOp) -> str:
    t0 = float(op.start_s if op.start_s is not None else 0.0)
    t1 = float(op.end_s if op.end_s is not None else state["duration_s"])
    removed = 0
    if op.channel in {None, VisualChannel.CLASSIC}:
        kept = [c for c in state["classic_cues"] if not _cue_overlaps_range(c, t0, t1)]
        removed += len(state["classic_cues"]) - len(kept)
        state["classic_cues"] = kept
    if op.channel in {None, VisualChannel.EXTENDED}:
        kept = [c for c in state["extended_cues"] if not _cue_overlaps_range(c, t0, t1)]
        removed += len(state["extended_cues"]) - len(kept)
        state["extended_cues"] = kept
    ch_label = op.channel.value if op.channel is not None else "all"
    return f"- REMOVE_CUES_IN_RANGE [{t0:.1f}s, {t1:.1f}s] channel={ch_label} (removed={removed})"


def _apply_op_cue_by_id(state: dict[str, Any], op: ChoreographyPatchOp) -> str:
    if not op.cue_id:
        return f"! {op.op.value} skipped missing cue_id"
    if op.op is PatchOpKind.REMOVE_CUE:
        before = len(state["classic_cues"]) + len(state["extended_cues"])
        state["classic_cues"] = [c for c in state["classic_cues"] if c.cue_id != op.cue_id]
        state["extended_cues"] = [c for c in state["extended_cues"] if c.cue_id != op.cue_id]
        removed = before - (len(state["classic_cues"]) + len(state["extended_cues"]))
        return f"- REMOVE_CUE {op.cue_id} (removed={removed})"
    state["classic_cues"], hit_c = _apply_update_cue(state["classic_cues"], op.cue_id, op.updates)
    state["extended_cues"], hit_e = _apply_update_cue(state["extended_cues"], op.cue_id, op.updates)
    return f"~ UPDATE_CUE {op.cue_id} fields={sorted(op.updates)} (matched={hit_c or hit_e})"


def _apply_op_extended_or_palette(state: dict[str, Any], op: ChoreographyPatchOp) -> str:
    if op.op is PatchOpKind.SET_EXTENDED_ENABLED and op.enable_extended is not None:
        state["enable_extended"] = bool(op.enable_extended)
        return f"~ SET_EXTENDED_ENABLED -> {state['enable_extended']}"
    if op.op is PatchOpKind.SET_THEME_PALETTE and op.palette:
        palette = tuple(op.palette)
        state["theme_palette"] = palette
        recolored = [
            cue.model_copy(
                update={
                    "color_rgb": palette[idx % len(palette)],
                    "color_end_rgb": palette[(idx + 1) % len(palette)],
                },
            )
            for idx, cue in enumerate(state["extended_cues"])
        ]
        state["extended_cues"] = recolored
        return (
            f"~ SET_THEME_PALETTE ({len(palette)} colors; recolored {len(recolored)} extended cues)"
        )
    return f"! {op.op.value} skipped missing payload"


def _apply_op_section_topology(state: dict[str, Any], op: ChoreographyPatchOp) -> str:
    if op.section_id is None or not (0 <= op.section_id < len(state["sections"])):
        return f"! {op.op.value} skipped invalid sec={op.section_id}"
    if op.op is PatchOpKind.SET_SECTION_WORK_MODE and op.work_mode is not None:
        if op.work_mode is WorkStageOverride.AUTO:
            state["work_mode_overrides"].pop(op.section_id, None)
        else:
            state["work_mode_overrides"][op.section_id] = op.work_mode
        return (
            f"* SET_SECTION_WORK_MODE sec={op.section_id} -> {op.work_mode.value} "
            "[requires_stage1_redecode]"
        )
    if op.op is PatchOpKind.SET_SECTION_ARCHETYPE and op.archetype is not None:
        sec = state["sections"][op.section_id]
        prior = ARCHETYPE_PRIORS[op.archetype]
        state["sections"][op.section_id] = sec.model_copy(
            update={
                "archetype": op.archetype,
                "camera_energy": prior.camera_energy,
                "accent_density": prior.accent_density,
                "clutter_cap": prior.clutter_cap,
                "readability_floor": prior.readability_floor,
                "target_active_lines": prior.target_active_lines,
            },
        )
        state["archetype_edited"] = True
        return (
            f"* SET_SECTION_ARCHETYPE sec={op.section_id} -> {op.archetype.value} "
            "[requires_stage1_redecode]"
        )
    return f"! {op.op.value} skipped missing mode/archetype"


def _apply_op_scale(state: dict[str, Any], op: ChoreographyPatchOp) -> str:
    if op.op is PatchOpKind.SCALE_CAMERA_ENERGY:
        state["sections"], count = _apply_scale_sections(
            state["sections"], op, field="camera_energy"
        )
        return f"~ SCALE_CAMERA_ENERGY x{op.scale_factor} (sections={count})"
    factor = float(op.scale_factor if op.scale_factor is not None else 1.0)
    state["sections"], count = _apply_scale_sections(state["sections"], op, field="accent_density")
    t0 = float(op.start_s if op.start_s is not None else 0.0)
    t1 = float(op.end_s if op.end_s is not None else state["duration_s"])
    for list_key in ("classic_cues", "extended_cues"):
        state[list_key] = [
            cue.model_copy(
                update={"intensity": round(float(np.clip(cue.intensity * factor, 0.05, 1.0)), 4)}
            )
            if (op.start_s is None or _cue_overlaps_range(cue, t0, t1))
            else cue
            for cue in state[list_key]
        ]
    return f"~ SCALE_ACCENT_DENSITY x{factor} (sections={count})"


def _apply_single_op(state: dict[str, Any], op: ChoreographyPatchOp) -> str:
    """在可变局部状态上分发执行单条原子 Patch 操作，返回可读 Diff 描述。"""
    kind = op.op
    if kind is PatchOpKind.ADD_CUE:
        return _apply_op_add_cue(state, op)
    if kind is PatchOpKind.REMOVE_CUES_IN_RANGE:
        return _apply_op_remove_range(state, op)
    if kind in {PatchOpKind.REMOVE_CUE, PatchOpKind.UPDATE_CUE}:
        return _apply_op_cue_by_id(state, op)
    if kind in {PatchOpKind.SET_EXTENDED_ENABLED, PatchOpKind.SET_THEME_PALETTE}:
        return _apply_op_extended_or_palette(state, op)
    if kind in {PatchOpKind.SET_SECTION_WORK_MODE, PatchOpKind.SET_SECTION_ARCHETYPE}:
        return _apply_op_section_topology(state, op)
    return _apply_op_scale(state, op)


def apply_choreography_patch(
    plan: ChoreographyDirectorPlan,
    patch: ChoreographyPatch,
) -> tuple[ChoreographyDirectorPlan, list[str]]:
    """纯函数式应用结构化 Patch：不修改原对象，返回 ``(new_plan, diff_lines)`` 并执行全量校验。"""
    state: dict[str, Any] = {
        "duration_s": float(plan.control_sheet.duration_s),
        "sections": list(plan.control_sheet.sections),
        "enable_extended": bool(plan.enable_extended),
        "theme_palette": tuple(plan.theme_palette),
        "work_mode_overrides": dict(plan.work_mode_overrides),
        "classic_cues": list(plan.classic_cues),
        "extended_cues": list(plan.extended_cues),
        "rag_citations": list(plan.rag_citations),
        "archetype_edited": False,
    }

    diff_lines = [_apply_single_op(state, op) for op in patch.ops]

    new_sheet = GlobalControlSheet(
        duration_s=plan.control_sheet.duration_s,
        style_preset=plan.control_sheet.style_preset,
        director_source=plan.control_sheet.director_source,
        sections=state["sections"],
    )
    if state["archetype_edited"]:
        new_sheet = enforce_control_sheet_invariants(new_sheet)

    new_plan = ChoreographyDirectorPlan.model_validate(
        {
            "schema_version": plan.schema_version,
            "control_sheet": new_sheet,
            "enable_extended": state["enable_extended"],
            "artistic_concept": plan.artistic_concept,
            "user_prompt": plan.user_prompt,
            "director_backend": plan.director_backend,
            "theme_palette": state["theme_palette"],
            "work_mode_overrides": state["work_mode_overrides"],
            "classic_cues": state["classic_cues"],
            "extended_cues": state["extended_cues"],
            "rag_citations": state["rag_citations"],
        },
    )
    return new_plan, diff_lines


class NaturalLanguageChoreoEditor:
    """无状态自然语言编排编辑器门面（封装编译与应用两阶段）。"""

    def __init__(
        self,
        *,
        client_config: OmniClientConfig | None = None,
        rag_matches: Sequence[RagMotifMatch] = (),
        transport: OmniTransport | None = None,
    ) -> None:
        self.client_config = client_config
        self.rag_matches: tuple[RagMotifMatch, ...] = tuple(rag_matches)
        self.transport = transport

    def compile_patch(
        self,
        plan: ChoreographyDirectorPlan,
        instruction: str,
        *,
        rag_matches: Sequence[RagMotifMatch] | None = None,
    ) -> ChoreographyPatch:
        """将自然语言编辑指令编译为结构化 ``ChoreographyPatch``。"""
        active_rag = self.rag_matches if rag_matches is None else rag_matches
        return parse_nl_edit_to_patch(
            plan,
            instruction,
            rag_matches=active_rag,
            client_config=self.client_config,
            transport=self.transport,
        )

    def apply_patch(
        self,
        plan: ChoreographyDirectorPlan,
        patch: ChoreographyPatch,
    ) -> tuple[ChoreographyDirectorPlan, list[str]]:
        """纯函数式应用 Patch 并返回 ``(new_plan, diff_lines)``。"""
        return apply_choreography_patch(plan, patch)

    def edit(
        self,
        plan: ChoreographyDirectorPlan,
        instruction: str,
        *,
        rag_matches: Sequence[RagMotifMatch] | None = None,
    ) -> tuple[ChoreographyDirectorPlan, ChoreographyPatch, list[str]]:
        """一步执行自然语言编译与应用，返回 ``(new_plan, patch, diff_lines)``。"""
        patch = self.compile_patch(plan, instruction, rag_matches=rag_matches)
        new_plan, diff_lines = self.apply_patch(plan, patch)
        return new_plan, patch, diff_lines


class ChoreoEditSession:
    """带撤销/重做栈与 JSON 持久化的交互式编排编辑会话。"""

    def __init__(
        self,
        initial_plan: ChoreographyDirectorPlan,
        *,
        editor: NaturalLanguageChoreoEditor | None = None,
        client_config: OmniClientConfig | None = None,
        rag_matches: Sequence[RagMotifMatch] = (),
        transport: OmniTransport | None = None,
    ) -> None:
        self._base_plan: ChoreographyDirectorPlan = initial_plan
        self.current_plan: ChoreographyDirectorPlan = initial_plan
        self.editor: NaturalLanguageChoreoEditor = (
            editor
            if editor is not None
            else NaturalLanguageChoreoEditor(
                client_config=client_config,
                rag_matches=rag_matches,
                transport=transport,
            )
        )
        self.history: list[tuple[ChoreographyPatch, ChoreographyDirectorPlan, list[str]]] = []
        self.redo_stack: list[tuple[ChoreographyPatch, ChoreographyDirectorPlan, list[str]]] = []

    @property
    def can_undo(self) -> bool:
        return bool(self.history)

    @property
    def can_redo(self) -> bool:
        return bool(self.redo_stack)

    @property
    def requires_stage1_redecode(self) -> bool:
        """当前会话已应用的编辑中是否存在需重跑 Stage-1 GPU 解码的拓扑改动。"""
        return any(patch.requires_stage1_redecode for patch, _plan, _diff in self.history)

    def apply_patch(self, patch: ChoreographyPatch) -> list[str]:
        """应用一条已构造好的 ``ChoreographyPatch`` 并压入历史栈（清空 redo 栈）。"""
        new_plan, diff_lines = self.editor.apply_patch(self.current_plan, patch)
        self.history.append((patch, new_plan, diff_lines))
        self.redo_stack.clear()
        self.current_plan = new_plan
        return diff_lines

    def apply_instruction(
        self,
        instruction: str,
        *,
        rag_matches: Sequence[RagMotifMatch] | None = None,
    ) -> tuple[ChoreographyPatch, list[str]]:
        """编译并应用一条自然语言编辑指令，返回 ``(patch, diff_lines)``。"""
        patch = self.editor.compile_patch(
            self.current_plan,
            instruction,
            rag_matches=rag_matches,
        )
        diff_lines = self.apply_patch(patch)
        return patch, diff_lines

    def undo(self) -> ChoreographyDirectorPlan:
        """撤销最近一步编辑并返回回退后的方案；历史为空时保持原状。"""
        if not self.history:
            return self.current_plan
        entry = self.history.pop()
        self.redo_stack.append(entry)
        self.current_plan = self.history[-1][1] if self.history else self._base_plan
        return self.current_plan

    def redo(self) -> ChoreographyDirectorPlan:
        """重做最近一次撤销的编辑并返回更新后的方案；重做栈为空时保持原状。"""
        if not self.redo_stack:
            return self.current_plan
        entry = self.redo_stack.pop()
        self.history.append(entry)
        self.current_plan = entry[1]
        return self.current_plan

    def export_diff_summary(self) -> str:
        """导出带重解码标记的多轮编辑人类可读摘要。"""
        if not self.history:
            return "No edits applied yet."
        lines: list[str] = [
            f"ChoreoEditSession ({len(self.history)} edit(s), "
            f"requires_stage1_redecode={self.requires_stage1_redecode}):",
        ]
        for idx, (patch, _plan, diff) in enumerate(self.history, start=1):
            tag = "STAGE1-REDECODE" if patch.requires_stage1_redecode else "CPU-FAST"
            lines.append(f"  [{idx}] ({tag}, {patch.parser_backend}) {patch.instruction}")
            for dline in diff:
                lines.append(f"      {dline}")
        return "\n".join(lines)

    def save_plan(self, path: Path | str) -> Path:
        """将当前 ``ChoreographyDirectorPlan`` 持久化为 UTF-8 JSON。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            self.current_plan.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return target

    @staticmethod
    def load_plan(path: Path | str) -> ChoreographyDirectorPlan:
        """从 JSON 文件载入 ``ChoreographyDirectorPlan``。"""
        return ChoreographyDirectorPlan.model_validate_json(
            Path(path).read_text(encoding="utf-8"),
        )

    def save_session(self, path: Path | str) -> Path:
        """将完整会话（基线方案、历史栈、重做栈、当前方案）序列化保存为 JSON。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "base_plan": self._base_plan.model_dump(mode="json"),
            "current_plan": self.current_plan.model_dump(mode="json"),
            "history": [
                {
                    "patch": patch.model_dump(mode="json"),
                    "plan": plan.model_dump(mode="json"),
                    "diff": list(diff),
                }
                for patch, plan, diff in self.history
            ],
            "redo_stack": [
                {
                    "patch": patch.model_dump(mode="json"),
                    "plan": plan.model_dump(mode="json"),
                    "diff": list(diff),
                }
                for patch, plan, diff in self.redo_stack
            ],
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    @classmethod
    def load_session(
        cls,
        path: Path | str,
        *,
        editor: NaturalLanguageChoreoEditor | None = None,
    ) -> ChoreoEditSession:
        """从 JSON 文件恢复完整的 ``ChoreoEditSession``（含 undo/redo 历史栈）。"""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        base_plan = ChoreographyDirectorPlan.model_validate(raw["base_plan"])
        session = cls(base_plan, editor=editor)
        session.current_plan = ChoreographyDirectorPlan.model_validate(raw["current_plan"])
        session.history = [
            (
                ChoreographyPatch.model_validate(item["patch"]),
                ChoreographyDirectorPlan.model_validate(item["plan"]),
                [str(x) for x in item.get("diff", [])],
            )
            for item in raw.get("history", [])
        ]
        session.redo_stack = [
            (
                ChoreographyPatch.model_validate(item["patch"]),
                ChoreographyDirectorPlan.model_validate(item["plan"]),
                [str(x) for x in item.get("diff", [])],
            )
            for item in raw.get("redo_stack", [])
        ]
        return session


__all__ = [
    "ChoreoEditSession",
    "NaturalLanguageChoreoEditor",
    "TimeScope",
    "apply_choreography_patch",
    "parse_nl_edit_to_patch",
    "resolve_time_scope",
]
