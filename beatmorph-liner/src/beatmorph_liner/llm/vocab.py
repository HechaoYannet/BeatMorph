"""结构化量化编排词表与容错语法解码状态机（Step 2/3 LLM 基建）。

将 ``ChoreographyProgram`` 双向映射为固定离散词元序列（词表大小 ~730），
时间步增量严格从 ``SUBDIVISIONS_PER_BEAT`` 派生，保证任意采样结果都能
经容错状态机闭合还原为 100% 合法的 ``ChoreographyProgram``。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from beatmorph.core.contracts import EASING_FUNCS, SUBDIVISIONS_PER_BEAT, normalize_easing_type
from beatmorph_liner.dsl import (
    ChoreographyProgram,
    MusicSection,
    ScalarSegment,
    SectionKind,
    WorkingLineSpec,
)
from beatmorph_liner.hfsm import DEFAULT_RPE_FLOW_SPEED

_PAD_TOKEN: str = "<PAD>"
_BOS_TOKEN: str = "<BOS>"
_EOS_TOKEN: str = "<EOS>"
_SEP_TOKEN: str = "<SEP>"

_DIFF_MIN: int = 1
_DIFF_MAX: int = 18
_MAX_WORK_SLOTS: int = 8
_MAX_DELTA_BEATS: int = 256

_POS_MIN: float = -1.5
_POS_MAX: float = 1.5
_POS_BINS: int = 121  # step = 0.025

_ROT_MIN: float = -720.0
_ROT_MAX: float = 720.0
_ROT_BINS: int = 289  # step = 5.0 deg

_OPAC_MIN: float = 0.0
_OPAC_MAX: float = 1.0
_OPAC_BINS: int = 21  # step = 0.05

_SPD_MIN: float = 0.0
_SPD_MAX: float = 25.0
_SPD_BINS: int = 51  # step = 0.5

_TRACK_TO_TOK: dict[str, str] = {
    "x_norm": "<TRK_X>",
    "y_norm": "<TRK_Y>",
    "rotate_deg": "<TRK_ROT>",
    "opacity": "<TRK_OPAC>",
    "speed": "<TRK_SPD>",
}
_TOK_TO_TRACK: dict[str, str] = {v: k for k, v in _TRACK_TO_TOK.items()}

_SEC_TO_TOK: dict[SectionKind, str] = {
    SectionKind.INTRO: "<SEC_INTRO>",
    SectionKind.VERSE: "<SEC_VERSE>",
    SectionKind.PRE_CHORUS: "<SEC_PRE>",
    SectionKind.DROP: "<SEC_DROP>",
    SectionKind.BRIDGE: "<SEC_BRIDGE>",
    SectionKind.OUTRO: "<SEC_OUTRO>",
}
_TOK_TO_SEC: dict[str, SectionKind] = {v: k for k, v in _SEC_TO_TOK.items()}


def _quantize_bin(val: float, lo: float, hi: float, n_bins: int) -> int:
    clamped = max(lo, min(hi, float(val)))
    ratio = (clamped - lo) / max(1e-9, hi - lo)
    return max(0, min(n_bins - 1, round(ratio * (n_bins - 1))))


def _dequantize_bin(idx: int, lo: float, hi: float, n_bins: int) -> float:
    clamped = max(0, min(n_bins - 1, idx))
    return lo + (hi - lo) * (float(clamped) / float(n_bins - 1))


class ChoreographyTokenizer:
    """无语法错误、时间分辨率派生自 `SUBDIVISIONS_PER_BEAT` 的编排分词器。"""

    def __init__(self) -> None:
        tokens: list[str] = [_PAD_TOKEN, _BOS_TOKEN, _EOS_TOKEN, _SEP_TOKEN]
        tokens.extend(f"<DIFF_{d:02d}>" for d in range(_DIFF_MIN, _DIFF_MAX + 1))
        tokens.extend(_SEC_TO_TOK.values())
        tokens.extend(f"<ENG_{e:02d}>" for e in range(11))
        tokens.extend(f"<WORK_{w}>" for w in range(_MAX_WORK_SLOTS))
        tokens.extend(("<COVER_0>", "<COVER_1>"))
        tokens.extend(_TRACK_TO_TOK.values())
        tokens.append("<SEG>")
        tokens.extend(f"<DB_{b:03d}>" for b in range(_MAX_DELTA_BEATS + 1))
        tokens.extend(f"<SUB_{s:02d}>" for s in range(SUBDIVISIONS_PER_BEAT))
        tokens.extend(f"<POS_{i:03d}>" for i in range(_POS_BINS))
        tokens.extend(f"<ROT_{i:03d}>" for i in range(_ROT_BINS))
        tokens.extend(f"<OPAC_{i:02d}>" for i in range(_OPAC_BINS))
        tokens.extend(f"<SPD_{i:02d}>" for i in range(_SPD_BINS))
        tokens.extend(f"<EASE_{e:02d}>" for e in range(1, len(EASING_FUNCS) + 1))

        self.id_to_token: tuple[str, ...] = tuple(tokens)
        self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.id_to_token)}
        self.pad_id: int = self.token_to_id[_PAD_TOKEN]
        self.bos_id: int = self.token_to_id[_BOS_TOKEN]
        self.eos_id: int = self.token_to_id[_EOS_TOKEN]
        self.sep_id: int = self.token_to_id[_SEP_TOKEN]

    @property
    def vocab_size(self) -> int:
        """词表总大小。"""
        return len(self.id_to_token)

    def to_hf_added_tokens(self) -> list[str]:
        """导出可供 HuggingFace Tokenizer (`add_tokens`) 扩展的新增结构化词元。"""
        return [tok for tok in self.id_to_token if tok not in (_PAD_TOKEN, _BOS_TOKEN, _EOS_TOKEN)]

    def difficulty_token_id(self, difficulty: float) -> int:
        """将定数映射到对应离散条件词元 ID。"""
        d = max(_DIFF_MIN, min(_DIFF_MAX, round(float(difficulty))))
        return self.token_to_id[f"<DIFF_{d:02d}>"]

    def _encode_ticks(self, ticks: int) -> tuple[int, int]:
        clamped = max(0, min(_MAX_DELTA_BEATS * SUBDIVISIONS_PER_BEAT, int(ticks)))
        beats, rem = divmod(clamped, SUBDIVISIONS_PER_BEAT)
        beats = min(_MAX_DELTA_BEATS, beats)
        return (
            self.token_to_id[f"<DB_{beats:03d}>"],
            self.token_to_id[f"<SUB_{rem:02d}>"],
        )

    def _encode_value(self, track: str, val: float) -> int:
        if track in ("x_norm", "y_norm"):
            b = _quantize_bin(val, _POS_MIN, _POS_MAX, _POS_BINS)
            return self.token_to_id[f"<POS_{b:03d}>"]
        if track == "rotate_deg":
            b = _quantize_bin(val, _ROT_MIN, _ROT_MAX, _ROT_BINS)
            return self.token_to_id[f"<ROT_{b:03d}>"]
        if track == "opacity":
            b = _quantize_bin(val, _OPAC_MIN, _OPAC_MAX, _OPAC_BINS)
            return self.token_to_id[f"<OPAC_{b:02d}>"]
        b = _quantize_bin(val, _SPD_MIN, _SPD_MAX, _SPD_BINS)
        return self.token_to_id[f"<SPD_{b:02d}>"]

    def encode(
        self,
        program: ChoreographyProgram,
        *,
        difficulty: float = 14.0,
        include_sections: bool = True,
    ) -> list[int]:
        """将 ChoreographyProgram 编码为带起止与难度条件词元的整数序列。"""
        ids: list[int] = [self.bos_id, self.difficulty_token_id(difficulty)]
        if include_sections and program.sections:
            for sec in program.sections:
                sec_tok = _SEC_TO_TOK[sec.kind]
                eng_bin = max(0, min(10, round(sec.energy * 10.0)))
                dur_ticks = max(1, round((sec.end_beat - sec.start_beat) * SUBDIVISIONS_PER_BEAT))
                db, sb = self._encode_ticks(dur_ticks)
                ids.extend(
                    (
                        self.token_to_id[sec_tok],
                        self.token_to_id[f"<ENG_{eng_bin:02d}>"],
                        db,
                        sb,
                    ),
                )
            ids.append(self.sep_id)

        for work in program.working_lines[:_MAX_WORK_SLOTS]:
            slot = max(0, min(_MAX_WORK_SLOTS - 1, int(work.slot_id)))
            cover = 1 if int(work.is_cover) == 1 else 0
            ids.extend(
                (
                    self.token_to_id[f"<WORK_{slot}>"],
                    self.token_to_id[f"<COVER_{cover}>"],
                ),
            )
            for track_name, trk_tok in _TRACK_TO_TOK.items():
                segs: tuple[ScalarSegment, ...] = getattr(work, track_name)
                if not segs:
                    continue
                ids.append(self.token_to_id[trk_tok])
                cur_tick = 0
                for seg in segs:
                    st_tick = max(cur_tick, round(seg.start_beat * SUBDIVISIONS_PER_BEAT))
                    et_tick = max(st_tick + 1, round(seg.end_beat * SUBDIVISIONS_PER_BEAT))
                    ds_b, ds_s = self._encode_ticks(st_tick - cur_tick)
                    dd_b, dd_s = self._encode_ticks(et_tick - st_tick)
                    ease = normalize_easing_type(int(seg.easing_type))
                    ids.extend(
                        (
                            self.token_to_id["<SEG>"],
                            ds_b,
                            ds_s,
                            dd_b,
                            dd_s,
                            self._encode_value(track_name, seg.start_val),
                            self._encode_value(track_name, seg.end_val),
                            self.token_to_id[f"<EASE_{ease:02d}>"],
                        ),
                    )
                    cur_tick = et_tick

        ids.append(self.eos_id)
        return ids

    def _parse_val_token(self, tok: str, track: str, default: float) -> float:
        if track in ("x_norm", "y_norm") and tok.startswith("<POS_"):
            return _dequantize_bin(int(tok[5:-1]), _POS_MIN, _POS_MAX, _POS_BINS)
        if track == "rotate_deg" and tok.startswith("<ROT_"):
            return _dequantize_bin(int(tok[5:-1]), _ROT_MIN, _ROT_MAX, _ROT_BINS)
        if track == "opacity" and tok.startswith("<OPAC_"):
            return _dequantize_bin(int(tok[6:-1]), _OPAC_MIN, _OPAC_MAX, _OPAC_BINS)
        if track == "speed" and tok.startswith("<SPD_"):
            return _dequantize_bin(int(tok[5:-1]), _SPD_MIN, _SPD_MAX, _SPD_BINS)
        return default

    @staticmethod
    def _parse_section(
        tokens: list[str],
        idx: int,
        sec_cursor: float,
        total_beats: float,
    ) -> tuple[MusicSection | None, float]:
        eng_tok, db_tok, sb_tok = tokens[idx + 1], tokens[idx + 2], tokens[idx + 3]
        eng = int(eng_tok[5:-1]) / 10.0 if eng_tok.startswith("<ENG_") else 0.5
        db = int(db_tok[4:-1]) if db_tok.startswith("<DB_") else 16
        sb = int(sb_tok[5:-1]) if sb_tok.startswith("<SUB_") else 0
        dur = max(1.0, float(db) + float(sb) / float(SUBDIVISIONS_PER_BEAT))
        end_b = min(float(total_beats), sec_cursor + dur)
        if end_b <= sec_cursor:
            return None, sec_cursor
        sec = MusicSection(
            start_beat=round(sec_cursor, 4),
            end_beat=round(end_b, 4),
            kind=_TOK_TO_SEC[tokens[idx]],
            energy=max(0.0, min(1.0, eng)),
        )
        return sec, end_b

    def _parse_segment(
        self,
        tokens: list[str],
        idx: int,
        cur_track: str,
        cur_tick: int,
        total_beats: float,
    ) -> tuple[ScalarSegment | None, int]:
        ds_b = int(tokens[idx + 1][4:-1]) if tokens[idx + 1].startswith("<DB_") else 0
        ds_s = int(tokens[idx + 2][5:-1]) if tokens[idx + 2].startswith("<SUB_") else 0
        dd_b = int(tokens[idx + 3][4:-1]) if tokens[idx + 3].startswith("<DB_") else 1
        dd_s = int(tokens[idx + 4][5:-1]) if tokens[idx + 4].startswith("<SUB_") else 0
        st_tick = cur_tick + ds_b * SUBDIVISIONS_PER_BEAT + ds_s
        et_tick = st_tick + max(1, dd_b * SUBDIVISIONS_PER_BEAT + dd_s)
        st_b = float(st_tick) / float(SUBDIVISIONS_PER_BEAT)
        et_b = min(float(total_beats), float(et_tick) / float(SUBDIVISIONS_PER_BEAT))
        if st_b >= float(total_beats) - 1e-4 or et_b <= st_b:
            return None, cur_tick
        default_v = DEFAULT_RPE_FLOW_SPEED if cur_track == "speed" else 0.0
        v0 = self._parse_val_token(tokens[idx + 5], cur_track, default_v)
        v1 = self._parse_val_token(tokens[idx + 6], cur_track, v0)
        e_tok = tokens[idx + 7]
        ease = normalize_easing_type(int(e_tok[6:-1]) if e_tok.startswith("<EASE_") else 1)
        seg = ScalarSegment(
            start_beat=round(st_b, 4),
            end_beat=round(et_b, 4),
            start_val=round(v0, 5),
            end_val=round(v1, 5),
            easing_type=ease,
        )
        return seg, math.ceil(et_b * SUBDIVISIONS_PER_BEAT)

    @staticmethod
    def _sanitize_monotonic(segs: list[ScalarSegment], tb: float) -> list[ScalarSegment]:
        out: list[ScalarSegment] = []
        prev_end = 0.0
        for seg in segs:
            st = round(max(seg.start_beat, prev_end), 4)
            et = round(min(tb, seg.end_beat), 4)
            if et <= st + 1e-5:
                continue
            out.append(seg.model_copy(update={"start_beat": st, "end_beat": et}))
            prev_end = et
        return out

    @staticmethod
    def _finalize_working_lines(
        work_tracks: dict[int, dict[str, list[ScalarSegment]]],
        work_covers: dict[int, int],
        total_beats: float,
    ) -> list[WorkingLineSpec]:
        working_lines: list[WorkingLineSpec] = []
        tb = round(float(total_beats), 4)
        for out_idx, raw_slot in enumerate(sorted(work_tracks)):
            tr = {
                k: ChoreographyTokenizer._sanitize_monotonic(v, tb)
                for k, v in work_tracks[raw_slot].items()
            }
            if not any(tr.values()):
                continue
            defaults = {
                "x_norm": 0.0,
                "y_norm": -0.58 if out_idx == 0 else 0.58,
                "rotate_deg": 0.0 if out_idx == 0 else 180.0,
                "opacity": 1.0 if out_idx == 0 else 0.0,
                "speed": DEFAULT_RPE_FLOW_SPEED,
            }
            for tname, dval in defaults.items():
                if not tr[tname]:
                    tr[tname].append(
                        ScalarSegment(
                            start_beat=0.0,
                            end_beat=tb,
                            start_val=dval,
                            end_val=dval,
                            easing_type=1,
                        ),
                    )
            working_lines.append(
                WorkingLineSpec(
                    slot_id=out_idx,
                    name=f"LLMWorkLine{out_idx}",
                    is_cover=work_covers.get(raw_slot, 1),
                    x_norm=tuple(tr["x_norm"]),
                    y_norm=tuple(tr["y_norm"]),
                    rotate_deg=tuple(tr["rotate_deg"]),
                    opacity=tuple(tr["opacity"]),
                    speed=tuple(tr["speed"]),
                ),
            )
        if not working_lines:
            working_lines.append(
                WorkingLineSpec(
                    slot_id=0,
                    name="FallbackLine0",
                    x_norm=(
                        ScalarSegment(start_beat=0.0, end_beat=tb, start_val=0.0, end_val=0.0),
                    ),
                    y_norm=(
                        ScalarSegment(start_beat=0.0, end_beat=tb, start_val=-0.58, end_val=-0.58),
                    ),
                    rotate_deg=(
                        ScalarSegment(start_beat=0.0, end_beat=tb, start_val=0.0, end_val=0.0),
                    ),
                    opacity=(
                        ScalarSegment(start_beat=0.0, end_beat=tb, start_val=1.0, end_val=1.0),
                    ),
                    speed=(
                        ScalarSegment(
                            start_beat=0.0,
                            end_beat=tb,
                            start_val=DEFAULT_RPE_FLOW_SPEED,
                            end_val=DEFAULT_RPE_FLOW_SPEED,
                        ),
                    ),
                ),
            )
        return working_lines

    def decode(self, token_ids: Sequence[int], *, total_beats: float) -> ChoreographyProgram:
        """容错状态机解码：保证任意截断/噪点 token 序列都能还原出合法 ChoreographyProgram。"""
        tokens = [self.id_to_token[i] for i in token_ids if 0 <= i < len(self.id_to_token)]
        sections: list[MusicSection] = []
        sec_cursor = 0.0
        work_tracks: dict[int, dict[str, list[ScalarSegment]]] = {}
        work_covers: dict[int, int] = {}
        cur_slot: int | None = None
        cur_track: str | None = None
        cur_tick = 0

        idx = 0
        n = len(tokens)
        while idx < n:
            tok = tokens[idx]
            if tok == _EOS_TOKEN:
                break
            if tok in _TOK_TO_SEC and idx + 3 < n and sec_cursor < total_beats - 1e-4:
                sec, sec_cursor = self._parse_section(tokens, idx, sec_cursor, total_beats)
                if sec is not None:
                    sections.append(sec)
                idx += 4
                continue
            if tok.startswith("<WORK_"):
                cur_slot = int(tok[6:-1])
                work_tracks.setdefault(cur_slot, {k: [] for k in _TRACK_TO_TOK})
                work_covers.setdefault(cur_slot, 1)
                cur_track = None
                cur_tick = 0
                if idx + 1 < n and tokens[idx + 1].startswith("<COVER_"):
                    work_covers[cur_slot] = int(tokens[idx + 1][7:-1])
                    idx += 2
                else:
                    idx += 1
                continue
            if tok in _TOK_TO_TRACK and cur_slot is not None:
                cur_track = _TOK_TO_TRACK[tok]
                existing = work_tracks[cur_slot][cur_track]
                cur_tick = (
                    math.ceil(existing[-1].end_beat * SUBDIVISIONS_PER_BEAT) if existing else 0
                )
                idx += 1
                continue
            if tok == "<SEG>" and cur_slot is not None and cur_track is not None and idx + 7 < n:
                seg, cur_tick = self._parse_segment(tokens, idx, cur_track, cur_tick, total_beats)
                if seg is not None:
                    work_tracks[cur_slot][cur_track].append(seg)
                idx += 8
                continue
            idx += 1

        working_lines = self._finalize_working_lines(work_tracks, work_covers, total_beats)
        return ChoreographyProgram(
            total_beats=round(float(total_beats), 4),
            sections=tuple(sections),
            working_lines=tuple(working_lines),
            group_macros=(),
        )


__all__ = ["ChoreographyTokenizer"]
