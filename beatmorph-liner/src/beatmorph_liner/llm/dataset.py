"""LLM SFT 数据集构建器、PyTorch Dataset 与批整理器（Step 2/3 基建）。"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from beatmorph.core.contracts import ChartFormat, ChartSource
from beatmorph.data.parsers.rpejson import parse_rpejson
from beatmorph.data.pipeline.embed import load_feature_cache
from beatmorph.field.grid import seconds_to_tau
from beatmorph_liner.audio_tokens import extract_beat_audio_tokens
from beatmorph_liner.decompiler import DecompileConfig, decompile_working_lines
from beatmorph_liner.dsl import ChoreographyProgram, MusicSection, ScalarSegment, WorkingLineSpec
from beatmorph_liner.hfsm import segment_music_structure
from beatmorph_liner.llm.vocab import ChoreographyTokenizer


@dataclass(frozen=True, slots=True)
class LinerSftBatch:
    """编排语言模型训练/评估批张量。"""

    audio_mert: Tensor
    audio_kin: Tensor
    audio_mask: Tensor
    difficulty: Tensor
    input_ids: Tensor
    target_ids: Tensor
    target_mask: Tensor

    def to(self, device: torch.device | str) -> LinerSftBatch:
        """搬运全部张量至目标设备。"""
        dev = torch.device(device)
        return LinerSftBatch(
            audio_mert=self.audio_mert.to(dev),
            audio_kin=self.audio_kin.to(dev),
            audio_mask=self.audio_mask.to(dev),
            difficulty=self.difficulty.to(dev),
            input_ids=self.input_ids.to(dev),
            target_ids=self.target_ids.to(dev),
            target_mask=self.target_mask.to(dev),
        )


def _load_split_rows(manifest_path: Path, split: str) -> list[dict[str, Any]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and split in raw:
        return [dict(item) for item in raw[split]]
    raise ValueError(f"清单 {manifest_path} 不含 split={split!r}")


def _clip_segments(
    segs: tuple[ScalarSegment, ...],
    clip_beats: float,
) -> tuple[ScalarSegment, ...]:
    kept: list[ScalarSegment] = []
    for seg in segs:
        if seg.start_beat >= clip_beats - 1e-4:
            break
        if seg.end_beat <= clip_beats + 1e-4:
            kept.append(seg)
        else:
            ratio = (clip_beats - seg.start_beat) / max(1e-6, seg.end_beat - seg.start_beat)
            end_v = seg.start_val + (seg.end_val - seg.start_val) * max(0.0, min(1.0, ratio))
            kept.append(seg.model_copy(update={"end_beat": round(clip_beats, 4), "end_val": end_v}))
            break
    return tuple(kept)


def _clip_program(
    program: ChoreographyProgram,
    *,
    max_lines: int,
    clip_beats: float,
) -> ChoreographyProgram:
    tb = min(float(program.total_beats), float(clip_beats))
    secs = tuple(
        MusicSection(
            start_beat=s.start_beat,
            end_beat=min(tb, s.end_beat),
            kind=s.kind,
            energy=s.energy,
        )
        for s in program.sections
        if s.start_beat < tb - 1e-4
    )
    lines = tuple(
        WorkingLineSpec(
            slot_id=idx,
            name=w.name,
            is_cover=w.is_cover,
            x_norm=_clip_segments(w.x_norm, tb),
            y_norm=_clip_segments(w.y_norm, tb),
            rotate_deg=_clip_segments(w.rotate_deg, tb),
            opacity=_clip_segments(w.opacity, tb),
            speed=_clip_segments(w.speed, tb),
        )
        for idx, w in enumerate(program.working_lines[:max_lines])
    )
    return ChoreographyProgram(
        total_beats=round(tb, 4),
        sections=secs,
        working_lines=lines,
        group_macros=(),
    )


def _build_one_sample(
    task: tuple[dict[str, Any], str, str, str, int, float, int, int, int],
) -> dict[str, Any] | None:
    (
        row,
        chart_dir_str,
        feat_dir_str,
        split_dir_str,
        split_idx,
        max_pos_err,
        max_seq_len,
        audio_subdiv,
        max_work_lines,
    ) = task
    chart_path = Path(chart_dir_str) / str(row["chart_path"])
    feat_key = str(row.get("feature_key") or "")
    feat_npz = Path(feat_dir_str) / f"{feat_key}.npz"
    feat_meta = Path(feat_dir_str) / f"{feat_key}.meta.json"
    if not chart_path.is_file() or not feat_npz.is_file() or not feat_meta.is_file():
        return None

    try:
        cid = int(row["chart_id"]) if row.get("chart_id") is not None else split_idx
        chart = parse_rpejson(
            chart_path.read_bytes(),
            ChartSource(chart_id=cid, format=ChartFormat.RPE, chart_file=chart_path.name),
            strict=False,
        )
        program, stats = decompile_working_lines(chart, config=DecompileConfig())
        if stats.max_pos_err_rpe > max_pos_err or stats.n_working_lines == 0:
            return None

        emb, fmeta = load_feature_cache(feat_npz, feat_meta)
        offset_s = float(chart.meta.offset_ms) / 1000.0 + float(row.get("info_offset_s") or 0.0)
        total_beats = max(
            program.total_beats,
            float(seconds_to_tau(float(fmeta.duration_s), chart.bpm_points)),
        )
        sections = segment_music_structure(total_beats, chart.bpm_points, mert_features=emb)
        program_full = program.model_copy(update={"sections": sections})

        tok = ChoreographyTokenizer()
        diff = float(row.get("difficulty_eff") or row.get("difficulty") or 14.0)

        chosen_prog: ChoreographyProgram | None = None
        token_ids: list[int] = []
        for horizon in (total_beats, min(total_beats, 128.0), min(total_beats, 80.0)):
            cand = _clip_program(program_full, max_lines=max_work_lines, clip_beats=horizon)
            cand_ids = tok.encode(cand, difficulty=diff, include_sections=True)
            if len(cand_ids) <= max_seq_len:
                chosen_prog = cand
                token_ids = cand_ids
                break
        if chosen_prog is None:
            return None

        beat_tokens = extract_beat_audio_tokens(
            emb,
            chart.bpm_points,
            chosen_prog.total_beats,
            subdivisions=audio_subdiv,
            offset_s=offset_s,
        )
        out_file = Path(split_dir_str) / f"{cid}.npz"
        np.savez(
            out_file,
            audio_mert=beat_tokens.pooled_mert.astype(np.float16),
            audio_kin=beat_tokens.kinematics.astype(np.float32),
            token_ids=np.asarray(token_ids, dtype=np.int32),
        )
        return {
            "chart_id": cid,
            "file": out_file.name,
            "difficulty": round(diff, 2),
            "total_beats": chosen_prog.total_beats,
            "n_tokens": len(token_ids),
            "n_audio_tokens": int(beat_tokens.pooled_mert.shape[0]),
            "n_working_lines": len(chosen_prog.working_lines),
            "pos_err_rpe": stats.max_pos_err_rpe,
        }
    except Exception:
        return None


def build_liner_sft_shards(
    manifest_path: Path | str,
    chart_dir: Path | str,
    feature_dir: Path | str,
    out_dir: Path | str,
    *,
    splits: Sequence[str] = ("train", "val"),
    limit_per_split: int | None = None,
    max_pos_err_rpe: float = 55.0,
    max_seq_len: int = 1024,
    audio_subdivisions: int = 2,
    max_working_lines: int = 3,
    seed: int = 42,
    workers: int = 8,
) -> dict[str, Any]:
    """从真实谱面与离线 MERT 缓存构建紧凑 SFT 语料分片。"""
    m_path = Path(manifest_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    report: dict[str, Any] = {}

    for split in splits:
        rows = _load_split_rows(m_path, split)
        if limit_per_split is not None and len(rows) > limit_per_split:
            rows = rng.sample(rows, limit_per_split)
        split_dir = out_root / split
        split_dir.mkdir(parents=True, exist_ok=True)

        tasks = [
            (
                row,
                str(chart_dir),
                str(feature_dir),
                str(split_dir),
                idx,
                float(max_pos_err_rpe),
                int(max_seq_len),
                int(audio_subdivisions),
                int(max_working_lines),
            )
            for idx, row in enumerate(rows)
        ]

        records: list[dict[str, Any]] = []
        if workers <= 1:
            for t in tasks:
                rec = _build_one_sample(t)
                if rec is not None:
                    records.append(rec)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for rec in pool.map(_build_one_sample, tasks, chunksize=4):
                    if rec is not None:
                        records.append(rec)

        index_path = split_dir / "sft_index.jsonl"
        index_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )
        report[split] = {
            "requested": len(rows),
            "kept": len(records),
            "index_path": str(index_path),
        }
    return report


class LinerSftDataset(Dataset[dict[str, Any]]):
    """读取 `build_liner_sft_shards` 落盘样本的 PyTorch Dataset。"""

    def __init__(self, split_dir: Path | str, *, max_audio_len: int = 1024) -> None:
        self.split_dir = Path(split_dir)
        self.max_audio_len = int(max_audio_len)
        index_path = self.split_dir / "sft_index.jsonl"
        self.rows: list[dict[str, Any]] = [
            json.loads(line)
            for line in index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        npz_path = self.split_dir / str(row["file"])
        with np.load(npz_path) as data:
            mert = data["audio_mert"][: self.max_audio_len].astype(np.float32)
            kin = data["audio_kin"][: self.max_audio_len].astype(np.float32)
            token_ids = data["token_ids"].astype(np.int64)
        return {
            "audio_mert": torch.from_numpy(mert),
            "audio_kin": torch.from_numpy(kin),
            "token_ids": torch.from_numpy(token_ids),
            "difficulty": float(row["difficulty"]),
        }


def collate_liner_sft(
    items: Sequence[dict[str, Any]],
    *,
    pad_id: int = 0,
) -> LinerSftBatch:
    """将变长音频词元与 DSL token 序列整理为定长批张量。"""
    bsz = len(items)
    max_a = max(int(x["audio_mert"].shape[0]) for x in items)
    audio_dim = int(items[0]["audio_mert"].shape[1])
    max_s = max(int(x["token_ids"].shape[0]) - 1 for x in items)

    audio_mert = torch.zeros((bsz, max_a, audio_dim), dtype=torch.float32)
    audio_kin = torch.zeros((bsz, max_a, 4), dtype=torch.float32)
    audio_mask = torch.zeros((bsz, max_a), dtype=torch.bool)
    difficulty = torch.zeros((bsz,), dtype=torch.float32)
    input_ids = torch.full((bsz, max_s), pad_id, dtype=torch.long)
    target_ids = torch.full((bsz, max_s), pad_id, dtype=torch.long)
    target_mask = torch.zeros((bsz, max_s), dtype=torch.bool)

    for i, item in enumerate(items):
        la = int(item["audio_mert"].shape[0])
        audio_mert[i, :la] = item["audio_mert"]
        audio_kin[i, :la] = item["audio_kin"]
        audio_mask[i, :la] = True
        difficulty[i] = float(item["difficulty"])

        toks = item["token_ids"]
        ls = int(toks.shape[0]) - 1
        input_ids[i, :ls] = toks[:-1]
        target_ids[i, :ls] = toks[1:]
        target_mask[i, :ls] = True

    return LinerSftBatch(
        audio_mert=audio_mert,
        audio_kin=audio_kin,
        audio_mask=audio_mask,
        difficulty=difficulty,
        input_ids=input_ids,
        target_ids=target_ids,
        target_mask=target_mask,
    )


__all__ = [
    "LinerSftBatch",
    "LinerSftDataset",
    "build_liner_sft_shards",
    "collate_liner_sft",
]
