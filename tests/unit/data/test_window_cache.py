"""窗口预切缓存：**逐位一致**是唯一的验收判据（默认 CI，无权重 / 无 GPU / 无真实语料）。

本缓存把「一个窗口的样本」在数据处理阶段物化，训练期只做 mmap 读取。它是一层
**纯派生加速器**：如果它读出来的样本与原路径差一个字节，那它就不是优化而是缺陷。
因此本文件的中心断言只有一条 —— 同一 index，`WindowCacheReader.sample` 与
`ChartPairDataset.__getitem__` 的**每一个字段**都相等（张量用 `torch.equal`）。
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_WIDTH,
    RPE_X_GRID_BINS,
    SUBDIVISIONS_PER_BEAT,
    NoteType,
)
from beatmorph.data.dataset import (
    ChartPairDataset,
    _window_occlusion,
)
from beatmorph.data.phira.client import sha1_file
from beatmorph.data.pipeline.embed import PairRow, PairSplits
from beatmorph.data.window_build import build_window_cache
from beatmorph.data.window_cache import (
    WindowCacheError,
    WindowCacheReader,
    read_index,
    window_cache_directory,
    windows_on_disk,
)
from beatmorph.field.grid import N_CHANNELS, N_SIDES, SECONDS_PER_MINUTE
from beatmorph.field.target import CHANNEL_INDEX, HOLD_END_CHANNEL
from beatmorph.generation.masks import (
    assert_hold_pairs_not_split,
    assert_hold_pairs_not_split_sparse,
    build_event_token_occlusion_from_sparse,
)
from tests.unit.data._helpers import build_rpe, keyframe, note
from tests.unit.data.test_dataset import _beat, _dataset, _spec, _write_feature

SPECS = [_spec(), _spec(), _spec()]


def _assert_same_sample(original: object, cached: object, index: int) -> None:
    """逐字段比对两个 `PairSample`（张量用 `torch.equal`）。"""
    for field in (
        "audio_emb",
        "line_tracks",
        "line_mask",
        "difficulty",
        "counts",
        "occlusion",
    ):
        left = getattr(original, field)
        right = getattr(cached, field)
        assert isinstance(left, torch.Tensor)
        assert isinstance(right, torch.Tensor)
        assert left.dtype == right.dtype, f"index={index} 字段 {field} dtype 不同"
        assert left.shape == right.shape, f"index={index} 字段 {field} 形状不同"
        assert torch.equal(left, right), f"index={index} 字段 {field} **不是逐位一致**"
    left_grid, right_grid = original.grid, cached.grid
    assert left_grid.x_bins == right_grid.x_bins
    assert left_grid.t_bins == right_grid.t_bins
    assert left_grid.bpm_points == right_grid.bpm_points
    for field in (
        "frame_rate",
        "chart_id",
        "song_key",
        "split",
        "pair_index",
        "window_index",
        "tau_start",
        "tau_start_bins",
        "chart_path",
        "feature_key",
        "audio_frame_start",
        "audio_padded_frames",
    ):
        assert getattr(original, field) == getattr(cached, field), (
            f"index={index} 字段 {field} 不同"
        )
    if original.valid_domain_mask is None or cached.valid_domain_mask is None:
        assert original.valid_domain_mask is cached.valid_domain_mask, (
            f"index={index} valid_domain_mask 一侧为 None"
        )
    else:
        assert original.valid_domain_mask.dtype == cached.valid_domain_mask.dtype
        assert original.valid_domain_mask.shape == cached.valid_domain_mask.shape
        assert torch.equal(original.valid_domain_mask, cached.valid_domain_mask), (
            f"index={index} valid_domain_mask 不是逐位一致"
        )
    if original.style_ratios is None or cached.style_ratios is None:
        assert original.style_ratios is cached.style_ratios, (
            f"index={index} style_ratios 一侧为 None"
        )
    else:
        assert original.style_ratios.dtype == torch.float32
        assert cached.style_ratios.dtype == torch.float32
        assert tuple(original.style_ratios.shape) == (4,)
        assert tuple(cached.style_ratios.shape) == (4,)
        assert torch.equal(original.style_ratios, cached.style_ratios), (
            f"index={index} style_ratios 不是逐位一致"
        )


def _reader(tmp_path: Path, dataset: object) -> WindowCacheReader:
    report = build_window_cache(
        dataset.config,  # type: ignore[attr-defined]
        root=tmp_path / "wc",
        seed=dataset.config.seed,  # type: ignore[attr-defined]
        jobs=1,
    )
    index = read_index(report.directory, fingerprint=report.fingerprint)
    assert index is not None
    return WindowCacheReader(
        report.directory,
        index,
        dataset.rows(),
        split=dataset.config.split,  # type: ignore[attr-defined]
    )


def test_cached_samples_are_bit_identical_to_the_original_path(tmp_path: Path) -> None:
    """**核心验收**：每一个窗口的每一个字段都与原路径逐位一致。"""
    dataset = _dataset(tmp_path, SPECS)
    assert len(dataset) > 0
    reader = _reader(tmp_path, dataset)
    assert len(reader) == len(dataset)
    for index in range(len(dataset)):
        _assert_same_sample(dataset[index], reader.sample(index), index)


def test_cache_is_deterministic_across_reads(tmp_path: Path) -> None:
    """同一 index 读两次逐位一致（缓存自己不能引入随机性）。"""
    dataset = _dataset(tmp_path, SPECS)
    reader = _reader(tmp_path, dataset)
    for index in range(len(dataset)):
        _assert_same_sample(reader.sample(index), reader.sample(index), index)


def test_index_is_refused_on_fingerprint_mismatch(tmp_path: Path) -> None:
    """指纹不符必须**拒绝使用**（返回 None ⇒ 调用方回退原路径），不是静默降级。"""
    dataset = _dataset(tmp_path, SPECS)
    report = build_window_cache(
        dataset.config, root=tmp_path / "wc", seed=dataset.config.seed, jobs=1
    )
    assert read_index(report.directory, fingerprint=report.fingerprint) is not None
    assert read_index(report.directory, fingerprint="deadbeef") is None


def test_shards_on_disk_add_up_to_the_index(tmp_path: Path) -> None:
    """shard 落盘数必须等于索引声明的窗口数（半成品不允许带 `index.json`）。"""
    dataset = _dataset(tmp_path, SPECS)
    report = build_window_cache(
        dataset.config, root=tmp_path / "wc", seed=dataset.config.seed, jobs=1, shard_windows=2
    )
    index = read_index(report.directory, fingerprint=report.fingerprint)
    assert index is not None
    assert index.n_shards > 1  # 否则本测试没验到跨 shard
    assert windows_on_disk(report.directory, index) == len(dataset)


def test_build_refuses_a_non_token_block_occlusion() -> None:
    """遮盖若不是 token 区块结构，构建期必须**抛**（宁可在构建期炸，也不喂错掩码）。"""
    from beatmorph.data.window_cache import _token_view

    k, t, x, s, c = 2, 3, 2, 1, 3
    token = np.zeros((k, t), dtype=np.bool_)
    token[0, 1] = True
    block = np.broadcast_to(token.reshape(k, t, 1, 1, 1), (k, t, x, s, c)).copy()
    assert _token_view(block, k=k, t_bins=t).shape == (k, t)
    broken = block.copy()
    broken[0, 0, 0, 0, 0] = True  # 只翻一个格 ⇒ 同一 token 内不一致 ⇒ 不再是区块结构
    with pytest.raises(WindowCacheError, match="token 区块结构"):
        _token_view(broken, k=k, t_bins=t)


def test_window_cache_directory_is_fingerprinted(tmp_path: Path) -> None:
    """目录名带指纹 ⇒ 换配置自然分叉，不会误读旧产物。"""
    dataset = _dataset(tmp_path, SPECS)
    report = build_window_cache(
        dataset.config, root=tmp_path / "wc", seed=dataset.config.seed, jobs=1
    )
    expected = window_cache_directory(tmp_path / "wc", dataset.config.split, report.fingerprint)
    assert report.directory == expected


def _build_clean_world_chart_dict(
    bpm: float = 120.0, total_beats: float = 5.5
) -> dict[str, object]:
    """构造含父子线、删失表演音符、Hold 与空窗的测试 RPE 谱面。"""
    end_b = _beat(total_beats)
    driver = {
        "Name": "driver",
        "father": -1,
        "rotateWithFather": 1,
        "notes": [],
        "eventLayers": [
            {
                "moveXEvents": [keyframe(_beat(0), end_b, 40.0, 80.0)],
                "moveYEvents": [keyframe(_beat(0), end_b, 0.0, 0.0)],
                "rotateEvents": [keyframe(_beat(0), end_b, 0.0, 90.0)],
                "alphaEvents": [keyframe(_beat(0), end_b, RPE_ALPHA_MAX, RPE_ALPHA_MAX)],
                "speedEvents": [keyframe(_beat(0), end_b, 10.0, 10.0)],
            }
        ],
    }
    child = {
        "Name": "child",
        "father": 0,
        "rotateWithFather": 1,
        "notes": [
            note(int(NoteType.TAP), _beat(0.25), position_x=-RPE_STAGE_HALF_WIDTH / 2),
            note(int(NoteType.TAP), _beat(0.5), position_x=0.0, alpha=0),  # 被 L2 剥离并删失
            note(int(NoteType.TAP), _beat(0.75), position_x=RPE_STAGE_HALF_WIDTH / 2),
            note(int(NoteType.HOLD), _beat(1.0), end=_beat(1.5), position_x=0.0),
            note(int(NoteType.TAP), _beat(1.5), position_x=RPE_STAGE_HALF_WIDTH / 4),
            note(int(NoteType.FLICK), _beat(2.0), position_x=0.0, above=2),
            note(int(NoteType.TAP), _beat(2.5), position_x=-RPE_STAGE_HALF_WIDTH / 4),
        ],
        "eventLayers": [
            {
                "moveXEvents": [keyframe(_beat(0), end_b, 10.0, 20.0)],
                "moveYEvents": [keyframe(_beat(0), end_b, 5.0, 5.0)],
                "rotateEvents": [keyframe(_beat(0), end_b, 0.0, 0.0)],
                "alphaEvents": [keyframe(_beat(0), end_b, RPE_ALPHA_MAX, RPE_ALPHA_MAX)],
                "speedEvents": [keyframe(_beat(0), end_b, 8.0, 8.0)],
            }
        ],
    }
    chart_s = total_beats * SECONDS_PER_MINUTE / bpm
    return build_rpe(
        lines=[driver, child], bpm_list=[{"bpm": bpm, "startTime": _beat(0)}], chart_time=chart_s
    )


def test_window_cache_v2_clean_chart_world_tracks_and_dynamic_cosine_bit_identical(
    tmp_path: Path,
) -> None:
    """RFC-0046：clean_chart + world_space_tracks + cosine 下缓存与原路径逐位一致。"""
    chart_dir = tmp_path / "charts"
    feature_dir = tmp_path / "features"
    rows: list[PairRow] = []
    for idx, bpm in enumerate((120.0, 150.0)):
        rel = f"chart-{idx}/chart.json"
        target = chart_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(_build_clean_world_chart_dict(bpm=bpm)), encoding="utf-8")
        key = f"feat-{idx}"
        _write_feature(feature_dir, key, duration_s=5.5 * SECONDS_PER_MINUTE / bpm)
        rows.append(
            PairRow(
                chart_id=100 + idx,
                song_key=f"song-{idx}|c",
                split="train",
                chart_path=rel,
                feature_key=key,
                difficulty=14.5,
                fmt="rpe",
                name=f"song-{idx}",
                composer="c",
            )
        )
    manifest = tmp_path / "pairs.json"
    manifest.write_text(json.dumps(PairSplits(train=rows).to_dict()), encoding="utf-8")

    from beatmorph.data.dataset import DatasetConfig

    uncached_cfg = DatasetConfig(
        manifest_path=manifest,
        chart_dir=chart_dir,
        feature_dir=feature_dir,
        t_window=SUBDIVISIONS_PER_BEAT,
        split="train",
        occlusion_schedule="cosine",
        clean_chart=True,
        world_space_tracks=True,
        seed=7,
    )
    ds_uncached = ChartPairDataset(uncached_cfg)
    assert len(ds_uncached) > 0
    wc_root = tmp_path / "wc"
    report = build_window_cache(
        uncached_cfg, root=wc_root, seed=uncached_cfg.seed, jobs=1, shard_windows=3
    )
    index = read_index(report.directory, fingerprint=report.fingerprint)
    assert index is not None
    assert index.has_valid_domain is True

    cached_cfg = replace(uncached_cfg, window_cache_dir=wc_root)
    ds_cached = ChartPairDataset(cached_cfg)
    assert ds_cached._window_cache is not None
    has_false_vdm = False
    for i in range(len(ds_uncached)):
        orig = ds_uncached[i]
        cached = ds_cached[i]
        _assert_same_sample(orig, cached, i)
        assert orig.valid_domain_mask is not None
        if not bool(orig.valid_domain_mask.all()):
            has_false_vdm = True
    assert has_false_vdm


def test_sparse_event_token_occlusion_bit_identical_to_dense_reference() -> None:
    """`build_event_token_occlusion_from_sparse` 在所有边界条件下与稠密路径 `torch.equal`。"""
    k_dim, t_dim, x_dim = 3, SUBDIVISIONS_PER_BEAT, RPE_X_GRID_BINS
    shape = (k_dim, t_dim, x_dim, N_SIDES, N_CHANNELS)
    tap_c = CHANNEL_INDEX[NoteType.TAP]
    drag_c = CHANNEL_INDEX[NoteType.DRAG]
    hold_c = CHANNEL_INDEX[NoteType.HOLD]

    # Case 1: empty
    empty_counts = torch.zeros(shape, dtype=torch.int16)
    tok, att, deg = build_event_token_occlusion_from_sparse(
        shape, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), ratio=0.5, seed=1
    )
    ref, ref_att, ref_deg = _window_occlusion(empty_counts, ratio=0.5, seed=1, granularity="event")
    assert (att, deg) == (ref_att, ref_deg)
    assert torch.equal(torch.as_tensor(tok).reshape(k_dim, t_dim, 1, 1, 1).expand(shape), ref)

    # Case 2: single hold pair -> must degrade to r == 0 after 8 attempts
    single_hold = torch.zeros(shape, dtype=torch.int16)
    single_hold[0, 2, 10, 0, hold_c] = 1
    single_hold[0, 12, 10, 0, HOLD_END_CHANNEL] = 1
    flat = single_hold.reshape(-1)
    nz = torch.nonzero(flat > 0, as_tuple=False).reshape(-1)
    tok, att, deg = build_event_token_occlusion_from_sparse(
        shape, nz.numpy().astype(np.int64), flat[nz].numpy().astype(np.int64), ratio=0.5, seed=42
    )
    ref, ref_att, ref_deg = _window_occlusion(single_hold, ratio=0.5, seed=42, granularity="event")
    assert deg is True
    assert ref_deg is True
    assert att == ref_att
    assert torch.equal(torch.as_tensor(tok).reshape(k_dim, t_dim, 1, 1, 1).expand(shape), ref)

    # Case 3: transitive hold chain + multi-event cell (n_j == 2) + unpaired hold + 30 seeds/ratios
    rich = torch.zeros(shape, dtype=torch.int16)
    rich[0, 4, 20, 0, hold_c] = 1
    rich[0, 10, 20, 0, HOLD_END_CHANNEL] = 1
    rich[0, 10, 22, 0, hold_c] = 1
    rich[0, 18, 22, 0, HOLD_END_CHANNEL] = 1
    rich[1, 6, 30, 1, tap_c] = 2
    rich[1, 12, 40, 0, drag_c] = 1
    rich[2, 20, 50, 0, hold_c] = 1  # unpaired hold
    flat = rich.reshape(-1)
    nz = torch.nonzero(flat > 0, as_tuple=False).reshape(-1)
    nz_idx = nz.numpy().astype(np.int64)
    nz_val = flat[nz].numpy().astype(np.int64)
    for seed in range(10):
        for ratio in (0.0, 0.15, 0.5, 0.95):
            tok, att, deg = build_event_token_occlusion_from_sparse(
                shape, nz_idx, nz_val, ratio=ratio, seed=seed
            )
            assert_hold_pairs_not_split_sparse(shape, nz_idx, tok)
            ref, ref_att, ref_deg = _window_occlusion(
                rich, ratio=ratio, seed=seed, granularity="event"
            )
            assert_hold_pairs_not_split(rich, ref)
            assert (att, deg) == (ref_att, ref_deg), f"seed={seed} ratio={ratio}"
            expanded = torch.as_tensor(tok).reshape(k_dim, t_dim, 1, 1, 1).expand(shape).clone()
            assert torch.equal(expanded, ref), f"seed={seed} ratio={ratio}"


def test_clean_dataset_cache_only_preserves_pairs_sha1_and_builds_cache(tmp_path: Path) -> None:
    """`clean_dataset.py --cache-only` 不改 `pairs.json` 的 SHA-1 并构建 `train/val` 缓存。"""
    from scripts.clean_dataset import main as clean_main

    chart_dir = tmp_path / "charts"
    feature_dir = tmp_path / "features"
    train_rows: list[PairRow] = []
    val_rows: list[PairRow] = []
    for idx, split_name in enumerate(("train", "val")):
        rel = f"c-{idx}/chart.json"
        p = chart_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_build_clean_world_chart_dict(bpm=120.0)), encoding="utf-8")
        key = f"f-{idx}"
        _write_feature(feature_dir, key, duration_s=5.5 * SECONDS_PER_MINUTE / 120.0)
        row = PairRow(
            chart_id=200 + idx,
            song_key=f"s-{idx}|c",
            split=split_name,
            chart_path=rel,
            feature_key=key,
            difficulty=13.0,
            fmt="rpe",
            name=f"s-{idx}",
            composer="c",
        )
        (train_rows if split_name == "train" else val_rows).append(row)

    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(
        json.dumps(PairSplits(train=train_rows, val=val_rows).to_dict()),
        encoding="utf-8",
    )
    before_sha1 = sha1_file(pairs_path)
    wc_dir = tmp_path / "wc"
    exit_code = clean_main(
        [
            "--root",
            str(tmp_path),
            "--cache-only",
            "--window-cache-dir",
            str(wc_dir),
            "--cache-jobs",
            "1",
        ]
    )
    assert exit_code == 0
    assert sha1_file(pairs_path) == before_sha1

    from beatmorph.data.dataset import DatasetConfig
    from beatmorph.infra.config.loading import configs_dir, load_config
    from beatmorph.infra.env_doctor import repo_root

    cfg = load_config(config_name="phigros_masked", directory=configs_dir(repo_root()))
    for split_name, sched in (("train", cfg.data.occlusion_schedule), ("val", "fixed")):
        ds = ChartPairDataset(
            DatasetConfig(
                manifest_path=pairs_path,
                chart_dir=chart_dir,
                feature_dir=feature_dir,
                t_window=cfg.data.t_window,
                split=split_name,
                x_bins=cfg.data.x_bins,
                k_max=cfg.model.k_max,
                occlusion_ratio=cfg.data.occlusion_ratio,
                occlusion_schedule=sched,
                clean_chart=bool(cfg.data.clean_chart),
                world_space_tracks=bool(cfg.data.world_space_tracks),
                allow_full_mask=bool(cfg.model.mask_lambda),
                seed=cfg.optim.seed,
                window_cache_dir=wc_dir,
            )
        )
        assert ds._window_cache is not None
        assert len(ds) > 0
        _ = ds[0]


def test_rfc0049_v3_uint8_chan_standalone_and_permute_lines(tmp_path: Path) -> None:  # noqa: PLR0915
    """RFC-0048 R5 + RFC-0049 D1/D2：uint8_chan 精度、packbits 掩码、permute_lines 与删原文件独立加载。"""
    import shutil

    from beatmorph.data.dataset import DatasetConfig
    from beatmorph.data.window_cache import verify_window_cache_manifest

    chart_dir = tmp_path / "charts"
    feature_dir = tmp_path / "features"
    rows: list[PairRow] = []
    for idx in range(2):
        rel = f"c-{idx}/chart.json"
        target = chart_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(_build_clean_world_chart_dict(bpm=120.0)), encoding="utf-8")
        key = f"feat-{idx}"
        duration = 5.5 * SECONDS_PER_MINUTE / 120.0
        _write_feature(feature_dir, key, duration_s=duration)
        # 注入随时间连续变化的真实感非零特征以测 uint8_chan 与帧差分保真
        from beatmorph.core.contracts import (
            MERT_DEFAULT_FEAT_DIM,
            MERT_FRAME_RATE_HZ,
            MERT_SAMPLE_RATE_HZ,
        )
        from beatmorph.data.pipeline.embed import (
            FeatureCacheMeta,
            feature_cache_paths,
            save_feature_cache,
        )

        npz_path, meta_path = feature_cache_paths(feature_dir, key)
        n_frames = round(duration * MERT_FRAME_RATE_HZ)
        rng = np.random.default_rng(100 + idx)
        emb = np.cumsum(
            rng.normal(0.0, 0.15, size=(n_frames, MERT_DEFAULT_FEAT_DIM)), axis=0
        ).astype(np.float16)
        save_feature_cache(
            emb,
            npz_path,
            meta_path,
            FeatureCacheMeta(
                rate=MERT_FRAME_RATE_HZ,
                sample_rate=MERT_SAMPLE_RATE_HZ,
                layer=12,
                model_rev="unit-test",
                duration_s=duration,
                original_sample_rate=MERT_SAMPLE_RATE_HZ,
                feat_dim=MERT_DEFAULT_FEAT_DIM,
                dtype="float16",
                adapter="none",
            ),
        )
        rows.append(
            PairRow(
                chart_id=300 + idx,
                song_key=f"s-{idx}|c",
                split="train",
                chart_path=rel,
                feature_key=key,
                difficulty=0.0,  # 顺便验证防御钳位
                fmt="rpe",
                name=f"s-{idx}",
                composer="c",
            )
        )
    manifest = tmp_path / "pairs.json"
    manifest.write_text(json.dumps(PairSplits(train=rows).to_dict()), encoding="utf-8")

    uncached_cfg = DatasetConfig(
        manifest_path=manifest,
        chart_dir=chart_dir,
        feature_dir=feature_dir,
        t_window=SUBDIVISIONS_PER_BEAT,
        split="train",
        occlusion_schedule="cosine",
        clean_chart=True,
        world_space_tracks=True,
        permute_lines=True,
        allow_full_mask=True,
        seed=13,
    )
    ds_uncached = ChartPairDataset(uncached_cfg)
    assert len(ds_uncached) > 0

    wc_root = tmp_path / "wc_v3"
    report = build_window_cache(
        uncached_cfg,
        root=wc_root,
        seed=uncached_cfg.seed,
        jobs=1,
        audio_encoding="uint8_chan",
        store_static_occlusion=False,
    )
    index = read_index(report.directory, fingerprint=report.fingerprint)
    assert index is not None
    assert index.audio_encoding == "uint8_chan"
    assert index.valid_domain_packed is True
    assert index.has_static_occlusion is False
    assert verify_window_cache_manifest(report.directory)["n_windows"] == len(ds_uncached)

    # 先验证无损 float32 + permute_lines=True 与原路径逐位一致
    wc_f32 = tmp_path / "wc_f32"
    _rep_f32 = build_window_cache(
        uncached_cfg, root=wc_f32, seed=uncached_cfg.seed, jobs=1, audio_encoding="float32"
    )
    ds_f32 = ChartPairDataset(replace(uncached_cfg, window_cache_dir=wc_f32))
    for i in range(len(ds_uncached)):
        _assert_same_sample(ds_uncached[i], ds_f32[i], i)

    # 验证 uint8_chan 的音频相对误差与 onset 帧差分误差都在审计红线以内（并删光原文件跑 standalone）
    orig_samples = [ds_uncached[i] for i in range(len(ds_uncached))]
    shutil.rmtree(chart_dir)
    shutil.rmtree(feature_dir)

    standalone_cfg = replace(
        uncached_cfg,
        window_cache_dir=wc_root,
        window_cache_standalone=True,
        seed=999,  # 验证 has_static_occlusion=False 时更换动态遮盖 seed 仍命同缓存
    )
    ds_standalone = ChartPairDataset(standalone_cfg)
    assert len(ds_standalone) == len(orig_samples)
    frame_errs: list[float] = []
    delta_errs: list[float] = []
    for i in range(len(ds_standalone)):
        s_cache = ds_standalone[i]
        assert float(s_cache.difficulty.item()) == 1.0  # difficulty<=0 防御钳位生效
        # 同种子验证音频反量化精度
    ds_same_seed = ChartPairDataset(
        replace(uncached_cfg, window_cache_dir=wc_root, window_cache_standalone=True)
    )
    for i, s_orig in enumerate(orig_samples):
        s_q = ds_same_seed[i]
        assert torch.equal(s_orig.counts, s_q.counts)
        assert torch.equal(s_orig.occlusion, s_q.occlusion)
        assert torch.equal(s_orig.line_tracks, s_q.line_tracks)
        assert s_orig.valid_domain_mask is not None
        assert s_q.valid_domain_mask is not None
        assert torch.equal(s_orig.valid_domain_mask, s_q.valid_domain_mask)
        a_ref = s_orig.audio_emb.numpy()
        a_q = s_q.audio_emb.numpy()
        frame_errs.append(float(np.linalg.norm(a_q - a_ref) / max(np.linalg.norm(a_ref), 1e-6)))
        if a_ref.shape[0] > 1:
            d_ref = a_ref[1:] - a_ref[:-1]
            d_q = a_q[1:] - a_q[:-1]
            delta_errs.append(float(np.linalg.norm(d_q - d_ref) / max(np.linalg.norm(d_ref), 1e-6)))
    assert max(frame_errs) < 0.02
    assert max(delta_errs) < 0.05

    # standalone 找不到缓存时必须 fail-fast 抛 WindowCacheError，绝不静默回退
    with pytest.raises(WindowCacheError):
        ChartPairDataset(replace(standalone_cfg, window_cache_dir=tmp_path / "missing_wc"))


def test_build_window_cache_resumes_verified_partial_shards(tmp_path: Path) -> None:
    """中断留下的 `.partial` 经指纹与 `.done_shards` 校验后应跳过已完成 shard，仅重跑缺失 shard。"""
    import shutil

    ds = _dataset(tmp_path, SPECS)
    assert len(ds) >= 3
    wc_root = tmp_path / "wc_resume"
    report = build_window_cache(
        ds.config,
        root=wc_root,
        seed=ds.config.seed,
        shard_windows=1,
        jobs=1,
    )
    partial = report.directory.with_name(report.directory.name + ".partial")
    shutil.move(str(report.directory), str(partial))
    for name in ("index.json", "cache_manifest.json"):
        (partial / name).unlink(missing_ok=True)

    done_dir = partial / ".done_shards"
    done_dir.mkdir(parents=True, exist_ok=True)
    for s in range(report.n_shards):
        (done_dir / f"shard-{s:05d}.done").write_text(f"{report.fingerprint}\n", encoding="utf-8")

    # 模拟第 0 shard 已完成（保留哨兵文件检查不被删），第 1 shard 缺失、第 2 shard 指纹过期
    sentinel = partial / "part-000000" / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    shutil.rmtree(partial / "part-000001")
    (done_dir / "shard-00001.done").unlink()
    if report.n_shards > 2:
        (done_dir / "shard-00002.done").write_text("stale_fp\n", encoding="utf-8")

    resumed = build_window_cache(
        ds.config,
        root=wc_root,
        seed=ds.config.seed,
        shard_windows=1,
        jobs=report.n_shards,
    )
    assert resumed.n_windows == len(ds)
    assert (resumed.directory / "part-000000" / "sentinel.txt").is_file()
    ds_cached = ChartPairDataset(replace(ds.config, window_cache_dir=wc_root))
    for i in range(len(ds)):
        _assert_same_sample(ds[i], ds_cached[i], i)
