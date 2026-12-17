"""RFC-0057 Tier 1 训推一致性训练原语：噪声可见上下文 + 2步自生成展开 + Diffusion-Forcing 噪声前缀。

解决 Masked Point-Process 生成器在标准 Teacher-Forcing（干净 MCAR 遮盖）下的三大训推鸿沟：
1. **曝光偏差（Exposure Bias, G2）**：推理期 `state_fill` 写入的可见上下文存在位置抖动、漏检与类别噪声，
   而标准训练只见过 100% 干净 GT 可见上下文。`apply_noisy_visible_context` 与 `build_2step_rollout_batch`
   让模型在训练期直接面对自身第 1 步采样产物并监督第 2 步对真值的精确泊松 NLL（不穿透梯度，零额外显存峰值）；
2. **揭示轨迹偏移（Trajectory Shift, G4）**：`build_2step_rollout_batch` 的第 1 步严格复用推理期分层活跃/背景
   锚点排序（`stratified`），让模型学习在「强锚点已现、弱位仍遮」的真实轨迹条件分布上保持精准密度校准；
3. **跨窗前缀接缝（Diffusion-Forcing Prefix, G8）**：`build_df_noisy_prefix_batch` 构造 `[0, L_pref)`
   噪声因果前缀 + `[L_pref, T)` 随机遮盖后缀，对齐重叠滑窗接续推理分布。

全部物理与网格常数由 `FieldBatch.grid` 与 `beatmorph.core.contracts` 派生（红线 7），
不硬编码桶数、拍细分或通道跨度。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from beatmorph.core.contracts.phigros import RPE_TRACK_FIELDS, NoteType
from beatmorph.field.target import CHANNEL_INDEX, HOLD_END_CHANNEL
from beatmorph.generation.batch import FieldBatch, SparseFieldTargets
from beatmorph.generation.model import MaskedFieldModel

_MOVE_X_TRACK_IDX: int = RPE_TRACK_FIELDS.index("move_x")
_ROTATE_TRACK_IDX: int = RPE_TRACK_FIELDS.index("rotate")
_Z2_OCTANT_DIVISIONS: int = 8
_ONSET_CHANNELS: tuple[int, ...] = (
    int(CHANNEL_INDEX[NoteType.TAP]),
    int(CHANNEL_INDEX[NoteType.DRAG]),
    int(CHANNEL_INDEX[NoteType.HOLD]),
    int(CHANNEL_INDEX[NoteType.FLICK]),
)
_ROLLOUT_ACTIVE_THRESHOLD: float = 0.15
_ROLLOUT_MAX_STAGE_MU: float = 6.0
_ROLLOUT_MAX_SLICE_DRAWS: int = 4
_ROLLOUT_REV_FRAC_MIN: float = 0.15
_ROLLOUT_REV_FRAC_MAX: float = 0.70
_DF_SUFFIX_REV_MAX: float = 0.55
_DF_PREFIX_BEATS_CHOICES: tuple[int, int] = (1, 2)


@dataclass(frozen=True, slots=True)
class ConsistencyTrainConfig:
    """RFC-0057 Tier 1 训推一致性训练超参（全 0 即关闭，零额外开销）。"""

    rollout_prob: float = 0.0
    noisy_vis_prob: float = 0.0
    df_prefix_prob: float = 0.0
    vis_x_jitter_std: float = 1.5
    vis_drop_prob: float = 0.12
    vis_chan_flip_prob: float = 0.04
    rollout_rate_scale: float = 1.05
    rollout_temp: float = 0.65

    def __post_init__(self) -> None:
        for name in ("rollout_prob", "noisy_vis_prob", "df_prefix_prob"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} 必须落在 [0, 1]，得到 {val!r}")
        total_p = float(self.rollout_prob) + float(self.noisy_vis_prob) + float(self.df_prefix_prob)
        if total_p > 1.0 + 1e-9:
            raise ValueError(
                f"rollout_prob + noisy_vis_prob + df_prefix_prob 不得超过 1.0，得到 {total_p:.4f}"
            )
        if not math.isfinite(float(self.vis_x_jitter_std)) or float(self.vis_x_jitter_std) < 0.0:
            raise ValueError(f"vis_x_jitter_std 必须 >= 0，得到 {self.vis_x_jitter_std!r}")
        for name in ("vis_drop_prob", "vis_chan_flip_prob"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or not 0.0 <= val < 1.0:
                raise ValueError(f"{name} 必须落在 [0, 1)，得到 {val!r}")
        if (
            not math.isfinite(float(self.rollout_rate_scale))
            or float(self.rollout_rate_scale) <= 0.0
        ):
            raise ValueError(f"rollout_rate_scale 必须 > 0，得到 {self.rollout_rate_scale!r}")
        if not math.isfinite(float(self.rollout_temp)) or float(self.rollout_temp) <= 0.0:
            raise ValueError(f"rollout_temp 必须 > 0，得到 {self.rollout_temp!r}")

    @property
    def enabled(self) -> bool:
        """是否启用了任一训推一致性分支。"""
        return (
            float(self.rollout_prob) > 0.0
            or float(self.noisy_vis_prob) > 0.0
            or float(self.df_prefix_prob) > 0.0
        )


def _pack_sparse_events(
    b_idx: Tensor,
    k_idx: Tensor,
    t_idx: Tensor,
    cell_idx: Tensor,
    vals: Tensor,
    *,
    b_sz: int,
    k_l: int,
    t_b: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """将稀疏事件坐标打包为 `(bkt, slot, cell, val, counts_tok)`（纯 GPU 零同步）。"""
    counts_tok = torch.zeros((b_sz, k_l, t_b), dtype=torch.int16, device=device)
    if int(cell_idx.numel()) == 0:
        z_bkt = torch.zeros((0, 3), dtype=torch.int64, device=device)
        z_i = torch.zeros((0,), dtype=torch.int64, device=device)
        z_f = torch.zeros((0,), dtype=torch.float32, device=device)
        return z_bkt, z_i, z_i, z_f, counts_tok
    counts_tok.index_put_(
        (b_idx, k_idx, t_idx), vals.round().to(dtype=torch.int16), accumulate=True
    )
    flat_tok = b_idx * (k_l * t_b) + k_idx * t_b + t_idx
    uniq_flat, inv_slots = torch.unique(flat_tok, sorted=True, return_inverse=True)
    ub = uniq_flat // (k_l * t_b)
    rem = uniq_flat % (k_l * t_b)
    uk = rem // t_b
    ut = rem % t_b
    bkt = torch.stack([ub, uk, ut], dim=-1).to(dtype=torch.int64)
    return (
        bkt,
        inv_slots.to(dtype=torch.int64),
        cell_idx.to(dtype=torch.int64),
        vals.float(),
        counts_tok,
    )


def apply_noisy_visible_context(
    batch: FieldBatch,
    *,
    x_jitter_std: float = 1.5,
    vis_drop_prob: float = 0.12,
    chan_flip_prob: float = 0.04,
) -> FieldBatch:
    """仅对可见稀疏事件 (`vis_coo_*`) 施加位置抖动、漏检与起手通道扰动；监督真值 `sup_coo_*` 逐位不变。"""
    st = batch.sparse_targets
    if (
        st is None
        or st.vis_bkt is None
        or st.vis_coo_slot is None
        or st.vis_coo_cell is None
        or st.vis_coo_val is None
        or int(st.vis_coo_cell.numel()) == 0
    ):
        return batch
    tok_occ = batch.verified_token_occlusion()
    if tok_occ is None:
        return batch

    device = st.counts_tok.device
    x_bins = int(batch.grid.x_bins)
    sides = int(batch.grid.sides)
    channels = int(batch.grid.channels)
    sc_stride = sides * channels
    b_sz, k_l, t_b = st.counts_tok.shape

    slots = st.vis_coo_slot.long()
    cells = st.vis_coo_cell.long()
    vals = st.vis_coo_val.float()
    n_ev = int(cells.numel())

    keep = torch.rand((n_ev,), device=device) >= float(vis_drop_prob)
    if not bool(keep.any().item()):
        keep[0] = True
    slots = slots[keep]
    cells = cells[keep]
    vals = vals[keep]

    ex = cells // sc_stride
    rem = cells % sc_stride
    es = rem // channels
    ec = rem % channels

    if float(x_jitter_std) > 0.0:
        dx = torch.round(torch.randn(ex.shape, device=device) * float(x_jitter_std)).to(
            dtype=torch.long
        )
        ex_new = (ex + dx).clamp(0, x_bins - 1)
    else:
        ex_new = ex

    onset_valid = [c for c in _ONSET_CHANNELS if c < channels]
    if float(chan_flip_prob) > 0.0 and len(onset_valid) > 1:
        is_onset = ec != HOLD_END_CHANNEL
        flip = is_onset & (torch.rand(ec.shape, device=device) < float(chan_flip_prob))
        onset_tbl = torch.tensor(onset_valid, dtype=torch.long, device=device)
        rand_onset = onset_tbl[torch.randint(0, len(onset_valid), ec.shape, device=device)]
        ec_new = torch.where(flip, rand_onset, ec)
    else:
        ec_new = ec

    cells_new = ex_new * sc_stride + es * channels + ec_new
    vb = st.vis_bkt[slots, 0].long()
    vk = st.vis_bkt[slots, 1].long()
    vt = st.vis_bkt[slots, 2].long()
    new_vis_bkt, new_vis_slot, new_vis_cell, new_vis_val, vis_ct = _pack_sparse_events(
        vb, vk, vt, cells_new, vals, b_sz=b_sz, k_l=k_l, t_b=t_b, device=device
    )
    new_counts_tok = torch.where(tok_occ, st.counts_tok, vis_ct)
    new_st = replace(
        st,
        counts_tok=new_counts_tok,
        vis_bkt=new_vis_bkt,
        vis_coo_slot=new_vis_slot,
        vis_coo_cell=new_vis_cell,
        vis_coo_val=new_vis_val,
    )
    return replace(batch, sparse_targets=new_st)


@torch.no_grad()
def build_2step_rollout_batch(  # noqa: PLR0912, PLR0915
    model: MaskedFieldModel,
    batch: FieldBatch,
    *,
    rng_py: np.random.Generator,
    rate_scale: float = 1.05,
    temp: float = 0.65,
    autocast_dtype: torch.dtype | None = None,
) -> FieldBatch:
    """构造精确 2 步自生成展开训练批（第 1 步 `no_grad` 自采样可见上下文 → 第 2 步精确 GT 泊松 NLL）。

    第 1 步仅采样 4 起手通道（屏蔽 `HOLD_END_CHANNEL`），与 RFC-0057 推理期无孤儿 `holdsafe_counts`
    完全同构，不向第 2 步注入孤儿 `HOLD_END`。
    """
    st = batch.sparse_targets
    if st is None:
        return batch
    device = st.counts_tok.device
    b_sz, k_l, t_b = st.counts_tok.shape
    channels = int(batch.grid.channels)
    lm = batch.line_mask_bool()
    valid_dom = batch.valid_domain_mask_bool() & lm.unsqueeze(-1)

    was_train = model.training
    model.eval()
    try:
        full_occ = torch.ones((b_sz, k_l, t_b), dtype=torch.bool, device=device)
        z_bkt = torch.zeros((0, 3), dtype=torch.int64, device=device)
        z_i = torch.zeros((0,), dtype=torch.int64, device=device)
        z_f = torch.zeros((0,), dtype=torch.float32, device=device)
        st_blind = replace(
            st,
            vis_bkt=z_bkt,
            vis_coo_slot=z_i,
            vis_coo_cell=z_i,
            vis_coo_val=z_f,
        )
        b_blind = replace(batch, occlusion=None, token_occlusion=full_occ, sparse_targets=st_blind)
        use_amp = device.type == "cuda" and autocast_dtype is not None
        with torch.amp.autocast(
            device_type=device.type,
            dtype=autocast_dtype if use_amp else torch.float32,
            enabled=use_amp,
        ):
            seconds = (
                model._field_seconds_batched(b_blind, device=device)
                if model.config.seconds_position
                else None
            )
            tokens, _ = model.embedding.forward_fast_tokens(
                None,
                full_occ,
                n_lines=k_l,
                t_bins=t_b,
                device=device,
                seconds=seconds,
                tau_start_bins=b_blind.tau_start_bins,
                sparse_targets=st_blind,
            )
            sem_normed = model._semantic_audio_normed(b_blind)
            audio_trans: Tensor | None = None
            if model.audio_trans_proj is not None:
                trunk_trans, audio_trans = model._compute_audio_transients(
                    b_blind, b_blind.grid, device
                )
                tokens = tokens + trunk_trans
            elif model.audio_align_proj is not None:
                tokens = tokens + model._aligned_audio(
                    b_blind, b_blind.grid, device, semantic_normed=sem_normed
                )
            style_emb, style_log_odds = (
                model.encode_style(b_blind, device=device)
                if model.config.style_conditioning
                else (None, None)
            )
            occ_feats = (
                model._compute_occ_cond_feats(full_occ, st_blind.counts_tok, lm, b_blind.grid)
                if (model.occ_cond_proj is not None or model.config.blind_line_gate_suppression)
                else None
            )
            h_dec = model.decode(
                b_blind,
                tokens,
                semantic_normed=sem_normed,
                occ_cond_feats=occ_feats if model.occ_cond_proj is not None else None,
                occ_frac=occ_feats[:, 0] if occ_feats is not None else None,
            )

        h = h_dec.float()
        delta, _, _ = model.head._compute_rate_delta_and_pool(
            h,
            lm,
            None,
            audio_trans=audio_trans,
            subdivisions_per_beat=int(batch.grid.subdivisions_per_beat),
            tau_start_bins=batch.tau_start_bins,
        )
        delta = delta * valid_dom.float()
        mu_stage = delta.sum(dim=1)

        reveal_bt = torch.zeros((b_sz, t_b), dtype=torch.bool, device=device)
        for b in range(b_sz):
            rev_frac = float(rng_py.uniform(_ROLLOUT_REV_FRAC_MIN, _ROLLOUT_REV_FRAC_MAX))
            n_take = max(1, min(t_b - 1, round(rev_frac * t_b)))
            ms = mu_stage[b]
            is_act = ms >= _ROLLOUT_ACTIVE_THRESHOLD
            n_act = int(is_act.sum().item())
            n_bg = t_b - n_act
            t_act = min(n_act, round(rev_frac * n_act))
            t_bg = min(n_bg, n_take - t_act)
            if t_act + t_bg < n_take:
                t_act = min(n_act, n_take - t_bg)
            if t_act > 0:
                nearest = ms.round().clamp_min(1.0)
                cc = (1.0 - (ms - nearest).abs().clamp(max=0.5) * 1.5).clamp_min(0.1)
                sc_a = torch.where(
                    is_act,
                    ms.clamp(max=_ROLLOUT_MAX_STAGE_MU) * cc,
                    torch.full_like(ms, -1e9),
                )
                reveal_bt[b, torch.argsort(sc_a, descending=True)[:t_act]] = True
            if t_bg > 0:
                sc_b = torch.where(~is_act, -ms, torch.full_like(ms, -1e9))
                reveal_bt[b, torch.argsort(sc_b, descending=True)[:t_bg]] = True

        mu_rev = torch.where(reveal_bt, mu_stage * float(rate_scale), torch.zeros_like(mu_stage))
        base_n = torch.floor(mu_rev)
        n_draws_bt = (
            (base_n + (torch.rand_like(mu_rev) < (mu_rev - base_n)).float())
            .to(dtype=torch.long)
            .clamp_max(_ROLLOUT_MAX_SLICE_DRAWS)
        )

        act_b, act_t = torch.nonzero(n_draws_bt > 0, as_tuple=True)
        if int(act_b.numel()) > 0:
            reps = n_draws_bt[act_b, act_t]
            eb_v = torch.repeat_interleave(act_b, reps)
            et_v = torch.repeat_interleave(act_t, reps)
            line_probs = delta[eb_v, :, et_v].clamp_min(0.0)
            valid_ev = line_probs.sum(dim=-1) > 1e-12
            eb_v, et_v, line_probs = eb_v[valid_ev], et_v[valid_ev], line_probs[valid_ev]
            if int(eb_v.numel()) > 0:
                ek_v = torch.multinomial(
                    line_probs / line_probs.sum(dim=-1, keepdim=True), 1
                ).squeeze(-1)
                n_sel = int(eb_v.numel())
                h_sel = h[eb_v, ek_v, et_v].reshape(n_sel, 1, 1, model.config.d_model)
                at_sel = (
                    None
                    if audio_trans is None
                    else audio_trans[eb_v, 0, et_v].reshape(n_sel, 1, 1, model.config.d_model)
                )
                se_sel = style_emb[eb_v] if style_emb is not None else None
                slo_sel = style_log_odds[eb_v] if style_log_odds is not None else None
                logits_act = model.head._factorized_cell_logits(
                    h_sel,
                    audio_trans=at_sel,
                    style_emb=se_sel,
                    style_log_odds=slo_sel,
                ).reshape(n_sel, model.head.cells)
                # 屏蔽 HOLD_END 通道，避免向第 2 步可见状态注入无配对孤儿终点
                if channels > HOLD_END_CHANNEL:
                    logits_view = logits_act.reshape(
                        n_sel, int(batch.grid.x_bins), int(batch.grid.sides), channels
                    ).clone()
                    logits_view[..., HOLD_END_CHANNEL] = float("-inf")
                    logits_act = logits_view.reshape(n_sel, model.head.cells)
                log_p = F.log_softmax(logits_act, dim=-1)
                p_cell = torch.softmax(log_p / float(temp), dim=-1)
                ecell_v = torch.multinomial(p_cell, 1).squeeze(-1)
                eval_v = torch.ones_like(ecell_v, dtype=torch.float32)
            else:
                ek_v = torch.zeros((0,), dtype=torch.long, device=device)
                ecell_v = torch.zeros((0,), dtype=torch.long, device=device)
                eval_v = torch.zeros((0,), dtype=torch.float32, device=device)
        else:
            eb_v = torch.zeros((0,), dtype=torch.long, device=device)
            ek_v = torch.zeros((0,), dtype=torch.long, device=device)
            et_v = torch.zeros((0,), dtype=torch.long, device=device)
            ecell_v = torch.zeros((0,), dtype=torch.long, device=device)
            eval_v = torch.zeros((0,), dtype=torch.float32, device=device)
    finally:
        model.train(was_train)

    new_occ = (~reveal_bt).unsqueeze(1).expand(b_sz, k_l, t_b)
    vis_bkt, vis_slot, vis_cell, vis_val, vis_ct = _pack_sparse_events(
        eb_v, ek_v, et_v, ecell_v, eval_v, b_sz=b_sz, k_l=k_l, t_b=t_b, device=device
    )
    eb_gt = st.event_bkt[:, 0].long()
    ek_gt = st.event_bkt[:, 1].long()
    et_gt = st.event_bkt[:, 2].long()
    sup_mask_ev = new_occ[eb_gt, ek_gt, et_gt] & valid_dom[eb_gt, ek_gt, et_gt]
    sup_bkt, sup_slot, sup_cell, sup_val, sup_ct = _pack_sparse_events(
        eb_gt[sup_mask_ev],
        ek_gt[sup_mask_ev],
        et_gt[sup_mask_ev],
        st.event_cell[sup_mask_ev].long(),
        st.event_val[sup_mask_ev].float(),
        b_sz=b_sz,
        k_l=k_l,
        t_b=t_b,
        device=device,
    )
    merged_ct = torch.where(new_occ, sup_ct, vis_ct)
    new_st = SparseFieldTargets(
        counts_tok=merged_ct,
        event_bkt=st.event_bkt,
        event_cell=st.event_cell,
        event_val=st.event_val,
        vis_bkt=vis_bkt,
        vis_coo_slot=vis_slot,
        vis_coo_cell=vis_cell,
        vis_coo_val=vis_val,
        sup_bkt=sup_bkt,
        sup_coo_slot=sup_slot,
        sup_coo_cell=sup_cell,
        sup_coo_val=sup_val,
    )
    return replace(batch, occlusion=None, token_occlusion=new_occ, sparse_targets=new_st)


def build_df_noisy_prefix_batch(
    batch: FieldBatch,
    *,
    rng_py: np.random.Generator,
    x_jitter_std: float = 1.8,
    vis_drop_prob: float = 0.12,
    chan_flip_prob: float = 0.05,
) -> FieldBatch:
    """Diffusion-Forcing 噪声因果前缀批：`[0, L_pref)` 可见噪声前缀 + `[L_pref, T)` 随机遮盖后缀。"""
    st = batch.sparse_targets
    if st is None:
        return batch
    device = st.counts_tok.device
    b_sz, k_l, t_b = st.counts_tok.shape
    if t_b < 2:
        return batch
    lm = batch.line_mask_bool()
    valid_dom = batch.valid_domain_mask_bool() & lm.unsqueeze(-1)

    sub_per_beat = max(1, int(batch.grid.subdivisions_per_beat))
    cand_prefs = [
        beat_span * sub_per_beat
        for beat_span in _DF_PREFIX_BEATS_CHOICES
        if 1 <= beat_span * sub_per_beat < t_b
    ]
    if not cand_prefs:
        cand_prefs = [max(1, t_b // 4)]

    new_occ = torch.ones((b_sz, k_l, t_b), dtype=torch.bool, device=device)
    for b in range(b_sz):
        l_pref = int(rng_py.choice(cand_prefs))
        new_occ[b, :, :l_pref] = False
        suf_rev = float(rng_py.uniform(0.0, _DF_SUFFIX_REV_MAX))
        if suf_rev > 0.05 and (t_b - l_pref) > 1:
            n_s = t_b - l_pref
            take_s = max(1, min(n_s - 1, round(suf_rev * n_s)))
            idx = rng_py.choice(n_s, size=take_s, replace=False) + l_pref
            new_occ[b, :, idx] = False

    eb = st.event_bkt[:, 0].long()
    ek = st.event_bkt[:, 1].long()
    et = st.event_bkt[:, 2].long()
    ec = st.event_cell.long()
    ev = st.event_val.float()
    vis_m = ~new_occ[eb, ek, et]
    sup_m = new_occ[eb, ek, et] & valid_dom[eb, ek, et]

    vis_bkt, vis_slot, vis_cell, vis_val, vis_ct = _pack_sparse_events(
        eb[vis_m],
        ek[vis_m],
        et[vis_m],
        ec[vis_m],
        ev[vis_m],
        b_sz=b_sz,
        k_l=k_l,
        t_b=t_b,
        device=device,
    )
    sup_bkt, sup_slot, sup_cell, sup_val, sup_ct = _pack_sparse_events(
        eb[sup_m],
        ek[sup_m],
        et[sup_m],
        ec[sup_m],
        ev[sup_m],
        b_sz=b_sz,
        k_l=k_l,
        t_b=t_b,
        device=device,
    )
    merged_ct = torch.where(new_occ, sup_ct, vis_ct)
    new_st = SparseFieldTargets(
        counts_tok=merged_ct,
        event_bkt=st.event_bkt,
        event_cell=st.event_cell,
        event_val=st.event_val,
        vis_bkt=vis_bkt,
        vis_coo_slot=vis_slot,
        vis_coo_cell=vis_cell,
        vis_coo_val=vis_val,
        sup_bkt=sup_bkt,
        sup_coo_slot=sup_slot,
        sup_coo_cell=sup_cell,
        sup_coo_val=sup_val,
    )
    b_pref = replace(batch, occlusion=None, token_occlusion=new_occ, sparse_targets=new_st)
    return apply_noisy_visible_context(
        b_pref,
        x_jitter_std=x_jitter_std,
        vis_drop_prob=vis_drop_prob,
        chan_flip_prob=chan_flip_prob,
    )


def transform_train_batch_for_consistency(
    model: MaskedFieldModel,
    batch: FieldBatch,
    config: ConsistencyTrainConfig,
    *,
    rng_py: np.random.Generator,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[FieldBatch, str]:
    """按配置概率路由微批至 `{rollout, df_prefix, noisy_vis, clean}`，返回 `(batch, branch_name)`。"""
    if not config.enabled or batch.sparse_targets is None:
        return batch, "clean"
    if batch.verified_token_occlusion() is None:
        return batch, "clean"
    u = float(rng_py.random())
    p_roll = float(config.rollout_prob)
    p_df = p_roll + float(config.df_prefix_prob)
    p_nv = p_df + float(config.noisy_vis_prob)
    if u < p_roll:
        return (
            build_2step_rollout_batch(
                model,
                batch,
                rng_py=rng_py,
                rate_scale=config.rollout_rate_scale,
                temp=config.rollout_temp,
                autocast_dtype=autocast_dtype,
            ),
            "rollout",
        )
    if u < p_df:
        return (
            build_df_noisy_prefix_batch(
                batch,
                rng_py=rng_py,
                x_jitter_std=max(1.8, float(config.vis_x_jitter_std)),
                vis_drop_prob=float(config.vis_drop_prob),
                chan_flip_prob=max(0.05, float(config.vis_chan_flip_prob)),
            ),
            "df_prefix",
        )
    if u < p_nv:
        return (
            apply_noisy_visible_context(
                batch,
                x_jitter_std=config.vis_x_jitter_std,
                vis_drop_prob=config.vis_drop_prob,
                chan_flip_prob=config.vis_chan_flip_prob,
            ),
            "noisy_vis",
        )
    return batch, "clean"


def build_exact_z2_x_lut(x_bins: int, device: torch.device) -> Tensor:
    """构造 Phigros 半开 `floor((x + W/2)/dx)` 网格的精确水平镜像查找表 `(x_bins,)`。

    Phigros 谱面 8 等分主轨（`x = 0, ±W/8, ±W/4, ±3W/8`，对应 `k * (x_bins // 8)`）
    落在精确整数格边界，满足 `bin(-x) = x_bins - ex`；其余全部格内坐标满足
    `bin(-x) = (x_bins - 1) - ex`。实测在 `val_occ50` 上保持 `Δ = -0.0015` 精确对称。
    """
    idx = torch.arange(int(x_bins), dtype=torch.long, device=device)
    if int(x_bins) % _Z2_OCTANT_DIVISIONS == 0:
        octant_stride = int(x_bins) // _Z2_OCTANT_DIVISIONS
        is_octant_boundary = (idx % octant_stride == 0) & (idx > 0)
        return torch.where(
            is_octant_boundary,
            (int(x_bins) - idx).clamp(0, int(x_bins) - 1),
            (int(x_bins) - 1) - idx,
        )
    return (int(x_bins) - 1) - idx


def mirror_batch_exact_z2(batch: FieldBatch, *, flip_mask_b: Tensor) -> FieldBatch:
    """按样本布尔掩码 `flip_mask_b (B,)` 执行精确 Phigros Z2 世界系水平镜像。

    刚体几何不变性（`JudgeLine.pose_at`）：
    `(move_x, move_y, rotate, x_local, side) -> (-move_x, +move_y, -rotate, -x_local, side)`，
    同时兼容稀疏目标 (`sparse_targets`) 与稠密目标 (`counts` / `occlusion`)。
    """
    if int(flip_mask_b.numel()) == 0 or not bool(flip_mask_b.any().item()):
        return batch
    x_bins = int(batch.grid.x_bins)
    sc_stride = int(batch.grid.sides) * int(batch.grid.channels)
    device = batch.line_tracks.device
    fm = flip_mask_b.to(device=device, dtype=torch.bool)
    x_lut = build_exact_z2_x_lut(x_bins, device)

    tracks = batch.line_tracks.clone()
    sign = torch.where(fm, -1.0, 1.0).to(dtype=tracks.dtype).reshape(-1, 1, 1)
    tracks[..., _MOVE_X_TRACK_IDX] = tracks[..., _MOVE_X_TRACK_IDX] * sign
    tracks[..., _ROTATE_TRACK_IDX] = tracks[..., _ROTATE_TRACK_IDX] * sign

    new_counts = batch.counts
    if new_counts is not None:
        new_counts = new_counts.clone()
        flip_idx = torch.nonzero(fm, as_tuple=False).reshape(-1)
        if int(flip_idx.numel()) > 0:
            # 稠密格沿 X 轴按 x_lut 汇集（保持总事件质量严格守恒）
            src = new_counts[flip_idx]
            dst = torch.zeros_like(src)
            idx_exp = x_lut.reshape(1, 1, 1, x_bins, 1, 1).expand_as(src)
            dst.scatter_add_(3, idx_exp, src)
            new_counts[flip_idx] = dst

    new_occ = batch.occlusion
    if new_occ is not None:
        new_occ = new_occ.clone()
        flip_idx = torch.nonzero(fm, as_tuple=False).reshape(-1)
        if int(flip_idx.numel()) > 0:
            src_o = new_occ[flip_idx]
            dst_o = torch.zeros_like(src_o, dtype=torch.int8)
            idx_exp = x_lut.reshape(1, 1, 1, x_bins, 1, 1).expand_as(src_o)
            dst_o.scatter_add_(3, idx_exp, src_o.to(dtype=torch.int8))
            new_occ[flip_idx] = dst_o > 0

    st = batch.sparse_targets
    new_st = st
    if st is not None:

        def _flip_sparse(
            bkt: Tensor | None, cell: Tensor | None, slot: Tensor | None
        ) -> Tensor | None:
            if cell is None or int(cell.numel()) == 0 or bkt is None:
                return cell
            ev_b = bkt[:, 0].long() if slot is None else bkt[slot.long(), 0].long()
            ev_flip = fm[ev_b]
            if not bool(ev_flip.any().item()):
                return cell
            c_long = cell.long()
            ex = c_long // sc_stride
            rem = c_long % sc_stride
            nx = x_lut[ex]
            new_c = torch.where(ev_flip, nx * sc_stride + rem, c_long)
            return new_c.to(dtype=cell.dtype)

        new_ev_cell = _flip_sparse(st.event_bkt, st.event_cell, None)
        assert new_ev_cell is not None
        new_st = replace(
            st,
            event_cell=new_ev_cell,
            vis_coo_cell=_flip_sparse(st.vis_bkt, st.vis_coo_cell, st.vis_coo_slot),
            sup_coo_cell=_flip_sparse(st.sup_bkt, st.sup_coo_cell, st.sup_coo_slot),
        )
    return replace(
        batch,
        line_tracks=tracks,
        counts=new_counts,
        occlusion=new_occ,
        sparse_targets=new_st,
    )


__all__ = [
    "ConsistencyTrainConfig",
    "apply_noisy_visible_context",
    "build_2step_rollout_batch",
    "build_df_noisy_prefix_batch",
    "build_exact_z2_x_lut",
    "mirror_batch_exact_z2",
    "transform_train_batch_for_consistency",
]
