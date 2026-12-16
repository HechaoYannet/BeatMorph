"""训练遮盖通道的构造与诊断（Plan 04 §4.2、里程碑 M4/M5）。

三条硬要求（RFC-0029 §3.3-1/2）：

1. **遮盖通道显式存在**：True = 被遮盖（待补全），False = 已观测；模型据此区分
   「此处无 note」与「此处被遮盖」。
2. **按事件遮盖**（`granularity="event"`，默认）：遮盖单位是 **note 事件**，不是帧也不是格。
   一个 Hold 事件连同它的 **hold-end 配对**一起遮，且同一 `(k, x 桶, s)` 纤维上的
   配对点**不得只遮一半**。
3. **遮盖比例 r 的统计正确性**：`r` = 被遮盖事件数 / 总事件数（**按事件计**，
   桶内计数 n_j >= 2 的格子按 n_j 个事件计），并且是训练损失重标定的输入。

⚠️ **mask 泄漏（本模块在 M3 门禁上抓到的范式级缺陷；plan 04 §9-18）**：
若遮盖**只落在有事件的格子**上（`token_block=False`，即 plan 04 §4.2 的**字面**口径），
则 `mask_leak == 1.0`——`occlusion == 1` 恰好等价于「此处有事件」，
模型只要「在 mask=1 处放质量」就能把事件项打到接近最优，**完全不需要看音频与
判定线事件轨**；实测当年的 G2 打乱标签对照因此失效（真实与打乱两臂 loss 逐位相同；
G2 本身已于 RFC-0037 删除，泄漏教训仍由本度量看住）。
因此默认 `token_block=True`：先按事件选单位，再把遮盖**扩张到整个 `(k, tau)` token
（含该 token 的空格）**，使 mask 只表示「这一段未被观测」而不再指出事件位置。
`token_block=False` 保留为**泄漏度量与消融臂**（它同时是「按格遮盖」的上界情形）。

本模块**不实现**任何时间换算、不做任何损失重加权——前者归 `beatmorph/field/`，
后者归 `beatmorph/generation/losses.py`。
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from beatmorph.core.contracts.phigros import NoteType
from beatmorph.field.target import CHANNEL_INDEX, HOLD_END_CHANNEL

#: 遮盖粒度（plan 04 §4.5「遮盖粒度」消融；默认必须是 "event"）
#:
#: `"block"` 是 plan 07 §9-76 新增的**块状**粒度：在 (τ, x) 平面上按 `BLOCK_TAU × BLOCK_X` 的小块
#: 遮挡**块内全部格子（含空格）**。它与其余三种的**结构性区别**：
#: `event`/`frame`/`cell` 都是「先选事件、再扩张到整个 (k,τ) token」⇒ **被遮盖 token 的可见场恒为常数**，
#: 于是「被预测 token 内部的空间分布」在自己的输入里根本不存在（§9-75② 的结论）；
#: `block` 只遮住 token 的一小块 x 范围 ⇒ 同一 token 内仍有可见邻居，空间补全重新成为可学的任务。
Granularity = Literal["event", "frame", "cell", "block"]

#: 块状遮盖的 τ 跨度与 x 跨度（格）。**必须远小于整个 token**（T=192 / X=128），
#: 否则又退化成「整个 token 被遮」——那正是要修的那个结构。
BLOCK_TAU: int = 4
BLOCK_X: int = 32

#: 诊断「抄邻居」的默认 tau 邻域半径（格）
DEFAULT_LEAK_WINDOW: int = 1
#: RFC-0050 R2：独立全遮盖分支 Bernoulli 概率（与窗事件数 $N$ 严格无关）
DEFAULT_FULL_MASK_PROB: float = 0.15


@dataclass(frozen=True, slots=True)
class OcclusionStats:
    """遮盖统计（训练日志与 M5 消融报告用；**不含任何权重**）。

    Attributes:
        granularity: 遮盖粒度。
        requested_ratio: 请求的遮盖比例。
        ratio: 实际遮盖比例 r = n_occluded / n_events（重标定用的就是它）。
        n_events: 桶内计数总和（Hold 起点与终点各算一个事件）。
        n_occluded: 被遮盖的事件数。
        n_units: 遮盖单位数（事件单位 / 帧 / 格）。
        n_units_occluded: 被选中的单位数。
        n_hold_pairs: 成功配对的 hold 起止对数。
        n_hold_unpaired: 未配对的 hold 事件数（起点或终点；不修复，如实报告）。
        neighbor_leak: 「抄邻居」诊断——被遮盖事件中，同一 `(k, x, s, c)` 纤维在
            tau 邻域内存在**未遮盖**事件的比例（M5 的消融指标）。
        n_masked_cells: 被遮盖的**格子数**（不是事件数）。
        mask_leak: **遮盖通道的信息泄漏率** = 被遮盖格子中含事件的比例。
            字面口径（只遮有事件的格子）恒为 1.0 —— 那正是补全任务退化
            （照抄 mask 即可）的机器可验证标志；token 口径远小于 1。
        n_masked_tokens: 被遮盖的 `(k, tau)` token 数。
        mask_leak_tokens: 被遮盖 **token** 中含事件的比例（补全任务是否退化的主判据）。
            **信息中性**的诊断目标 = 全谱的 `事件 token 数 / 全部 token 数`：
            高于它就意味着 mask 在替模型回答「这里有没有事件」。
    """

    granularity: Granularity
    requested_ratio: float
    ratio: float
    n_events: int
    n_occluded: int
    n_units: int
    n_units_occluded: int
    n_hold_pairs: int
    n_hold_unpaired: int
    neighbor_leak: float
    n_masked_cells: int = 0
    mask_leak: float = 0.0
    n_masked_tokens: int = 0
    mask_leak_tokens: float = 0.0

    def format(self) -> str:
        """渲染成可直接进训练日志的多行文本。"""
        return (
            f"遮盖：粒度={self.granularity}，请求 r={self.requested_ratio:.3f}，"
            f"实际 r={self.ratio:.4f}（{self.n_occluded}/{self.n_events} 事件，"
            f"{self.n_units_occluded}/{self.n_units} 单位） | "
            f"hold 配对 {self.n_hold_pairs} 对 / 未配对 {self.n_hold_unpaired} 事件 | "
            f"mask 泄漏率 格 {self.mask_leak:.4f} / token {self.mask_leak_tokens:.4f}"
            f"（{self.n_masked_cells} 格，{self.n_masked_tokens} token） | "
            f"抄邻居诊断 {self.neighbor_leak:.4f}"
        )


def _check_counts(counts: Tensor) -> None:
    if counts.dim() < 5:
        raise ValueError(
            f"counts 至少要是 (K, T, X, S, C) 或 (B, K, T, X, S, C)，得到 {tuple(counts.shape)}",
        )


def _hold_pairs(counts: Tensor) -> tuple[list[tuple[int, int]], int]:
    """返回 (配对列表, 未配对事件数)，索引是 counts.reshape(-1) 的平坦下标。

    配对规则（plan 04 §4.2）：同一 `(k, x 桶, s)` 纤维内，按时间顺序把 hold 起点与
    其后最近的未占用 hold 终点配对；配不上的（畸形 Hold / 终点越界）**不修复**，
    只计入 unpaired（如实报告，修复属 plan 05）。
    """
    shape = counts.shape
    t_dim, x_dim, s_dim = int(shape[1]), int(shape[2]), int(shape[3])
    channels = int(shape[4])
    hold = int(CHANNEL_INDEX[NoteType.HOLD])
    starts = torch.nonzero(counts[..., hold] > 0, as_tuple=False)
    ends = torch.nonzero(counts[..., HOLD_END_CHANNEL] > 0, as_tuple=False)
    ends_by_fiber: dict[tuple[int, int, int], list[int]] = {}
    for row in ends.tolist():
        ends_by_fiber.setdefault((int(row[0]), int(row[2]), int(row[3])), []).append(int(row[1]))
    for values in ends_by_fiber.values():
        values.sort()

    def flat(k: int, t: int, x: int, s: int, c: int) -> int:
        return ((((k * t_dim + t) * x_dim + x) * s_dim + s) * channels) + c

    used: dict[tuple[int, int, int], set[int]] = {}
    pairs: list[tuple[int, int]] = []
    starts_sorted = sorted(tuple(int(value) for value in row) for row in starts.tolist())
    for k, t, x, s in starts_sorted:
        key = (k, x, s)
        taken = used.setdefault(key, set())
        for index, end_time in enumerate(ends_by_fiber.get(key, [])):
            if index in taken or end_time <= t:
                continue
            taken.add(index)
            pairs.append((flat(k, t, x, s, hold), flat(k, end_time, x, s, HOLD_END_CHANNEL)))
            break
    n_ends = sum(len(values) for values in ends_by_fiber.values())
    unpaired = (len(starts_sorted) - len(pairs)) + (n_ends - len(pairs))
    return pairs, unpaired


def _units(
    counts: Tensor,
    granularity: Granularity,
    pairs: list[tuple[int, int]],
) -> tuple[list[list[int]], list[float]]:
    """把一张 `(K, T, X, S, C)` 计数张量切成遮盖单位（平坦下标 + 事件权重）。"""
    flat_counts = counts.reshape(-1)
    if granularity == "event":
        index_of_pair: dict[int, int] = {}
        units: list[list[int]] = []
        weights: list[float] = []
        for left, right in pairs:
            index_of_pair[left] = len(units)
            index_of_pair[right] = len(units)
            units.append([left, right])
            weights.append(float(flat_counts[left].item()) + float(flat_counts[right].item()))
        for cell in torch.nonzero(flat_counts > 0, as_tuple=False).reshape(-1).tolist():
            if int(cell) in index_of_pair:
                continue
            units.append([int(cell)])
            weights.append(float(flat_counts[cell].item()))
        return units, weights
    if granularity == "cell":
        cells = torch.nonzero(flat_counts > 0, as_tuple=False).reshape(-1).tolist()
        return [[int(cell)] for cell in cells], [float(flat_counts[cell].item()) for cell in cells]
    if granularity == "frame":
        k_dim, t_dim = int(counts.shape[0]), int(counts.shape[1])
        per_frame = counts.reshape(k_dim, t_dim, -1).sum(dim=-1)
        cells_per_frame = int(counts.shape[2]) * int(counts.shape[3]) * int(counts.shape[4])
        units = []
        weights = []
        for k, t in torch.nonzero(per_frame > 0, as_tuple=False).tolist():
            base = (int(k) * t_dim + int(t)) * cells_per_frame
            units.append([base + offset for offset in range(cells_per_frame)])
            weights.append(float(per_frame[k, t].item()))
        return units, weights
    raise ValueError(f"未知的遮盖粒度：{granularity!r}")


def flat_counts_sum(counts: Tensor, occlusion: Tensor) -> float:
    """被遮盖的事件数 = sum(counts * occlusion)（桶内计数按 n_j 计）。"""
    weights = counts.to(dtype=torch.float32) * occlusion.to(dtype=torch.float32)
    return float(weights.sum().item())


def occluded_event_share(counts: Tensor, occlusion: Tensor | None) -> float:
    """r = 被遮盖事件数 / 总事件数（**losses.py 重标定的唯一输入**）。

    总事件数为 0 时定义为 0.0（**不是** 0/0），此时遮盖没有意义。
    """
    total = float(counts.to(dtype=torch.float32).sum().item())
    if total <= 0.0 or occlusion is None:
        return 0.0
    return flat_counts_sum(counts, occlusion) / total


def neighbor_leak_rate(
    counts: Tensor,
    occlusion: Tensor,
    *,
    window: int = DEFAULT_LEAK_WINDOW,
) -> float:
    """「抄邻居」诊断（plan 04 §4.5 / M5）。

    定义：被遮盖事件中，**同一 `(k, x, s, c)` 纤维**在 tau 的 ±window 格内存在
    未遮盖事件的比例。按帧/按格遮盖时该指标高，意味着模型可以把邻格的观测直接抄过来，
    而不需要学任何补全能力。没有事件时定义为 0.0。
    """
    events = counts > 0
    hidden = events & occlusion
    total_hidden = int(hidden.sum().item())
    if total_hidden == 0:
        return 0.0
    visible = events & (~occlusion)
    neighbourhood = visible.clone()
    for shift in range(1, int(window) + 1):
        neighbourhood[..., shift:, :, :, :] |= visible[..., :-shift, :, :, :]
        neighbourhood[..., :-shift, :, :, :] |= visible[..., shift:, :, :, :]
    leaked = int((hidden & neighbourhood).sum().item())
    return leaked / total_hidden


def dilute_with_empty_tokens(counts: Tensor, occlusion: Tensor, *, seed: int) -> Tensor:
    """把**遮盖稀释到信息中性**：再遮一批空格 token，使「被遮 token 含事件的比例」≈ 全谱事件密度。

    为什么必须稀释：遮盖是**以事件为锚**选出来的（plan 04 §4.2 要求 hold 配对同遮），
    因此被遮 token 天然偏向「含事件」。若不稀释，`mask == 1` 几乎等价于「此处有事件」，
    模型只需「在 mask=1 处放质量」即可（事件项接近最优），**完全不需要看条件**——
    补全任务退化。稀释后，模型对「这个被遮 token 到底有没有事件」只能靠上下文与条件判断，
    补全才有内容可学。

    稀释目标是**信息中性**：令被遮 token 中含事件的比例回到全谱的
    `事件 token 数 / 全部 token 数`；这只增加**空格**的遮盖，
    因此**不改变**被监督的事件集合与遮盖比例 r。
    """
    k_dim, t_dim = int(counts.shape[0]), int(counts.shape[1])
    per_token_events = counts.reshape(k_dim, t_dim, -1).sum(dim=-1) > 0
    masked_token = occlusion.reshape(k_dim, t_dim, -1).any(dim=-1)
    total_tokens = k_dim * t_dim
    total_event_tokens = int(per_token_events.sum().item())
    n_event_masked = int((masked_token & per_token_events).sum().item())
    if total_event_tokens == 0 or n_event_masked == 0:
        return occlusion
    base_density = total_event_tokens / total_tokens
    target_masked = min(total_tokens, round(n_event_masked / base_density))
    need = target_masked - int(masked_token.sum().item())
    if need <= 0:
        return occlusion
    # 只能稀释**真正没有事件**的 token：否则会把未选中的事件也遮进去，
    # 实际遮盖比例 r 会超过请求值（遮盖比例契约会被破坏）。
    candidates = torch.nonzero(~masked_token & ~per_token_events, as_tuple=False)
    if candidates.numel() == 0:
        return occlusion
    order = np.random.default_rng(seed).permutation(int(candidates.shape[0]))[:need]
    picked = candidates[torch.as_tensor(order, dtype=torch.long)]
    new_tokens = torch.zeros_like(masked_token)
    new_tokens[picked[:, 0], picked[:, 1]] = True
    diluted = masked_token | new_tokens
    return diluted.reshape(k_dim, t_dim, 1, 1, 1).expand_as(counts).clone()


def close_hold_pairs(counts: Tensor, occlusion: Tensor) -> Tensor:
    """把遮盖在 **token 级**收口：Hold 配对两端的 token 必须同遮或同不遮。

    动机（实测 2026-09-27，真实谱面）：`expand_to_tokens` 按 `(k, tau)` token 扩张，
    而长 Hold 的起点与终点可以落在不同 token。只要起点所在 token 里**另有**一个事件被选中，
    扩张就把该 token 整体遮住，而终点所在的 token 未被选中 ⇒ 配对只被遮了一半。

    收口口径是 **token 级**而不是格子级：格子级补遮会在未被遮的 token 里留下
    「被遮的孤立格子」，那正是 `expand_to_tokens` 要消除的 mask 泄漏。

    ⚠️ 收口必须取**传递闭包**（2026-09-27 第四轮，真实批实测）：单趟遍历**不是不动点**。
    反例（3 个配对，token 图上成链）：配对 A = token(10, 19)、配对 B = token(19, 21)、
    配对 C = token(36, 38)，初始只遮了 token 21。单趟先看到 A（10 与 19 都未遮 ⇒ 不动），
    再看 B 时把 19 与 21 都遮上 ⇒ **A 的另一端 19 被 B 顺带遮住而 10 没遮**，
    A 反而被拆散。因此把每个 Hold 配对当作 token 图上的一条边，并查集求连通分量，
    再把**含已遮 token 的整个连通分量**遮住：这是「只加遮、不加泄漏」的最小不动点
    （任何满足「配对同遮或不遮」的解都必须对该蕴含关系封闭，而解不可能比种子更小，
    因为种子 token 里含被选中的事件）。

    Args:
        counts: `(K, T, X, S, C)` 计数张量。
        occlusion: 同形状的遮盖（**假定已是 token 级**）。

    Returns:
        同形状的遮盖；不动点未扩张时**原样返回**（不复制）。
    """
    pairs, _unpaired = _hold_pairs(counts)
    if not pairs:
        return occlusion
    shape = counts.shape
    k_dim, t_dim = int(shape[0]), int(shape[1])
    cells_per_token = int(shape[2]) * int(shape[3]) * int(shape[4])
    per_token = occlusion.reshape(k_dim, t_dim, -1).any(dim=-1)
    flat_tokens = per_token.reshape(-1)

    # 并查集只登记「参与配对的 token」：不参加任何配对的 token 无需传播，
    # 这样每窗的成本只与 Hold 配对数有关，与大 K×T 无关。
    parent: dict[int, int] = {}

    def find(token: int) -> int:
        root = token
        while parent[root] != root:
            root = parent[root]
        while parent[token] != root:  # 路径压缩
            parent[token], token = root, parent[token]
        return root

    for left, right in pairs:
        left_token = left // cells_per_token
        right_token = right // cells_per_token
        parent.setdefault(left_token, left_token)
        parent.setdefault(right_token, right_token)
        root_left = find(left_token)
        root_right = find(right_token)
        if root_left != root_right:
            parent[root_left] = root_right

    # 种子 = 已遮 token 所在分量；整个分量都必须遮住（配对同遮的最小闭包）。
    seeds = {find(token) for token in parent if bool(flat_tokens[token])}
    if not seeds:
        return occlusion
    changed = False
    for token in parent:
        if find(token) in seeds and not bool(flat_tokens[token]):
            flat_tokens[token] = True
            changed = True
    if not changed:
        return occlusion
    return per_token.reshape(k_dim, t_dim, 1, 1, 1).expand_as(counts).clone()


def expand_to_tokens(counts: Tensor, occlusion: Tensor) -> Tensor:
    """把格子级遮盖扩张到整个 `(k, tau)` token（含该 token 的全部空格）。

    这是**防泄漏**的关键一步：格子级遮盖会把「哪些格子有事件」直接暴露在 mask 通道里，
    补全任务于是退化成「照抄 mask」（`mask_leak == 1.0`）。扩张后 mask 只表示
    「这一段未被观测」，模型必须靠上下文与条件把事件位置补出来。
    """
    k_dim, t_dim = int(counts.shape[0]), int(counts.shape[1])
    per_token = occlusion.reshape(k_dim, t_dim, -1).any(dim=-1)
    return per_token.reshape(k_dim, t_dim, 1, 1, 1).expand_as(counts).clone()


def _block_occlusion(
    counts: Tensor,
    *,
    ratio: float,
    seed: int,
    block_tau: int = BLOCK_TAU,
    block_x: int = BLOCK_X,
) -> tuple[Tensor, int, int]:
    """按 (τ, x) 小块遮盖（**块内所有格子，含空格**）。

    返回 `(occlusion, 块总数, 被选中的块数)`。

    为什么不能复用 `_units` 的表示：那套表示把每个单位展开成**平坦下标列表**，而块状粒度下
    单位总数 × 每单位格数 = 整张张量（K·T·X·S·C，真实窗口约 1.2e7）⇒ 会构造上千万个 Python int。
    这里改为**只对选中的块做切片赋值**（O(块数)），权重用一次分块求和预先算好。
    """
    k_dim, t_dim, x_dim = int(counts.shape[0]), int(counts.shape[1]), int(counts.shape[2])
    cells = counts.reshape(k_dim, t_dim, x_dim, -1)
    t_starts = list(range(0, t_dim, block_tau))
    x_starts = list(range(0, x_dim, block_x))
    # ⚠️ **必须向量化**：按块循环求和是 K×⌈T/dt⌉×⌈X/dx⌉ 次张量归约（真实窗口约 1.9 万次），
    # 实测把步时从 0.06 s 拖到 0.8 s（浪费 13 倍）。这里一次 reshape+sum 算完全部块权重。
    n_t, n_x = len(t_starts), len(x_starts)
    channels = int(cells.shape[-1])
    if n_t * block_tau == t_dim and n_x * block_x == x_dim:
        weights = (
            cells.reshape(k_dim, n_t, block_tau, n_x, block_x, channels)
            .sum(dim=(2, 4, 5))
            .to(torch.float64)
            .numpy()
        )
    else:  # 不整除时退回逐块（真实网格 192/4、128/32 都整除，但不要依赖它）
        weights = np.zeros((k_dim, n_t, n_x), dtype=np.float64)
        for ti, t0 in enumerate(t_starts):
            for xi, x0 in enumerate(x_starts):
                weights[:, ti, xi] = (
                    cells[:, t0 : t0 + block_tau, x0 : x0 + block_x].sum(dim=(1, 2, 3)).numpy()
                )
    occlusion = torch.zeros(counts.shape, dtype=torch.bool)
    flat = weights.reshape(-1)
    target = float(ratio) * float(counts.sum().item())
    accumulated = 0.0
    chosen = 0
    # ⚠️ 与 `_units` 路径一致：**先洗牌再按权重累积**（同一 seed 结果可复现）
    for position in np.random.default_rng(seed).permutation(flat.size):
        if accumulated >= target:
            break
        blk_k, blk_ti, blk_xi = np.unravel_index(int(position), weights.shape)
        t0 = t_starts[int(blk_ti)]
        x0 = x_starts[int(blk_xi)]
        occlusion[int(blk_k), t0 : t0 + block_tau, x0 : x0 + block_x] = True
        accumulated += float(flat[int(position)])
        chosen += 1
    return occlusion, int(flat.size), int(chosen)


def build_occlusion(
    counts: Tensor,
    *,
    ratio: float,
    granularity: Granularity = "event",
    token_block: bool = True,
    dilute: bool = True,
    seed: int = 0,
) -> tuple[Tensor, OcclusionStats]:
    """为一张 `(K, T, X, S, C)` 计数张量构造遮盖通道（True = 被遮盖）。

    Args:
        counts: 桶内计数（plan 03 产出），非负。
        ratio: 请求遮盖的事件比例 r in [0, 1]；实际比例由单位粒度决定，如实回报。
        granularity: "event"（默认，契约路径）/ "frame" / "cell"（消融臂）。
        token_block: 是否把遮盖扩张到整个 `(k, tau)` token（**默认 True，防 mask 泄漏**）。
            设为 False 得到 plan 04 §4.2 的**字面**口径（只遮有事件的格子）——
            它会令 `mask_leak == 1.0`、补全任务退化成照抄 mask，仅用于泄漏度量与消融。
        seed: 选择遮盖单位的随机种子（同一 seed 结果可复现）。
    """
    _check_counts(counts)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio 必须在 [0, 1]，得到 {ratio!r}")
    total_events = float(counts.sum().item())
    weights: list[float] = []
    pairs, unpaired = _hold_pairs(counts)
    occlusion = torch.zeros(counts.shape, dtype=torch.bool)
    n_units_total = 0
    n_units_chosen = 0
    chosen: list[int] = []
    units: list[list[int]] = []
    if granularity == "block":
        # 块状粒度走**独立路径**：不做 token 扩张、不做稀释（块内本来就含空格）。
        # 统计里的 units 用「块」计（见 `_block_occlusion` 的说明：不能展开成平坦下标）。
        occlusion, n_units_total, n_units_chosen = _block_occlusion(counts, ratio=ratio, seed=seed)
        # Hold 配对必须同遮（契约，RFC-0029 §3.3-2）。块状粒度下按**格子**补遮：
        # 每个配对独立判定、只补那一个端点格子 —— **不**扩张到整个 token（那是 event 粒度的做法，
        # 而块状粒度的设计本来就是「token 内允许孤立被遮格」）。门禁实测：不做这一步会直接
        # 抛「hold 配对点被拆散：起止平坦下标 … 的遮盖状态不一致」。
        closure = occlusion.reshape(-1)
        for left, right in pairs:
            if bool(closure[left]) != bool(closure[right]):
                closure[left] = True
                closure[right] = True
    else:
        units, weights_units = _units(counts, granularity, pairs)
        weights = weights_units
        n_units_total = len(units)
    if granularity != "block" and total_events > 0.0 and units and ratio > 0.0:
        order = np.random.default_rng(seed).permutation(len(units))
        target = float(ratio) * total_events
        accumulated = 0.0
        for position in order:
            if accumulated >= target:
                break
            index = int(position)
            chosen.append(index)
            accumulated += weights[index]
        n_units_chosen = len(chosen)
        flat = occlusion.reshape(-1)
        for index in chosen:
            flat[torch.as_tensor(units[index], dtype=torch.long)] = True
        if token_block:
            occlusion = expand_to_tokens(counts, occlusion)
            if dilute:
                occlusion = dilute_with_empty_tokens(counts, occlusion, seed=seed + 977)
            # ⚠️ 扩张是**按 (k, tau) token** 做的，而一个 Hold 的起点与终点可以落在
            # **不同 token**（长 Hold / 慢段落）。同一 token 里的另一个事件被选中时，
            # 扩张会把这个 token 整体遮住 ⇒「配对只有一端被遮」。实测（2026-09-27，真实谱面）：
            # 数据集在 index=12 的窗口上直接抛「hold 配对点被拆散」，真实数据通路的门禁装配失败。
            # 因此扩张之后必须**收口**（token 级，不产生半遮 token）；收口取**传递闭包**
            # （见 close_hold_pairs 的 docstring：单趟遍历不是不动点，一条链上会互相拆散）。
            # ⚠️ 只对**契约路径** `granularity="event"` 收口：`cell` / `frame` 是消融臂，
            # 它们的「实际 r ≈ 请求 r」契约优先于「Hold 配对不拆散」（那两条臂本就不以配对为单位）。
            if granularity == "event":
                occlusion = close_hold_pairs(counts, occlusion)
    n_occluded = int(flat_counts_sum(counts, occlusion))
    n_masked_cells = int(occlusion.sum().item())
    n_masked_with_event = int((occlusion & (counts > 0)).sum().item())
    masked_tokens = occlusion.reshape(int(counts.shape[0]), int(counts.shape[1]), -1).any(dim=-1)
    event_tokens = counts.reshape(int(counts.shape[0]), int(counts.shape[1]), -1).sum(dim=-1) > 0
    n_masked_tokens = int(masked_tokens.sum().item())
    n_masked_event_tokens = int((masked_tokens & event_tokens).sum().item())
    return occlusion, OcclusionStats(
        granularity=granularity,
        requested_ratio=float(ratio),
        ratio=(n_occluded / total_events) if total_events > 0.0 else 0.0,
        n_events=int(total_events),
        n_occluded=n_occluded,
        n_units=n_units_total,
        n_units_occluded=n_units_chosen,
        n_hold_pairs=len(pairs),
        n_hold_unpaired=unpaired,
        neighbor_leak=neighbor_leak_rate(counts, occlusion),
        n_masked_cells=n_masked_cells,
        mask_leak=(n_masked_with_event / n_masked_cells) if n_masked_cells else 0.0,
        n_masked_tokens=n_masked_tokens,
        mask_leak_tokens=(n_masked_event_tokens / n_masked_tokens) if n_masked_tokens else 0.0,
    )


def build_occlusion_batch(
    counts: Tensor,
    *,
    ratio: float,
    granularity: Granularity = "event",
    token_block: bool = True,
    dilute: bool = True,
    seed: int = 0,
    line_mask: Tensor | None = None,
) -> tuple[Tensor, OcclusionStats]:
    """对 `(B, K, T, X, S, C)` 逐样本构造遮盖通道，并汇总统计。

    padding 线（line_mask=False）**不参与**遮盖选择——它们的计数本就不该存在；
    若传入的计数在 padding 线上非零，直接抛错（静默忽略会掩盖上游的错位）。
    """
    _check_counts(counts)
    if counts.dim() != 6:
        raise ValueError(
            f"build_occlusion_batch 需要 (B, K, T, X, S, C)，得到 {tuple(counts.shape)}",
        )
    batch_size = int(counts.shape[0])
    if line_mask is not None:
        invalid = counts.to(dtype=torch.float32) * (~line_mask).reshape(
            batch_size,
            -1,
            1,
            1,
            1,
            1,
        )
        if float(invalid.sum().item()) > 0.0:
            raise ValueError("padding 线（line_mask=False）上出现非零计数：上游错位，拒绝静默忽略")
    masks: list[Tensor] = []
    stats: list[OcclusionStats] = []
    for index in range(batch_size):
        mask, one = build_occlusion(
            counts[index],
            ratio=ratio,
            granularity=granularity,
            token_block=token_block,
            dilute=dilute,
            seed=seed + index,
        )
        if line_mask is not None:
            # padding 线永远不参与遮盖（稀释是随机选 token 的，必须在此显式收回；
            # 否则「padding 线零贡献」的契约会被稀释悄悄破坏）。
            mask = mask & line_mask[index].reshape(-1, 1, 1, 1, 1)
        masks.append(mask)
        stats.append(one)
    n_events = sum(one.n_events for one in stats)
    n_occluded = sum(one.n_occluded for one in stats)
    n_masked_cells = sum(one.n_masked_cells for one in stats)
    aggregated = OcclusionStats(
        granularity=granularity,
        requested_ratio=float(ratio),
        ratio=(n_occluded / n_events) if n_events else 0.0,
        n_events=n_events,
        n_occluded=n_occluded,
        n_units=sum(one.n_units for one in stats),
        n_units_occluded=sum(one.n_units_occluded for one in stats),
        n_hold_pairs=sum(one.n_hold_pairs for one in stats),
        n_hold_unpaired=sum(one.n_hold_unpaired for one in stats),
        neighbor_leak=(
            sum(one.neighbor_leak * one.n_occluded for one in stats) / n_occluded
            if n_occluded
            else 0.0
        ),
        n_masked_cells=n_masked_cells,
        mask_leak=(
            sum(one.mask_leak * one.n_masked_cells for one in stats) / n_masked_cells
            if n_masked_cells
            else 0.0
        ),
        n_masked_tokens=sum(one.n_masked_tokens for one in stats),
        mask_leak_tokens=(
            sum(one.mask_leak_tokens * one.n_masked_tokens for one in stats) / n_masked_tokens
            if (n_masked_tokens := sum(one.n_masked_tokens for one in stats))
            else 0.0
        ),
    )
    return torch.stack(masks, dim=0), aggregated


def assert_hold_pairs_not_split(counts: Tensor, occlusion: Tensor) -> None:
    """契约断言：同一 `(k, x 桶, s)` 纤维上的 hold 配对点**不得只遮一半**。

    配对成功的 hold 起止对必须**同遮或同不遮**；未配对的（畸形 Hold）不受此约束，
    但会被 `OcclusionStats.n_hold_unpaired` 如实报出（不修复，修复属 plan 05）。
    """
    flat_occlusion = occlusion.reshape(-1)
    for left, right in _hold_pairs(counts)[0]:
        if bool(flat_occlusion[left].item()) != bool(flat_occlusion[right].item()):
            raise AssertionError(
                f"hold 配对点被拆散：起止平坦下标 {left} / {right} 的遮盖状态不一致",
            )


def sample_cosine_occlusion_ratio(
    *,
    seed: int | None = None,
    low: float = 0.15,
    high: float = 0.95,
    full_mask_prob: float = 0.0,
) -> float:
    """MDLM 式连续余弦遮盖比例调度（RFC-0043 / RFC-0050 R2）。

    当 `full_mask_prob > 0` 时，独立于窗口密度以概率 `full_mask_prob` 返回 `1.0`，
    否则按 `u ~ U(0, 1) -> clamp(cos(pi/2 * u), low, high)` 采样部分遮盖比例。
    """
    if not 0.0 <= full_mask_prob <= 1.0:
        raise ValueError(f"full_mask_prob 必须在 [0, 1]，得到 {full_mask_prob!r}")
    rng = random.Random(seed)
    if full_mask_prob > 0.0 and rng.random() < float(full_mask_prob):
        return 1.0
    u = rng.random()
    raw = math.cos(0.5 * math.pi * u)
    return max(float(low), min(float(high), raw))


def _hold_pairs_from_sparse(
    shape: tuple[int, int, int, int, int],
    nz_idx: NDArray[np.int64],
) -> list[tuple[int, int]]:
    """按非零平坦下标重建与 :func:`_hold_pairs` 逐位一致的 Hold 配对 `(left_flat, right_flat)`。"""
    if nz_idx.size == 0:
        return []
    _k_dim, t_dim, x_dim, s_dim, channels = (int(d) for d in shape)
    hold = int(CHANNEL_INDEX[NoteType.HOLD])
    hold_end = int(HOLD_END_CHANNEL)
    idx_sorted = nz_idx if bool(np.all(nz_idx[:-1] <= nz_idx[1:])) else np.sort(nz_idx)
    c_arr = idx_sorted % channels
    rem = idx_sorted // channels
    s_arr = rem % s_dim
    rem = rem // s_dim
    x_arr = rem % x_dim
    rem = rem // x_dim
    t_arr = rem % t_dim
    k_arr = rem // t_dim

    ends_by_fiber: dict[tuple[int, int, int], list[int]] = {}
    end_positions = np.flatnonzero(c_arr == hold_end)
    for pos in end_positions:
        key = (int(k_arr[pos]), int(x_arr[pos]), int(s_arr[pos]))
        ends_by_fiber.setdefault(key, []).append(int(t_arr[pos]))

    used: dict[tuple[int, int, int], set[int]] = {}
    pairs: list[tuple[int, int]] = []
    start_positions = np.flatnonzero(c_arr == hold)
    for pos in start_positions:
        k_val = int(k_arr[pos])
        t_val = int(t_arr[pos])
        x_val = int(x_arr[pos])
        s_val = int(s_arr[pos])
        key = (k_val, x_val, s_val)
        taken = used.setdefault(key, set())
        for end_idx, end_t in enumerate(ends_by_fiber.get(key, ())):
            if end_idx in taken or end_t <= t_val:
                continue
            taken.add(end_idx)
            left_flat = int(idx_sorted[pos])
            right_flat = (
                (((k_val * t_dim + end_t) * x_dim + x_val) * s_dim + s_val) * channels
            ) + hold_end
            pairs.append((left_flat, right_flat))
            break
    return pairs


def _close_paired_token_components(
    masked_flat: NDArray[np.bool_],
    components: Sequence[tuple[int, ...]],
) -> None:
    """在 token 图连通分量上将已遮 Hold 配对传播闭包（与 `close_hold_pairs` 等价）。"""
    for comp in components:
        if any(bool(masked_flat[tok]) for tok in comp):
            for tok in comp:
                masked_flat[tok] = True


def _paired_token_components(
    pairs: Sequence[tuple[int, int]],
    cells_per_token: int,
) -> list[tuple[int, ...]]:
    """预处理 Hold 配对 token 的连通分量（仅含参与配对的 token）。"""
    if not pairs:
        return []
    parent: dict[int, int] = {}

    def _find(token: int) -> int:
        root = token
        while parent[root] != root:
            root = parent[root]
        while parent[token] != root:
            parent[token], token = root, parent[token]
        return root

    for left, right in pairs:
        lt = left // cells_per_token
        rt = right // cells_per_token
        parent.setdefault(lt, lt)
        parent.setdefault(rt, rt)
        rl = _find(lt)
        rr = _find(rt)
        if rl != rr:
            parent[rl] = rr

    groups: dict[int, list[int]] = {}
    for token in parent:
        groups.setdefault(_find(token), []).append(token)
    return [tuple(tokens) for tokens in groups.values()]


def assert_hold_pairs_not_split_sparse(
    shape: tuple[int, int, int, int, int],
    nz_idx: NDArray[np.int64],
    token_mask: NDArray[np.bool_],
) -> None:
    """契约断言（稀疏 O(nnz) 版）：Hold 配对两端的 token 遮盖状态必须一致。"""
    if nz_idx.size == 0:
        return
    cells_per_token = int(shape[2]) * int(shape[3]) * int(shape[4])
    flat_token = token_mask.reshape(-1)
    for left, right in _hold_pairs_from_sparse(shape, nz_idx):
        if bool(flat_token[left // cells_per_token]) != bool(flat_token[right // cells_per_token]):
            raise AssertionError(
                f"hold 配对点被拆散：起止平坦下标 {left} / {right} 的遮盖状态不一致",
            )


def _select_components_uniform(
    total_slots: int,
    multi_comps: Sequence[tuple[int, ...]],
    *,
    target_count: int,
    rng: np.random.Generator,
) -> NDArray[np.bool_]:
    """在不相交的（单点 ∪ Hold 连通分量）集合上均匀随机抽取遮盖，并严格保 `< total_slots`。"""
    masked = np.zeros(total_slots, dtype=np.bool_)
    if total_slots <= 0 or target_count <= 0:
        return masked
    if not multi_comps:
        take = min(max(total_slots - 1, 1), target_count)
        masked[rng.permutation(total_slots)[:take]] = True
        return masked
    in_multi = np.zeros(total_slots, dtype=np.bool_)
    for comp in multi_comps:
        for slot in comp:
            in_multi[slot] = True
    singletons = np.flatnonzero(~in_multi)
    n_single = int(singletons.size)
    n_comp = n_single + len(multi_comps)
    if n_comp <= 1:
        masked[:] = True
        return masked
    capped_target = min(max(total_slots - 1, 1), target_count)
    masked_count = 0
    for cid_raw in rng.permutation(n_comp):
        if masked_count >= capped_target:
            break
        cid = int(cid_raw)
        if cid < n_single:
            if masked_count + 1 >= total_slots and masked_count > 0:
                continue
            masked[singletons[cid]] = True
            masked_count += 1
        else:
            comp = multi_comps[cid - n_single]
            sz = len(comp)
            if masked_count + sz >= total_slots and masked_count > 0:
                continue
            for slot in comp:
                masked[slot] = True
            masked_count += sz
    return masked


def _sample_mixed_topology_mask(
    k_dim: int,
    t_dim: int,
    *,
    ratio: float,
    u: float,
    rng: np.random.Generator,
    cross_pairs: Sequence[tuple[int, int]],
    cells_per_token: int,
) -> NDArray[np.bool_]:
    """抽取全盲 / 前缀 / 区间填空混合拓扑遮盖，并闭合跨 token Hold 对。"""
    if u < 0.10:
        return np.ones((k_dim, t_dim), dtype=np.bool_)
    edge = min(8, max(1, t_dim // 4))
    hi_bound = max(edge, t_dim - edge)
    masked_2d = np.zeros((k_dim, t_dim), dtype=np.bool_)
    if u < 0.25:
        t_cut = min(max(round((1.0 - float(ratio)) * t_dim), edge), hi_bound)
        masked_2d[:, t_cut:] = True
    else:
        span = min(max(round(float(ratio) * t_dim), edge), hi_bound)
        t0 = int(rng.integers(0, max(1, t_dim - span + 1)))
        masked_2d[:, t0 : t0 + span] = True
    if cross_pairs:
        token_comps = _paired_token_components(cross_pairs, cells_per_token)
        flat_2d = masked_2d.reshape(-1)
        _close_paired_token_components(flat_2d, token_comps)
    return masked_2d


def _mcar_allow_full_mask(
    shape: tuple[int, int, int, int, int],
    nz_idx_i64: NDArray[np.int64],
    *,
    ratio: float,
    seed: int,
    seed_modulus: int,
    mixed_topology: bool = False,
    stage_slice_prob: float = 0.5,
) -> NDArray[np.bool_]:
    """RFC-0050 R2 / RFC-0054 P3：满足 MCAR 与 Hold 闭合的混合拓扑动态遮盖。"""
    k_dim, t_dim, x_dim, s_dim, channels = shape
    total_tokens = k_dim * t_dim
    if ratio <= 0.0 or total_tokens <= 0:
        return np.zeros((k_dim, t_dim), dtype=np.bool_)
    if ratio >= 1.0:
        return np.ones((k_dim, t_dim), dtype=np.bool_)
    rng = np.random.default_rng(int(seed) % int(seed_modulus))
    cells_per_token = x_dim * s_dim * channels
    pairs = _hold_pairs_from_sparse(shape, nz_idx_i64) if nz_idx_i64.size > 0 else []
    cross_pairs = [
        (lt, rt) for lt, rt in pairs if (lt // cells_per_token) != (rt // cells_per_token)
    ]

    if mixed_topology and t_dim >= 4:
        u = float(rng.random())
        if u < 0.35:
            return _sample_mixed_topology_mask(
                k_dim,
                t_dim,
                ratio=ratio,
                u=u,
                rng=rng,
                cross_pairs=cross_pairs,
                cells_per_token=cells_per_token,
            )

    if nz_idx_i64.size == 0:
        n_mask = min(max(total_tokens - 1, 1), max(1, round(float(ratio) * total_tokens)))
        masked_empty = np.zeros(total_tokens, dtype=np.bool_)
        masked_empty[rng.permutation(total_tokens)[:n_mask]] = True
        return masked_empty.reshape(k_dim, t_dim)

    if abs(float(stage_slice_prob) - 0.5) < 1e-9:
        use_stage_slice = k_dim > 1 and t_dim >= 16 and (((int(seed) // 7) & 1) == 1)
    else:
        threshold = round(max(0.0, min(1.0, float(stage_slice_prob))) * 1000.0)
        use_stage_slice = k_dim > 1 and t_dim >= 16 and (((int(seed) // 7) % 1000) < threshold)
    if use_stage_slice:
        tau_pairs = [
            ((lt // cells_per_token) % t_dim, (rt // cells_per_token) % t_dim)
            for lt, rt in cross_pairs
        ]
        tau_multi = [c for c in _paired_token_components(tau_pairs, 1) if len(c) >= 2]
        if len(tau_multi) * 2 < t_dim:
            target_t = min(max(t_dim - 1, 1), max(1, round(float(ratio) * t_dim)))
            masked_tau = _select_components_uniform(
                t_dim, tau_multi, target_count=target_t, rng=rng
            )
            if not bool(masked_tau.all()):
                return np.broadcast_to(masked_tau.reshape(1, t_dim), (k_dim, t_dim)).copy()

    token_multi = [c for c in _paired_token_components(cross_pairs, cells_per_token) if len(c) >= 2]
    target_tok = min(max(total_tokens - 1, 1), max(1, round(float(ratio) * total_tokens)))
    return _select_components_uniform(
        total_tokens, token_multi, target_count=target_tok, rng=rng
    ).reshape(k_dim, t_dim)


def build_event_token_occlusion_from_sparse(  # noqa: PLR0912, PLR0915
    shape: tuple[int, int, int, int, int],
    nz_idx: NDArray[np.int64],
    nz_val: NDArray[np.int64],
    *,
    ratio: float,
    seed: int,
    max_attempts: int = 8,
    seed_step: int = 0x9E3779B1,
    seed_modulus: int = 1 << 32,
    allow_full_mask: bool = False,
    mixed_topology: bool = False,
    stage_slice_prob: float = 0.5,
) -> tuple[NDArray[np.bool_], int, bool]:
    r"""`O(nnz + K·T)` 稀疏事件 token 遮盖（与稠密 `_window_occlusion` + `event` 逐位等价）。

    `allow_full_mask=True`（RFC-0048 R3 / RFC-0050 R2 MCAR 扩展）时：
    - `ratio >= 1.0` 时对任意窗口（含空窗）直接返回全 `True`，使全遮盖概率与事件数 $N$ 无关；
    - `0 < ratio < 1` 时在 Hold 连通分量 ∪ 单 token（含空白）上均匀随机抽样遮盖（50% 整舞台时间片、50% 逐 token），消除密度相关的选择性泄漏。

    返回 `(token_mask (K, T) bool, 尝试次数, 是否退化为 r==0)`；
    调用方将其 broadcast 至 `shape` 后与稠密参考路径 `torch.equal`。
    """
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio 必须在 [0, 1]，得到 {ratio!r}")
    k_dim, t_dim, x_dim, s_dim, channels = (int(d) for d in shape)
    nz_idx_i64 = np.asarray(nz_idx, dtype=np.int64)
    nz_val_i64 = np.asarray(nz_val, dtype=np.int64)
    pos_mask = nz_val_i64 > 0
    if not bool(np.all(pos_mask)):
        nz_idx_i64 = nz_idx_i64[pos_mask]
        nz_val_i64 = nz_val_i64[pos_mask]
    if nz_idx_i64.size > 1 and not bool(np.all(nz_idx_i64[:-1] <= nz_idx_i64[1:])):
        order_nz = np.argsort(nz_idx_i64)
        nz_idx_i64 = nz_idx_i64[order_nz]
        nz_val_i64 = nz_val_i64[order_nz]

    total_events_f32 = float(np.sum(nz_val_i64, dtype=np.float32))
    total_events = float(nz_val_i64.sum())
    if allow_full_mask:
        return (
            _mcar_allow_full_mask(
                (k_dim, t_dim, x_dim, s_dim, channels),
                nz_idx_i64,
                ratio=float(ratio),
                seed=int(seed),
                seed_modulus=int(seed_modulus),
                mixed_topology=mixed_topology,
                stage_slice_prob=float(stage_slice_prob),
            ),
            1,
            False,
        )
    if ratio <= 0.0:
        return np.zeros((k_dim, t_dim), dtype=np.bool_), 1, False
    if total_events <= 0.0 or nz_idx_i64.size == 0:
        return np.zeros((k_dim, t_dim), dtype=np.bool_), 1, False

    cells_per_token = x_dim * s_dim * channels
    pairs = _hold_pairs_from_sparse((k_dim, t_dim, x_dim, s_dim, channels), nz_idx_i64)
    val_by_flat = {
        int(i): float(v) for i, v in zip(nz_idx_i64.tolist(), nz_val_i64.tolist(), strict=True)
    }

    paired_cells: set[int] = set()
    unit_tokens: list[tuple[int, ...]] = []
    weights: list[float] = []
    for left, right in pairs:
        paired_cells.add(left)
        paired_cells.add(right)
        lt = left // cells_per_token
        rt = right // cells_per_token
        unit_tokens.append((lt,) if lt == rt else (lt, rt))
        weights.append(val_by_flat[left] + val_by_flat[right])
    for cell_int, val_f in val_by_flat.items():
        if cell_int in paired_cells:
            continue
        unit_tokens.append((cell_int // cells_per_token,))
        weights.append(val_f)

    total_tokens = k_dim * t_dim
    nz_tokens = nz_idx_i64 // cells_per_token
    flat_event_tokens = np.zeros(total_tokens, dtype=np.bool_)
    flat_event_tokens[nz_tokens] = True
    total_event_tokens = int(flat_event_tokens.sum())
    components = _paired_token_components(pairs, cells_per_token)
    target = float(ratio) * total_events
    nz_val_f32 = nz_val_i64.astype(np.float32)

    for attempt in range(max(1, int(max_attempts))):
        cand_seed = (int(seed) + attempt * int(seed_step)) % int(seed_modulus)
        order = np.random.default_rng(cand_seed).permutation(len(unit_tokens))
        masked_flat = np.zeros(total_tokens, dtype=np.bool_)
        accumulated = 0.0
        for position in order:
            if accumulated >= target:
                break
            idx = int(position)
            accumulated += weights[idx]
            for tok in unit_tokens[idx]:
                masked_flat[tok] = True

        n_event_masked = int((masked_flat & flat_event_tokens).sum())
        if total_event_tokens > 0 and n_event_masked > 0:
            base_density = total_event_tokens / total_tokens
            target_masked = min(total_tokens, round(n_event_masked / base_density))
            need = target_masked - int(masked_flat.sum())
            if need > 0:
                candidates = np.flatnonzero((~masked_flat) & (~flat_event_tokens))
                if candidates.size > 0:
                    perm = np.random.default_rng(cand_seed + 977).permutation(int(candidates.size))[
                        :need
                    ]
                    masked_flat[candidates[perm]] = True

        if components:
            _close_paired_token_components(masked_flat, components)

        n_occluded_f32 = float(np.sum(nz_val_f32[masked_flat[nz_tokens]], dtype=np.float32))
        if allow_full_mask or (n_occluded_f32 / total_events_f32) < 1.0:
            return masked_flat.reshape(k_dim, t_dim), attempt + 1, False

    return np.zeros((k_dim, t_dim), dtype=np.bool_), max(1, int(max_attempts)), True


def mask_semantics(
    counts: Tensor,
    occlusion: Tensor,
    line_mask: Sequence[bool] | None = None,
) -> dict[str, int]:
    """三个 mask 的语义分离自检：返回各自的统计（测试与日志用，**不做任何运算**）。"""
    weights = counts.to(dtype=torch.float32) * occlusion.to(dtype=torch.float32)
    stats = {
        "n_occluded_cells": int((occlusion & (counts > 0)).sum().item()),
        "n_observed_cells": int(((~occlusion) & (counts > 0)).sum().item()),
        "n_occluded_events": int(weights.sum().item()),
        "n_masked_cells": int(occlusion.sum().item()),
    }
    if line_mask is not None:
        stats["n_padding_lines"] = int(sum(1 for flag in line_mask if not flag))
    return stats


__all__ = [
    "DEFAULT_FULL_MASK_PROB",
    "DEFAULT_LEAK_WINDOW",
    "Granularity",
    "OcclusionStats",
    "assert_hold_pairs_not_split",
    "assert_hold_pairs_not_split_sparse",
    "build_event_token_occlusion_from_sparse",
    "build_occlusion",
    "build_occlusion_batch",
    "close_hold_pairs",
    "dilute_with_empty_tokens",
    "expand_to_tokens",
    "flat_counts_sum",
    "mask_semantics",
    "neighbor_leak_rate",
    "occluded_event_share",
    "sample_cosine_occlusion_ratio",
]
