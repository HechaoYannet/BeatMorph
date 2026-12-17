# RFC-0056 — 反音频瞬态记忆化、高遮盖自适应空间校准、EMA 与双优快照（C5）

- 状态：采纳 ｜ 提出日期：2026-12-17 ｜ 决定日期：2026-12-17
- 提出者：Antigravity（基于 `C4 / RFC-0055` 六大支柱机制诊断、源码旁路缺陷排查与八臂 W7900D 受控消融）
- 影响模块：`beatmorph/generation/model.py`、`beatmorph/infra/config/schema.py`、`beatmorph/infra/checkpoint.py`、`beatmorph/infra/train_loop.py`、`configs/phigros_masked_5800_rfc0056_amd.yaml`

---

## 1. 背景：C4 (`RFC-0055`) 6-Epoch 复盘与隐蔽代码缺陷

`RFC-0055` (`C4`) 6-Epoch 全量训练（`120,200` 步，`SKIP=0`）验证了多尺度非对称 `Audio-ALiBi`、`occ_cond`、`cum_audio_trans` 与 `chord_aux` 的机制成功：`cross_audio` 平均滞后从 `496.6 ms` 收敛至 `279.7 ms`（最快头 `72.4 ms`），盲生 `all_cross_audio` 因果贡献提升 `2.15×`（`+0.0215 → +0.0462`），`chord_head` AUROC 达 `0.834 / 0.795`，本地 E2E `.pez` 审计在 OOD 曲 `83696` 上将 `F1@50` 提升 `+0.0463`（`0.6239 → 0.6702`）、多押率由 `30.2% → 41.8%`。

然而，`C4` 在中后期（`step 30k / 53k → 120k`）出现明显盲生退化：`val/blind_ratio` 由最低 `0.44989 @ step 30k`（因仅有单 `best.pt` 被轮转丢弃）→ `0.45808 @ step 53k` → `0.48403 @ step 120k`（`+0.02595`）。六大支柱机制诊断与 `D1/D2/D3` 定位出两条精确根因：

1. **双工况空间校准悖论（占退化 57%）**：固定 `x_smooth_sigma_bins=0.50` 在 `occ50` 局部上下文下偏软（`gap_x = -0.341`，最优 `T_x=0.85`），而在 `blind` 全遮盖下严重过自信（`gap_x: +0.289 → +0.510`，`ce_x: 4.393 → 4.540`，`x@4` 反升 `0.158 → 0.160`，其中 `71%` 可仅靠 `T_x=1.50` 挽回）。
2. **`_compute_audio_transients` 隐蔽代码缺陷（占退化 39%）**：`beatmorph/generation/model.py` 中 `_compute_audio_transients` 直接调用 `self.audio_norm(batch.audio_emb)`，**完全绕过了 `_semantic_audio_normed`** 的 `audio_time_mask` 与 `audio_feat_dropout`，且 `chan_fc1` 的 `audio_trans` 旁路零 Dropout。在 5.4K 谱面累计 12 个 Epoch（`C3 + C4`）上，4096-d MERT 瞬态特征成为无阻尼的记忆化通道：`head_audio_trans_byp` 因果依赖暴涨 `3.5×`（`0.033 → 0.115`），盲生 Train–Val 泛化差从 `+0.0676 (C3) → +0.0762 (C4@53k) → +0.12338 (C4@120k)`（`ce_x` 差达 `+0.848`）。
3. **单快照遗失与权重抖动**：`D2` 模型汤（`0.70*C4_53k + 0.30*C4_120k`）免费改善 `occ50`（`0.26182 → 0.26070`），说明引入 EMA 与独立 `best_blind.pt` 快照可兼得低方差与盲生最优解。

---

## 2. 提议与八臂 W7900D 受控消融证据

针对上述根因，提出并在 W7900D 上完成 8 臂受控筛选（每臂 `3,000` 步 @ `B=32`，全量 512 窗 `occ50 / stage50 / blind` + 256 窗 `train_probe` 泛化差 + 因果消融，统一对比 RAW 与 EMA 权重）：

| 消融臂 | 改动要点 | `occ50` | `stage50` | **`blind`** | `comp (50/50)` | `blind ce_chan (c1)` | `blind ce_x (gapX)` | `trValBl` | `ca_abl` | 结论 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `F0_ctrl_c4` | C4 对照续训 | `0.26386` | `0.26810` | `0.47060` | `0.36723` | `0.907 (0.670)` | `4.448 (+0.371)` | `+0.09517` | `+0.0424` | 基线 |
| `F1_n1_adapt_x` | N1-v1 (`occ>0.5`, `0.45→1.40`) | `0.27358` | `0.27737` | `0.46463` | `0.36910` | `0.899 (0.671)` | `4.407 (+0.017)` | `+0.05455` | `+0.0313` | `occ>0.5` 污染 `occ50` |
| `F2_n1_n2_audioreg` | + N2-v1 (`0.12/0.30/0.50/0.25/wd0.05`) | `0.26841` | `0.27352` | `0.46279` | `0.36560` | `0.896 (0.678)` | `4.380 (-0.009)` | `+0.04693` | `+0.0191` | 过正则略压 `cross_audio` |
| `F3_n1_n2_n3_full` | + N3 盲生跨线门抑制 | `0.26635` | `0.27288` | `0.46416` | `0.36526` | `0.897 (0.673)` | `4.383 (-0.014)` | `+0.04495` | `-0.0048` | **证伪放弃** |
| `F4_full_from_c3` | F3 改从 C3 热启动 | `0.26894` | `0.27622` | `0.46174` | `0.36534` | `0.886 (0.669)` | `4.368 (-0.034)` | `+0.03174` | `-0.0197` | **N3 证伪，C3 起点有效** |
| `G1_v2_from_c4` | N1-v2 (`occ>0.85`, `0.40→1.25`) + N2-v2, 从 C4 | **`0.25699`** | **`0.26312`** | `0.46192` | `0.35945` | `0.897 (0.677)` | `4.370 (+0.023)` | `+0.05941` | `+0.0248` | `occ50` 极优，盲生受 C4 残留拖累 |
| **`G2_v2_from_c3`** | **N1-v2 + N2-v2 (`0.08/0.22/0.35/0.20/wd0.03`), 从 C3** | **`0.25880`** | **`0.26519`** | **`0.45842`** | **`0.35861`** | **`0.880 (0.676)`** | **`4.341 (-0.018)`** | **`+0.04446`** | `+0.0055` | **锁定胜出 (`C5`)** |
| `G3_mild_from_c3` | 轻度 N2 (`0.06/0.18/0.25/0.15/wd0.02`), 从 C3 | `0.25858` | `0.26464` | `0.45874` | `0.35866` | `0.879 (0.677)` | `4.344 (-0.025)` | `+0.04405` | `+0.0057` | 几乎打平，略逊 `blind` |

### 采纳的 5 项落地改动

1. **N1-v2 高遮盖自适应空间平滑（`model.x_smooth_blind_sigma_bins`）**：仅在 `occ_frac > 0.85` 区间线性插值 `alpha = clamp((occ_frac - 0.85) / 0.15, 0, 1)`，将目标分布由 `sigma=0.40` 过渡至 `sigma=1.25`（严格保概率和为 1）。既彻底消除 `F1/F2` 对 `occ50` 锐度的软化（`occ50: 0.268 → 0.257–0.259`），又把盲生 `gap_x` 从 `+0.371` 校准至 `-0.018`。
2. **N2-v2 封堵音频瞬态旁路正则化（`model.audio_noise_std` / `audio_trans_regularize` / `audio_trans_dropout` + `optim.audio_weight_decay`）**：在 `_compute_audio_transients` 计算差分前对归一化音频帧施加与主语义流一致的 Gaussian 噪声（`0.08`）+ 通道级空间 Dropout（`0.22`），并在差分后施加时间掩码（`0.35`）与瞬态分支 Dropout（`0.20`）；优化器为 `audio_proj / audio_trans_proj / audio_trans_head_proj / head.cum_audio_proj` 施加独立权衰 `audio_weight_decay=0.03`（`alibi`、`line_blind_suppress` 及 norm/bias/gate 归入 `wd=0`）。
3. **关闭 N3（`blind_line_gate_suppression=false`）**：机制字段保留默认 `False` 以利复现与对照，但正式配置禁用（`F3/F4` 实证导致 `all_cross_audio` 因果贡献翻负并损害盲生指标）。
4. **fp32 GPU EMA（`optim.ema_decay=0.999`）**：8/8 消融臂上 EMA 权重全面优于 RAW；在训练循环中维护低开销 fp32 影子副本（~74 MB，`_foreach_*` 单核更新），`val`、`e2e`、`best.pt` 与 `best_blind.pt` 均使用 EMA 权重，步级 checkpoint 在 `extra["ema_state"]` 中保存以便无缝续训。
5. **双优快照保存（`best.pt` + `best_blind.pt`）与干净 `C3` 热启动**：新增 `BEST_BLIND_CHECKPOINT_NAME = "best_blind.pt"`（独立按 `val/blind_ratio` 更新且旋转永不删除），避免重演 `C4 @ step 30k` 最优盲生点被轮转丢弃；`C5` 从 `C3 best.pt` 外科热启动（避开 `C4` 残留记忆化），以 `lr=1.6e-4 → 1.6e-5` 跑 `70,100` 步（`3.5` Epoch @ `B=32`，~4.0 h）。

---

## 3. 备选方案与放弃理由

- **从 `C4 best.pt` 继续微调（`G1_v2_from_c4`）**：`occ50` 略低 `0.0018`，但 `blind` 显著落后 `+0.0035`、`ce_chan` 落后 `+0.017`、`ce_x` 落后 `+0.029` 且 `trValBl` 仍高出 `34%`——`C4` 权重里已固化的音频特征记忆化难以在短程微调中彻底洗净。
- **启用 `N3`（`blind_line_gate_suppression=true`）**：在 `F3/F4` 上压制跨线后模型退回局部线性惯性，`all_cross_audio` 因果贡献跌至负值，盲生总体变差，驳回。
- **盲生与半遮盖继续共用固定 `x_smooth=0.50`**：已在 `C4` 与 `F0` 证实无法兼顾两工况校准。

---

## 4. 后果与兼容

- 新增模型/优化器字段均有向后兼容默认值（`x_smooth_blind_sigma_bins=None`, `audio_noise_std=0.0`, `audio_trans_regularize=False`, `audio_trans_dropout=0.0`, `blind_line_gate_suppression=False`, `audio_weight_decay=None`, `ema_decay=0.0`），不改变任何既有测试与历史配置默认行为。
- `best.pt` 与 `best_blind.pt` 均写入 EMA 权重（纯权重快照，~74 MB），可直接被所有 E2E / 推理 / 可解释性脚本无缝载入。

---

## 5. 关联

- 上游机制与架构基座：[RFC-0055](RFC-0055-audio-rope-and-blind-alignment.md)
- 生产训练配置：[phigros_masked_5800_rfc0056_amd.yaml](../../configs/phigros_masked_5800_rfc0056_amd.yaml)
- 单元测试：[test_rfc0056_modules.py](../../tests/unit/generation/test_rfc0056_modules.py)
