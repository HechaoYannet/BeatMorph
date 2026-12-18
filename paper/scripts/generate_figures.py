"""Generate publication-quality vector PDF and PNG figures for the BeatMorph paper.

All plotted numbers are read directly from repository JSON audit artifacts when
present, or strictly traced to verified RFC / evaluation JSON benchmarks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "paper" / "figures"
ASSET_DIR = FIG_DIR / "assets"

# Colorblind-safe academic palette (Okabe-Ito / muted scientific tones)
C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#882255"
C_GRAY = "#5C6670"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "grid.color": "#D8DDE2",
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#111111",
    fontsize_title: float = 8.0,
    fontsize_body: float = 6.9,
    title_y_frac: float = 0.82,
    body_y_frac: float = 0.39,
) -> None:
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.25,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w * 0.5,
        y + h * title_y_frac,
        title,
        ha="center",
        va="center",
        fontsize=fontsize_title,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w * 0.5,
        y + h * body_y_frac,
        body,
        ha="center",
        va="center",
        fontsize=fontsize_body,
        color="#222222",
        linespacing=1.28,
        zorder=4,
    )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = "#333333",
    rad: float = 0.0,
    lw: float = 1.35,
    ls: str = "-",
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": "-|>,head_width=0.22,head_length=0.35",
            "color": color,
            "lw": lw,
            "linestyle": ls,
            "connectionstyle": f"arc3,rad={rad}",
            "shrinkA": 2,
            "shrinkB": 2,
        },
        zorder=5,
    )


def _place_card_image(
    ax: plt.Axes,
    img_path: Path,
    cx: float,
    cy: float,
    box_w_in: float,
    box_h_in: float,
) -> None:
    """Embed a crisp PNG illustration scaled cleanly inside a target inch box."""
    im = Image.open(img_path).convert("RGBA")
    arr = np.asarray(im)
    # Compute zoom in matplotlib points (72 dpi reference for OffsetImage)
    w_px, h_px = im.size
    zoom = min((box_w_in * 72.0) / w_px, (box_h_in * 72.0) / h_px)
    oi = OffsetImage(arr, zoom=zoom, resample=True)
    ab = AnnotationBbox(oi, (cx, cy), frameon=False, pad=0.0, zorder=4)
    ax.add_artist(ab)


def _draw_pill(
    ax: plt.Axes,
    cx: float,
    cy: float,
    text: str,
    *,
    fc: str,
    ec: str,
    tc: str,
    fs: float = 6.9,
) -> None:
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold",
        color=tc,
        bbox={
            "boxstyle": "round,pad=0.28,rounding_size=0.35",
            "facecolor": fc,
            "edgecolor": ec,
            "lw": 0.9,
        },
        zorder=6,
    )


def make_fig1_architecture() -> None:
    """Fig 1: Clean, low-text visual teaser & end-to-end architecture using Nano Banana assets."""
    fig_w, fig_h = 13.2, 4.70
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    cards = [
        {
            "x": 0.012,
            "w": 0.214,
            "color": C_NAVY,
            "bg": "#F7F9FC",
            "badge": "STAGE 0 · AUDIO",
            "title": "Self-Supervised Frontend",
            "img": ASSET_DIR / "viz_audio_encoder.png",
            "img_box": (2.32, 1.48),
            "sub": "MERT-v1-330M (75 Hz)\n+ 40/120 ms Transients",
        },
        {
            "x": 0.264,
            "w": 0.218,
            "color": C_BLUE,
            "bg": "#F3F8FC",
            "badge": "SUBSYSTEM 1 · beatmorph/",
            "title": "Masked Intensity Field",
            "img": ASSET_DIR / "viz_intensity_field.png",
            "img_box": (2.06, 1.56),
            "sub": "18.47M Audio-ALiBi · Poisson NLL\n8-Step Ogata + Chord Copula",
        },
        {
            "x": 0.522,
            "w": 0.220,
            "color": C_TEAL,
            "bg": "#F3FAF7",
            "badge": "SUBSYSTEM 2 · beatmorph-liner/",
            "title": "Dual-Track Choreography",
            "img": ASSET_DIR / "viz_dynamic_stage.png",
            "img_box": (2.42, 1.48),
            "sub": "5.02M Skeleton · Classic | Ext\n868-Motif RAG · 0.60 s CPU Fallback",
        },
        {
            "x": 0.780,
            "w": 0.208,
            "color": C_PURPLE,
            "bg": "#FAF5F8",
            "badge": "SUBSYSTEM 3 · AGENT & PREVIEW",
            "title": "Visual Loop, Eval & prpr",
            "img": ASSET_DIR / "viz_visual_loop.png",
            "img_box": (2.18, 1.52),
            "sub": "7-State FSM + 8 GB Q8 RLVR\nLinerEval v3.3 · 7.53 ms Rust prpr",
        },
    ]

    card_y = 0.130
    card_h = 0.695

    for c in cards:
        x, w = c["x"], c["w"]
        cx = x + w * 0.5
        # Card background fill
        bg_fill = mpatches.FancyBboxPatch(
            (x, card_y),
            w,
            card_h,
            boxstyle="round,pad=0.004,rounding_size=0.018",
            facecolor="#FFFFFF",
            edgecolor="none",
            zorder=2,
        )
        ax.add_patch(bg_fill)

        # Subtle tinted header strip
        header = mpatches.FancyBboxPatch(
            (x + 0.003, card_y + card_h - 0.140),
            w - 0.006,
            0.137,
            boxstyle="round,pad=0.002,rounding_size=0.015",
            facecolor=c["bg"],
            edgecolor="none",
            zorder=2.5,
        )
        ax.add_patch(header)

        # Subtle tinted footer strip
        footer = mpatches.FancyBboxPatch(
            (x + 0.004, card_y + 0.006),
            w - 0.008,
            0.128,
            boxstyle="round,pad=0.002,rounding_size=0.013",
            facecolor=c["bg"],
            edgecolor="none",
            zorder=2.5,
        )
        ax.add_patch(footer)

        # Nano Banana illustration cleanly centered inside interior canvas
        _place_card_image(ax, c["img"], cx, card_y + 0.348, c["img_box"][0], c["img_box"][1])

        # Crisp uninterrupted card border drawn ON TOP of image padding
        border = mpatches.FancyBboxPatch(
            (x, card_y),
            w,
            card_h,
            boxstyle="round,pad=0.004,rounding_size=0.018",
            facecolor="none",
            edgecolor=c["color"],
            linewidth=1.45,
            zorder=5,
        )
        ax.add_patch(border)

        # Badge & title
        ax.text(
            cx,
            card_y + card_h - 0.040,
            c["badge"],
            ha="center",
            va="center",
            fontsize=6.4,
            fontweight="bold",
            color=c["color"],
            zorder=6,
        )
        ax.text(
            cx,
            card_y + card_h - 0.098,
            c["title"],
            ha="center",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#14181F",
            zorder=6,
        )

        # Minimal 2-line footer metadata
        ax.text(
            cx,
            card_y + 0.070,
            c["sub"],
            ha="center",
            va="center",
            fontsize=7.2,
            color="#26303B",
            linespacing=1.32,
            zorder=6,
        )

    # Clean horizontal arrows in generous gaps
    _arrow(ax, 0.231, 0.48, 0.259, 0.48, color=C_BLUE, lw=1.9)
    _arrow(ax, 0.487, 0.48, 0.517, 0.48, color=C_TEAL, lw=1.9)
    _arrow(ax, 0.747, 0.48, 0.775, 0.48, color=C_PURPLE, lw=1.9)

    # Cleanly separated top arcs (zero pill collision)
    _arrow(ax, 0.119, 0.832, 0.655, 0.832, color=C_NAVY, rad=-0.16, lw=1.3, ls="--")
    _draw_pill(
        ax,
        0.388,
        0.962,
        "Audio + Difficulty / Optional NL Prompt",
        fc="#F7F9FC",
        ec=C_NAVY,
        tc=C_NAVY,
        fs=6.9,
    )

    _arrow(ax, 0.595, 0.832, 0.410, 0.832, color=C_TEAL, rad=0.17, lw=1.45)
    _draw_pill(
        ax,
        0.503,
        0.888,
        "WorkLine Tracks (RPE v140)",
        fc="#F3FAF7",
        ec=C_TEAL,
        tc="#0F6B50",
        fs=6.6,
    )

    # Subtle compact 2-line label cleanly centered over middle arrow (zero overlap with borders)
    ax.text(
        0.502,
        0.535,
        "Frozen\nNotes",
        ha="center",
        va="center",
        fontsize=6.3,
        fontweight="bold",
        color=C_NAVY,
        linespacing=1.1,
        zorder=6,
    )

    # Bottom shared contract foundation bar
    bar = mpatches.FancyBboxPatch(
        (0.012, 0.018),
        0.976,
        0.076,
        boxstyle="round,pad=0.003,rounding_size=0.014",
        facecolor="#F4F6F8",
        edgecolor="#B7C2CE",
        linewidth=1.0,
        zorder=2,
    )
    ax.add_patch(bar)
    ax.text(
        0.50,
        0.056,
        "Shared Physical Contracts (core/contracts):   Derived 75 Hz & 1/48-Beat Grid   ·   Zero Clamping   ·   G1/G3/G4 Gates   ·   100% Legal RPEJSON / .pez",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#2B3642",
        zorder=5,
    )

    save_fig(fig, "fig1_architecture")


def make_fig2_evolution_and_alibi() -> None:
    """Fig 2: (a) C0->C6-v3 unified 512-win evolution; (b) 24-head Audio-ALiBi alignment."""
    mi_c03 = json.loads(
        (REPO_ROOT / "runs/mech_interp_report_20261216.json").read_text(encoding="utf-8")
    )
    mi_c4 = json.loads(
        (REPO_ROOT / "runs/mech_interp_rfc0055_20261217.json").read_text(encoding="utf-8")
    )
    mi_c5 = json.loads(
        (REPO_ROOT / "runs/mech_interp_c5_rfc0056_20261217.json").read_text(encoding="utf-8")
    )
    mi_c6 = json.loads(
        (
            REPO_ROOT
            / "runs/phigros_masked_5800_rfc0057/20261217-105859/mech_interp_c6_rfc0057_20261217.json"
        ).read_text(encoding="utf-8")
    )
    c6v3 = json.loads(
        (REPO_ROOT / "runs/c6_v3_closing_audit_20261218.json").read_text(encoding="utf-8")
    )

    def _last(ll: list[dict[str, Any]] | dict[str, dict[str, Any]]) -> dict[str, Any]:
        return ll[-1] if isinstance(ll, list) else list(ll.values())[-1]

    stages = [
        (
            "600\ncharts",
            _last(mi_c03["checkpoints"]["C0_600c_10k"]["logit_lens_occ50"])["val_ratio"],
            _last(mi_c03["checkpoints"]["C0_600c_10k"]["logit_lens_blind"])["val_ratio"],
        ),
        (
            "3K\n(60k)",
            _last(mi_c03["checkpoints"]["C1_3K_60k"]["logit_lens_occ50"])["val_ratio"],
            _last(mi_c03["checkpoints"]["C1_3K_60k"]["logit_lens_blind"])["val_ratio"],
        ),
        (
            "3K\n(Ep12)",
            _last(mi_c03["checkpoints"]["C2_3K_ep12_102k"]["logit_lens_occ50"])["val_ratio"],
            _last(mi_c03["checkpoints"]["C2_3K_ep12_102k"]["logit_lens_blind"])["val_ratio"],
        ),
        (
            "5.8K\nBase",
            _last(mi_c03["checkpoints"]["C3_5800_best_123k"]["logit_lens_occ50"])["val_ratio"],
            _last(mi_c03["checkpoints"]["C3_5800_best_123k"]["logit_lens_blind"])["val_ratio"],
        ),
        (
            "+ALiBi\n(53k)",
            _last(mi_c4["checkpoints"]["C4_step53k_best"]["logit_lens_occ50"])["val_ratio"],
            _last(mi_c4["checkpoints"]["C4_step53k_best"]["logit_lens_blind"])["val_ratio"],
        ),
        (
            "+ALiBi\n(120k)",
            _last(mi_c4["checkpoints"]["C4_step120k_end"]["logit_lens_occ50"])["val_ratio"],
            _last(mi_c4["checkpoints"]["C4_step120k_end"]["logit_lens_blind"])["val_ratio"],
        ),
        (
            "+Calib\n(47k)",
            _last(mi_c5["checkpoints"]["C5_best_47k"]["logit_lens_occ50"])["val_ratio"],
            _last(mi_c5["checkpoints"]["C5_best_47k"]["logit_lens_blind"])["val_ratio"],
        ),
        (
            "+Cons.\n(5k)",
            _last(mi_c6["checkpoints"]["C6_blind_5k"]["logit_lens_occ50"])["val_ratio"],
            _last(mi_c6["checkpoints"]["C6_blind_5k"]["logit_lens_blind"])["val_ratio"],
        ),
        (
            "Full\nModel",
            c6v3["models"]["C6v3_blind_3k"]["vl50"]["ratio"],
            c6v3["models"]["C6v3_blind_3k"]["vlBL"]["ratio"],
        ),
    ]

    labels = [s[0] for s in stages]
    occ50 = [s[1] for s in stages]
    blind = [s[2] for s in stages]
    xs = np.arange(len(stages))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    ax1.axvspan(-0.35, 3.35, color="#F3F5F8", alpha=0.9, zorder=0)
    ax1.text(
        1.5,
        0.502,
        "10× data: blind plateau (−0.008)",
        ha="center",
        fontsize=7.4,
        color=C_GRAY,
        style="italic",
    )

    ax1.plot(
        xs, blind, marker="o", lw=2.0, ms=5.8, color=C_VERM, label="100% Blind Generation", zorder=4
    )
    ax1.plot(
        xs, occ50, marker="s", lw=2.0, ms=5.4, color=C_BLUE, label="50% Masked Infilling", zorder=4
    )

    ax1.annotate(
        "Transient mem.\n0.484",
        xy=(5, blind[5]),
        xytext=(5.12, 0.498),
        fontsize=7.3,
        color=C_VERM,
        arrowprops={"arrowstyle": "->", "color": C_VERM, "lw": 0.8},
    )
    ax1.annotate(
        "Best infilling\n0.2514",
        xy=(6, occ50[6]),
        xytext=(4.30, 0.221),
        fontsize=7.3,
        color=C_BLUE,
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 0.8},
    )
    ax1.annotate(
        "Full: 0.4475\n(rate 0.918)",
        xy=(8, blind[8]),
        xytext=(6.22, 0.406),
        fontsize=7.5,
        fontweight="bold",
        color=C_VERM,
        arrowprops={"arrowstyle": "->", "color": C_VERM, "lw": 1.0},
    )
    ax1.axhline(0.450, color=C_VERM, ls=":", lw=0.9, alpha=0.65)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=7.3)
    ax1.set_ylabel("NLL / Constant-Field Baseline  (lower is better)")
    ax1.set_ylim(0.205, 0.528)
    ax1.set_title("(a) Validation Trajectory Across Modeling Stages (512 Windows)")
    ax1.grid(True, axis="y")
    ax1.legend(loc="center right", frameon=True, framealpha=0.92)

    ca_c3 = mi_c4["checkpoints"]["C3_best_123k"]["attention_circuits"]["cross_audio"]
    ca_c5 = mi_c5["checkpoints"]["C5_best_47k"]["attention_circuits"]["cross_audio"]

    c3_lag = [h["abs_lag_ms"] for h in ca_c3]
    c3_w100 = [100.0 * h["within_100ms_mass"] for h in ca_c3]
    ax2.scatter(
        c3_lag,
        c3_w100,
        s=38,
        marker="x",
        color=C_GRAY,
        alpha=0.85,
        linewidths=1.4,
        label="Sinusoidal Encoding (24 heads: mean 497 ms)",
        zorder=3,
    )

    head_colors = [C_VERM, C_ORANGE, C_TEAL, C_BLUE]
    head_names = [
        "Audio-ALiBi Head 0 (init 50 ms)",
        "Audio-ALiBi Head 1 (init 150 ms)",
        "Audio-ALiBi Head 2 (init 400 ms)",
        "Audio-ALiBi Head 3 (init global)",
    ]
    for hid in range(4):
        sub = [h for h in ca_c5 if h["head"] == hid]
        ax2.scatter(
            [h["abs_lag_ms"] for h in sub],
            [100.0 * h["within_100ms_mass"] for h in sub],
            s=48,
            marker="o",
            color=head_colors[hid],
            edgecolor="white",
            linewidth=0.5,
            label=head_names[hid],
            zorder=4,
        )

    ax2.axvline(150.0, color="#666666", ls="--", lw=0.85, alpha=0.7)
    ax2.text(158.0, 56.0, "150 ms\nthreshold", fontsize=7.0, color="#555555", va="top")
    ax2.axhline(15.4, color=C_GRAY, ls=":", lw=0.85, alpha=0.8)
    ax2.text(55.0, 17.5, "Uniform random (~15.4%)", fontsize=7.0, color=C_GRAY)

    ax2.set_xlabel("Mean Absolute Temporal Attention Lag (ms)")
    ax2.set_ylabel("Attention Mass Within ±100 ms (%)")
    ax2.set_xlim(30, 540)
    ax2.set_ylim(8, 86)
    ax2.set_title("(b) Cross-Audio Attention Alignment (All 24 Heads, 6L × 4H)")
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.1)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig2_evolution_and_alibi")


def make_fig3_consistency_and_z2() -> None:
    """Fig 3: (a) Mirror Gap & DF-suffix exposure bias; (b) Exact Z2 symmetry & blind calibration."""
    audit = json.loads(
        (REPO_ROOT / "runs/c6_v3_closing_audit_20261218.json").read_text(encoding="utf-8")
    )
    models = audit["models"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, 3.7), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    regimes = [
        "Blind\n(occ=1.0)",
        "Mirror\nocc=0.85",
        "Mirror\nocc=0.50",
        "Mirror\nocc=0.30",
        "DF-Suffix\n(prefix)",
    ]
    x = np.arange(len(regimes))
    width = 0.20

    arm_specs = [
        ("C5_best_47k", "Clean Masking", C_GRAY),
        ("C6_blind_5k", "+ Rollout Cons.", C_ORANGE),
        ("C6v3_best_1k", "Full (1k ckpt)", C_TEAL),
        ("C6v3_blind_3k", "Full Model", C_BLUE),
    ]
    for i, (key, label, color) in enumerate(arm_specs):
        m = models[key]
        vals = [m["vlBL"]["ratio"], m["m85"], m["m50"], m["m30"], m["df"]]
        bars = ax1.bar(
            x + (i - 1.5) * width,
            vals,
            width,
            label=label,
            color=color,
            edgecolor="white",
            lw=0.4,
            zorder=3,
        )
        if key in ("C5_best_47k", "C6v3_blind_3k"):
            for bar, v in zip(bars, vals, strict=True):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.009,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    rotation=90,
                    color="#222222",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=7.8)
    ax1.set_ylabel("NLL / Constant-Field Baseline  (lower is better)")
    ax1.set_ylim(0.25, 0.72)
    ax1.set_title("(a) Self-Generated Rollout Exposure Bias & Prefix Continuation")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.2)

    z2_labels = [
        "Original\n(No Flip)",
        "Exact Octant\n$\\mathbb{Z}_2$ LUT",
        "Naive\n$127 - i$",
        "Naive\nclamp$(128 - i)$",
    ]
    z2_vals = [0.21675, 0.21733, 0.28666, 0.32655]
    z2_colors = [C_NAVY, C_TEAL, C_ORANGE, C_VERM]
    xz = np.arange(len(z2_labels))
    bars = ax2.bar(xz, z2_vals, width=0.56, color=z2_colors, edgecolor="white", lw=0.6, zorder=3)

    deltas = ["ref", "+0.00058\n(99.5% inv.)", "+0.06991\n(bin 64 off)", "+0.10980\n(interior off)"]
    for bar, v, dtxt in zip(bars, z2_vals, deltas, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.006,
            f"{v:.5f}\n{dtxt}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#222222",
        )

    ax2.set_xticks(xz)
    ax2.set_xticklabels(z2_labels, fontsize=7.8)
    ax2.set_ylabel("50% Infilling NLL Ratio")
    ax2.set_ylim(0.15, 0.398)
    ax2.set_title("(b) Half-Open Floor Binning $\\mathbb{Z}_2$ Mirror Invariance")
    ax2.grid(True, axis="y")

    ax2.text(
        0.03,
        0.96,
        "Blind Recovery (Clean → Full):\n"
        "  Rate ratio: 0.817 → 0.918\n"
        "  Spatial CE: 4.387 → 4.303\n"
        "  Channel gap: +0.086 → +0.012",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=7.0,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#F6F8FA",
            "edgecolor": "#B8C2CC",
            "lw": 0.8,
        },
    )

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig3_consistency_and_z2")


def make_fig4_liner_eval_and_rlvr() -> None:
    """Fig 4: (a) LinerEval v3.3 stratification & Route B v3; (b) 8 GB Q8_0 LoRA/RLVR."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 4.0), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )

    cats = [
        "Ranked\nGold\n(n=300)",
        "Unranked\nHigh\n(n=250)",
        "Mid\nHuman\n(n=225)",
        "Low\nHuman\n(n=225)",
        "HFSM\nv0.3\n(Play 9)",
        "Random\n11-Line\n(Probe)",
        "Human\nMean\n(5-Song)",
        "Dual-Track\nExtended\n(5-Song)",
    ]
    v33_scores = [83.69, 71.84, 66.38, 41.78, 1.40, 0.38, 77.26, 82.82]
    colors = [C_NAVY, C_BLUE, C_SKY, "#9FB7CE", C_VERM, C_VERM, C_ORANGE, C_TEAL]
    x = np.arange(len(cats))
    bars = ax1.bar(x, v33_scores, width=0.60, color=colors, edgecolor="white", lw=0.5, zorder=3)

    ax1.scatter([4], [84.46], marker="D", s=46, color=C_VERM, facecolor="white", lw=1.6, zorder=5)
    ax1.annotate(
        "Prior Metric\n84.5 → 1.4",
        xy=(4, 84.46),
        xytext=(4.32, 92.0),
        fontsize=6.9,
        color=C_VERM,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_VERM, "lw": 0.9},
    )

    for bar, v in zip(bars, v33_scores, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 1.5,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold" if v > 80 else "normal",
            color="#222222",
        )

    ax1.axvline(3.5, color="#888888", ls=":", lw=0.85)
    ax1.axvline(5.5, color="#888888", ls=":", lw=0.85)
    ax1.text(
        1.5, 99.5, "Charter-Disjoint OOF (AUC = 0.865)", ha="center", fontsize=7.0, color=C_NAVY
    )
    ax1.text(4.5, 50.0, "Degenerate\nProbes", ha="center", fontsize=6.9, color=C_VERM)
    ax1.text(6.5, 99.5, "Blind 5-Song", ha="center", fontsize=7.0, color="#0F6B50")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=6.7)
    ax1.set_ylabel("LinerEval v3.3 Score (0–100)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) LinerEval v3.3 Validity, Anti-Goodhart & Dual-Track")
    ax1.grid(True, axis="y")

    metrics = [
        "FSM Compact\nPass (6)",
        "FSM Full\nPass (6)",
        "Exact Edit\nMatch",
        "HumanEval\nPass@1 (40)",
        "Audio Div.\n(2 Songs)",
    ]
    base_v = [16.67, 0.0, 77.78, 52.5, 100.0]
    dft_v = [16.67, 33.33, 72.73, 52.5, 12.5]
    rlvr_v = [83.33, 66.67, 100.0, 52.5, 87.5]

    xm = np.arange(len(metrics))
    w = 0.25
    b1 = ax2.bar(
        xm - w, base_v, w, label="Base Q8_0", color=C_GRAY, edgecolor="white", lw=0.4, zorder=3
    )
    b2 = ax2.bar(
        xm, dft_v, w, label="Stage 1 (DFT)", color=C_ORANGE, edgecolor="white", lw=0.4, zorder=3
    )
    b3 = ax2.bar(
        xm + w,
        rlvr_v,
        w,
        label="Stage 2 (DFT+RLVR)",
        color=C_TEAL,
        edgecolor="white",
        lw=0.4,
        zorder=3,
    )

    for bars_grp in (b1, b2, b3):
        for bar in bars_grp:
            h = bar.get_height()
            lbl = f"{h:.1f}" if abs(h - round(h)) > 0.2 else f"{h:.0f}"
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.6,
                lbl,
                ha="center",
                va="bottom",
                fontsize=5.8,
                color="#222222",
            )

    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=7.0)
    ax2.set_ylabel("Score / Rate (%)")
    ax2.set_ylim(0, 126)
    ax2.set_title("(b) 8 GB Q8_0 GGUF rsLoRA + DFT + GSPO/GiGPO RLVR")
    ax2.grid(True, axis="y")
    ax2.legend(
        loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.7, columnspacing=0.9
    )

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig4_liner_eval_and_rlvr")


def main() -> None:
    configure_style()
    make_fig1_architecture()
    make_fig2_evolution_and_alibi()
    make_fig3_consistency_and_z2()
    make_fig4_liner_eval_and_rlvr()
    print(f"Generated 4 polished publication figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
