"""
Generate a presentation figure of the PRFormNeXt model architecture (model_v2.py).

Produces:
  figures/prform_architecture.png  (and .pdf)

Two stacked vertical panels:
  (A) ConvNeXt1D block (GroupNorm + GLU bottleneck + SE + LayerScale + Dropout)
  (B) PRFormNeXt full architecture (stem + N stages with skip-pyramid + head)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D


COL_INPUT  = "#E8F1FA"
COL_CONV   = "#BBDEFB"
COL_NORM   = "#B3E5FC"
COL_GLU    = "#FFE0B2"
COL_SE     = "#F8BBD0"
COL_SCALE  = "#FFF59D"
COL_DROP   = "#E0E0E0"
COL_RB     = "#FFE0B2"
COL_STEM   = "#C5CAE9"
COL_HEAD   = "#F8BBD0"
COL_SKIP   = "#C8E6C9"
COL_OUTPUT = "#D1C4E9"
EDGE       = "#37474F"
ARROW      = "#37474F"
SKIP_COLOR = "#2E7D32"

plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})


def box(ax, x, y, w, h, text, fc, fontsize=10, bold=False):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.2, edgecolor=EDGE, facecolor=fc,
    )
    ax.add_patch(p)
    weight = "bold" if bold else "normal"
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight)


def arrow(ax, x1, y1, x2, y2, color=ARROW, lw=1.4, mutation=12):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=mutation,
        color=color, linewidth=lw,
    ))


def op_circle(ax, cx, cy, symbol, r=0.20, fc=COL_SKIP):
    ax.add_patch(plt.Circle((cx, cy), r, facecolor=fc, edgecolor=EDGE, lw=1.2))
    ax.text(cx, cy, symbol, ha="center", va="center",
            fontsize=11, fontweight="bold")


# ---------- Panel A: ConvNeXt1D block ----------
def draw_residual_block(ax):
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.5, 16)
    ax.axis("off")
    ax.text(6, 15.5, "(A) ConvNeXt1D Block",
            fontsize=13, fontweight="bold", ha="center")

    cx = 6.0
    bw = 4.6
    bh = 0.65
    layers = [
        ("Input  (B, C, L)",                                COL_INPUT, True),
        ("Conv1d  (k=W, dilation=D,\ngroups=C or 1)",       COL_CONV,  False),
        ("GroupNorm  (groups=8)",                           COL_NORM,  False),
        ("PWConv1d  (C → 8C)",                         COL_CONV,  False),
        ("split  →  (gate 4C, value 4C)",              COL_GLU,   False),
        ("σ(gate) ⊙ value     [GLU]",             COL_GLU,   False),
        ("PWConv1d  (4C → C)",                         COL_CONV,  False),
        ("SE  (GAP → FC↓ → ReLU\n   → FC↑ → σ → ⊙)",
                                                            COL_SE,    False),
        ("LayerScale  (γ ⊙, init 1e-2)",          COL_SCALE, False),
        ("Dropout",                                          COL_DROP,  False),
        ("Output  (B, C, L)",                                COL_INPUT, True),
    ]

    y = 14.4
    gap = 0.32
    ys = []
    for i_layer, (name, c, bold) in enumerate(layers):
        # taller box for the multi-line labels
        this_bh = bh
        if "\n" in name:
            this_bh = bh + 0.30
        # extra space before Output so the + gate has room
        if i_layer == len(layers) - 1:
            y -= 0.45
        box(ax, cx - bw / 2, y - this_bh, bw, this_bh, name, c, bold=bold)
        ys.append((y - this_bh, y))   # (bottom, top)
        y -= (this_bh + gap)

    # arrows between consecutive boxes — except the very last gap (gets + gate)
    for i in range(len(ys) - 2):
        arrow(ax, cx, ys[i][0], cx, ys[i + 1][1])

    # + gate on the arrow from Dropout -> Output
    drop_bot = ys[-2][0]
    out_top = ys[-1][1]
    plus_y = (drop_bot + out_top) / 2
    plus_r = 0.20
    op_circle(ax, cx, plus_y, "+", r=plus_r, fc=COL_SKIP)
    arrow(ax, cx, drop_bot, cx, plus_y + plus_r)
    arrow(ax, cx, plus_y - plus_r, cx, out_top)

    # identity skip from Input -> + gate
    in_y_mid = (ys[0][0] + ys[0][1]) / 2
    sx = cx + bw / 2 + 0.55
    ax.add_line(Line2D([cx + bw / 2, sx], [in_y_mid, in_y_mid],
                       color=SKIP_COLOR, lw=1.8))
    ax.add_line(Line2D([sx, sx], [in_y_mid, plus_y], color=SKIP_COLOR, lw=1.8))
    arrow(ax, sx, plus_y, cx + plus_r, plus_y, color=SKIP_COLOR, lw=1.8)
    ax.text(sx + 0.15, (in_y_mid + plus_y) / 2,
            "skip", color=SKIP_COLOR, fontsize=10,
            va="center", fontweight="bold")


# ---------- Panel B helpers (DNA / one-hot / probability tracks) ----------
NUC_COLORS = {"A": "#4CAF50", "C": "#1976D2", "G": "#FBC02D", "T": "#E53935"}


def draw_dna_strip(ax, cx, y_top, width, height, seq):
    """Horizontal strip of colored nucleotide letters."""
    n = len(seq)
    cw = width / n
    x0 = cx - width / 2
    ax.add_patch(FancyBboxPatch(
        (x0 - 0.05, y_top - height - 0.05), width + 0.1, height + 0.1,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.2, edgecolor=EDGE, facecolor="white",
    ))
    for i, b in enumerate(seq):
        cxi = x0 + (i + 0.5) * cw
        ax.text(cxi, y_top - height / 2, b,
                ha="center", va="center",
                fontsize=9, fontweight="bold",
                color=NUC_COLORS.get(b, "black"),
                family="monospace")


def draw_one_hot(ax, cx, y_top, width, height, seq):
    """4xL one-hot heatmap."""
    rows = ["A", "C", "G", "T"]
    n = len(seq)
    cw = width / n
    rh = height / 4
    x0 = cx - width / 2
    ax.add_patch(Rectangle(
        (x0, y_top - height), width, height,
        linewidth=1.2, edgecolor=EDGE, facecolor="white",
    ))
    for r, base in enumerate(rows):
        for i, b in enumerate(seq):
            on = (b == base)
            ax.add_patch(Rectangle(
                (x0 + i * cw, y_top - (r + 1) * rh),
                cw, rh,
                linewidth=0.4, edgecolor="#CCCCCC",
                facecolor=NUC_COLORS[base] if on else "white",
            ))
        ax.text(x0 - 0.18, y_top - (r + 0.5) * rh, base,
                ha="right", va="center", fontsize=9,
                fontweight="bold", color=NUC_COLORS[base],
                family="monospace")


def draw_prob_tracks(ax, cx, y_top, width, total_height, seq,
                     p_m1, p_p1, p_none):
    """Three stacked per-position probability tracks."""
    n = len(seq)
    cw = width / n
    x0 = cx - width / 2

    classes = [
        ("P(-1 PRF)", p_m1,   "#D32F2F"),
        ("P(+1 PRF)", p_p1,   "#1976D2"),
        ("P(no PRF)", p_none, "#9E9E9E"),
    ]
    track_gap = 0.06
    track_h = (total_height - track_gap * (len(classes) - 1)) / len(classes)

    for ti, (label, probs, color) in enumerate(classes):
        ty_top = y_top - ti * (track_h + track_gap)
        ty_bot = ty_top - track_h
        ax.add_patch(Rectangle(
            (x0, ty_bot), width, track_h,
            linewidth=1.0, edgecolor=EDGE, facecolor="#FAFAFA",
        ))
        for i, p in enumerate(probs):
            bar_h = p * (track_h - 0.04)
            ax.add_patch(Rectangle(
                (x0 + i * cw + 0.02, ty_bot + 0.02),
                cw - 0.04, bar_h,
                linewidth=0, facecolor=color,
            ))
        ax.text(x0 - 0.12, ty_top - track_h / 2, label,
                ha="right", va="center", fontsize=9,
                color=color, fontweight="bold")

    strip_h = 0.32
    bottom_y = y_top - total_height - 0.10
    draw_dna_strip(ax, cx, bottom_y, width, strip_h, seq)


# ---------- Panel B: full PRFormNeXt architecture ----------
def draw_full_arch(ax):
    ax.set_xlim(-1.5, 12)
    ax.set_ylim(-1.5, 16)
    ax.axis("off")
    ax.text(5.5, 15.5, "(B) PRFormNeXt  (10k variant)",
            fontsize=13, fontweight="bold", ha="center")

    cx = 5.5
    bw = 4.6
    bh = 0.65

    # demo sequence with a -1 PRF "TTTCGT" slippery motif
    seq_in = "AAGCATTTCGTAGCAATCG"
    motif_start = seq_in.find("TTTCGT")
    motif_center = motif_start + 3

    n = len(seq_in)
    rng_x = np.arange(n)
    bump = lambda c, w: np.exp(-((rng_x - c) ** 2) / w)

    p_m1 = 0.04 + 0.92 * bump(motif_center, 1.4)
    p_p1 = 0.04 + 0.10 * bump(motif_center + 6, 1.6)
    p_none = 1.0 - p_m1 - p_p1
    p_none = np.clip(p_none, 0.0, 1.0)
    s = p_m1 + p_p1 + p_none
    p_m1, p_p1, p_none = p_m1 / s, p_p1 / s, p_none / s

    # ---- Top: DNA + one-hot ----
    in_top = 14.9
    dna_h = 0.45
    draw_dna_strip(ax, cx, in_top, bw, dna_h, seq_in)
    ax.text(cx - bw / 2 - 0.95, in_top - dna_h / 2,
            "DNA", ha="right", va="center", fontsize=10,
            fontweight="bold", color="#333")

    enc_top = in_top - dna_h - 0.45
    enc_h = 0.95
    draw_one_hot(ax, cx, enc_top, bw, enc_h, seq_in)
    ax.text(cx - bw / 2 - 0.95, enc_top - enc_h / 2,
            "one-hot", ha="right", va="center", fontsize=10,
            fontweight="bold", color="#333")
    arrow(ax, cx, in_top - dna_h - 0.05, cx, enc_top + 0.0)

    # ---- Middle: stem + 4 stages + head ----
    layers = [
        ("Initial Conv  (1×1,  C_in → C)",                 COL_STEM, False),
        ("Stage 1:  8× ConvNeXt1D   k=11, d=1   (full)",        COL_RB,   False),
        ("Stage 2:  8× ConvNeXt1D   k=11, d=4   (full)",        COL_RB,   False),
        ("Stage 3:  8× ConvNeXt1D   k=21, d=10  (depthwise)",   COL_RB,   False),
        ("Stage 4:  8× ConvNeXt1D   k=41, d=25  (depthwise)",   COL_RB,   False),
        ("Head Proj  (1×1,  C → 2C)  +  GELU  +  Dropout", COL_HEAD, False),
        ("Head Out  (1×1,  2C → 3)   +  center crop",      COL_HEAD, False),
    ]
    final_idx = 5  # index of Head Proj — + gate sits on the arrow leading into it

    y = enc_top - enc_h - 0.55
    gap = 0.30
    ys = []
    for i_layer, (name, c, bold) in enumerate(layers):
        # extra space before Head Proj so the + gate has room
        if i_layer == final_idx:
            y -= 0.45
        box(ax, cx - bw / 2, y - bh, bw, bh, name, c, bold=bold)
        ys.append((y - bh, y))
        y -= (bh + gap)

    # arrow from one-hot -> Initial Conv
    arrow(ax, cx, enc_top - enc_h, cx, ys[0][1])

    # arrows between layers — skip the gap right before Head Proj (gets + gate)
    for i in range(len(ys) - 1):
        if i == final_idx - 1:
            continue
        arrow(ax, cx, ys[i][0], cx, ys[i + 1][1])

    # + gate on the arrow from Stage 4 -> Head Proj
    last_stage_bot = ys[final_idx - 1][0]
    head_top = ys[final_idx][1]
    plus_y = (last_stage_bot + head_top) / 2
    plus_r = 0.22
    op_circle(ax, cx, plus_y, "+", r=plus_r, fc=COL_SKIP)
    arrow(ax, cx, last_stage_bot, cx, plus_y + plus_r)
    arrow(ax, cx, plus_y - plus_r, cx, head_top)

    # ---- Skip-pyramid lane on the right ----
    # Each stage taps its INPUT through a 1x1 projection; all projections sum and
    # join the trunk at the + gate. We draw the 1x1 projection nodes on the right
    # lane, with a small Sigma node aggregating them before feeding the + gate.
    skip_x = cx + bw / 2 + 0.95
    proj_w = 1.05
    proj_h = 0.42
    stage_idxs = [1, 2, 3, 4]

    proj_nodes_y = []
    for i in stage_idxs:
        # input of stage i = top of its box (after entering from above)
        y_top_stage = ys[i][1]
        y_bot_stage = ys[i][0]
        y_mid_stage = (y_top_stage + y_bot_stage) / 2
        # tap horizontally from the LEFT edge of stage box's RIGHT side at top
        tap_y = y_top_stage - 0.05
        # short tap line into the projection node on the right
        ax.add_line(Line2D([cx + bw / 2, skip_x - proj_w / 2],
                           [tap_y, tap_y],
                           color=SKIP_COLOR, lw=1.4))
        # 1x1 projection node
        box(ax, skip_x - proj_w / 2, tap_y - proj_h / 2,
            proj_w, proj_h, "1×1", COL_SKIP, fontsize=9)
        proj_nodes_y.append(tap_y)

    # Sigma aggregator centered between top and bottom proj nodes
    sigma_y = (proj_nodes_y[0] + proj_nodes_y[-1]) / 2
    sigma_x = skip_x + proj_w / 2 + 0.55
    op_circle(ax, sigma_x, sigma_y, "Σ", r=0.22, fc=COL_SKIP)
    ax.text(sigma_x + 0.32, sigma_y + 0.40,
            "skip\npyramid", color=SKIP_COLOR, fontsize=9,
            ha="left", va="center", fontweight="bold")

    # Lines from each projection node into Sigma
    for py in proj_nodes_y:
        ax.add_line(Line2D([skip_x + proj_w / 2, sigma_x],
                           [py, sigma_y],
                           color=SKIP_COLOR, lw=1.4))

    # Sigma -> + gate
    ax.add_line(Line2D([sigma_x, sigma_x], [sigma_y, plus_y],
                       color=SKIP_COLOR, lw=1.6))
    arrow(ax, sigma_x, plus_y, cx + plus_r, plus_y,
          color=SKIP_COLOR, lw=1.6)

    # ---- Bottom: per-position 3-class output ----
    prob_top = ys[-1][0] - 0.55
    prob_total_h = 1.55
    draw_prob_tracks(ax, cx, prob_top, bw, prob_total_h, seq_in,
                     p_m1, p_p1, p_none)
    arrow(ax, cx, ys[-1][0], cx, prob_top)


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out_dir, exist_ok=True)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 13))
    draw_residual_block(ax_a)
    draw_full_arch(ax_b)

    fig.suptitle("PRFormNeXt — ConvNeXt-style dilated CNN with GLU + SE for ribosomal frameshift prediction",
                 fontsize=13, fontweight="bold", y=1.0)

    png = os.path.join(out_dir, "prform_architecture.png")
    pdf = os.path.join(out_dir, "prform_architecture.pdf")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
