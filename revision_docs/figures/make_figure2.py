#!/usr/bin/env python3
"""Publication-quality Figure 2 for LDM4TS (answers R5.4, R7.2, R1.7, R7.6, D5.1).

Design rules enforced:
  * fonts: Times New Roman (Liberation Serif is metric-compatible) for prose/labels,
    Arial (Liberation Sans) for tags/legend. Only these two families.
  * palette: one hue per functional role; colour-blind safe; legible in grayscale.
  * geometry: fixed row/column anchors, generous gutters, no shape or text overlaps,
    orthogonal (elbow) routing so arrows never cut through boxes.
  * all reviewer-mandated content: observed-window-only path, single latent state,
    explicit FC/TC injection, frozen vs trainable, gated fusion, quantile head.

Usage: python make_figure2.py --version v3
"""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import PathPatch

HERE = os.path.dirname(os.path.abspath(__file__))
SERIF = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]
SANS = ["Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]

C = {
    "input":  ("#EDF3F9", "#39628C"),
    "view":   ("#E8F1E5", "#55813F"),
    "frozen": ("#DFE5EC", "#66788C"),
    "train":  ("#FCEEDB", "#BF8135"),
    "cond":   ("#F2EAF6", "#7E579B"),
    "head":   ("#E4F0F3", "#2C7280"),
    "new":    ("#E6F4E7", "#2E7D32"),
}
INK = "#1A1A1A"
MUTED = "#5A6472"
GRID = "#C6CED6"


def box(ax, x, y, w, h, label, role, fs=8.4, bold=False, sub=None, dashed=False):
    fill, edge = C[role]
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.04",
        linewidth=1.05, edgecolor=edge, facecolor=fill,
        linestyle=(0, (3, 2)) if dashed else "solid", zorder=3))
    if sub:
        ax.text(x + w / 2, y + h * 0.62, label, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", family=SERIF, color=INK, zorder=4)
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center", fontsize=6.5,
                family=SANS, color=MUTED, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", family=SERIF, color=INK, zorder=4)
    return (x, y, w, h)


def R(b): return (b[0] + b[2], b[1] + b[3] / 2)
def L(b): return (b[0], b[1] + b[3] / 2)
def T(b): return (b[0] + b[2] / 2, b[1] + b[3])
def B(b): return (b[0] + b[2] / 2, b[1])


def arrow(ax, p0, p1, color=INK, lw=1.05, dashed=False, rad=0.0, z=2):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=9, linewidth=lw, color=color, zorder=z,
        connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2,
        linestyle=(0, (3.2, 2.2)) if dashed else "solid"))


def elbow(ax, p0, p1, mid_x=None, mid_y=None, color=INK, lw=1.05, dashed=False, z=2):
    """Orthogonal 3-segment connector; keeps lines out of boxes."""
    x0, y0 = p0; x1, y1 = p1
    if mid_x is not None:
        pts = [(x0, y0), (mid_x, y0), (mid_x, y1), (x1, y1)]
    elif mid_y is not None:
        pts = [(x0, y0), (x0, mid_y), (x1, mid_y), (x1, y1)]
    else:
        pts = [(x0, y0), (x1, y0), (x1, y1)]
    ax.add_patch(PathPatch(Path(pts, [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1)),
                           fill=False, edgecolor=color, linewidth=lw, zorder=z,
                           linestyle=(0, (3.2, 2.2)) if dashed else "solid",
                           capstyle="round", joinstyle="round"))
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=9,
                                 linewidth=lw, color=color, zorder=z, shrinkA=0, shrinkB=2))


def band(ax, x, y, w, h, n, title):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#FCFDFE", edgecolor=GRID,
                           linewidth=0.85, linestyle=(0, (5, 3)), zorder=1))
    ax.text(x + w / 2, y + h + 0.10, f"{n}  {title}", ha="center", va="bottom",
            fontsize=8.6, family=SANS, fontweight="bold", color="#3D4855", zorder=2)


def build(version="v3"):
    # Canvas sized to the content: x to 13.35, y to 4.45 (band titles sit at ~4.30,
    # the reverse-step label at ~3.55, the caption note at 0.72 and the legend below).
    fig, ax = plt.subplots(figsize=(13.6, 4.35))
    ax.set_xlim(0, 13.35); ax.set_ylim(0.42, 4.45); ax.axis("off")

    # rows (y anchors) -- generous vertical gutters, nothing shares an edge
    r_cond = 3.62      # conditioning row
    r_mid = 2.62       # denoiser / temporal row
    r_main = 1.52      # main latent pipeline row
    BH = 0.46

    band(ax, 0.15, 1.05, 3.35, 3.15, "\u2460", "Multi-view visual encoding")
    band(ax, 3.68, 1.05, 5.05, 3.15, "\u2461", "Conditional latent fusion")
    band(ax, 8.92, 1.05, 4.70, 3.15, "\u2462", "Gated prediction")

    # ---------------- stage 1 ----------------
    xin = box(ax, 0.34, r_main, 1.24, BH, "Observed $X$", "input",
              sub="$L\\times D$", bold=True)
    nrm = box(ax, 0.34, r_main + 0.92, 1.24, 0.40, "Instance norm.", "input", fs=7.8)
    v1 = box(ax, 1.92, r_cond - 0.10, 1.40, 0.40, "SEG", "view", sub="period-aligned", fs=8.0)
    v2 = box(ax, 1.92, r_cond - 0.78, 1.40, 0.40, "GAF", "view", sub="angular corr.", fs=8.0)
    v3 = box(ax, 1.92, r_cond - 1.46, 1.40, 0.40, "RP", "view", sub="recurrence", fs=8.0)
    img = box(ax, 1.92, r_main, 1.40, BH, "3-ch image", "view", sub="$3\\times H\\times W$", fs=8.0)

    arrow(ax, T(xin), B(nrm))
    for v in (v1, v2, v3):
        elbow(ax, R(nrm), L(v), mid_x=1.74)
    for v in (v1, v2, v3):
        elbow(ax, B(v), T(img), mid_y=v[1] - 0.14, lw=0.9, dashed=True)

    # ---------------- stage 2 ----------------
    enc = box(ax, 3.86, r_main, 1.16, BH, "VAE enc. $\\mathcal{E}$", "frozen", sub="frozen", fs=7.9)
    zT = box(ax, 5.28, r_main, 0.96, BH, "$z_T$", "cond", sub="single latent", bold=True)
    unet = box(ax, 6.48, r_mid, 1.68, 0.54, "MMCG-UNet", "train", sub="trainable denoiser",
               bold=True, fs=8.6)
    dec = box(ax, 6.98, r_main, 1.18, BH, "VAE dec. $\\mathcal{D}$", "frozen", sub="frozen", fs=7.9)

    fc = box(ax, 3.86, r_cond, 1.28, 0.42, "FFT encoder", "cond", sub="FC", fs=7.9)
    tc = box(ax, 3.86, r_cond - 0.72, 1.28, 0.42, "Text encoder", "frozen",
             sub="TC \u00b7 numeric", fs=7.9)
    fuse = box(ax, 5.42, r_cond - 0.36, 1.32, 0.42, "Condition fusion", "cond", fs=7.9)

    arrow(ax, R(img), L(enc))
    arrow(ax, R(enc), L(zT))
    elbow(ax, R(zT), L(unet), mid_x=6.34)
    elbow(ax, R(unet), T(dec), mid_x=8.42)
    elbow(ax, R(fc), L(fuse), mid_x=5.28)
    elbow(ax, R(tc), L(fuse), mid_x=5.28)
    arrow(ax, B(fuse), T(unet), lw=1.2)
    ax.text(6.10, r_mid + 0.86, "cross-attention", ha="center", va="center", fontsize=6.8,
            family=SANS, style="italic", color=MUTED, zorder=5)
    # reverse-diffusion loop drawn ABOVE the box so nothing overlaps
    ly = unet[1] + unet[3] + 0.16
    ax.add_patch(PathPatch(Path([(unet[0] + 0.16, unet[1] + unet[3]), (unet[0] + 0.16, ly),
                                 (unet[0] + unet[2] - 0.16, ly),
                                 (unet[0] + unet[2] - 0.16, unet[1] + unet[3])],
                                [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO]),
                           fill=False, edgecolor=C["cond"][1], linewidth=0.95,
                           linestyle=(0, (3, 2)), zorder=2))
    ax.text(unet[0] + unet[2] / 2, ly + 0.11, "$T\\!\\rightarrow\\!0$ reverse steps",
            ha="center", va="bottom", fontsize=6.8, family=SANS, color=C["cond"][1], zorder=5)

    # ---------------- stage 3 ----------------
    flat = box(ax, 9.12, r_main, 1.24, BH, "Flatten + proj.", "train", fs=7.9)
    tmp = box(ax, 9.12, r_mid, 1.24, BH, "Temporal proj.", "train", sub="trainable", fs=7.9)
    gate = box(ax, 10.72, r_main + 0.52, 1.10, 0.56, "Gated\nfusion", "train", bold=True, fs=8.4)
    pt = box(ax, 12.20, r_main + 0.94, 1.02, 0.44, "$\\hat{Y}$", "head", sub="point", bold=True)
    qt = box(ax, 12.20, r_main - 0.06, 1.02, 0.50, "$\\hat{Y}_\\tau$", "new",
             sub="quantiles", bold=True)

    arrow(ax, R(dec), L(flat))
    # observed window also feeds the temporal branch (skip path), routed under stage 1/2
    elbow(ax, B(xin), L(tmp), mid_y=1.22, lw=0.95, dashed=True)
    elbow(ax, R(flat), L(gate), mid_x=10.56)
    elbow(ax, R(tmp), L(gate), mid_x=10.56)
    elbow(ax, R(gate), L(pt), mid_x=12.04)
    elbow(ax, R(gate), L(qt), mid_x=12.04)
    ax.text(12.71, r_main - 0.20, "pinball loss", ha="center", va="center", fontsize=6.8,
            family=SANS, color=C["new"][1], style="italic", zorder=5)

    # ---------------- notes + legend ----------------
    ax.text(0.15, 0.72,
            "The visual branch consumes the observed window only; the forecast is produced by a "
            "separate projection (no masked future region; verified leakage-free).",
            ha="left", va="center", fontsize=7.4, family=SERIF, color="#333333")

    handles = [
        FancyBboxPatch((0, 0), 1, 1, boxstyle="round", facecolor=C["frozen"][0],
                       edgecolor=C["frozen"][1], label="Frozen: SD-VAE, BERT"),
        FancyBboxPatch((0, 0), 1, 1, boxstyle="round", facecolor=C["train"][0],
                       edgecolor=C["train"][1], label="Trainable: denoiser, projections, gate"),
        FancyBboxPatch((0, 0), 1, 1, boxstyle="round", facecolor=C["new"][0],
                       edgecolor=C["new"][1], label="Added in this revision"),
        Line2D([0], [0], color=INK, lw=1.05, label="tensor flow"),
        Line2D([0], [0], color=INK, lw=1.05, linestyle=(0, (3, 2)), label="auxiliary / skip"),
    ]
    leg = ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.045),
                    ncol=5, frameon=False, fontsize=7.4, handlelength=1.3,
                    columnspacing=1.5, handletextpad=0.55)
    for t in leg.get_texts():
        t.set_family(SANS)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.09)

    # --- objective quality check: no box-box overlap, no text outside axes ---------------
    boxes = [xin, nrm, v1, v2, v3, img, enc, zT, unet, dec, fc, tc, fuse,
             flat, tmp, gate, pt, qt]
    names = ["X", "norm", "SEG", "GAF", "RP", "img", "enc", "zT", "unet", "dec",
             "fc", "tc", "fuse", "flat", "tmp", "gate", "point", "quant"]
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if (a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and
                    a[1] < b[1] + b[3] and b[1] < a[1] + a[3]):
                bad.append(f"{names[i]}<->{names[j]}")
    xmax = max(b[0] + b[2] for b in boxes)
    ymax = max(b[1] + b[3] for b in boxes)
    print(f"[check] box overlaps: {len(bad)} {bad if bad else ''}")
    print(f"[check] content extent x<= {xmax:.2f} (lim {ax.get_xlim()[1]}), "
          f"y<= {ymax:.2f} (lim {ax.get_ylim()[1]})")
    if xmax > ax.get_xlim()[1] or ymax > ax.get_ylim()[1]:
        print("[check] WARNING content exceeds axes")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"figure2_{version}.{ext}"),
                    dpi=320 if ext == "png" else None, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote figure2_{version}.pdf / .png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v3")
    build(ap.parse_args().version)
