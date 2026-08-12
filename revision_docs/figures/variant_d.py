#!/usr/bin/env python3
"""Variant D - drawn at final print size for a two-column journal figure.

The live area is exactly 7.0 x 4.6 in, marked by a thin crop guide, so what you see is what
the figure looks like in the journal: shorter labels, 7-8 pt type, tighter gutters. The
author's real bitmaps are reused at reduced size.
"""
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

from figcommon import LEGEND_SHORT, TAU, role_box, stage_panel
from figlib import (ACC, GREY, NEW_E, arrow, blank_slide, box, elbow, label, pic,
                    swatch_legend, variant_tag)

I = Inches

# live area of the printed figure
LX, LY, LW, LH = I(3.16), I(1.44), I(7.00), I(4.60)


def _crop_guide(s):
    g = box(s, LX, LY, LW, LH, "", None, GREY, lw=0.5, dash=None, adj=0.0)
    g.name = "cropguide"
    label(s, LX, LY - I(0.24), LW, I(0.20),
          "live area 7.0 \u00d7 4.6 in  (two-column journal figure, shown at print size)",
          size=8, italic=True, color=GREY, align=PP_ALIGN.CENTER)
    return g


def variant_d(prs, a):
    s = blank_slide(prs)
    variant_tag(s, "Variant D  \u2014  two-column journal format (7 in wide, print size)")
    _crop_guide(s)

    x0, y0 = LX + I(0.10), LY + I(0.10)
    w = LW - I(0.20)

    # ---------- row 1: observed window -> views -> VAE
    p1 = stage_panel(s, x0, y0 + I(0.20), I(2.90), I(1.72), "Observed window \u2192 views",
                     title_size=8.5)
    pic(s, a["series_in"], x0 + I(0.10), y0 + I(0.30), I(2.70), I(0.56), edge=GREY)
    label(s, x0 + I(0.10), y0 + I(0.88), I(2.70), I(0.16), "input  X  (length L)",
          size=7, italic=True, align=PP_ALIGN.CENTER)
    vy = y0 + I(1.08)
    for i, (k, n) in enumerate((("view_seg", "SEG"), ("view_gaf", "GAF"), ("view_rp", "RP"))):
        label(s, x0 + I(0.10), vy + i * I(0.26), I(0.34), I(0.18), n, size=7, bold=True)
        pic(s, a[k], x0 + I(0.46), vy + i * I(0.26) + I(0.02), I(2.34), I(0.20), edge=GREY)

    # ---------- row 1 right: frozen encoder / conditions
    ex = x0 + I(3.06)
    role_box(s, ex, y0 + I(0.30), I(1.42), I(0.30), "SD-VAE enc.", "frozen", size=7.5)
    role_box(s, ex, y0 + I(0.76), I(1.42), I(0.30), "FFT enc.", "train", size=7.5)
    label(s, ex + I(1.46), y0 + I(0.79), I(0.30), I(0.18), "FC", size=7.5, bold=True,
          color=ACC)
    role_box(s, ex, y0 + I(1.22), I(1.42), I(0.30), "BERT", "frozen", size=7.5)
    label(s, ex + I(1.46), y0 + I(1.25), I(0.30), I(0.18), "TC", size=7.5, bold=True,
          color=ACC)
    role_box(s, ex, y0 + I(1.68), I(1.42), I(0.30), "Gate", "train", size=7.5)
    pic(s, a["icon_gate"], ex + I(1.46), y0 + I(1.70), I(0.26), I(0.26))

    arrow(s, x0 + I(2.90), y0 + I(0.45), ex, y0 + I(0.45), lw=1.0)
    arrow(s, ex + I(0.71), y0 + I(1.06), ex + I(0.71), y0 + I(1.22), lw=1.0, color=ACC)
    arrow(s, ex + I(0.71), y0 + I(1.52), ex + I(0.71), y0 + I(1.68), lw=1.0, color=ACC)

    # ---------- row 2: latent state and denoiser
    zx = x0 + I(4.94)
    role_box(s, zx, y0 + I(0.30), I(1.66), I(0.32), "latent state  z", "state", size=8)
    role_box(s, zx, y0 + I(0.78), I(1.66), I(0.34), "MMCG-UNet", "train", size=8)
    label(s, zx, y0 + I(1.14), I(1.66), I(0.16), "FC/TC by cross-attn.", size=7,
          italic=True, align=PP_ALIGN.CENTER, color=ACC)
    role_box(s, zx, y0 + I(1.38), I(1.66), I(0.32), "SD-VAE dec.", "frozen", size=8)

    arrow(s, x0 + I(4.48), y0 + I(0.45), zx, y0 + I(0.45), lw=1.0)
    arrow(s, zx + I(0.83), y0 + I(0.62), zx + I(0.83), y0 + I(0.78), lw=1.0)
    arrow(s, zx + I(0.83), y0 + I(1.12), zx + I(0.83), y0 + I(1.38), lw=1.0)
    elbow(s, ex + I(1.42), y0 + I(1.83), zx, y0 + I(0.95), color=ACC, lw=1.0)

    for i, k in enumerate(("recon_a", "recon_b", "recon_c")):
        pic(s, a[k], zx + I(0.14) + i * I(0.48), y0 + I(1.80), I(0.42), I(0.42), edge=GREY)
    arrow(s, zx + I(0.83), y0 + I(1.70), zx + I(0.83), y0 + I(1.80), lw=1.0)

    # ---------- row 3: projection, forecast, quantile head
    ry = y0 + I(2.66)
    stage_panel(s, x0, ry + I(0.20), w, I(1.42),
                "Decoding to the time domain and calibration", title_size=8.5)
    px = x0 + I(0.16)
    role_box(s, px, ry + I(0.44), I(1.20), I(0.32), "Flatten", "op", size=7.5)
    role_box(s, px + I(1.36), ry + I(0.44), I(1.56), I(0.32), "Temporal proj.", "train",
             size=7.5)
    role_box(s, px + I(3.08), ry + I(0.44), I(1.34), I(0.32), "De-norm.", "op", size=7.5)
    role_box(s, px + I(3.08), ry + I(0.90), I(1.34), I(0.32), "Quantile head", "new",
             size=7.5)
    label(s, px + I(4.50), ry + I(0.47), I(1.10), I(0.18), "point  \u0176", size=8,
          bold=True)
    label(s, px + I(4.50), ry + I(0.93), I(1.30), I(0.18), "intervals  Y" + TAU, size=8,
          bold=True, color=NEW_E)
    label(s, px + I(3.08), ry + I(1.22), I(1.34), I(0.16), "pinball loss", size=7,
          italic=True, align=PP_ALIGN.CENTER, color=NEW_E)

    for x1, x2, c in ((1.16, 1.36, None), (2.92, 3.08, None), (4.42, 4.50, None)):
        arrow(s, px + I(x1), ry + I(0.60), px + I(x2), ry + I(0.60), lw=1.0)
    arrow(s, px + I(2.92), ry + I(0.60), px + I(3.08), ry + I(1.06), lw=1.0, color=NEW_E)
    arrow(s, px + I(4.42), ry + I(1.06), px + I(4.50), ry + I(1.06), lw=1.0, color=NEW_E)
    elbow(s, zx + I(0.83), y0 + I(2.24), px + I(0.60), ry + I(0.44), lw=1.0)

    swatch_legend(s, x0 + I(0.04), LY + LH - I(0.30), LEGEND_SHORT, size=7.5,
                  sw=I(0.13), gap=I(0.05), gutter=I(0.20))
    label(s, x0 + I(2.70), LY + LH - I(0.30), I(4.20), I(0.20),
          "views built from the observed window only; forecast from a separate projection",
          size=7, italic=True, align=PP_ALIGN.RIGHT, color=GREY)
    return s
