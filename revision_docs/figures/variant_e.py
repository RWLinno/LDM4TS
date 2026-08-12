#!/usr/bin/env python3
"""Variant E - single-column tall format, drawn at print size (3.5 x 6.6 in).

Same content as the other variants but stacked into one narrow column, which is what a
single-column figure in Information Fusion actually gets. Labels are shortened further and
the role legend is stacked in two rows.
"""
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

from figcommon import TAU, role_box, stage_panel
from figlib import (ACC, FROZEN_E, FROZEN_F, GREY, NEW_E, NEW_F, TRAIN_E, TRAIN_F, arrow,
                    blank_slide, box, elbow, label, pic, swatch_legend, variant_tag)

I = Inches

LX, LY, LW, LH = I(4.92), I(0.62), I(3.50), I(6.60)


def variant_e(prs, a):
    s = blank_slide(prs)
    variant_tag(s, "Variant E  \u2014  single-column tall format (3.5 in wide, print size)")

    g = box(s, LX, LY, LW, LH, "", None, GREY, lw=0.5)
    g.name = "cropguide"
    label(s, LX, LY + LH + I(0.06), LW, I(0.20),
          "live area 3.5 \u00d7 6.6 in  (single column, shown at print size)", size=8,
          italic=True, color=GREY, align=PP_ALIGN.CENTER)

    x0 = LX + I(0.10)
    w = LW - I(0.20)
    cx = LX + LW / 2

    # ---- stage 1
    stage_panel(s, x0, LY + I(0.28), w, I(1.66), "1.  Views from the observed window",
                title_size=8.5)
    pic(s, a["series_in"], x0 + I(0.12), LY + I(0.36), w - I(0.24), I(0.52), edge=GREY)
    label(s, x0, LY + I(0.90), w, I(0.16), "input  X  (observed window)", size=7,
          italic=True, align=PP_ALIGN.CENTER)
    vy = LY + I(1.10)
    for i, (k, n) in enumerate((("view_seg", "SEG"), ("view_gaf", "GAF"), ("view_rp", "RP"))):
        label(s, x0 + I(0.10), vy + i * I(0.24), I(0.34), I(0.16), n, size=7, bold=True)
        pic(s, a[k], x0 + I(0.46), vy + i * I(0.24) + I(0.02), w - I(0.60), I(0.18),
            edge=GREY)

    # ---- stage 2
    y2 = LY + I(2.28)
    stage_panel(s, x0, y2, w, I(2.34), "2.  One latent state, gated conditioning",
                title_size=8.5)
    role_box(s, x0 + I(0.12), y2 + I(0.10), I(1.42), I(0.28), "SD-VAE enc.", "frozen",
             size=7.5)
    role_box(s, x0 + I(1.78), y2 + I(0.10), I(1.42), I(0.28), "FFT enc.  \u2192 FC",
             "train", size=7.5)
    role_box(s, x0 + I(1.78), y2 + I(0.48), I(1.42), I(0.28), "BERT  \u2192 TC", "frozen",
             size=7.5)
    role_box(s, x0 + I(1.78), y2 + I(0.86), I(1.42), I(0.28), "Gated fusion", "train",
             size=7.5)
    arrow(s, x0 + I(2.49), y2 + I(0.38), x0 + I(2.49), y2 + I(0.48), lw=0.9, color=ACC)
    arrow(s, x0 + I(2.49), y2 + I(0.76), x0 + I(2.49), y2 + I(0.86), lw=0.9, color=ACC)

    role_box(s, x0 + I(0.12), y2 + I(0.62), I(1.42), I(0.30), "latent  z", "state", size=8)
    role_box(s, x0 + I(0.12), y2 + I(1.06), I(1.42), I(0.32), "MMCG-UNet", "train", size=7.5)
    role_box(s, x0 + I(0.12), y2 + I(1.52), I(1.42), I(0.28), "SD-VAE dec.", "frozen",
             size=7.5)
    arrow(s, x0 + I(0.83), y2 + I(0.38), x0 + I(0.83), y2 + I(0.62), lw=1.0)
    arrow(s, x0 + I(0.83), y2 + I(0.92), x0 + I(0.83), y2 + I(1.06), lw=1.0)
    arrow(s, x0 + I(0.83), y2 + I(1.38), x0 + I(0.83), y2 + I(1.52), lw=1.0)
    elbow(s, x0 + I(1.78), y2 + I(1.00), x0 + I(1.54), y2 + I(1.22), color=ACC, lw=1.0)
    label(s, x0 + I(1.68), y2 + I(1.28), I(1.52), I(0.30),
          "FC/TC by cross-\nattention", size=7, italic=True, color=ACC)

    for i, k in enumerate(("recon_a", "recon_b", "recon_c")):
        pic(s, a[k], x0 + I(0.20) + i * I(0.46), y2 + I(1.86), I(0.38), I(0.38), edge=GREY)
    arrow(s, x0 + I(0.83), y2 + I(1.80), x0 + I(0.83), y2 + I(1.86), lw=1.0)
    label(s, x0 + I(1.66), y2 + I(1.92), I(1.54), I(0.20), "decoded views", size=7,
          italic=True)

    # ---- stage 3
    y3 = LY + I(4.86)
    stage_panel(s, x0, y3, w, I(1.34), "3.  Time domain and calibration", title_size=8.5)
    role_box(s, x0 + I(0.12), y3 + I(0.12), I(1.42), I(0.28), "Flatten", "op", size=7.5)
    role_box(s, x0 + I(0.12), y3 + I(0.50), I(1.42), I(0.30), "Temporal proj.", "train",
             size=7.5)
    arrow(s, x0 + I(0.83), y3 + I(0.40), x0 + I(0.83), y3 + I(0.50), lw=1.0)

    role_box(s, x0 + I(1.78), y3 + I(0.50), I(1.42), I(0.28), "De-norm.  \u2192 \u0176",
             "op", size=7.5)
    role_box(s, x0 + I(1.78), y3 + I(0.90), I(1.42), I(0.28),
             "Quantile head \u2192 Y" + TAU, "new", size=7.5)
    arrow(s, x0 + I(1.54), y3 + I(0.64), x0 + I(1.78), y3 + I(0.64), lw=1.0)
    arrow(s, x0 + I(1.54), y3 + I(0.72), x0 + I(1.78), y3 + I(1.04), lw=1.0, color=NEW_E)
    label(s, x0 + I(0.12), y3 + I(0.92), I(1.50), I(0.16), "pinball loss", size=7,
          italic=True, color=NEW_E, align=PP_ALIGN.RIGHT)

    # ---- notes column, outside the crop guide (not part of the printed figure)
    label(s, I(0.34), I(0.62), I(4.30), I(0.24), "Variant E  \u2014  notes", size=10.5,
          font="Arial", bold=True)
    label(s, I(0.34), I(0.94), I(4.30), I(2.40),
          "Same content as the other variants, but stacked to the width of a single "
          "journal column so that the smallest type is still 7 pt at print size.\n\n"
          "\u2022  Views are generated from the observed window X only; the forecast is "
          "produced by the temporal projection, not by the images.\n"
          "\u2022  A single latent state z is denoised; FC and TC are injected by "
          "cross-attention inside the denoiser.\n"
          "\u2022  Frozen modules (SD-VAE, BERT) use the cool fill; trainable modules use "
          "the warm fill.\n"
          "\u2022  The quantile head and its pinball loss are new in this revision.",
          size=9.5, spacing=1.02)
    swatch_legend(s, I(0.34), I(3.46),
                  [("Frozen", FROZEN_F, FROZEN_E, None), ("Trainable", TRAIN_F, TRAIN_E, None)],
                  size=9)
    swatch_legend(s, I(0.34), I(3.74), [("New in this revision", NEW_F, NEW_E, None)], size=9)
    return s
