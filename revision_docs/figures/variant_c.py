#!/usr/bin/env python3
"""Variant C - the frozen / trainable distinction carries the whole layout.

Two role bands: everything frozen sits in the upper band, everything trainable in the lower
band, so which parameters are learned is legible at a glance. The single latent state sits in
the corridor between the bands, which is exactly where the two roles meet. Fill and stroke
are used consistently, and the author's real bitmaps and gate icon are reused.
"""
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

from figcommon import CLAIM, TAU, TITLE, role_box
from figlib import (ACC, FROZEN_E, FROZEN_F, GREY, INK, NEW_E, NEW_F, TRAIN_E, TRAIN_F,
                    arrow, blank_slide, box, elbow, label, pic, swatch_legend, variant_tag)

I = Inches

BX, BW = I(0.34), I(12.66)
TOP_Y, TOP_H = I(1.30), I(2.02)          # frozen band
COR_Y, COR_H = I(3.38), I(0.46)          # corridor holding the single latent state
BOT_Y, BOT_H = I(3.94), I(1.28)          # trainable band

FROZEN_BG = RGBColor(0xF4, 0xF8, 0xFC)
TRAIN_BG = RGBColor(0xFF, 0xFA, 0xF4)


def _band(s, y, h, title, fill, edge, sub):
    """A role band. Its caption sits inside the band, so the corridor between the two bands
    stays completely free for the latent state."""
    p = box(s, BX, y, BW, h, "", fill, edge, lw=1.0, adj=0.02)
    p.name = "band_" + title[:8]
    label(s, BX + I(0.16), y + I(0.05), I(6.40), I(0.22), title, size=11, font="Arial",
          bold=True, color=edge)
    label(s, BX + BW - I(5.36), y + I(0.06), I(5.20), I(0.20), sub, size=9, italic=True,
          align=PP_ALIGN.RIGHT, color=GREY)
    return p


def _frozen_band(s, a):
    _band(s, TOP_Y, TOP_H, "Frozen pretrained modules  (no gradient)", FROZEN_BG, FROZEN_E,
          "Stable-Diffusion VAE and BERT are used exactly as released")
    fy = TOP_Y + I(0.36)

    pic(s, a["series_in"], BX + I(0.22), fy, I(2.24), I(0.68), edge=GREY)
    label(s, BX + I(0.22), fy + I(0.72), I(2.24), I(0.34),
          "observed window  X\n(the only input to the model)", size=8.5,
          align=PP_ALIGN.CENTER, italic=True)

    vx = BX + I(2.78)
    for i, (k, n) in enumerate((("view_seg", "SEG"), ("view_gaf", "GAF"), ("view_rp", "RP"))):
        label(s, vx, fy + i * I(0.34) + I(0.02), I(0.44), I(0.22), n, size=9, bold=True)
        pic(s, a[k], vx + I(0.46), fy + i * I(0.34), I(1.72), I(0.28), edge=GREY)
    label(s, vx, fy + I(1.06), I(2.18), I(0.20), "deterministic views", size=8.5,
          italic=True, align=PP_ALIGN.CENTER)
    arrow(s, BX + I(2.50), fy + I(0.34), vx - I(0.04), fy + I(0.34), lw=1.25)

    ex = vx + I(2.24)
    arrow(s, ex - I(0.20), fy + I(0.34), ex, fy + I(0.34), lw=1.25)
    role_box(s, ex, fy + I(0.14), I(1.82), I(0.44), "SD-VAE encoder", "frozen")
    label(s, ex, fy + I(0.62), I(1.82), I(0.20), "views \u2192 latent", size=8.5,
          italic=True, align=PP_ALIGN.CENTER, color=GREY)

    tx = ex + I(2.10)
    role_box(s, tx, fy + I(0.14), I(1.82), I(0.44), "BERT tokenizer", "frozen")
    label(s, tx, fy + I(0.62), I(1.82), I(0.34),
          "numerical-summary text\n\u2192 TC", size=8.5, italic=True,
          align=PP_ALIGN.CENTER, color=ACC)

    dx = tx + I(2.10)
    role_box(s, dx, fy + I(0.14), I(1.82), I(0.44), "SD-VAE decoder", "frozen")
    label(s, dx, fy + I(0.62), I(1.82), I(0.20), "latent \u2192 views", size=8.5,
          italic=True, align=PP_ALIGN.CENTER, color=GREY)
    for i, k in enumerate(("recon_a", "recon_b", "recon_c")):
        pic(s, a[k], dx + I(0.24) + i * I(0.48), fy + I(0.88), I(0.42), I(0.42), edge=GREY)


def _trainable_band(s, a):
    _band(s, BOT_Y, BOT_H, "Trainable modules  (learned end-to-end)", TRAIN_BG, TRAIN_E,
          "denoiser, projections, gate, and the new quantile head")
    by = BOT_Y + I(0.38)
    xs = [BX + I(0.22), BX + I(2.28), BX + I(4.34), BX + I(6.80), BX + I(9.14),
          BX + I(11.12)]

    role_box(s, xs[0], by, I(1.72), I(0.44), "FFT encoder", "train")
    label(s, xs[0], by + I(0.47), I(1.72), I(0.20), "frequency embedding \u2192 FC",
          size=8.5, italic=True, align=PP_ALIGN.CENTER, color=ACC)
    role_box(s, xs[1], by, I(1.72), I(0.44), "Gated fusion", "train")
    pic(s, a["icon_gate"], xs[1] + I(0.70), by + I(0.48), I(0.30), I(0.30))
    role_box(s, xs[2], by, I(2.12), I(0.44), "MMCG-UNet denoiser", "train")
    label(s, xs[2], by + I(0.47), I(2.12), I(0.20), "FC/TC by cross-attention", size=8.5,
          italic=True, align=PP_ALIGN.CENTER, color=ACC)
    role_box(s, xs[3], by, I(2.00), I(0.44), "Temporal projection", "train")
    label(s, xs[3], by + I(0.47), I(2.00), I(0.20), "latent \u2192 time domain", size=8.5,
          italic=True, align=PP_ALIGN.CENTER, color=GREY)
    role_box(s, xs[4], by, I(1.66), I(0.44), "Quantile head", "new")
    label(s, xs[4], by + I(0.47), I(1.66), I(0.20), "pinball loss \u2192 Y" + TAU,
          size=8.5, italic=True, align=PP_ALIGN.CENTER, color=NEW_E)
    role_box(s, xs[5], by, I(1.42), I(0.44), "De-normalisation", "op", size=9)
    label(s, xs[5], by + I(0.47), I(1.42), I(0.20), "point forecast  \u0176", size=8.5,
          italic=True, align=PP_ALIGN.CENTER)

    for a_, b_ in ((xs[0] + I(1.72), xs[1]), (xs[1] + I(1.72), xs[2]),
                   (xs[2] + I(2.12), xs[3]), (xs[3] + I(2.00), xs[4]),
                   (xs[4] + I(1.66), xs[5])):
        arrow(s, a_ + I(0.03), by + I(0.22), b_ - I(0.03), by + I(0.22), lw=1.25)
    return xs, by


NOTE = ("Reading the figure:  the upper band holds the two pretrained modules that stay "
        "frozen, the lower band holds everything that receives gradients, and the single "
        "latent state z in the middle is the only place where the two meet. Frequency (FC) "
        "and numerical-summary text (TC) are injected into the denoiser by cross-attention, "
        "so there is no second latent state.")


def variant_c(prs, a):
    s = blank_slide(prs)
    variant_tag(s, "Variant C  \u2014  frozen / trainable emphasis")
    label(s, I(0.34), I(0.42), I(12.66), I(0.24), TITLE, size=12.5, font="Arial", bold=True)
    label(s, I(0.34), I(0.72), I(12.66), I(0.22), CLAIM, size=10, italic=True)

    _frozen_band(s, a)
    xs, by = _trainable_band(s, a)

    # ---- single latent state, in the corridor where the two roles meet
    role_box(s, BX + I(4.34), COR_Y, I(2.12), COR_H, "single latent state  z", "state",
             size=10.5)
    label(s, BX + I(6.60), COR_Y + I(0.10), I(3.20), I(0.24),
          "the only latent state; FC and TC are injected into the denoiser", size=9,
          italic=True, color=ACC)
    arrow(s, BX + I(5.40), TOP_Y + TOP_H, BX + I(5.40), COR_Y, lw=1.4)
    arrow(s, BX + I(5.40), COR_Y + COR_H, BX + I(5.40), BOT_Y, lw=1.4)
    arrow(s, BX + I(5.40), BOT_Y, BX + I(5.40), by, lw=1.4)

    label(s, I(0.34), I(5.52), I(12.66), I(0.60), NOTE, size=10, spacing=1.05)
    swatch_legend(s, I(0.36), I(6.44),
                  [("Frozen  (cool fill, blue outline)", FROZEN_F, FROZEN_E, None),
                   ("Trainable  (warm fill, orange outline)", TRAIN_F, TRAIN_E, None),
                   ("New in this revision  (green outline)", NEW_F, NEW_E, None)], size=9)
    return s
