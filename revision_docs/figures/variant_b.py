#!/usr/bin/env python3
"""Variant B - the same artwork re-arranged into a left-to-right three-stage reading order.

The author's real bitmaps (SEG / GAF / RP strips, the gate icon, the reconstruction
thumbnails, the input and output series plots) are re-placed here; only the surrounding
boxes are redrawn, in the author's own palette.
"""
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

from figcommon import (CLAIM, LEGEND, TAU, TITLE, flow_chevron, role_box, stage_panel)
from figlib import (ACC, GREY, INK, NEW_E, arrow, blank_slide, elbow, label, pic,
                    swatch_legend, variant_tag)

I = Inches

P1X, P1W = I(0.30), I(3.95)
P2X, P2W = I(4.68), I(4.28)
P3X, P3W = I(9.38), I(3.65)
PY, PH = I(1.46), I(4.92)
PB = PY + PH


def _stage1(s, a):
    stage_panel(s, P1X, PY, P1W, PH, "1.  Observed-window multi-view generation",
                sub="Deterministic transforms; the future is never used as an input.")
    cx = P1X + P1W / 2

    pic(s, a["series_in"], cx - I(1.72), PY + I(0.14), I(3.44), I(0.96), edge=GREY)
    label(s, P1X + I(0.12), PY + I(1.14), P1W - I(0.24),
          I(0.20), "Time series input  X   (observed window, length L)",
          size=9, align=PP_ALIGN.CENTER, italic=True)

    role_box(s, cx - I(1.10), PY + I(1.42), I(2.20), I(0.38), "Instance normalisation", "op")
    arrow(s, cx, PY + I(1.80), cx, PY + I(2.06), lw=1.25)
    role_box(s, cx - I(1.52), PY + I(2.06), I(3.04), I(0.38),
             "View transforms:  SEG / GAF / RP", "op")
    arrow(s, cx, PY + I(2.44), cx, PY + I(2.66), lw=1.25)

    ty = PY + I(2.70)
    for key, name in (("view_seg", "SEG"), ("view_gaf", "GAF"), ("view_rp", "RP")):
        label(s, P1X + I(0.14), ty + I(0.03), I(0.46), I(0.24), name, size=9, bold=True)
        pic(s, a[key], P1X + I(0.62), ty, I(3.06), I(0.32), edge=GREY)
        ty += I(0.44)

    arrow(s, cx, ty + I(0.02), cx, ty + I(0.24), lw=1.25)
    role_box(s, cx - I(1.24), ty + I(0.20), I(2.48), I(0.40),
             "SD-VAE encoder", "frozen", sub="Stable Diffusion, weights frozen")


def _stage2(s, a):
    stage_panel(s, P2X, PY, P2W, PH, "2.  One latent state, gated FC / TC conditioning",
                sub="A single latent state is denoised; conditions enter by cross-attention.")
    rx, rw = P2X + I(1.86), I(2.24)
    rc = rx + rw / 2

    role_box(s, rx, PY + I(0.16), rw, I(0.44),
             "Latent state  z\n(single, shared by all views)", "state", size=9)
    arrow(s, rc, PY + I(0.60), rc, PY + I(0.86), lw=1.4)
    unet = role_box(s, rx, PY + I(0.86), rw, I(0.48), "MMCG-UNet denoiser", "train")
    arrow(s, rc, PY + I(1.34), rc, PY + I(1.60), lw=1.4)
    role_box(s, rx, PY + I(1.60), rw, I(0.42), "SD-VAE decoder", "frozen")
    arrow(s, rc, PY + I(2.02), rc, PY + I(2.26), lw=1.4)

    ry = PY + I(2.26)
    for i, key in enumerate(("recon_a", "recon_b", "recon_c")):
        pic(s, a[key], rx + I(0.28) + i * I(0.64), ry, I(0.56), I(0.56), edge=GREY)
    label(s, rx + I(0.24), ry + I(0.60), rw - I(0.24), I(0.20), "Decoded views", size=9,
          align=PP_ALIGN.CENTER, italic=True)

    # conditioning column on the left of the panel, feeding the gate then the denoiser
    lx, lw = P2X + I(0.16), I(1.54)
    role_box(s, lx, PY + I(0.90), lw, I(0.42), "FFT encoder", "train")
    label(s, lx, PY + I(1.33), lw, I(0.20), "FC", size=9, bold=True,
          align=PP_ALIGN.CENTER, color=ACC)
    role_box(s, lx, PY + I(1.86), lw, I(0.42), "BERT tokenizer", "frozen")
    label(s, lx, PY + I(2.29), lw, I(0.20), "TC", size=9, bold=True,
          align=PP_ALIGN.CENTER, color=ACC)

    arrow(s, lx + lw / 2, PY + I(1.53), lx + lw / 2, PY + I(1.86), lw=1.2, color=ACC)
    gate = role_box(s, lx, PY + I(2.82), lw, I(0.42), "Gated fusion", "train")
    arrow(s, lx + lw / 2, PY + I(2.49), lx + lw / 2, PY + I(2.82), lw=1.2, color=ACC)
    pic(s, a["icon_gate"], lx + lw + I(0.02), PY + I(2.86), I(0.34), I(0.34))
    elbow(s, lx + lw + I(0.38), PY + I(3.03), rx, PY + I(1.10), color=ACC, lw=1.25)
    label(s, lx + I(0.02), PY + I(3.28), lw + I(0.60), I(0.34),
          "cross-attention\ninto the denoiser", size=8.5, italic=True, color=ACC)

    label(s, lx, PY + I(0.30), lw, I(0.52),
          "Frequency of X\n+ numerical summary", size=8.5, italic=True,
          align=PP_ALIGN.CENTER, color=GREY)


def _stage3(s, a):
    stage_panel(s, P3X, PY, P3W, PH, "3.  Time-domain decoding and calibration",
                sub="The forecast comes from a separate projection, not from the images.")
    cx = P3X + P3W / 2

    role_box(s, cx - I(1.22), PY + I(0.16), I(2.44), I(0.38), "Flatten decoded views", "op")
    arrow(s, cx, PY + I(0.54), cx, PY + I(0.78), lw=1.4)
    role_box(s, cx - I(1.22), PY + I(0.78), I(2.44), I(0.44), "Temporal projection", "train")

    arrow(s, cx, PY + I(1.22), cx, PY + I(1.44), lw=1.4)
    label(s, cx - I(1.60), PY + I(1.44), I(3.20), I(0.20),
          "shared projected features", size=8.5, italic=True, align=PP_ALIGN.CENTER,
          color=GREY)

    lx, rxx, bw = P3X + I(0.14), P3X + I(1.88), I(1.62)
    arrow(s, cx, PY + I(1.66), lx + bw / 2, PY + I(1.90), lw=1.25)
    arrow(s, cx, PY + I(1.66), rxx + bw / 2, PY + I(1.90), lw=1.25, color=NEW_E)
    role_box(s, lx, PY + I(1.90), bw, I(0.40), "De-normalisation", "op", size=9)
    role_box(s, rxx, PY + I(1.90), bw, I(0.40), "Quantile head", "new", size=9)
    label(s, rxx, PY + I(2.32), bw, I(0.20), "pinball loss", size=8.5, italic=True,
          align=PP_ALIGN.CENTER, color=NEW_E)

    arrow(s, lx + bw / 2, PY + I(2.30), lx + bw / 2, PY + I(2.56), lw=1.25)
    arrow(s, rxx + bw / 2, PY + I(2.52), rxx + bw / 2, PY + I(2.56), lw=1.25, color=NEW_E)
    label(s, lx, PY + I(2.58), bw, I(0.22), "point forecast  \u0176", size=9.5, bold=True,
          align=PP_ALIGN.CENTER)
    label(s, rxx, PY + I(2.58), bw, I(0.22), "intervals  Y" + TAU, size=9.5, bold=True,
          align=PP_ALIGN.CENTER, color=NEW_E)

    pic(s, a["series_out"], cx - I(1.62), PY + I(2.92), I(3.24), I(0.92), edge=GREY)
    label(s, P3X + I(0.12), PY + I(3.88), P3W - I(0.24), I(0.20),
          "Forecast horizon  H", size=9, align=PP_ALIGN.CENTER, italic=True)


def variant_b(prs, assets):
    s = blank_slide(prs)
    variant_tag(s, "Variant B  \u2014  three-stage left-to-right re-arrangement")
    label(s, I(0.30), I(0.46), I(12.74), I(0.24), TITLE, size=12.5, font="Arial", bold=True)
    label(s, I(0.30), I(0.76), I(12.74), I(0.22), CLAIM, size=10, italic=True)

    _stage1(s, assets)
    _stage2(s, assets)
    _stage3(s, assets)

    flow_chevron(s, P1X + P1W + I(0.06), I(3.48), I(0.32), I(0.44))
    flow_chevron(s, P2X + P2W + I(0.06), I(3.48), I(0.32), I(0.44))
    swatch_legend(s, I(0.32), I(6.94), LEGEND, size=9)
    return s
