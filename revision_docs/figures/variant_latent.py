#!/usr/bin/env python3
"""Revised latent-space / diffusion detail figure (reviewer R5.4).

Problems in the original slide 17 that this rebuild fixes:
  - two apparent latent states  ->  one latent state z, with the diffusion trajectory drawn
    inside a single latent box (z_0 ... z_t ... z_0-hat), so there is no second state
  - unclear FC / TC arrows      ->  both conditions are labelled at their injection point and
    enter the denoiser through named cross-attention blocks
  - stray "?" placeholder boxes ->  removed; the shapes they stood in for are drawn properly
  - "Masked Images"             ->  "Decoded views", consistent with R7.2
  - "Descriptive text embedding"->  "Numerical-summary text (TC)"

The author's real bitmaps (series plots, view strips, reconstruction thumbnails, frequency
plot) are reused.
"""
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

from figcommon import LEGEND, TAU, role_box, stage_panel
from figlib import (ACC, GREY, INK, NEW_E, arrow, blank_slide, box, elbow, label, pic,
                    swatch_legend, variant_tag)

I = Inches

TS_X, TS_W = I(0.34), I(3.30)
PX_X, PX_W = I(3.94), I(2.94)
LT_X, LT_W = I(7.18), I(5.82)
PY, PH = I(1.52), I(4.86)


def _time_series(s, a):
    stage_panel(s, TS_X, PY, TS_W, PH, "Time-series space",
                sub="Observed window in, forecast out; no future values are encoded.")
    cx = TS_X + TS_W / 2
    pic(s, a["series_in"], TS_X + I(0.16), PY + I(0.18), TS_W - I(0.32), I(0.86), edge=GREY)
    label(s, TS_X, PY + I(1.06), TS_W, I(0.18), "input  X  (observed window)", size=9,
          italic=True, align=PP_ALIGN.CENTER)

    role_box(s, TS_X + I(0.42), PY + I(1.36), I(2.46), I(0.38), "Vision encoder (views)",
             "op", size=9)
    role_box(s, TS_X + I(0.42), PY + I(1.86), I(2.46), I(0.38), "FFT encoder  \u2192  FC",
             "train", size=9)
    role_box(s, TS_X + I(0.42), PY + I(2.36), I(2.46), I(0.38),
             "BERT tokenizer  \u2192  TC", "frozen", size=9)
    arrow(s, cx, PY + I(1.24), cx, PY + I(1.36), lw=1.2)

    role_box(s, TS_X + I(0.42), PY + I(3.00), I(2.46), I(0.40), "Temporal projection",
             "train", size=9)
    role_box(s, TS_X + I(0.42), PY + I(3.52), I(1.16), I(0.34), "De-norm.", "op", size=8.5)
    role_box(s, TS_X + I(1.72), PY + I(3.52), I(1.16), I(0.34), "Quantile head", "new",
             size=8.5)
    arrow(s, TS_X + I(1.00), PY + I(3.40), TS_X + I(1.00), PY + I(3.52), lw=1.1)
    arrow(s, TS_X + I(2.30), PY + I(3.40), TS_X + I(2.30), PY + I(3.52), lw=1.1, color=NEW_E)

    pic(s, a["series_out"], TS_X + I(0.16), PY + I(3.98), TS_W - I(0.32), I(0.52), edge=GREY)
    label(s, TS_X, PY + I(4.52), TS_W, I(0.18),
          "forecast  \u0176  and intervals  Y" + TAU, size=9, italic=True,
          align=PP_ALIGN.CENTER)
    arrow(s, TS_X + I(1.00), PY + I(3.86), TS_X + I(1.00), PY + I(3.98), lw=1.1)


def _pixel_space(s, a):
    stage_panel(s, PX_X, PY, PX_W, PH, "Pixel space",
                sub="Three deterministic views of X; decoded views come back here.")
    cx = PX_X + PX_W / 2
    vy = PY + I(0.28)
    for k, n in (("lat_seg", "SEG"), ("lat_gaf", "GAF"), ("lat_rp", "RP")):
        label(s, PX_X + I(0.14), vy + I(0.02), I(0.46), I(0.20), n, size=9, bold=True)
        pic(s, a[k], PX_X + I(0.64), vy, I(2.14), I(0.26), edge=GREY)
        vy += I(0.40)

    role_box(s, PX_X + I(0.36), PY + I(1.62), I(2.22), I(0.40), "SD-VAE encoder",
             "frozen", size=9)
    arrow(s, cx, PY + I(1.48), cx, PY + I(1.62), lw=1.2)

    role_box(s, PX_X + I(0.36), PY + I(2.60), I(2.22), I(0.40), "SD-VAE decoder",
             "frozen", size=9)
    for i, k in enumerate(("recon_a", "recon_b", "recon_c")):
        pic(s, a[k], PX_X + I(0.52) + i * I(0.68), PY + I(3.16), I(0.58), I(0.58),
            edge=GREY)
    arrow(s, cx, PY + I(3.00), cx, PY + I(3.16), lw=1.2)
    label(s, PX_X, PY + I(3.78), PX_W, I(0.18), "decoded views", size=9, italic=True,
          align=PP_ALIGN.CENTER)

    role_box(s, PX_X + I(0.36), PY + I(4.04), I(2.22), I(0.36),
             "Resize / interpolate / flatten", "op", size=8.5)
    arrow(s, cx, PY + I(3.98), cx, PY + I(4.04), lw=1.1)


def _latent_space(s, a):
    """One latent box holding the whole diffusion trajectory: no second latent state."""
    stage_panel(s, LT_X, PY, LT_W, PH, "Latent space  \u2014  one state, one trajectory",
                sub="z is the only latent state; the arrows show its forward and reverse "
                    "trajectory, not a second state.")
    inner = box(s, LT_X + I(0.20), PY + I(0.26), LT_W - I(0.40), I(1.70), "", None,
                GREY, lw=0.75)
    inner.name = "stage_latentbox"
    label(s, LT_X + I(0.32), PY + I(0.34), I(4.00), I(0.20),
          "single latent state  z   (one state, shared by all three views)", size=9,
          bold=True)

    # One row of states, with the forward (noising) arrows above and the reverse (denoising)
    # arrows below. Every box is a time step of the SAME state, which is what makes it
    # unambiguous that there is only one latent state.
    ty = PY + I(0.94)
    bw, bh, step = I(0.66), I(0.50), I(1.06)
    xs = [LT_X + I(0.46) + i * step for i in range(4)]
    names = ["z\u2080", "z\u2081", "z\u209c", "z\u209c\u208a\u2081"]
    for x, nm in zip(xs, names):
        b = box(s, x, ty, bw, bh, nm, None, INK, size=10.5, lw=1.0)
        b.name = "lat_state_" + nm
    label(s, xs[3] + bw + I(0.06), ty + I(0.13), I(0.24), I(0.24), "\u22ef", size=12,
          color=INK)

    for i in range(3):
        arrow(s, xs[i] + bw, ty + I(0.16), xs[i + 1], ty + I(0.16), lw=1.1, color=GREY)
        arrow(s, xs[i + 1], ty + I(0.36), xs[i] + bw, ty + I(0.36), lw=1.2, color=ACC)
    label(s, xs[0], ty - I(0.24), I(3.00), I(0.20),
          "forward noising   q(z\u209c | z\u209c\u208b\u2081)", size=8.5, italic=True,
          color=GREY)
    label(s, xs[0], ty + bh + I(0.02), I(3.60), I(0.20),
          "reverse denoising   p\u03b8(z\u209c\u208b\u2081 | z\u209c, c)", size=8.5,
          italic=True, color=ACC)
    label(s, LT_X + I(4.66), ty + I(0.06), I(1.02), I(0.40),
          "same state,\nsuccessive steps", size=8.5, italic=True, color=GREY)

    # denoiser with named cross-attention blocks, below the latent box
    dy = PY + I(2.36)
    role_box(s, LT_X + I(1.62), dy, I(2.58), I(0.44), "MMCG-UNet denoiser", "train")
    for lbl, dx in (("cross-attn (FC)", 0.02), ("cross-attn (TC)", 1.36)):
        role_box(s, LT_X + I(1.62 + dx), dy + I(0.56), I(1.20), I(0.34), lbl, "train",
                 size=8.5)
    arrow(s, LT_X + I(2.24), dy + I(0.56), LT_X + I(2.24), dy + I(0.44), lw=1.1, color=ACC)
    arrow(s, LT_X + I(3.58), dy + I(0.56), LT_X + I(3.58), dy + I(0.44), lw=1.1, color=ACC)
    arrow(s, LT_X + I(2.91), dy, LT_X + I(2.91), PY + I(1.96), lw=1.4, color=ACC)
    label(s, LT_X + I(2.98), PY + I(2.02), I(2.70), I(0.20),
          "predicts the noise at every reverse step", size=8.5, italic=True, color=ACC)

    # conditioning sources
    cy = dy + I(1.10)
    role_box(s, LT_X + I(0.24), cy, I(1.66), I(0.38), "FFT encoder", "train", size=9)
    pic(s, a["freq_plot"], LT_X + I(0.24), cy + I(0.44), I(1.66), I(0.44), edge=GREY)
    label(s, LT_X + I(0.24), cy + I(0.92), I(1.66), I(0.18), "frequency embedding  (FC)",
          size=8.5, bold=True, align=PP_ALIGN.CENTER, color=ACC)

    role_box(s, LT_X + I(2.20), cy, I(1.66), I(0.38), "BERT tokenizer", "frozen", size=9)
    label(s, LT_X + I(2.20), cy + I(0.44), I(1.66), I(0.44),
          "\u201cmean 0.42, std 0.18,\ntrend +0.03, period 24\u201d", size=8,
          italic=True, align=PP_ALIGN.CENTER, color=GREY)
    label(s, LT_X + I(2.06), cy + I(0.92), I(1.94), I(0.18),
          "numerical-summary text  (TC)", size=8.5, bold=True, align=PP_ALIGN.CENTER,
          color=ACC)

    role_box(s, LT_X + I(4.16), cy, I(1.42), I(0.38), "Gated fusion", "train", size=9)
    pic(s, a["icon_gate"], LT_X + I(4.66), cy + I(0.46), I(0.40), I(0.40))
    arrow(s, LT_X + I(1.90), cy + I(0.19), LT_X + I(2.20), cy + I(0.19), lw=1.0, color=ACC)
    arrow(s, LT_X + I(3.86), cy + I(0.19), LT_X + I(4.16), cy + I(0.19), lw=1.0, color=ACC)
    elbow(s, LT_X + I(4.87), cy, LT_X + I(4.16), dy + I(0.22), color=ACC, lw=1.25)
    label(s, LT_X + I(4.24), cy + I(0.92), I(1.50), I(0.18), "conditioning  c", size=8.5,
          bold=True, align=PP_ALIGN.CENTER, color=ACC)


def variant_latent(prs, arg):
    lat_index, a = arg
    s = blank_slide(prs)
    variant_tag(s, "Revised latent-space detail figure  (answers R5.4)")
    label(s, I(0.34), I(0.46), I(12.66), I(0.24),
          "Latent diffusion in LDM4TS: a single latent state z, with frequency (FC) and "
          "numerical-summary text (TC) injected by cross-attention",
          size=12, font="Arial", bold=True)
    label(s, I(0.34), I(0.76), I(12.66), I(0.22),
          "Fixes relative to the previous version: one latent state instead of two, named "
          "FC/TC injection points, and the placeholder boxes removed.",
          size=9.5, italic=True)

    _time_series(s, a)
    _pixel_space(s, a)
    _latent_space(s, a)

    arrow(s, TS_X + TS_W, PY + I(1.55), PX_X, PY + I(1.55), lw=1.3)
    arrow(s, PX_X + PX_W, PY + I(1.82), LT_X, PY + I(1.10), lw=1.3)
    arrow(s, PX_X + PX_W / 2 + I(1.34), PY + I(2.80), PX_X + PX_W / 2 + I(1.46),
          PY + I(2.80), lw=0.6)
    swatch_legend(s, I(0.36), I(6.94), LEGEND, size=9)
    return s
