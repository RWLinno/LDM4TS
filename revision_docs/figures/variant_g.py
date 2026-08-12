#!/usr/bin/env python3
"""Variant G - dense two-column figure on a strict grid, ~1.8:1.

Three stages fill the full width with no dead space. Every box sits on a shared column grid
and one of four row baselines, so labels align, gutters are equal, and every arrow is either
horizontal or vertical between edge midpoints. Style is the author's throughout: 1.5 pt black
outlines, roundRect adj = 5281, 15 pt bold module labels, 12 pt annotations, the author's
accent fills, and the author's own bitmaps.
"""
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

import fignative as N
from figlib import blank_slide

I = Inches

# --- grid. Artwork spans 12.30 x 6.70 in => 1.84:1, inside the required 1..2 band.
L, T = I(0.52), I(0.52)
W, H = I(12.30), I(6.70)
GUT = I(0.22)                                   # the single gutter used everywhere
COLW = (W - 2 * GUT) / 3                        # three equal stage columns
C = [L, L + COLW + GUT, L + 2 * (COLW + GUT)]
ROW = I(0.52)                                   # module height, matches the author's 0.49
TAU = "\u03c4"
HAT_Y = "\u0176"


def _stage_title(s, i, x, text):
    """Stage heading in the author's annotation style, on a shared baseline."""
    return N.note(s, x, T, COLW, I(0.26), f"{i}.  {text}", size=N.PT_NOTE,
                  align=PP_ALIGN.LEFT)


def _stage1(s, a):
    x = C[0]
    _stage_title(s, 1, x, "Views from the observed window")
    y = T + I(0.30)
    box = N.frame(s, x, y, COLW, H - (y - T) - I(0.34))

    inp = N.pic(s, a["series_in"], x + I(0.10), y + I(0.10), COLW - I(0.20), I(0.92))
    N.note(s, x + I(0.10), y + I(1.04), COLW - I(0.20), I(0.22),
           "Observed window  X   (length L)", size=N.PT_NOTE, align=PP_ALIGN.CENTER)

    nrm = N.node(s, x + I(0.60), y + I(1.32), COLW - I(1.20), ROW, "Normalization",
                 role="operator")
    N.connect(s, inp, "b", nrm, "t")

    vt = N.node(s, x + I(0.60), y + I(2.06), COLW - I(1.20), ROW, "View Transforms",
                role="operator")
    N.connect(s, nrm, "b", vt, "t")

    # the author's three view bitmaps, stacked and labelled, filling the lower half
    vy = y + I(2.82)
    strips = []
    for k, nm in (("view_seg", "SEG"), ("view_gaf", "GAF"), ("view_rp", "RP")):
        N.note(s, x + I(0.12), vy + I(0.04), I(0.50), I(0.22), nm, size=N.PT_NOTE)
        strips.append(N.pic(s, a[k], x + I(0.68), vy, COLW - I(0.80), I(0.34)))
        vy += I(0.46)
    N.connect(s, vt, "b", strips[0], "t")

    enc = N.node(s, x + I(0.30), vy + I(0.14), COLW - I(0.60), ROW, "SD-VAE Encoder",
                 role="frozen")
    N.connect(s, strips[-1], "b", enc, "t")
    return enc


def _stage2(s, a, enc):
    x = C[1]
    _stage_title(s, 2, x, "One latent state, gated FC / TC conditioning")
    y = T + I(0.30)
    N.frame(s, x, y, COLW, H - (y - T) - I(0.34))

    z = N.node(s, x + I(0.42), y + I(0.14), COLW - I(0.84), ROW, "Latent state  z",
               role="state")
    N.bus(s, enc, "r", z, "l")

    unet = N.node(s, x + I(0.42), y + I(0.88), COLW - I(0.84), ROW, "MMCG-UNet Denoiser",
                  role="module")
    N.connect(s, z, "b", unet, "t")

    # conditioning row, feeding the denoiser through the gate: all orthogonal
    fft = N.node(s, x + I(0.10), y + I(1.62), I(1.62), ROW, "FFT Encoder", role="module")
    bert = N.node(s, x + I(2.10), y + I(1.62), I(1.62), ROW, "BERT Tokenizer",
                  role="frozen")
    N.note(s, x + I(0.10), y + I(2.16), I(1.62), I(0.22), "Frequency (FC)",
           size=N.PT_NOTE, align=PP_ALIGN.CENTER, color=N.ACCENT)
    N.note(s, x + I(2.10), y + I(2.16), I(1.62), I(0.22), "Numerical text (TC)",
           size=N.PT_NOTE, align=PP_ALIGN.CENTER, color=N.ACCENT)

    gate = N.node(s, x + I(0.42), y + I(2.44), COLW - I(0.84), ROW, "Gated Fusion  \u2192  c",
                  role="module")
    N.bus(s, fft, "b", gate, "l", color=N.ACCENT)
    N.bus(s, bert, "b", gate, "r", color=N.ACCENT)
    N.connect(s, gate, "t", unet, "b", color=N.ACCENT)
    N.note(s, x + I(0.42), y + I(2.98), COLW - I(0.84), I(0.22),
           "cross-attention into the denoiser", size=N.PT_NOTE, align=PP_ALIGN.CENTER,
           color=N.ACCENT)

    dec = N.node(s, x + I(0.42), y + I(3.26), COLW - I(0.84), ROW, "SD-VAE Decoder",
                 role="frozen")
    N.bus(s, unet, "r", dec, "r")

    recon = []
    ry = y + I(3.96)
    for i, k in enumerate(("recon_a", "recon_b", "recon_c")):
        recon.append(N.pic(s, a[k], x + I(0.52) + i * I(1.16), ry, I(0.96), I(0.96)))
    N.connect(s, dec, "b", recon[1], "t")
    N.note(s, x + I(0.10), ry + I(1.02), COLW - I(0.20), I(0.22), "Decoded views",
           size=N.PT_NOTE, align=PP_ALIGN.CENTER)
    return recon[1]


def _stage3(s, a, recon):
    x = C[2]
    _stage_title(s, 3, x, "Time domain and calibration")
    y = T + I(0.30)
    N.frame(s, x, y, COLW, H - (y - T) - I(0.34))

    flat = N.node(s, x + I(0.42), y + I(0.14), COLW - I(0.84), ROW, "Flatten",
                  role="operator")
    N.bus(s, recon, "r", flat, "l")

    proj = N.node(s, x + I(0.42), y + I(0.88), COLW - I(0.84), ROW, "Temporal Projection",
                  role="module")
    N.connect(s, flat, "b", proj, "t")

    dnorm = N.node(s, x + I(0.10), y + I(1.62), I(1.62), ROW, "Denormalization",
                   role="operator")
    qh = N.node(s, x + I(2.10), y + I(1.62), I(1.62), ROW, "Quantile Head", role="new")
    N.bus(s, proj, "b", dnorm, "t")
    N.bus(s, proj, "b", qh, "t")
    N.note(s, x + I(2.10), y + I(2.16), I(1.62), I(0.22), "pinball loss", size=N.PT_NOTE,
           align=PP_ALIGN.CENTER)

    out = N.node(s, x + I(0.10), y + I(2.16), I(1.62), I(0.30), "Output  " + HAT_Y,
                 role="operator", size=N.PT_NOTE)
    yt = N.node(s, x + I(2.10), y + I(2.44), I(1.62), I(0.30), "Intervals  Y" + TAU,
                role="new", size=N.PT_NOTE)
    N.connect(s, dnorm, "b", out, "t")
    N.connect(s, qh, "b", yt, "t", tail=False)

    band = N.pic(s, a["series_out"], x + I(0.10), y + I(2.90), COLW - I(0.20), I(0.94))
    N.bus(s, out, "b", band, "t")
    N.note(s, x + I(0.10), y + I(3.88), COLW - I(0.20), I(0.22),
           "Forecast horizon  H,  with calibrated intervals", size=N.PT_NOTE,
           align=PP_ALIGN.CENTER)

    # role key, filling the remaining band at the foot of the column
    ky = y + I(4.18)
    N.frame(s, x + I(0.10), ky, COLW - I(0.20), I(0.62))
    N.node(s, x + I(0.20), ky + I(0.08), I(1.02), I(0.22), "Frozen", role="frozen",
           size=N.PT_NOTE, rounded=False, name="gen_box_key_frozen")
    N.node(s, x + I(1.34), ky + I(0.08), I(1.10), I(0.22), "Trainable", role="module",
           size=N.PT_NOTE, rounded=False, name="gen_box_key_train")
    N.node(s, x + I(2.56), ky + I(0.08), I(1.14), I(0.22), "New", role="new",
           size=N.PT_NOTE, rounded=False, name="gen_box_key_new")
    N.note(s, x + I(0.20), ky + I(0.32), COLW - I(0.40), I(0.26),
           "No masked future region.", size=N.PT_NOTE, align=PP_ALIGN.LEFT)


def variant_g(prs, assets):
    s = blank_slide(prs)
    enc = _stage1(s, assets)
    recon = _stage2(s, assets, enc)
    _stage3(s, assets, recon)
    return s
