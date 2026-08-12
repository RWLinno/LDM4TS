#!/usr/bin/env python3
"""Variant H - compact figure at ~1.45:1 in three full-width bands.

The author's own figure is 1.25:1 and dense; this variant keeps that character. The three
stages become three full-width bands, and the reading direction alternates - band 1 runs left
to right, band 2 right to left, band 3 left to right - so consecutive bands are joined by a
single short vertical arrow at the edge where they meet. Every arrow is therefore orthogonal
between edge midpoints, nothing crosses, and each band is filled across the full width, which
is what keeps the blank-block figure low.

Style is the author's throughout: 1.5 pt black outlines, roundRect adj = 5281, 15 pt bold
Times New Roman labels, 12 pt annotations, the author's accent fills and bitmaps.
"""
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

import fignative as N
from figlib import blank_slide

I = Inches

L, T = I(3.10), I(0.94)          # title baseline
W = I(7.10)
PAD = I(0.10)
IW = W - 2 * PAD                 # inner width available to content
ROW = I(0.44)                    # module height
GAP = I(0.12)                    # the single horizontal gap between siblings
TAU = "\u03c4"
HAT_Y = "\u0176"

B1, B2, B3 = I(1.18), I(2.86), I(4.66)   # band tops
BH = I(1.56)


def _band(s, y, title):
    fr = N.frame(s, L, y, W, BH, lw=N.LW_MAIN)
    N.note(s, L + PAD, y - I(0.24), W - 2 * PAD, I(0.22), title, size=N.PT_NOTE)
    return fr


def _row_x(widths):
    """Left edges for a run of siblings, spread across the inner width with equal gaps."""
    total = sum(widths) + GAP * (len(widths) - 1)
    x = L + PAD + (IW - total) // 2
    out = []
    for w in widths:
        out.append(x)
        x += w + GAP
    return out


def _band1(s, a):
    """Observed window to view embeddings, left to right."""
    _band(s, B1, "1.  Views generated from the observed window  X")
    cy = B1 + I(0.50)                      # shared centre line for this band
    xs = _row_x([I(1.66), I(1.30), I(1.90), I(1.34)])

    pic = N.pic(s, a["series_in"], xs[0], cy - I(0.33), I(1.66), I(0.66))
    N.note(s, xs[0], cy + I(0.36), I(1.66), I(0.20), "Observed window  X",
           size=N.PT_NOTE, align=PP_ALIGN.CENTER)

    nrm = N.node(s, xs[1], cy - ROW // 2, I(1.30), ROW, "Normalization", role="operator")
    N.connect(s, pic, "r", nrm, "l")

    # the three view bitmaps, boxed as a group so the arrow lands on one anchor
    grp = N.frame(s, xs[2], cy - I(0.45), I(1.90), I(0.90), lw=N.LW_MAIN)
    vy = cy - I(0.39)
    for k, nm in (("view_seg", "SEG"), ("view_gaf", "GAF"), ("view_rp", "RP")):
        N.note(s, xs[2] + I(0.04), vy + I(0.01), I(0.46), I(0.20), nm, size=N.PT_NOTE)
        N.pic(s, a[k], xs[2] + I(0.52), vy, I(1.32), I(0.24))
        vy += I(0.28)
    N.connect(s, nrm, "r", grp, "l")
    N.note(s, xs[2], cy + I(0.47), I(1.90), I(0.20), "SEG / GAF / RP views",
           size=N.PT_NOTE, align=PP_ALIGN.CENTER)

    enc = N.node(s, xs[3], cy - ROW // 2, I(1.34), ROW, "SD-VAE\nEncoder", role="frozen",
                 size=N.PT_NOTE)
    N.connect(s, grp, "r", enc, "l")
    return enc


def _band2(s, a, enc):
    """One latent state, conditioned, then decoded. Runs right to left."""
    _band(s, B2, "2.  A single latent state  z ,  conditioned by FC and TC")
    cy = B2 + I(0.42)
    # right to left: z, denoiser, decoder, decoded views
    xs = _row_x([I(1.74), I(1.70), I(1.54), I(1.42)])
    recon_x, dec_x, unet_x, z_x = xs

    z = N.node(s, z_x, cy - ROW // 2, I(1.42), ROW, "Latent state  z", role="state",
               size=N.PT_NOTE)
    N.connect(s, enc, "b", z, "t")

    unet = N.node(s, unet_x, cy - ROW // 2, I(1.54), ROW, "MMCG-UNet\nDenoiser",
                  role="module", size=N.PT_NOTE)
    N.connect(s, z, "l", unet, "r")

    dec = N.node(s, dec_x, cy - ROW // 2, I(1.70), ROW, "SD-VAE\nDecoder", role="frozen",
                 size=N.PT_NOTE)
    N.connect(s, unet, "l", dec, "r")

    grp = N.frame(s, recon_x, cy - I(0.34), I(1.74), I(0.68), lw=N.LW_MAIN)
    for i, k in enumerate(("recon_a", "recon_b", "recon_c")):
        N.pic(s, a[k], recon_x + I(0.10) + i * I(0.54), cy - I(0.28), I(0.46), I(0.56))
    N.connect(s, dec, "l", grp, "r")
    N.note(s, recon_x, cy + I(0.36), I(1.74), I(0.20), "Decoded views", size=N.PT_NOTE,
           align=PP_ALIGN.CENTER)

    # conditioning sub-row, gate sitting directly under the denoiser
    sy = B2 + I(0.98)
    fft = N.node(s, dec_x, sy, I(1.70), I(0.36), "FFT Encoder  \u2192  FC", role="module",
                 size=N.PT_NOTE)
    bert = N.node(s, recon_x, sy, I(1.74), I(0.36), "BERT: numerical text (TC)",
                  role="frozen", size=N.PT_NOTE)
    gate = N.node(s, unet_x, sy, I(1.54), I(0.36), "Gated Fusion  c", role="module",
                  size=N.PT_NOTE)
    N.connect(s, fft, "r", gate, "l", color=N.ACCENT)
    N.connect(s, bert, "t", fft, "b", color=N.ACCENT)
    N.connect(s, gate, "t", unet, "b", color=N.ACCENT)
    # Sits on the same baseline as the conditioning row rather than a hair above it.
    N.note(s, z_x, sy - I(0.06), I(1.42), I(0.56),
           "FC and TC enter by\ncross-attention", size=N.PT_NOTE, align=PP_ALIGN.CENTER,
           color=N.ACCENT)
    return grp


def _band3(s, a, recon):
    """Back to the time domain, with the calibrated head. Left to right."""
    _band(s, B3, "3.  Time-domain forecast  " + HAT_Y + "  and calibrated intervals  Y" + TAU)
    cy = B3 + I(0.50)
    xs = _row_x([I(1.24), I(1.56), I(1.44), I(1.62)])

    flat = N.node(s, xs[0], cy - ROW // 2, I(1.24), ROW, "Flatten", role="operator",
                  size=N.PT_NOTE)
    N.connect(s, recon, "b", flat, "t")

    proj = N.node(s, xs[1], cy - ROW // 2, I(1.56), ROW, "Temporal\nProjection",
                  role="module", size=N.PT_NOTE)
    N.connect(s, flat, "r", proj, "l")

    dn = N.node(s, xs[2], cy - I(0.46), I(1.44), I(0.36), "Denorm.  \u2192  " + HAT_Y,
                role="operator", size=N.PT_NOTE)
    qh = N.node(s, xs[2], cy + I(0.10), I(1.44), I(0.36), "Quantile Head", role="new",
                size=N.PT_NOTE)
    N.bus(s, proj, "r", dn, "l")
    N.bus(s, proj, "r", qh, "l")
    N.note(s, xs[2], cy + I(0.48), I(1.44), I(0.20), "pinball loss  \u2192  Y" + TAU,
           size=N.PT_NOTE, align=PP_ALIGN.CENTER)

    band = N.pic(s, a["series_out"], xs[3], cy - I(0.40), I(1.62), I(0.80))
    N.connect(s, dn, "r", band, "l")
    N.note(s, xs[3], cy + I(0.42), I(1.62), I(0.26), "Forecast  +  intervals",
           size=N.PT_NOTE, align=PP_ALIGN.CENTER)


def variant_h(prs, assets):
    s = blank_slide(prs)
    enc = _band1(s, assets)
    recon = _band2(s, assets, enc)
    _band3(s, assets, recon)

    # role key, on the title baseline at the right so it costs no extra area
    kx = L + W - I(3.30)
    for i, (txt, role) in enumerate((("Frozen", "frozen"), ("Trainable", "module"),
                                     ("New", "new"))):
        N.node(s, kx + i * I(1.14), T - I(0.02), I(1.02), I(0.24), txt, role=role,
               size=N.PT_NOTE, rounded=False, name="gen_box_key_%s" % role)
    return s
