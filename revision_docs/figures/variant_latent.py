#!/usr/bin/env python3
"""Revised latent-space / diffusion detail figure (reviewer R5.4), ~1.6:1.

Problems in the author's slide 17 that this rebuild fixes:
  - two apparent latent states  ->  one row of successive time steps of the SAME state,
    inside a single latent box, with forward noising above and reverse denoising below
  - unclear FC / TC arrows      ->  both conditions enter through named cross-attention
    blocks directly beneath the denoiser
  - stray "?" placeholder boxes ->  gone; the shapes they stood in for are drawn properly
  - "Masked Images"             ->  "Decoded views"
  - "Descriptive text embedding"->  "Numerical-summary text (TC)", with a real example string

Drawn in the author's own treatment and reusing the author's bitmaps.
"""
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

import fignative as N
from figlib import blank_slide

I = Inches

L, T = I(0.62), I(0.86)
W, H = I(11.90), I(6.10)          # 1.95:1 including the panels
GUT = I(0.20)
ROW = I(0.46)
TAU = "\u03c4"
HAT_Y = "\u0176"

# three panels: time-series space, pixel space, latent space
PW = [I(2.90), I(2.90), W - I(2.90) * 2 - GUT * 2]
PX = [L, L + PW[0] + GUT, L + PW[0] + PW[1] + 2 * GUT]


def _panel(s, i, title):
    fr = N.frame(s, PX[i], T, PW[i], H, lw=N.LW_MAIN)
    N.note(s, PX[i] + I(0.10), T - I(0.24), PW[i] - I(0.20), I(0.22), title,
           size=N.PT_NOTE)
    return fr


def _time_series(s, a):
    _panel(s, 0, "Time-series space")
    x, w = PX[0] + I(0.14), PW[0] - I(0.28)
    y = T + I(0.14)

    inp = N.pic(s, a["series_in"], x, y, w, I(0.74))
    N.note(s, x, y + I(0.76), w, I(0.20), "Observed window  X", size=N.PT_NOTE,
           align=PP_ALIGN.CENTER)

    y += I(1.02)
    ve = N.node(s, x, y, w, ROW, "Vision Encoder", role="operator", size=N.PT_NOTE)
    N.connect(s, inp, "b", ve, "t")
    y += I(0.62)
    fe = N.node(s, x, y, w, ROW, "FFT Encoder  \u2192  FC", role="module", size=N.PT_NOTE)
    N.connect(s, ve, "b", fe, "t")
    y += I(0.62)
    te = N.node(s, x, y, w, ROW, "BERT Tokenizer  \u2192  TC", role="frozen",
                size=N.PT_NOTE)
    N.connect(s, fe, "b", te, "t")

    y += I(0.78)
    tp = N.node(s, x, y, w, ROW, "Temporal Projection", role="module", size=N.PT_NOTE)
    y += I(0.62)
    hw = (w - I(0.12)) / 2
    dn = N.node(s, x, y, hw, I(0.38), "Denorm.  " + HAT_Y, role="operator", size=N.PT_NOTE)
    qh = N.node(s, x + hw + I(0.12), y, hw, I(0.38), "Quantile  Y" + TAU, role="new",
                size=N.PT_NOTE)
    N.bus(s, tp, "b", dn, "t")
    N.bus(s, tp, "b", qh, "t")

    out = N.pic(s, a["series_out"], x, y + I(0.54), w, I(0.62))
    N.connect(s, dn, "b", out, "t")
    N.note(s, x, y + I(1.18), w, I(0.20), "Forecast with intervals", size=N.PT_NOTE,
           align=PP_ALIGN.CENTER)
    return ve, tp


def _pixel_space(s, a, ve):
    _panel(s, 1, "Pixel space")
    x, w = PX[1] + I(0.14), PW[1] - I(0.28)
    y = T + I(0.14)

    grp = N.frame(s, x, y, w, I(0.94), lw=N.LW_MAIN)
    vy = y + I(0.08)
    for k, nm in (("lat_seg", "SEG"), ("lat_gaf", "GAF"), ("lat_rp", "RP")):
        N.note(s, x + I(0.06), vy, I(0.48), I(0.24), nm, size=N.PT_NOTE)
        N.pic(s, a[k], x + I(0.56), vy, w - I(0.66), I(0.24))
        vy += I(0.28)
    N.bus(s, ve, "r", grp, "l")

    y += I(1.10)
    enc = N.node(s, x, y, w, ROW, "SD-VAE Encoder", role="frozen", size=N.PT_NOTE)
    N.connect(s, grp, "b", enc, "t")

    # Kept clear of the Temporal Projection baseline in the neighbouring panel rather than
    # landing 0.02 in from it.
    y += I(1.90)
    dec = N.node(s, x, y, w, ROW, "SD-VAE Decoder", role="frozen", size=N.PT_NOTE)

    y += I(0.62)
    rg = N.frame(s, x, y, w, I(0.78), lw=N.LW_MAIN)
    for i, k in enumerate(("recon_a", "recon_b", "recon_c")):
        N.pic(s, a[k], x + I(0.14) + i * I(0.84), y + I(0.08), I(0.66), I(0.62))
    N.connect(s, dec, "b", rg, "t")
    N.note(s, x, y + I(0.80), w, I(0.20), "Decoded views", size=N.PT_NOTE,
           align=PP_ALIGN.CENTER)

    y += I(1.04)
    fl = N.node(s, x, y, w, I(0.38), "Resize / Flatten", role="operator", size=N.PT_NOTE)
    N.connect(s, rg, "b", fl, "t")
    return enc, dec, fl


def _latent_space(s, a, enc, dec):
    _panel(s, 2, "Latent space  \u2014  one state, one trajectory")
    x, w = PX[2] + I(0.14), PW[2] - I(0.28)
    y = T + I(0.14)

    # one box holding successive time steps of the same state
    lat = N.frame(s, x, y, w, I(1.50), lw=N.LW_MAIN)
    N.note(s, x + I(0.08), y + I(0.08), w - I(0.16), I(0.24),
           "Single latent state  z ,  successive diffusion steps", size=N.PT_NOTE)
    N.bus(s, enc, "r", lat, "l")

    # Six steps spread across the full panel width: every box is the same state at a later
    # step, which is what removes the "two latent states" reading.
    sy = y + I(0.60)
    names = ("z\u2080", "z\u2081", "z\u2082", "z\u209c\u208b\u2081", "z\u209c",
             "z\u209c\u208a\u2081")
    bw = I(1.02)
    step = (w - I(0.40) - bw) / (len(names) - 1)
    states = []
    for i, nm in enumerate(names):
        states.append(N.node(s, x + I(0.20) + int(i * step), sy, bw, I(0.56), nm,
                             role="state", size=N.PT_NOTE, rounded=False,
                             name="gen_box_state_%d" % i))
    for i in range(len(states) - 1):
        N.connect(s, states[i], "r", states[i + 1], "l")
    # Bottom set to 2.48 in, the Vision Encoder row bottom in the first panel, so the two
    # baselines coincide exactly across panels instead of missing by 0.02 in.
    N.note(s, x + I(0.20), sy + I(0.62), w - I(0.40), I(0.26),
           "forward noising  q(z\u209c | z\u209c\u208b\u2081)      \u2190      "
           "reverse denoising  p\u03b8(z\u209c\u208b\u2081 | z\u209c, c)",
           size=N.PT_NOTE, align=PP_ALIGN.CENTER)

    # denoiser and the two named cross-attention blocks, spanning the panel
    dy = y + I(1.72)
    half = (w - I(0.40) - I(0.20)) / 2
    unet = N.node(s, x + I(0.20), dy, w - I(0.40), I(0.56),
                  "MMCG-UNet Denoiser  \u2014  predicts the noise at every reverse step",
                  role="module", size=N.PT_NOTE)
    N.connect(s, unet, "t", lat, "b", color=N.ACCENT)
    ca1 = N.node(s, x + I(0.20), dy + I(0.76), half, I(0.48), "Cross-attn (FC)",
                 role="module", size=N.PT_NOTE)
    ca2 = N.node(s, x + I(0.20) + half + I(0.20), dy + I(0.76), half, I(0.48),
                 "Cross-attn (TC)", role="module", size=N.PT_NOTE)
    N.connect(s, ca1, "t", unet, "b", color=N.ACCENT)
    N.connect(s, ca2, "t", unet, "b", color=N.ACCENT)
    N.bus(s, unet, "r", dec, "r", color=N.ACCENT)

    # Conditioning sources fill the rest of the panel, right down to its bottom edge, so no
    # large empty block is left below them.
    cy = dy + I(1.44)
    bottom = T + H - I(0.16)
    fw_ = (w - I(0.40) - I(0.20)) / 2
    bx = x + I(0.20) + fw_ + I(0.20)
    body_h = bottom - (cy + I(0.62) + I(0.28))

    fft = N.node(s, x + I(0.20), cy, fw_, I(0.50), "FFT Encoder", role="module",
                 size=N.PT_NOTE)
    plot = N.pic(s, a["freq_plot"], x + I(0.20), cy + I(0.62), fw_, body_h)
    N.connect(s, fft, "b", plot, "t")
    N.note(s, x + I(0.20), cy + I(0.62) + body_h + I(0.04), fw_, I(0.22),
           "Frequency embedding  (FC)", size=N.PT_NOTE, align=PP_ALIGN.CENTER,
           color=N.ACCENT)
    N.connect(s, fft, "t", ca1, "b", color=N.ACCENT)

    bert = N.node(s, bx, cy, fw_, I(0.50), "BERT Tokenizer", role="frozen", size=N.PT_NOTE)
    txt = N.frame(s, bx, cy + I(0.62), fw_, body_h, lw=N.LW_MAIN)
    N.note(s, bx + I(0.10), cy + I(0.70), fw_ - I(0.20), body_h - I(0.16),
           "\u201cmean 0.42, std 0.18,\ntrend +0.03, period 24,\npeak at hour 12,\n"
           "range 0.05 to 0.93\u201d",
           size=N.PT_NOTE, align=PP_ALIGN.CENTER, italic=True)
    N.connect(s, bert, "b", txt, "t")
    N.note(s, bx, cy + I(0.62) + body_h + I(0.04), fw_, I(0.22),
           "Numerical-summary text  (TC)", size=N.PT_NOTE, align=PP_ALIGN.CENTER,
           color=N.ACCENT)
    N.bus(s, bert, "t", ca2, "b", color=N.ACCENT)
    return None


def variant_latent(prs, arg):
    _lat_index, a = arg
    s = blank_slide(prs)
    ve, tp = _time_series(s, a)
    enc, dec, fl = _pixel_space(s, a, ve)
    _latent_space(s, a, enc, dec)
    N.bus(s, fl, "l", tp, "l")

    # role key on the title baseline, right-aligned, so it costs no extra area
    kx = L + W - I(3.42)
    for i, (txt, role) in enumerate((("Frozen", "frozen"), ("Trainable", "module"),
                                     ("New", "new"))):
        N.node(s, kx + i * I(1.16), T - I(0.26), I(1.04), I(0.24), txt, role=role,
               size=N.PT_NOTE, rounded=False, name="gen_box_key_%s" % role)
    return s
