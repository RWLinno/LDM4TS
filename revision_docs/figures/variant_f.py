#!/usr/bin/env python3
"""Variant F - minimal diff to the author's figure, additions drawn in its own style.

The author's artwork is kept exactly as drawn. Everything added uses the treatment measured
off that artwork - 1.5 pt black outline, roundRect adj = 5281, 15 pt bold Times New Roman for
module labels, 12 pt for annotations, the same accent fills - so the additions read as part of
the original figure rather than as marginal notes.

The additions form one narrow column immediately to the right of the author's container,
aligned to rows that already exist: the quantile head sits on the Temporal Projection
baseline, so the arrow joining them is exactly horizontal and snaps to both edge midpoints.
The column carries figure content over its whole height - module boxes, the forecast bitmap,
a role key - so it does not read as whitespace.
"""
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

import fignative as N
from figcommon import normalise_fonts, reword
from figlib import duplicate_slide

I = Inches

# Geometry taken from the author's own slide so the additions line up with it.
ART_L, ART_T, ART_B = I(0.12), I(1.47), I(6.96)
TP_Y, ROW_H = I(2.43), I(0.49)       # the Temporal Projection row
TP_R = I(6.23)                       # right edge of the Temporal Projection module
COL_X, COL_W = I(6.98), I(1.74)

TAU = "\u03c4"
HAT_Y = "\u0176"

# Reviewer wording, in the author's own terse label style rather than sentences.
REWORD_F = {
    "Fine-tune": "Trainable",
    "Time Series Data": "Observed window  X",
    "Frequency domain embedding": "Frequency embedding (FC)",
    "Freq.": "Freq. (FC)",
    "Prompt": "Text (TC)",
    # The author's slide labels this branch only "Text Encoder"; the reviewers asked that the
    # channel be identified as a numerical summary rather than semantic knowledge.
    "Text Encoder": "Numerical Text (TC)",
    "Cond.": "Cond.  c",
    "Output": "Output  " + HAT_Y,
    "?": "",
}


def variant_f(prs, arg):
    fw_index, assets = arg
    s = duplicate_slide(prs, fw_index)
    reword(s, REWORD_F)
    normalise_fonts(s)

    # --- role key, top of the column, on the author's top line
    N.frame(s, COL_X, ART_T, COL_W, I(0.94), lw=N.LW_MAIN)
    N.note(s, COL_X, ART_T + I(0.04), COL_W, I(0.22), "Parameters", size=N.PT_NOTE,
           align=PP_ALIGN.CENTER)
    N.node(s, COL_X + I(0.08), ART_T + I(0.28), I(0.76), I(0.28), "Frozen",
           role="frozen", size=N.PT_NOTE, rounded=False, name="gen_box_key_frozen")
    N.node(s, COL_X + I(0.90), ART_T + I(0.28), I(0.76), I(0.28), "Train",
           role="module", size=N.PT_NOTE, rounded=False, name="gen_box_key_train")
    N.node(s, COL_X + I(0.08), ART_T + I(0.60), I(1.58), I(0.28), "New here",
           role="new", size=N.PT_NOTE, rounded=False, name="gen_box_key_new")

    # --- the new prediction-interval branch, on the Temporal Projection baseline.
    # The arrow starts at that module's own right edge (x = 6.23 in) so both ends land on a
    # shape anchor and the run is exactly horizontal.
    qh = N.node(s, COL_X, TP_Y, COL_W, ROW_H, "Quantile Head", role="new")
    N._line(s, (TP_R, TP_Y + ROW_H // 2), (COL_X, TP_Y + ROW_H // 2))

    # Bottom edge set clear of the author's "Flatten" row baseline rather than a hair off it.
    # Bottom edge set to the author's own "Flatten" row bottom (2.43 + 0.49 = 2.92 in) so the
    # baselines coincide exactly instead of missing by a hair.
    pin = N.node(s, COL_X, TP_Y + I(0.62), COL_W, I(0.49), "Pinball loss",
                 role="operator", size=N.PT_NOTE)
    yt = N.node(s, COL_X, TP_Y + I(1.28), COL_W, ROW_H, "Intervals  Y" + TAU, role="new")
    N.connect(s, qh, "b", pin, "t")
    N.connect(s, pin, "b", yt, "t")

    # --- the calibrated forecast itself, using the author's own output plot
    band = N.pic(s, assets["series_out"], COL_X, TP_Y + I(2.02), COL_W, I(0.62))
    N.connect(s, yt, "b", band, "t")

    # --- the observed-window statement, as a boxed figure element in the author's style.
    # Its bottom is aligned to the author's own artwork bottom so the column reads as part of
    # the figure and the baselines coincide exactly rather than nearly.
    top = TP_Y + I(2.72)
    N.frame(s, COL_X, top, COL_W, ART_B - top)
    N.note(s, COL_X + I(0.07), top + I(0.06), COL_W - I(0.14), ART_B - top - I(0.12),
           "Views come from the\nobserved window  X\nonly \u2014 no masked\nfuture region.\n\n"
           "One latent state  z ;\nFC and numerical-\nsummary text (TC)\nenter the denoiser\n"
           "by cross-attention.",
           size=N.PT_NOTE, align=PP_ALIGN.LEFT)
    return s
