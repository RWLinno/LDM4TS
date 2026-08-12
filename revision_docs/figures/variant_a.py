#!/usr/bin/env python3
"""Variant A - faithful trace of the author's artwork plus numbered margin annotations.

Nothing in the original drawing is moved: the artwork occupies x in [0.1, 6.6] in, so the
right-hand strip and the band below y = 7.0 in are used for the annotations, the new
quantile head and the role legend.
"""
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches

from figcommon import (CIRC, CLAIM, LEGEND, TAU, TITLE, badge, normalise_fonts,
                       notes_column, reword, role_box)
from figlib import NEW_E, SANS, arrow, box, duplicate_slide, label, swatch_legend, variant_tag

I = Inches

NOTES = [
    (CIRC[0], "Observed window X is the only input to the image branch: instance "
              "normalisation, then the three view transforms. Future values are never drawn."),
    (CIRC[1], "Multi-view generation (SEG / GAF / RP) is deterministic; each view is "
              "encoded by the frozen Stable-Diffusion VAE."),
    (CIRC[2], "Conditioning is built once: frequency embedding (FC) from the FFT encoder and "
              "numerical-summary text (TC) from the frozen BERT tokenizer."),
    (CIRC[3], "A single latent state z is denoised by the trainable MMCG-UNet. FC and TC "
              "enter through cross-attention inside the denoiser, not as a second latent."),
    (CIRC[4], "Decoded views are flattened and mapped back to the time domain by the "
              "trainable temporal projection, then de-normalised into the point forecast."),
    (CIRC[5], "New in this revision: a quantile head trained with the pinball loss shares the "
              "projected features and emits calibrated intervals Y" + TAU + "."),
]

# badge anchors, chosen from the source-slide geometry so they sit in empty margin space
ANCHORS = [(0.14, 6.40), (0.44, 3.05), (5.98, 3.98), (2.88, 3.24), (6.26, 2.44), (6.30, 1.66)]


def variant_a(prs, fw_index):
    s = duplicate_slide(prs, fw_index)
    reword(s)
    normalise_fonts(s)
    variant_tag(s, "Variant A  \u2014  annotated trace (closest to the original)")

    label(s, I(0.22), I(0.46), I(12.90), I(0.24), TITLE, size=12, font=SANS, bold=True)
    label(s, I(0.22), I(0.76), I(6.30), I(0.46), CLAIM, size=9.5, italic=True)

    # The new quantile head is hung off the "Output" row of the traced artwork (that text box
    # ends at x = 5.88 in), so the arrow spans the free strip between them without a gap.
    arrow(s, I(5.88), I(1.90), I(6.84), I(1.90), color=NEW_E, lw=1.5)
    role_box(s, I(6.86), I(1.68), I(2.30), I(0.42), "Quantile head (pinball loss)", "new",
             size=10)
    arrow(s, I(9.18), I(1.89), I(9.56), I(1.89), color=NEW_E, lw=1.5)
    label(s, I(9.58), I(1.66), I(3.40), I(0.46),
          "calibrated prediction intervals  Y" + TAU, size=10.5, bold=True,
          anchor=MSO_ANCHOR.MIDDLE)

    for n, (bx, by) in zip(CIRC, ANCHORS):
        badge(s, I(bx), I(by), n)

    notes_column(s, I(6.86), I(2.46), I(6.16), NOTES,
                 head="Reviewer-mandated clarifications")
    swatch_legend(s, I(0.30), I(7.04), LEGEND, size=8.5)
    return s
