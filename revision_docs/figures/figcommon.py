#!/usr/bin/env python3
"""Reviewer-driven wording, shared annotation primitives and the role legend.

Everything the variants have in common lives here so that a change of wording or of the
frozen/trainable colour code propagates to every variant in one place.
"""
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

from figlib import (ACC, FROZEN_E, FROZEN_F, GREY, INK, NEW_E, NEW_F, OP_E, OP_F,
                    PANEL_E, SANS, SERIF, TRAIN_E, TRAIN_F, WHITE, box, label, walk)

I = Inches
DASH = MSO_LINE_DASH_STYLE.DASH
CIRC = "\u2460\u2461\u2462\u2463\u2464\u2465"
TAU = "\u03c4"
HAT_Y = "\u0176"

ROLES = {"frozen": (FROZEN_F, FROZEN_E), "train": (TRAIN_F, TRAIN_E),
         "new": (NEW_F, NEW_E), "op": (OP_F, OP_E),
         "state": (WHITE, INK)}

LEGEND = [
    ("Frozen  (SD-VAE, BERT)", FROZEN_F, FROZEN_E, None),
    ("Trainable  (MMCG-UNet denoiser, temporal projection, gate)", TRAIN_F, TRAIN_E, None),
    ("New in this revision  (quantile head)", NEW_F, NEW_E, None),
]

LEGEND_SHORT = [
    ("Frozen", FROZEN_F, FROZEN_E, None),
    ("Trainable", TRAIN_F, TRAIN_E, None),
    ("New", NEW_F, NEW_E, None),
]

TITLE = ("LDM4TS: observed-window multi-view generation, a single conditioned latent state, "
         "and a calibrated quantile head")

CLAIM = ("All visual views are generated from the observed window X only; the forecast comes "
         "from a separate temporal projection, so the model contains no masked future region.")

# wording corrections mandated by the reviewers, applied to traced copies
REWORD = {
    "Fine-tune": "Trainable",
    "Time Series Data": "Time series input  X  (observed window)",
    "Descriptive text embedding": "Numerical-summary text (TC)",
    "Frequency domain embedding": "Frequency embedding (FC)",
    "x(T-1)": "single latent state  z",
    "Bert tokenizer": "BERT tokenizer",
    "Latent Diffusion": "Latent Diffusion",
    "Masked Images": "Decoded views",
    "?": "",
}


def normalise_fonts(slide, serif=SERIF):
    """The author's deck uses the invalid face name 'Times New Roman Regular', which makes
    renderers fall back to a default font. Map every run onto the two allowed families."""
    fixed = 0
    for sh in walk(slide.shapes):
        if not sh.has_text_frame:
            continue
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                nm = r.font.name
                if nm in (serif, SANS):
                    continue
                r.font.name = SANS if nm and "arial" in nm.lower() else serif
                fixed += 1
    return fixed


def reword(slide, mapping=REWORD):
    """Apply the wording fixes in place, keeping the original type size and colour."""
    for sh in walk(slide.shapes):
        if not sh.has_text_frame:
            continue
        key = sh.text_frame.text.strip()
        if key not in mapping:
            continue
        new = mapping[key]
        tf = sh.text_frame
        first = None
        for p in tf.paragraphs:
            for r in p.runs:
                if first is None:
                    first, r.text = r, new
                else:
                    r.text = ""
        if first is None:
            tf.text = new
        for p in tf.paragraphs:
            for r in p.runs:
                r.font.name = SERIF


def badge(slide, x, y, n, d=I(0.20), fill=ACC, size=8.5):
    """Numbered marker pinned next to a module inside the artwork."""
    sh = box(slide, x, y, d, d, str(n), fill, fill, size=size, bold=True,
             font=SANS, shape=MSO_SHAPE.OVAL, color=WHITE, lw=0.5)
    sh.text_frame.margin_left = sh.text_frame.margin_right = 0
    sh.name = "badge_%s" % n
    return sh


def notes_column(slide, x, y, w, items, gap=I(0.10), size=10, num_w=I(0.24),
                 head=None, head_size=10.5, line=0.98, cpi=0.0605):
    """Numbered annotation list with a fixed number gutter and hanging indent."""
    cy = y
    if head:
        label(slide, x, cy, w, I(0.24), head, size=head_size, font=SANS, bold=True)
        cy += I(0.30)
    per_line = max(1, int((w - num_w) / I(cpi * size / 10.0)))
    for num, txt in items:
        rows = 1 + int(len(txt) / per_line)
        h = I(0.0175 * size) * rows + I(0.03)
        label(slide, x, cy - I(0.012), num_w, I(0.20), num, size=size, font=SANS,
              bold=True, color=ACC)
        label(slide, x + num_w, cy, w - num_w, h, txt, size=size, font=SERIF, spacing=line)
        cy += h + gap
    return cy


def stage_panel(s, x, y, w, h, title, sub=None, title_size=11.5, sub_size=9, sub_lines=2):
    p = box(s, x, y, w, h, "", None, PANEL_E, lw=1.25, dash=DASH, adj=0.025)
    p.name = "panel_" + title[:12]
    label(s, x + I(0.10), y - I(0.03) - I(0.0195 * title_size), w - I(0.20),
          I(0.0195 * title_size), title, size=title_size, font=SANS, bold=True)
    if sub:
        label(s, x + I(0.10), y + h + I(0.04), w - I(0.20),
              I(0.0175 * sub_size) * sub_lines, sub, size=sub_size, italic=True, color=GREY)
    return p


def role_box(s, x, y, w, h, text, role, size=10, sub=None, sub_size=8, lw=1.25):
    f, e = ROLES[role]
    sh = box(s, x, y, w, h, text, f, e, size=size, lw=lw,
             dash=DASH if role == "state" else None)
    sh.name = "role_%s_%s" % (role, text[:14])
    if sub:
        label(s, x, y + h + I(0.015), w, I(0.20), sub, size=sub_size, italic=True,
              align=PP_ALIGN.CENTER, color=GREY)
    return sh


def flow_chevron(s, x, y, w, h, text=None, color=ACC, size=9):
    """Big stage-to-stage arrow used in the gutters of the left-to-right variants."""
    sh = box(s, x, y, w, h, "", ROLES["op"][0], color, shape=MSO_SHAPE.CHEVRON, lw=1.0)
    sh.name = "chev"
    if text:
        label(s, x - I(0.10), y - I(0.26), w + I(0.20), I(0.22), text, size=size,
              font=SANS, align=PP_ALIGN.CENTER, color=color)
    return sh
