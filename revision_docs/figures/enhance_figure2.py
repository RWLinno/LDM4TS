#!/usr/bin/env python3
"""Second pass on the trimmed deck: add the elements reviewers asked for that do not exist
in the original drawing.

R5.4 wants Figure 2 to be unambiguous; R7.2 wants the data path to show observed-window-only;
D5.1 added a quantile head that must appear. We add, on the framework slide:
  - an explicit legend box: Frozen (VAE, BERT) vs Trainable (denoiser, temporal, gate, quantile head)
  - a "Quantile head -> prediction intervals" box next to the output
  - a short note that the visual branch consumes X only (no future values)

Everything is added as new shapes so the original artwork is untouched.
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "LDM4TS_figures.pptx")

FRAMEWORK_SLIDE = 1  # slide index in the trimmed deck (framework / Figure 2 source)

INK = RGBColor(0x22, 0x22, 0x22)
FROZEN = RGBColor(0x9E, 0xC5, 0xE8)     # light blue
TRAIN = RGBColor(0xF6, 0xC9, 0x8A)      # light orange
ACCENT = RGBColor(0x7C, 0xB3, 0x42)     # green for the new head


def add_box(slide, x, y, w, h, text, fill, size=9, bold=False):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = INK
    sh.line.width = Pt(0.75)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(36000)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = INK
    return sh


def add_note(slide, x, y, w, h, text, size=8, italic=True):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.italic = italic
    r.font.color.rgb = INK
    return tb


def main():
    prs = Presentation(SRC)
    slide = prs.slides[FRAMEWORK_SLIDE]
    W, H = prs.slide_width, prs.slide_height

    # --- legend (bottom-left): frozen vs trainable, answers R1.7 / R7.6 -------------------
    lx, ly = Inches(0.35), H - Inches(1.15)
    add_note(slide, lx, ly - Inches(0.24), Inches(3.2), Inches(0.22),
             "Legend", size=9, italic=False)
    add_box(slide, lx, ly, Inches(1.55), Inches(0.30),
            "Frozen: SD-VAE, BERT", FROZEN, size=8)
    add_box(slide, lx + Inches(1.62), ly, Inches(1.95), Inches(0.30),
            "Trainable: denoiser, temporal, gate, quantile head", TRAIN, size=8)

    # --- new quantile head (bottom-right), answers D5.1 / R3.2 / R7.11 --------------------
    qx, qy = W - Inches(3.55), H - Inches(1.15)
    add_box(slide, qx, qy, Inches(3.2), Inches(0.30),
            "Quantile head (pinball loss) -> calibrated prediction intervals",
            ACCENT, size=8, bold=True)

    # --- observed-window-only note (top-right), answers R7.2 -----------------------------
    add_note(slide, W - Inches(4.1), Inches(0.12), Inches(3.9), Inches(0.42),
             "All views are built from the observed window X only; the forecast Y comes from a "
             "separate projection (no masked future, no leakage).", size=8)

    prs.save(SRC)
    print("enhanced framework slide with legend, quantile head and observed-window note")


if __name__ == "__main__":
    main()
