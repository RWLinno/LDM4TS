#!/usr/bin/env python3
"""Trace and improve the original Figure-2 slide inside PowerPoint.

Approach (per author instruction): do NOT redraw as a flat vector diagram. Instead copy the
author's original framework slide - keeping its real image assets (SEG/GAF/RP thumbnails,
heatmaps) and visual language - and then apply only the reviewer-mandated corrections:

  R7.2  observed-window-only data path; no "masked future" implication
  R5.4  a single latent state; explicit FC / TC injection labels
  R1.7  frozen vs trainable made visible as a legend
  D5.1  the new quantile head that produces calibrated intervals

The original slide is duplicated first, so the author's version stays intact for comparison.
Output: LDM4TS_figures.pptx  (slide 0 = original, slide 1 = revised trace)
"""
import copy
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "LDM4TS.pptx")
DST = os.path.join(HERE, "LDM4TS_figures.pptx")

FRAMEWORK = 27          # framework slide in the source deck
LATENT = 17             # latent-space detail slide (R5.4 also targets this)
KEEP = [FRAMEWORK, LATENT, 28, 29]

SERIF = "Times New Roman"
SANS = "Arial"
INK = RGBColor(0x1A, 0x1A, 0x1A)
FROZEN_F, FROZEN_E = RGBColor(0xDF, 0xE5, 0xEC), RGBColor(0x66, 0x78, 0x8C)
TRAIN_F, TRAIN_E = RGBColor(0xFC, 0xEE, 0xDB), RGBColor(0xBF, 0x81, 0x35)
NEW_F, NEW_E = RGBColor(0xE6, 0xF4, 0xE7), RGBColor(0x2E, 0x7D, 0x32)


def keep_only(prs, keep):
    lst = prs.slides._sldIdLst
    for i, sld in enumerate(list(lst)):
        if i not in set(keep):
            prs.part.drop_rel(sld.rId)
            lst.remove(sld)


def duplicate_slide(prs, index):
    """Deep-copy a slide (shapes + relationships) and append it."""
    src = prs.slides[index]
    dst = prs.slides.add_slide(src.slide_layout)
    for shp in list(dst.shapes):          # clear layout placeholders
        shp._element.getparent().remove(shp._element)
    for shp in src.shapes:
        dst.shapes._spTree.append(copy.deepcopy(shp._element))
    # re-create image/media relationships so pictures still resolve
    for rel in src.part.rels.values():
        if "image" in rel.reltype or "media" in rel.reltype:
            dst.part.rels.get_or_add(rel.reltype, rel._target)
    return dst


def walk(shapes):
    for sh in shapes:
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            try:
                yield from walk(sh.shapes)
                continue
            except Exception:
                pass
        yield sh


def retext(sh, new):
    tf = sh.text_frame
    p = tf.paragraphs[0]
    if p.runs:
        p.runs[0].text = new
        for r in p.runs[1:]:
            r.text = ""
        for extra in tf.paragraphs[1:]:
            for r in extra.runs:
                r.text = ""
    else:
        tf.text = new
    for para in tf.paragraphs:
        for r in para.runs:
            r.font.name = SERIF


def tag(slide, x, y, w, h, text, fill, edge, size=8, bold=False, font=SANS):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = edge; sh.line.width = Pt(0.75)
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Emu(18000)
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.bold = bold
    r.font.name = font; r.font.color.rgb = INK
    return sh


def note(slide, x, y, w, h, text, size=8, italic=True, font=SERIF):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.italic = italic
    r.font.name = font; r.font.color.rgb = INK
    return tb


# wording corrections applied to the traced copy
REPLACE = {
    "Fine-tune": "Trainable",
    "Time Series Data": "Time Series Data (observed window $X$)".replace("$X$", "X"),
    "Descriptive text embedding": "Numerical-summary text (TC)",
    "Frequency domain embedding": "Frequency embedding (FC)",
    "x(T-1)": "z_T  (single latent state)",
    "?": "",
}


def main():
    prs = Presentation(SRC)
    keep_only(prs, KEEP)
    # after trimming: 0=latent(17), 1=framework(27) order follows original indices
    order = sorted(KEEP)
    fw_idx = order.index(FRAMEWORK)

    revised = duplicate_slide(prs, fw_idx)

    # 1) wording fixes on the traced copy
    for sh in walk(revised.shapes):
        if sh.has_text_frame and sh.text_frame.text.strip() in REPLACE:
            retext(sh, REPLACE[sh.text_frame.text.strip()])

    W, H = prs.slide_width, prs.slide_height

    # The original artwork occupies roughly x in [0.1, 6.4]in and y in [1.6, 6.9]in on a
    # 13.33x7.5in slide, so the right half and the strip below y=7.0in are free. We place the
    # additions there, on one baseline, with equal gutters.
    ly = H - Inches(0.46)          # single legend baseline
    gut = Inches(0.10)
    x = Inches(0.30)
    for txt, f, e, w in (
        ("Frozen: SD-VAE, BERT", FROZEN_F, FROZEN_E, Inches(1.72)),
        ("Trainable: denoiser, projections, gate", TRAIN_F, TRAIN_E, Inches(2.62)),
        ("New in this revision", NEW_F, NEW_E, Inches(1.60)),
    ):
        tag(revised, x, ly, w, Inches(0.26), txt, f, e, size=7.5)
        x += w + gut

    # quantile head, aligned with the output column on the right of the artwork
    tag(revised, Inches(6.70), Inches(2.05), Inches(2.55), Inches(0.44),
        "Quantile head (pinball loss)\ncalibrated intervals  Y\u03c4",
        NEW_F, NEW_E, size=8, bold=True)

    # observed-window-only statement (R7.2), top-right free space
    note(revised, Inches(6.70), Inches(0.90), Inches(6.20), Inches(0.72),
         "All visual views are built from the observed window X only; the forecast is produced "
         "by a separate projection. There is no masked future region, and we verify empirically "
         "that the output is invariant to the decoder placeholder (leakage-free).", size=8.5)

    # short caption-style title so the exported figure is self-explanatory
    note(revised, Inches(6.70), Inches(0.40), Inches(6.20), Inches(0.34),
         "Revised framework: observed-window views, single latent state, explicit FC/TC "
         "conditioning, gated fusion, quantile head.", size=9, italic=False, font=SANS)

    prs.save(DST)
    print(f"saved {DST}: {len(prs.slides)} slides "
          f"(traced+revised framework is slide {len(prs.slides)-1})")


if __name__ == "__main__":
    main()
