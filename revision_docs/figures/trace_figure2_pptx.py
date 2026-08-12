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

    # 2) legend (frozen vs trainable vs new) - bottom left, clear of the artwork
    ly = H - Inches(0.62)
    note(revised, Inches(0.30), ly - Inches(0.26), Inches(1.0), Inches(0.22),
         "Legend", size=9, italic=False, font=SANS)
    tag(revised, Inches(0.30), ly, Inches(1.62), Inches(0.28),
        "Frozen: SD-VAE, BERT", FROZEN_F, FROZEN_E)
    tag(revised, Inches(2.00), ly, Inches(2.30), Inches(0.28),
        "Trainable: denoiser, proj., gate", TRAIN_F, TRAIN_E)
    tag(revised, Inches(4.38), ly, Inches(1.80), Inches(0.28),
        "New in this revision", NEW_F, NEW_E)

    # 3) the new quantile head next to the output, drawn in the "new" colour
    tag(revised, W - Inches(3.95), ly, Inches(3.65), Inches(0.28),
        "Quantile head (pinball loss) -> calibrated intervals  Y_tau",
        NEW_F, NEW_E, size=8, bold=True)

    # 4) observed-window-only statement (R7.2), top-right where the deck has free space
    note(revised, W - Inches(4.35), Inches(0.10), Inches(4.10), Inches(0.50),
         "All views are built from the observed window X only; the forecast comes from a "
         "separate projection - no masked future region, verified leakage-free.", size=8)

    prs.save(DST)
    print(f"saved {DST}: {len(prs.slides)} slides "
          f"(traced+revised framework is slide {len(prs.slides)-1})")


if __name__ == "__main__":
    main()
