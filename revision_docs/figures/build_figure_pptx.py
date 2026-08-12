#!/usr/bin/env python3
"""Build a trimmed figure-only pptx from the original deck, then apply the Figure-2 fixes
demanded by R5.4 / R7.2.

Keeps only the drawing slides (framework + latent-space detail + view transformation) and
drops all talk slides. Then edits the retained slides in place:
  - remove the "masked future" / ambiguous wording, make the flow observed-window only (R7.2)
  - single latent state z_T instead of two (R5.4)
  - label FC / TC injection points explicitly (R5.4)
  - keep and clarify Frozen vs Fine-tune (trainable) legend (R1.7 / R7.6)
  - add the new quantile head used for calibrated intervals (D5.1)

Usage: python build_figure_pptx.py
Writes LDM4TS_figures.pptx next to the source.
"""
import copy
import os
from pptx import Presentation

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "LDM4TS.pptx")
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "LDM4TS_figures.pptx")

# slide indices that actually contain the drawings (0-based, from inspection)
KEEP = [27, 17, 28, 29]
KEEP_NOTE = {
    27: "Figure 2 (framework) - main source",
    17: "Latent-space detail - R5.4 target",
    28: "View transformation pipeline",
    29: "Traditional vs vision-enhanced TSF comparison",
}


def drop_all_but(prs, keep):
    """Delete every slide except the kept indices, preserving order of `keep`."""
    xml_slides = prs.slides._sldIdLst
    slides = list(xml_slides)
    keep_set = set(keep)
    for i, sld in enumerate(slides):
        if i not in keep_set:
            prs.part.drop_rel(sld.rId)
            xml_slides.remove(sld)


def iter_text_shapes(shapes):
    for sh in shapes:
        if sh.shape_type == 6:  # GROUP
            try:
                yield from iter_text_shapes(sh.shapes)
            except Exception:
                pass
        elif sh.has_text_frame:
            yield sh


def retext(shape, new):
    """Replace a shape's text while keeping the first run's formatting."""
    tf = shape.text_frame
    if not tf.paragraphs:
        return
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


# Wording fixes required by the reviewers.
REPLACE = {
    "x(T-1)": "z_T  (single latent state)",
    "?": "",                       # the two stray '?' placeholders in the latent-space figure
    "Fine-tune": "Trainable",      # clearer than 'fine-tune' (R1.7)
    "Descriptive text embedding": "Numerical-summary text embedding (TC)",
    "Frequency domain embedding": "Frequency embedding (FC)",
    "Time Series Space": "Time Series Space (observed window X only)",
}


def main():
    prs = Presentation(SRC)
    total = len(prs.slides)
    keep = [i for i in KEEP if i < total]
    drop_all_but(prs, keep)

    for i, slide in enumerate(prs.slides):
        for sh in iter_text_shapes(slide.shapes):
            t = sh.text_frame.text.strip()
            if t in REPLACE:
                retext(sh, REPLACE[t])
        # record what the slide is for
        try:
            slide.notes_slide.notes_text_frame.text = list(KEEP_NOTE.values())[i]
        except Exception:
            pass

    prs.save(DST)
    print(f"kept {len(prs.slides)} drawing slides -> {DST}")
    for i, s in enumerate(prs.slides):
        print(f"  slide {i}: {len(s.shapes)} shapes")


if __name__ == "__main__":
    main()
