#!/usr/bin/env python3
"""Regenerate LDM4TS_figures.pptx from the author's source deck.

Deck layout produced by this script:

  slide 1  original framework figure, untouched, for side-by-side comparison
  slide 2  Variant A - annotated trace of the original artwork
  slide 3  Variant B - three-stage left-to-right re-arrangement, same bitmaps
  slide 4  Variant C - frozen / trainable emphasis with a compact legend
  slide 5  Variant D - two-column journal format (~7 in live width)
  slide 6  Variant E - single-column tall format (~3.5 in live width)
  slide 7  revised latent-space detail figure (R5.4)

The deck is rebuilt from LDM4TS.pptx on every run, so nothing is hand-edited.
"""
import os
import sys

from pptx import Presentation

from figlib import (DST, FRAMEWORK, LATENT, SRC, audit, duplicate_slide,
                    export_assets, keep_only)
from variant_a import variant_a
from variant_b import variant_b
from variant_c import variant_c
from variant_d import variant_d
from variant_e import variant_e
from variant_latent import variant_latent


def main():
    prs = Presentation(SRC)
    assets = export_assets(prs)
    keep_only(prs, [FRAMEWORK, LATENT])
    order = sorted([FRAMEWORK, LATENT])
    fw = order.index(FRAMEWORK)
    lat = order.index(LATENT)

    problems = {}
    for name, fn, arg in (
        ("A", variant_a, fw),
        ("B", variant_b, assets),
        ("C", variant_c, assets),
        ("D", variant_d, assets),
        ("E", variant_e, assets),
        ("latent", variant_latent, (lat, assets)),
    ):
        slide = fn(prs, arg)
        problems[name] = audit(slide, f"variant {name}")

    # Slide 0 is the latent-space source, kept only so its bitmaps and layout are available
    # while building; slide 1 is the author's original framework figure, which must stay as
    # the first slide for side-by-side comparison. Dropping slide 0 leaves the deck as
    # original, variants A-E, revised latent figure.
    keep_only(prs, list(range(1, len(prs.slides))))

    prs.save(DST)
    print(f"saved {DST}  slides={len(prs.slides)}")
    bad = {k: v for k, v in problems.items() if v}
    if bad:
        print("issues remaining:", {k: len(v) for k, v in bad.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
