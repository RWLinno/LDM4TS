#!/usr/bin/env python3
"""Regenerate LDM4TS_figures.pptx from the author's source deck.

Deck layout:

  slide 1  the author's original framework figure, untouched, for comparison
  slide 2  Variant F - minimal diff, additions drawn in the author's own style
  slide 3  Variant G - dense two-column figure on a strict grid (~1.8:1)
  slide 4  Variant H - compact three-band figure (~1.45:1)
  slide 5  revised latent-space detail figure (R5.4)

Every slide is rebuilt from LDM4TS.pptx on each run, then scored by check_figures.py, which
enforces aspect ratio, density, arrow discipline and style consistency.
"""
import sys

from pptx import Presentation

from figlib import DST, FRAMEWORK, LATENT, SRC, export_assets, keep_only
from variant_f import variant_f
from variant_g import variant_g
from variant_h import variant_h
from variant_latent import variant_latent


def main():
    prs = Presentation(SRC)
    assets = export_assets(prs)
    keep_only(prs, [FRAMEWORK, LATENT])
    order = sorted([FRAMEWORK, LATENT])
    fw, lat = order.index(FRAMEWORK), order.index(LATENT)

    variant_f(prs, (fw, assets))
    variant_g(prs, assets)
    variant_h(prs, assets)
    variant_latent(prs, (lat, assets))

    # Slide 0 is the latent-space source, needed only while building; slide 1 is the author's
    # original framework figure and must stay first for side-by-side comparison.
    keep_only(prs, list(range(1, len(prs.slides))))
    prs.save(DST)
    print(f"saved {DST}  slides={len(prs.slides)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
