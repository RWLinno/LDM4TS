#!/usr/bin/env python3
"""Quality gate driver: render every slide of a deck and score it.

Usage:
    python check_figures.py [deck.pptx] [--from N] [--dpi 150]

Exit status is non-zero when any scored slide fails, so this can be used as a build gate.
The metrics and thresholds live in figgate.py; see that module for what is measured and why.
"""
import argparse
import os
import sys
import tempfile

from pptx import Presentation

import figgate
from figlib import DST, walk


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("deck", nargs="?", default=DST)
    ap.add_argument("--from", dest="first", type=int, default=2,
                    help="first slide (1-based) to score; slide 1 is the author's original")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--names", default="", help="comma-separated labels for the slides")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    prs = Presentation(args.deck)
    n = len(prs.slides)
    labels = [s.strip() for s in args.names.split(",") if s.strip()]
    tmp = tempfile.mkdtemp()

    ok = True
    for idx in range(1, n + 1):
        if idx < args.first:
            continue
        png = figgate.render_slide(args.deck, idx, dpi=args.dpi, outdir=tmp)
        label = labels[idx - args.first] if len(labels) > idx - args.first \
            else f"slide {idx}"
        res = figgate.evaluate(prs.slides[idx - 1], png, walk, name=label)
        ok &= figgate.report(res, verbose=not args.quiet)
    print("GATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
