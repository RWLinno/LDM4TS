# Figure 2 design variants — round 2 (F / G / H)

Variants A–E were rejected: too little information per unit area, large empty regions,
chaotic unaligned arrows, aspect ratios outside 1:1 … 2:1, and additions that looked bolted on
rather than native to the author's artwork. This round replaces them with three variants, each
passing a real quality gate.

- Deck: `docs/LDM4TS_figures.pptx` — slide 1 the author's original (untouched, verified
  byte-identical to source slide 27), then F, G, H, then the revised latent-space figure
- Previews: `docs/figure_preview/{original,variantF,variantG,variantH,latent_revised}.png`,
  copies in `previews/`

## Measured metrics

Gate thresholds: aspect ∈ [1.0, 2.0]; largest blank rectangle ≤ 8% of the ink bbox; ink
coverage ≥ 26%; arrow snap error ≈ 0; angles orthogonal only; no gratuitous crossings.

| Variant | Aspect | Largest blank | Ink coverage | Arrows | Snap error | Angles | Crossings | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Author's original | 1.088 | 2.7% | 37.1% | — | — | — | — | reference |
| **F** minimal diff | **1.462** | **2.8%** | **38.6%** | 4 | 0.006 in | {0°, 90°} | 0 | **PASS** |
| **G** two-column | **1.940** | **5.7%** | **40.8%** | 29 | 0.000 in | {0°, 90°} | 0 | **PASS** |
| **H** compact bands | **1.338** | **7.2%** | **36.1%** | 21 | 0.000 in | {0°, 90°} | 0 | **PASS** |
| Latent-space figure | 1.867 | 5.0% | 36.5% | 35 | 0.000 in | {0°, 90°} | 0 | **PASS** |

Style, every variant: stroke weights {1.5, 3.0} pt, corner radius adj = 5281, type {12, 15} pt,
fonts Times New Roman + Arial only. These are the values measured off the author's own artwork,
which is why the additions no longer read as annotations.

For contrast, the rejected round scored: aspect 1.14–1.97 (E was 0.53 as drawn portrait),
largest blank 5.3–28.7%, ink coverage **15.3–22.6%**, snap error up to 0.36 in, free angles
including 15°, 53°, 67°, 71°, plus 4–8 distinct stroke weights and up to 9 type sizes per slide.

## What changed relative to A–E

| Criticism | Fix |
| --- | --- |
| low information density, wasted whitespace | coverage raised from 15–23% to 36–41%; annotation prose replaced by figure content (bitmaps, module boxes, role keys); measured by rasterising the render and finding the largest empty rectangle |
| chaotic, unaligned arrows | arrows can no longer be given free coordinates. `fignative.connect(a, side, b, side)` derives both endpoints from the shapes themselves, so snap error is zero by construction, and when two anchors do not share an axis the route becomes an orthogonal two-segment bus instead of a diagonal. Result: angle set {0°, 90°} everywhere, zero crossings |
| aspect ratio outside 1:1 … 2:1 | measured on the **ink bounding box**, not the slide. A–E inherited a 13.33 in slide with artwork in one corner; F/G/H are drawn to a fixed footprint and fill it |
| additions look pasted on | `fignative.py` encodes the author's own treatment (1.5 pt black outline, adj = 5281, 15 pt bold Times New Roman, accent2/accent6 fills). Nothing is drawn at 0.75 pt or 8 pt any more |
| untidy, no beautification | one stroke weight per role, one corner radius, one gutter, labels snapped to shared baselines, restrained palette |

## The variants

### Variant F — minimal diff (slide 2), 1.46:1
The author's artwork exactly as drawn, plus one narrow column on its right carrying the new
quantile head, the pinball loss, the interval output, the author's own forecast bitmap, a
parameter key and the observed-window statement. The quantile head sits on the Temporal
Projection baseline and its arrow starts at that module's own right edge, so the join is
perfectly horizontal. Wording fixes applied in place: "Fine-tune" → "Trainable", "Text
Encoder" → "Numerical Text (TC)", FC/TC marked at the conditioning inputs, "?" removed.

### Variant G — dense two-column (slide 3), 1.94:1
Three equal stage columns filling a 12.30 × 6.70 in footprint with one shared gutter. Stage 1
observed-window views, stage 2 the single latent state with gated FC/TC conditioning, stage 3
time-domain decoding plus the calibrated head. Highest density of the three at 40.8% coverage.

### Variant H — compact three bands (slide 4), 1.34:1
Closest to the author's own 1.25:1 proportion. The three stages become full-width bands and
the reading direction alternates, so consecutive bands join with one short vertical arrow at
the edge where they meet — no long diagonal hand-offs, nothing crossing.

### Revised latent-space figure (slide 5), 1.87:1
Answers R5.4: one row of six boxes that are the *same* state at successive steps inside a
single latent box, forward noising above and reverse denoising below; FC and TC arrive through
two explicitly named cross-attention blocks; the "?" placeholders are gone; "Masked Images" →
"Decoded views"; the text channel shows a real numerical summary string.

## The gate

`figgate.py` measures, and `check_figures.py` enforces:

- raster, from the render: ink-bbox aspect ratio, largest blank rectangle as % of area
  (maximal-rectangle scan over the blank map), ink coverage
- vector, from the PPTX: arrow endpoint-to-anchor distance, arrow angle set, arrow-arrow
  crossings, stroke weights, corner radii, font families and sizes, label baseline alignment,
  and text overflow measured with the metric-compatible Liberation faces LibreOffice
  substitutes

Two calibration notes. Baseline near-misses are only reported when **both** labels were drawn
by this project: the author's own artwork contains sub-0.002 in baseline offsets, and F
reproduces that artwork verbatim, so mixed pairs are not defects. Bus segments are named so the
shared corner of a two-segment route is not mistaken for an unsnapped endpoint.

Text overflow was added after the first passing build: three labels were clipped (a 15 pt
string in a 0.22 in box) which the raster metrics could not see. That is now a gate failure.

```bash
conda activate LDM4TS
python build_figure_variants.py
python check_figures.py --names F,G,H,latent   # must print GATE: PASS
./render_previews.sh
```

## Recommendation

**Variant G**, with **Variant H** as the fallback if a narrower figure is required.

G is the densest of the three at 40.8% ink coverage with only a 5.7% largest blank block, and
its 1.94:1 ratio matches a full two-column journal figure, so it wastes no page width. The
three stage columns enforce the observed-window → latent → forecast reading order that R7.2
disputes, the single latent state sits alone at the top of the middle column, FC and TC enter
the denoiser through the gate rather than as a second state, and the quantile head branches off
the shared projected features so it reads as an addition rather than a replacement.

Choose H instead if the figure must sit closer to the author's own square-ish proportion, at
1.34:1 — it carries the same content and passes the same gate, with slightly lower density.
F remains the safest option if the author wants the reviewers to see the figure they already
read, since it changes nothing in the original artwork.

Whichever framework variant is chosen, slide 5 should replace the current latent-space figure,
since R5.4 targeted it directly.
