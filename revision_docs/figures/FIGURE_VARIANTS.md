# Figure 2 design variants

Five design variants of the framework figure plus a rebuilt latent-space detail figure, all
accumulated in one deck so the author can pick a favourite.

- Deck: `docs/LDM4TS_figures.pptx` (copy kept here as `LDM4TS_figures.pptx`)
- Previews: `docs/figure_preview/*.png`, copies in `previews/`
- Slide order: **1** author's original (untouched), **2-6** variants A-E, **7** revised
  latent-space figure

## How it is built

`build_figure_variants.py` regenerates the whole deck from `docs/LDM4TS.pptx` on every run;
nothing is hand-edited in PowerPoint.

```bash
conda activate LDM4TS
python build_figure_variants.py      # rebuild the deck from the source
python check_figures.py              # layout / typography audit, must print TOTAL 0
./render_previews.sh                 # PNG per slide into docs/figure_preview/
```

| file | role |
| --- | --- |
| `figlib.py` | slide duplication with image-relationship remapping, asset export, drawing primitives, font metrics |
| `figcommon.py` | reviewer wording table, role colour code, legend, annotation primitives |
| `variant_a.py` … `variant_e.py`, `variant_latent.py` | one module per variant |
| `check_figures.py` | geometric and typographic audit |
| `render_previews.sh` | LibreOffice + pdftoppm render |
| `assets/` | the author's real bitmaps, exported from the source deck |

The author's artwork is never redrawn as a flat box-and-arrow diagram. Variant A duplicates
the original slide XML; variants B-E re-place the author's own bitmaps (SEG / GAF / RP view
strips, gate icon, reconstruction thumbnails, input and output series plots, frequency plot),
which `figlib.export_assets` pulls out of the source deck, including the ones nested inside
groups. Only the surrounding boxes are redrawn, in the author's own palette (Office accent2 /
accent6 tints).

## Content required by the reviewers, present in every variant

| Requirement | How it appears |
| --- | --- |
| R7.2 views from the observed window only, no masked future | subtitle sentence on every variant, plus stage 1 labelled "observed window X (the only input)"; the phrase "Masked Images" is gone |
| R5.4 a single latent state, explicit FC / TC injection | one box labelled "single latent state z"; FC and TC labelled at their injection point, entering the denoiser by cross-attention |
| R1.7 / R7.6 frozen vs trainable, "Fine-tune" → "Trainable" | cool fill + blue stroke for frozen, warm fill + orange stroke for trainable, stated in the legend of every variant |
| new quantile head with pinball loss | green fill + green stroke, tagged "New in this revision" in the legend |
| numerical, not semantic, text channel | "Numerical-summary text (TC)"; the latent figure shows an actual example string |

Fonts are restricted to Times New Roman (prose and labels) and Arial (tags, panel titles,
legend). The author's deck used the invalid face name "Times New Roman Regular", which makes
renderers silently fall back to a default font; `normalise_fonts` rewrites it on the traced
slide, so variant A now renders in real Times New Roman.

## The variants

### Variant A - annotated trace (slide 2)
The author's slide, byte-for-byte, with the reviewer wording corrections applied in place and
six numbered badges keyed to a margin annotation column on the right. The quantile head hangs
off the existing output row. Lowest risk: the reviewers see the same figure they already read,
with the ambiguities answered.

### Variant B - three-stage left-to-right (slide 3)
The same bitmaps re-arranged into three dashed stage panels: observed-window views →
one latent state with gated FC/TC conditioning → time-domain decoding and calibration.
Chevrons mark the stage transitions. Best reading order of the five; the pipeline can be
followed without reading the caption.

### Variant C - frozen / trainable emphasis (slide 4)
Two role bands: frozen modules in the upper band, trainable modules in the lower band, with
the single latent state in the corridor between them, which is exactly where the two roles
meet. Answers R1.7 and R7.6 more directly than any other variant, at the cost of showing the
data path less literally.

### Variant D - two-column journal format (slide 5)
Drawn inside a 7.0 × 4.6 in crop guide at final print size, so what is on the slide is what
appears in the journal. Shorter labels, 7-8 pt type, tight gutters. Use this to judge whether
the figure survives reduction.

### Variant E - single-column tall format (slide 6)
The same content stacked into a 3.5 × 6.6 in column, with the notes outside the crop guide.
Included because a single-column figure is a real possibility for Information Fusion and the
three-stage layout does not survive that width without a redesign.

### Revised latent-space figure (slide 7)
Rebuild of source slide 17, which R5.4 criticised specifically. Fixes:

- the two apparent latent states are now one row of time steps of the *same* state
  (z₀, z₁, z_t, z_{t+1}) inside a single latent box, with forward noising arrows above and
  reverse denoising arrows below, captioned "same state, successive steps"
- FC and TC arrive through two explicitly named cross-attention blocks under the denoiser
  instead of unlabelled arrows
- the stray "?" placeholder boxes are gone
- "Masked Images" → "Decoded views"; "Descriptive text embedding" → "Numerical-summary text
  (TC)", illustrated with a real summary string

## What changed between iterations

Iteration 1 built all six slides; iterations 2 and 3 fixed what the audit and the renders
showed. `check_figures.py` grew each time a defect turned out to be measurable, and it now
reports 0 issues on all six generated slides.

| Problem found | Fix |
| --- | --- |
| every run on the traced slide used the invalid font "Times New Roman Regular", so LibreOffice substituted a default face | `normalise_fonts` maps every run onto Times New Roman or Arial |
| legend text boxes were sized by a guessed characters-per-inch constant, clipping the longer entries on 5 slides | `swatch_legend` measures the string with the metric-compatible Liberation faces and sizes each box from the real width |
| variant C: the band captions sat above the bands, so they collided with the latent state in the corridor | captions moved inside the bands; the corridor is now reserved for the latent state alone |
| variant C generally read as three unrelated rows | rewritten: bands, corridor and a reading-order note, with arrows crossing the corridor to show where the roles meet |
| variant A: badge ④ overlapped the "Latent Diffusion" box | badge moved into the empty margin to its right |
| variant A: the quantile-head arrow started in mid-air, 0.04 in short of the traced output box | arrow anchored to the real edge of the author's box at x = 5.88 in |
| variant B: "Decoded views" caption overlapped a reconstruction thumbnail | caption dropped and inset |
| variant E: the corner variant tag and the crop-guide caption overlapped | crop caption moved below the guide and centred |
| latent figure: the trajectory showed z_{t-1} twice, which re-introduced exactly the "two latent states" reading R5.4 complained about | one row of successive steps, forward arrows above, reverse arrows below |
| latent figure: the three FC/TC captions touched the panel edge | panel deepened to 4.86 in and the conditioning row raised |
| stage-panel captions were placed with a fixed offset, so subtitles overflowed at small type sizes | caption and subtitle heights derived from the type size |
| variant B / E: sub-0.05 in clearances between content and panel edges | spacing normalised |

The audit checks font whitelist, slide bleed, wrapped-text overflow, text-over-text and
text-over-picture collisions, sub-7 pt type, dangling and stub connectors, arrows crossing
boxes they do not connect, column alignment, panel gutter consistency, crop-guide violations,
and clearance from panel edges. Ink extents are measured rather than frame extents, so a
centred caption spanning a full panel is not flagged while its glyphs stay inside.

## Recommendation

**Variant B**, with **Variant D** as the print check.

B answers every reviewer point in the place where the reader needs it: the three stage panels
enforce the observed-window → latent → forecast reading order that R7.2 disputes, the single
latent state sits alone in the middle panel, FC/TC injection is drawn as cross-attention into
the denoiser rather than as a second state, and the quantile head branches off the shared
projected features so it is visibly an addition rather than a replacement. It reuses the
author's bitmaps, so it keeps the original visual language while removing the bottom-up flow
that made the original hard to follow.

Build D from the same content before submission to confirm the labels hold at 7 in wide. If
the author prefers minimum divergence from the figure the reviewers already saw, Variant A is
the safe choice and answers the same points through annotation. Variant C is the best figure
if the frozen/trainable split becomes the main point of contention in the next round; Variant
E is a fallback if a single-column figure is required.

Whichever framework variant is chosen, slide 7 should replace the current latent-space figure,
since R5.4 targeted it directly.
