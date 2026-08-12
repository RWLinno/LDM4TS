#!/usr/bin/env bash
# Render every slide of the figure deck to docs/figure_preview/ with meaningful names.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/figure_preview"
TMP="$(mktemp -d)"
DPI="${DPI:-120}"

mkdir -p "$OUT"
libreoffice --headless --convert-to pdf "$HERE/LDM4TS_figures.pptx" --outdir "$TMP" >/dev/null 2>&1
pdftoppm -png -r "$DPI" "$TMP/LDM4TS_figures.pdf" "$TMP/p"

names=(original variantA variantB variantC variantD variantE latent_revised)
i=1
for n in "${names[@]}"; do
  src="$(printf '%s/p-%d.png' "$TMP" "$i")"
  [ -f "$src" ] || src="$(printf '%s/p-%02d.png' "$TMP" "$i")"
  if [ -f "$src" ]; then
    cp "$src" "$OUT/$n.png"
    echo "$OUT/$n.png"
  fi
  i=$((i+1))
done
cp "$TMP/LDM4TS_figures.pdf" "$OUT/LDM4TS_figures.pdf"
rm -rf "$TMP"
