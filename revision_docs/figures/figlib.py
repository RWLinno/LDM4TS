#!/usr/bin/env python3
"""Shared helpers for regenerating the LDM4TS figure deck from the author's source deck.

Everything here works on the author's ORIGINAL PowerPoint artwork: slides are deep-copied
(with their real image assets) and the picture assets are also exported to disk so that
re-arranged variants can reuse the same bitmaps instead of redrawing them.
"""
import copy
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from PIL import ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))

# The author's deck lives in docs/, which is outside the git repo, while a copy of these
# scripts is committed under code_working/revision_docs/figures/. Look in both places so the
# build is runnable from either location.
_CANDIDATES = [
    HERE,
    os.path.abspath(os.path.join(HERE, "..", "..", "..", "docs")),
    "/Knowin/demo/weilinruan/LDM4TS_IF_work/docs",
]

# LibreOffice substitutes the metric-compatible Liberation faces, so measuring with them
# predicts the rendered width of a label closely enough to size boxes from text.
_TTF = {
    ("Times New Roman", False): "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    ("Times New Roman", True): "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    ("Arial", False): "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ("Arial", True): "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
}
_FCACHE = {}


def text_width(text, size_pt, font="Times New Roman", bold=False, italic=False):
    """Width of a single-line string, in EMU."""
    path = _TTF.get((font, bool(bold)), _TTF[("Times New Roman", False)])
    key = (path, round(size_pt * 4))
    if key not in _FCACHE:
        _FCACHE[key] = ImageFont.truetype(path, max(4, int(round(size_pt * 4))))
    w = _FCACHE[key].getlength(text) / 4.0            # points
    if italic:
        w *= 1.02
    return int(w * 914400 / 72)
def _find_docs():
    for d in _CANDIDATES:
        if os.path.isfile(os.path.join(d, "LDM4TS.pptx")):
            return d
    raise FileNotFoundError("LDM4TS.pptx not found in " + ", ".join(_CANDIDATES))


DOCS = _find_docs()
SRC = os.path.join(DOCS, "LDM4TS.pptx")
DST = os.path.join(DOCS, "LDM4TS_figures.pptx")
ASSETS = os.path.join(DOCS, "fig_assets", "auto")

FRAMEWORK = 27          # framework figure (Figure 2) in the source deck
LATENT = 17             # latent-space / diffusion detail figure

SERIF = "Times New Roman"
SANS = "Arial"

INK = RGBColor(0x1A, 0x1A, 0x1A)
GREY = RGBColor(0x7F, 0x7F, 0x7F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# the author's own palette (Office theme, accent2 / accent6 tints) - kept so the
# re-arranged variants stay in the same visual language as the original slide
MOD_F, MOD_E = RGBColor(0xF8, 0xCB, 0xAD), RGBColor(0x00, 0x00, 0x00)   # network module
OP_F, OP_E = RGBColor(0xE2, 0xEF, 0xDA), RGBColor(0x00, 0x00, 0x00)     # plain operator
PANEL_E = RGBColor(0x9A, 0xA3, 0xB0)                                    # dashed stage panel

# role encoding used by every variant
FROZEN_F, FROZEN_E = RGBColor(0xDE, 0xEB, 0xF7), RGBColor(0x2E, 0x5F, 0x8A)
TRAIN_F, TRAIN_E = RGBColor(0xF8, 0xCB, 0xAD), RGBColor(0xC5, 0x5A, 0x11)
NEW_F, NEW_E = RGBColor(0xE2, 0xEF, 0xDA), RGBColor(0x54, 0x82, 0x35)
ACC = RGBColor(0xC0, 0x50, 0x4D)        # accent used for annotation numbers / callouts

# picture ids on the source slides -> asset file names
PIC_MAP = {
    (FRAMEWORK, 138): "view_seg",
    (FRAMEWORK, 139): "view_gaf",
    (FRAMEWORK, 140): "view_rp",
    (FRAMEWORK, 117): "icon_gate",
    (FRAMEWORK, 176): "icon_frozen",
    (FRAMEWORK, 174): "icon_train",
    (LATENT, 79): "series_in",
    (LATENT, 8): "series_out",
    (LATENT, 89): "lat_seg",
    (LATENT, 9): "lat_gaf",
    (LATENT, 10): "lat_rp",
    (LATENT, 83): "recon_a",
    (LATENT, 84): "recon_b",
    (LATENT, 85): "recon_c",
    (LATENT, 72): "freq_plot",
}


def _all_pictures(shapes):
    for sh in shapes:
        try:
            st = sh.shape_type
        except Exception:
            st = None
        if st == MSO_SHAPE_TYPE.GROUP:
            yield from _all_pictures(sh.shapes)
        elif st == MSO_SHAPE_TYPE.PICTURE:
            yield sh


def export_assets(prs):
    """Write the real bitmaps out of the source deck so variants can re-place them."""
    os.makedirs(ASSETS, exist_ok=True)
    out = {}
    for (slide_idx, shape_id), name in PIC_MAP.items():
        for sh in _all_pictures(prs.slides[slide_idx].shapes):
            if sh.shape_id == shape_id:
                path = os.path.join(ASSETS, f"{name}.{sh.image.ext}")
                with open(path, "wb") as fh:
                    fh.write(sh.image.blob)
                out[name] = path
    missing = set(PIC_MAP.values()) - set(out)
    if missing:
        raise RuntimeError(f"assets not found in source deck: {sorted(missing)}")
    return out


def keep_only(prs, keep):
    lst = prs.slides._sldIdLst
    keep = set(keep)
    for i, sld in enumerate(list(lst)):
        if i not in keep:
            prs.part.drop_rel(sld.rId)
            lst.remove(sld)


def duplicate_slide(prs, index):
    """Deep-copy a slide, remapping image relationship ids so pictures still resolve."""
    src = prs.slides[index]
    dst = prs.slides.add_slide(src.slide_layout)
    for shp in list(dst.shapes):
        shp._element.getparent().remove(shp._element)
    remap = {}
    for rid, rel in src.part.rels.items():
        if rel.is_external:
            continue
        if "image" in rel.reltype or "media" in rel.reltype:
            remap[rid] = dst.part.rels.get_or_add(rel.reltype, rel._target)
    attrs = (qn("r:embed"), qn("r:link"))
    for shp in src.shapes:
        el = copy.deepcopy(shp._element)
        for node in el.iter():
            for a in attrs:
                v = node.get(a)
                if v in remap:
                    node.set(a, remap[v])
        dst.shapes._spTree.append(el)
    return dst


def blank_slide(prs, layout_of=0):
    """An empty slide using the same layout as the framework slide."""
    dst = prs.slides.add_slide(prs.slides[layout_of].slide_layout)
    for shp in list(dst.shapes):
        shp._element.getparent().remove(shp._element)
    return dst


def _style_text(tf, text, size, font, color, bold, italic, align, wrap=True,
                anchor=MSO_ANCHOR.MIDDLE, pad=Emu(18000), line_spacing=0.92):
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = pad
    tf.margin_top = tf.margin_bottom = 0
    lines = str(text).split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.name = font
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tf


def walk(shapes):
    for sh in shapes:
        try:
            grp = sh.shape_type == MSO_SHAPE_TYPE.GROUP
        except Exception:
            grp = False
        if grp:
            try:
                yield from walk(sh.shapes)
                continue
            except Exception:
                pass
        yield sh


def box(slide, x, y, w, h, text="", fill=MOD_F, edge=INK, size=9, bold=True,
        font=SERIF, shape=MSO_SHAPE.ROUNDED_RECTANGLE, lw=1.0, dash=None,
        color=INK, italic=False, adj=None):
    sh = slide.shapes.add_shape(shape, int(x), int(y), int(w), int(h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if edge is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = edge
        sh.line.width = Pt(lw)
        if dash:
            sh.line.dash_style = dash
    sh.shadow.inherit = False
    if adj is not None:
        try:
            sh.adjustments[0] = adj
        except Exception:
            pass
    _style_text(sh.text_frame, text, size, font, color, bold, italic, PP_ALIGN.CENTER)
    sh.name = "gen_box_" + (text.replace("\n", " ")[:18] or "plain")
    return sh


def label(slide, x, y, w, h, text, size=8, font=SERIF, color=INK, bold=False,
          italic=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=0.95):
    tb = slide.shapes.add_textbox(int(x), int(y), int(w), int(h))
    tb.fill.background()
    tb.line.fill.background()
    _style_text(tb.text_frame, text, size, font, color, bold, italic, align,
                anchor=anchor, pad=0, line_spacing=spacing)
    tb.name = "gen_txt_" + (str(text).replace("\n", " ")[:18] or "plain")
    return tb


def _arrowify(sh, color, lw, head=True, tail=False, dash=None):
    ln = sh.line._get_or_add_ln()
    sh.line.color.rgb = color
    sh.line.width = Pt(lw)
    if dash:
        sh.line.dash_style = dash
    for tag, on in (("a:headEnd", tail), ("a:tailEnd", head)):
        if not on:
            continue
        el = ln.find(qn(tag))
        if el is None:
            el = ln.makeelement(qn(tag), {})
            ln.append(el)
        el.set("type", "triangle")
        el.set("w", "med")
        el.set("len", "med")
    sh.shadow.inherit = False
    return sh


def arrow(slide, x1, y1, x2, y2, color=INK, lw=1.25, head=True, tail=False, dash=None):
    from pptx.enum.shapes import MSO_CONNECTOR
    cn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                    int(x1), int(y1), int(x2), int(y2))
    cn.name = "gen_arrow"
    return _arrowify(cn, color, lw, head, tail, dash)


def elbow(slide, x1, y1, x2, y2, color=INK, lw=1.25, head=True, dash=None, flip=False):
    from pptx.enum.shapes import MSO_CONNECTOR
    cn = slide.shapes.add_connector(MSO_CONNECTOR.ELBOW,
                                    int(x1), int(y1), int(x2), int(y2))
    cn.name = "gen_elbow"
    if flip:
        cn._element.spPr.xfrm.set("flipV", "1")
    return _arrowify(cn, color, lw, head, False, dash)


def variant_tag(slide, text, y=Inches(0.16), x=Inches(0.22)):
    """Small corner marker so the author can tell the variants apart."""
    return label(slide, x, y, Inches(5.2), Inches(0.26), text,
                 size=11, font=SANS, bold=True, color=RGBColor(0x40, 0x40, 0x40))


def swatch_legend(slide, x, y, items, size=8, sw=None, gap=Inches(0.07),
                  gutter=Inches(0.26), font=SANS):
    """One-line legend: colour chip + text, on a shared baseline.

    Text boxes are sized from the real font metrics, so nothing is clipped and the gutters
    between entries stay identical. Returns the right edge, for a bleed check by the caller.
    """
    h = Inches(0.028 * size)
    if sw is None:
        sw = Inches(0.020 * size)
    cx = x
    for text, fill, edge, dash in items:
        chip = box(slide, cx, y + (h - sw) / 2, sw, sw, "", fill, edge, lw=1.0, dash=dash,
                   shape=MSO_SHAPE.ROUNDED_RECTANGLE, adj=0.18)
        chip.text_frame.text = ""
        chip.name = "legendchip"
        tw = text_width(text, size, font) + Emu(12000)
        tb = label(slide, cx + sw + gap, y, tw, h, text, size=size, font=font,
                   anchor=MSO_ANCHOR.MIDDLE)
        tb.text_frame.word_wrap = False
        tb.name = "legendtext"
        cx += sw + gap + tw + gutter
    return cx - gutter


def pic(slide, path, x, y, w, h=None, edge=None, lw=0.75):
    p = slide.shapes.add_picture(path, int(x), int(y), int(w),
                                 None if h is None else int(h))
    if edge is not None:
        p.line.color.rgb = edge
        p.line.width = Pt(lw)
    return p


def audit(slide, name, bleed_only=False, container_names=("panel", "stage", "bg")):
    """Report text/box collisions and out-of-slide bleed for a generated slide.

    Only shapes created by this module are checked (they carry explicit geometry);
    dashed container panels are excluded from overlap checks by name convention.
    """
    W, H = Inches(13.3333), Inches(7.5)
    items = []
    for sh in slide.shapes:
        if sh.left is None or sh.top is None:
            continue
        txt = sh.text_frame.text.strip() if sh.has_text_frame else ""
        items.append((sh.name, sh.left, sh.top, sh.width or 0, sh.height or 0, txt, sh))
    problems = []
    for nm, x, y, w, h, txt, sh in items:
        if x < -Emu(2000) or y < -Emu(2000) or x + w > W + Emu(2000) or y + h > H + Emu(2000):
            problems.append(f"BLEED {nm} {txt[:24]!r} "
                            f"x={x/914400:.2f} y={y/914400:.2f} "
                            f"r={(x+w)/914400:.2f} b={(y+h)/914400:.2f}")
    if not bleed_only:
        def is_container(nm, sh):
            low = nm.lower()
            if any(k in low for k in container_names):
                return True
            try:
                return sh.fill.type is not None and sh.fill.type == 5
            except Exception:
                return False
        txts = [it for it in items if it[5]]
        for i in range(len(txts)):
            for j in range(i + 1, len(txts)):
                a, b = txts[i], txts[j]
                if is_container(a[0], a[6]) or is_container(b[0], b[6]):
                    continue
                ox = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
                oy = min(a[2] + a[4], b[2] + b[4]) - max(a[2], b[2])
                if ox > Emu(9000) and oy > Emu(9000):
                    problems.append(
                        f"OVERLAP {a[5][:20]!r} x {b[5][:20]!r} "
                        f"({ox/914400:.2f}x{oy/914400:.2f}in)")
    print(f"[audit] {name}: {len(problems)} issue(s)")
    for p in problems:
        print("        -", p)
    return problems
