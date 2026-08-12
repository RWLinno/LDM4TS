#!/usr/bin/env python3
"""Native-style drawing kit: the author's own visual treatment, plus snapped arrows.

Measured from the author's framework slide (source slide 27) and reused verbatim so that
additions read as part of the original figure rather than as annotations:

    stroke      1.5 pt (3.0 pt for the outer container)
    corner      roundRect adj = 5281
    type        15 pt for module labels, 12 pt for annotations, bold, Times New Roman
    fill        accent2 40% tint for network modules, accent6 20% tint for plain operators
    ink         black outlines, black text

Arrows are never given free coordinates. `connect()` takes two shapes and two side names and
emits an arrow between the exact edge midpoints, so endpoint snap error is zero by
construction and every arrow is orthogonal.
"""
import os

from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

I = Inches

# --- the author's palette and metrics
INK = RGBColor(0x00, 0x00, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MODULE = RGBColor(0xF8, 0xCB, 0xAD)      # accent2, lumMod 40% - network modules
OPERATOR = RGBColor(0xE2, 0xEF, 0xDA)    # accent6, lumMod 20% - plain operators
FROZEN = RGBColor(0xDE, 0xEB, 0xF7)      # cool tint, same saturation family
NEWBOX = RGBColor(0xE2, 0xEF, 0xDA)      # the new head reuses the operator fill
ACCENT = RGBColor(0xF6, 0x8C, 0x80)      # the author's own annotation colour

LW_MAIN = 1.5                            # every stroke in the figure
LW_FRAME = 3.0                           # outer container only
RADIUS = 5281                            # roundRect adj
PT_LABEL = 15.0                          # module labels
PT_NOTE = 12.0                           # annotations, group titles, legend
SERIF = "Times New Roman"
SANS = "Arial"

ROLE_FILL = {
    "module": MODULE,
    "operator": OPERATOR,
    "frozen": FROZEN,
    "new": NEWBOX,
    "state": WHITE,
}


def _text(tf, text, size, font, color, bold, italic, align, anchor=MSO_ANCHOR.MIDDLE,
          pad=Emu(9000), spacing=0.9):
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = pad
    tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(str(text).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.name = font
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tf


def _set_radius(sh, adj=RADIUS):
    """Force the author's corner radius on a roundRect."""
    try:
        av = sh._element.spPr.find(qn("a:prstGeom")).find(qn("a:avLst"))
        for gd in list(av):
            av.remove(gd)
        gd = av.makeelement(qn("a:gd"), {"name": "adj", "fmla": "val %d" % adj})
        av.append(gd)
    except Exception:
        pass


def node(slide, x, y, w, h, text="", role="module", size=PT_LABEL, rounded=True,
         font=SERIF, color=INK, italic=False, lw=LW_MAIN, name=None):
    """A module box in the author's treatment: 1.5 pt black outline, adj=5281, 15 pt bold."""
    shape = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape, int(x), int(y), int(w), int(h))
    fill = ROLE_FILL[role]
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = INK
    sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    if rounded:
        _set_radius(sh)
    _text(sh.text_frame, text, size, font, color, True, italic, PP_ALIGN.CENTER)
    sh.name = name or ("gen_box_" + (str(text).replace("\n", " ")[:18] or "plain"))
    return sh


def frame(slide, x, y, w, h, lw=LW_FRAME, dash=None, name="gen_frame"):
    """An unfilled container, matching the author's outer rounded rectangle."""
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, int(x), int(y),
                                int(w), int(h))
    sh.fill.background()
    sh.line.color.rgb = INK
    sh.line.width = Pt(lw)
    if dash:
        sh.line.dash_style = dash
    sh.shadow.inherit = False
    _set_radius(sh)
    sh.name = name
    return sh


def note(slide, x, y, w, h, text, size=PT_NOTE, color=INK, bold=True, italic=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=SERIF, spacing=0.92):
    """A caption in the author's annotation style: 12 pt bold Times New Roman."""
    tb = slide.shapes.add_textbox(int(x), int(y), int(w), int(h))
    tb.fill.background()
    tb.line.fill.background()
    _text(tb.text_frame, text, size, font, color, bold, italic, align, anchor=anchor,
          pad=0, spacing=spacing)
    tb.name = "gen_txt_" + (str(text).replace("\n", " ")[:18] or "plain")
    return tb


def side(sh, which):
    """Edge midpoint of a shape. These are the only legal arrow endpoints."""
    x, y, w, h = sh.left, sh.top, sh.width, sh.height
    return {
        "t": (x + w // 2, y),
        "b": (x + w // 2, y + h),
        "l": (x, y + h // 2),
        "r": (x + w, y + h // 2),
        "c": (x + w // 2, y + h // 2),
    }[which]


def _arrowhead(sh, head=True, tail=False, size="med"):
    ln = sh.line._get_or_add_ln()
    for tag, on in ((qn("a:headEnd"), tail), (qn("a:tailEnd"), head)):
        el = ln.find(tag)
        if on:
            if el is None:
                el = ln.makeelement(tag, {})
                ln.append(el)
            el.set("type", "triangle")
            el.set("w", size)
            el.set("len", size)
        elif el is not None:
            ln.remove(el)


def _line(slide, p, q, color=INK, lw=LW_MAIN, dash=None, head=True, tail=False,
          elbow=False, name="gen_arrow"):
    kind = MSO_CONNECTOR.ELBOW if elbow else MSO_CONNECTOR.STRAIGHT
    cn = slide.shapes.add_connector(kind, int(p[0]), int(p[1]), int(q[0]), int(q[1]))
    cn.line.color.rgb = color
    cn.line.width = Pt(lw)
    if dash:
        cn.line.dash_style = dash
    cn.shadow.inherit = False
    _arrowhead(cn, head=head, tail=tail)
    cn.name = name if not elbow else name.replace("gen_arrow", "gen_elbow")
    return cn


AXIS_TOL = 4000          # ~0.004 in: anchors this close count as sharing an axis


def connect(slide, a, sa, b, sb, color=INK, lw=LW_MAIN, dash=None, head=True, tail=False):
    """Arrow from edge midpoint `sa` of shape `a` to edge midpoint `sb` of shape `b`.

    Endpoints come from the shapes themselves, so snap error is zero. When the two midpoints
    do not share an axis the arrow is routed as an orthogonal two-segment bus instead of a
    diagonal, so no free angles can ever be emitted.
    """
    p, q = side(a, sa), side(b, sb)
    if abs(p[0] - q[0]) <= AXIS_TOL or abs(p[1] - q[1]) <= AXIS_TOL:
        return _line(slide, p, q, color=color, lw=lw, dash=dash, head=head, tail=tail)
    return bus(slide, a, sa, b, sb, color=color, lw=lw, dash=dash, head=head)


def chain(slide, shapes, sa="b", sb="t", **kw):
    """Connect a sequence of shapes along one axis with identical arrows."""
    return [connect(slide, shapes[i], sa, shapes[i + 1], sb, **kw)
            for i in range(len(shapes) - 1)]


def bus(slide, a, sa, b, sb, color=INK, lw=LW_MAIN, dash=None, head=True):
    """Orthogonal two-segment route between two edge midpoints.

    Used instead of a diagonal when the two anchors do not share an axis: the corner keeps
    every segment orthogonal, which is what the arrow-discipline rule requires.
    """
    p, q = side(a, sa), side(b, sb)
    mid = (q[0], p[1]) if sa in "lr" else (p[0], q[1])
    # The two segments form one polyline; they are named so the gate checks only the outer
    # endpoints and does not treat the shared corner as an unsnapped end.
    seg1 = _line(slide, p, mid, color=color, lw=lw, dash=dash, head=False,
                 name="gen_bus_in")
    seg2 = _line(slide, mid, q, color=color, lw=lw, dash=dash, head=head,
                 name="gen_bus_out")
    return seg1, seg2


def pic(slide, path, x, y, w, h=None, outline=True, lw=LW_MAIN):
    """Place one of the author's bitmaps, optionally in the same 1.5 pt black frame."""
    p = slide.shapes.add_picture(path, int(x), int(y), int(w),
                                 None if h is None else int(h))
    if outline:
        p.line.color.rgb = INK
        p.line.width = Pt(lw)
    p.name = "gen_pic_" + os.path.basename(path).split(".")[0]
    return p
