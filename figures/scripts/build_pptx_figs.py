#!/usr/bin/env python3
"""
Build the three native editable PowerPoint (.pptx) diagrams for CORAL-2.0 (Measurement):
  1. graphical_abstract.pptx              (180 x 72 mm)  — cvpr:study-overview Option A
  2. fig2_system_architecture.pptx        (180 x 68 mm)  — cvpr:pipeline-4stage Option A
  3. fig4_async_arrival_and_frontier.pptx (180 x 56 mm)  — nsdi26-043 + nsdi23-008 Option A

Driven by figures/unified_style_spec.json. Zero theme shadows, sanitized anonymous
OOXML core metadata, genuine Times New Roman embedding via temporary fontconfig,
LibreOffice-safe subscript sizing/baseline, exported to vector PDF + 600 DPI RGB/gray PNGs.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Mm, Pt

ROOT = Path(__file__).resolve().parent
STYLE = json.loads((OUT_DIR / "unified_style_spec.json").read_text(encoding="utf-8"))
PAL = STYLE["palette"]
FONT = STYLE["typography"]["font_family_pptx"]

# Simple markup parser: _{sub} renders subscript, ^{sup} renders superscript, *italic* renders italic.
TOKEN_RE = re.compile(r"(_\{[^}]+\}|\^\{[^}]+\}|\*[^*]+\*)")

CLEAN_CORE_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    '<cp:coreProperties '
    'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
    'xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmlns:dcterms="http://purl.org/dc/terms/" '
    'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
    '<dc:title/>'
    '<dc:subject/>'
    '<dc:creator/>'
    '<cp:keywords/>'
    '<dc:description/>'
    '<cp:lastModifiedBy/>'
    '<cp:revision>1</cp:revision>'
    '<cp:category/>'
    '</cp:coreProperties>'
)


def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def save_clean_pptx(prs: Presentation, out_pptx: Path) -> None:
    """Save PPTX and sanitize docProps/core.xml so zero template names or stale dates remain."""
    prs.save(out_pptx)
    tmp_path = out_pptx.with_suffix(".pptx.tmp")
    with zipfile.ZipFile(out_pptx, "r") as zin, zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == "docProps/core.xml":
                zout.writestr(item, CLEAN_CORE_XML.encode("utf-8"))
            else:
                zout.writestr(item, zin.read(item.filename))
    tmp_path.replace(out_pptx)


def clear_effects(shape) -> None:
    """Strip both direct effectLst AND style effectRef so LibreOffice never draws drop shadows."""
    shape.shadow.inherit = False
    el = shape._element
    spPr = el.find(qn("p:spPr"))
    if spPr is not None:
        for tag in ("a:effectLst", "a:effectDag"):
            old = spPr.find(qn(tag))
            if old is not None:
                spPr.remove(old)
        spPr.append(etree.Element(qn("a:effectLst")))
    style = el.find(qn("p:style"))
    if style is not None:
        eff_ref = style.find(qn("a:effectRef"))
        if eff_ref is not None:
            eff_ref.set("idx", "0")


def set_dash(line, style: str | None) -> None:
    if not style or style == "solid":
        return
    mapping = {
        "dash": MSO_LINE_DASH_STYLE.DASH,
        "long_dash": MSO_LINE_DASH_STYLE.LONG_DASH,
        "dot": MSO_LINE_DASH_STYLE.ROUND_DOT,
        "dash_dot": MSO_LINE_DASH_STYLE.DASH_DOT,
    }
    line.dash_style = mapping[style]


def add_arrow_heads(connector, head: str | None = "triangle", tail: str | None = None, size: str = "med") -> None:
    ln = connector.line._get_or_add_ln()
    for tag in ("a:headEnd", "a:tailEnd"):
        old = ln.find(qn(tag))
        if old is not None:
            ln.remove(old)
    if tail:
        el = etree.SubElement(ln, qn("a:headEnd"))
        el.set("type", tail)
        el.set("w", size)
        el.set("len", size)
    if head:
        el = etree.SubElement(ln, qn("a:tailEnd"))
        el.set("type", head)
        el.set("w", size)
        el.set("len", size)


def populate_rich_text(
    tf,
    text: str,
    *,
    font_pt: float,
    bold: bool = False,
    italic: bool = False,
    text_hex: str | None = None,
    align=PP_ALIGN.CENTER,
    valign=MSO_ANCHOR.MIDDLE,
    line_spacing: float = 1.07,
) -> None:
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = valign
    color = rgb(text_hex or PAL["ink_dark"])
    lines = text.split("\n")
    for idx, line_str in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(0.4 if idx < len(lines) - 1 else 0)
        p.line_spacing = line_spacing
        parts = TOKEN_RE.split(line_str)
        for part in parts:
            if not part:
                continue
            sub = False
            sup = False
            seg_italic = italic
            content = part
            if part.startswith("_{") and part.endswith("}"):
                sub = True
                content = part[2:-1]
            elif part.startswith("^{") and part.endswith("}"):
                sup = True
                content = part[2:-1]
            elif part.startswith("*") and part.endswith("*") and len(part) >= 3:
                seg_italic = True
                content = part[1:-1]
            r = p.add_run()
            r.text = content
            r.font.name = FONT
            # LibreOffice natively scales non-zero baseline runs by ~0.58x; never double-shrink!
            # Keeping XML size >= 8.2 pt on scripts yields ~4.8 pt printed height (>= 4.5 pt floor)
            # and baseline="-18000" keeps subscripts tight (<= 35% drop, zero script-too-low warnings).
            if sub or sup:
                r.font.size = Pt(max(font_pt, 8.2))
            else:
                r.font.size = Pt(font_pt)
            r.font.bold = bold
            r.font.italic = seg_italic
            r.font.color.rgb = color
            if sub:
                r._r.get_or_add_rPr().set("baseline", "-18000")
            elif sup:
                r._r.get_or_add_rPr().set("baseline", "24000")


def new_pres(w_mm: float, h_mm: float):
    prs = Presentation()
    prs.slide_width = Mm(w_mm)
    prs.slide_height = Mm(h_mm)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = rgb(PAL["bg_white"])
    return prs, slide


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill_hex: str | None = "#FFFFFF",
    line_hex: str | None = "#9CA3AF",
    line_pt: float = 0.85,
    dash: str | None = None,
    rounded: bool = True,
    radius: float = 0.08,
    text: str = "",
    font_pt: float = 7.8,
    bold: bool = False,
    italic: bool = False,
    text_hex: str | None = None,
    align=PP_ALIGN.CENTER,
    valign=MSO_ANCHOR.MIDDLE,
    margin_lr_mm: float = 0.9,
    margin_tb_mm: float = 0.35,
    line_spacing: float = 1.06,
):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(stype, Mm(x), Mm(y), Mm(w), Mm(h))
    if rounded and len(sh.adjustments) > 0:
        sh.adjustments[0] = radius
    if fill_hex is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill_hex)
    if line_hex is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = rgb(line_hex)
        sh.line.width = Pt(line_pt)
        set_dash(sh.line, dash)
    clear_effects(sh)

    if text:
        tf = sh.text_frame
        tf.margin_left = Mm(margin_lr_mm)
        tf.margin_right = Mm(margin_lr_mm)
        tf.margin_top = Mm(margin_tb_mm)
        tf.margin_bottom = Mm(margin_tb_mm)
        populate_rich_text(
            tf, text, font_pt=font_pt, bold=bold, italic=italic,
            text_hex=text_hex, align=align, valign=valign, line_spacing=line_spacing,
        )
    return sh


def add_oval(
    slide,
    cx: float,
    cy: float,
    w: float,
    h: float,
    *,
    fill_hex: str | None = "#FFFFFF",
    line_hex: str | None = "#1F2937",
    line_pt: float = 0.9,
    text: str = "",
    font_pt: float = 7.4,
    bold: bool = False,
    text_hex: str | None = None,
):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Mm(cx - w / 2), Mm(cy - h / 2), Mm(w), Mm(h))
    if fill_hex is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill_hex)
    if line_hex is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = rgb(line_hex)
        sh.line.width = Pt(line_pt)
    clear_effects(sh)
    if text:
        tf = sh.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Mm(0.15)
        populate_rich_text(tf, text, font_pt=font_pt, bold=bold, text_hex=text_hex)
    return sh


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    font_pt: float = 8.0,
    bold: bool = False,
    italic: bool = False,
    text_hex: str | None = None,
    align=PP_ALIGN.CENTER,
    valign=MSO_ANCHOR.MIDDLE,
    line_spacing: float = 1.06,
    fill_hex: str | None = None,
):
    tb = slide.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
    if fill_hex is not None:
        tb.fill.solid()
        tb.fill.fore_color.rgb = rgb(fill_hex)
    clear_effects(tb)
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = Mm(0.3)
    tf.margin_top = tf.margin_bottom = Mm(0.12)
    populate_rich_text(
        tf, text, font_pt=font_pt, bold=bold, italic=italic,
        text_hex=text_hex, align=align, valign=valign, line_spacing=line_spacing,
    )
    return tb


def add_line(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color_hex: str = "#1F2937",
    width_pt: float = 1.0,
    dash: str | None = None,
    head: str | None = None,
    tail: str | None = None,
    head_size: str = "med",
):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Mm(x1), Mm(y1), Mm(x2), Mm(y2))
    conn.line.color.rgb = rgb(color_hex)
    conn.line.width = Pt(width_pt)
    set_dash(conn.line, dash)
    if head or tail:
        add_arrow_heads(conn, head=head, tail=tail, size=head_size)
    clear_effects(conn)
    return conn


def add_polyline(
    slide,
    pts: list[tuple[float, float]],
    *,
    color_hex: str = "#1F2937",
    width_pt: float = 1.0,
    dash: str | None = None,
    head: str | None = "triangle",
    head_size: str = "med",
):
    for i in range(len(pts) - 1):
        is_last = i == len(pts) - 2
        add_line(
            slide, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
            color_hex=color_hex, width_pt=width_pt, dash=dash,
            head=head if is_last else None, head_size=head_size,
        )


def add_cross(slide, cx: float, cy: float, r: float, color_hex: str, width_pt: float = 1.55):
    add_line(slide, cx - r, cy - r, cx + r, cy + r, color_hex=color_hex, width_pt=width_pt)
    add_line(slide, cx - r, cy + r, cx + r, cy - r, color_hex=color_hex, width_pt=width_pt)


def add_hatch_box(slide, x: float, y: float, w: float, h: float, color_hex: str, step_mm: float = 2.8, width_pt: float = 0.55):
    c = -w + step_mm * 0.6
    while c < h:
        u0 = max(0.0, -c)
        u1 = min(w, h - c)
        if u1 - u0 > 0.4:
            add_line(slide, x + u0, y + u0 + c, x + u1, y + u1 + c, color_hex=color_hex, width_pt=width_pt)
        c += step_mm


# =============================================================================
# 1. GRAPHICAL ABSTRACT (180 x 72 mm) — cvpr:study-overview Option A
# =============================================================================
def build_graphical_abstract(out_pptx: Path) -> None:
    prs, s = new_pres(180.0, 72.0)

    cols = [
        ("1. Observe", 2.0, 49.0, PAL["bg_studio"], PAL["border_neutral"]),
        ("2. Measure & Test", 55.5, 65.5, PAL["blue_tint"], PAL["blue_metrology"]),
        ("3. Revalidate", 125.5, 52.5, PAL["teal_tint"], PAL["teal_fresh"]),
    ]

    for title, x, w, fill_c, border_c in cols:
        add_textbox(s, x, 0.8, w, 5.8, title, font_pt=9.8, bold=True, italic=True, text_hex=PAL["ink_dark"])
        add_rect(s, x, 7.0, w, 63.4, fill_hex=fill_c, line_hex=border_c, line_pt=0.85, dash="dash", rounded=True, radius=0.05)

    # Inter-column arrows
    add_line(s, 51.4, 36.0, 55.1, 36.0, color_hex=PAL["ink_dark"], width_pt=1.35, head="triangle", head_size="med")
    add_line(s, 121.4, 36.0, 125.1, 36.0, color_hex=PAL["ink_dark"], width_pt=1.35, head="triangle", head_size="med")

    # ---------------- COL 1: OBSERVE ----------------
    x1 = 2.0
    add_rect(
        s, x1 + 3.0, 9.4, 43.0, 8.2,
        fill_hex="#FFFFFF", line_hex=PAL["slate_baseline"], line_pt=0.85,
        text="Shared frontal depth & mask", font_pt=8.0, bold=True, radius=0.14,
    )
    add_line(s, x1 + 24.5, 17.6, x1 + 14.5, 22.0, color_hex=PAL["slate_baseline"], width_pt=0.85, head="triangle", head_size="sm")
    add_line(s, x1 + 24.5, 17.6, x1 + 34.5, 22.0, color_hex=PAL["slate_baseline"], width_pt=0.85, head="triangle", head_size="sm")

    # Open corridor
    add_rect(s, x1 + 3.0, 22.6, 43.0, 15.8, fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=0.85, rounded=True, radius=0.08)
    add_textbox(s, x1 + 4.4, 23.2, 28.0, 4.4, "Open corridor", font_pt=7.8, bold=True, text_hex=PAL["blue_metrology"], align=PP_ALIGN.LEFT)
    add_rect(s, x1 + 5.8, 29.2, 22.8, 7.0, fill_hex=PAL["blue_tint"], line_hex=None, rounded=False)
    add_line(s, x1 + 5.8, 29.2, x1 + 28.6, 29.2, color_hex=PAL["blue_metrology"], width_pt=1.35)
    add_line(s, x1 + 5.8, 36.2, x1 + 28.6, 36.2, color_hex=PAL["blue_metrology"], width_pt=1.35)
    add_rect(s, x1 + 28.8, 28.8, 14.8, 7.8, fill_hex=PAL["target_navy"], line_hex=PAL["ink_dark"], line_pt=0.7, text="Target", font_pt=7.6, bold=True, text_hex="#FFFFFF", rounded=True, radius=0.15)
    add_textbox(s, x1 + 5.8, 30.0, 22.8, 5.4, "Free sweep", font_pt=7.3, text_hex=PAL["blue_metrology"])

    # Blocked corridor
    add_rect(s, x1 + 3.0, 40.0, 43.0, 16.0, fill_hex="#FFFFFF", line_hex=PAL["vermilion_alert"], line_pt=0.85, rounded=True, radius=0.08)
    add_textbox(s, x1 + 4.4, 40.6, 30.0, 4.4, "Blocked corridor", font_pt=7.8, bold=True, text_hex=PAL["vermilion_alert"], align=PP_ALIGN.LEFT)
    add_rect(s, x1 + 5.8, 46.6, 22.8, 7.0, fill_hex=PAL["vermilion_tint"], line_hex=None, rounded=False)
    add_hatch_box(s, x1 + 5.8, 46.6, 22.8, 7.0, color_hex=PAL["vermilion_soft"], step_mm=2.9, width_pt=0.55)
    add_line(s, x1 + 5.8, 46.6, x1 + 28.6, 46.6, color_hex=PAL["vermilion_alert"], width_pt=1.25, dash="dash")
    add_line(s, x1 + 5.8, 53.6, x1 + 28.6, 53.6, color_hex=PAL["vermilion_alert"], width_pt=1.25, dash="dash")
    add_rect(s, x1 + 10.6, 45.6, 15.0, 8.8, fill_hex=PAL["clutter_sand"], line_hex=PAL["ink_dark"], line_pt=0.75, text="Blocker", font_pt=7.2, bold=True, text_hex=PAL["ink_dark"], rounded=True, radius=0.12)
    add_rect(s, x1 + 28.8, 46.2, 14.8, 7.8, fill_hex=PAL["target_navy"], line_hex=PAL["ink_dark"], line_pt=0.7, text="Target", font_pt=7.6, bold=True, text_hex="#FFFFFF", rounded=True, radius=0.15)

    # Bottom takeaway Col 1
    add_rect(
        s, x1 + 3.0, 58.2, 43.0, 9.6,
        fill_hex=PAL["slate_tint"], line_hex=PAL["border_neutral"], line_pt=0.75,
        text="Single frontal view is\nnon-identifiable", font_pt=7.7, bold=True, text_hex=PAL["ink_dark"], radius=0.14,
    )

    # ---------------- COL 2: MEASURE & TEST ----------------
    x2 = 55.5
    add_rect(s, x2 + 3.4, 9.4, 58.8, 18.0, fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=0.85, rounded=True, radius=0.08)
    add_textbox(s, x2 + 4.6, 9.9, 56.4, 4.4, "Multi-view registration & error budget", font_pt=7.9, bold=True, text_hex=PAL["blue_metrology"], align=PP_ALIGN.LEFT)

    ax_y = 21.3
    tx, mx = x2 + 13.5, x2 + 36.0
    add_line(s, tx - 2.4, ax_y, tx + 2.4, ax_y, color_hex=PAL["target_navy"], width_pt=1.0)
    add_line(s, tx, ax_y - 2.4, tx, ax_y + 2.4, color_hex=PAL["target_navy"], width_pt=1.0)
    add_oval(s, tx, ax_y, 2.2, 2.2, fill_hex="#FFFFFF", line_hex=PAL["target_navy"], line_pt=0.9)
    add_textbox(s, tx - 9.0, 23.4, 18.0, 3.8, "Ref. pose", font_pt=7.0, text_hex=PAL["ink_muted"])

    add_oval(s, mx, ax_y, 2.8, 2.8, fill_hex=PAL["blue_metrology"], line_hex=PAL["ink_dark"], line_pt=0.8)
    add_textbox(s, mx - 9.5, 23.4, 19.0, 3.8, "Locked pose", font_pt=7.0, text_hex=PAL["blue_metrology"])

    add_line(s, tx + 1.8, ax_y, mx - 1.8, ax_y, color_hex=PAL["vermilion_alert"], width_pt=1.0, dash="dash", head="triangle", tail="triangle", head_size="sm")
    add_textbox(s, tx - 2.2, 15.1, mx - tx + 4.4, 5.0, "Offline eval:\n*e*_{xy}, *U*(*k*=2)", font_pt=7.0, bold=True, text_hex=PAL["vermilion_alert"], line_spacing=1.02)

    add_rect(
        s, x2 + 46.4, 14.8, 14.4, 11.2,
        fill_hex=PAL["purple_tint"], line_hex=PAL["purple_filter"], line_pt=0.75,
        text="Alarm\ngate &\nlock", font_pt=7.2, bold=True, text_hex=PAL["purple_filter"], radius=0.14,
    )

    add_line(s, x2 + 32.8, 27.4, x2 + 32.8, 31.2, color_hex=PAL["blue_metrology"], width_pt=1.15, head="triangle", head_size="sm")

    add_rect(
        s, x2 + 4.4, 31.5, 56.8, 10.6,
        fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=1.05,
        text="Sequential Corridor Testing\nAlarm-gated *e*-process + select next view", font_pt=7.8, bold=True, text_hex=PAL["ink_dark"], radius=0.12,
    )

    chip_w, chip_h = 16.8, 8.4
    chip_y = 46.4
    chips = [
        ("Reobserve", x2 + 4.4, PAL["purple_tint"], PAL["purple_filter"]),
        ("Grasp", x2 + 24.4, PAL["teal_tint"], PAL["teal_fresh"]),
        ("Clear", x2 + 44.4, PAL["vermilion_tint"], PAL["vermilion_alert"]),
    ]
    for label, cx_box, cf, cb in chips:
        mid_x = cx_box + chip_w / 2
        add_polyline(s, [(x2 + 32.8, 42.1), (x2 + 32.8, 44.1), (mid_x, 44.1), (mid_x, chip_y - 0.3)], color_hex=cb, width_pt=0.95, head="triangle", head_size="sm")
        add_rect(s, cx_box, chip_y, chip_w, chip_h, fill_hex=cf, line_hex=cb, line_pt=0.9, text=label, font_pt=7.8, bold=True, text_hex=cb, radius=0.16)

    # Short reobserve loop back to top registration card
    add_polyline(
        s,
        [(x2 + 4.4, chip_y + chip_h / 2), (x2 + 1.6, chip_y + chip_h / 2), (x2 + 1.6, 18.6), (x2 + 3.2, 18.6)],
        color_hex=PAL["purple_filter"], width_pt=0.95, dash="dash", head="triangle", head_size="sm",
    )

    add_rect(
        s, x2 + 3.4, 58.2, 58.8, 9.6,
        fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=0.75,
        text="Test blockage after alarm &\nclear occluded paths in simulation", font_pt=7.6, bold=True, text_hex=PAL["blue_metrology"], radius=0.14,
    )

    # ---------------- COL 3: REVALIDATE ----------------
    x3 = 125.5
    add_rect(
        s, x3 + 2.8, 9.4, 46.9, 10.0,
        fill_hex=PAL["vermilion_tint"], line_hex=PAL["vermilion_alert"], line_pt=0.85,
        text="Physical displacement\nAdvances epoch (*e*_{m} → *e*_{m} + 1)", font_pt=7.5, bold=True, text_hex=PAL["ink_dark"], radius=0.12,
    )
    add_line(s, x3 + 26.25, 19.4, x3 + 26.25, 23.0, color_hex=PAL["vermilion_alert"], width_pt=1.0, head="triangle", head_size="sm")

    add_rect(s, x3 + 2.8, 23.3, 46.9, 32.7, fill_hex="#FFFFFF", line_hex=PAL["teal_fresh"], line_pt=0.95, rounded=True, radius=0.08)
    add_textbox(s, x3 + 3.6, 23.8, 45.3, 4.4, "Atomic Arrival Gate", font_pt=8.1, bold=True, text_hex=PAL["teal_fresh"])
    add_textbox(s, x3 + 3.6, 27.6, 45.3, 3.8, "Check epoch, cert & lock", font_pt=7.0, italic=True, text_hex=PAL["ink_muted"])

    gx = x3 + 29.4
    add_line(s, gx, 31.8, gx, 54.4, color_hex=PAL["ink_dark"], width_pt=1.15, dash="dot")

    # Lane 1: Stale
    y_stale = 38.0
    add_textbox(s, x3 + 3.8, 32.6, 25.0, 4.4, "Stale (*e*_{cmd} < *e*_{m})", font_pt=7.2, bold=True, text_hex=PAL["vermilion_alert"], align=PP_ALIGN.LEFT)
    add_line(s, x3 + 4.6, y_stale, gx - 1.6, y_stale, color_hex=PAL["vermilion_alert"], width_pt=1.25, dash="dash", head="triangle", head_size="sm")
    add_cross(s, gx, y_stale, 2.0, PAL["vermilion_alert"], width_pt=1.6)
    add_rect(
        s, gx + 3.0, y_stale - 3.3, 15.6, 6.6,
        fill_hex=PAL["vermilion_tint"], line_hex=PAL["vermilion_alert"], line_pt=0.85,
        text="Reject", font_pt=7.6, bold=True, text_hex=PAL["vermilion_alert"], radius=0.18,
    )

    # Lane 2: Fresh
    y_fresh = 49.4
    add_textbox(s, x3 + 3.8, 44.0, 25.0, 4.4, "Fresh (*e*_{cmd} = *e*_{m})", font_pt=7.2, bold=True, text_hex=PAL["teal_fresh"], align=PP_ALIGN.LEFT)
    add_line(s, x3 + 4.6, y_fresh, gx + 2.6, y_fresh, color_hex=PAL["teal_fresh"], width_pt=1.35, head="triangle", head_size="sm")
    add_oval(s, gx, y_fresh, 2.8, 2.8, fill_hex=PAL["teal_fresh"], line_hex=PAL["ink_dark"], line_pt=0.75)
    add_rect(
        s, gx + 3.0, y_fresh - 3.3, 15.6, 6.6,
        fill_hex=PAL["teal_tint"], line_hex=PAL["teal_fresh"], line_pt=0.85,
        text="Start", font_pt=7.6, bold=True, text_hex=PAL["teal_fresh"], radius=0.18,
    )

    add_rect(
        s, x3 + 2.8, 58.2, 46.9, 9.6,
        fill_hex="#FFFFFF", line_hex=PAL["teal_fresh"], line_pt=0.75,
        text="Zero stale physical starts\nunder simulated async delay", font_pt=7.6, bold=True, text_hex=PAL["teal_fresh"], radius=0.14,
    )

    save_clean_pptx(prs, out_pptx)


# =============================================================================
# 2. FIG. 2: SYSTEM ARCHITECTURE (180 x 68 mm) — cvpr:pipeline-4stage Option A
# =============================================================================
def build_fig2_architecture(out_pptx: Path) -> None:
    prs, s = new_pres(180.0, 68.0)

    stages = [
        ("1. Sensing & Registration", 1.5, 38.5, PAL["bg_studio"], PAL["border_neutral"]),
        ("2. Certification & Active View", 43.2, 49.5, PAL["blue_tint"], PAL["blue_metrology"]),
        ("3. Clearing & Fleet Dispatch", 95.9, 45.5, PAL["gold_tint"], PAL["gold_accent"]),
        ("4. Atomic Arrival Gate", 144.6, 33.9, PAL["teal_tint"], PAL["teal_fresh"]),
    ]

    for title, x, w, fill_c, border_c in stages:
        add_textbox(s, x, 0.5, w, 5.0, title, font_pt=8.8, bold=True, italic=True, text_hex=PAL["ink_dark"])
        add_rect(s, x, 5.8, w, 46.6, fill_hex=fill_c, line_hex=border_c, line_pt=0.85, dash="dash", rounded=True, radius=0.05)

    # -------- Stage 1: Sensing & Registration --------
    x1 = 1.5
    add_rect(s, x1 + 2.2, 7.5, 16.2, 6.6, fill_hex="#FFFFFF", line_hex=PAL["slate_baseline"], line_pt=0.8, text="Depth\nImage", font_pt=7.3, bold=True, radius=0.14)
    add_rect(s, x1 + 20.1, 7.5, 16.2, 6.6, fill_hex="#FFFFFF", line_hex=PAL["slate_baseline"], line_pt=0.8, text="Semantic\nMask", font_pt=7.3, bold=True, radius=0.14)
    add_line(s, x1 + 10.3, 14.1, x1 + 15.0, 16.7, color_hex=PAL["slate_baseline"], width_pt=0.85, head="triangle", head_size="sm")
    add_line(s, x1 + 28.2, 14.1, x1 + 23.5, 16.7, color_hex=PAL["slate_baseline"], width_pt=0.85, head="triangle", head_size="sm")

    add_rect(s, x1 + 2.3, 17.0, 33.9, 6.8, fill_hex=PAL["purple_tint"], line_hex=PAL["purple_filter"], line_pt=0.85, text="3×3 Majority Filter\n(surface denoising)", font_pt=7.2, bold=True, text_hex=PAL["purple_filter"], radius=0.14)
    add_line(s, x1 + 19.25, 23.8, x1 + 19.25, 26.4, color_hex=PAL["ink_dark"], width_pt=0.95, head="triangle", head_size="sm")

    add_rect(s, x1 + 2.3, 26.7, 33.9, 10.6, fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=0.95, text="Disagreement Alarm &\nAnchor Pose Lock\n(RobustPose on alarm)", font_pt=7.2, bold=True, text_hex=PAL["ink_dark"], radius=0.12)

    # Offline evaluation side-branch (explicitly dashed, no ground truth feedback)
    add_line(s, x1 + 19.25, 37.3, x1 + 19.25, 40.8, color_hex=PAL["ink_muted"], width_pt=0.8, dash="dot", head="triangle", head_size="sm")
    add_rect(s, x1 + 2.3, 41.1, 33.9, 9.6, fill_hex="#FFFFFF", line_hex=PAL["border_neutral"], line_pt=0.75, dash="dash", text="Offline eval (no ref. feed)\nError *e*_{xy} & budget *U*(*k*=2)", font_pt=6.8, italic=True, text_hex=PAL["ink_muted"], radius=0.12)

    # -------- Stage 2: Certification & Active View (Clean true branching, zero line-through-text!) --------
    x2 = 43.2
    # Two clean horizontal rails above white pill badges, dropping cleanly into Unalarmed & Alarmed boxes!
    add_polyline(s, [(x1 + 36.2, 30.2), (41.4, 30.2), (41.4, 11.4), (x2 + 12.9, 11.4), (x2 + 12.9, 13.0)], color_hex=PAL["slate_baseline"], width_pt=0.95, head="triangle", head_size="sm")
    add_polyline(s, [(x1 + 36.2, 33.2), (42.3, 33.2), (42.3, 7.6), (x2 + 36.7, 7.6), (x2 + 36.7, 13.0)], color_hex=PAL["vermilion_alert"], width_pt=1.0, dash="dash", head="triangle", head_size="sm")
    add_textbox(s, x2 + 1.6, 8.2, 17.5, 3.0, "No alarm", font_pt=6.7, italic=True, text_hex=PAL["slate_baseline"], align=PP_ALIGN.LEFT, fill_hex=PAL["blue_tint"])
    add_textbox(s, x2 + 22.8, 8.2, 24.5, 3.0, "Alarm → lock + LR", font_pt=6.7, italic=True, text_hex=PAL["vermilion_alert"], align=PP_ALIGN.CENTER, fill_hex=PAL["blue_tint"])

    add_rect(s, x2 + 2.4, 13.2, 21.0, 10.6, fill_hex="#FFFFFF", line_hex=PAL["slate_baseline"], line_pt=0.85, text="Unalarmed path\nDirect geometric\ncorridor belief", font_pt=6.9, text_hex=PAL["ink_dark"], radius=0.12)
    add_rect(s, x2 + 26.2, 13.2, 21.0, 10.6, fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=1.0, text="Alarmed path\nFixed-lock LR\n*e*-process (α_{cert})", font_pt=6.9, bold=True, text_hex=PAL["blue_metrology"], radius=0.12)

    add_line(s, x2 + 12.9, 23.8, x2 + 12.9, 27.1, color_hex=PAL["slate_baseline"], width_pt=0.9, head="triangle", head_size="sm")
    add_line(s, x2 + 36.7, 23.8, x2 + 36.7, 27.1, color_hex=PAL["blue_metrology"], width_pt=0.95, head="triangle", head_size="sm")

    add_rect(
        s, x2 + 2.4, 27.4, 44.8, 9.0,
        fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=1.05,
        text="Corridor State Verdict\nCertified Free | Blocked | Undecided",
        font_pt=7.0, bold=True, text_hex=PAL["ink_dark"], radius=0.12,
    )

    add_line(s, x2 + 24.75, 36.4, x2 + 24.75, 40.2, color_hex=PAL["purple_filter"], width_pt=1.0, dash="dash", head="triangle", head_size="sm")
    add_textbox(s, x2 + 25.6, 36.6, 19.0, 3.4, "Undecided", font_pt=6.8, italic=True, text_hex=PAL["purple_filter"], align=PP_ALIGN.LEFT)
    add_rect(s, x2 + 4.6, 40.5, 40.3, 10.2, fill_hex=PAL["purple_tint"], line_hex=PAL["purple_filter"], line_pt=0.9, text="CDG Active View Selection\n(Submodular info gain + cost)", font_pt=7.2, bold=True, text_hex=PAL["purple_filter"], radius=0.12)

    # Stage 2 -> Stage 3 split connectors
    add_polyline(s, [(x2 + 47.2, 30.2), (94.3, 30.2), (94.3, 17.8), (98.0, 17.8)], color_hex=PAL["ink_dark"], width_pt=1.05, head="triangle", head_size="sm")
    add_polyline(s, [(x2 + 47.2, 33.4), (94.3, 33.4), (94.3, 40.4), (98.0, 40.4)], color_hex=PAL["blue_metrology"], width_pt=1.15, head="triangle", head_size="sm")

    # -------- Stage 3: Clearing & Fleet Dispatch --------
    x3 = 95.9
    add_rect(s, x3 + 2.3, 7.6, 40.9, 20.2, fill_hex="#FFFFFF", line_hex=PAL["vermilion_alert"], line_pt=0.95, rounded=True, radius=0.10)
    add_rect(s, x3 + 3.5, 8.6, 32.5, 4.4, fill_hex=PAL["vermilion_tint"], line_hex=None, text="Single-bay clearing mode", font_pt=6.8, bold=True, text_hex=PAL["vermilion_alert"], radius=0.25)
    add_textbox(s, x3 + 2.8, 13.4, 39.9, 13.8, "Dep-DAG 2-Step Clearing\nPush *O*_{1} → Reobserve →\nRebind & Push *O*_{2} → Grasp", font_pt=7.2, bold=True, text_hex=PAL["ink_dark"])

    add_rect(s, x3 + 2.3, 30.2, 40.9, 20.4, fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=0.95, rounded=True, radius=0.10)
    add_rect(s, x3 + 3.5, 31.2, 32.5, 4.4, fill_hex=PAL["blue_tint"], line_hex=None, text="Multi-robot fleet mode", font_pt=6.8, bold=True, text_hex=PAL["blue_metrology"], radius=0.25)
    add_textbox(s, x3 + 2.8, 36.0, 39.9, 13.8, "PipeMatch Assignment\nSingle-bay primitives;\ndispatch (*m*, *e*_{cmd}, cert)", font_pt=7.2, bold=True, text_hex=PAL["ink_dark"])

    # ONLY Fleet branch -> Stage 4, routed at x=140.5 -> up to y=24.9 -> straight into Atomic 3-Way Gate!
    # Single-bay red displacement drop runs cleanly at x=143.0 with an explicit opaque white bridge mask under the teal horizontal line!
    y_r2 = 64.6
    add_polyline(
        s,
        [(x3 + 43.2, 17.8), (143.0, 17.8), (143.0, y_r2)],
        color_hex=PAL["vermilion_alert"], width_pt=0.95, head=None,
    )
    # Explicit white schematic over-bridge gap at (143.0, 24.9) so crossing never reads as a junction in grayscale!
    add_rect(s, 141.9, 23.6, 2.2, 2.6, fill_hex="#FFFFFF", line_hex=None, rounded=False)
    add_polyline(
        s,
        [(x3 + 43.2, 40.4), (140.5, 40.4), (140.5, 24.9), (146.6, 24.9)],
        color_hex=PAL["teal_fresh"], width_pt=1.25, head="triangle", head_size="med",
    )

    # -------- Stage 4: Atomic Arrival Gate --------
    x4 = 144.6
    add_rect(s, x4 + 2.2, 7.6, 29.5, 5.2, fill_hex="#FFFFFF", line_hex=PAL["teal_fresh"], line_pt=0.75, text="Fleet arrival check", font_pt=7.2, bold=True, text_hex=PAL["teal_fresh"], radius=0.18)

    add_rect(
        s, x4 + 2.2, 14.6, 29.5, 20.6,
        fill_hex="#FFFFFF", line_hex=PAL["teal_fresh"], line_pt=1.1,
        text="Atomic 3-Way Gate\n1. *e*_{cmd} = *e*_{m}\n2. Cert valid\n3. Exclusive lock",
        font_pt=7.3, bold=True, text_hex=PAL["ink_dark"], align=PP_ALIGN.LEFT, margin_lr_mm=2.0, radius=0.10,
    )

    add_line(s, x4 + 9.45, 35.2, x4 + 9.45, 40.8, color_hex=PAL["teal_fresh"], width_pt=1.05, head="triangle", head_size="sm")
    add_line(s, x4 + 24.8, 35.2, x4 + 24.8, 40.8, color_hex=PAL["vermilion_alert"], width_pt=0.95, dash="dash", head="triangle", head_size="sm")

    add_rect(s, x4 + 2.2, 41.2, 14.5, 9.4, fill_hex=PAL["teal_soft"], line_hex=PAL["teal_fresh"], line_pt=0.9, text="Start\nExecute", font_pt=7.2, bold=True, text_hex=PAL["ink_dark"], radius=0.14)
    add_rect(s, x4 + 18.0, 41.2, 13.7, 9.4, fill_hex=PAL["vermilion_tint"], line_hex=PAL["vermilion_alert"], line_pt=0.85, dash="dash", text="Reject &\nRe-plan", font_pt=7.1, bold=True, text_hex=PAL["vermilion_alert"], radius=0.14)

    # -------- Bottom Dual Feedback Rails (y=53.5..67.2) --------
    y_r1 = 58.0
    add_polyline(
        s,
        [(x2 + 24.75, 50.7), (x2 + 24.75, y_r1), (x1 + 10.3, y_r1), (x1 + 10.3, 52.8)],
        color_hex=PAL["purple_filter"], width_pt=1.05, dash="dash", head="triangle", head_size="sm",
    )
    add_textbox(s, 31.5, 53.6, 36.5, 3.8, "Next view (CDG sensing)", font_pt=7.1, bold=True, text_hex=PAL["purple_filter"])

    add_polyline(
        s,
        [(x4 + 9.45, 50.6), (x4 + 9.45, y_r2), (x1 + 28.2, y_r2), (x1 + 28.2, 52.8)],
        color_hex=PAL["vermilion_alert"], width_pt=1.15, head="triangle", head_size="sm",
    )
    add_oval(s, 143.0, y_r2, 1.8, 1.8, fill_hex=PAL["vermilion_alert"], line_hex=None)
    add_textbox(s, 45.0, 60.0, 108.0, 4.0, "Physical displacement (clear / pick) → *e*_{m} + 1 & belief reset", font_pt=7.2, bold=True, text_hex=PAL["vermilion_alert"])

    save_clean_pptx(prs, out_pptx)


# =============================================================================
# 3. FIG. 4: ASYNC ARRIVAL GATE & DIRECT FRONTIER (180 x 56 mm) — Option A
# =============================================================================
def build_fig4_async(out_pptx: Path) -> None:
    prs, s = new_pres(180.0, 56.0)

    xa, wa = 1.5, 103.5
    xb, wb = 109.0, 69.5

    add_textbox(s, xa, 0.6, wa, 5.0, "(a) *Arrival-gate race across physical epoch increment* (Schematic)", font_pt=8.4, bold=True, text_hex=PAL["ink_dark"], align=PP_ALIGN.LEFT)
    add_textbox(s, xb, 0.6, wb, 5.0, "(b) *Direct bound vs. cascaded reach*", font_pt=8.4, bold=True, text_hex=PAL["ink_dark"], align=PP_ALIGN.LEFT)

    add_rect(s, xa, 5.8, wa, 48.8, fill_hex=PAL["bg_studio"], line_hex=PAL["border_neutral"], line_pt=0.8, dash="dash", rounded=True, radius=0.04)
    add_rect(s, xb, 5.8, wb, 48.8, fill_hex=PAL["bg_studio"], line_hex=PAL["border_neutral"], line_pt=0.8, dash="dash", rounded=True, radius=0.04)

    # ==================== PANEL (a) ====================
    y_bay = 15.8
    y_rob = 38.2
    t0, t1 = xa + 17.5, xa + 101.0

    add_rect(s, xa + 2.0, y_bay - 3.8, 14.0, 7.6, fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=0.85, text="Bay *m*\n(state)", font_pt=7.3, bold=True, text_hex=PAL["blue_metrology"], radius=0.14)
    add_rect(s, xa + 2.0, y_rob - 3.8, 14.0, 7.6, fill_hex="#FFFFFF", line_hex=PAL["slate_baseline"], line_pt=0.85, text="Robot *r*\n(cmd)", font_pt=7.3, bold=True, text_hex=PAL["ink_dark"], radius=0.14)

    add_line(s, t0, y_bay, t1, y_bay, color_hex=PAL["ink_dark"], width_pt=1.05, head="triangle", head_size="sm")
    add_line(s, t0, y_rob, t1, y_rob, color_hex=PAL["ink_dark"], width_pt=1.05, head="triangle", head_size="sm")
    add_textbox(s, t1 - 21.0, y_rob + 1.0, 21.0, 3.5, "Event order →", font_pt=6.8, italic=True, text_hex=PAL["ink_muted"], align=PP_ALIGN.RIGHT)

    x_disp = xa + 41.2
    add_rect(s, t0 + 1.2, y_bay - 3.2, 21.0, 6.4, fill_hex=PAL["blue_tint"], line_hex=PAL["blue_metrology"], line_pt=0.85, text="Epoch *e*_{m} = *k*", font_pt=7.4, bold=True, text_hex=PAL["blue_metrology"], radius=0.12)
    add_rect(s, x_disp + 1.8, y_bay - 3.2, 39.3, 6.4, fill_hex=PAL["teal_tint"], line_hex=PAL["teal_fresh"], line_pt=0.85, text="Epoch *e*_{m} = *k* + 1", font_pt=7.4, bold=True, text_hex=PAL["teal_fresh"], radius=0.12)
    add_rect(s, x_disp + 43.0, y_bay - 3.2, 14.5, 6.4, fill_hex=PAL["teal_soft"], line_hex=PAL["teal_fresh"], line_pt=0.95, text="Active\nlock", font_pt=7.0, bold=True, text_hex=PAL["ink_dark"], radius=0.12)

    # Displacement vertical event bar
    add_line(s, x_disp, 11.2, x_disp, y_rob - 1.5, color_hex=PAL["vermilion_alert"], width_pt=1.1, dash="dot")
    add_rect(s, x_disp - 15.8, 6.8, 31.6, 4.4, fill_hex=PAL["vermilion_tint"], line_hex=PAL["vermilion_alert"], line_pt=0.75, text="Displacement: *e*_{m} ← *k* + 1", font_pt=6.8, bold=True, text_hex=PAL["vermilion_alert"], radius=0.22)

    # Event 1: Stale cmd (clean separation: cross 0.7 mm below epoch box; Reject box 2.5 mm clear right of red arrow!)
    x_cmd1 = xa + 22.5
    x_arr1 = xa + 50.5
    y_cross = 21.7
    add_oval(s, x_cmd1, y_rob, 2.4, 2.4, fill_hex=PAL["vermilion_alert"], line_hex=PAL["ink_dark"], line_pt=0.7)
    add_textbox(s, x_cmd1 - 6.0, y_rob + 1.1, 28.0, 3.6, "Dispatch (*e*_{cmd} = *k*)", font_pt=6.9, bold=True, text_hex=PAL["vermilion_alert"], align=PP_ALIGN.LEFT)

    add_line(s, x_cmd1 + 0.8, y_rob - 1.2, x_arr1 - 1.4, y_cross + 0.9, color_hex=PAL["vermilion_alert"], width_pt=1.25, dash="dash", head="triangle", head_size="sm")
    add_textbox(s, xa + 18.2, 22.8, 17.5, 6.4, "In-flight\n(stale)", font_pt=6.8, italic=True, text_hex=PAL["vermilion_alert"], align=PP_ALIGN.CENTER)

    add_cross(s, x_arr1, y_cross, 1.85, PAL["vermilion_alert"], width_pt=1.6)
    add_rect(s, xa + 47.6, 24.8, 19.2, 7.8, fill_hex=PAL["vermilion_tint"], line_hex=PAL["vermilion_alert"], line_pt=0.8, text="Reject at gate\n(*e*_{cmd} ≠ *e*_{m})", font_pt=6.8, bold=True, text_hex=PAL["vermilion_alert"], radius=0.14)

    # Event 2: Fresh re-dispatch (green arrow > 2.2 mm clear LEFT of Accept box & > 4 mm clear RIGHT of Reject box!)
    x_cmd2 = xa + 70.8
    x_arr2 = x_disp + 42.6
    y_ok = 21.4
    add_oval(s, x_cmd2, y_rob, 2.4, 2.4, fill_hex=PAL["teal_fresh"], line_hex=PAL["ink_dark"], line_pt=0.7)
    add_textbox(s, x_cmd2 - 12.5, y_rob + 1.1, 26.0, 3.6, "Re-dispatch (*k* + 1)", font_pt=6.9, bold=True, text_hex=PAL["teal_fresh"], align=PP_ALIGN.CENTER)

    add_line(s, x_cmd2 + 0.8, y_rob - 1.2, x_arr2 - 1.1, y_ok + 1.2, color_hex=PAL["teal_fresh"], width_pt=1.35, head="triangle", head_size="sm")
    add_oval(s, x_arr2, y_ok, 2.8, 2.8, fill_hex=PAL["teal_fresh"], line_hex=PAL["ink_dark"], line_pt=0.8)
    add_rect(s, xa + 84.4, 24.8, 16.8, 7.8, fill_hex=PAL["teal_tint"], line_hex=PAL["teal_fresh"], line_pt=0.85, text="Accept &\nStart", font_pt=7.0, bold=True, text_hex=PAL["teal_fresh"], radius=0.14)

    # Atomic 3-condition footer (single crisp centered line!)
    add_rect(
        s, xa + 2.0, 45.4, wa - 4.0, 7.2,
        fill_hex="#FFFFFF", line_hex=PAL["teal_fresh"], line_pt=0.9,
        text="Atomic arrival check:  (1) *e*_{cmd} = *e*_{m}   AND   (2) cert valid   AND   (3) exclusive lock",
        font_pt=6.8, bold=True, text_hex=PAL["ink_dark"], radius=0.16,
    )

    # ==================== PANEL (b) ====================
    add_rect(
        s, xb + 22.8, 7.5, 44.8, 38.8,
        fill_hex="#FFFFFF", line_hex=PAL["purple_filter"], line_pt=0.85, dash="dot",
        rounded=True, radius=0.06,
    )
    add_textbox(s, xb + 23.0, 8.0, 44.4, 4.2, "Cascaded reach (ex.: 6; not bounded by κ_{max})", font_pt=6.5, italic=True, text_hex=PAL["purple_filter"])

    add_rect(
        s, xb + 25.4, 12.8, 17.6, 27.6,
        fill_hex=PAL["blue_tint"], line_hex=PAL["blue_metrology"], line_pt=0.9, dash="dash",
        rounded=True, radius=0.08,
    )
    add_textbox(s, xb + 23.4, 41.0, 21.8, 4.2, "Direct ≤ κ_{max} = 3", font_pt=6.9, bold=True, text_hex=PAL["blue_metrology"])

    sx, sy = xb + 2.4, 21.4
    add_rect(
        s, sx, sy, 17.2, 10.8,
        fill_hex=PAL["vermilion_tint"], line_hex=PAL["vermilion_alert"], line_pt=0.95,
        text="Source\nbay update\n(*e*_{m} + 1)", font_pt=7.0, bold=True, text_hex=PAL["vermilion_alert"], radius=0.14,
    )

    dx_node = xb + 34.2
    ys_dir = [17.4, 26.6, 35.8]
    for i, yn in enumerate(ys_dir, start=1):
        add_line(s, sx + 17.2, sy + 5.4, dx_node - 3.6, yn, color_hex=PAL["blue_metrology"], width_pt=1.2, head="triangle", head_size="sm")
        add_oval(s, dx_node, yn, 6.8, 6.8, fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=1.0, text=f"*r*_{{{i}}}", font_pt=7.5, bold=True, text_hex=PAL["blue_metrology"])

    cx_node = xb + 56.8
    ys_cas = [17.4, 26.6, 35.8]
    for i_d, i_c in [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]:
        add_line(s, dx_node + 3.5, ys_dir[i_d], cx_node - 3.8, ys_cas[i_c], color_hex=PAL["purple_filter"], width_pt=0.95, dash="dash", head="triangle", head_size="sm")
    for i, yn in enumerate(ys_cas, start=4):
        add_rect(s, cx_node - 3.5, yn - 3.2, 7.0, 6.4, fill_hex=PAL["purple_tint"], line_hex=PAL["purple_filter"], line_pt=0.9, text=f"*r*_{{{i}}}", font_pt=7.5, bold=True, text_hex=PAL["purple_filter"], radius=0.14)

    ly = 50.6
    add_line(s, xb + 3.0, ly, xb + 10.0, ly, color_hex=PAL["blue_metrology"], width_pt=1.2, head="triangle", head_size="sm")
    add_oval(s, xb + 12.6, ly, 3.0, 3.0, fill_hex="#FFFFFF", line_hex=PAL["blue_metrology"], line_pt=0.9)
    add_textbox(s, xb + 14.8, ly - 2.1, 20.5, 4.2, "Direct repair", font_pt=6.9, bold=True, text_hex=PAL["blue_metrology"], align=PP_ALIGN.LEFT)

    add_line(s, xb + 36.8, ly, xb + 43.8, ly, color_hex=PAL["purple_filter"], width_pt=1.0, dash="dash", head="triangle", head_size="sm")
    add_rect(s, xb + 45.2, ly - 1.5, 3.0, 3.0, fill_hex=PAL["purple_tint"], line_hex=PAL["purple_filter"], line_pt=0.85, rounded=True, radius=0.18)
    add_textbox(s, xb + 49.0, ly - 2.1, 19.5, 4.2, "Cascaded", font_pt=6.9, bold=True, text_hex=PAL["purple_filter"], align=PP_ALIGN.LEFT)

    save_clean_pptx(prs, out_pptx)


def export_and_preview(pptx_path: Path) -> None:
    """Export PPTX to PDF using temporary fontconfig so LibreOffice embeds genuine Times New Roman."""
    with tempfile.TemporaryDirectory() as td:
        fc = Path(td) / "fonts.conf"
        fc.write_text(
            '<?xml version="1.0"?>'
            '<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">'
            '<fontconfig><dir>/System/Library/Fonts/Supplemental</dir></fontconfig>',
            encoding="utf-8",
        )
        env = dict(os.environ, FONTCONFIG_FILE=str(fc))
        subprocess.run(
            ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(pptx_path.parent), str(pptx_path)],
            check=True,
            env=env,
        )
    pdf_path = pptx_path.with_suffix(".pdf")
    png_prefix = pptx_path.parent / f"{pptx_path.stem}_preview"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "600", "-singlefile", str(pdf_path), str(png_prefix)],
        check=True,
    )
    from PIL import Image

    rgb_png = pptx_path.parent / f"{pptx_path.stem}_preview.png"
    gray_png = pptx_path.parent / f"{pptx_path.stem}_preview_gray.png"
    Image.open(rgb_png).convert("L").save(gray_png)
    if pptx_path.stem == "graphical_abstract":
        Image.open(rgb_png).save(pptx_path.parent / "graphical_abstract.png", dpi=(600, 600))


def main() -> None:
    targets = [
        (OUT_DIR / "graphical_abstract.pptx", build_graphical_abstract),
        (OUT_DIR / "fig2_system_architecture.pptx", build_fig2_architecture),
        (OUT_DIR / "fig4_async_arrival_and_frontier.pptx", build_fig4_async),
    ]
    for path, fn in targets:
        fn(path)
        export_and_preview(path)
        print(f"BUILT & EXPORTED: {path.name} -> {path.with_suffix('.pdf').name}")


if __name__ == "__main__":
    main()
