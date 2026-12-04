"""Word (.docx) version of the IEEE paper, built from the same content as build_ieee.py.

    .venv/bin/python report/ieee/build_ieee_docx.py   -> report/ieee/RL_Project_IEEE.docx

The content section of build_ieee.py (abstract → references) is executed with lightweight stand-ins for the
reportlab layout calls, so text, numbers, tables and figures are identical to the PDF. Layout follows the IEEE
conference Word template: US Letter, Times New Roman 10 pt, single-column title block, two-column body,
full-width figures in their own single-column section.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from PIL import Image as PILImage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results"
FIGS = HERE / "figs"
SRC = HERE / "build_ieee.py"
OUT = HERE / "RL_Project_IEEE.docx"
FONT = "Times New Roman"
CW = 3.5
FW = 7.25

# ------------------------------------------------------------------ markers produced by the content code
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]
counters = {"fig": 0, "tab": 0, "eq": 0, "sec": 0, "sub": 0}


class PStyle:
    def __init__(self, name, parent=None, **kw):
        self.name = name
        self.parent = parent
        self.kw = kw

    def base(self):
        return self.parent.base() if self.parent is not None else self.name


S = {k: PStyle(k) for k in ("body", "body0", "h1", "h2", "abs", "cap", "tcap", "cell", "cellc", "eq", "eqn", "ref",
                            "title", "auth", "authi")}


class Para:
    def __init__(self, text, style="body"):
        self.text = text
        self.style = style.name if isinstance(style, PStyle) else style
        self.base = style.base() if isinstance(style, PStyle) else style
        self.indent = isinstance(style, PStyle) and "leftIndent" in style.kw


class Heading:
    def __init__(self, text, level):
        self.text, self.level = text, level


class Eq:
    def __init__(self, text, num):
        self.text, self.num = text, num


class Fig:
    def __init__(self, path, caption, span=False):
        self.path, self.caption, self.span = path, caption, span


class Tab:
    def __init__(self, num, caption, rows, widths, center_from):
        self.num, self.caption, self.rows, self.widths, self.center_from = num, caption, rows, widths, center_from


class Alg:
    def __init__(self, lines):
        self.lines = lines

    def setStyle(self, *a, **k):  # noqa: N802
        pass


def Paragraph(text, style=None):  # noqa: N802
    return Para(text, style or S["body"])


ParagraphStyle = PStyle


def p(t, st="body"):
    return Para(t, S[st])


def sec(title):
    counters["sec"] += 1
    counters["sub"] = 0
    return [Heading(f"{ROMAN[counters['sec'] - 1]}. {title.upper()}", 1)]


def sub(title):
    counters["sub"] += 1
    return [Heading(f"{chr(64 + counters['sub'])}. {title}", 2)]


def eq(text):
    counters["eq"] += 1
    return Eq(text, counters["eq"])


def fig(name, caption, width=None):
    counters["fig"] += 1
    return Fig(FIGS / name, f"Fig. {counters['fig']}. {caption}")


def SpanFigure(name, caption):  # noqa: N802
    counters["fig"] += 1
    return Fig(FIGS / name, f"Fig. {counters['fig']}. {caption}", span=True)


def table(caption, rows, widths, center_from=1):
    counters["tab"] += 1
    return Tab(ROMAN[counters["tab"] - 1], caption, rows, widths, center_from)


def Table(rows, colWidths=None):  # noqa: N802  (only used for Algorithm 1 in the content)
    return Alg([r[0].text for r in rows])


def TableStyle(*a, **k):  # noqa: N802
    return None


class _Null:
    def __init__(self, *a, **k):
        pass

    def setStyle(self, *a, **k):  # noqa: N802
        pass


def Float(items):  # noqa: N802
    return [x for x in items if not isinstance(x, _Null)]


Spacer = CondPageBreak = KeepTogether = _Null
inch = 72


class colors:  # noqa: N801  (stand-in for reportlab.lib.colors)
    black = white = None


# ------------------------------------------------------------------ run the content section of build_ieee.py
src = SRC.read_text()
head_src = src[src.index("# ------------------------------------------------------------ data for tables"):
               src.index("# ------------------------------------------------------------ abstract")]
body_src = src[src.index("# ------------------------------------------------------------ abstract"):src.index("doc = Paper(")]
meta = dict(re.findall(r'^(TITLE|AFF|AUTHORS) = (.+?)(?=^\w)', src, re.S | re.M))
ns = dict(globals())
for k in ("TITLE", "AFF", "AUTHORS"):
    exec(f"{k} = {meta[k].strip()}", ns)
exec(head_src, ns)
exec(body_src, ns)
items = ns["story"]
TITLE, AUTHORS = ns["TITLE"], ns["AUTHORS"]

# ------------------------------------------------------------------ inline markup -> runs
TOKEN = re.compile(r"(</?(?:i|b|sub|super)>)")


def add_runs(par, text, size=10, bold=False, italic=False):
    state = {"i": italic, "b": bold, "sub": False, "super": False}
    for tok in TOKEN.split(text):
        if not tok:
            continue
        m = re.fullmatch(r"<(/?)(i|b|sub|super)>", tok)
        if m:
            state[m.group(2)] = m.group(1) == ""
            continue
        t = html.unescape(tok.replace("&nbsp;", " "))
        r = par.add_run(t)
        f = r.font
        f.name = FONT
        r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
        f.size = Pt(size)
        f.bold = state["b"] or None
        f.italic = state["i"] or None
        if state["sub"]:
            f.subscript = True
        if state["super"]:
            f.superscript = True
    return par


def fmt(par, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0, first=0.0, left=0.0, line=None, keep=False):
    pf = par.paragraph_format
    pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.first_line_indent = Inches(first) if first else None
    pf.left_indent = Inches(left) if left else None
    if line:
        pf.line_spacing = Pt(line)
    pf.keep_with_next = keep
    return par


# ------------------------------------------------------------------ document setup
doc = Document()
st = doc.styles["Normal"]
st.font.name = FONT
st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.space_after = Pt(0)
st.paragraph_format.line_spacing = 1.0
for s_ in doc.sections:
    s_.page_width, s_.page_height = Inches(8.5), Inches(11)
    s_.top_margin, s_.bottom_margin = Inches(0.75), Inches(1.0)
    s_.left_margin = s_.right_margin = Inches(0.625)


def set_columns(section, n):
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(0.25 * 1440)))


def new_section(n_cols):
    s_ = doc.add_section(WD_SECTION.CONTINUOUS)
    set_columns(s_, n_cols)
    return s_


TBLPR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize", "tblW",
               "jc", "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook",
               "tblCaption", "tblDescription"]


def tblpr_insert(tblPr, el):
    later = TBLPR_ORDER[TBLPR_ORDER.index(el.tag.split("}")[1]) + 1:]
    for child in tblPr:
        if child.tag.split("}")[1] in later:
            child.addprevious(el)
            return
    tblPr.append(el)


def no_borders(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "nil")
        b.append(e)
    tblpr_insert(tblPr, b)


def cell_border(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for side, sz in (("top", top), ("bottom", bottom)):
        if sz:
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:color"), "000000")
            b.append(e)
    tcPr.append(b)


def cell_margins(tbl, lr=0.03, tb=0.0):
    tblPr = tbl._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for side, v in (("top", tb), ("left", lr), ("bottom", tb), ("right", lr)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), str(int(v * 1440)))
        e.set(qn("w:type"), "dxa")
        m.append(e)
    tblpr_insert(tblPr, m)


# ------------------------------------------------------------------ title block (single column)
set_columns(doc.sections[0], 1)
t = doc.add_paragraph()
add_runs(fmt(t, WD_ALIGN_PARAGRAPH.CENTER, after=10), TITLE, size=22)
at = doc.add_table(rows=1, cols=3)
at.alignment = WD_TABLE_ALIGNMENT.CENTER
at.autofit = False
no_borders(at)
lay = OxmlElement("w:tblLayout")
lay.set(qn("w:type"), "fixed")
tblpr_insert(at._tbl.tblPr, lay)
for cell, (name, extra) in zip(at.rows[0].cells, AUTHORS):
    cell.width = Inches(FW / 3)
    c0 = cell.paragraphs[0]
    add_runs(fmt(c0, WD_ALIGN_PARAGRAPH.CENTER), name, size=10)
    for x in extra:
        add_runs(fmt(cell.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER), x, size=8.5, italic=True)
fmt(doc.add_paragraph(), after=6)

new_section(2)


# ------------------------------------------------------------------ render content
def render_para(it):
    par = doc.add_paragraph()
    if it.base == "abs":
        add_runs(fmt(par, after=6), it.text, size=9, bold=True)
    elif it.base == "ref":
        add_runs(fmt(par, after=1, left=0.24, first=-0.24), it.text.replace("  ", "\t"), size=8)
    elif it.indent:  # bullet items
        add_runs(fmt(par, left=0.17, first=-0.11, after=1), it.text)
    elif it.base == "h1":
        add_runs(fmt(par, WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4, keep=True), it.text)
    else:
        add_runs(fmt(par, first=0.0 if it.base == "body0" else 0.14), it.text)


def render_eq(it):
    tbl = doc.add_table(rows=1, cols=2)
    no_borders(tbl)
    cell_margins(tbl, 0, 0.02)
    a, b = tbl.rows[0].cells
    a.width, b.width = Inches(CW - 0.4), Inches(0.4)
    add_runs(fmt(a.paragraphs[0], WD_ALIGN_PARAGRAPH.CENTER), it.text, size=9.6, italic=True)
    add_runs(fmt(b.paragraphs[0], WD_ALIGN_PARAGRAPH.RIGHT), f"({it.num})")


def render_fig(it, width):
    par = fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, before=4, keep=True)
    par.add_run().add_picture(str(it.path), width=Inches(width))
    add_runs(fmt(doc.add_paragraph(), after=8), it.caption, size=8)


def render_tab(it):
    add_runs(fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, before=6, keep=True), f"TABLE {it.num}", size=8)
    add_runs(fmt(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, after=3, keep=True), it.caption, size=8)
    rows = it.rows
    tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    no_borders(tbl)
    cell_margins(tbl, 0.035, 0.01)
    tot = sum(it.widths)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.width = Inches(CW * it.widths[j] / tot)
            par = fmt(c.paragraphs[0], WD_ALIGN_PARAGRAPH.CENTER if j >= it.center_from else WD_ALIGN_PARAGRAPH.LEFT)
            add_runs(par, f"<b>{val}</b>" if i == 0 else str(val), size=7.6)
            cell_border(c, top=8 if i == 0 else None, bottom=(4 if i == 0 else (8 if i == len(rows) - 1 else None)))
    fmt(doc.add_paragraph(), after=4)


def render_alg(it):
    tbl = doc.add_table(rows=len(it.lines), cols=1)
    no_borders(tbl)
    cell_margins(tbl, 0.03, 0.005)
    for i, line in enumerate(it.lines):
        c = tbl.cell(i, 0)
        c.width = Inches(CW)
        add_runs(fmt(c.paragraphs[0], WD_ALIGN_PARAGRAPH.LEFT), line, size=8.6)
        cell_border(c, top=8 if i == 0 else None, bottom=(4 if i == 0 else (8 if i == len(it.lines) - 1 else None)))
    fmt(doc.add_paragraph(), after=4)


def walk(xs):
    for it in xs:
        if isinstance(it, list):
            walk(it)
        elif it is None or isinstance(it, _Null):
            continue
        elif isinstance(it, Heading):
            par = doc.add_paragraph()
            if it.level == 1:
                add_runs(fmt(par, WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4, keep=True), it.text)
            else:
                add_runs(fmt(par, WD_ALIGN_PARAGRAPH.LEFT, before=5, after=2, keep=True), it.text, italic=True)
        elif isinstance(it, Para):
            render_para(it)
        elif isinstance(it, Eq):
            render_eq(it)
        elif isinstance(it, Fig) and it.span:
            new_section(1)
            render_fig(it, FW)
            new_section(2)
        elif isinstance(it, Fig):
            render_fig(it, CW)
        elif isinstance(it, Tab):
            render_tab(it)
        elif isinstance(it, Alg):
            render_alg(it)


walk(items)
for s_ in doc.sections:
    s_.page_width, s_.page_height = Inches(8.5), Inches(11)
    s_.top_margin, s_.bottom_margin = Inches(0.75), Inches(1.0)
    s_.left_margin = s_.right_margin = Inches(0.625)
doc.core_properties.title = TITLE
doc.core_properties.author = ", ".join(a for a, _ in AUTHORS)
zoom = doc.settings.element.find(qn("w:zoom"))
if zoom is not None:
    zoom.set(qn("w:percent"), "100")
doc.save(OUT)
print("wrote", OUT, "| figures", counters["fig"], "tables", counters["tab"], "equations", counters["eq"])
