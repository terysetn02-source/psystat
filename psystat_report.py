"""
psystat_report.py - write analysis results to HTML and Word (.docx).

Results are (title, html) pairs in which charts are embedded as data: images. Qt's own text engine reads the HTML, so an
exported file contains exactly what the results panel shows, and Word receives real, editable tables.
"""
import base64
import html as _html
import io
import re

from PyQt6.QtGui import QFont, QTextCharFormat, QTextCursor, QTextDocument, QTextTable

IMAGE_WIDTH_PX = 640
# On-screen hints that make no sense in a saved report
_SCREEN_ONLY = re.compile(r"(Exploratory Mode\s*—\s*toggle|APA Publication Mode\s*—|Theme changed to|APA Mode is now)")


def image_html(png, alt="Chart"):
    """<img> tag with the PNG embedded."""
    data = base64.b64encode(png).decode("ascii")
    return f'<p><img src="data:image/png;base64,{data}" width="{IMAGE_WIDTH_PX}" alt="{_html.escape(alt, quote=True)}"></p>'


def _document(html):
    doc = QTextDocument()
    doc.setHtml(html)
    block = doc.begin()
    while block.isValid():
        if _SCREEN_ONLY.search(block.text()):
            cursor = QTextCursor(block)
            cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
            cursor.removeSelectedText()
        block = block.next()
    return doc


def body_html(html):
    """The contents of <body> as Qt renders them (styles inlined)."""
    text = _document(html).toHtml()
    m = re.search(r"<body[^>]*>(.*)</body>", text, re.S)
    return m.group(1) if m else text


def write_html(path, sections, css=""):
    parts = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>PsyStat results</title>", css,
             "<style>body{background:#fff;color:#1A1A2E;max-width:1000px;margin:0 auto}img{max-width:100%;height:auto}</style>",
             "</head><body>"]
    for title, html in sections:
        parts.append(f"<section><h1 style='color:#334155;'>{_html.escape(title)}</h1>{body_html(html)}</section><hr>")
    parts.append("</body></html>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))


# ─────────────────────────────────────────────────────────────────────────────
# Word
# ─────────────────────────────────────────────────────────────────────────────
def _iterate(owner):
    """Items (blocks, tables, frames) of a frame, in reading order."""
    it = owner.begin()
    while not it.atEnd():
        yield it.currentFrame() or it.currentBlock()
        it += 1


def _fragments(block):
    it = block.begin()
    while not it.atEnd():
        yield it.fragment()
        it += 1


def _add_block(container, block, size, reuse):
    """One paragraph. `reuse` is an existing empty paragraph (a Word table cell always has one)."""
    from docx.shared import Pt
    fragments = [f for f in _fragments(block) if f.isValid()]
    if not any(f.text().strip() for f in fragments):
        return reuse
    par = reuse if reuse is not None else container.add_paragraph()
    level = block.blockFormat().headingLevel()
    if level and reuse is None:
        par.style = f"Heading {min(level, 4)}"
    par.paragraph_format.space_after = Pt(0 if reuse is not None else 4)
    for f in fragments:
        fmt = f.charFormat()
        if fmt.isImageFormat():
            _add_image(par, fmt.toImageFormat().name())
            continue
        run = par.add_run(f.text().replace("\u2028", "\n").replace("\ufffc", "").replace("📄 ", ""))
        if not level:
            run.bold = fmt.fontWeight() >= QFont.Weight.DemiBold or None
            run.font.size = Pt(size)
        run.italic = fmt.fontItalic() or None
        run.font.subscript = fmt.verticalAlignment() == QTextCharFormat.VerticalAlignment.AlignSubScript or None
        run.font.superscript = fmt.verticalAlignment() == QTextCharFormat.VerticalAlignment.AlignSuperScript or None
        families = " ".join(fmt.fontFamilies() or []) if fmt.hasProperty(QTextCharFormat.Property.FontFamilies) else ""
        if "Consolas" in families or "monospace" in families:
            run.font.name = "Courier New"
    return None


def _add_image(par, src):
    from docx.shared import Inches
    if src.startswith("data:image/") and ";base64," in src:
        par.add_run().add_picture(io.BytesIO(base64.b64decode(src.split(",", 1)[1])), width=Inches(6.3))


def _rule(cell, edge, width):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    pr = cell._tc.get_or_add_tcPr()
    borders = pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        pr.append(borders)
    el = OxmlElement(f"w:{edge}")
    for k, v in (("val", "single"), ("sz", str(width)), ("space", "0"), ("color", "000000")):
        el.set(qn(f"w:{k}"), v)
    borders.append(el)


def _add_table(container, table):
    """APA-style table: rules above and below the header and below the last row, no vertical lines."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    rows, cols = table.rows(), table.columns()
    out = container.add_table(rows=rows, cols=cols)
    out.autofit = True
    size = 10 if cols <= 6 else 8.5 if cols <= 9 else 7
    for r in range(rows):
        for c in range(cols):
            source = table.cellAt(r, c)
            if source.row() != r or source.column() != c:
                continue                                     # covered by a merged cell
            target = out.cell(r, c)
            if source.rowSpan() > 1 or source.columnSpan() > 1:
                target = target.merge(out.cell(r + source.rowSpan() - 1, c + source.columnSpan() - 1))
            _add_cell(target, source, size)
            for par in target.paragraphs:
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
    for cell in out.rows[0].cells:
        _rule(cell, "top", 12)
        _rule(cell, "bottom", 6)
    if rows > 1:
        for cell in out.rows[-1].cells:
            _rule(cell, "bottom", 12)


def _add_cell(target, source, size):
    """PyQt has no iterator over a table cell, so walk its blocks (a nested table is written as plain lines)."""
    reuse = target.paragraphs[0]
    block, last = source.firstCursorPosition().block(), source.lastCursorPosition().block()
    while block.isValid():
        reuse = _add_block(target, block, size, reuse)
        if block == last:
            break
        block = block.next()


def _add_items(container, owner, size):
    for item in _iterate(owner):
        if isinstance(item, QTextTable):
            _add_table(container, item)
            container.add_paragraph()                        # Word joins two tables that touch
        elif hasattr(item, "childFrames"):
            _add_items(container, item, size)
        else:
            _add_block(container, item, size, None)


def _is_wide(doc):
    """True when a table needs a landscape page."""
    frames = [doc.rootFrame()]
    while frames:
        frame = frames.pop()
        if isinstance(frame, QTextTable) and frame.columns() > 9:
            return True
        frames.extend(frame.childFrames())
    return False


def _use_times(style):
    """Set the font by name; Word's default heading styles point to a theme font that would win otherwise."""
    from docx.oxml.ns import qn
    style.font.name = "Times New Roman"
    fonts = style.element.rPr.rFonts
    for key in [k for k in fonts.attrib if k.endswith("Theme")]:
        del fonts.attrib[key]
    fonts.set(qn("w:hAnsi"), "Times New Roman")


def write_docx(path, sections):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Inches, Pt, RGBColor
    out = Document()
    _use_times(out.styles["Normal"])
    out.styles["Normal"].font.size = Pt(11)
    for level in range(1, 5):
        _use_times(out.styles[f"Heading {level}"])
        out.styles[f"Heading {level}"].font.color.rgb = RGBColor(0, 0, 0)
    for i, (title, html) in enumerate(sections):
        doc = _document(html)                                # keep a reference: frames belong to the document
        page = out.add_section() if i else out.sections[0]   # a new section starts on a new page
        page.left_margin = page.right_margin = Inches(1)
        short, long = sorted((page.page_width, page.page_height))
        wide = _is_wide(doc)
        page.orientation = WD_ORIENT.LANDSCAPE if wide else WD_ORIENT.PORTRAIT
        page.page_width, page.page_height = (long, short) if wide else (short, long)
        out.add_heading(title, level=1)
        _add_items(out, doc.rootFrame(), 11)
    out.save(path)
