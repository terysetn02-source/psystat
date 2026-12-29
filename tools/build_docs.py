"""Build docs/USER_MANUAL.html and docs/USER_MANUAL.pdf from docs/USER_MANUAL.md
(add --id for the Indonesian manual: USER_MANUAL.id.md -> .id.html/.id.pdf; --html skips the PDF).

Requirements (development only):
    pip install markdown pdfkit
    plus the wkhtmltopdf program for the PDF  (https://wkhtmltopdf.org/downloads.html)

Usage:
    python tools/build_docs.py            # HTML + PDF (PDF skipped with a message if wkhtmltopdf is missing)
    python tools/build_docs.py --html     # HTML only
"""
import base64
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

import markdown                                   # noqa: E402
from resources import HTML_CSS                    # noqa: E402  (same styling as the in-app documents)

# Manuals to build: (markdown source, html output, pdf output, <html lang>, title, PDF footer)
MANUALS = {
    "en": ("USER_MANUAL.md", "USER_MANUAL.html", "USER_MANUAL.pdf", "en",
           "PsyStat User Manual", "PsyStat User Manual   |   page [page] of [topage]"),
    "id": ("USER_MANUAL.id.md", "USER_MANUAL.id.html", "USER_MANUAL.id.pdf", "id",
           "Panduan Pengguna PsyStat", "Panduan Pengguna PsyStat   |   halaman [page] dari [topage]"),
}
LANG = "id" if "--id" in sys.argv else "en"
_src, _html, _pdf, HTML_LANG, TITLE, FOOTER = MANUALS[LANG]
SRC = os.path.join(ROOT, "docs", _src)
OUT_HTML = os.path.join(ROOT, "docs", _html)
OUT_PDF = os.path.join(ROOT, "docs", _pdf)


def gh_slug(value, separator="-"):
    """GitHub-style heading anchors, so the same '#8-item-analysis--cvi' links work on GitHub and in the HTML."""
    value = value.strip().lower()
    value = re.sub(r"[^\w\- ]", "", value, flags=re.UNICODE)
    return value.replace(" ", separator)


def version():
    try:
        with open(os.path.join(ROOT, "psystat_lib", "__init__.py"), encoding="utf-8") as fh:
            m = re.search(r'APP_VERSION\s*=\s*"([^"]+)"', fh.read())
        return m.group(1) if m else "?"
    except OSError:
        return "?"


IMG_CSS = ("h2,h3{page-break-after:avoid;} img{max-width:100%;height:auto;display:block;margin:10px auto 4px;border:1px solid #d5d9e0;border-radius:4px;"
           "page-break-inside:avoid;} p>em:only-child{display:block;text-align:center;font-size:90%;color:#475569;margin-bottom:14px;}")


def embed_images(html):
    """Inline docs/images/*.png as data URIs so the HTML and PDF are self-contained (they can be moved or e-mailed alone)."""
    def sub(m):
        path = os.path.join(ROOT, "docs", m.group(1))
        if not os.path.isfile(path):
            print("WARNING: missing image", m.group(1))
            return m.group(0)
        with open(path, "rb") as fh:
            return 'src="data:image/png;base64,' + base64.b64encode(fh.read()).decode("ascii") + '"'
    return re.sub(r'src="(images/[^"]+\.png)"', sub, html)


def render_html():
    with open(SRC, encoding="utf-8") as fh:
        text = fh.read()
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "toc", "sane_lists", "attr_list"],
        extension_configs={"toc": {"slugify": gh_slug}},
    )
    page = (
        f"<!DOCTYPE html><html lang='{HTML_LANG}'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{TITLE} (v{version()})</title><style>{HTML_CSS}{IMG_CSS}</style></head>"
        f"<body>{embed_images(body)}</body></html>"
    )
    with open(OUT_HTML, "w", encoding="utf-8") as fh:
        fh.write(page)
    print("wrote", OUT_HTML)
    return page


def render_pdf(page):
    try:
        import pdfkit
        options = {
            "page-size": "A4", "margin-top": "18mm", "margin-bottom": "18mm",
            "margin-left": "16mm", "margin-right": "16mm", "encoding": "UTF-8",
            "footer-center": FOOTER, "footer-font-size": "8",
            "enable-local-file-access": None, "quiet": "",
        }
        pdfkit.from_string(page, OUT_PDF, options=options)
        print("wrote", OUT_PDF)
    except Exception as exc:                                   # wkhtmltopdf missing or failed
        print("PDF not built:", exc)
        print("Install wkhtmltopdf, or print docs/USER_MANUAL.html to PDF from your browser.")


if __name__ == "__main__":
    html_page = render_html()
    if "--html" not in sys.argv:
        render_pdf(html_page)
