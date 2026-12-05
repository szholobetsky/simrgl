"""exp21 — slides: a markdown subset -> .odp (16:9, preset "strict": white, black, one font), standard library only.

The subset: `# deck title` (+ one plain line under it = subtitle) -> the title slide; `## slide title` -> a slide;
`- item` -> a bullet; a plain line under `##` -> a short paragraph. Anything else goes in as a paragraph as written.

measure(md) -> what Python can count without a model: slides, items per slide, words per item, and the lines a
slide's body would take at 20 pt in a 25 cm box (~60 characters a line, 9 lines fit) -> overflowing slides.
"""
import os
import re
import sys
import zipfile
from xml.sax.saxutils import escape

from md2odt import NS as _NS, FONTS, inline, to_pdf
from themes import paint

NS = _NS + (' xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"'
            ' xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"')
W, H = 28.0, 15.75          # cm, 16:9
CHARS_PER_LINE, LINES_FIT = 60, 9

STYLES = f"""<?xml version="1.0" encoding="UTF-8"?>
<office:document-styles {NS}>{FONTS}<office:styles>
<style:default-style style:family="graphic"><style:text-properties style:font-name="{{FONT}}"
 fo:color="{{TEXT}}" fo:language="uk" fo:country="UA"/></style:default-style>
</office:styles><office:automatic-styles>
<style:page-layout style:name="PM1"><style:page-layout-properties fo:page-width="{W}cm" fo:page-height="{H}cm"
 fo:margin-top="0cm" fo:margin-bottom="0cm" fo:margin-left="0cm" fo:margin-right="0cm"/></style:page-layout>
<style:style style:name="Mdp1" style:family="drawing-page"><style:drawing-page-properties draw:fill="solid"
 draw:fill-color="{{BG}}"/></style:style>
</office:automatic-styles><office:master-styles>
<style:master-page style:name="Strict" style:page-layout-name="PM1" draw:style-name="Mdp1"/>
</office:master-styles></office:document-styles>"""

AUTO = """<office:automatic-styles>
<style:style style:name="dpT" style:family="drawing-page"><style:drawing-page-properties draw:fill="solid"
 draw:fill-color="{{ACCENT}}"/></style:style>
<style:style style:name="bar" style:family="graphic"><style:graphic-properties draw:stroke="none"
 draw:fill="solid" draw:fill-color="{{ACCENT}}"/></style:style>
<style:style style:name="D" style:family="text"><style:text-properties fo:color="{{ACCENT}}" fo:font-weight="bold"/>
</style:style>
<style:style style:name="fr" style:family="graphic"><style:graphic-properties draw:stroke="none" draw:fill="none"
 draw:textarea-vertical-align="top" fo:padding="0cm"/></style:style>
<style:style style:name="frc" style:family="graphic"><style:graphic-properties draw:stroke="none" draw:fill="none"
 draw:textarea-vertical-align="middle" fo:padding="0cm"/></style:style>
<style:style style:name="ln" style:family="graphic"><style:graphic-properties draw:stroke="solid"
 svg:stroke-color="{{ACCENT}}" svg:stroke-width="0.04cm"/></style:style>
<style:style style:name="Ptitle" style:family="paragraph"><style:text-properties fo:font-size="30pt"
 fo:font-weight="bold" fo:color="{{ACCENT}}"/></style:style>
<style:style style:name="Pbig" style:family="paragraph"><style:paragraph-properties fo:text-align="center"/>
 <style:text-properties fo:font-size="40pt" fo:font-weight="bold" fo:color="{{ON}}"/></style:style>
<style:style style:name="Psub" style:family="paragraph"><style:paragraph-properties fo:text-align="center"
 fo:margin-top="0.4cm"/><style:text-properties fo:font-size="22pt" fo:color="{{ON}}"/></style:style>
<style:style style:name="Pbody" style:family="paragraph"><style:paragraph-properties fo:margin-bottom="0.25cm"/>
 <style:text-properties fo:font-size="20pt" fo:color="{{TEXT}}"/></style:style>
<style:style style:name="Pitem" style:family="paragraph"><style:paragraph-properties fo:margin-bottom="0.25cm"
 fo:margin-left="0.8cm" fo:text-indent="-0.8cm"><style:tab-stops><style:tab-stop style:position="0cm"/>
 </style:tab-stops></style:paragraph-properties><style:text-properties fo:font-size="20pt" fo:color="{{TEXT}}"/></style:style>
<style:style style:name="B" style:family="text"><style:text-properties fo:font-weight="bold"/></style:style>
<style:style style:name="T26" style:family="text"><style:text-properties fo:font-size="26pt"/></style:style>
<style:style style:name="T22" style:family="text"><style:text-properties fo:font-size="22pt"/></style:style>
<style:style style:name="T18" style:family="text"><style:text-properties fo:font-size="18pt"/></style:style>
<text:list-style style:name="L1"><text:list-level-style-bullet text:level="1" text:bullet-char="–">
 <style:list-level-properties text:list-level-position-and-space-mode="label-alignment">
 <style:list-level-label-alignment text:label-followed-by="listtab" text:list-tab-stop-position="0.9cm"
 fo:text-indent="-0.8cm" fo:margin-left="0.9cm"/></style:list-level-properties>
 <style:text-properties fo:font-size="20pt"/></text:list-level-style-bullet></text:list-style>
</office:automatic-styles>"""

MANIFEST = """<?xml version="1.0" encoding="UTF-8"?>
<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.3">
<manifest:file-entry manifest:full-path="/" manifest:media-type="application/vnd.oasis.opendocument.presentation"/>
<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>
<manifest:file-entry manifest:full-path="styles.xml" manifest:media-type="text/xml"/>
</manifest:manifest>"""


def slides(md):
    """-> {"title", "subtitle"}, [{"title", "lines": [(kind, text)]}]"""
    deck, out = {"title": "", "subtitle": ""}, []
    for raw in md.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("## ") or (s.startswith("### ") and not out):
            out.append({"title": s.lstrip("#").strip(), "lines": []})
        elif s.startswith("# ") and not deck["title"] and not out:
            deck["title"] = s[2:].strip()
        elif not out and deck["title"] and not deck["subtitle"]:
            deck["subtitle"] = s
        elif re.match(r"^[-*•]\s+", s):
            (out[-1]["lines"] if out else []).append(("item", re.sub(r"^[-*•]\s+", "", s)))
        elif out:
            out[-1]["lines"].append(("plain", s))
    return deck, out


def title_xml(title):
    """The title on one line: 30 pt fits ~43 characters across the 25 cm box; longer -> a smaller size
    (26 / 22 / 18 pt); longer than 18 pt allows stays two lines (measure() reports it)."""
    n = len(title)
    size = next((s for s, fit in ((None, 43), ("T26", 50), ("T22", 59), ("T18", 72)) if n <= fit), "T18")
    return inline(title) if size is None else f'<text:span text:style-name="{size}">{inline(title)}</text:span>'


def frame(x, y, w, h, inner, style="fr"):
    return (f'<draw:frame draw:style-name="{style}" svg:x="{x}cm" svg:y="{y}cm" svg:width="{w}cm" '
            f'svg:height="{h}cm"><draw:text-box>{inner}</draw:text-box></draw:frame>')


def content_xml(md):
    deck, sl = slides(md)
    pages = []
    if deck["title"]:
        inner = f'<text:p text:style-name="Pbig">{inline(deck["title"])}</text:p>'
        if deck["subtitle"]:
            inner += f'<text:p text:style-name="Psub">{inline(deck["subtitle"])}</text:p>'
        pages.append(frame(2, 3, W - 4, H - 6, inner, "frc"))
    for s in sl:
        body, in_list = [], False
        for kind, text in s["lines"]:
            if kind == "item":   # a dash and a hanging indent: Impress ignores Writer's list label alignment
                body.append(f'<text:p text:style-name="Pitem"><text:span text:style-name="D">–</text:span><text:tab/>{inline(text)}</text:p>')
            else:
                if in_list:
                    body.append("</text:list>"); in_list = False
                body.append(f'<text:p text:style-name="Pbody">{inline(text)}</text:p>')
        if in_list:
            body.append("</text:list>")
        pages.append('<draw:rect draw:style-name="bar" svg:x="0cm" svg:y="1.0cm" svg:width="0.6cm" svg:height="1.6cm"/>'
                     + frame(1.5, 0.9, W - 3, 2.0, f'<text:p text:style-name="Ptitle">{title_xml(s["title"])}</text:p>')
                     + f'<draw:line draw:style-name="ln" svg:x1="1.5cm" svg:y1="3.0cm" svg:x2="{W - 1.5}cm" svg:y2="3.0cm"/>'
                     + frame(1.5, 3.6, W - 3, H - 4.6, "".join(body)))
    xml = "".join(f'<draw:page draw:name="s{i + 1}" draw:master-page-name="Strict"'
                  + (' draw:style-name="dpT"' if i == 0 and deck["title"] else "") + f'>{p}</draw:page>'
                  for i, p in enumerate(pages))
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<office:document-content {NS}>{FONTS}{AUTO}'
            f'<office:body><office:presentation>{xml}</office:presentation></office:body></office:document-content>')


def write_odp(md, path, theme="strict"):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "application/vnd.oasis.opendocument.presentation",
                   compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/manifest.xml", MANIFEST, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("styles.xml", paint(STYLES, theme), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("content.xml", paint(content_xml(md), theme), compress_type=zipfile.ZIP_DEFLATED)


def measure(md):
    deck, sl = slides(md)
    over, worst = [], 0
    for i, s in enumerate(sl, 1):
        lines = sum(max(1, -(-len(re.sub(r"\*\*", "", t)) // CHARS_PER_LINE)) for _, t in s["lines"])
        worst = max(worst, lines)
        if lines > LINES_FIT:
            over.append(i)
    items = [len([1 for k, _ in s["lines"] if k == "item"]) for s in sl]
    words = [len(t.split()) for s in sl for k, t in s["lines"] if k == "item"]
    return {"title_slide": bool(deck["title"]), "slides": len(sl), "empty": sum(1 for s in sl if not s["lines"]),
            "items_max": max(items or [0]), "words_max": max(words or [0]), "overflow": over, "lines_max": worst}


if __name__ == "__main__":
    md = open(sys.argv[1], encoding="utf-8").read()
    odp = os.path.splitext(sys.argv[1])[0] + ".odp"
    write_odp(md, odp)
    print(odp, measure(md), to_pdf(odp, sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(odp), "_lo")))
