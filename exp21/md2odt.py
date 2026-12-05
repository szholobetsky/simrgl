"""exp21 — the Python side: a markdown subset -> .odt with one built-in preset ("strict", black and white),
standard library only (zipfile + strings), then LibreOffice headless -> PDF and the page count.

The subset: `# name`, the contacts line under it, `## section`, `### left | right` (an entry: the right part
on a right tab stop at the page's edge), `- item` / `* item`, plain lines, `**bold**`. Anything else
(``` fences, tables) goes in as a plain paragraph as written: the document shows the model's form as it is.
"""
import os
import re
import subprocess
import sys
import zipfile
from xml.sax.saxutils import escape

from themes import paint

SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"
NS = ('xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
      'xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" '
      'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
      'xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0" '
      'xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0" office:version="1.3"')
FONTS = ('<office:font-face-decls><style:font-face style:name="Liberation Sans" '
         'svg:font-family="&apos;Liberation Sans&apos;" style:font-family-generic="swiss"/>'
         '<style:font-face style:name="Liberation Serif" svg:font-family="&apos;Liberation Serif&apos;" '
         'style:font-family-generic="roman"/></office:font-face-decls>')

# the preset "strict": black and white, one font, a rule under each section name
STYLES = f"""<?xml version="1.0" encoding="UTF-8"?>
<office:document-styles {NS}>{FONTS}<office:styles>
<style:default-style style:family="paragraph"><style:text-properties style:font-name="{{FONT}}"
 fo:font-size="10pt" fo:color="{{TEXT}}" fo:language="uk" fo:country="UA"/></style:default-style>
<style:style style:name="Body" style:family="paragraph"><style:paragraph-properties fo:margin-bottom="0.1cm"/>
</style:style>
<style:style style:name="Name" style:family="paragraph"><style:paragraph-properties fo:margin-bottom="0.05cm"/>
 <style:text-properties fo:font-size="18pt" fo:font-weight="bold" fo:color="{{ACCENT}}"/></style:style>
<style:style style:name="Contacts" style:family="paragraph"><style:paragraph-properties fo:margin-bottom="0.2cm"/>
 <style:text-properties fo:font-size="9.5pt" fo:color="{{MUTED}}"/></style:style>
<style:style style:name="Section" style:family="paragraph"><style:paragraph-properties fo:margin-top="0.4cm"
 fo:margin-bottom="0.15cm" fo:padding-bottom="0.05cm" fo:border-bottom="0.5pt solid {{ACCENT}}"
 fo:keep-with-next="always"/><style:text-properties fo:font-size="11pt" fo:font-weight="bold"
 fo:text-transform="uppercase" fo:letter-spacing="0.03cm" fo:color="{{ACCENT}}"/></style:style>
<style:style style:name="Entry" style:family="paragraph"><style:paragraph-properties fo:margin-top="0.15cm"
 fo:margin-bottom="0.05cm" fo:keep-with-next="always"><style:tab-stops><style:tab-stop style:position="17cm"
 style:type="right"/></style:tab-stops></style:paragraph-properties>
 <style:text-properties fo:font-weight="bold"/></style:style>
<style:style style:name="Item" style:family="paragraph"><style:paragraph-properties fo:margin-bottom="0.03cm"/>
</style:style>
</office:styles><office:automatic-styles><style:page-layout style:name="pm1"><style:page-layout-properties
 fo:page-width="21cm" fo:page-height="29.7cm" fo:margin-top="2cm" fo:margin-bottom="2cm" fo:margin-left="2cm"
 fo:margin-right="2cm" fo:background-color="{{BG}}"/></style:page-layout></office:automatic-styles>
<office:master-styles><style:master-page style:name="Standard" style:page-layout-name="pm1"/></office:master-styles>
</office:document-styles>"""

AUTO = """<office:automatic-styles>
<style:style style:name="B" style:family="text"><style:text-properties fo:font-weight="bold"/></style:style>
<style:style style:name="N" style:family="text"><style:text-properties fo:font-weight="normal" fo:color="{{MUTED}}"/></style:style>
<text:list-style style:name="L1"><text:list-level-style-bullet text:level="1" text:bullet-char="–">
 <style:list-level-properties text:list-level-position-and-space-mode="label-alignment">
 <style:list-level-label-alignment text:label-followed-by="listtab" text:list-tab-stop-position="0.5cm"
 fo:text-indent="-0.4cm" fo:margin-left="0.5cm"/></style:list-level-properties>
</text:list-level-style-bullet></text:list-style></office:automatic-styles>"""

MANIFEST = """<?xml version="1.0" encoding="UTF-8"?>
<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.3">
<manifest:file-entry manifest:full-path="/" manifest:media-type="application/vnd.oasis.opendocument.text"/>
<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>
<manifest:file-entry manifest:full-path="styles.xml" manifest:media-type="text/xml"/>
</manifest:manifest>"""


def inline(s):
    """**bold** -> a bold span; the rest escaped."""
    out, pos = [], 0
    for m in re.finditer(r"\*\*(.+?)\*\*", s):
        out.append(escape(s[pos:m.start()]))
        out.append(f'<text:span text:style-name="B">{escape(m.group(1))}</text:span>')
        pos = m.end()
    out.append(escape(s[pos:]))
    return "".join(out)


def blocks(md):
    """markdown subset -> [(kind, text)]; kind: name contacts section entry item body."""
    res, seen_name, seen_section = [], False, False
    for raw in md.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        s = line.strip()
        if s.startswith("### "):
            res.append(("entry", s[4:].strip()))
        elif s.startswith("## "):
            res.append(("section", s[3:].strip())); seen_section = True
        elif s.startswith("# ") and not seen_name:
            res.append(("name", s[2:].strip())); seen_name = True
        elif re.match(r"^[-*•]\s+", s):
            res.append(("item", re.sub(r"^[-*•]\s+", "", s)))
        elif seen_name and not seen_section and res and res[-1][0] == "name":
            res.append(("contacts", s))
        else:
            res.append(("body", s))
    return res


def content_xml(md):
    body, in_list = [], False
    style = {"name": "Name", "contacts": "Contacts", "section": "Section", "body": "Body"}
    for kind, text in blocks(md):
        if kind == "item":
            if not in_list:
                body.append('<text:list text:style-name="L1">'); in_list = True
            body.append(f'<text:list-item><text:p text:style-name="Item">{inline(text)}</text:p></text:list-item>')
            continue
        if in_list:
            body.append("</text:list>"); in_list = False
        if kind == "entry":
            left, sep, right = text.partition(" | ")
            p = inline(left.strip())
            if sep:
                p += f'<text:tab/><text:span text:style-name="N">{inline(right.strip())}</text:span>'
            body.append(f'<text:p text:style-name="Entry">{p}</text:p>')
        else:
            body.append(f'<text:p text:style-name="{style[kind]}">{inline(text)}</text:p>')
    if in_list:
        body.append("</text:list>")
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<office:document-content {NS}>{FONTS}{AUTO}'
            f'<office:body><office:text>{"".join(body)}</office:text></office:body></office:document-content>')


def write_odt(md, path, theme="strict"):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "application/vnd.oasis.opendocument.text",
                   compress_type=zipfile.ZIP_STORED)          # first and not compressed
        z.writestr("META-INF/manifest.xml", MANIFEST, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("styles.xml", paint(STYLES, theme), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("content.xml", paint(content_xml(md), theme), compress_type=zipfile.ZIP_DEFLATED)


def to_pdf(odt, profile):
    """LibreOffice headless; returns (pdf path, pages) or (None, error)."""
    outdir = os.path.dirname(os.path.abspath(odt))
    prof = "file:///" + os.path.abspath(profile).replace("\\", "/")
    r = subprocess.run([SOFFICE, f"-env:UserInstallation={prof}", "--headless", "--convert-to", "pdf",
                        "--outdir", outdir, odt], capture_output=True, text=True, timeout=180)
    pdf = os.path.splitext(os.path.abspath(odt))[0] + ".pdf"
    if not os.path.exists(pdf):
        return None, (r.stderr or r.stdout).strip()[:300]
    data = open(pdf, "rb").read()
    return pdf, len(re.findall(rb"/Type\s*/Page[^s]", data))


if __name__ == "__main__":   # md2odt.py file.md [profile_dir]
    md = open(sys.argv[1], encoding="utf-8").read()
    odt = os.path.splitext(sys.argv[1])[0] + ".odt"
    write_odt(md, odt)
    print(odt, to_pdf(odt, sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(odt), "_lo")))
