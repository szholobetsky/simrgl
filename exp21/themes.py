"""exp21 — document themes: the 8 colour schemes of vyrii / alkonost (their ui/themes/*.css, the same in both),
plus two of our own for documents. A theme = colours + a font; Python applies it, the model at most names one.

python themes.py   -> themes.json (read from alkonost's CSS; the tools share no library, so it is a copy)
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CSS_DIR = r"C:\Projects\alkonost\alkonost\ui\themes"
KEYS = {"bg": "bg", "surface": "surface", "text": "text", "muted": "text-muted", "accent": "accent",
        "on_accent": "on-accent", "border": "border"}

# a line a model reads to choose (and a person to see in a list)
ABOUT = {
    "strict": "чорно-білий, строгий, без кольору — резюме, офіційні документи",
    "paper": "класичний паперовий, шрифт із засічками, темно-синій акцент — статті, звіти, листи",
    "light": "світлий, білий фон, синій акцент — універсальний діловий",
    "dark": "темний фон, світлий текст — презентації на екрані, технічні теми",
    "mono-light": "світлий монохромний, сірі тони — мінімалізм",
    "mono-dark": "темний монохромний, сірі тони на чорному — мінімалізм, екран",
    "soft": "м'які пастельні тони — спокійні теми, гуманітарні предмети",
    "summer": "сонячний, теплі жовто-помаранчеві тони — для дітей, свята, літо",
    "beach": "бірюзовий, морський — природа, вода, відпочинок",
    "ocean": "глибокий синій, океан — наука, географія",
}

OWN = {
    "strict": {"bg": "#FFFFFF", "surface": "#FFFFFF", "text": "#000000", "muted": "#000000", "accent": "#000000",
               "on_accent": "#FFFFFF", "border": "#000000", "font": "Liberation Sans"},
    "paper": {"bg": "#FFFFFF", "surface": "#F4F1EA", "text": "#1A1A1A", "muted": "#555555", "accent": "#1F3A5F",
              "on_accent": "#FFFFFF", "border": "#1F3A5F", "font": "Liberation Serif"},
}


def from_css():
    out = {}
    for f in sorted(os.listdir(CSS_DIR)):
        css = open(os.path.join(CSS_DIR, f), encoding="utf-8").read()
        t = {}
        for k, var in KEYS.items():
            m = re.search(rf"--{re.escape(var)}:\s*(#[0-9A-Fa-f]{{3,8}})", css)
            if m:
                v = m.group(1)
                t[k] = "#" + "".join(c * 2 for c in v[1:]) if len(v) == 4 else v[:7]
        t["font"] = "Liberation Sans"
        out[f[:-4]] = t
    return out


def lum(hex_):
    r, g, b = (int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5))
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def load():
    path = os.path.join(HERE, "themes.json")
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else build()


def build():
    themes = dict(OWN); themes.update(from_css())
    for name, t in themes.items():
        t["about"] = ABOUT.get(name, "")
        # what Python can check itself: is the accent readable as heading text on the page?
        t["accent_on_bg"] = round(contrast(t["accent"], t["bg"]), 1)
        t["text_on_bg"] = round(contrast(t["text"], t["bg"]), 1)
    json.dump(themes, open(os.path.join(HERE, "themes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return themes


def paint(xml, name="strict"):
    """Fill a template's marks {{BG}} {{TEXT}} {{MUTED}} {{ACCENT}} {{ON}} {{FONT}} with a theme. The colour on
    the accent (a title slide) is the theme's own when readable (contrast >= 4.5), else its page or text colour."""
    t = load()[name]
    on = t["on_accent"]
    if contrast(on, t["accent"]) < 4.5:
        on = max((t["bg"], t["text"], "#FFFFFF", "#000000"), key=lambda c: contrast(c, t["accent"]))
    vals = {"BG": t["bg"], "TEXT": t["text"], "MUTED": t["muted"], "ACCENT": t["accent"], "ON": on, "FONT": t["font"]}
    # {{K}} in a plain string, {K} where an f-string has already halved the braces
    return re.sub(r"\{\{?(BG|TEXT|MUTED|ACCENT|ON|FONT)\}?\}", lambda m: vals[m.group(1)], xml)


if __name__ == "__main__":
    for n, t in build().items():
        print(f"{n:11} bg {t['bg']} text {t['text']} accent {t['accent']}  contrast accent {t['accent_on_bg']} "
              f"text {t['text_on_bg']}")
