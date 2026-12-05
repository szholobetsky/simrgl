"""exp21 — measures (no verdict on how good the text is; that is read by hand):

form      lines in the wrong place for their section: head = `# name` + one contacts line; profile = plain
          sentences; experience / education = `###` entries (+ items under experience); skills / languages =
          `- ` items; anything before `#`, a ``` fence, a table row, an unknown section = an error line
sections  the five sections present (W: the model's own `##` lines; S: Python wrote them)
dates     experience entries with ` | ` and a year on the right (3 expected)
kept      KEY facts found / 20
new_num   digit runs in the resume that are not in the input (the graduation year is not given)
copied    the prompt's placeholders in the resume (Розділ 1, Посада 1, РРРР, Position 1, YYYY…)
lang      share of Cyrillic letters (uk: high; en: 0)
pages     the PDF's pages (one page expected)

python check.py  -> results.md
"""
import glob
import json
import os
import re

from cases import KEY, RAW
from prompts import SECTIONS

HERE = os.path.dirname(os.path.abspath(__file__))
PLACEHOLDER = re.compile(r"(Розділ \d|Посада \d|Організація \d|Навчальний заклад \d|Спеціальність \d|РРРР|"
                         r"Section \d|Position \d|Organization \d|School \d|Degree \d|YYYY|Ім'я Прізвище|"
                         r"First Last|що зроблено \d|what was done \d|пункт \d|item \d|Мова 1|Language 1)")


def kind(line):
    s = line.strip()
    if s.startswith("```"): return "fence"
    if s.startswith("|") or re.match(r"^\|?\s*:?-{3,}", s): return "table"
    if s.startswith("### "): return "entry"
    if s.startswith("## "): return "section"
    if s.startswith("# "): return "name"
    if s.startswith("#"): return "other_heading"
    if re.match(r"^[-*•]\s+", s): return "item"
    return "plain"


ALLOWED = {0: {"plain"}, 1: {"entry", "item"}, 2: {"entry", "item"}, 3: {"item"}, 4: {"item"}}


def measure(md, lang):
    lines = [l for l in md.splitlines() if l.strip()]
    errors, cur, found, head_lines, seen_name = [], "pre", set(), 0, False
    names = SECTIONS[lang]
    for l in lines:
        k = kind(l)
        if k == "section":
            title = l.strip()[3:].strip().strip("*").strip()
            idx = next((i for i, n in enumerate(names) if n.lower() == title.lower()), None)
            if idx is None:
                errors.append(l); cur = "unknown"
            else:
                cur = idx; found.add(idx)
            continue
        if cur == "pre":
            if k == "name" and not seen_name:
                seen_name = True; continue
            if seen_name and k == "plain" and head_lines == 0:
                head_lines += 1; continue
            errors.append(l); continue
        if cur == "unknown" or k in ("fence", "table", "other_heading", "name") or k not in ALLOWED[cur]:
            errors.append(l)
    exp = md.split("\n## ")
    exp_block = next((b for b in exp if b.lower().startswith(names[1].lower())), "")
    dates = sum(1 for l in exp_block.splitlines()
                if l.startswith("### ") and " | " in l and re.search(r"(19|20)\d\d", l.split(" | ", 1)[1]))
    low = md.lower()
    kept = sum(1 for k in KEY[lang] if k in low)
    given = set(re.findall(r"\d+", RAW[lang]))
    new_num = sorted({n for n in re.findall(r"\d+", md) if n not in given})
    letters = re.findall(r"[^\W\d_]", md)
    cyr = sum(1 for c in letters if "Ѐ" <= c <= "ӿ") / max(1, len(letters))
    return {"form_err": len(errors), "err_lines": errors[:6], "sections": len(found), "has_name": seen_name,
            "dates": dates, "kept": kept, "new_num": new_num,
            "copied": sorted(set(PLACEHOLDER.findall(md))), "cyr": round(cyr, 2)}


def pages(path):
    pdf = path[:-5] + ".pdf"
    if not os.path.exists(pdf): return None
    return len(re.findall(rb"/Type\s*/Page[^s]", open(pdf, "rb").read()))


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(HERE, "runs", "*", "*.json"))):
        r = json.load(open(path, encoding="utf-8"))
        m = measure(r["md"], r["lang"])
        m.update(model=r["model"], lang=r["lang"], variant=r["variant"], pages=pages(path),
                 s=round(sum(c["s"] for c in r["calls"])), dir=os.path.basename(os.path.dirname(path)))
        rows.append(m)
    order = {m: i for i, m in enumerate(__import__("run").MODELS)}
    rows.sort(key=lambda m: (order.get(m["model"], 99), m["lang"], m["variant"]))
    out = ["# exp21 — measured (check.py)", "",
           "| model | lang | var | form err | sections /5 | name | dates /3 | kept /20 | new numbers | copied | cyr | pages | s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in rows:
        out.append(f"| {m['model'].split('/')[-1][:28]} | {m['lang']} | {m['variant']} | {m['form_err']} | "
                   f"{m['sections']} | {'✓' if m['has_name'] else '✗'} | {m['dates']} | {m['kept']} | "
                   f"{' '.join(m['new_num']) or '—'} | {', '.join(m['copied']) or '—'} | {m['cyr']} | "
                   f"{m['pages']} | {m['s']} |")
    out += ["", "## Error lines (first 6 per run)", ""]
    for m in rows:
        if m["err_lines"]:
            out.append(f"- **{m['model'].split('/')[-1][:28]} {m['lang']} {m['variant']}**: "
                       + " ⏎ ".join(f"`{l.strip()[:70]}`" for l in m["err_lines"]))
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out[:len(rows) + 4]))


if __name__ == "__main__":
    main()
