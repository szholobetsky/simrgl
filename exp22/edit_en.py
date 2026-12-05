"""exp22 in English (the author: these models know little Ukrainian) — the same 3 paragraphs and 13 requests,
translated, with English typos planted. Forms: W whole, P patch (exact) / F (the same answers, OLD found by
letters, fuzzy.py), N2 = the paragraph rewritten keeping its sentence numbers [1] [2] … (no example of form to
copy: the numbered paragraph itself is the form). python edit_en.py model ... ; --check -> results_en.md
"""
import glob
import json
import os
import re
import sys

from edit import CHATTER, apply_patch, chat, has, hasnt, safe, sentences

HERE = os.path.dirname(os.path.abspath(__file__))

PARA = {
    "shakespeare": "William Shakespeare wrote about 37 plays and 154 sonnets. Today the most popular is still the "
                   "tragedy Hamlet, which is staged in theatres all over the world. Romeo and Juliet is often moved "
                   "to modern settings, and Macbeth has been filmed more than ten times. Shakespeare's language "
                   "seems difficult, so schools choose modern editions. In Ukraine he is read, among others, in the "
                   "translations of Yurii Andrukhovych. Audiences are drawn by the fact that his characters "
                   "hesitate, envy and love just as people do today.",
    "leaves": "Chlorophyll absorbs red and blue light and reflects green, so leaves look grean. In autumn chlorophyll "
              "breaks down, and the yelow and orange pigments become visible. These pigments were in the leaf all "
              "along, but chlorophyll hid them. The red colour of some leaves comes from anthocyanins, which form "
              "only in autumn.",
    "email": "Dear colleagues, please remember that the third-quarter report is due by 15 October. Send the expense "
             "table to Olena Kravchuk and the explanatory note to the shared folder. If your data are not ready "
             "yet, warn us in advance, because the summary report goes to the board on 20 October. Thank you for "
             "your quick work last quarter.",
}

TASKS = [
    ("shakespeare", "After the sentence about Hamlet, add a new sentence: it was first staged around 1600.",
     set(), lambda t: has(t, "1600") and len(sentences(t)) == 7),
    ("shakespeare", "Remove the mention of the Macbeth films, but keep Romeo and Juliet.",
     {2}, lambda t: hasnt(t, "filmed", "Macbeth") and has(t, "Romeo")),
    ("shakespeare", "Correct it: Shakespeare wrote not 37 but 38 plays.", {0}, lambda t: has(t, "38") and hasnt(t, "37 ")),
    ("shakespeare", "Shorten the paragraph to three sentences, keep Hamlet.", None,
     lambda t: len(sentences(t)) <= 3 and has(t, "Hamlet")),
    ("shakespeare", "Make the last sentence simpler, for schoolchildren.", {5},
     lambda t: len(sentences(t)) >= 6 and sentences(PARA["shakespeare"])[5] not in t),
    ("leaves", "Fix the typos.", {0, 1}, lambda t: has(t, "look green", "yellow") and hasnt(t, "grean", "yelow")),
    ("leaves", "Replace the word \"pigments\" with \"colorants\" everywhere.", {1, 2},
     lambda t: hasnt(t, "pigment") and t.lower().count("colorant") >= 2),
    ("leaves", "Add at the very beginning the sentence: \"Why do leaves turn yellow in autumn?\"", set(),
     lambda t: t.strip().startswith("Why do leaves turn yellow in autumn?")),
    ("leaves", "Turn the paragraph into a list of four items.", None,
     lambda t: len([l for l in t.splitlines() if re.match(r"^\s*[-*•]\s+|^\s*\d+[.)]\s+", l)]) == 4),
    ("email", "Move the deadline from 15 to 17 October.", {0}, lambda t: has(t, "17 October", "20 October") and hasnt(t, "15 October")),
    ("email", "Remove the thanks at the end.", {3}, lambda t: hasnt(t, "Thank") and len(sentences(t)) == 3),
    ("email", "Add that questions can be phoned to Olena Kravchuk: 044 123 45 67.", set(),
     lambda t: has(t, "044 123 45 67")),
    ("email", "Make the letter less formal, friendly.", None,
     lambda t: has(t, "15") and has(t, "20") and "Dear colleagues, please remember" not in t),
]

W = """Here is a paragraph:
{para}

Request: {req}
Write only the new paragraph, whole. Explain nothing.
"""

P = """Here is a paragraph:
{para}

Request: {req}
Answer only with a replacement of this form (an example of the form, not of the content):
OLD: exact fragment 1 of the paragraph
NEW: new text 1
For several replacements, start each with a new OLD: line. To add text, put a neighbouring sentence in OLD and repeat it in NEW together with the new one. To delete, leave NEW empty. Explain nothing.
"""

N2 = """Here is a paragraph; its sentences are numbered:
{numbered}

Request: {req}
Rewrite the paragraph with the request applied, keeping the numbers: each sentence on its own line after its number in square brackets, as above. A sentence you remove: write its number alone. A new sentence: write [+] before it. Write nothing else.
"""


def apply_n2(para, ans):
    """The model's numbered paragraph -> text; what is not written is not there (as W); also which numbers changed."""
    orig = sentences(para)
    out, changed, seen = [], [], set()
    for line in ans.strip().strip("`").splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"^\[(\+|\d+)\]\s*(.*)$", s)
        if not m:
            return None, f"bad line: {s[:50]}", None
        tag, text = m.groups()
        if tag == "+":
            if text: out.append(text); changed.append("+")
            continue
        k = int(tag); seen.add(k)
        if not 1 <= k <= len(orig):
            return None, f"no sentence {k}", None
        if text:
            out.append(text)
            if text != orig[k - 1]: changed.append(k)
        else:
            changed.append(-k)
    if not out:
        return None, "nothing written", None
    listy = all(re.match(r"^\s*[-*•]\s+|^\s*\d+[.)]\s+", x) for x in out)
    return ("\n" if listy else " ").join(out), None, changed


def run(model):
    d = os.path.join(HERE, "runs", safe(model)); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "edit_en.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for i, (pk, req, _, _) in enumerate(TASKS):
        para = PARA[pk]
        numbered = "\n".join(f"[{j}] {x}" for j, x in enumerate(sentences(para), 1))
        for form, tpl in (("W", W), ("P", P), ("N", N2)):
            key = f"{i}{form}"
            if key in res:
                continue
            ans, s, _ = chat(model, tpl.format(para=para, req=req, numbered=numbered))
            res[key] = {"answer": ans, "s": s}
            json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{model} task {i + 1}/{len(TASKS)}", flush=True)


def score(path):
    res = json.load(open(path, encoding="utf-8"))
    rows = []
    for i, (pk, req, touch, check) in enumerate(TASKS):
        para = PARA[pk]; orig = sentences(para)
        row = {"task": i + 1, "req": req}
        for form in "WPFN":
            r = res.get(f"{i}{'P' if form == 'F' else form}")
            if not r:
                continue
            ans, chatter, changed = r["answer"], False, None
            if form == "W":
                t, err = ans.strip().strip("`").strip(), None
                chatter = bool(CHATTER.match(t)) or bool(re.match(r"^(here|sure|the new|new paragraph)", t, re.I))
            elif form in "PF":
                t, err = apply_patch(para, ans, fuzzy=form == "F")
            else:
                t, err, changed = apply_n2(para, ans)
            if t is None:
                row[form] = {"applied": False, "done": False, "kept": None, "err": err}
                continue
            keep = [x for j, x in enumerate(orig) if touch is not None and j not in touch]
            kept = None if touch is None else (sum(1 for x in keep if x in t) / len(keep) if keep else 1.0)
            row[form] = {"applied": True, "done": bool(check(t)), "kept": kept, "chatter": chatter, "text": t,
                         "changed": changed}
        rows.append(row)
    return rows


def ok(f, r):
    x = r.get(f)
    return bool(x and x["applied"] and x["done"] and (x["kept"] in (None, 1.0)) and not x.get("chatter"))


def check():
    out = ["# exp22 (English) — one paragraph changed as asked", "",
           "W whole · P patch, OLD exact · F the same patches, OLD found by letters · N2 rewritten keeping the "
           "sentence numbers. done = the task's own check; ok = done + the untouched sentences kept word for word "
           "(+ no text around W).", "",
           "| model | W ok | W done | P ok | F applied | F ok | N2 applied | N2 ok | N2 done | s |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    detail = []
    for path in sorted(glob.glob(os.path.join(HERE, "runs", "*", "edit_en.json"))):
        name = os.path.basename(os.path.dirname(path)); rows = score(path); n = len(rows)
        secs = round(sum(v["s"] for v in json.load(open(path, encoding="utf-8")).values()))
        c = lambda f, k: sum(1 for r in rows if r.get(f) and r[f][k])
        out.append(f"| {name} | {sum(ok('W', r) for r in rows)}/{n} | {c('W', 'done')}/{n} | "
                   f"{sum(ok('P', r) for r in rows)}/{n} | {c('F', 'applied')}/{n} | {sum(ok('F', r) for r in rows)}/{n} | "
                   f"{c('N', 'applied')}/{n} | {sum(ok('N', r) for r in rows)}/{n} | {c('N', 'done')}/{n} | {secs} |")
        detail.append(f"\n## {name}\n")
        for r in rows:
            def mark(f):
                x = r.get(f)
                if not x: return f"{f}:?"
                if ok(f, r): return f"{f}:✓"
                why = x.get("err") or (f"kept {x['kept']:.2f}" if x["kept"] not in (None, 1.0) else
                                       ("chatter" if x.get("chatter") else "not done"))
                return f"{f}:✗{why}"
            ch = r.get("N", {}).get("changed")
            detail.append(f"- {r['task']}. {r['req'][:58]} — " + " ".join(mark(f) for f in "WPFN")
                          + (f" (N2 changed: {ch})" if ch is not None else ""))
    open(os.path.join(HERE, "results_en.md"), "w", encoding="utf-8").write("\n".join(out + detail) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    else:
        for m in sys.argv[1:]:
            run(m)
