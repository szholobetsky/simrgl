"""Keyness of words: which words say "this project", not "any code" (corpus linguistics: a target corpus
against a reference corpus; G2 log-likelihood, Dunning 1993 — the statistic gamayun uses).

A file = its path words + the names it defines (svitovyd map `defines`, whole and split into parts).
Counts are document frequencies (in how many files a word is), so a 10 000-line file weighs as one.
Target: sqlfluff (exp16.5's cut) — whole, src/ only, test/ only. Reference ("the world"): the svitovyd
maps of other projects (sonarqube, flink). A word is key when it is over-represented in the target;
G2 is signed (negative = under-represented). Also: the most frequent words of src/ (no reference).

Run:  python keyness.py
"""
from __future__ import annotations

import math
import os
import re
import sys
from collections import Counter

TMP = os.environ.get("TEMP", "/tmp")
TARGET = os.path.join(TMP, "exp16_plan", "cut", "sqlfluff", ".svitovyd", "map.txt")
REFS = [r"C:\Projects\Data\sonarqube\.svitovyd\map.txt", r"C:\Projects\Data\flink\.svitovyd\map.txt"]
WATCH = ["sqlfluff", "test", "rule", "rules", "validate", "check", "lint", "linter", "fix", "dialect", "segment",
         "fixture", "fixtures", "grammar", "parser", "alias", "templater", "config"]
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*")
STOP = set("the and for from with this that into are was not you".split())


def parts(name):
    out = []
    for p in re.split(r"[_.\-/\\]+", name):
        out += re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|[A-Z]+", p)
    return [x.lower() for x in out if len(x) >= 3]


def files_of(map_path):
    """{path: set of words} from a svitovyd map."""
    out, cur = {}, None
    with open(map_path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            if ln and not ln[0].isspace() and ln.strip() and not ln.startswith("#"):
                cur = ln.strip().replace("\\", "/")
                out[cur] = set(parts(cur))
            elif cur and ln.lstrip().startswith("defines"):
                for n in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\(ln:", ln):
                    out[cur].update(parts(n))
    return out


def df(files):
    c = Counter()
    for ws in files.values():
        c.update(w for w in ws if w not in STOP)
    return c, len(files)


def g2(a, n1, b, n2):
    e1, e2 = n1 * (a + b) / (n1 + n2), n2 * (a + b) / (n1 + n2)
    v = 2 * ((a * math.log(a / e1) if a else 0) + (b * math.log(b / e2) if b else 0))
    return v if a / n1 >= b / n2 else -v


def main():
    target = files_of(TARGET)
    ref = {}
    for r in REFS:
        ref.update({f"{os.path.basename(os.path.dirname(os.path.dirname(r)))}/{k}": v for k, v in files_of(r).items()})
    rdf, rn = df(ref)
    out = [f"reference (\"the world\"): {', '.join(os.path.basename(os.path.dirname(os.path.dirname(r))) for r in REFS)} — "
           f"{rn} files; target sqlfluff (exp16.5 cut) — {len(target)} files in its map", ""]
    for label, sel in (("sqlfluff, whole", lambda f: True), ("sqlfluff src/", lambda f: f.startswith("src/")),
                       ("sqlfluff test/", lambda f: f.startswith("test/"))):
        t = {f: w for f, w in target.items() if sel(f)}
        tdf, tn = df(t)
        key = sorted(((g2(tdf[w], tn, rdf.get(w, 0), rn), w) for w in tdf if tdf[w] >= 3), reverse=True)
        rank = {w: i + 1 for i, (_, w) in enumerate(key)}
        out += [f"## {label} — {tn} files", "",
                "most frequent (share of files): " + ", ".join(f"{w} {c / tn:.2f}" for w, c in tdf.most_common(12)), "",
                "most KEY against the world (G2; share here vs in the world): " +
                ", ".join(f"{w} ({tdf[w] / tn:.2f} vs {rdf.get(w, 0) / rn:.3f})" for _, w in key[:25]), "",
                "the watched words — key rank of " + str(len(key)) + " (share here vs the world): " +
                ", ".join(f"{w} #{rank[w]} ({tdf[w] / tn:.2f} vs {rdf.get(w, 0) / rn:.3f})" if w in rank else f"{w} —"
                          for w in WATCH), ""]
    text = "\n".join(out)
    print(text)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "keyness.md"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__" and "--bands" not in sys.argv:
    main()


# ── bands without a reference (the author's proposal, 2026-11-04) ───────────
# share of a scope's files holding a word:  > 0.5 = the scope itself (its identity),
# 0.1 – 0.5 = its main entities (stored units widely represented), < 0.1 = the specific ones.
# Beside each word: its share in the titles of past tasks — do people talk about it (no other project used).

def bands(scopes=(("whole repository", ""), ("src/", "src/"), ("src/sqlfluff/rules/", "src/sqlfluff/rules/"))):
    import sqlite3
    target = files_of(TARGET)
    db = sqlite3.connect(os.path.join(TMP, "exp16_plan", "cut", "past.db"))
    titles = [set(parts(t or "")) for (t,) in db.execute('SELECT TITLE FROM "TASK"')]
    tshare = lambda w: sum(w in t for t in titles) / len(titles)
    out = ["# Bands of a word's share of files — no reference corpus", "",
           "share of the scope's files holding the word: **> 0.5** the scope itself · **0.1–0.5** its main entities; "
           "in brackets — the share of past task titles holding it (people talk about it)", ""]
    for label, prefix in scopes:
        t = {f: w for f, w in target.items() if f.startswith(prefix)}
        c, n = df(t)
        hi = [(w, k / n) for w, k in c.most_common() if k / n > 0.5]
        mid = [(w, k / n) for w, k in c.most_common() if 0.1 <= k / n <= 0.5]
        fmt = lambda xs: ", ".join(f"{w} {s:.2f} ({tshare(w):.3f})" for w, s in xs)
        out += [f"## {label} — {n} files", "", f"- **> 0.5**: {fmt(hi)}", f"- **0.1–0.5**: {fmt(mid)}", ""]
    text = "\n".join(out)
    print(text)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bands.md"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__" and "--bands" in sys.argv:
    bands()
