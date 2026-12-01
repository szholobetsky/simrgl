"""exp17.10 — to whom should boyan's D-masks words go?

exp16.5 measured each source alone with the words appended: svitovyd gains on every kind of query,
simargl loses on the developers' own text (161 -> 155) and gains on paraphrases, gamayun barely moves.
exp17.8 / exp17.9 gave the words to every source. Here the words go only to svitovyd and gamayun;
simargl gets the query as typed. Everything else is exp17.9's bm25 variant (boyan's own neighbours,
its files as the fifth source).

  B  words to svitovyd + gamayun, simargl the query as is (new, run here)
  W  words to every source (exp17.9 bm25, read from its tasks.jsonl)
  A  plain magura (exp16.5)

100 live triangulations: the first 50 of the 100 future tasks x two kinds of query — the developers'
text (where simargl lost) and Claude's newcomer paraphrases (where the words helped most).
The routing is done in this script (simargl answers through a runner given the raw query); magura's
code is not changed.

Run:  python words_to.py      (~15 min on the CPU)
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from collections import defaultdict
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TEMP", "/tmp")
CUT = os.path.join(TMP, "exp16_plan", "cut")
WT = os.path.join(CUT, "sqlfluff")
IDX = os.path.join(WT, ".boyan", "past")
E165 = os.path.join(HERE, "..", "exp16.5")
E179 = os.path.join(HERE, "..", "exp17.9", "tasks.jsonl")
TOP, N = 10, 50
QSETS = [("tasks as written", "tasks.jsonl"), ("Claude's paraphrases", "tasks_paraphrased.jsonl")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sign_p(b, w):
    n, k = b + w, min(b, w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    t0 = time.time()
    sys.path[:0] = [r"C:\Projects\boyan", r"C:\Projects\magura", r"C:\Projects\simargl"]
    from boyan.search import Index
    from magura import triangulate as T
    import sqlite3
    ix = Index(IDX)
    ix.meta = copy.deepcopy(ix.meta)
    ix.meta["neighbours"] = {"kind": "bm25"}
    db = sqlite3.connect(os.path.join(TMP, "exp16_plan", "units.db"))
    store = os.path.join(WT, ".simargl")
    base = {"store": store, "project": "default", "gamayun": os.path.join(CUT, "gamayun_home", "past"),
            "map": os.path.join(WT, ".svitovyd", "map.txt"), "glossary": None, "notes": []}
    w179 = {(r["set"], r["task"]): r for r in map(json.loads, open(E179, encoding="utf-8"))}
    rows, same_words = [], 0
    for label, fname in QSETS:
        prior = [json.loads(l) for l in open(os.path.join(E165, fname), encoding="utf-8")][:N]
        for k, r in enumerate(prior, 1):
            if r.get("query"):
                q = r["query"]
            else:
                t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                q = f"{t}\n{d or ''}"
            old = w179[(label, r["task"])]
            s = ix.search(q, k=50)
            same_words += s["words"] == old["words"]
            files = [x["file"] for x in s["files"]]
            runners = {
                "boyan": lambda *a, _l=files: [{"file": f, "score": 1.0, "why": "boyan"} for f in _l],
                "simargl": lambda *a, _q=q: T._simargl(_q, store, "default", 50),   # the query as typed
            }
            try:
                tri = T.triangulate(q + "\n" + " ".join(s["words"]), WT, sources=dict(base, remote=runners),
                                    tools=["simargl", "gamayun", "svitovyd", "boyan"], top=TOP, singles=0)
                b = [x["file"] for x in tri["fused"] if not x.get("gone")][:TOP]
            except Exception as e:
                log("triangulate failed:", e)
                b = []
            rows.append({"set": label, "task": r["task"], "gold": r["gold"], "A": old["A"], "W": old["bm25"],
                         "B": b, "words": s["words"], "names": [x["name"] for x in s["names"]],
                         "same_as_179": [x["name"] for x in s["names"]] == old["bm25_names"]})
            if k % 10 == 0:
                log(f"{label}: {k}/{N}")
    with open(os.path.join(HERE, "tasks.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hits = lambda r, v: len(set(r["gold"]) & set(r[v]))
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    out = ["# exp17.10 — boyan's words to svitovyd + gamayun only (B) vs to every source (W, exp17.9 bm25)", "",
           f"The first {N} future tasks per kind of query. A = plain magura (exp16.5).", "",
           "## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10", "",
           "| queries | A | W words to all | B words to svitovyd + gamayun |", "|---|---|---|---|"]
    for label, _ in QSETS:
        rs, cells = by[label], []
        for v in ("A", "W", "B"):
            h = [hits(r, v) for r in rs]
            cells.append(f"{sum(h)} · {sum(1 for x in h if x)} · {sum(x / len(r['gold']) for x, r in zip(h, rs)) / len(rs):.3f}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", "## Per task: better / worse (sign test p)", "",
            "| queries | B vs W | B vs A | W vs A |", "|---|---|---|---|"]
    for label, _ in QSETS:
        rs, cells = by[label], []
        for x, y in (("B", "W"), ("B", "A"), ("W", "A")):
            b = sum(1 for r in rs if hits(r, x) > hits(r, y))
            w = sum(1 for r in rs if hits(r, x) < hits(r, y))
            cells.append(f"{b} / {w} (p = {sign_p(b, w):.3f})")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append(f"\nboyan's words identical to exp17.9's: {same_words} / {len(rows)}; "
               f"names identical: {sum(r['same_as_179'] for r in rows)} / {len(rows)}")
    out.append(f"total {time.time() - t0:.0f} s")
    text = "\n".join(out)
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write(text + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
