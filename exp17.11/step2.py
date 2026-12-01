"""exp17.11 step 2 — does G3 (boyan's names + the group's two best) carry into magura's fusion?

The queries of step 1b (folder groups) where G3's list differs from B0's: magura on the query + boyan's
D-masks words (exp17.9's, the same for both), boyan's G3 list as the fifth source. Against exp17.9's bm25
run (B0 in the fusion) and A (plain magura). The other queries are unchanged by design.

Run:  python step2.py      (~25 min on the CPU)
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from collections import defaultdict
from math import comb

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TEMP", "/tmp")
CUT = os.path.join(TMP, "exp16_plan", "cut")
WT = os.path.join(CUT, "sqlfluff")
E165 = os.path.join(HERE, "..", "exp16.5")
E179 = os.path.join(HERE, "..", "exp17.9", "tasks.jsonl")
QSETS = [("tasks as written", "tasks.jsonl"), ("Claude's paraphrases", "tasks_paraphrased.jsonl"),
         ("qwen's paraphrases", "tasks_qwen.jsonl")]
TOP = 10


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sign_p(b, w):
    n, k = b + w, min(b, w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    t0 = time.time()
    sys.path[:0] = [r"C:\Projects\magura", r"C:\Projects\simargl"]
    from magura import triangulate as T
    from magura.triangulate import triangulate
    T.hidden = lambda path: False      # exp17.9 ran before the dot-path rule (2026-11-05): compare like with like
    db = sqlite3.connect(os.path.join(TMP, "exp16_plan", "units.db"))
    base = {"store": os.path.join(WT, ".simargl"), "project": "default", "gamayun": os.path.join(CUT, "gamayun_home", "past"),
            "map": os.path.join(WT, ".svitovyd", "map.txt"), "glossary": None, "notes": []}
    w179 = {(r["set"], r["task"]): r for r in map(json.loads, open(E179, encoding="utf-8"))}
    queries = {}
    for label, fname in QSETS:
        for r in map(json.loads, open(os.path.join(E165, fname), encoding="utf-8")):
            if r.get("query"):
                queries[(label, r["task"])] = r["query"]
            else:
                t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                queries[(label, r["task"])] = f"{t}\n{d or ''}"
    s1 = [r for r in map(json.loads, open(os.path.join(HERE, "step1_folders.jsonl"), encoding="utf-8")) if r["G3"] != r["B0"]]
    log(f"{len(s1)} queries where G3 differs from B0")
    rows = []
    for i, r in enumerate(s1, 1):
        old = w179[(r["set"], r["task"])]
        q = queries[(r["set"], r["task"])]
        runner = lambda *a, _l=r["G3"]: [{"file": f, "score": 1.0, "why": "boyan"} for f in _l]
        try:
            tri = triangulate(q + "\n" + " ".join(old["words"]), WT, sources=dict(base, remote={"boyan": runner}),
                              tools=["simargl", "gamayun", "svitovyd", "boyan"], top=TOP, singles=0)
            g3 = [x["file"] for x in tri["fused"] if not x.get("gone")][:TOP]
        except Exception as e:
            log("triangulate failed:", e)
            g3 = []
        rows.append({"set": r["set"], "task": r["task"], "groups": r["groups"], "gold": r["gold"],
                     "A": old["A"], "B0": old["bm25"], "G3": g3})
        if i % 20 == 0:
            log(f"{i}/{len(s1)}")
    with open(os.path.join(HERE, "step2.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hits = lambda r, v: len(set(r["gold"]) & set(r[v]))
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    out = ["# exp17.11 step 2 — G3 in magura's fusion (the queries where boyan's list changed)", "",
           "A = plain magura (exp16.5) · B0 = boyan + D-masks words, bm25 neighbours (exp17.9) · G3 = the same with "
           "the group's two best names added to boyan's", "",
           "## Gold files in the fused top 10 (sum) · tasks with ≥ 1", "",
           "| queries | n | A | B0 | G3 |", "|---|---|---|---|---|"]
    for label, _ in QSETS:
        rs = by[label]
        out.append(f"| {label} | {len(rs)} | " + " | ".join(
            f"{sum(hits(r, v) for r in rs)} · {sum(1 for r in rs if hits(r, v))}" for v in ("A", "B0", "G3")) + " |")
    out += ["", "## Per task: better / worse (sign test p)", "", "| queries | G3 vs B0 | G3 vs A |", "|---|---|---|"]
    for label, _ in QSETS:
        rs, cells = by[label], []
        for x, y in (("G3", "B0"), ("G3", "A")):
            b = sum(1 for r in rs if hits(r, x) > hits(r, y))
            w = sum(1 for r in rs if hits(r, x) < hits(r, y))
            cells.append(f"{b} / {w} (p = {sign_p(b, w):.3f})")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append(f"\ntotal {time.time() - t0:.0f} s")
    text = "\n".join(out)
    open(os.path.join(HERE, "step2.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
