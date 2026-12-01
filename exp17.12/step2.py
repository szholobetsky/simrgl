"""exp17.12 step 2 — granite's code words in magura's query, live.

Step 1: the 10 code words nearest to a paraphrase by granite (GW-10, each word embedded alone) bring back
1.6-1.8x more of the lost pointers than boyan's D-masks words. Does it carry into the fusion?
  W        exp17.9's bm25 run: the query + the D-masks words, boyan as the fifth source (read, not rerun)
  GW       the query + granite's 10 code words instead of the D-masks words
  D+GW     the query + both (20 words)
boyan's files are the fifth source in all three (bm25 neighbours, recomputed — identical to exp17.9's).
Claude's and qwen's paraphrases of the 100 future tasks (400 live triangulations). The dot-path filter
of 2026-11-05 is off, as exp17.9 ran before it.

Run:  python step2.py      (~25 min on the CPU)
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from collections import defaultdict
from math import comb

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TEMP", "/tmp")
CUT = os.path.join(TMP, "exp16_plan", "cut")
WT = os.path.join(CUT, "sqlfluff")
E179 = os.path.join(HERE, "..", "exp17.9", "tasks.jsonl")
SETS = ["Claude's paraphrases", "qwen's paraphrases"]
TOP = 10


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
    T.hidden = lambda path: False
    ix = Index(os.path.join(WT, ".boyan", "past"))
    ix.meta = copy.deepcopy(ix.meta)
    ix.meta["neighbours"] = {"kind": "bm25"}
    base = {"store": os.path.join(WT, ".simargl"), "project": "default", "gamayun": os.path.join(CUT, "gamayun_home", "past"),
            "map": os.path.join(WT, ".svitovyd", "map.txt"), "glossary": None, "notes": []}
    w179 = {(r["set"], r["task"]): r for r in map(json.loads, open(E179, encoding="utf-8"))}
    s1 = [r for r in map(json.loads, open(os.path.join(HERE, "step1.jsonl"), encoding="utf-8"))]
    rows, same = [], 0
    for i, r in enumerate(s1, 1):
        old = w179[(r["set"], r["task"])]
        q = r["query"]
        s = ix.search(q, k=50, with_words=False)
        same += [x["name"] for x in s["names"]] == old["bm25_names"]
        files = [x["file"] for x in s["files"]]
        runner = lambda *a, _l=files: [{"file": f, "score": 1.0, "why": "boyan"} for f in _l]
        row = {"set": r["set"], "task": r["task"], "gold": old["gold"], "A": old["A"], "W": old["bm25"],
               "gw_words": r["add"]["GW-10"]}
        for v, extra in (("GW", r["add"]["GW-10"]), ("D+GW", old["words"] + r["add"]["GW-10"])):
            try:
                tri = T.triangulate(q + "\n" + " ".join(extra), WT, sources=dict(base, remote={"boyan": runner}),
                                    tools=["simargl", "gamayun", "svitovyd", "boyan"], top=TOP, singles=0)
                row[v] = [x["file"] for x in tri["fused"] if not x.get("gone")][:TOP]
            except Exception as e:
                log("triangulate failed:", e)
                row[v] = []
        rows.append(row)
        if i % 20 == 0:
            log(f"{i}/{len(s1)}")
    with open(os.path.join(HERE, "step2.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hits = lambda r, v: len(set(r["gold"]) & set(r[v]))
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    out = ["# exp17.12 step 2 — granite's code words in magura's query", "",
           "A = plain magura · W = + D-masks words (exp17.9 bm25) · GW = + granite's 10 code words instead · D+GW = both", "",
           "## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10", "",
           "| queries | A | W | GW | D+GW |", "|---|---|---|---|---|"]
    for label in SETS:
        rs, cells = by[label], []
        for v in ("A", "W", "GW", "D+GW"):
            h = [hits(r, v) for r in rs]
            cells.append(f"{sum(h)} · {sum(1 for x in h if x)} · {sum(x / len(r['gold']) for x, r in zip(h, rs)) / len(rs):.3f}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", "## Per task: better / worse (sign test p)", "", "| queries | GW vs W | D+GW vs W | GW vs A | D+GW vs A |", "|---|---|---|---|---|"]
    for label in SETS:
        rs, cells = by[label], []
        for x, y in (("GW", "W"), ("D+GW", "W"), ("GW", "A"), ("D+GW", "A")):
            b = sum(1 for r in rs if hits(r, x) > hits(r, y))
            w = sum(1 for r in rs if hits(r, x) < hits(r, y))
            cells.append(f"{b} / {w} (p = {sign_p(b, w):.3f})")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append(f"\nboyan's names identical to exp17.9's: {same} / {len(rows)}")
    out.append(f"total {time.time() - t0:.0f} s")
    text = "\n".join(out)
    open(os.path.join(HERE, "step2.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
