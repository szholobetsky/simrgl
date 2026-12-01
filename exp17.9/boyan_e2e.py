"""exp17.9 — boyan as built (C:\\Projects\\boyan), on exp16.5's cut: does the product keep exp17.8's gain?

boyan's index of the cut (`boyan index <worktree> --db past.db --simargl <worktree>/.simargl/default`):
the vocabulary (anchors, greedy facility location) and the D-masks model, both rebuilt by the package
— the model now on every non-binary tracked file (exp16.5's on a list of extensions <= 300 KB).
Per query: boyan.search(query) -> names (from the query as is), their files, the D-masks words; then
magura triangulate on query + words with boyan's files as the fifth source — exp17.8's D1, every part
from the package. Two ways to find the neighbour tasks that vote for the names:
  simargl   simargl's index of past tasks (as measured in exp17.6 / 17.8)
  bm25      boyan's own word index (FTS5), no embedding model
Against A (plain magura, exp16.5) and exp17.8's D1. 100 future tasks x three kinds of query.

Run:  python boyan_e2e.py      (~1 h on the CPU; the index first, see above, BOYAN_HOME in TEMP)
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
E178 = os.path.join(HERE, "..", "exp17.8", "tasks.jsonl")
TOP = 10
QSETS = [("tasks as written", "tasks.jsonl"), ("Claude's paraphrases", "tasks_paraphrased.jsonl"),
         ("qwen's paraphrases", "tasks_qwen.jsonl")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sign_p(b, w):
    n, k = b + w, min(b, w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    t0 = time.time()
    sys.path[:0] = [r"C:\Projects\boyan", r"C:\Projects\magura", r"C:\Projects\simargl"]
    from boyan.search import Index
    from magura.triangulate import triangulate
    import sqlite3
    ix = {"simargl": Index(IDX)}
    ix["bm25"] = Index(IDX)
    ix["bm25"].meta = copy.deepcopy(ix["bm25"].meta)
    ix["bm25"].meta["neighbours"] = {"kind": "bm25"}
    ix["bm25"]._model = ix["simargl"].model
    db = sqlite3.connect(os.path.join(TMP, "exp16_plan", "units.db"))
    src_base = {"store": os.path.join(WT, ".simargl"), "project": "default",
                "gamayun": os.path.join(CUT, "gamayun_home", "past"), "map": os.path.join(WT, ".svitovyd", "map.txt"),
                "glossary": None, "notes": []}
    d178 = {(r["set"], r["task"]): r["D1"] for r in map(json.loads, open(E178, encoding="utf-8"))}
    rows = []
    for label, fname in QSETS:
        prior = [json.loads(l) for l in open(os.path.join(E165, fname), encoding="utf-8")]
        for k, r in enumerate(prior, 1):
            if r.get("query"):
                q = r["query"]
            else:
                t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                q = f"{t}\n{d or ''}"
            row = {"set": label, "task": r["task"], "gold": r["gold"], "A": r["raw"]["fused"], "D1_178": d178[(label, r["task"])]}
            words = None
            for how, index in ix.items():
                s = index.search(q, k=50, with_words=words is None)
                if words is None:
                    words = s["words"]
                files = [x["file"] for x in s["files"]]
                runner = lambda *a, _l=files: [{"file": f, "score": 1.0, "why": "boyan"} for f in _l]
                try:
                    tri = triangulate(q + "\n" + " ".join(words), WT, sources=dict(src_base, remote={"boyan": runner}),
                                      tools=["simargl", "gamayun", "svitovyd", "boyan"], top=TOP, singles=0)
                    row[how] = [x["file"] for x in tri["fused"] if not x.get("gone")][:TOP]
                except Exception as e:
                    log("triangulate failed:", e)
                    row[how] = []
                row[how + "_names"] = [x["name"] for x in s["names"]]
            row["words"] = words
            rows.append(row)
            if k % 10 == 0:
                log(f"{label}: {k}/{len(prior)}")
    with open(os.path.join(HERE, "tasks.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hits = lambda r, v: len(set(r["gold"]) & set(r[v]))
    out = ["# exp17.9 — boyan as built: exp17.8's D1 from the package", "",
           "A plain magura (exp16.5) · D1 exp17.8 (the experiment's own code) · boyan (simargl neighbours) · boyan (bm25 neighbours)", "",
           "## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10", "",
           "| queries | A | D1 exp17.8 | boyan simargl | boyan bm25 |", "|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    for label, _ in QSETS:
        rs = by[label]
        cells = []
        for v in ("A", "D1_178", "simargl", "bm25"):
            h = [hits(r, v) for r in rs]
            cells.append(f"{sum(h)} · {sum(1 for x in h if x)} · {sum(x / len(r['gold']) for x, r in zip(h, rs)) / len(rs):.3f}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", "## Per task: better / worse (sign test p)", "",
            "| queries | boyan simargl vs A | boyan bm25 vs A | boyan simargl vs D1 exp17.8 | bm25 vs simargl |", "|---|---|---|---|---|"]
    for label, _ in QSETS:
        rs = by[label]
        cells = []
        for x, y in (("simargl", "A"), ("bm25", "A"), ("simargl", "D1_178"), ("bm25", "simargl")):
            b = sum(1 for r in rs if hits(r, x) > hits(r, y))
            w = sum(1 for r in rs if hits(r, x) < hits(r, y))
            cells.append(f"{b} / {w} (p = {sign_p(b, w):.3f})")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append(f"\ntotal {time.time() - t0:.0f} s")
    text = "\n".join(out)
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
