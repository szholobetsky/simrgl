"""exp17.8 — both translators at once: D-masks words (exp16.5) in magura's query AND the vocabulary
as magura's fifth source (exp17.6).

Variants, on exp16.5's 100 future tasks and three kinds of query:
  A   plain magura, the query as is                          (exp16.5, from its tasks*.jsonl)
  B   magura, query + the 10 D-masks words                   (exp16.5)
  C   magura + vocab, the query as is                        (exp17.6, from its tasks.jsonl)
  D1  magura on query + D-masks words, vocab names chosen from the query as is      (new, live)
  D2  magura on query + D-masks words, vocab names chosen from the query + the words (new, live)
The vocabulary, the translator and the fifth source are exp17.6's (anchors; 30 nearest past tasks vote by
similarity x Dice; the top-3 names' files ranked by the neighbours' votes). Measured: gold files in the fused
top 10, tasks with >= 1, mean recall@10; better / worse per task against A, and D against B and C (sign test).

Run:  python combine.py      (~1 h on the CPU: 600 live triangulations)
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TEMP", "/tmp")
CUT = os.path.join(TMP, "exp16_plan", "cut")
WT = os.path.join(CUT, "sqlfluff")
PAST_DB = os.path.join(CUT, "past.db")
FULL_DB = os.path.join(TMP, "exp16_plan", "units.db")
VOCAB = os.path.join(HERE, "..", "exp17.5", "vocabulary_anchors.json")
E165 = os.path.join(HERE, "..", "exp16.5")
E176 = os.path.join(HERE, "..", "exp17.6", "tasks.jsonl")
K, TOP, MAX_TASK_FILES = 30, 10, 40
QSETS = [("tasks as written", "tasks.jsonl"), ("Claude's paraphrases", "tasks_paraphrased.jsonl"),
         ("qwen's paraphrases", "tasks_qwen.jsonl")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dice(a, b):
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def sign_p(b, w):
    n, k = b + w, min(b, w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    t0 = time.time()
    sys.path.insert(0, r"C:\Projects\magura")
    sys.path.insert(0, r"C:\Projects\simargl")
    from simargl.searcher import search
    from magura.triangulate import triangulate

    vfiles = {v["name"]: set(v["files"]) for v in json.load(open(VOCAB, encoding="utf-8"))["names"]}
    pdb = sqlite3.connect(PAST_DB)
    past = defaultdict(set)
    for t, p in pdb.execute('SELECT TASK_NAME, PATH FROM "COMMIT" WHERE TASK_NAME IS NOT NULL AND TASK_NAME != ""'):
        if p:
            past[str(t)].add(p)
    past = {t: fs for t, fs in past.items() if len(fs) <= MAX_TASK_FILES}
    db = sqlite3.connect(FULL_DB)
    store = os.path.join(WT, ".simargl")
    src_base = {"store": store, "project": "default", "gamayun": os.path.join(CUT, "gamayun_home", "past"),
                "map": os.path.join(WT, ".svitovyd", "map.txt"), "glossary": None, "notes": []}

    def names_for(q):
        res = search(q, mode="task", top_k=K, top_n=50, project_id="default", store_dir=store)
        score, votes = Counter(), Counter()
        for u in res.get("units", []):
            fs = past.get(str(u["unit_id"]))
            if not fs:
                continue
            sim = float(u.get("similarity") or 0)
            for name, nf in vfiles.items():
                d = dice(nf, fs)
                if d:
                    score[name] += sim * d
            for f in fs:
                votes[f] += sim
        names = [n for n, _ in score.most_common(3)]
        pool = set().union(*(vfiles[n] for n in names)) if names else set()
        return sorted(pool, key=lambda f: (-votes.get(f, 0), f))[:50]

    def fused(q, vfiles_ranked):
        runner = lambda *a, _l=vfiles_ranked: [{"file": f, "score": 1.0, "why": "vocab"} for f in _l]
        src = dict(src_base, remote={"vocab": runner})
        tri = triangulate(q, WT, sources=src, tools=["simargl", "gamayun", "svitovyd", "vocab"], top=TOP, singles=0)
        return [x["file"] for x in tri["fused"] if not x.get("gone")][:TOP]

    c17 = {(r["set"], r["task"]): r for r in map(json.loads, open(E176, encoding="utf-8"))}
    rows = []
    for label, fname in QSETS:
        prior = [json.loads(l) for l in open(os.path.join(E165, fname), encoding="utf-8")]
        for k, r in enumerate(prior, 1):
            if r.get("query"):
                q = r["query"]
            else:
                t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                q = f"{t}\n{d or ''}"
            qt = q + "\n" + " ".join(r.get("expansion") or [])
            v_raw, v_tr = names_for(q), names_for(qt)
            try:
                d1, d2 = fused(qt, v_raw), fused(qt, v_tr)
            except Exception as e:
                log("triangulate failed:", e)
                d1 = d2 = []
            rows.append({"set": label, "task": r["task"], "gold": r["gold"], "A": r["raw"]["fused"],
                         "B": r["translated"]["fused"], "C": c17[(label, r["task"])]["magura5"], "D1": d1, "D2": d2})
            if k % 10 == 0:
                log(f"{label}: {k}/{len(prior)}")
    with open(os.path.join(HERE, "tasks.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    hits = lambda r, v: len(set(r["gold"]) & set(r[v]))
    out = ["# exp17.8 — D-masks words and the vocabulary together", "",
           "A plain magura · B + D-masks words (exp16.5) · C + vocab as the fifth source (exp17.6) · "
           "D1 words + vocab chosen from the query as is · D2 words + vocab chosen from the query with the words.", "",
           "## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10", "",
           "| queries | A | B | C | D1 | D2 |", "|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    for label, _ in QSETS:
        rs = by[label]
        cells = []
        for v in ("A", "B", "C", "D1", "D2"):
            h = [hits(r, v) for r in rs]
            cells.append(f"{sum(h)} · {sum(1 for x in h if x)} · {sum(x / len(r['gold']) for x, r in zip(h, rs)) / len(rs):.3f}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", "## Per task: better / worse (sign test p)", "",
            "| queries | D1 vs A | D2 vs A | D1 vs B (adding the vocab to the words) | D1 vs C (adding the words to the vocab) |",
            "|---|---|---|---|---|"]
    for label, _ in QSETS:
        rs = by[label]
        cells = []
        for x, y in (("D1", "A"), ("D2", "A"), ("D1", "B"), ("D1", "C")):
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
