"""exp17.16, part 2 — RM3 with its words weighed by rarity (idf over the past tasks), voted with D-masks.

Part 1 (run.py): the vote of D-masks + RM3 is not better than D-masks alone in magura's search; RM3's top
words are the project's frequent words (support, add, fix, test). RM1 has no idf. Here a word's RM3 score is
multiplied by idf(w) = log(N / df(w)), df = the past tasks of boyan's tasks.db holding the word, N = all of them.
The rest is boyan's own `Index.rm3` / `search.fuse`; nothing in boyan is changed (the function is replaced in
this process only).

Variants (the same stand and indexes as part 1; M10 is rerun to check the stand gives the same lists):
  M10     boyan today (10 D-masks words) — rerun
  V10i    vote of D-masks + RM3-idf, 10 words
  V20i    the same, 20 words
Out: tasks_idf.jsonl, results_idf.md (A, part 1's V10 / V20 read from tasks.jsonl beside them).

Run:  python run_idf.py      (~10 min)
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as R  # noqa: E402

OUT = os.path.join(HERE, "tasks_idf.jsonl")
log = R.log


def idf_rm3(ix):
    db = sqlite3.connect(str(ix.dir / "tasks.db"))
    df = Counter()
    n = 0
    for (d,) in db.execute("SELECT d FROM t"):
        df.update(set(d.split()))
        n += 1
    db.close()
    idf = {w: math.log(n / c) for w, c in df.items()}
    log(f"idf over {n} past tasks, {len(idf)} words")
    from boyan import neighbours, text

    def rm3(query, top, fb=10):
        docs = neighbours.bm25_docs(str(ix.dir / "tasks.db"), query, fb)
        z = sum(s for _, s, _ in docs)
        if not docs or z <= 0:
            return []
        own = set(text.words(query))
        score = Counter()
        for _, s, ws in docs:
            m = len(ws) or 1
            for w, f in Counter(ws).items():
                if w not in own and len(w) >= 3:
                    score[w] += f / m * s / z * idf.get(w, 0.0)
        return [w for w, _ in score.most_common(top)]
    return rm3


def main():
    t0 = time.time()
    src, bdir = R.build()
    from boyan.search import Index
    import sqlite3 as sq
    ix = Index(bdir)
    ix.rm3 = idf_rm3(ix)
    db = sq.connect(R.L.FULL_DB)
    part1 = {(r["set"], r["task"]): r for r in map(json.loads, open(R.OUT, encoding="utf-8"))}
    done = {}
    if os.path.isfile(OUT):
        for r in map(json.loads, open(OUT, encoding="utf-8")):
            done[(r["set"], r["task"])] = r

    def tri(q, files):
        sources = dict(src)
        sources["remote"] = {"boyan": lambda *a, _l=files: [{"file": f, "score": 1.0, "why": "boyan"} for f in _l]}
        try:
            from magura.triangulate import triangulate
            r = triangulate(q, R.L.WT, tools=["simargl", "gamayun", "svitovyd", "boyan"], sources=sources,
                              top=R.TOP, singles=0, words=False)
            if r.get("errors"):
                log("source errors:", r["errors"])
            return [x["file"] for x in r["fused"] if not x.get("gone")][:R.TOP]
        except Exception as e:
            log("triangulate failed:", e)
            return []

    variants = {"M10": ("masks", 10), "V10i": ("vote", 10), "V20i": ("vote", 20)}
    with open(OUT, "a", encoding="utf-8") as f:
        for label, fname in R.QSETS:
            prior = [json.loads(l) for l in open(os.path.join(R.E165, fname), encoding="utf-8")]
            for k, r in enumerate(prior, 1):
                if (label, r["task"]) in done:
                    continue
                if r.get("query"):
                    q = r["query"]
                else:
                    t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                    q = f"{t}\n{d or ''}"
                s = ix.search(q, k=50, with_words=False)
                files = [x["file"] for x in s["files"]]
                p1 = part1[(label, r["task"])]
                row = {"set": label, "task": r["task"], "gold": r["gold"], "A": p1["A"], "M10_part1": p1["M10"],
                       "V10": p1["V10"], "V20": p1["V20"]}
                for v, (mode, n) in variants.items():
                    w = ix.expand(q, n, mode)
                    row[v + "_words"] = w
                    row[v] = tri(q + "\n" + " ".join(w), files)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                done[(label, r["task"])] = row
                if k % 25 == 0:
                    log(f"{label}: {k}/{len(prior)}")
    report(list(done.values()), time.time() - t0)


def report(rows, secs):
    hits = lambda r, v: len(set(r["gold"]) & set(r[v]))
    vs = ["A", "M10", "V10", "V20", "V10i", "V20i"]
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    same = sum(r["M10"] == r["M10_part1"] for r in rows)
    out = ["# exp17.16 part 2 — RM3 weighed by rarity (idf), voted with D-masks", "",
           "A plain magura · M10 boyan today · V10 / V20 part 1's vote (RM3 without idf) · V10i / V20i vote with RM3-idf", "",
           f"M10 rerun gives part 1's top 10 in {same} of {len(rows)} queries.", "",
           "## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10", "",
           "| queries | " + " | ".join(vs) + " |", "|---|" + "---|" * len(vs)]
    for label, _ in R.QSETS:
        rs = by[label]
        cells = []
        for v in vs:
            h = [hits(r, v) for r in rs]
            cells.append(f"{sum(h)} · {sum(1 for x in h if x)} · {sum(x / len(r['gold']) for x, r in zip(h, rs)) / max(len(rs), 1):.3f}")
        out.append(f"| {label} ({len(rs)}) | " + " | ".join(cells) + " |")
    pairs = [("V10i", "M10"), ("V20i", "M10"), ("V10i", "V10"), ("V20i", "V20"), ("V20i", "A")]
    out += ["", "## Per task: better / worse (sign test p)", "",
            "| queries | " + " | ".join(f"{x} vs {y}" for x, y in pairs) + " |", "|---|" + "---|" * len(pairs)]
    for label, _ in R.QSETS:
        rs = by[label]
        cells = []
        for x, y in pairs:
            b = sum(1 for r in rs if hits(r, x) > hits(r, y))
            w = sum(1 for r in rs if hits(r, x) < hits(r, y))
            cells.append(f"{b} / {w} (p = {R.sign_p(b, w):.3f})")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    added = Counter(x for r in rows for x in r["V20i_words"] if x not in set(r["M10_words"]))
    out += ["", "Words V20i adds beyond the D-masks words, the most frequent: " +
            ", ".join(f"{w} ({c})" for w, c in added.most_common(25)), "", f"total {secs:.0f} s"]
    text = "\n".join(out)
    open(os.path.join(HERE, "results_idf.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
