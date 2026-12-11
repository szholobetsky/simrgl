"""exp17.16 — boyan's words "vote" (D-masks + RM3, exp20 §7.9) vs "masks" (today) in magura's search.

exp20 showed that the vote of boyan's D-masks words and RM3's words (the nearest past tasks' words) brings
back more of a query's lost project terms than either alone. That is a measure of words, not of files.
Here: the same stand as exp17.8 / 17.9 (exp16.5's cut of sqlfluff, the 100 future tasks x three kinds of
query), magura's fused top 10, boyan as built (`C:\\Projects\\boyan`, bm25 neighbours, exp17.9's default):

  A     plain magura (simargl + gamayun + svitovyd), no boyan
  M10   boyan's names' files as the fifth list + its 10 D-masks words in the query (the product today)
  V10   the same, the words = vote of D-masks and RM3, 10 words
  V20   the same, 20 words (exp20's budget)

The stand was rebuilt on 2026-12-06 (the %TEMP% copy of exp17.9's was gone): a `git clone --shared` of
C:\\Projects\\DAnotation\\Ummon\\STA-2\\sqlfluff, a copy of its units.db through `mokosh clean`, exp16.5's
last100.py functions for the tests, the cut and the past db; the indexes with today's tools (svitovyd's map
in .svitovyd/<name>/, gamayun under GAMAYUN_HOME). A is rerun so every variant is read on the same indexes.

Run:  python run.py      (resumable: tasks.jsonl; ~3 h on the CPU)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp16.5"), r"C:\Projects\boyan", r"C:\Projects\magura"]
import last100 as L  # noqa: E402

E165 = os.path.join(HERE, "..", "exp16.5")
QSETS = [("tasks as written", "tasks.jsonl"), ("Claude's paraphrases", "tasks_paraphrased.jsonl"),
         ("qwen's paraphrases", "tasks_qwen.jsonl")]
VARIANTS = {"M10": ("masks", 10), "V10": ("vote", 10), "V20": ("vote", 20)}
OUT = os.path.join(HERE, "tasks.jsonl")
TOP = 10
log = L.log


def sign_p(b, w):
    n, k = b + w, min(b, w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def build():
    info, cut_date = L.test_tasks()
    head, leaked = L.make_cut(cut_date, info)
    log(f"{len(info)} tests, cut {head[:10]} (first test commit {cut_date}); test commits in the cut: {len(leaked)}")
    L.make_past_db(cut_date, info)
    os.makedirs(L.FAKE_HOME, exist_ok=True)
    env = L.tool_env()
    mp = os.path.join(L.WT, ".svitovyd", "sqlfluff", "map.txt")
    if not os.path.isfile(mp):
        t = time.time()
        subprocess.run(["svitovyd", "index", L.WT, "--name", "sqlfluff"], env=env, check=True, capture_output=True)
        log(f"svitovyd map {time.time() - t:.0f} s")
    gdir = os.path.join(L.CUT, "gamayun_home", "past")       # GAMAYUN_HOME wins over --root
    if not os.path.isfile(os.path.join(gdir, "triples.txt")):
        t = time.time()
        subprocess.run(["gamayun", "index", "--db", L.PAST_DB, "--repo", L.WT, "--project", "past"],
                       env=L.tool_env(GAMAYUN_HOME=os.path.join(L.CUT, "gamayun_home")), check=True, capture_output=True)
        log(f"gamayun {time.time() - t:.0f} s")
    store = os.path.join(L.WT, ".simargl")
    if not os.path.isfile(os.path.join(store, "default", "meta.json")):
        t = time.time()
        r = subprocess.run(["simargl", "index", "units", L.PAST_DB, "--project", "default", "--store-dir", store,
                            "--model", L.MODEL], env=env, cwd=L.WT, capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            sys.exit("simargl index failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        log(f"simargl units {time.time() - t:.0f} s")
    bdir = os.path.join(L.WT, ".boyan", "past")
    if not os.path.isfile(os.path.join(bdir, "meta.json")):
        os.environ["BOYAN_HOME"] = os.path.join(L.CUT, "boyan_home")
        from boyan import index
        t = time.time()
        index.build(L.WT, L.PAST_DB, project="past", map_path=mp, log=lambda *a: None, do_register=False)
        log(f"boyan {time.time() - t:.0f} s")
    return {"store": store, "project": "default", "gamayun": gdir, "map": mp, "glossary": None, "notes": []}, bdir


def main():
    t0 = time.time()
    src, bdir = build()
    from boyan.search import Index
    from magura.triangulate import triangulate
    import sqlite3
    ix = Index(bdir)
    log("boyan:", ix.meta.get("names"), "names, masks", ix.meta.get("masks"), "neighbours", ix.meta.get("neighbours"))
    db = sqlite3.connect(L.FULL_DB)
    done = {}
    if os.path.isfile(OUT):
        for r in map(json.loads, open(OUT, encoding="utf-8")):
            done[(r["set"], r["task"])] = r

    def tri(q, files):
        sources = dict(src)
        tools = ["simargl", "gamayun", "svitovyd"]
        if files is not None:
            sources["remote"] = {"boyan": lambda *a, _l=files: [{"file": f, "score": 1.0, "why": "boyan"} for f in _l]}
            tools.append("boyan")
        try:
            r = triangulate(q, L.WT, tools=tools, sources=sources, top=TOP, singles=0, words=False)
            if r.get("errors"):
                log("source errors:", r["errors"])
            return [x["file"] for x in r["fused"] if not x.get("gone")][:TOP]
        except Exception as e:
            log("triangulate failed:", e)
            return []

    with open(OUT, "a", encoding="utf-8") as f:
        for label, fname in QSETS:
            prior = [json.loads(l) for l in open(os.path.join(E165, fname), encoding="utf-8")]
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
                row = {"set": label, "task": r["task"], "gold": r["gold"], "names": [x["name"] for x in s["names"]],
                       "A": tri(q, None)}
                for v, (mode, n) in VARIANTS.items():
                    w = ix.expand(q, n, mode)
                    row[v + "_words"] = w
                    row[v] = tri(q + "\n" + " ".join(w), files)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                done[(label, r["task"])] = row
                if k % 10 == 0:
                    log(f"{label}: {k}/{len(prior)}")
    report(list(done.values()), time.time() - t0)


def report(rows, secs):
    hits = lambda r, v: len(set(r["gold"]) & set(r[v]))
    vs = ["A"] + list(VARIANTS)
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    out = ["# exp17.16 — boyan's words: masks vs vote (D-masks + RM3) in magura's search", "",
           "A plain magura · M10 boyan today (10 D-masks words) · V10 / V20 vote of D-masks and RM3, 10 / 20 words;",
           "boyan's names' files the fifth list in M10, V10, V20.", "",
           "## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10", "",
           "| queries | " + " | ".join(vs) + " |", "|---|" + "---|" * len(vs)]
    for label, _ in QSETS:
        rs = by[label]
        cells = []
        for v in vs:
            h = [hits(r, v) for r in rs]
            cells.append(f"{sum(h)} · {sum(1 for x in h if x)} · {sum(x / len(r['gold']) for x, r in zip(h, rs)) / max(len(rs), 1):.3f}")
        out.append(f"| {label} ({len(rs)}) | " + " | ".join(cells) + " |")
    pairs = [("M10", "A"), ("V10", "A"), ("V20", "A"), ("V10", "M10"), ("V20", "M10"), ("V20", "V10")]
    out += ["", "## Per task: better / worse (sign test p)", "",
            "| queries | " + " | ".join(f"{x} vs {y}" for x, y in pairs) + " |", "|---|" + "---|" * len(pairs)]
    for label, _ in QSETS:
        rs = by[label]
        cells = []
        for x, y in pairs:
            b = sum(1 for r in rs if hits(r, x) > hits(r, y))
            w = sum(1 for r in rs if hits(r, x) < hits(r, y))
            cells.append(f"{b} / {w} (p = {sign_p(b, w):.3f})")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", f"total {secs:.0f} s"]
    text = "\n".join(out)
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
