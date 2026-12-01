"""exp17.11 — group names that expand: does "postgres" in a query help when boyan unfolds it into its names?

boyan's vocabulary names what changes together (exp17.5): narrow names (psql, pgvector, postgis) win the
greedy choice, a broad word (postgres, 375 files) never does — its Dice with a 4-file task is ~0.02.
A group = a candidate the greedy choice did not take that holds whole chosen names (>= 80 % of a name's
files inside it, >= MIN_KIDS names) and that past task titles use (>= MIN_TITLES). A query that names a
group is read as if it listed the group's names. Built here, outside the package, on exp16.5's cut
(the past only), before deciding whether boyan should do it.

Step 1 (this script, no live run): boyan's own list (top 10 / top 50 files) on the queries that name a
group, four ways —
  B0  boyan as it is
  G1  the query + the group's names appended (literally "as if they were listed"): other neighbours too
  G2  the names chosen among the group's names only (the group as a filter), neighbours as in B0
  G3  B0's names + the group's best two names (by the same votes) — the group added, not replacing
against the gold files of exp16.5's 100 future tasks, three kinds of query.

Run:  python groups.py      (a few minutes; reads the cut in %TEMP%/exp16_plan)
"""
from __future__ import annotations

import copy
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from math import comb

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [r"C:\Projects\boyan"]
from boyan import corpus, vocab                     # noqa: E402
from boyan.search import Index                      # noqa: E402
from boyan.text import words                        # noqa: E402

TMP = os.environ.get("TEMP", "/tmp")
CUT = os.path.join(TMP, "exp16_plan", "cut")
WT = os.path.join(CUT, "sqlfluff")
DB = os.path.join(TMP, "exp16_plan", "units.db")
E165 = os.path.join(HERE, "..", "exp16.5")
QSETS = [("tasks as written", "tasks.jsonl"), ("Claude's paraphrases", "tasks_paraphrased.jsonl"),
         ("qwen's paraphrases", "tasks_qwen.jsonl")]
INSIDE, MIN_KIDS, MIN_TITLES = 0.8, 2, 5
FOLDERS = os.environ.get("GROUPS", "folders") == "folders"   # a group must be a folder's name (step 1b); "any" = step 1a


def sign_p(b, w):
    n, k = b + w, min(b, w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def groups(ix):
    """{group word: {"files": n, "titles": n, "kids": [chosen names inside]}}"""
    files = corpus.code_files(WT)
    names = sorted(files)
    idx = {f: i for i, f in enumerate(names)}
    tasks, _ = corpus.read_tasks(DB, corpus.renames(WT))
    train = [(t.title, {idx[f] for f in t.files if f in idx}) for t in tasks.values() if t.files]
    train = [x for x in train if x[1] and len(x[1]) <= vocab.MAX_TASK_FILES]
    defines, _ = corpus.read_map(os.path.join(WT, ".svitovyd", "map.txt"))
    cand = vocab.candidates(names, defines, train)
    titles = Counter(w for t, _ in train for w in set(words(t)))
    chosen = {n: {idx[f] for f in fs if f in idx} for n, fs in ix.files.items()}
    dirs = {p.lower() for f in names for p in f.split("/")[:-1]}
    out = {}
    for w, s in cand.items():
        if w in chosen or titles[w] < MIN_TITLES or (FOLDERS and w not in dirs):
            continue
        kids = [n for n, fs in chosen.items() if fs and len(fs & s) >= INSIDE * len(fs) and len(fs) < len(s)]
        if len(kids) >= MIN_KIDS:
            out[w] = {"files": len(s), "titles": titles[w], "kids": sorted(kids, key=lambda n: -len(chosen[n]))}
    return out


def boyan_list(ix, q, names_only=None, add=None, k=50):
    """boyan's files for q; names_only: choose the 3 names among these; add: + this many group names."""
    near, _ = ix.neighbours(q)
    score, votes = Counter(), Counter()
    for t, sim in near:
        fs = ix.tasks.get(t)
        if not fs:
            continue
        for name, nf in ix.files.items():
            d = len(nf & fs)
            if d:
                score[name] += sim * 2 * d / (len(nf) + len(fs))
        for f in fs:
            votes[f] += sim
    if names_only is not None:
        top = sorted(names_only, key=lambda n: (-score.get(n, 0), n))[:3]
    else:
        top = [n for n, _ in score.most_common(3)]
        if add:
            g = [n for n in sorted(add[1], key=lambda n: (-score.get(n, 0), n)) if n not in top][:add[0]]
            top += g
    pool = {f for n in top for f in ix.files[n]}
    return sorted(pool, key=lambda f: (-votes.get(f, 0), f))[:k], top


def main():
    ix = Index(os.path.join(WT, ".boyan", "past"))
    ix.meta = copy.deepcopy(ix.meta)
    ix.meta["neighbours"] = {"kind": "bm25"}
    G = groups(ix)
    print(f"{len(G)} groups (a candidate not chosen, >= {MIN_TITLES} titles, >= {MIN_KIDS} chosen names "
          f">= {INSIDE:.0%} inside):")
    for w, g in sorted(G.items(), key=lambda x: -x[1]["titles"])[:40]:
        print(f"  {w:18s} {g['files']:5d} files · {g['titles']:4d} titles · {len(g['kids']):3d} names: {', '.join(g['kids'][:10])}")
    db = sqlite3.connect(DB)
    rows = []
    for label, fname in QSETS:
        for r in map(json.loads, open(os.path.join(E165, fname), encoding="utf-8")):
            if r.get("query"):
                q = r["query"]
            else:
                t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                q = f"{t}\n{d or ''}"
            hit = [w for w in dict.fromkeys(words(q)) if w in G]
            if not hit:
                continue
            kids = list(dict.fromkeys(n for w in hit for n in G[w]["kids"]))
            v = {}
            v["B0"], n0 = boyan_list(ix, q)
            v["G1"], _ = boyan_list(ix, q + "\n" + " ".join(kids))
            v["G2"], _ = boyan_list(ix, q, names_only=kids)
            v["G3"], _ = boyan_list(ix, q, add=(2, kids))
            rows.append({"set": label, "task": r["task"], "groups": hit, "gold": r["gold"], "names_B0": n0, **v})
    with open(os.path.join(HERE, f"step1_{'folders' if FOLDERS else 'any'}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = [f"# exp17.11 step 1 — boyan's own list on the queries that name a group ({'a folder name' if FOLDERS else 'any word'})", "",
           f"{len(G)} groups. Queries naming one: " + ", ".join(
               f"{label} {sum(1 for r in rows if r['set'] == label)}" for label, _ in QSETS), "",
           "Gold files in boyan's list, top 10 / top 50 (sum over the queries naming a group):", "",
           "| queries | n | B0 | G1 query + names | G2 names only from the group | G3 + 2 group names |", "|---|---|---|---|---|---|"]
    hits = lambda r, v, k: len(set(r["gold"]) & set(r[v][:k]))
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    for label, _ in QSETS:
        rs = by[label]
        out.append(f"| {label} | {len(rs)} | " + " | ".join(
            f"{sum(hits(r, v, 10) for r in rs)} / {sum(hits(r, v, 50) for r in rs)}" for v in ("B0", "G1", "G2", "G3")) + " |")
    out += ["", "Per query vs B0, top 10, better / worse (sign test p):", "", "| queries | G1 | G2 | G3 |", "|---|---|---|---|"]
    for label, _ in QSETS:
        rs, cells = by[label], []
        for v in ("G1", "G2", "G3"):
            b = sum(1 for r in rs if hits(r, v, 10) > hits(r, "B0", 10))
            w = sum(1 for r in rs if hits(r, v, 10) < hits(r, "B0", 10))
            cells.append(f"{b} / {w} (p = {sign_p(b, w):.2f})")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    gw = Counter(w for r in rows for w in r["groups"])
    out += ["", "Group words in the queries: " + ", ".join(f"{w} {n}" for w, n in gw.most_common(20))]
    text = "\n".join(out)
    open(os.path.join(HERE, f"step1_{'folders' if FOLDERS else 'any'}.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
