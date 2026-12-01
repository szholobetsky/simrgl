"""exp17.6 — end to end: a query -> a name of the project's vocabulary (exp17.5) -> files; and the
vocabulary as a fifth source of magura.

The vocabulary: exp17.5's anchors (352 names; a name = a word both the code and the tracker use + the
files the code points it to), built from the files and the past tasks only.
The translator (no user language in its making): the query goes to simargl (the index of PAST tasks of
exp16.5's cut, granite-embedding:30m); the K nearest past tasks vote for the names — each name gets
  sum over the neighbours of  similarity x Dice(name's files, the neighbour task's files)
top-1 / top-3 names. A name's files are ranked by how many neighbour tasks changed them.
Queries: exp16.5's three kinds — the tasks as written, Claude's newcomer paraphrases, qwen's paraphrases.

Measured on the 100 future tasks:
  1  translation   Dice of the chosen name with the task's real files, against the oracle (the best name of
                   the vocabulary for those files — the ceiling of exp17.5) and how often the oracle's name is
                   chosen
  2  files         the top 10 files of the chosen names alone vs plain magura (exp16.5, same indexes)
  3  fifth source  magura triangulate with a fifth list "vocab" (the chosen names' files) in its fusion, live,
                   vs plain magura: gold files in the fused top 10, better / worse per task, sign test

Run:  python e2e.py      (~30 min on the CPU: 300 live triangulations)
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
K = 30
TOP = 10
MAX_TASK_FILES = 40
QSETS = [("tasks as written", "tasks.jsonl"), ("Claude's paraphrases", "tasks_paraphrased.jsonl"),
         ("qwen's paraphrases", "tasks_qwen.jsonl")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dice(a, b):
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def sign_p(b, w):
    n, k = b + w, min(b, w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def past_task_files():
    db = sqlite3.connect(PAST_DB)
    files = defaultdict(set)
    for t, p in db.execute('SELECT TASK_NAME, PATH FROM "COMMIT" WHERE TASK_NAME IS NOT NULL AND TASK_NAME != ""'):
        if p:
            files[str(t)].add(p)
    return {t: fs for t, fs in files.items() if len(fs) <= MAX_TASK_FILES}


def main():
    t0 = time.time()
    sys.path.insert(0, r"C:\Projects\magura")
    sys.path.insert(0, r"C:\Projects\simargl")
    from simargl.searcher import search
    from magura.triangulate import triangulate

    vocab = json.load(open(VOCAB, encoding="utf-8"))["names"]
    vfiles = {v["name"]: set(v["files"]) for v in vocab}
    past = past_task_files()
    db = sqlite3.connect(FULL_DB)
    store = os.path.join(WT, ".simargl")
    src_base = {"store": store, "project": "default", "gamayun": os.path.join(CUT, "gamayun_home", "past"),
                "map": os.path.join(WT, ".svitovyd", "map.txt"), "glossary": None, "notes": []}
    log(f"vocabulary {len(vfiles)} names; {len(past)} past tasks with files")

    def translate(q):
        res = search(q, mode="task", top_k=K, top_n=50, project_id="default", store_dir=store)
        score, filevotes = Counter(), Counter()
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
                filevotes[f] += sim
        names = [n for n, _ in score.most_common(3)]
        return names, filevotes

    def name_files(names, filevotes, k=TOP):
        pool = set().union(*(vfiles[n] for n in names)) if names else set()
        return sorted(pool, key=lambda f: (-filevotes.get(f, 0), f))[:k]

    rows = []
    for label, fname in QSETS:
        prior = {json.loads(l)["task"]: json.loads(l) for l in open(os.path.join(E165, fname), encoding="utf-8")}
        for k, (task, r) in enumerate(prior.items(), 1):
            gold = set(r["gold"])
            if r.get("query"):
                q = r["query"]
            else:
                t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (task,)).fetchone()
                q = f"{t}\n{d or ''}"
            names, votes = translate(q)
            oracle = max(vfiles, key=lambda n: dice(vfiles[n], gold))
            nf = name_files(names, votes)
            nf1 = name_files(names[:1], votes)

            def vocab_runner(q_, k_, mode, sort, top_k, words, _nf=name_files(names, votes, 50), _v=votes):
                return [{"file": f, "score": round(_v.get(f, 0), 4), "why": "vocab"} for f in _nf]
            src = dict(src_base, remote={"vocab": vocab_runner})
            try:
                tri = triangulate(q, WT, sources=src, tools=["simargl", "gamayun", "svitovyd", "vocab"], top=TOP, singles=0)
                fused5 = [x["file"] for x in tri["fused"] if not x.get("gone")][:TOP]
            except Exception as e:
                fused5 = []
                log("triangulate failed:", e)
            rows.append({"set": label, "task": task, "gold": sorted(gold), "names": names, "oracle": oracle,
                         "dice_top1": dice(vfiles[names[0]], gold) if names else 0.0,
                         "dice_top3": max((dice(vfiles[n], gold) for n in names), default=0.0),
                         "dice_oracle": dice(vfiles[oracle], gold), "oracle_hit1": bool(names) and names[0] == oracle,
                         "oracle_hit3": oracle in names, "name_top10": nf, "name1_top10": nf1,
                         "magura": r["raw"]["fused"], "magura5": fused5})
            if k % 10 == 0:
                log(f"{label}: {k}/{len(prior)}")
    with open(os.path.join(HERE, "tasks.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out = ["# exp17.6 — results: query -> a name of the vocabulary -> files; the vocabulary as magura's fifth source", "",
           f"Vocabulary: exp17.5 anchors, {len(vfiles)} names. Translator: the {K} nearest past tasks (simargl, task mode) vote "
           "for names by similarity x Dice. 100 future tasks, three kinds of query.", "",
           "## 1. Translation: the chosen name against the oracle (the best name of the vocabulary for the task's files)", "",
           "| queries | mean Dice top-1 | best of top-3 | oracle (ceiling) | oracle's name chosen top-1 / in top-3 |", "|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    for label, _ in QSETS:
        rs = by[label]
        n = len(rs)
        out.append(f"| {label} | {sum(r['dice_top1'] for r in rs) / n:.3f} | {sum(r['dice_top3'] for r in rs) / n:.3f} | "
                   f"{sum(r['dice_oracle'] for r in rs) / n:.3f} | {sum(r['oracle_hit1'] for r in rs)} / {sum(r['oracle_hit3'] for r in rs)} |")

    def hits(rs, key):
        h = [len(set(r["gold"]) & set(r[key])) for r in rs]
        return sum(h), sum(1 for x in h if x), sum(x / len(r["gold"]) for x, r in zip(h, rs)) / len(rs)
    out += ["", "## 2–3. Files: gold files in the top 10 (sum) · tasks with ≥ 1 · mean recall@10", "",
            "| queries | plain magura (exp16.5) | the top name's files | the top-3 names' files | **magura + vocab (5th source)** | 5th source vs plain: better / worse (p) |",
            "|---|---|---|---|---|---|"]
    for label, _ in QSETS:
        rs = by[label]
        cell = lambda key: "{} · {} · {:.3f}".format(*hits(rs, key))
        b = sum(1 for r in rs if len(set(r["gold"]) & set(r["magura5"])) > len(set(r["gold"]) & set(r["magura"])))
        w = sum(1 for r in rs if len(set(r["gold"]) & set(r["magura5"])) < len(set(r["gold"]) & set(r["magura"])))
        out.append(f"| {label} | {cell('magura')} | {cell('name1_top10')} | {cell('name_top10')} | **{cell('magura5')}** | "
                   f"{b} / {w} (p = {sign_p(b, w):.3f}) |")
    out.append(f"\ntotal {time.time() - t0:.0f} s")
    text = "\n".join(out)
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
