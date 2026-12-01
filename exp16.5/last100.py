"""exp16.5 — magura on a task as written vs the same task + its D-masks translation (exp16.4),
on the 100 latest tasks of sqlfluff, with the code and every index as they were before them.

Time split, no leak:
  test   the 100 tasks with the latest first commit (mokosh db)
  cut    the last commit of the clone before the first of them -> a git worktree at that commit
  past   the database without any commit from the cut on (and without the tasks left with none)
Built on the past only: the svitovyd map of the worktree, a gamayun ontology, a simargl index of
past tasks (granite-embedding:30m), and the D model (word2vec on the worktree's code + bags of a
past task's words with the code words of the files it changed).
Nothing is written into the person's registries: svitovyd / simargl run with a temporary home,
gamayun with GAMAYUN_HOME.

Per test task: raw = TITLE + DESCRIPTION_CLEAN; translated = raw + the 10 D-masks guesses for
its first 40 words. magura triangulate (simargl + gamayun + svitovyd, RRF) on each; the files the
task really changed are the gold. Measured: gold files in the fused top 10, a task with at least
one, recall@10 — also per source (each tool's own top 10), and over the gold files that existed at
the cut (a file the task created cannot be found).

Run:  python last100.py      (steps already built are reused: delete %TEMP%/exp16_plan/cut to rebuild)
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TEMP", "/tmp")
BASE = os.path.join(TMP, "exp16_plan")
CLONE = os.path.join(BASE, "sqlfluff")
FULL_DB = os.path.join(BASE, "units.db")                 # the cleaned copy (exp16.3)
CUT = os.path.join(BASE, "cut")
WT = os.path.join(CUT, "sqlfluff")
PAST_DB = os.path.join(CUT, "past.db")
FAKE_HOME = os.path.join(CUT, "home")                    # the tools' registries go here
GHOME = os.path.join(CUT, "gamayun_home")
N_TEST = 100
TOP = 10
MODEL = "ollama://granite-embedding:30m"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def git(*args, cwd=CLONE):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def tool_env(**extra):
    env = dict(os.environ, USERPROFILE=FAKE_HOME, HOME=FAKE_HOME, PYTHONUTF8="1", **extra)
    return env


# ── 1. the test tasks and the cut ────────────────────────────────────────────

def test_tasks():
    db = sqlite3.connect(FULL_DB)
    rows = db.execute('''SELECT c.TASK_NAME, MIN(c.CMT_DATE) FROM "COMMIT" c JOIN "TASK" t ON t.NAME = c.TASK_NAME
                         GROUP BY c.TASK_NAME ORDER BY MIN(c.CMT_DATE) DESC LIMIT ?''', (N_TEST,)).fetchall()
    names = [r[0] for r in rows]
    cut_date = min(r[1] for r in rows)
    info = {}
    for n in names:
        t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (n,)).fetchone()
        files = sorted({p for (p,) in db.execute('SELECT DISTINCT PATH FROM "COMMIT" WHERE TASK_NAME = ?', (n,)) if p})
        shas = sorted({s for (s,) in db.execute('SELECT DISTINCT SHA FROM "COMMIT" WHERE TASK_NAME = ?', (n,))})
        info[n] = {"title": t or "", "text": d or "", "files": files, "shas": shas}
    return info, cut_date


def make_cut(cut_date, info):
    if not os.path.isdir(WT):
        sha = git("rev-list", "-1", f"--before={cut_date}", "HEAD")
        os.makedirs(CUT, exist_ok=True)
        git("worktree", "add", "--detach", WT, sha)
        log("worktree at", sha, git("log", "-1", "--format=%cI %s", cwd=WT))
    head = git("rev-parse", "HEAD", cwd=WT)
    leaked = [s for t in info.values() for s in t["shas"]
              if subprocess.run(["git", "merge-base", "--is-ancestor", s, head], cwd=CLONE).returncode == 0]
    return head, leaked


def make_past_db(cut_date, info):
    if os.path.isfile(PAST_DB):
        return
    shutil.copy(FULL_DB, PAST_DB)
    db = sqlite3.connect(PAST_DB)
    db.execute('DELETE FROM "COMMIT" WHERE CMT_DATE >= ?', (cut_date,))
    db.executemany('DELETE FROM "COMMIT" WHERE TASK_NAME = ?', [(n,) for n in info])
    db.execute('DELETE FROM "TASK" WHERE NAME NOT IN (SELECT DISTINCT TASK_NAME FROM "COMMIT" WHERE TASK_NAME IS NOT NULL)')
    db.commit()
    log("past db:", db.execute('SELECT COUNT(*) FROM "TASK"').fetchone()[0], "tasks,",
        db.execute('SELECT COUNT(*) FROM "COMMIT"').fetchone()[0], "commit rows")
    db.close()


# ── 2. the indexes of the past ───────────────────────────────────────────────

def build_indexes():
    os.makedirs(FAKE_HOME, exist_ok=True)
    mp = os.path.join(WT, ".svitovyd", "map.txt")
    if not os.path.isfile(mp):
        t = time.time()
        subprocess.run(["svitovyd", "index", WT], env=tool_env(), check=True, capture_output=True)
        log(f"svitovyd map {time.time() - t:.0f} s")
    gdir = os.path.join(GHOME, "past")
    if not os.path.isfile(os.path.join(gdir, "triples.txt")):
        t = time.time()
        subprocess.run(["gamayun", "index", "--db", PAST_DB, "--repo", WT, "--project", "past"],
                       env=tool_env(GAMAYUN_HOME=GHOME), check=True, capture_output=True)
        log(f"gamayun {time.time() - t:.0f} s")
    store = os.path.join(WT, ".simargl")
    if not os.path.isfile(os.path.join(store, "default", "meta.json")):
        t = time.time()
        r = subprocess.run(["simargl", "index", "units", PAST_DB, "--project", "default", "--store-dir", store,
                            "--model", MODEL], env=tool_env(), cwd=WT, capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            sys.exit("simargl index failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        log(f"simargl units {time.time() - t:.0f} s")
    return {"store": store, "project": "default", "gamayun": gdir, "map": mp, "glossary": None, "notes": []}


# ── 3. the D model of the past (exp16.4's recipe) ────────────────────────────

def train_d():
    sys.argv = [sys.argv[0], "--db", PAST_DB, "--clone", WT, "--no-emb"]
    sys.path.insert(0, os.path.join(HERE, "..", "exp16.4"))
    import code2w as c
    from gensim.models import Word2Vec
    t = time.time()
    files = c.code_files()
    text, _, per_file, big = c.task_links(set(files), c.renames())
    top = c.characteristic(files)
    rnd = random.Random(1)
    C = [w[i:i + c.CHUNK] for w in files.values() for i in range(0, len(w), c.CHUNK) if len(w[i:i + c.CHUNK]) >= 3]
    mixed = []
    for f, names in per_file.items():
        for n in names:
            for _ in range(2):
                b = c.words(text[n])[:c.MAX_WORDS] + top[f]
                rnd.shuffle(b)
                mixed.append(b)
    D = C + mixed
    rnd.shuffle(D)
    model = Word2Vec(D, vector_size=100, window=10, min_count=2, sg=0, negative=10, epochs=10, workers=4, seed=1)
    log(f"D model: {len(files)} files, {len(mixed)} bags, vocab {len(model.wv)}, {time.time() - t:.0f} s")
    return model, c.project_vocab(), c, set(files)


# ── 4. raw vs translated ─────────────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", help="jsonl {task, text}: query texts in place of the tasks' own "
                                      "(the paraphrases of a newcomer); results go to results_<name>.txt")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    own = {}
    if a.queries:
        own = {j["task"]: j["text"] for j in map(json.loads, open(a.queries, encoding="utf-8"))}
    suffix = f"_{a.name}" if a.name else ""
    sys.path.insert(0, r"C:\Projects\magura")
    from magura.triangulate import triangulate
    info, cut_date = test_tasks()
    log(f"{len(info)} test tasks, first commit from {cut_date}")
    head, leaked = make_cut(cut_date, info)
    log(f"cut {head[:10]}; test commits already in the cut: {len(leaked)}")
    make_past_db(cut_date, info)
    src = build_indexes()
    model, vocab, c, _ = train_d()
    at_cut = set(git("ls-files", cwd=WT).splitlines())
    totals = Counter()
    rows = []
    share = {"task": [], "query": []}          # how much of the text is the project's own words
    for k, (name, t) in enumerate(info.items(), 1):
        gold = set(t["files"])
        gold_cut = gold & at_cut
        task_text = (t["title"] + "\n" + t["text"]).strip()
        raw = own.get(name, task_text)
        for key, txt in (("task", task_text), ("query", raw)):
            w = c.words(txt)
            share[key].append(sum(x in vocab for x in w) / max(len(w), 1))
        head40 = " ".join(c.words(raw)[:40])
        ex = c.expand(model, head40, "masks", vocab, TOP)
        res = {}
        for kind, q in (("raw", raw), ("translated", raw + "\n" + " ".join(ex))):
            try:
                r = triangulate(q, WT, sources=dict(src), top=TOP, singles=0)
            except Exception as e:
                res[kind] = {"error": str(e)}
                continue
            fused = [x["file"] for x in r["fused"] if not x.get("gone")][:TOP]
            per = {s: [x.get("now") or x["file"] for x in v][:TOP] for s, v in r["tools"].items()}
            res[kind] = {"fused": fused, "per": per, "errors": r.get("errors")}
            for s, lst in [("fused", fused)] + list(per.items()):
                h = len(gold & set(lst))
                totals[(kind, s, "hits")] += h
                totals[(kind, s, "any")] += bool(h)
                totals[(kind, s, "recall")] += h / len(gold) if gold else 0
                totals[(kind, s, "recall_cut")] += len(gold_cut & set(lst)) / len(gold_cut) if gold_cut else 0
        rows.append({"task": name, "title": t["title"], "query": raw if own else None, "gold": sorted(gold),
                     "gold_at_cut": len(gold_cut), "expansion": ex, **res})
        log(f"{k}/{len(info)} {name}: gold {len(gold)} (at cut {len(gold_cut)}); "
            f"raw {len(gold & set(res.get('raw', {}).get('fused', [])))}, "
            f"translated {len(gold & set(res.get('translated', {}).get('fused', [])))}; + {', '.join(ex[:5])}")
    n = len(info)
    with_cut = sum(1 for r in rows if r["gold_at_cut"])
    out = [f"test: the {n} latest tasks (first commit from {cut_date}); cut {head[:10]}; "
           f"test commits already in the cut: {len(leaked)}; tasks with a gold file existing at the cut: {with_cut}",
           f"queries: {a.queries or 'the tasks as written (TITLE + DESCRIPTION_CLEAN)'}; words that are names of "
           f"today's code (svitovyd map): task texts {sum(share['task']) / n:.2f}, queries {sum(share['query']) / n:.2f}", "",
           f"| source | query | gold files in top {TOP} (sum) | tasks with >= 1 | mean recall@{TOP} | mean recall@{TOP}, files existing at the cut |",
           "|---|---|---|---|---|---|"]
    for s in ("fused", "simargl", "gamayun", "svitovyd"):
        for kind in ("raw", "translated"):
            out.append(f"| {s} | {kind} | {totals[(kind, s, 'hits')]} | {totals[(kind, s, 'any')]}/{n} | "
                       f"{totals[(kind, s, 'recall')] / n:.3f} | {totals[(kind, s, 'recall_cut')] / max(with_cut, 1):.3f} |")
    text = "\n".join(out)
    print(text)
    open(os.path.join(HERE, f"results{suffix}.txt"), "w", encoding="utf-8").write(text + "\n")
    with open(os.path.join(HERE, f"tasks{suffix}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
