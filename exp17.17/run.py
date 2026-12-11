"""exp17.17 — exp17.16 on a second project: SonarQube. Does boyan's vote / 20 (D-masks + rare RM3 words, what
magura asks for since 2026-12-06) beat its 10 D-masks words in magura's search there too?

The stand is exp20's SonarQube cut (C:\\Projects\\Data\\exp20\\sonar: the repository at the cut `98894e1b6e6f`,
past.db, the svitovyd map, boyan's index built 2026-11-28 — tasks.db, D-masks model); the 200 test tasks with the
latest first commit and their gold (exp20 `sonar/gold.json`: every file the task changed). Built here, on the
past only: simargl's index of past tasks (granite-embedding:30m) and gamayun's ontology. Three kinds of query
(exp20 `sonar/queries2.jsonl`, `subst_ministral3b.jsonl`):
  O         title + description as the developers wrote them (800 characters)
  G_qwen36  the same retold by qwen3.6:35b-a3b in general words, without the product's terms
  S_syn     the project's terms of O replaced by a synonym (ministral-3:3b, put in mechanically)
Variants (magura's fused top 10, simargl + gamayun + svitovyd, boyan's names' files as the fifth list):
  A     plain magura, no boyan
  M10   boyan's 10 D-masks words in the query
  V20   boyan's vote, 20 words (search(words_mode="vote", top_words=20) — the product)

Run:  python run.py      (resumable: tasks.jsonl)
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
sys.path[:0] = [r"C:\Projects\boyan", r"C:\Projects\magura"]
D = r"C:\Projects\Data\exp20\sonar"
REPO = os.path.join(D, "repo")
PAST = os.path.join(D, "past.db")
E20 = os.path.join(HERE, "..", "exp20", "sonar")
FAKE_HOME = os.path.join(D, "home17")
GHOME = os.path.join(D, "gamayun_home")
STORE = os.path.join(D, "simargl")
MAP = os.path.join(REPO, ".svitovyd", "sonar", "map.txt")
MODEL = "ollama://granite-embedding:30m"
OUT = os.path.join(HERE, "tasks.jsonl")
TOP = 10
QSETS = [("O", "as written"), ("G_qwen36", "general words (qwen3.6)"), ("S_syn", "terms -> synonyms")]
VARIANTS = {"M10": ("masks", 10), "V20": ("vote", 20)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sign_p(b, w):
    n, k = b + w, min(b, w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def env(**extra):
    return dict(os.environ, USERPROFILE=FAKE_HOME, HOME=FAKE_HOME, PYTHONUTF8="1", **extra)


def build():
    os.makedirs(FAKE_HOME, exist_ok=True)
    assert os.path.isfile(MAP), MAP
    gdir = os.path.join(GHOME, "sonar_past")
    if not os.path.isfile(os.path.join(gdir, "triples.txt")):
        t = time.time()
        r = subprocess.run(["gamayun", "index", "--db", PAST, "--repo", REPO, "--project", "sonar_past"],
                           env=env(GAMAYUN_HOME=GHOME), capture_output=True, text=True, encoding="utf-8")
        if r.returncode or not os.path.isfile(os.path.join(gdir, "triples.txt")):
            sys.exit("gamayun failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        log(f"gamayun {time.time() - t:.0f} s")
    if not os.path.isfile(os.path.join(STORE, "default", "meta.json")):
        t = time.time()
        r = subprocess.run(["simargl", "index", "units", PAST, "--project", "default", "--store-dir", STORE,
                            "--model", MODEL], env=env(), cwd=REPO, capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            sys.exit("simargl index failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        log(f"simargl units {time.time() - t:.0f} s")
    return {"store": STORE, "project": "default", "gamayun": gdir, "map": MAP, "glossary": None, "notes": []}


def queries():
    q2 = [json.loads(l) for l in open(os.path.join(E20, "queries2.jsonl"), encoding="utf-8")]
    out = {b: {r["task"]: r["text"] for r in q2 if r["base"] == b} for b in ("O", "G_qwen36")}
    sub = [json.loads(l) for l in open(os.path.join(E20, "subst_ministral3b.jsonl"), encoding="utf-8")]
    out["S_syn"] = {r["task"]: r["texts"]["S_syn"] for r in sub if r["texts"].get("S_syn")}
    return out


def main():
    t0 = time.time()
    src = build()
    from boyan.search import Index
    from magura.triangulate import triangulate
    ix = Index(os.path.join(D, "boyan"))
    log("boyan:", ix.meta.get("names"), "names, masks", ix.meta.get("masks"), "tasks.db", ix.has_tasks)
    gold = json.load(open(os.path.join(E20, "gold.json"), encoding="utf-8"))
    Q = queries()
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
            r = triangulate(q, REPO, tools=tools, sources=sources, top=TOP, singles=0, words=False)
            if r.get("errors"):
                log("source errors:", r["errors"])
            return [x["file"] for x in r["fused"] if not x.get("gone")][:TOP]
        except Exception as e:
            log("triangulate failed:", e)
            return []

    with open(OUT, "a", encoding="utf-8") as f:
        for b, _ in QSETS:
            tasks = [t for t in gold if t in Q[b] and gold[t]["gold"]]
            for k, t in enumerate(tasks, 1):
                if (b, t) in done:
                    continue
                q = Q[b][t]
                s = ix.search(q, k=50, with_words=False)
                files = [x["file"] for x in s["files"]]
                row = {"set": b, "task": t, "gold": gold[t]["gold"], "exists": gold[t]["exists"],
                       "names": [x["name"] for x in s["names"]], "A": tri(q, None)}
                for v, (mode, n) in VARIANTS.items():
                    w = ix.expand(q, n, mode)
                    row[v + "_words"] = w
                    row[v] = tri(q + "\n" + " ".join(w), files)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                done[(b, t)] = row
                if k % 20 == 0:
                    log(f"{b}: {k}/{len(tasks)}")
    report(list(done.values()), time.time() - t0)


def report(rows, secs):
    hits = lambda r, v: len(set(r["gold"]) & set(r[v]))
    vs = ["A"] + list(VARIANTS)
    by = defaultdict(list)
    for r in rows:
        by[r["set"]].append(r)
    out = ["# exp17.17 — boyan's words on SonarQube: 10 D-masks words vs the vote, 20 words", "",
           "A plain magura · M10 boyan's 10 D-masks words · V20 boyan's vote (D-masks + rare RM3), 20 words;",
           "boyan's names' files the fifth list in M10 and V20. Gold = every file the task changed.", "",
           "## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10", "",
           "| queries | " + " | ".join(vs) + " |", "|---|" + "---|" * len(vs)]
    for b, label in QSETS:
        rs = by[b]
        cells = []
        for v in vs:
            h = [hits(r, v) for r in rs]
            cells.append(f"{sum(h)} · {sum(1 for x in h if x)} · {sum(x / len(r['gold']) for x, r in zip(h, rs)) / max(len(rs), 1):.3f}")
        out.append(f"| {label} ({len(rs)}) | " + " | ".join(cells) + " |")
    pairs = [("M10", "A"), ("V20", "A"), ("V20", "M10")]
    out += ["", "## Per task: better / worse (sign test p)", "",
            "| queries | " + " | ".join(f"{x} vs {y}" for x, y in pairs) + " |", "|---|" + "---|" * len(pairs)]
    allp = defaultdict(lambda: [0, 0])
    for b, label in QSETS:
        rs = by[b]
        cells = []
        for x, y in pairs:
            bt = sum(1 for r in rs if hits(r, x) > hits(r, y))
            w = sum(1 for r in rs if hits(r, x) < hits(r, y))
            allp[(x, y)][0] += bt
            allp[(x, y)][1] += w
            cells.append(f"{bt} / {w} (p = {sign_p(bt, w):.3f})")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("| all | " + " | ".join(f"{bt} / {w} (p = {sign_p(bt, w):.3f})" for bt, w in (allp[p] for p in pairs)) + " |")
    out += ["", f"total {secs:.0f} s"]
    text = "\n".join(out)
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
