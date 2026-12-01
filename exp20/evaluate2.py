"""exp20 step 5b — every base × every translator × a weight of the added words.

python evaluate2.py sonar|flink [--models bge-large,granite] [--w 0.1,0.2,0.3,0.5,1]
-> exp20/<p>/per_query2.jsonl, exp20/<p>/results2.md

The words a translator adds are not the user's words: each added word counts W of one query word.
  BM25: the base's terms weigh 1 each (as before), an added term not in the base weighs W.
  Fingerprints: q = normalize(n · e(base) + W · k · e(added words)), n = the base's terms,
                k = the added ones: the same share of the query's weight as in BM25.
W = 1 is the earlier setting (results_<tag>.md: the words appended to the text). The grid is
reported whole; no W is picked on the test tasks. +L = RRF of the base's list with boyan's files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
from collections import Counter, defaultdict

import numpy as np

from common import pdir, wdir, read_jsonl
import bm25
import fingerprint
import code_index
from evaluate import metrics, rrf, modules_of, compare

ADDS = ["B", "RM3", "RND", "ORC"]


class EmbCache:
    def __init__(self, project, key, model):
        self.path = os.path.join(wdir(project), f"qemb2_{key}.pkl")
        self.model = model
        self.c = pickle.load(open(self.path, "rb")) if os.path.exists(self.path) else {}

    def get(self, texts):
        h = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        need = sorted({(x, t) for x, t in zip(h, texts) if x not in self.c})
        if need:
            V = fingerprint.embed(self.model, [t for _, t in need])
            for (x, _), v in zip(need, V):
                self.c[x] = v
            pickle.dump(self.c, open(self.path, "wb"))
        return np.stack([self.c[x] for x in h])


def bm25_weighted(past, base, added, w, n=100, top_tasks=50):
    bt = set(past._terms(base))
    weights = {t: 1.0 for t in bt}
    for t in set(past._terms(" ".join(added))):
        if t not in weights:
            weights[t] = w
    s = Counter()
    for t, wt in weights.items():
        idf = past.idf.get(t)
        if not idf:
            continue
        for d, f in past.post[t]:
            s[d] += wt * idf * f * (bm25.K1 + 1) / (f + bm25.K1 * (1 - bm25.B + bm25.B * past.dl[d] / past.avgdl))
    fs, ms = Counter(), Counter()
    for d, sc in s.most_common(top_tasks):
        files = past.files[d]
        for f in files:
            fs[f] += sc / len(files)
        for m in {bm25.module(f) for f in files}:
            ms[m] += sc / len(files)
    return [f for f, _ in fs.most_common() if f in past.tree][:n], [m for m, _ in ms.most_common(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--models", default="bge-large,granite")
    ap.add_argument("--w", default="0.1,0.2,0.3,0.5,1")
    ap.add_argument("--code", action="store_true", help="+ CODE (BM25 over the code) and FUSE")
    a = ap.parse_args()
    p = a.project
    W = [float(x) for x in a.w.split(",")]
    rows = read_jsonl(os.path.join(pdir(p), "queries2.jsonl"))
    by_base = defaultdict(dict)
    for r in rows:
        by_base[r["base"]][r["task"]] = r
    tasks = sorted(by_base["O"])
    bases = ["O", "OT", "TI"] + sorted(b for b in by_base if b.startswith("G_"))
    bases = [b for b in bases if len(by_base[b]) == len(tasks)]          # complete bases only
    gold_all = json.load(open(os.path.join(pdir(p), "gold.json")))
    past = bm25.Past(p)

    runs = {}     # (retriever, base, cond, W) -> [(files, modules)] in task order
    for b in bases:
        R = [by_base[b][t] for t in tasks]
        runs[("BM25", b, "base", 0)] = [bm25_weighted(past, r["text"], [], 0) for r in R]
        for c in ADDS:
            for w in W:
                runs[("BM25", b, c, w)] = [bm25_weighted(past, r["text"], r["add"][c], w) for r in R]
        print(p, "BM25", b, flush=True)
    for key in [m for m in a.models.split(",") if m]:
        fp = fingerprint.Fingerprints(past, p, key)
        ec = EmbCache(p, key, fp.model)
        name = "FP-" + key
        for b in bases:
            R = [by_base[b][t] for t in tasks]
            eb = ec.get([r["text"] or "empty" for r in R])
            nb = np.array([max(1, len(past._terms(r["text"]))) for r in R], dtype=np.float32)
            runs[(name, b, "base", 0)] = fp.rank(eb)
            for c in ADDS:
                ea = ec.get([" ".join(r["add"][c]) or "empty" for r in R])
                ka = np.array([len(r["add"][c]) for r in R], dtype=np.float32)
                for w in W:
                    q = nb[:, None] * eb + (w * ka)[:, None] * ea
                    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
                    runs[(name, b, c, w)] = fp.rank(q)
            print(p, name, b, flush=True)
    if a.code:
        # CODE: BM25 over the code's files at the cut (code_index.py) — where boyan's words, chosen
        # from the code's own words, can meet what they translate to (exp16.5: svitovyd's gain)
        code = code_index.Code(p)
        for b in bases:
            R = [by_base[b][t] for t in tasks]
            def run(r, c, w):
                fs = code.rank(r["text"], r["add"][c] if c != "base" else (), w)
                return fs, modules_of(fs)
            runs[("CODE", b, "base", 0)] = [run(r, "base", 0) for r in R]
            for c in ADDS:
                for w in W:
                    runs[("CODE", b, c, w)] = [run(r, c, w) for r in R]
            print(p, "CODE", b, flush=True)
        # FUSE: exp17.8 without any pantheon tool — RRF of history BM25, code BM25 and the first
        # fingerprint, each asked with the same query (base, or base + the same added words at W)
        parts = ["BM25", "CODE"] + [r for r in sorted({k[0] for k in runs}) if r.startswith("FP-")][:1]
        for (ret, b, c, w) in [k for k in list(runs) if k[0] == "BM25"]:
            lists = [runs[(x, b, c, w)] for x in parts]
            runs[("FUSE", b, c, w)] = [(rrf(*[l[i][0] for l in lists]), rrf(*[l[i][1] for l in lists]))
                                       for i in range(len(tasks))]
    for (ret, b, c, w) in [k for k in runs if k[2] == "base"]:
        R = [by_base[b][t] for t in tasks]
        runs[(ret, b, "+L", 0)] = [(rrf(f, r["files_boyan"]), rrf(m, modules_of(r["files_boyan"])))
                                   for (f, m), r in zip(runs[(ret, b, "base", 0)], R)]
    if a.code:
        # boyan's files as one more list among the parts (magura's fifth source), with the parts asked
        # raw (+L) or with boyan's words (BL, = exp17.8's "both")
        for b in bases:
            R = [by_base[b][t] for t in tasks]
            for c, w in [("base", 0)] + [("B", w) for w in W]:
                lists = [runs[(x, b, c, w)] for x in parts]
                cond = "+L" if c == "base" else "BL"
                runs[("FUSE", b, cond, w)] = [
                    (rrf(*[l[i][0] for l in lists], r["files_boyan"]),
                     rrf(*[l[i][1] for l in lists], modules_of(r["files_boyan"])))
                    for i, r in enumerate(R)]
    for b in bases:
        R = [by_base[b][t] for t in tasks]
        runs[("boyan", b, "base", 0)] = [(r["files_boyan"], modules_of(r["files_boyan"])) for r in R]

    per = {}
    with open(os.path.join(pdir(p), "per_query2.jsonl"), "w", encoding="utf-8") as f:
        for k, lists in runs.items():
            for t, (files, mods) in zip(tasks, lists):
                g = gold_all[t]
                mf = metrics(files, set(g["exists"]))
                mm = metrics(mods, set(modules_of(g["gold"])))
                per[(k, t)] = (mf, mm)
                f.write(json.dumps({"retriever": k[0], "base": k[1], "cond": k[2], "w": k[3],
                                    "task": t, "file": mf, "module": mm}) + "\n")
    report(p, tasks, bases, by_base, runs, per, W)


def report(p, tasks, bases, by_base, runs, per, W):
    rets = sorted({k[0] for k in runs if k[0] != "boyan"}, key=lambda x: (x != "BM25", x))
    L = [f"# exp20 — {p}: bases × translators × the weight of the added words", "",
         f"{len(tasks)} test tasks. AP over the top 100 (file level: tasks with a gold file that "
         "existed at the cut; module level: every task). An added word weighs W of a query word "
         "(W = 1: the earlier results_<tag>.md, words appended). +L = RRF of the base's list with "
         "boyan's own files (no weight).", "",
         "## The bases", "",
         "| base | words / query | project terms of O it lost (ORC words) | words added by boyan | by RM3 |",
         "|---|---|---|---|---|"]
    for b in bases:
        R = [by_base[b][t] for t in tasks]
        nw = np.mean([len(r["text"].split()) for r in R])
        lost = np.mean([len(r["add"]["ORC"]) for r in R])
        L.append(f"| {b} | {nw:.0f} | {lost:.1f} | {np.mean([len(r['add']['B']) for r in R]):.1f} "
                 f"| {np.mean([len(r['add']['RM3']) for r in R]):.1f} |")
    L.append("")

    def ap(k, level):
        i = 0 if level == "file" else 1
        v = [per[(k, t)][i]["AP"] for t in tasks if per[(k, t)][i] is not None]
        return (np.mean(v), len(v)) if v else (float("nan"), 0)

    for level in ("file", "module"):
        L += [f"## {level} level, AP", ""]
        for ret in rets + ["boyan"]:
            if ret == "boyan":
                L += ["boyan alone: " + ", ".join(f"{b} {ap(('boyan', b, 'base', 0), level)[0]:.3f}"
                                                  for b in bases), ""]
                continue
            L += [f"### {ret}", "", "| base | base AP | +L | " + " | ".join(
                f"{c} W={w:g}" for c in ADDS for w in W) + " |",
                  "|---|---|---|" + "---|" * (len(ADDS) * len(W))]
            for b in bases:
                cells = [f"{ap((ret, b, 'base', 0), level)[0]:.3f}", f"{ap((ret, b, '+L', 0), level)[0]:.3f}"]
                for c in ADDS:
                    for w in W:
                        cells.append(f"{ap((ret, b, c, w), level)[0]:.3f}")
                L.append(f"| {b} | " + " | ".join(cells) + " |")
            L.append("")
        # paired tests: B vs base, B vs RM3, B vs RND, per W; +L vs base
        L += [f"### {level}: paired tests (AP, b − a; Wilcoxon p; better / worse)", "",
              "| retriever | base | comparison | " + " | ".join(f"W={w:g}" for w in W) + " |",
              "|---|---|---|" + "---|" * len(W)]
        i = 0 if level == "file" else 1
        for ret in rets:
            for b in bases:
                for (ca, cb, label) in (("base", "B", "B − base"), ("RM3", "B", "B − RM3"),
                                        ("RND", "B", "B − RND"), ("ORC", "B", "ORC − B")):
                    cells = []
                    for w in W:
                        ka = (ret, b, ca, 0 if ca == "base" else w)
                        kb = (ret, b, cb, w)
                        if label == "ORC − B":
                            ka, kb = kb, (ret, b, "ORC", w)
                        x = [(per[(ka, t)][i]["AP"], per[(kb, t)][i]["AP"]) for t in tasks
                             if per[(ka, t)][i] is not None]
                        c = compare([u for u, _ in x], [v for _, v in x])
                        cells.append(f"{c['diff']:+.3f} p {c['wilcoxon']:.2g} ({c['better']}/{c['worse']})")
                    L.append(f"| {ret} | {b} | {label} | " + " | ".join(cells) + " |")
                ka, kb = (ret, b, "base", 0), (ret, b, "+L", 0)
                x = [(per[(ka, t)][i]["AP"], per[(kb, t)][i]["AP"]) for t in tasks if per[(ka, t)][i] is not None]
                c = compare([u for u, _ in x], [v for _, v in x])
                L.append(f"| {ret} | {b} | +L − base | {c['diff']:+.3f} p {c['wilcoxon']:.2g} "
                         f"({c['better']}/{c['worse']}) |" + " |" * (len(W) - 1))
        L.append("")
    if any(k[0] == "FUSE" for k in runs):
        L += fuse_report(tasks, bases, per, W)
    open(os.path.join(pdir(p), "results2.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("written", os.path.join(pdir(p), "results2.md"))


def fuse_report(tasks, bases, per, W):
    """exp17.8 without the pantheon: FUSE = RRF(history BM25, code BM25, fingerprint)."""
    L = ["## FUSE: RRF of history BM25 + code BM25 + fingerprint (exp17.8 without the pantheon)", "",
         "base = every part asked with the base; B = every part asked with boyan's words at W; "
         "+L = the parts raw + boyan's files as one more list; BL = boyan's words to every part + "
         "boyan's files (exp17.8's 'both'); RM3 / RND = the same with RM3's / random words.", ""]
    for level, i in (("file", 0), ("module", 1)):
        def vals(k):
            return [per[(k, t)][i]["AP"] if per[(k, t)][i] is not None else None for t in tasks]
        def mean(k):
            v = [x for x in vals(k) if x is not None]
            return np.mean(v) if v else float("nan")
        def test(ka, kb):
            x = [(u, v) for u, v in zip(vals(ka), vals(kb)) if u is not None]
            c = compare([u for u, _ in x], [v for _, v in x])
            return f"{c['diff']:+.3f} p {c['wilcoxon']:.2g} ({c['better']}/{c['worse']})"
        L += [f"### {level} level, AP", "",
              "| base | base | +L | " + " | ".join(f"{c} W={w:g}" for c in ("B", "BL", "RM3", "RND") for w in W) + " |",
              "|---|---|---|" + "---|" * (4 * len(W))]
        for b in bases:
            cells = [f"{mean(('FUSE', b, 'base', 0)):.3f}", f"{mean(('FUSE', b, '+L', 0)):.3f}"]
            cells += [f"{mean(('FUSE', b, c, w)):.3f}" for c in ("B", "BL", "RM3", "RND") for w in W]
            L.append(f"| {b} | " + " | ".join(cells) + " |")
        L += ["", f"### {level}: paired tests (b − a; Wilcoxon p; better / worse)", "",
              "| base | comparison | " + " | ".join(f"W={w:g}" for w in W) + " |", "|---|---|" + "---|" * len(W)]
        for b in bases:
            base = ("FUSE", b, "base", 0)
            for label, ka, kb in (("B − base", lambda w: base, lambda w: ("FUSE", b, "B", w)),
                                  ("BL − base", lambda w: base, lambda w: ("FUSE", b, "BL", w)),
                                  ("BL − +L", lambda w: ("FUSE", b, "+L", 0), lambda w: ("FUSE", b, "BL", w)),
                                  ("B − RM3", lambda w: ("FUSE", b, "RM3", w), lambda w: ("FUSE", b, "B", w)),
                                  ("B − RND", lambda w: ("FUSE", b, "RND", w), lambda w: ("FUSE", b, "B", w))):
                L.append(f"| {b} | {label} | " + " | ".join(test(ka(w), kb(w)) for w in W) + " |")
            L.append(f"| {b} | +L − base | {test(base, ('FUSE', b, '+L', 0))} |" + " |" * (len(W) - 1))
        L.append("")
    return L


if __name__ == "__main__":
    main()
