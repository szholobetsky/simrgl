"""exp20 — the restoration of the project's TERMS, with a term defined as the author asked
(2026-11-29: "terms are words that occur often and encode a file / module well": AL06, dbt templater,
license window, rule20).

python terms2.py sonar flink [--show 15]   -> exp20/terms2.md

A word w (identifier-split, stemmed, as everywhere in exp20) is a TERM of the project when, fixed
before computing anything:
  1. the code knows it: a part of an identifier the code defines (svitovyd's map of the cut, the
     same source as `svitovyd keywords index`) or a word of a tracked path;
  2. it is frequent in the tracker: at least MIN_TASKS past tasks use it;
  3. it encodes a place: there is a file or a folder f (any level) that at least MIN_SHARE of the
     past tasks using w changed, and at least MIN_LIFT times as often as past tasks in general
     change f (the lift; without it a hub such as sonar's core.properties, changed by every third
     UI task, made `button`, `help`, `title` "terms": v1, kept as terms2_v1.md).
Not boyan's vocabulary (that would test boyan on its own words).

For each task and each degraded query:
  T_i  the terms of O that are not in the degraded query (the base: what was removed or replaced)
  V_i  how many of them are among boyan's words for the degraded query (D-masks words at K + the
       3 names), the same for RM3 / random names with as many words
  R_i  = V_i / T_i; reported: the mean R_i over the tasks with T_i >= 1, and sum V / sum T.
boyan's words at K = 10 (as the product runs) and K = 20, 50 (D-masks asked for more guesses;
fastmasks.py, identical to boyan's own); RM3 and random get as many words as boyan at that K.
"""
from __future__ import annotations

import argparse
import os
import random
from collections import Counter, defaultdict

import numpy as np

from common import HERE, pdir, wdir, read_jsonl, words
import bm25
import fastmasks
from boyan import search as bsearch, corpus
from boyan.text import STOP

MIN_TASKS = 5
MIN_SHARE = 1 / 3
MIN_LIFT = 5
KS = (10, 20, 50)
NAMES = {"OT": "O − terms (rule)", "TI": "title only", "G_qwen36": "qwen3.6, general words",
         "G_granite3b": "granite 3b, simple words", "G_syn_ministral3b": "ministral 3b, wrong synonyms",
         "G_syn_llama8b": "llama 8b, wrong synonyms"}


def project_terms(p, past):
    defines, _ = corpus.read_map(os.path.join(wdir(p), "repo", ".svitovyd", p, "map.txt"))
    known = set()
    for f, names in defines.items():
        known.update(words(f.replace("/", " ").replace(".", " ")))
        for n in names:
            known.update(words(n))
    for f in past.tree:
        known.update(words(f.replace("/", " ").replace(".", " ")))
    def places(t):
        out = set()
        for f in past.files[t]:
            out.add(f)
            parts = f.split("/")
            out.update("/".join(parts[:i]) + "/" for i in range(1, len(parts)))
        return out
    pl = {t: places(t) for t in past.order}
    base = Counter(x for t in past.order for x in pl[t])
    N = len(past.order)
    tasks_of = defaultdict(list)
    for t in past.order:
        for w in set(past._terms(past.text[t])):
            tasks_of[w].append(t)
    terms = {}
    for w, ts in tasks_of.items():
        if w not in known or w in STOP or len(w) < 2 or len(ts) < MIN_TASKS:
            continue
        c = Counter(x for t in ts for x in pl[t])
        best = None
        for f, n in c.items():
            share = n / len(ts)
            if share >= MIN_SHARE and share / (base[f] / N) >= MIN_LIFT:
                if best is None or (share, -len(f)) > (best[1], -len(best[2])):
                    best = (len(ts), round(share, 2), f)
        if best:
            terms[w] = best
    return terms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="+")
    ap.add_argument("--show", type=int, default=15)
    a = ap.parse_args()
    fastmasks.patch()
    L = ["# exp20 — restoring the project's terms", "", __doc__.split("\n\n", 1)[1], ""]
    for p in a.projects:
        past = bm25.Past(p)
        terms = project_terms(p, past)
        ix = bsearch.Index(os.path.join(wdir(p), "boyan"))
        names = sorted(ix.names)
        by = defaultdict(dict)
        for r in read_jsonl(os.path.join(pdir(p), "queries2.jsonl")):
            by[r["base"]][r["task"]] = r
        L += [f"## {p}", "", f"{len(terms)} terms (of {len(past.df)} words of past tasks). "
              f"A sample, by number of past tasks:", ""]
        top = sorted(terms.items(), key=lambda kv: -kv[1][0])
        smp = top[:a.show] + random.Random(1).sample(top[a.show:], min(a.show, len(top) - a.show))
        L += [", ".join(f"`{w}` ({n} tasks, {s:.0%} change `{f}`)" for w, (n, s, f) in smp), ""]
        L += ["| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | "
              + " | ".join(f"mean R_i K={k}: boyan / RM3 / random" for k in KS)
              + " | sum V / sum T, boyan K=10 |",
              "|---|---|---|" + "---|" * len(KS) + "---|"]
        ex = []
        O = by["O"]
        for b in [x for x in NAMES if x in by]:
            R = defaultdict(list)
            sv = st = 0
            nt = []
            for t, r in by[b].items():
                ot = {w for w in words(O[t]["text"]) if w in terms}
                lost = ot - set(words(r["text"]))
                if not lost:
                    continue
                nt.append(len(lost))
                txt = r["text"]
                bn = [n["name"] for n in ix.search(txt, with_words=False)["names"]] if txt else []
                for k in KS:
                    bw = (ix.expand(txt, top=k) if txt else []) + bn
                    B = {s for w in bw for s in words(w)}
                    nk = len(bw)
                    rm3 = past.rm3_terms(txt, nk) if txt and nk else []
                    rnd = random.Random(t + b).sample(names, min(nk, len(names)))
                    for c, ws in (("B", B), ("RM3", {s for w in rm3 for s in words(w)}),
                                  ("RND", {s for w in rnd for s in words(w)})):
                        R[(c, k)].append(len(ws & lost) / len(lost))
                    if k == 10:
                        sv += len(B & lost)
                        st += len(lost)
                        if len(ex) < 400:
                            ex.append((b, t, sorted(lost), sorted(B & lost)))
            cells = [f"{np.mean(R[('B', k)]):.3f} / {np.mean(R[('RM3', k)]):.3f} / {np.mean(R[('RND', k)]):.3f}"
                     for k in KS]
            L.append(f"| {NAMES[b]} | {len(nt)} | {np.mean(nt):.2f} | " + " | ".join(cells)
                     + f" | {sv} / {st} = {sv / st:.3f} |")
            print(p, b, "done", flush=True)
        L += ["", f"### {p}: examples (random, seed 1): the lost terms → those boyan (K = 10) brought back", ""]
        for b, t, lost, got in random.Random(1).sample(ex, min(12, len(ex))):
            L.append(f"- {t}, {NAMES[b]}: lost {', '.join(lost)} → back: {', '.join(got) or '—'}")
        L.append("")
    open(os.path.join(HERE, "terms2.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
