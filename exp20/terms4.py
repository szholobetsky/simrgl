"""exp20 — are the words several translators agree on the project's terms? (the author, 2026-11-29)

python terms4.py sonar flink   -> exp20/terms4.md

Three translators of a degraded query, each a ranked list of words (as stems):
  B    boyan: D-masks words at K + its 3 names (as terms2 / terms3)
  RM3  pseudo-relevance feedback from BM25 over the past tasks
  E3   granite-embedding: the query vs each code word's context (the word, titles of up to 5 past
       tasks that use it, up to 10 identifiers holding it) — terms3's E3
One budget for all, in stems: S = the stems of boyan's list for that query (an identifier
`max_alias_length` is three stems). RM3 and E3 give their first S stems — so here RM3's numbers are
a little higher than in terms2 / terms3, where it got as many WORDS as boyan.

Votes: a stem's votes = in how many of the three lists (each S long) it stands.
  1. precision by votes: of the stems with v votes, the share that are lost terms of the task
  2. the fusion, as with files: stems with 3 votes first, then 2 (within a level by the mean rank in
     the lists that hold it), then the singles in turns (B's best, RM3's best, E3's best, B's second,
     …) until S stems
     V3 = B + RM3 + E3;  V(B,RM3), V(B,E3), V(RM3,E3) = the same with two lists
  ORACLE = per task the best of B, RM3, E3 (the ceiling of choosing one; no method can know it)
R_i = V_i / T_i as in terms2; paired Wilcoxon against RM3 and against B.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from common import HERE, pdir, wdir, read_jsonl, words, stem
import bm25
import fastmasks
from boyan import search as bsearch
from boyan.text import STOP
from terms2 import project_terms, NAMES, KS
from terms3 import Emb, candidates

SINGLE = ("B", "RM3", "E3")
FUSED = {"V3": ("B", "RM3", "E3"), "V(B,RM3)": ("B", "RM3"), "V(B,E3)": ("B", "E3"), "V(RM3,E3)": ("RM3", "E3")}
SHOW = SINGLE + ("ORACLE",) + tuple(FUSED)


def stems_of(ws):
    out = []
    for w in ws:
        for s in words(w):
            if s not in out:
                out.append(s)
    return out


def fuse(lists, S):
    rank = defaultdict(list)
    for lst in lists:
        for i, s in enumerate(lst):
            rank[s].append(i)
    out = []
    for v in range(len(lists), 1, -1):
        out += sorted((s for s, r in rank.items() if len(r) == v), key=lambda s: np.mean(rank[s]))
    have = set(out)
    i = 0
    while len(out) < S and any(i < len(l) for l in lists):
        for lst in lists:
            if i < len(lst) and lst[i] not in have:
                out.append(lst[i])
                have.add(lst[i])
        i += 1
    return out[:S]


def wil(a, b):
    a, b = np.array(a), np.array(b)
    return stats.wilcoxon(a, b).pvalue if np.any(a != b) else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="+")
    a = ap.parse_args()
    fastmasks.patch()
    L = ["# exp20 — do the translators' agreed words restore more terms?", "", __doc__.split("\n\n", 1)[1], ""]
    for p in a.projects:
        past = bm25.Past(p)
        terms = project_terms(p, past)
        cand = candidates(p, past)
        stems_ = sorted(cand)
        tasks_of = defaultdict(list)
        for t in reversed(past.order):
            for w in past.tf[t]:
                if len(tasks_of[w]) < 5:
                    tasks_of[w].append(t)
        emb = Emb(p)
        ctx = []
        for s in stems_:
            word, ids = cand[s]
            titles = [past.text[t].split("\n", 1)[0] for t in tasks_of.get(s, [])]
            ctx.append(f"{word}. " + " | ".join(titles) + (" | code: " + ", ".join(ids) if ids else ""))
        Cv = emb.get(ctx)
        ix = bsearch.Index(os.path.join(wdir(p), "boyan"))
        by = defaultdict(dict)
        for r in read_jsonl(os.path.join(pdir(p), "queries2.jsonl")):
            by[r["base"]][r["task"]] = r
        O = by["O"]
        tasks = {}
        for b in [x for x in NAMES if x in by]:
            for t, r in by[b].items():
                lost = {w for w in words(O[t]["text"]) if w in terms} - set(words(r["text"]))
                if lost:
                    tasks[(b, t)] = lost
        e3 = {}
        for (b, t) in tasks:
            txt = by[b][t]["text"]
            if not txt:
                e3[(b, t)] = []
                continue
            qs = set(words(txt))
            ok = np.array([s not in qs for s in stems_])
            sc = Cv @ emb.get([txt])[0]
            e3[(b, t)] = [cand[stems_[i]][0] for i in np.argsort(-np.where(ok, sc, -9))[:200]]
        print(p, len(tasks), "queries", flush=True)
        L += [f"## {p}", ""]
        for k in KS:
            R = defaultdict(lambda: defaultdict(list))
            P = defaultdict(lambda: Counter())          # (base, votes) -> proposed / lost
            Ss = defaultdict(list)
            for b in [x for x in NAMES if x in by]:
                for t, r in by[b].items():
                    if (b, t) not in tasks:
                        continue
                    lost = tasks[(b, t)]
                    txt = r["text"]
                    bn = [n["name"] for n in ix.search(txt, with_words=False)["names"]] if txt else []
                    dm = ix.expand(txt, top=k) if txt else []
                    B = stems_of(dm + bn)
                    S = len(B)
                    Ss[b].append(S)
                    lists = {"B": B,
                             "RM3": stems_of(past.rm3_terms(txt, S + 10))[:S] if txt and S else [],
                             "E3": stems_of(e3[(b, t)])[:S]}
                    for c in SINGLE:
                        R[b][c].append(len(set(lists[c]) & lost) / len(lost))
                    R[b]["ORACLE"].append(max(R[b][c][-1] for c in SINGLE))
                    for c, parts in FUSED.items():
                        R[b][c].append(len(set(fuse([lists[x] for x in parts], S)) & lost) / len(lost))
                    votes = Counter(s for c in SINGLE for s in set(lists[c]))
                    for s, v in votes.items():
                        P[(b, v)]["n"] += 1
                        P[(b, v)]["hit"] += s in lost
                        P[("all", v)]["n"] += 1
                        P[("all", v)]["hit"] += s in lost
                print(p, k, "done", flush=True)
            L += [f"### {p}, K = {k}: mean R_i (p against RM3 / against B)", "",
                  "| degraded query | tasks | S stems (mean) | " + " | ".join(SHOW) + " |",
                  "|---|---|---|" + "---|" * len(SHOW)]
            for b in [x for x in NAMES if x in by]:
                cells = []
                for c in SHOW:
                    m = np.mean(R[b][c])
                    if c in ("RM3", "ORACLE"):
                        cells.append(f"{m:.3f}")
                    elif c == "B":
                        cells.append(f"{m:.3f} ({wil(R[b]['B'], R[b]['RM3']):.2g})")
                    else:
                        cells.append(f"{m:.3f} ({wil(R[b][c], R[b]['RM3']):.2g} / {wil(R[b][c], R[b]['B']):.2g})")
                L.append(f"| {NAMES[b]} | {len(R[b]['B'])} | {np.mean(Ss[b]):.1f} | " + " | ".join(cells) + " |")
            L += ["", f"#### {p}, K = {k}: precision by votes — of the stems proposed by v of B / RM3 / E3, "
                  "the share that are lost terms (hits / proposed)", "",
                  "| degraded query | 1 vote | 2 votes | 3 votes |", "|---|---|---|---|"]
            for b in [x for x in NAMES if x in by] + ["all"]:
                cell = []
                for v in (1, 2, 3):
                    c = P[(b, v)]
                    cell.append(f"{c['hit'] / c['n']:.3f} ({c['hit']} / {c['n']})" if c["n"] else "—")
                L.append(f"| {NAMES.get(b, 'all six')} | " + " | ".join(cell) + " |")
            L.append("")
    open(os.path.join(HERE, "terms4.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(L))


if __name__ == "__main__":
    main()
