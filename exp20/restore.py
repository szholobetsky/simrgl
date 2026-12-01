"""exp20 — does boyan bring the project's words back? (no retrieval; the words themselves)

python restore.py sonar flink   -> exp20/restore.md

For every base (a degraded query: O−T, the title alone, each model retelling) and every task:
  R      the project terms of O that the base lost (queries2 ORC: words the code knows, < 2 % of past
         tasks, not in the base), as stems
  added  the words a translator adds from the base alone: boyan (D-masks words + 3 names), RM3
         (feedback from BM25 over past tasks, as many words), RND (as many random boyan names)
  recall      |added ∩ R| / |R|                — the lost terms brought back
  gold prec.  share of the added words that are rare words (< 2 % of past tasks) of the files the
              task changed (path words and the names those files define, svitovyd map) — pointing at
              the right code; common path words (sonar, server, main) are left out
  new gold    added gold words not in the base — what the translation newly points at
Paired Wilcoxon B vs RM3 and B vs RND per task. Examples: 3 tasks per base, chosen at random (seed 1)
among the tasks with a lost term — not picked by result.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

from common import HERE, pdir, read_jsonl, words, tests
from evaluate import gold_words
import bm25
from queries import RARE

ADD = ("B", "RM3", "RND")
NAMES = {"OT": "O − project terms (no model)", "TI": "title only",
         "G_qwen36": "qwen3.6 35b, general words", "G_granite3b": "granite4.2 3b, simple words",
         "G_syn_ministral3b": "ministral 3b, wrong synonyms", "G_syn_llama8b": "llama3.1 8b, wrong synonyms"}


def stems(ws):
    return {s for w in ws for s in words(w)}


def main(projects):
    L = ["# exp20 — does boyan bring the project's words back?", "", __doc__.split("\n\n", 1)[1], ""]
    for p in projects:
        gold_all = json.load(open(os.path.join(pdir(p), "gold.json")))
        past = bm25.Past(p)
        rare = lambda w: past.df.get(w, 0) < RARE * past.N
        # only the rare words of the changed files: a path word every file has (sonar, server, main)
        # would reward any project word
        gw = {t: {w for w in ws if rare(w)} for t, ws in gold_words(p, gold_all).items()}
        title = {t["task"]: t["title"] for t in tests(p)}
        by = defaultdict(dict)
        for r in read_jsonl(os.path.join(pdir(p), "queries2.jsonl")):
            by[r["base"]][r["task"]] = r
        L += [f"## {p}", "",
              "| degraded query | tasks with a lost term | lost terms / query | recall B | RM3 | RND | "
              "B vs RM3 p | gold prec. B | RM3 | RND | new gold words / query B | RM3 | RND | B vs RM3 p |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        ex = []
        for b in [x for x in NAMES if x in by]:
            rec, prec, new = defaultdict(list), defaultdict(list), defaultdict(list)
            nl = []
            for t, r in by[b].items():
                R = stems(r["add"]["ORC"])
                G = gw.get(t, set())
                base = set(words(r["text"]))
                for c in ADD:
                    A = stems(r["add"][c])
                    if R:
                        rec[c].append(len(A & R) / len(R))
                    if A:
                        prec[c].append(len(A & G) / len(A))
                    new[c].append(len((A - base) & G))
                if R:
                    nl.append(len(R))
            p_rm3 = stats.wilcoxon(rec["B"], rec["RM3"]).pvalue if rec["B"] else float("nan")
            L.append(f"| {NAMES[b]} | {len(nl)} | {np.mean(nl):.1f} | **{np.mean(rec['B']):.3f}** | "
                     f"{np.mean(rec['RM3']):.3f} | {np.mean(rec['RND']):.3f} | {p_rm3:.2g} | "
                     f"**{np.mean(prec['B']):.3f}** | {np.mean(prec['RM3']):.3f} | {np.mean(prec['RND']):.3f} | "
                     f"**{np.mean(new['B']):.2f}** | {np.mean(new['RM3']):.2f} | {np.mean(new['RND']):.2f} | "
                     f"{stats.wilcoxon(new['B'], new['RM3']).pvalue:.2g} |")
            cand = sorted(t for t, r in by[b].items() if r["add"]["ORC"])
            for t in random.Random(1).sample(cand, min(3, len(cand))):
                r = by[b][t]
                R, G = stems(r["add"]["ORC"]), gw.get(t, set())
                def mark(ws):
                    out = []
                    for w in ws:
                        s = stems([w])
                        out.append(f"**{w}**" if s & R else (f"_{w}_" if s & G else w))
                    return ", ".join(out)
                ex += [f"- **{p} {t}, {NAMES[b]}**",
                       f"  - original title: {title[t]}",
                       f"  - degraded: {r['text'][:220].replace(chr(10), ' / ')}",
                       f"  - lost terms: {', '.join(r['add']['ORC'])}",
                       f"  - boyan: {mark(r['add']['B'])}",
                       f"  - RM3: {mark(r['add']['RM3'])}"]
        L += ["", f"### {p}: examples (**bold** = a lost term brought back, _italic_ = a word of the "
                  "changed files)", ""] + ex + [""]
    open(os.path.join(HERE, "restore.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
