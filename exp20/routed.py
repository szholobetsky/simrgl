"""exp20 — routed fusion: boyan's words only to the code search (exp16.5 part 1: "only svitovyd
translated, simargl and gamayun raw: 146" — the gain without the loss).

python routed.py sonar|flink [--w 0.3,0.5]  -> exp20/<p>/results_routed.md

Parts: history BM25 (base), FP-bge-large (base), CODE (base, or + an added list at W).
  R0  = RRF(history, FP, CODE base)                     the three, no translator
  RB  = RRF(history, FP, CODE + boyan's words)          words routed to the code only
  RL  = RRF(history, FP, CODE base, boyan's files)      boyan as one more list (magura's fifth)
  RBL = RRF(history, FP, CODE + boyan's words, boyan's files)   both (exp17.8's "both", routed)
  RR3 / RRN = RB with RM3's / random words instead of boyan's (controls)
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from common import pdir, read_jsonl
import bm25
import code_index
import fingerprint
from evaluate import metrics, rrf, modules_of, compare
from evaluate2 import EmbCache, bm25_weighted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--w", default="0.2,0.3,0.5")
    a = ap.parse_args()
    p = a.project
    W = [float(x) for x in a.w.split(",")]
    by_base = defaultdict(dict)
    for r in read_jsonl(os.path.join(pdir(p), "queries2.jsonl")):
        by_base[r["base"]][r["task"]] = r
    tasks = sorted(by_base["O"])
    bases = ["O", "OT", "TI"] + sorted(b for b in by_base if b.startswith("G_"))
    gold = json.load(open(os.path.join(pdir(p), "gold.json")))
    past = bm25.Past(p)
    code = code_index.Code(p)
    fp = fingerprint.Fingerprints(past, p, "bge-large")
    ec = EmbCache(p, "bge-large", fp.model)
    res = {}            # (base, cond) -> [(file metrics, module metrics)]
    for b in bases:
        R = [by_base[b][t] for t in tasks]
        hist = [bm25_weighted(past, r["text"], [], 0)[0] for r in R]
        emb = [f for f, _ in fp.rank(ec.get([r["text"] or "empty" for r in R]))]
        c0 = [code.rank(r["text"]) for r in R]
        lists = {"R0": [[h, e, c] for h, e, c in zip(hist, emb, c0)],
                 "RL": [[h, e, c, r["files_boyan"]] for h, e, c, r in zip(hist, emb, c0, R)]}
        for w in W:
            for name, add in (("RB", "B"), ("RR3", "RM3"), ("RRN", "RND")):
                cw = [code.rank(r["text"], r["add"][add], w) for r in R]
                lists[f"{name} W={w:g}"] = [[h, e, c] for h, e, c in zip(hist, emb, cw)]
                if add == "B":
                    lists[f"RBL W={w:g}"] = [[h, e, c, r["files_boyan"]] for h, e, c, r in zip(hist, emb, cw, R)]
        for cond, ls in lists.items():
            out = []
            for t, parts in zip(tasks, ls):
                fs = rrf(*parts)
                out.append((metrics(fs, set(gold[t]["exists"])), metrics(modules_of(fs), set(modules_of(gold[t]["gold"])))))
            res[(b, cond)] = out
        print(p, b, flush=True)
    conds = list(lists)
    L = [f"# exp20 — {p}: routed fusion (boyan's words to the code search only)", "", __doc__.split("\n\n", 1)[1], ""]
    for level, i in (("file", 0), ("module", 1)):
        def vals(k):
            return [x[i]["AP"] if x[i] is not None else None for x in res[k]]
        L += [f"## {level} level, AP", "", "| base | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for b in bases:
            L.append(f"| {b} | " + " | ".join(f"{np.mean([v for v in vals((b, c)) if v is not None]):.3f}" for c in conds) + " |")
        L += ["", f"### {level}: paired (b − a; Wilcoxon p; better / worse)", "", "| base | comparison | result |", "|---|---|---|"]
        for b in bases:
            pairs = [("RL", "R0")] + [(f"{x} W={w:g}", y) for w in W for x, y in
                                      (("RB", "R0"), ("RBL", "R0"), ("RBL", "RL"))] + \
                    [(f"RB W={w:g}", f"{c} W={w:g}") for w in W for c in ("RR3", "RRN")]
            for kb, ka in pairs:
                ka2 = ka if ka in ("R0", "RL") else ka
                x = [(u, v) for u, v in zip(vals((b, ka2)), vals((b, kb))) if u is not None]
                c = compare([u for u, _ in x], [v for _, v in x])
                L.append(f"| {b} | {kb} − {ka2} | {c['diff']:+.3f} p {c['wilcoxon']:.2g} ({c['better']}/{c['worse']}) |")
        L.append("")
    open(os.path.join(pdir(p), "results_routed.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("written")


if __name__ == "__main__":
    main()
