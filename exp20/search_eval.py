"""exp20 — do the restored words lead to the right files? (the author, 2026-11-30: a word that is not the
lost term — `alias` for "table name length" — may still lead an agent to the file to start from)

python search_eval.py sonar flink   -> exp20/search_eval.md

Every degraded query (OT, TI, the four retellings of queries2, the three substitutions of subst.py),
every task with a gold file that exists at the cut. The words added at K = 10 (as the product runs),
budget in stems S = the stems of boyan's list (as terms4 / subst_eval):
  none   the degraded query alone          ORC   + the lost terms themselves (the ceiling of restoring)
  B  DM  RM3  E3  V3  V4                   (terms4 / subst_eval)
Added stems weigh W = 0.3 of a query word (README §7.0's weighting) and are given as stems (not
re-stemmed). Retrievers:
  CODE   BM25 over the files at the cut (path words + identifier words; code_index.py)
  HIST   BM25 over the past tasks, the files of the 50 best voted by score / their file count (BugLocator)
  FUSE   RRF(CODE, HIST)
  FUSE+N RRF(CODE, HIST, boyan's names' files for the degraded query) — the names lead to files
Measures: AP over the top 100 and R@10 against the gold files that exist at the cut; paired Wilcoxon
against `none` (did adding words help) and against RM3.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse, stats

from common import HERE, pdir, wdir, read_jsonl, words, stem
import bm25
import code_index
import fastmasks
from evaluate import metrics, rrf
from boyan import search as bsearch
from boyan.text import STOP
from terms2 import project_terms
from terms3 import Emb, candidates
from terms4 import stems_of, fuse

W = 0.3
K = 10
BASES = {"O": "O (original, reference)", "OT": "O − terms (rule)", "TI": "title only",
         "G_qwen36": "qwen3.6, general words", "G_granite3b": "granite 3b, simple words",
         "G_syn_ministral3b": "ministral 3b, wrong synonyms", "G_syn_llama8b": "llama 8b, wrong synonyms",
         "S_syn": "terms → synonym", "S_gen": "terms → generic word", "S_desc": "terms → description"}
ADDS = ("none", "ORC", "B", "DM", "RM3", "E3", "V3", "V4")
RETR = ("CODE", "HIST", "FUSE", "FUSE+N")


def code_rank(code, base, added, n=100):
    weights = {t: 1.0 for t in set(code_index._terms(base))}
    for t in added:
        weights.setdefault(t, W)
    idx = [(code.vocab[t], x) for t, x in weights.items() if t in code.vocab]
    if not idx:
        return []
    q = sparse.csc_matrix((np.array([x for _, x in idx], np.float32), ([j for j, _ in idx], [0] * len(idx))),
                          shape=(code.M.shape[1], 1))
    s = (code.M @ q).toarray().ravel()
    top = np.argpartition(-s, min(n, len(s) - 1))[:n]
    top = top[np.argsort(-s[top])]
    return [code.files[i] for i in top if s[i] > 0]


def hist_rank(past, base, added, n=100, top_tasks=50):
    weights = {t: 1.0 for t in set(past._terms(base))}
    for t in added:
        weights.setdefault(t, W)
    s = Counter()
    for t, wt in weights.items():
        idf = past.idf.get(t)
        if not idf:
            continue
        for d, f in past.post[t]:
            s[d] += wt * idf * f * (bm25.K1 + 1) / (f + bm25.K1 * (1 - bm25.B + bm25.B * past.dl[d] / past.avgdl))
    fs = Counter()
    for d, sc in s.most_common(top_tasks):
        for f in past.files[d]:
            fs[f] += sc / len(past.files[d])
    return [f for f, _ in fs.most_common() if f in past.tree][:n]


def wil(a, b):
    a, b = np.array(a), np.array(b)
    return stats.wilcoxon(a, b).pvalue if np.any(a != b) else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="+")
    ap.add_argument("--tag", default="ministral3b", help="subst_<tag>.jsonl")
    a = ap.parse_args()
    fastmasks.patch()
    L = ["# exp20 — do the restored words lead to the right files?", "", __doc__.split("\n\n", 1)[1], ""]
    for p in a.projects:
        past = bm25.Past(p)
        code = code_index.Code(p)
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
        gold_all = json.load(open(os.path.join(pdir(p), "gold.json")))
        gold = {t: set(g["exists"]) for t, g in gold_all.items() if g.get("exists")}
        by = defaultdict(dict)
        for r in read_jsonl(os.path.join(pdir(p), "queries2.jsonl")):
            if r["base"] in BASES:
                by[r["base"]][r["task"]] = r["text"]
        sp = os.path.join(pdir(p), f"subst_{a.tag}.jsonl")
        if os.path.exists(sp):
            for r in read_jsonl(sp):
                for b in ("S_syn", "S_gen", "S_desc"):
                    by[b][r["task"]] = r["texts"][b]
        O = by["O"]
        keys = [(b, t) for b in BASES for t in sorted(by[b]) if t in gold and by[b][t]]
        emb.get(sorted({by[b][t] for b, t in keys}))
        print(p, len(keys), "queries,", len(gold), "tasks with gold", flush=True)
        M = defaultdict(lambda: defaultdict(list))           # (base, retr, add) -> [AP], [R@10]
        for i, (b, t) in enumerate(keys):
            txt = by[b][t]
            qs = set(words(txt))
            lost = {w for w in words(O[t]) if w in terms} - qs
            res = ix.search(txt, with_words=False)
            bn = [n["name"] for n in res["names"]]
            nfiles = [f["file"] for f in res["files"]]
            dm = ix.expand(txt, top=K)
            B = stems_of(dm + bn)
            S = len(B)
            ok = np.array([s not in qs for s in stems_])
            e3 = [cand[stems_[j]][0] for j in np.argsort(-np.where(ok, Cv @ emb.get([txt])[0], -9))[:200]]
            lists = {"B": B, "DM": stems_of(ix.expand(txt, top=K + 20))[:S], "NM": stems_of(bn),
                     "RM3": stems_of(past.rm3_terms(txt, S + 10))[:S] if S else [], "E3": stems_of(e3)[:S]}
            added = {"none": [], "ORC": sorted(lost), "B": B, "DM": lists["DM"], "RM3": lists["RM3"],
                     "E3": lists["E3"], "V3": fuse([B, lists["RM3"], lists["E3"]], S),
                     "V4": fuse([stems_of(dm), lists["NM"], lists["RM3"], lists["E3"]], S)}
            for c in ADDS:
                if b == "O" and c != "none":
                    continue
                cr = code_rank(code, txt, added[c])
                hr = hist_rank(past, txt, added[c])
                runs = {"CODE": cr, "HIST": hr, "FUSE": rrf(cr, hr), "FUSE+N": rrf(cr, hr, nfiles)}
                for r, ranked in runs.items():
                    m = metrics(ranked, gold[t])
                    M[(b, r, c)]["AP"].append(m["AP"])
                    M[(b, r, c)]["R10"].append(m["R@10"])
            if i % 200 == 0:
                print(p, i, "/", len(keys), flush=True)
        L += [f"## {p}", "", f"{len(gold)} tasks with a gold file at the cut.", ""]
        for r in RETR:
            for meas, name in (("AP", "AP over the top 100"), ("R10", "R@10")):
                L += [f"### {p} · {r} · {name} (p of the paired Wilcoxon: against none / against RM3)", "",
                      "| degraded query | tasks | " + " | ".join(ADDS) + " |", "|---|---|" + "---|" * len(ADDS)]
                for b in BASES:
                    if not M[(b, r, "none")][meas]:
                        continue
                    base_v = M[(b, r, "none")][meas]
                    cells = []
                    for c in ADDS:
                        v = M[(b, r, c)][meas]
                        if not v:
                            cells.append("—")
                        elif c == "none":
                            cells.append(f"{np.mean(v):.3f}")
                        elif c in ("ORC", "RM3"):
                            cells.append(f"{np.mean(v):.3f} ({wil(v, base_v):.2g})")
                        else:
                            cells.append(f"{np.mean(v):.3f} ({wil(v, base_v):.2g} / {wil(v, M[(b, r, 'RM3')][meas]):.2g})")
                    L.append(f"| {BASES[b]} | {len(base_v)} | " + " | ".join(cells) + " |")
                L.append("")
    open(os.path.join(HERE, "search_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("written search_eval.md")


if __name__ == "__main__":
    main()
