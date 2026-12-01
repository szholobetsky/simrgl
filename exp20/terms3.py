"""exp20 — a bridge from the world's words to the project's terms (the author's idea, 2026-11-29).

python terms3.py sonar flink   -> exp20/terms3.md

A substituted word (linter -> checker) cannot be translated back from the project's own texts: the
project never says `checker`. A general embedding model (granite-embedding:30m, Ollama, local) knows
that checker ~ linter ~ verifier; the project knows which of those it uses. So:

  candidates  every word the code knows (parts of the identifiers the code defines, svitovyd map, and
              path words; >= 3 letters, not a stop word, not in the query) — NOT the term list the
              measure scores (variant (a), agreed: the method must not choose from the answer set)
  E1  the degraded query (whole) vs each candidate word embedded alone (exp17.12's GW)
  E2  each FOREIGN word of the query (one the project never uses: not in past tasks, not in the code;
      all the query's words when there is none) vs each candidate alone; a candidate's score = its
      best cosine over those words
  E3  the degraded query vs each candidate's CONTEXT: the word, the titles of up to 5 past tasks that
      use it, and up to 10 identifiers of the code that hold it

Compared on the same measure as terms2 (T_i lost terms, V_i brought back, R_i = V_i / T_i) with the
same word budget n_K = K D-masks words + 3 names (what boyan gives at K):
  B     boyan as is            RM3   pseudo-relevance feedback, n_K words      RND  random names
  E1..E3 alone, n_K words
  B+E1, B+E3  boyan's ceil(K/2) D-masks words + 3 names, the rest of n_K from E (no repeats)
Paired Wilcoxon of each against RM3 over the tasks with T_i >= 1.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import random
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from common import HERE, pdir, wdir, read_jsonl, words, split_ident, stem
import bm25
import fastmasks
import fingerprint
from boyan import search as bsearch, corpus
from boyan.text import STOP
from terms2 import project_terms, NAMES, KS

MODEL = "granite-embedding:30m"
CONDS = ("B", "RM3", "RND", "E1", "E2", "E3", "B+E1", "B+E3")
_TOK = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


class Emb:
    def __init__(self, project):
        self.path = os.path.join(wdir(project), "emb_terms3_granite.pkl")
        self.c = pickle.load(open(self.path, "rb")) if os.path.exists(self.path) else {}

    def get(self, texts):
        h = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        need = sorted({(x, t) for x, t in zip(h, texts) if x not in self.c})
        if need:
            print(f"  embedding {len(need)} texts", flush=True)
            for i in range(0, len(need), 2000):
                part = need[i:i + 2000]
                V = fingerprint.embed(MODEL, [t for _, t in part])
                for (x, _), v in zip(part, V):
                    self.c[x] = v
                pickle.dump(self.c, open(self.path, "wb"))
        return np.stack([self.c[x] for x in h])


def candidates(p, past):
    """stem -> (surface word, identifiers holding it): every word the code knows."""
    defines, _ = corpus.read_map(os.path.join(wdir(p), "repo", ".svitovyd", p, "map.txt"))
    surf = defaultdict(Counter)
    idents = defaultdict(list)
    def add(ident, keep):
        for part in split_ident(ident):
            s = stem(part)
            if len(s) < 3 or s in STOP or part in STOP:
                continue
            surf[s][part] += 1
            if keep and len(idents[s]) < 10 and ident not in idents[s]:
                idents[s].append(ident)
    for f, names in defines.items():
        for x in re.split(r"[/.]", f):
            add(x, False)
        for n in names:
            add(n, True)
    for f in past.tree:
        for x in re.split(r"[/.]", f):
            add(x, False)
    return {s: (c.most_common(1)[0][0], idents[s]) for s, c in surf.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="+")
    a = ap.parse_args()
    fastmasks.patch()
    L = ["# exp20 — a bridge from the world's words to the project's terms", "", __doc__.split("\n\n", 1)[1], ""]
    for p in a.projects:
        past = bm25.Past(p)
        terms = project_terms(p, past)
        cand = candidates(p, past)
        stems_ = sorted(cand)
        print(p, len(terms), "terms,", len(stems_), "candidate words", flush=True)
        tasks_of = defaultdict(list)
        for t in reversed(past.order):          # newest first
            for w in past.tf[t]:
                if len(tasks_of[w]) < 5:
                    tasks_of[w].append(t)
        emb = Emb(p)
        Wv = emb.get([cand[s][0] for s in stems_])
        ctx = []
        for s in stems_:
            word, ids = cand[s]
            titles = [past.text[t].split("\n", 1)[0] for t in tasks_of.get(s, [])]
            ctx.append(f"{word}. " + " | ".join(titles) + (" | code: " + ", ".join(ids) if ids else ""))
        Cv = emb.get(ctx)
        ix = bsearch.Index(os.path.join(wdir(p), "boyan"))
        names = sorted(ix.names)
        by = defaultdict(dict)
        for r in read_jsonl(os.path.join(pdir(p), "queries2.jsonl")):
            by[r["base"]][r["task"]] = r
        O = by["O"]
        L += [f"## {p}", "", f"{len(terms)} terms (scored), {len(stems_)} candidate words (the code's).", ""]
        ex = []
        tasks = {}
        for b in [x for x in NAMES if x in by]:
            for t, r in by[b].items():
                ot = {w for w in words(O[t]["text"]) if w in terms}
                lost = ot - set(words(r["text"]))
                if lost:
                    tasks[(b, t)] = lost
        # the query vectors and the foreign words, embedded in one batch
        info = {}
        for (b, t) in tasks:
            txt = by[b][t]["text"]
            toks = [w.lower() for w in _TOK.findall(txt)]
            foreign = [w for w in dict.fromkeys(toks) if len(w) >= 3 and w not in STOP
                       and stem(w) not in past.df and stem(w) not in cand]
            use = foreign or [w for w in dict.fromkeys(toks) if len(w) >= 3 and w not in STOP]
            info[(b, t)] = (txt, foreign, use)
        emb.get([v[0] for v in info.values() if v[0]] + sorted({w for v in info.values() for w in v[2]}))
        ranked = {}
        for key, (txt, foreign, use) in info.items():
            if not txt:
                ranked[key] = {"E1": [], "E2": [], "E3": []}
                continue
            qs = set(words(txt))
            ok = np.array([s not in qs for s in stems_])
            qv = emb.get([txt])[0]
            sc = {"E1": Wv @ qv, "E3": Cv @ qv,
                  "E2": (Wv @ emb.get(use).T).max(axis=1) if use else np.zeros(len(stems_))}
            ranked[key] = {m: [cand[stems_[i]][0] for i in np.argsort(-np.where(ok, v, -9))[:120]] for m, v in sc.items()}
        print(p, len(tasks), "queries ranked", flush=True)
        for k in KS:
            L += [f"### {p}, K = {k}: mean R_i (p of the paired Wilcoxon against RM3)", "",
                  "| degraded query | tasks with T_i ≥ 1 | n_K words | " + " | ".join(CONDS) + " |",
                  "|---|---|---|" + "---|" * len(CONDS)]
            for b in [x for x in NAMES if x in by]:
                R = defaultdict(list)
                nks = []
                for t, r in by[b].items():
                    if (b, t) not in tasks:
                        continue
                    lost = tasks[(b, t)]
                    txt, foreign, _ = info[(b, t)]
                    rk = ranked[(b, t)]
                    bn = [n["name"] for n in ix.search(txt, with_words=False)["names"]] if txt else []
                    dm = ix.expand(txt, top=k) if txt else []
                    nk = len(dm) + len(bn)
                    nks.append(nk)
                    rm3 = past.rm3_terms(txt, nk) if txt and nk else []
                    rnd = random.Random(t + b).sample(names, min(nk, len(names)))
                    def combo(lst):
                        half = dm[:(k + 1) // 2] + bn
                        have = {s for w in half for s in words(w)}
                        return half + [w for w in lst if not set(words(w)) & have][:max(nk - len(half), 0)]
                    got = {"B": dm + bn, "RM3": rm3, "RND": rnd, "E1": rk["E1"][:nk], "E2": rk["E2"][:nk],
                           "E3": rk["E3"][:nk], "B+E1": combo(rk["E1"]), "B+E3": combo(rk["E3"])}
                    for c in CONDS:
                        ws = {s for w in got[c] for s in words(w)}
                        R[c].append(len(ws & lost) / len(lost))
                    if k == 10 and len(ex) < 400:
                        ex.append((b, t, sorted(lost), {c: sorted({s for w in got[c] for s in words(w)} & lost)
                                                        for c in ("B", "RM3", "E2", "E3")}, foreign))
                cells = []
                for c in CONDS:
                    m = np.mean(R[c])
                    if c == "RM3":
                        cells.append(f"{m:.3f}")
                        continue
                    d = np.array(R[c]) - np.array(R["RM3"])
                    pv = stats.wilcoxon(R[c], R["RM3"]).pvalue if np.any(d) else 1.0
                    cells.append(f"{m:.3f} ({pv:.2g})")
                L.append(f"| {NAMES[b]} | {len(nks)} | {np.mean(nks):.0f} | " + " | ".join(cells) + " |")
                print(p, k, b, "done", flush=True)
            L.append("")
        L += [f"### {p}: examples (random, seed 1; K = 10): lost terms → brought back", ""]
        for b, t, lost, got, fw in random.Random(1).sample(ex, min(12, len(ex))):
            L.append(f"- {t}, {NAMES[b]}: lost {', '.join(lost)}; foreign words {', '.join(fw[:6]) or '—'} → "
                     + "; ".join(f"{c}: {', '.join(v) or '—'}" for c, v in got.items()))
        L.append("")
    open(os.path.join(HERE, "terms3.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(L))


if __name__ == "__main__":
    main()
