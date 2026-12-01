"""exp20 step 4 — the query sets of every test task.

python queries.py sonar|flink   -> exp20/<p>/queries.jsonl, one row per task:
  O       the original: title + description (cleaned, the first DESC_CHARS)
  G       the generalized query (generalize.py)
  B       G + boyan's words for G (D-masks words + the 3 names, exp17.8 D1)
  OB      O + boyan's words for O
  RM3     G + as many words from pseudo-relevance feedback (BM25 over past tasks, the top 10)
  RND     G + as many random names of boyan's vocabulary (seeded per task)
  ORC     G + the project terms of O that G lost (the ceiling of a translator)
  and the word lists themselves (w_boyan, w_rm3, w_rnd, w_orc, w_boyan_O) and boyan's file lists
  (files_boyan_G, files_boyan_O) for B+L and "boyan alone".
"""
from __future__ import annotations

import json
import os
import random
import sys

from common import pdir, wdir, tests, read_jsonl, append_jsonl, words
import bm25

from boyan import search as bsearch
from boyan.text import STOP


def boyan_words(ix, q):
    r = ix.search(q)
    ws = [w for w, *_ in r["words"]] if r["words"] and isinstance(r["words"][0], (list, tuple)) else list(r["words"])
    names = [n["name"] for n in r["names"]]
    out = []
    for w in ws + names:
        if w not in out:
            out.append(w)
    return out, [f["file"] for f in r["files"]]


RARE = 0.02      # a "specific" term: in fewer than 2 % of the past tasks


def lost_terms(o: str, g: str, code_words: set, past) -> list[str]:
    """Words of O (identifier-split, as the code names them) that G does not have, that the code
    knows and that are rare in the past tasks (< RARE of them): the specific terms the
    generalization removed. Common words a paraphrase drops (fix, change, system) are not terms."""
    gw = set(words(g))
    out = []
    for tok in o.replace("/", " ").split():
        for w in words(tok):
            raw = w
            if raw in gw or raw in STOP or len(raw) < 3 or raw in out:
                continue
            if raw in code_words and past.df.get(raw, 0) < RARE * past.N:
                out.append(raw)
    return out


class Cached:
    """boyan's answers per text, kept in <p>/boyan_cache.jsonl (D-masks takes ~10 s a query)."""

    def __init__(self, ix, path):
        self.ix, self.path = ix, path
        self.c = {r["q"]: (r["w"], r["f"]) for r in read_jsonl(path)}

    def __call__(self, q):
        if q not in self.c:
            w, f = boyan_words(self.ix, q)
            self.c[q] = (w, f)
            append_jsonl(self.path, {"q": q, "w": w, "f": f})
        return self.c[q]


def main(project: str, tag: str = "") -> None:
    ix = bsearch.Index(os.path.join(wdir(project), "boyan"))
    bw = Cached(ix, os.path.join(pdir(project), "boyan_cache.jsonl"))
    code_words = {w.lower() for w in ix.code_words}
    stemmed_code = {words(w)[0] for w in code_words if words(w)}
    sfx = f"_{tag}" if tag else ""
    gen = {r["task"]: r for r in read_jsonl(os.path.join(pdir(project), f"generalized{sfx}.jsonl"))}
    past = bm25.Past(project)
    names = sorted(ix.names)
    out = os.path.join(pdir(project), f"queries{sfx}.jsonl")
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for t in tests(project):
            g = gen.get(t["task"])
            if not g:
                continue
            O = (t["title"] + "\n" + t["desc"]).strip()
            G = (g["title"] + "\n" + g["desc"]).strip()
            wb, fb = bw(G)
            wbo, fbo = bw(O)
            k = len(wb)
            wr = past.rm3_terms(G, k)
            rnd = random.Random(t["task"])
            wn = rnd.sample(names, min(k, len(names)))
            wo = lost_terms(O, G, stemmed_code, past)
            row = {"task": t["task"], "O": O, "G": G,
                   "B": G + "\n" + " ".join(wb), "OB": O + "\n" + " ".join(wbo),
                   "RM3": G + "\n" + " ".join(wr), "RND": G + "\n" + " ".join(wn),
                   "ORC": G + "\n" + " ".join(wo),
                   "w_boyan": wb, "w_boyan_O": wbo, "w_rm3": wr, "w_rnd": wn, "w_orc": wo,
                   "files_boyan_G": fb, "files_boyan_O": fbo}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if n % 20 == 0:
                print(project, n, flush=True)
    print(project, "queries", n)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
