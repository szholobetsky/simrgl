"""exp20 step 4b — query bases and the words added to them, kept apart (for weighting).

python queries2.py sonar|flink   -> exp20/<p>/queries2.jsonl, one row per (task, base):
  base     the query as the user would type it:
             O        the original (title + description)
             OT       O with the project's terms removed, no model: every token that looks like
                      code or holds a word the code knows and fewer than 2 % of past tasks use
             TI       the title alone
             G_<tag>  each model retelling found as generalized_<tag>.jsonl
  text     the base's text
  add      the words each translator adds, apart from the text:
             B    boyan: D-masks words + the 3 names (exp17.8 D1), from the base's text
             RM3  as many pseudo-relevance feedback words (BM25 over past tasks, top 10)
             RND  as many random names of boyan's vocabulary (seeded per task)
             ORC  the project terms of O that the base lost (surface forms; the ceiling)
  files_boyan  boyan's own file list for the base (for +L and boyan alone)
Resumable: (task, base) pairs already written are skipped; run again when a new tag arrives.
"""
from __future__ import annotations

import glob
import os
import random
import re
import sys

from common import pdir, wdir, tests, read_jsonl, append_jsonl, words, split_ident, stem, code_shaped
import bm25
import fastmasks
from boyan import search as bsearch
from boyan.text import STOP
from queries import boyan_words, Cached, RARE

fastmasks.patch()


def is_term(s: str, code: set, past) -> bool:
    """A stem the code knows and fewer than RARE of the past tasks use."""
    return s in code and past.df.get(s, 0) < RARE * past.N


def lost_surface(o: str, base: str, code: set, past) -> list[str]:
    """The project terms of O the base does not have, as they are written (identifier parts,
    lower case), one per stem."""
    have = set(words(base))
    out, seen = [], set()
    for tok in o.replace("/", " ").split():
        for p in split_ident(tok):
            s = stem(p)
            if s in have or s in seen or s in STOP or len(s) < 3:
                continue
            if is_term(s, code, past):
                seen.add(s)
                out.append(p)
    return out


def remove_terms(o: str, code: set, past) -> str:
    """O without its project terms: a token goes when it looks like code or holds a term."""
    keep = []
    for line in o.split("\n"):
        toks = []
        for tok in line.split():
            if code_shaped(tok) or any(s not in STOP and len(s) >= 3 and is_term(s, code, past)
                                       for s in words(tok)):
                continue
            toks.append(tok)
        keep.append(" ".join(toks))
    return re.sub(r"\n+", "\n", "\n".join(keep)).strip()


def main(project: str) -> None:
    ix = bsearch.Index(os.path.join(wdir(project), "boyan"))
    bw = Cached(ix, os.path.join(pdir(project), "boyan_cache.jsonl"))
    code = {words(w)[0] for w in ix.code_words if words(w)}
    past = bm25.Past(project)
    names = sorted(ix.names)
    gens = {}
    for path in sorted(glob.glob(os.path.join(pdir(project), "generalized_*.jsonl"))):
        tag = os.path.basename(path)[len("generalized_"):-len(".jsonl")]
        gens[tag] = {r["task"]: r for r in read_jsonl(path)}
    out = os.path.join(pdir(project), "queries2.jsonl")
    done = {(r["task"], r["base"]) for r in read_jsonl(out)}
    n = 0
    for t in tests(project):
        O = (t["title"] + "\n" + t["desc"]).strip()
        bases = {"O": O, "OT": remove_terms(O, code, past), "TI": t["title"].strip()}
        for tag, g in gens.items():
            if t["task"] in g:
                bases["G_" + tag] = (g[t["task"]]["title"] + "\n" + g[t["task"]]["desc"]).strip()
        for b, text in bases.items():
            if (t["task"], b) in done:
                continue
            wb, fb = bw(text) if text else ([], [])
            k = len(wb)
            row = {"task": t["task"], "base": b, "text": text,
                   "add": {"B": wb, "RM3": past.rm3_terms(text, k) if text and k else [],
                           "RND": random.Random(t["task"] + b).sample(names, min(k, len(names))),
                           "ORC": lost_surface(O, text, code, past)},
                   "files_boyan": fb}
            append_jsonl(out, row)
            n += 1
    print(project, "new rows", n, "bases", sorted({b for _, b in done} | set(bases)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
