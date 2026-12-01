"""exp20 — the hard cases, to read by eye: where no translator brought back a lost term.

python hard.py sonar flink [--per 5]   -> exp20/hard_cases.md

A case = a task and a degraded query with T_i >= 2 lost terms (terms2's definition) where none of B,
RM3, E3 and the vote fusion V3 (terms4) brings back any at K = 10 (as the product runs). Per project
and degraded query: how many such cases of how many with T_i >= 2, then --per of them at random
(seed 1, not picked by content), each with the original text, the degraded one, the lost terms with
the place each encodes, and every translator's words.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from collections import defaultdict

import numpy as np

from common import HERE, pdir, wdir, read_jsonl, words
import bm25
import fastmasks
from boyan import search as bsearch
from terms2 import project_terms, NAMES
from terms3 import Emb, candidates
from terms4 import stems_of, fuse

K = 10


def cut(s, n):
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[:n] + " …"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="+")
    ap.add_argument("--per", type=int, default=5)
    a = ap.parse_args()
    fastmasks.patch()
    L = ["# exp20 — hard cases: no translator brought back a lost term", "",
         "Each case: a task, a degraded query that lost **at least 2** of the project's terms (a term = a word "
         "the code knows, used by ≥ 5 past tasks, and at least 1/3 of those tasks change one file or folder, "
         "≥ 5× as often as tasks in general; `terms2.py`), and **none** of the translators returned any of "
         "them at K = 10 (≈ 13 words each):",
         "",
         "- **B** — boyan: D-masks words + its 3 names (the names are the last 3)",
         "- **RM3** — words of the 10 past tasks nearest by BM25",
         "- **E3** — granite-embedding: the query vs each code word's context (titles of its past tasks, "
         "identifiers holding it)",
         "- **V3** — the vote fusion: words of 3 lists first, then of 2, then each list's best in turns",
         "",
         "Lost term notation: `term` (N past tasks; share of them that change → the place).",
         "Cases are chosen at random (seed 1), not by content. The original = title + the first 800 "
         "characters of the description, as the experiment used it.", ""]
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
        L += [f"## {p}", "", "| degraded query | tasks with ≥ 2 lost terms | none brought back | share |",
              "|---|---|---|---|"]
        body = []
        for b in [x for x in NAMES if x in by]:
            hard, n2 = [], 0
            for t, r in sorted(by[b].items()):
                lost = {w for w in words(O[t]["text"]) if w in terms} - set(words(r["text"]))
                if len(lost) < 2:
                    continue
                n2 += 1
                txt = r["text"]
                if txt:
                    bn = [n["name"] for n in ix.search(txt, with_words=False)["names"]]
                    dm = ix.expand(txt, top=K)
                    qs = set(words(txt))
                    ok = np.array([s not in qs for s in stems_])
                    sc = Cv @ emb.get([txt])[0]
                    e3 = [cand[stems_[i]][0] for i in np.argsort(-np.where(ok, sc, -9))[:60]]
                else:
                    bn, dm, e3 = [], [], []
                Bw = dm + bn
                B = stems_of(Bw)
                S = len(B)
                rm3 = past.rm3_terms(txt, S + 10) if txt and S else []
                lists = {"B": B, "RM3": stems_of(rm3)[:S], "E3": stems_of(e3)[:S]}
                v3 = fuse([lists["B"], lists["RM3"], lists["E3"]], S)
                if any(set(x) & lost for x in list(lists.values()) + [v3]):
                    continue
                hard.append((t, r, lost, Bw, lists, v3))
            L.append(f"| {NAMES[b]} | {n2} | {len(hard)} | {len(hard) / max(n2, 1):.0%} |")
            body += [f"### {p} · {NAMES[b]}", ""]
            for t, r, lost, Bw, lists, v3 in random.Random(1).sample(hard, min(a.per, len(hard))):
                lt = "; ".join(f"`{w}` ({terms[w][0]} tasks; {terms[w][1]:.0%} → `{terms[w][2]}`)" for w in sorted(lost))
                body += [f"#### {t}", "",
                         f"- **original:** {cut(O[t]['text'], 900)}",
                         f"- **degraded:** {cut(r['text'], 900) or '(empty)'}",
                         f"- **lost terms ({len(lost)}):** {lt}",
                         f"- **B:** {', '.join(Bw) or '—'}",
                         f"- **RM3:** {', '.join(lists['RM3']) or '—'}",
                         f"- **E3:** {', '.join(lists['E3']) or '—'}",
                         f"- **V3:** {', '.join(v3) or '—'}", ""]
            print(p, b, len(hard), "of", n2, flush=True)
        L += [""] + body
    open(os.path.join(HERE, "hard_cases.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("written hard_cases.md")


if __name__ == "__main__":
    main()
