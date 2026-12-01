"""exp20 — restoring the terms after a controlled substitution (subst.py).

python subst_eval.py sonar flink [--tag ministral3b]   -> exp20/subst_eval_<tag>.md

Degraded queries: S_syn / S_gen / S_desc (only the terms replaced: synonym, generic word, description;
subst.py) and, for reference, OT (the terms removed by rule, queries2.jsonl). The measure and the
translators are terms3 / terms4's, one budget in stems S = the stems of boyan's list:
  the ablation of boyan: DM (its D-masks words alone, up to S stems), NM (its 3 names alone — a
  smaller budget), V4 (the vote with DM's K words and NM as two lists, beside RM3 and E3);
  B, RM3, RND, E2 (each foreign word of the query vs each code word alone — here the foreign words
  are mostly the substitutes), E3 (the query vs each code word's context), V3 (votes of B / RM3 / E3,
  then each one's best in turns), V(B,RM3), V(B,E3), ORACLE (best of B / RM3 / E3 per task).
Also: the manipulation check (how many of O's terms the substitute text still holds), and the
precision by votes. Paired Wilcoxon against RM3.
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from common import HERE, pdir, wdir, read_jsonl, words, stem
import bm25
import fastmasks
from boyan import search as bsearch
from boyan.text import STOP
from terms2 import project_terms, KS
from terms3 import Emb, candidates
from terms4 import stems_of, fuse, wil

BASES = {"OT": "O − terms removed (rule)", "S_syn": "terms → synonym", "S_gen": "terms → generic word",
         "S_desc": "terms → description"}
SHOW = ("B", "DM", "NM", "RM3", "RND", "E2", "E3", "V3", "V4", "V(B,RM3)", "V(B,E3)", "ORACLE")
_TOK = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def concat(lists, shares, S):
    """Plain concatenation of the tops: each list gives its share (scaled to S) of words not taken yet, in the
    order of the lists; a list that runs out leaves its place to the next ones in turn."""
    want = [round(S * w / sum(shares)) for w in shares]
    want[0] += S - sum(want)
    out, have = [], set()
    pos = [0] * len(lists)
    for j, lst in enumerate(lists):
        got = 0
        while got < want[j] and pos[j] < len(lst):
            x = lst[pos[j]]
            pos[j] += 1
            if x not in have:
                out.append(x); have.add(x); got += 1
    while len(out) < S and any(pos[j] < len(l) for j, l in enumerate(lists)):
        for j, lst in enumerate(lists):
            while pos[j] < len(lst) and lst[pos[j]] in have:
                pos[j] += 1
            if pos[j] < len(lst) and len(out) < S:
                out.append(lst[pos[j]]); have.add(lst[pos[j]]); pos[j] += 1
    return out[:S]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="+")
    ap.add_argument("--tag", default="ministral3b")
    ap.add_argument("--ks", default="", help="budgets K, e.g. 100 (default: terms2's 10,20,50); "
                    "a non-default list writes subst_eval_<tag>_K<ks>.md")
    ap.add_argument("--vote-k", default="",
                    help="e.g. 50,100: also V3L<v> / V(B,RM3)L<v>: each expander votes with its list at K = v (the author, "
                         "2026-11-30: long lists agree more), the answer keeps the budget of K")
    ap.add_argument("--budget", type=int, default=0,
                    help="a fixed list length for every source (default: the stems of boyan's list)")
    ap.add_argument("--no-names", action="store_true",
                    help="B = the masked-word guesses only, without boyan's 3 names (the author, 2026-11-30)")
    ap.add_argument("--four", action="store_true",
                    help="names as a fourth source (boyan's translate, as many as the budget): NMS alone, V4N = the "
                         "vote of RM3 / B / E3 / NMS, and plain concatenation of the tops: CAT3 = RM3 / B / E3 in "
                         "shares 4:3:3, CAT4 = RM3 / B / E3 / NMS in shares 3:3:2:2 (the author, 2026-11-30)")
    a = ap.parse_args()
    fastmasks.patch()
    ks = [int(x) for x in a.ks.split(",")] if a.ks else list(KS)
    vks = [int(x) for x in a.vote_k.split(",")] if a.vote_k else []
    show = SHOW + (("NMS", "V4N", "CAT3", "CAT4") if a.four else ()) + tuple(c for v in vks for c in (f"V3L{v}", f"V(B,RM3)L{v}"))
    comp = [c for c in show if c != "ORACLE"]
    L = ["# exp20 — restoring the terms after a controlled substitution", "", __doc__.split("\n\n", 1)[1], ""]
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
        Wv = emb.get([cand[s][0] for s in stems_])
        ctx = []
        for s in stems_:
            word, ids = cand[s]
            titles = [past.text[t].split("\n", 1)[0] for t in tasks_of.get(s, [])]
            ctx.append(f"{word}. " + " | ".join(titles) + (" | code: " + ", ".join(ids) if ids else ""))
        Cv = emb.get(ctx)
        ix = bsearch.Index(os.path.join(wdir(p), "boyan"))
        names = sorted(ix.names)
        q2 = read_jsonl(os.path.join(pdir(p), "queries2.jsonl"))
        O = {r["task"]: r["text"] for r in q2 if r["base"] == "O"}
        by = defaultdict(dict)
        for r in q2:
            if r["base"] == "OT":
                by["OT"][r["task"]] = r["text"]
        sub = read_jsonl(os.path.join(pdir(p), f"subst_{a.tag}.jsonl"))
        left = Counter()
        for r in sub:
            for b in ("S_syn", "S_gen", "S_desc"):
                by[b][r["task"]] = r["texts"][b]
            left["tasks"] += bool(r["toks"])
            left["left"] += bool(r["check"]["left"])
        tasks, info = {}, {}
        for b in BASES:
            for t, txt in by[b].items():
                lost = {w for w in words(O[t]) if w in terms} - set(words(txt))
                if not lost:
                    continue
                tasks[(b, t)] = lost
                toks = [w.lower() for w in _TOK.findall(txt)]
                foreign = [w for w in dict.fromkeys(toks) if len(w) >= 3 and w not in STOP
                           and stem(w) not in past.df and stem(w) not in cand]
                use = foreign or [w for w in dict.fromkeys(toks) if len(w) >= 3 and w not in STOP]
                info[(b, t)] = (txt, foreign, use)
        emb.get([v[0] for v in info.values() if v[0]] + sorted({w for v in info.values() for w in v[2]}))
        ranked = {}
        for key, (txt, foreign, use) in info.items():
            qs = set(words(txt))
            ok = np.array([s not in qs for s in stems_])
            sc = {"E3": Cv @ emb.get([txt])[0],
                  "E2": (Wv @ emb.get(use).T).max(axis=1) if use else np.zeros(len(stems_))}
            ranked[key] = {m: [cand[stems_[i]][0] for i in np.argsort(-np.where(ok, v, -9))[:max(200, 3 * max(ks + vks))]] for m, v in sc.items()}
        print(p, len(tasks), "queries", flush=True)
        L += [f"## {p}", "",
              f"Substitutions: {len(sub)} tasks, {left['tasks']} with terms; in {left['left']} of them the model "
              "left a problem after the retries (a replacement holding the term, a word missing) — those terms "
              "count as not lost.", ""]
        ex = []
        for k in ks:
            R = defaultdict(lambda: defaultdict(list))
            P = defaultdict(Counter)
            PL = defaultdict(Counter)
            P4 = defaultdict(Counter)
            nT = defaultdict(list)
            for b in BASES:
                for t in sorted(by[b]):
                    if (b, t) not in tasks:
                        continue
                    lost = tasks[(b, t)]
                    txt, foreign, _ = info[(b, t)]
                    bn = [n["name"] for n in ix.search(txt, with_words=False)["names"]] if txt else []
                    fill = 20 if (a.budget or a.no_names) else 0
                    dm = ix.expand(txt, top=k + fill) if txt else []
                    B = stems_of(dm + ([] if a.no_names else bn))
                    if a.budget:
                        B = B[:a.budget]
                    elif a.no_names:
                        B = B[:len(stems_of(dm[:k]))]
                    S = a.budget or len(B)
                    nT[b].append(len(lost))
                    lists = {"B": B,
                             "RM3": stems_of(past.rm3_terms(txt, S + 10))[:S] if txt and S else [],
                             "RND": stems_of(random.Random(t + b).sample(names, min(S, len(names))))[:S],
                             "E2": stems_of(ranked[(b, t)]["E2"])[:S],
                             "E3": stems_of(ranked[(b, t)]["E3"])[:S]}
                    # the ablation of boyan: its two parts apart (DM may fill the whole budget S with more
                    # guesses; NM is only its 3 names) and V4 = the vote with the parts as two lists
                    lists["DM"] = stems_of(ix.expand(txt, top=k + 20))[:S] if txt else []
                    lists["NM"] = stems_of(bn)
                    lists["V3"] = fuse([lists["B"], lists["RM3"], lists["E3"]], S)
                    lists["V4"] = fuse([stems_of(dm), lists["NM"], lists["RM3"], lists["E3"]], S)
                    lists["V(B,RM3)"] = fuse([lists["B"], lists["RM3"]], S)
                    lists["V(B,E3)"] = fuse([lists["B"], lists["E3"]], S)
                    if a.four:
                        nm = stems_of([n for n, _ in ix.translate(txt, top=S + 20)[0]])[:S] if txt else []
                        lists["NMS"] = nm
                        lists["V4N"] = fuse([lists["RM3"], lists["B"], lists["E3"], nm], S)
                        lists["CAT3"] = concat([lists["RM3"], lists["B"], lists["E3"]], (4, 3, 3), S)
                        lists["CAT4"] = concat([lists["RM3"], lists["B"], lists["E3"], nm], (3, 3, 2, 2), S)
                        v4 = Counter(x for c in ("RM3", "B", "E3", "NMS") for x in set(lists[c]))
                        for x, v in v4.items():
                            for g in (b, "all"):
                                P4[(g, v)]["n"] += 1
                                P4[(g, v)]["hit"] += x in lost
                    for vk in vks:
                        BL = stems_of((ix.expand(txt, top=vk) if txt else []) + bn)
                        SL = len(BL)
                        RL = stems_of(past.rm3_terms(txt, SL + 10))[:SL] if txt and SL else []
                        EL = stems_of(ranked[(b, t)]["E3"])[:SL]
                        lists[f"V3L{vk}"] = fuse([BL, RL, EL], S)
                        lists[f"V(B,RM3)L{vk}"] = fuse([BL, RL], S)
                        vl = Counter(x for lst in (BL, RL, EL) for x in set(lst))
                        for x in lists[f"V3L{vk}"]:
                            for g in (b, "all"):
                                PL[(vk, g, vl[x])]["n"] += 1
                                PL[(vk, g, vl[x])]["hit"] += x in lost
                    for c in comp:
                        R[b][c].append(len(set(lists[c]) & lost) / len(lost))
                    R[b]["ORACLE"].append(max(R[b][c][-1] for c in ("B", "RM3", "E3")))
                    votes = Counter(s for c in ("B", "RM3", "E3") for s in set(lists[c]))
                    for s, v in votes.items():
                        for g in (b, "all"):
                            P[(g, v)]["n"] += 1
                            P[(g, v)]["hit"] += s in lost
                    if k == 10 and b != "OT":
                        ex.append((b, t, sorted(lost), foreign, {c: sorted(set(lists[c]) & lost)
                                                                 for c in ("B", "RM3", "E2", "E3", "V3")}))
                print(p, k, "done", flush=True)
            L += [f"### {p}, K = {k}: mean R_i (p of the paired Wilcoxon against RM3)", "",
                  "| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | " + " | ".join(show) + " |",
                  "|---|---|---|" + "---|" * len(show)]
            for b in BASES:
                if not R[b]["B"]:
                    continue
                cells = [f"{np.mean(R[b][c]):.3f}" + ("" if c in ("RM3", "ORACLE") else f" ({wil(R[b][c], R[b]['RM3']):.2g})")
                         for c in show]
                L.append(f"| {BASES[b]} | {len(R[b]['B'])} | {np.mean(nT[b]):.2f} | " + " | ".join(cells) + " |")
            L += ["", f"#### {p}, K = {k}: precision by votes (hits / proposed stems)", "",
                  "| degraded query | 1 vote | 2 votes | 3 votes |", "|---|---|---|---|"]
            for b in list(BASES) + ["all"]:
                cell = [f"{P[(b, v)]['hit'] / P[(b, v)]['n']:.3f} ({P[(b, v)]['hit']} / {P[(b, v)]['n']})"
                        if P[(b, v)]["n"] else "—" for v in (1, 2, 3)]
                L.append(f"| {BASES.get(b, 'all')} | " + " | ".join(cell) + " |")
            if a.four:
                L += ["", f"#### {p}, K = {k}: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)", "",
                      "| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |", "|---|---|---|---|---|"]
                for b in list(BASES) + ["all"]:
                    cell = [f"{P4[(b, v)]['hit'] / P4[(b, v)]['n']:.3f} ({P4[(b, v)]['hit']} / {P4[(b, v)]['n']})"
                            if P4[(b, v)]["n"] else "—" for v in (1, 2, 3, 4)]
                    L.append(f"| {BASES.get(b, 'all')} | " + " | ".join(cell) + " |")
            for vk in vks:
                L += ["", f"#### {p}, K = {k}: V3L{vk}'s answer by its votes in the K = {vk} lists (hits / words)", "",
                      "| degraded query | 1 vote | 2 votes | 3 votes |", "|---|---|---|---|"]
                for b in list(BASES) + ["all"]:
                    cell = [f"{PL[(vk, b, v)]['hit'] / PL[(vk, b, v)]['n']:.3f} ({PL[(vk, b, v)]['hit']} / {PL[(vk, b, v)]['n']})"
                            if PL[(vk, b, v)]["n"] else "—" for v in (1, 2, 3)]
                    L.append(f"| {BASES.get(b, 'all')} | " + " | ".join(cell) + " |")
            L.append("")
        L += [f"### {p}: examples (random, seed 1; K = 10)", ""]
        for b, t, lost, fw, got in random.Random(1).sample(ex, min(15, len(ex))):
            L.append(f"- {t}, {BASES[b]}: lost {', '.join(lost)}; foreign words {', '.join(fw[:8]) or '—'} → "
                     + "; ".join(f"{c}: {', '.join(v) or '—'}" for c, v in got.items()))
        L.append("")
    out = (f"subst_eval_{a.tag}" + (f"_K{a.ks.replace(',', '-')}" if a.ks else "")
           + (f"_vote{a.vote_k.replace(',', '-')}" if a.vote_k else "")
           + (f"_budget{a.budget}" if a.budget else "") + ("_nonames" if a.no_names else "")
           + ("_four" if a.four else "") + ".md")
    open(os.path.join(HERE, out), "w", encoding="utf-8").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("written", out)


if __name__ == "__main__":
    main()
