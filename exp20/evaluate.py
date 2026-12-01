"""exp20 step 5 — every retriever on every query set; the measures of PLAN.md.

python evaluate.py sonar|flink [--models bge-large,granite]
-> exp20/<p>/rankings.jsonl (per task × set × retriever: files, modules),
   exp20/<p>/per_query.jsonl (AP / RR / P@K / R@K per task), exp20/<p>/results.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import defaultdict

import numpy as np
from scipy import stats

from common import pdir, wdir, read_jsonl, words, code_shaped
import bm25
import fingerprint

SFX = ""
SETS = ["O", "G", "B", "OB", "RM3", "RND", "ORC"]
FUSED = {"G+L": ("G", "files_boyan_G"), "B+L": ("B", "files_boyan_G")}
K = [1, 3, 5, 10]


def metrics(ranked, gold):
    m = {}
    if not gold:
        return None
    hits, prec, first, ap10 = 0, [], 0, 0.0
    for r, x in enumerate(ranked, 1):
        if x in gold:
            hits += 1
            prec.append(hits / r)
            first = first or r
            if r <= 10:
                ap10 += hits / r
    m["AP"] = sum(prec) / len(gold)
    m["AP@10"] = ap10 / len(gold)                # exp3: only the top 10 retrieved
    m["RR"] = 1 / first if first else 0.0
    for k in K + [50, 100]:
        n = sum(1 for x in ranked[:k] if x in gold)
        if k in K:
            m[f"P@{k}"] = n / k
        m[f"R@{k}"] = n / len(gold)
    return m


def rrf(*lists, k=60, n=100):
    s = defaultdict(float)
    for L in lists:
        for r, x in enumerate(L, 1):
            s[x] += 1 / (k + r)
    return [x for x, _ in sorted(s.items(), key=lambda kv: -kv[1])][:n]


def modules_of(files):
    out = []
    for f in files:
        m = bm25.module(f)
        if m not in out:
            out.append(m)
    return out


def boot_ci(d, n=5000, seed=1):
    rnd = np.random.default_rng(seed)
    d = np.asarray(d)
    means = rnd.choice(d, (n, len(d))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(a, b):
    """paired: b - a."""
    d = np.asarray(b) - np.asarray(a)
    better, worse = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    try:
        w = stats.wilcoxon(b, a, zero_method="wilcox").pvalue if better + worse else 1.0
    except ValueError:
        w = 1.0
    sign = stats.binomtest(better, better + worse).pvalue if better + worse else 1.0
    lo, hi = boot_ci(d)
    return {"diff": float(d.mean()), "ci": (lo, hi), "better": better, "worse": worse,
            "wilcoxon": float(w), "sign": float(sign)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--models", default="bge-large,granite")
    ap.add_argument("--tag", default="", help="the G variant: queries_<tag>.jsonl -> results_<tag>.md")
    a = ap.parse_args()
    p = a.project
    global SFX
    SFX = f"_{a.tag}" if a.tag else ""
    Q = read_jsonl(os.path.join(pdir(p), f"queries{SFX}.jsonl"))
    gold_all = json.load(open(os.path.join(pdir(p), "gold.json")))
    past = bm25.Past(p)
    retr = {}                                      # name -> {set: [(files, modules)] per task}
    for key in [m for m in a.models.split(",") if m]:
        fp = fingerprint.Fingerprints(past, p, key)
        retr["FP-" + key] = {}
        for s in SETS:
            vecs = fingerprint.embed(fp.model, [q[s] for q in Q])
            retr["FP-" + key][s] = fp.rank(vecs)
        print("ranked", key, flush=True)
    retr["BM25"] = {s: [past.rank_files(q[s]) for q in Q] for s in SETS}
    print("ranked BM25", flush=True)
    for name in list(retr):
        for f, (base, lst) in FUSED.items():
            retr[name][f] = [(rrf(files, q[lst]), rrf(mods, modules_of(q[lst])))
                             for (files, mods), q in zip(retr[name][base], Q)]
    retr["boyan"] = {s: [(q[lst], modules_of(q[lst])) for q in Q]
                     for s, lst in (("O", "files_boyan_O"), ("G", "files_boyan_G"))}

    per = []                                    # rows
    with open(os.path.join(pdir(p), f"rankings{SFX}.jsonl"), "w", encoding="utf-8") as fr:
        for name, sets in retr.items():
            for s, lists in sets.items():
                for q, (files, mods) in zip(Q, lists):
                    fr.write(json.dumps({"task": q["task"], "set": s, "retriever": name,
                                         "files": files[:100], "modules": mods[:30]}) + "\n")
                    g = gold_all[q["task"]]
                    gm = set(modules_of(g["gold"]))
                    mf = metrics(files, set(g["exists"]))
                    mm = metrics(mods, gm)
                    per.append({"task": q["task"], "set": s, "retriever": name,
                                "file": mf, "module": mm})
    with open(os.path.join(pdir(p), f"per_query{SFX}.jsonl"), "w", encoding="utf-8") as f:
        for r in per:
            f.write(json.dumps(r) + "\n")
    report(p, Q, per, gold_all)


def table(per, level, retrievers, sets, cols):
    lines = ["| retriever | set | n | " + " | ".join(cols) + " |",
             "|---|---|---|" + "---|" * len(cols)]
    for r in retrievers:
        for s in sets:
            rows = [x[level] for x in per if x["retriever"] == r and x["set"] == s and x[level]]
            if not rows:
                continue
            vals = [np.mean([x[c] for x in rows]) for c in cols]
            lines.append(f"| {r} | {s} | {len(rows)} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    return "\n".join(lines)


def vec(per, r, s, level, metric, tasks):
    d = {x["task"]: x[level][metric] for x in per if x["retriever"] == r and x["set"] == s and x[level]}
    return [d[t] for t in tasks if t in d]


def gold_words(p, gold_all):
    from boyan import corpus
    defines, _ = corpus.read_map(os.path.join(wdir(p), "repo", ".svitovyd", p, "map.txt"))
    out = {}
    for t, g in gold_all.items():
        ws = set()
        for f in g["gold"]:
            ws.update(words(f.replace("/", " ").replace(".", " ")))
            for n in defines.get(f, ()):
                ws.update(words(n))
        out[t] = ws
    return out


def report(p, Q, per, gold_all):
    retrievers = sorted({x["retriever"] for x in per}, key=lambda r: (r == "boyan", r))
    sets = SETS + list(FUSED)
    cols = ["AP", "AP@10", "RR", "P@1", "P@5", "P@10", "R@1", "R@5", "R@10", "R@50", "R@100"]
    out = [f"# exp20 — {p}: results", "",
           f"{len(Q)} test tasks (the latest, time cut). File gold = the gold files that existed at "
           "the cut; module gold = the first path segment of every gold file. AP over the top 100 "
           "retrieved; AP@10 = exp3's MAP (only the top 10).", ""]
    # manipulation check
    share = {s: np.mean([len(code_shaped(q[s])) / max(1, len(q[s].split())) for q in Q]) for s in ("O", "G")}
    gen = read_jsonl(os.path.join(pdir(p), f"generalized{SFX}.jsonl"))
    left = sum(1 for g in gen if g["check_title"]["left"] or g["check_desc"]["left"])
    retried = sum(1 for g in gen if g["check_title"]["retries"] or g["check_desc"]["retries"])
    out += ["## The generalization (manipulation check)", "",
            f"- code-shaped tokens per word: O {share['O']:.3f}, G {share['G']:.3f}",
            f"- words per query: O {np.mean([len(q['O'].split()) for q in Q]):.0f}, "
            f"G {np.mean([len(q['G'].split()) for q in Q]):.0f}",
            f"- answers asked again: {retried} tasks; still with code-shaped tokens: {left}",
            f"- words added per query: boyan {np.mean([len(q['w_boyan']) for q in Q]):.1f}, "
            f"lost terms (ORC) {np.mean([len(q['w_orc']) for q in Q]):.1f}", ""]
    for level in ("file", "module"):
        out += [f"## {level} level", "", table(per, level, retrievers, sets, cols), ""]
    # loss / recovery / significance
    tasks = [q["task"] for q in Q]
    out += ["## Loss and recovery (AP over the top 100; per query paired, b − a)", "",
            "| level | retriever | O | G | loss O−G | set X | X | recovery (X−G)/(O−G) | X − G (95 % CI) | better / worse | Wilcoxon p | sign p |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for level in ("file", "module"):
        for r in retrievers:
            if r == "boyan":
                continue
            o = vec(per, r, "O", level, "AP", tasks)
            g = vec(per, r, "G", level, "AP", tasks)
            if not o or not g:
                continue
            mo, mg = np.mean(o), np.mean(g)
            for s in ["B", "B+L", "G+L", "RM3", "RND", "ORC"]:
                x = vec(per, r, s, level, "AP", tasks)
                if len(x) != len(g):
                    continue
                c = compare(g, x)
                rec = (np.mean(x) - mg) / (mo - mg) if abs(mo - mg) > 1e-9 else float("nan")
                out.append(f"| {level} | {r} | {mo:.3f} | {mg:.3f} | {mo - mg:+.3f} | {s} | {np.mean(x):.3f} | "
                           f"{rec:.0%} | {c['diff']:+.3f} ({c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}) | "
                           f"{c['better']} / {c['worse']} | {c['wilcoxon']:.3g} | {c['sign']:.3g} |")
            ob = vec(per, r, "OB", level, "AP", tasks)
            c = compare(o, ob)
            out.append(f"| {level} | {r} | {mo:.3f} | | | OB vs O | {np.mean(ob):.3f} | | "
                       f"{c['diff']:+.3f} ({c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}) | {c['better']} / {c['worse']} | "
                       f"{c['wilcoxon']:.3g} | {c['sign']:.3g} |")
            c = compare(g, o)
            out.append(f"| {level} | {r} | | | | O vs G | | | {c['diff']:+.3f} ({c['ci'][0]:+.3f}, "
                       f"{c['ci'][1]:+.3f}) | {c['better']} / {c['worse']} | {c['wilcoxon']:.3g} | {c['sign']:.3g} |")
    out.append("")
    # back-translation agreement
    gw = gold_words(p, gold_all)
    out += ["## Back-translation agreement (term sets: identifier-split, lower-case, one stem)", "",
            "R = the project terms of O that G lost (= ORC's words). term recall = |words ∩ R| / |R| "
            "(tasks with R non-empty); precision vs O = share of the added words found in O; "
            "gold-word precision = share of the added words that are words of the gold files "
            "(path words + names they define, svitovyd map).", "",
            "| added words | recall of R | precision vs O | gold-word precision | words / query |",
            "|---|---|---|---|---|"]
    rec_b = {}
    for label, key in (("boyan (B)", "w_boyan"), ("RM3", "w_rm3"), ("random names (RND)", "w_rnd")):
        rs, po, pg, nw = [], [], [], []
        for q in Q:
            ws = {x for w in q[key] for x in words(w)}
            R = {x for w in q["w_orc"] for x in words(w)}
            ow = set(words(q["O"]))
            if R:
                rs.append(len(ws & R) / len(R))
                if key == "w_boyan":
                    rec_b[q["task"]] = rs[-1]
            if ws:
                po.append(len(ws & ow) / len(ws))
                pg.append(len(ws & gw[q["task"]]) / len(ws))
            nw.append(len(q[key]))
        out.append(f"| {label} | {np.mean(rs):.3f} (n {len(rs)}) | {np.mean(po):.3f} | {np.mean(pg):.3f} | {np.mean(nw):.1f} |")
    out.append("")
    # does term recall predict the gain?
    out += ["## Does boyan's term recall predict the gain? (Spearman, tasks with R non-empty)", ""]
    for level in ("file", "module"):
        for r in retrievers:
            if r == "boyan":
                continue
            g = {x["task"]: x[level]["AP"] for x in per if x["retriever"] == r and x["set"] == "G" and x[level]}
            b = {x["task"]: x[level]["AP"] for x in per if x["retriever"] == r and x["set"] == "B" and x[level]}
            ts = [t for t in rec_b if t in g and t in b]
            if len(ts) > 5:
                rho, pv = stats.spearmanr([rec_b[t] for t in ts], [b[t] - g[t] for t in ts])
                out.append(f"- {level}, {r}: rho {rho:+.3f}, p {pv:.3g} (n {len(ts)})")
    out.append("")
    open(os.path.join(pdir(p), f"results{SFX}.md"), "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
