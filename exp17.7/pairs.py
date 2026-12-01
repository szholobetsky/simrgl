"""exp17.7 — the ceiling for PAIRS of names: does describing a task by two names of the vocabulary
(their union — a task touching two parts; their intersection — a task about a combination of two
concepts) explain the task's files much better than one name?

An oracle measure, as exp17.5's: for each of the 100 future tasks (exp16.5) the task's real files are
known (those that existed at the cut — a new file cannot be named) and the best single name, the best
union of two names and the best intersection of two names are looked up; Dice of their files with the
task's files. Both vocabularies of exp17.5: anchors (352) and all (400). No search, no LLM.

Run:  python pairs.py      (seconds)
"""
from __future__ import annotations

import json
import os
from collections import Counter
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
E175 = os.path.join(HERE, "..", "exp17.5")
UNIVERSE = os.path.join(HERE, "..", "exp17.1", "tree.json")          # the 5 972 files of the cut


def dice(inter, a, b):
    return 2 * inter / (a + b) if a + b else 0.0


def run(vocab_file, label):
    names = [(v["name"], frozenset(v["files"])) for v in json.load(open(vocab_file, encoding="utf-8"))["names"]]
    universe = set(json.load(open(UNIVERSE, encoding="utf-8"))[0]["files"])
    tasks = [json.loads(l) for l in open(os.path.join(HERE, "..", "exp16.5", "tasks.jsonl"), encoding="utf-8")]
    rows = []
    for t in tasks:
        g = set(t["gold"]) & universe
        if not g:
            continue
        touch = [(n, s) for n, s in names if s & g]                 # a name not touching the task cannot help it
        single = max(((dice(len(s & g), len(s), len(g)), n) for n, s in touch), default=(0.0, "—"))
        uni, inter = (single[0], (single[1],)), (0.0, ())
        for (n1, s1), (n2, s2) in combinations(touch, 2):
            u = s1 | s2
            du = dice(len(u & g), len(u), len(g))
            if du > uni[0]:
                uni = (du, (n1, n2))
            i = s1 & s2
            if i:
                di = dice(len(i & g), len(i), len(g))
                if di > inter[0]:
                    inter = (di, (n1, n2))
        rows.append({"task": t["task"], "title": t["title"], "gold": len(g), "single": single, "union": uni, "inter": inter})
    n = len(rows)
    best = lambda r: max(r["single"][0], r["union"][0], r["inter"][0])
    out = [f"## {label} — {n} future tasks", "",
           "| description of a task | mean Dice (ceiling) | tasks with Dice ≥ 0.5 | tasks it beats one name by ≥ 0.1 |", "|---|---|---|---|",
           f"| one name | {sum(r['single'][0] for r in rows) / n:.3f} | {sum(r['single'][0] >= 0.5 for r in rows)} | |",
           f"| two names, union (∪) | {sum(r['union'][0] for r in rows) / n:.3f} | {sum(r['union'][0] >= 0.5 for r in rows)} | "
           f"{sum(r['union'][0] >= r['single'][0] + 0.1 for r in rows)} |",
           f"| two names, intersection (∩) | {sum(r['inter'][0] for r in rows) / n:.3f} | {sum(r['inter'][0] >= 0.5 for r in rows)} | "
           f"{sum(r['inter'][0] >= r['single'][0] + 0.1 for r in rows)} |",
           f"| the best of the three per task | {sum(best(r) for r in rows) / n:.3f} | {sum(best(r) >= 0.5 for r in rows)} | |", ""]
    by_size = Counter()
    gain = Counter()
    for r in rows:
        k = "1 file" if r["gold"] == 1 else ("2–3 files" if r["gold"] <= 3 else ("4–10 files" if r["gold"] <= 10 else "> 10 files"))
        by_size[k] += 1
        gain[(k, "single")] += r["single"][0]
        gain[(k, "union")] += r["union"][0]
        gain[(k, "inter")] += r["inter"][0]
    out += ["By the size of a task (files at the cut): mean Dice one name / ∪ / ∩", "", "| task size | tasks | one | ∪ | ∩ |", "|---|---|---|---|---|"]
    for k in ("1 file", "2–3 files", "4–10 files", "> 10 files"):
        if by_size[k]:
            m = by_size[k]
            out.append(f"| {k} | {m} | {gain[(k, 'single')] / m:.3f} | {gain[(k, 'union')] / m:.3f} | {gain[(k, 'inter')] / m:.3f} |")
    out += ["", "Examples where a pair beats one name most:", ""]
    for r in sorted(rows, key=lambda r: -(max(r["union"][0], r["inter"][0]) - r["single"][0]))[:10]:
        kind, (d, ns) = ("∪", r["union"]) if r["union"][0] >= r["inter"][0] else ("∩", r["inter"])
        out.append(f"- {r['task']} «{r['title'][:70]}» ({r['gold']} files): one `{r['single'][1]}` {r['single'][0]:.2f} → "
                   f"{kind} `{' , '.join(ns)}` {d:.2f}")
    out.append("")
    return out


def main():
    out = ["# exp17.7 — the ceiling for pairs of names (oracle)", "",
           "For each future task the best single name, the best union and the best intersection of two names of the "
           "vocabulary, by Dice with the task's real files (those that existed at the cut). An oracle: the files are known; "
           "it shows how much a second name could add, not how often it can be found from the query.", ""]
    out += run(os.path.join(E175, "vocabulary_anchors.json"), "anchors (352 names)")
    out += run(os.path.join(E175, "vocabulary.json"), "all names (400)")
    text = "\n".join(out)
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
