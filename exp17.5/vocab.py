"""exp17.5 — the smallest vocabulary of a project: names from the files and from Jira that explain
the tasks' files (minimum description length), arranged into layers — nested and not.

No user language anywhere: the names come from
  path   a word of a file's path (folders, file name parts, no extension) -> the files whose path holds it
  code   a name a file defines, or a part of it (svitovyd map)            -> the files defining it
  jira   a word of past task titles                                      -> the files changed by >= 2 past
                                                                            tasks whose title holds it
A name explains a task by the Dice coefficient (= F1) between their file sets: high only when the name
covers the task's files and little else. A vocabulary explains a task by its best name. Built greedily on
the PAST tasks (exp16.5's cut, tasks <= 40 files): each step adds the name that raises the sum of the
tasks' best Dice most (facility location — submodular, the greedy choice is within 1 - 1/e of the best).
Measured on the FUTURE tasks (exp16.5's 100 test tasks): the mean best Dice of one name, against every
folder, every node of the change tree (v2, exp17.1) and of the band tree (v3.1, exp17.2), as names.

Layers:
  nested   the parent of a name = the smallest broader name of the vocabulary holding >= 80 % of its files
           (node1 / node1.4 / node1.4.2 — the path jev would be asked along)
  flat     the vocabulary cut by size (broad > 200 files, middle 21-200, fine <= 20) and by source

Run:  python vocab.py      (needs exp16.5's cut; ~2 min)
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp17.2"))
import rubricator3 as v3  # noqa: E402

v2, v1 = v3.v2, v3.v1
log = v1.log
MAX_SHARE = 0.3            # a name holding more than this share of the files explains nothing
BUDGET = 400
MODE = os.environ.get("VOCAB_MODE", "all")   # all: path / code / jira names; anchors: a word in Jira titles AND in the
                                             # code (path or defined names) — the files the code points it to
CURVE = (10, 25, 50, 100, 150, 200, 300, 400)


def main():
    t0 = time.time()
    c, words, now = v1.load_code()
    names = sorted(words)
    N = len(names)
    idx = {f: i for i, f in enumerate(names)}
    defs = v2.defines(names)
    tasks = v2.past_tasks(now)
    train = [(t, title, {idx[f] for f in fs if f in idx}) for t, _, title, fs in tasks if len(fs) <= v1.MAX_TASK_FILES]
    train = [x for x in train if x[2]]
    test = [json.loads(l) for l in open(os.path.join(HERE, "..", "exp16.5", "tasks.jsonl"), encoding="utf-8")]
    test = [(r["task"], r["title"], {idx[g] for g in r["gold"] if g in idx}) for r in test]
    test = [x for x in test if x[2]]
    log(f"{N} files; {len(train)} past tasks to learn from, {len(test)} future tasks to measure on")

    # candidates
    cand = {}
    path_f, code_f = defaultdict(set), defaultdict(set)
    for i, f in enumerate(names):
        for w in v3.band_words(c, f, {}):
            path_f[w].add(i)
        for w in defs.get(f, set()):
            code_f[w].add(i)
    jira_tasks = defaultdict(list)
    for _, title, fs in train:
        for w in set(c.words(title)):
            jira_tasks[w].append(fs)
    jira_f = {}
    for w, lst in jira_tasks.items():
        cnt = Counter(i for fs in lst for i in fs)
        s = {i for i, k in cnt.items() if k >= 2}
        if s:
            jira_f[w] = s
    if MODE == "anchors":
        talked = set(jira_tasks)                    # words of past task titles (people's words in the tracker)
        for w in talked:
            s = path_f.get(w, set()) | code_f.get(w, set())
            if 2 <= len(s) <= MAX_SHARE * N:
                cand[f"anchor:{w}"] = s
    else:
        for src, d in (("path", path_f), ("code", code_f), ("jira", jira_f)):
            for w, s in d.items():
                if 2 <= len(s) <= MAX_SHARE * N:
                    cand[f"{src}:{w}"] = s
    keys = list(cand)
    log(f"candidates ({MODE}): {len(keys)}")

    def matrix(sets):
        rows = [r for r, s in enumerate(sets) for _ in s]
        cols = [i for s in sets for i in s]
        return sparse.csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=(len(sets), N))

    C = matrix([cand[k] for k in keys])
    fsize = np.asarray(C.sum(1)).ravel()

    def dice(Tsets):
        T = matrix(Tsets)
        inter = (C @ T.T).tocsr()
        tsize = np.asarray(T.sum(1)).ravel()
        r, k = inter.nonzero()
        vals = 2 * np.asarray(inter[r, k]).ravel() / (fsize[r] + tsize[k])
        return sparse.csr_matrix((vals, (r, k)), shape=inter.shape)

    Dtr = dice([fs for _, _, fs in train])
    Dte = dice([fs for _, _, fs in test])
    log(f"dice matrices: train nnz {Dtr.nnz}, test nnz {Dte.nnz}")

    # greedy facility location on the past tasks
    best = np.zeros(Dtr.shape[1])
    chosen, curve = [], []
    G = Dtr.copy()
    for step in range(BUDGET):
        G.data = np.maximum(0, Dtr.data - best[Dtr.indices])
        gains = np.asarray(G.sum(1)).ravel()
        gains[chosen] = -1
        w = int(gains.argmax())
        if gains[w] < 0.5:
            break
        chosen.append(w)
        row = Dtr.getrow(w)
        best[row.indices] = np.maximum(best[row.indices], row.data)
        if len(chosen) in CURVE:
            bte = np.asarray(Dte[chosen].max(0).todense()).ravel()
            curve.append((len(chosen), best.mean(), bte.mean()))
    log(f"vocabulary: {len(chosen)} names")
    bte = np.asarray(Dte[chosen].max(0).todense()).ravel()
    if not curve or curve[-1][0] != len(chosen):
        curve.append((len(chosen), best.mean(), bte.mean()))
    allbest = np.asarray(Dte.max(0).todense()).ravel()

    # baselines: every folder, every node of v2 / v3.1 trees, as names
    def best_dice(groups, Tsets):
        out = []
        for fs in Tsets:
            out.append(max(2 * len(fs & g) / (len(fs) + len(g)) for g in groups if g & fs) if any(g & fs for g in groups) else 0)
        return np.array(out)
    folders = [set(s) for s in v1.folder_nodes(names).values()]
    tsets = [fs for _, _, fs in test]

    def tree_groups(p):
        t = json.load(open(p, encoding="utf-8"))
        return [{idx[f] for f in n["files"] if f in idx} for n in t]
    base = {"every folder": (folders, best_dice(folders, tsets))}
    for lab, p in (("every node of the change tree (v2, exp17.1)", os.path.join(HERE, "..", "exp17.1", "tree.json")),
                   ("every node of the band tree (v3.1, exp17.2)", os.path.join(HERE, "..", "exp17.2", "tree.json"))):
        g = tree_groups(p)
        base[lab] = (g, best_dice(g, tsets))

    # layers
    vk = [keys[w] for w in chosen]
    vset = {k: cand[k] for k in vk}
    parent = {}
    for k in vk:
        s = vset[k]
        ups = [u for u in vk if len(vset[u]) > len(s) and len(s & vset[u]) >= 0.8 * len(s)]
        parent[k] = min(ups, key=lambda u: len(vset[u])) if ups else None
    kids = defaultdict(list)
    for k, p in parent.items():
        kids[p].append(k)
    depth = {}

    def dep(k):
        if k not in depth:
            depth[k] = 0 if parent[k] is None else dep(parent[k]) + 1
        return depth[k]
    for k in vk:
        dep(k)
    size_layer = lambda k: "broad" if len(vset[k]) > 200 else ("middle" if len(vset[k]) > 20 else "fine")

    # AL06
    al = idx.get("src/sqlfluff/rules/aliasing/AL06.py")
    al_names = [k for k in vk if al in vset[k]]

    def chain(k):
        out = []
        while k:
            out.append(k)
            k = parent[k]
        return list(reversed(out))

    # report
    covered = len({i for k in vk for i in vset[k]})
    out = [f"# exp17.5 — the smallest vocabulary ({MODE}): names from the files and Jira that explain the tasks", "",
           f"Files reachable through the vocabulary: {covered} of {N} ({covered / N:.0%}).", "",
           f"{N} files; learned on {len(train)} past tasks (<= {v1.MAX_TASK_FILES} files), measured on {len(test)} future tasks "
           f"(exp16.5). Candidates: {len(keys)} names (a name = a word + the files it points to; path / code / jira). "
           "A name explains a task by Dice (F1) of their file sets; a vocabulary by its best name.", "",
           "## How large must the vocabulary be (greedy, on the past tasks)", "",
           "| names | mean best Dice, past tasks | mean best Dice, future tasks |", "|---|---|---|"]
    out += [f"| {n} | {a:.3f} | {b:.3f} |" for n, a, b in curve]
    out += [f"| all {len(keys)} candidates (no choice) | | {allbest.mean():.3f} |", "",
            "## Against the trees and folders (future tasks, the best single name / node)", "",
            "| names | how many | mean best Dice | tasks with Dice ≥ 0.5 |", "|---|---|---|---|",
            f"| **the vocabulary** | {len(vk)} | **{bte.mean():.3f}** | {int((bte >= 0.5).sum())} |"]
    for lab, (g, arr) in base.items():
        out.append(f"| {lab} | {len(g)} | {arr.mean():.3f} | {int((arr >= 0.5).sum())} |")
    src_cnt = Counter(k.split(":")[0] for k in vk)
    out += ["", f"Sources of the chosen names: " + ", ".join(f"{s} {n}" for s, n in src_cnt.most_common()), "",
            "## The first 40 names (in the order chosen — each the largest gain)", "",
            "| # | name | files | layer by size | nested depth | parent |", "|---|---|---|---|---|---|"]
    for r, k in enumerate(vk[:40], 1):
        out.append(f"| {r} | {k} | {len(vset[k])} | {size_layer(k)} | {depth[k]} | {parent[k] or '—'} |")
    dd = Counter(depth.values())
    br = [len(v) for p, v in kids.items() if p is not None]
    out += ["", "## Layers", "",
            f"- nested: {len(kids[None])} roots; depth distribution " + ", ".join(f"{d}: {n}" for d, n in sorted(dd.items()))
            + f"; children per parent — median {np.median(br) if br else 0:.0f}, max {max(br) if br else 0}",
            "- flat by size: " + ", ".join(f"{l} {n}" for l, n in Counter(size_layer(k) for k in vk).most_common())
            + "; by source: " + ", ".join(f"{s} {n}" for s, n in src_cnt.most_common()), "",
            "## AL06 (src/sqlfluff/rules/aliasing/AL06.py)", "",
            f"names of the vocabulary that hold it: {', '.join(f'{k} ({len(vset[k])})' for k in al_names) or 'none'}", ""]
    for k in al_names[:6]:
        out.append(f"- chain: {' / '.join(chain(k))}")
    out.append(f"\ntotal {time.time() - t0:.0f} s")
    text = "\n".join(out)
    suffix = "" if MODE == "all" else f"_{MODE}"
    open(os.path.join(HERE, f"results{suffix}.md"), "w", encoding="utf-8").write(text + "\n")
    json.dump({"names": [{"name": k, "files": [names[i] for i in sorted(vset[k])], "parent": parent[k], "depth": depth[k]}
                         for k in vk]}, open(os.path.join(HERE, f"vocabulary{suffix}.json"), "w", encoding="utf-8"), indent=0)
    # the nested layers as a tree for tree_viewer.py (preorder, a virtual root)
    tree = [{"depth": 0, "name": "vocabulary", "score": 0, "alt": [], "files": sorted({names[i] for k in vk for i in vset[k]})}]

    def emit(k, d):
        tree.append({"depth": d, "name": k, "score": 0, "alt": [size_layer(k)], "files": [names[i] for i in sorted(vset[k])]})
        for ch in sorted(kids[k], key=lambda x: -len(vset[x])):
            emit(ch, d + 1)
    for r in sorted(kids[None], key=lambda x: -len(vset[x])):
        emit(r, 1)
    json.dump(tree, open(os.path.join(HERE, f"tree{suffix}.json"), "w", encoding="utf-8"))
    print(text)


if __name__ == "__main__":
    main()
