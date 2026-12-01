"""exp17.3 / exp17.4 — one change tree (v2, exp17.1), named two ways.

The tree: v2's change clusters (four views, weights 0.2 / 1 / 1 / 1 chosen on validation; spectral embedding,
Ward, <= 7 children) — the tree that holds a task's files together (median smallest node 447).

exp17.3 FACETED: every file gets its DECLARED categories — the words of its path in the band tree v3.1
(exp17.2, thresholds 0.5 / 0.05: identity / ecotone splits, boundaries from path words): e.g.
test -> fixtures -> dialects -> snowflake. A change node is named by v1's criterion (min coverage of its
children x contrast with its siblings) over these categories: the name says which declared rubrics its
files belong to, across branches ("snowflake" = the dialect file in src + its fixtures in test).

exp17.4 HYBRID: the change node's own v2 name, and beside it the band word of the branch — the identity of
its files' words (share > 0.5, path words without extension + defined names, not an identity of a change
ancestor): "v2 name | band word" (the author's example: "mysql | templater").

Measured on both: (a) the node gathering a slice the project named (a dialect, a rule group) carries the
slice's name; (b) the tree is v2's (unchanged, 447); (c) the descent of exp16.5's queries — into the child
whose label words the query names (the rarest), else "where does the word live" as v2.

Run:  python facets.py     (writes ../exp17.3 and ../exp17.4)
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT4 = os.path.join(HERE, "..", "exp17.4")
sys.path.insert(0, os.path.join(HERE, "..", "exp17.2"))
import rubricator3 as v3  # noqa: E402

v2, v1 = v3.v2, v3.v1
log = v1.log


def descend_labels(tree, q_words, idf, task_ids, mode="override"):
    """override: a child whose label the query names wins outright; bonus: the label's words the query names
    add their idf to "where does the word live" (a hint, not an order)."""
    node, right, wrong = tree, 0, False
    while node.children:
        mass = lambda ch: sum(idf.get(w, 0) * ch.doc.get(w, 0) / node.doc[w] for w in q_words if node.doc.get(w))
        lab = lambda ch: sum(idf.get(w, 0) for w in ch.label & q_words)
        named = [ch for ch in node.children if ch.label & q_words]
        if mode == "override" and named:
            best = max(named, key=lab)
        elif mode == "bonus":
            best = max(node.children, key=lambda ch: mass(ch) + lab(ch))
        else:
            best = max(node.children, key=mass)
        held = [len(task_ids & ch.fileset) for ch in node.children]
        if held[node.children.index(best)] == max(held) and max(held) > 0:
            right += 1
        else:
            wrong = True
        node = best
        if len(node.files) <= 50:
            break
    return not wrong, len(task_ids & node.fileset) >= v1.COVER * len(task_ids)


def main():
    t0 = time.time()
    c, words, now = v1.load_code()
    names = sorted(words)
    idx = {f: i for i, f in enumerate(names)}
    defs = v2.defines(names)
    tasks = v2.past_tasks(now)
    titles_of = defaultdict(list)
    for t, _, title, fs in tasks:
        if len(fs) <= v1.MAX_TASK_FILES:
            for f in fs:
                if f in idx:
                    titles_of[idx[f]].append(title)
    fwords = {i: set(v2.path_words(c, f)) | defs.get(f, set()) | {w for tl in titles_of.get(i, []) for w in c.words(tl)}
              for i, f in enumerate(names)}
    bw = {i: v3.band_words(c, f, defs) for i, f in enumerate(names)}
    pw = {i: v3.band_words(c, f, {}) for i, f in enumerate(names)}

    # the change tree (v2) and its embedding
    from scipy import sparse
    from scipy.cluster.hierarchy import linkage
    from sklearn.manifold import spectral_embedding
    wl, wc, ws, wp = v3.V2_WEIGHTS
    S = (v2.tfidf_cos([words[f] for f in names], 0.2) * wl + v2.cochange(names, tasks) * wc
         + v1.structural(names)[0] * ws + v2.tfidf_cos([v2.path_words(c, f) for f in names], 0.3) * wp) / sum(v3.V2_WEIGHTS)
    np.fill_diagonal(S, 0)
    nn = np.argpartition(-S, v1.KNN, axis=1)[:, :v1.KNN]
    rows = np.repeat(np.arange(len(names)), v1.KNN)
    A = sparse.csr_matrix((S[rows, nn.ravel()], (rows, nn.ravel())), shape=S.shape)
    del S
    E = spectral_embedding(A.maximum(A.T), n_components=v1.DIMS, random_state=1, drop_first=True)
    change = v1.build(linkage(E, method="ward"), len(names))
    v1.name_tree(change, fwords)                       # the v2 names
    cnodes = v1.all_nodes(change)
    log(f"change tree: {len(cnodes)} nodes")

    # the band tree (v3.1, 0.5 / 0.05) -> each file's declared categories
    b = v3.Builder(bw, E, fwords, 0.5, 0.05, pw=pw, ecotone=True)
    band = b.build(list(range(len(names))))
    v3.name_nodes(band, fwords)
    declared = defaultdict(set)

    def mark(n, path):
        here = path | ({n.word} if n.word else set()) | set(getattr(n, "identity", [])[:2])
        if not n.children:
            for i in n.files:
                declared[i] |= here
        for ch in n.children:
            mark(ch, here)
    mark(band, set())
    log("band tree ready")

    # labels
    v2name = {id(n): n.name for n, _ in cnodes}
    facet = {}

    class Shadow:                                       # the change tree, named over the declared categories
        def __init__(self, n):
            self.files, self.children, self.src = n.files, [Shadow(ch) for ch in n.children], n
            self.name, self.score, self.alt = "", 0.0, []
    sh = Shadow(change)
    v1.name_tree(sh, declared)
    stack = [sh]
    while stack:
        s = stack.pop()
        facet[id(s.src)] = s.alt[:2] or [s.name]
        stack += s.children

    bandword = {}

    def band_of(n, inherited):
        share = Counter(w for i in n.files for w in bw[i])
        ident = sorted((w for w, k in share.items() if k / len(n.files) > 0.5 and w not in inherited),
                       key=lambda w: -share[w])
        bandword[id(n)] = ident[:1]
        for ch in n.children:
            band_of(ch, inherited | set(ident))
    band_of(change, frozenset())

    labels = {"exp17.3 faceted": {id(n): set(facet[id(n)]) for n, _ in cnodes},
              "exp17.4 hybrid": {id(n): {v2name[id(n)]} | set(bandword[id(n)]) for n, _ in cnodes}}
    shown = {"exp17.3 faceted": lambda n: f"{v2name[id(n)]} ‖ {' + '.join(facet[id(n)])}",
             "exp17.4 hybrid": lambda n: f"{v2name[id(n)]} | {bandword[id(n)][0] if bandword[id(n)] else '—'}"}

    # queries
    df = Counter(w for s in fwords.values() for w in s)
    idf = {w: math.log(len(names) / n) for w, n in df.items()}
    db = sqlite3.connect(os.path.join(v1.TMP, "exp16_plan", "units.db"))
    qsets = [("tasks as written", "tasks.jsonl"), ("Claude's paraphrases", "tasks_paraphrased.jsonl"),
             ("qwen's paraphrases", "tasks_qwen.jsonl")]
    queries = []
    for label, fname in qsets:
        for r in map(json.loads, open(os.path.join(HERE, "..", "exp16.5", fname), encoding="utf-8")):
            if r.get("query"):
                q = r["query"]
            else:
                t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                q = f"{t}\n{d or ''}"
            ids = {idx[g] for g in r["gold"] if g in idx}
            if ids:
                queries.append((label, q, r.get("expansion") or [], ids))
    v3.add_docs(change, fwords)
    fold = list(v1.folder_nodes(names).items())

    for exp, lab in labels.items():
        outdir = HERE if exp.startswith("exp17.3") else OUT4
        os.makedirs(outdir, exist_ok=True)
        for n, _ in cnodes:
            n.label = lab[id(n)]
        # (a)
        sl = Counter()
        rows_a = []
        for (kind, g), ids in sorted(v1.slices(names).items()):
            best = None
            for n, d in cnodes:
                s = set(n.files)
                if len(ids & s) >= v1.COVER * len(ids) and (best is None or len(s) < len(best[0].files)):
                    best = (n, d)
            n, d = best
            hit = g in n.label or any(g.startswith(w) or w.startswith(g) for w in n.label if len(w) > 3)
            sl[(kind, "n")] += 1
            sl[(kind, "named")] += hit
            rows_a.append(f"| {kind} {g} | {len(ids)} | {shown[exp](n)} | {len(n.files)} | {len(ids & set(n.files)) / len(n.files):.2f} | {'yes' if hit else ''} |")
        # (c)
        descs = {}
        for mode in ("none", "override", "bonus"):
            desc = descs[mode] = defaultdict(lambda: [0, 0, 0])
            for label, q, ex, ids in queries:
                for kind in ("raw", "translated"):
                    qq = q + (" " + " ".join(ex) if kind == "translated" else "")
                    allr, found = descend_labels(change, set(c.words(qq)), idf, ids, mode)
                    d = desc[(label, kind)]
                    d[0] += allr
                    d[1] += found
                    d[2] += 1
        out = [f"# {exp} — results", "",
               ("A change tree (v2, exp17.1) named over the files' declared categories (their path in the band tree v3.1, "
                "0.5 / 0.05): **v2 name ‖ declared categories**." if exp.startswith("exp17.3") else
                "A change tree (v2, exp17.1), each branch with its band word beside its v2 name (the identity of its files' "
                "words, share > 0.5, not a change ancestor's identity): **v2 name | band word**."), "",
               f"(b) the tree is v2's (weights {v3.V2_WEIGHTS}, chosen in exp17.1): see exp17.1/results.md.", "",
               f"(a) the node gathering a slice carries the slice's name: rule groups {sl[('rules', 'named')]}/{sl[('rules', 'n')]}, "
               f"dialects {sl[('dialect', 'named')]}/{sl[('dialect', 'n')]} (band tree v3.1: see exp17.2)", "",
               "(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97); **override** = a child "
               "whose label the query names wins outright, **bonus** = the named label words add their idf to \"where does the "
               "word live\"; **no labels** = v2's own descent on this same tree:", "",
               "| queries | no labels (v2), raw | no labels, translated | override, raw | override, translated | bonus, raw | bonus, translated |", "|---|---|---|---|---|---|---|"]
        for label, _ in qsets:
            cells = [f"{descs[m][(label, k)][0]} / **{descs[m][(label, k)][1]}**"
                     for m in ("none", "override", "bonus") for k in ("raw", "translated")]
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out += ["", "<details><summary>slices, one by one</summary>", "",
                "| slice | files | node (label) | size | purity | named |", "|---|---|---|---|---|---|"] + rows_a + ["", "</details>", "",
                "## The tree, four levels", ""]

        def show(n, d):
            if d > 3:
                return
            out.append(f"{'  ' * d}- **{shown[exp](n)}** ({len(n.files)})")
            for ch in n.children:
                show(ch, d + 1)
        show(change, 0)
        out.append(f"\ntotal {time.time() - t0:.0f} s")
        open(os.path.join(outdir, "results.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
        tree = [{"depth": d, "name": shown[exp](n), "score": round(n.score, 3), "alt": sorted(n.label),
                 "files": [names[i] for i in n.files]} for n, d in cnodes]
        json.dump(tree, open(os.path.join(outdir, "tree.json"), "w", encoding="utf-8"))
        saved = {id(n): n.name for n, _ in cnodes}
        for n, _ in cnodes:
            n.name = shown[exp](n)
        v2.to_html(change, names, titles_of, os.path.join(outdir, "tree.html"))
        for n, _ in cnodes:
            n.name = saved[id(n)]
        print("\n".join(out[:20]))
        log(f"{exp} written")


if __name__ == "__main__":
    main()
