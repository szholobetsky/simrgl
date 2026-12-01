"""exp17.2 — rubricator v3 of sqlfluff: split by the BANDS of a word's share of files (RUBRICATOR §4c).

At a node (a scope of files): the share of its files holding each word (path words without the file
extension + the names the file defines, svitovyd map):
  identity  share > HI and not an ancestor's identity       -> the node's name
  entities  LO <= share <= HI and not an ancestor's identity -> candidate children
Children are chosen for mutual exclusivity, not frequency — a boundary word is one whose files rarely
hold the other candidates (a rule belongs to one group; get / init / eval sit in every rule and would cut
across): score = files x (1 - overlap with the other candidates); greedily, each child takes the node's
files with its word not yet taken, kept if >= max(3, 2 % of the node); <= 7 children; the files left over
form a child "(other)" whose bands are counted again. No word list of any kind.
Hybrid: a node the bands cannot split (no candidate, or one child taking almost all) is split by the change
clusters of v2 (exp17.1: the same spectral embedding of the four views with v2's chosen weights, Ward on
this node's files only), named by v1's criterion.
Descent: if the query names a child's boundary word — into it (the rarest such word); else "where does the
word live" as v2.
Measured as exp17.1: (a) slices the project named, (b) a test task's files in one small node, (c) descent of
exp16.5's queries; for the thresholds (HI, LO) = (0.5, 0.1) — the author's — and (0.5, 0.05), (0.3, 0.1).

Run:  python rubricator3.py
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
sys.path.insert(0, os.path.join(HERE, "..", "exp17.1"))
import rubricator2 as v2  # noqa: E402

v1 = v2.v1
log = v1.log
K, LEAF, MIN_SHARE, TAKE_ALL = 7, 25, 0.02, 0.9
def _chosen_weights():
    """exp17.1's choice on the validation tasks, read from its results (not copied by hand)."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp17.1", "results.md")
    for ln in open(p, encoding="utf-8"):
        if "← chosen" in ln:
            return tuple(float(x) for x in ln.strip("| \n").split("|")[:4])
    raise RuntimeError("no chosen weights in exp17.1/results.md")


V2_WEIGHTS = _chosen_weights()
THRESHOLDS = [(0.5, 0.1), (0.5, 0.05), (0.3, 0.1)]
VARIANT = os.environ.get("RUBRICATOR_VARIANT", "v3.1")   # v3: boundaries from all band words; v3.1: + identity (ecotone) splits, boundaries from path words


class Node(v1.Node):
    def __init__(self, files, children=(), word=""):
        super().__init__(files, children)
        self.word = word                       # the boundary word that made this node ("" = cluster / other)


def band_words(c, f, defs):
    path = f.rsplit(".", 1)[0] if "." in os.path.basename(f) else f       # the extension is a format, not a word
    return set(v2.path_words(c, path)) | defs.get(f, set())


class Builder:
    def __init__(self, bw, E, fwords, hi, lo, pw=None, ecotone=False):
        self.bw, self.E, self.fwords, self.hi, self.lo = bw, E, fwords, hi, lo
        self.pw = pw or bw                     # words a boundary may be made of (v3.1: path words only)
        self.ecotone = ecotone
        self.stats = Counter()

    def build(self, ids, inherited=frozenset(), word="", depth=0):
        node = Node(ids, word=word)
        n = len(ids)
        share = Counter(w for i in ids for w in self.bw[i])
        identity = {w for w, k in share.items() if k / n > self.hi} - inherited
        node.identity = sorted(identity, key=lambda w: -share[w])
        if n <= LEAF or depth >= 10:
            return node
        if self.ecotone:
            # the node's own identity is a boundary too: the files without its strongest new identity word
            # are another population (forest / field) — "test" at the root parts the test data from the code
            pshare = Counter(w for i in ids for w in self.pw[i])
            pid = sorted((w for w in identity if pshare[w] > self.hi * n), key=lambda w: -pshare[w])
            for w in pid:
                without = [i for i in ids if w not in self.pw[i]]
                if len(without) >= max(3, MIN_SHARE * n):
                    self.stats["identity splits"] += 1
                    with_w = [i for i in ids if w in self.pw[i]]
                    inh = inherited | {w}
                    node.children = [self.build(with_w, inh, w, depth + 1), self.build(without, inherited, "", depth + 1)]
                    return node
        pshare = Counter(w for i in ids for w in self.pw[i])
        cand = {w for w, k in pshare.items() if self.lo * n <= k <= self.hi * n} - inherited - identity
        files = {w: {i for i in ids if w in self.pw[i]} for w in cand}
        kids, taken = [], set()
        if cand:
            union_other = Counter()
            for w in cand:
                for i in files[w]:
                    union_other[i] += 1
            score = {w: len(files[w]) * (1 - sum(1 for i in files[w] if union_other[i] > 1) / len(files[w]))
                     for w in cand}
            for w in sorted(cand, key=lambda w: -score[w]):
                if len(kids) >= K - 1 or score[w] <= 0:
                    break
                mine = [i for i in ids if i in files[w] and i not in taken]
                if len(mine) >= max(3, MIN_SHARE * n):
                    kids.append((w, mine))
                    taken.update(mine)
        rest = [i for i in ids if i not in taken]
        if kids and len(taken) < TAKE_ALL * n or (kids and len(kids) > 1):
            self.stats["band splits"] += 1
            inh = inherited | identity
            node.children = [self.build(m, inh | {w}, w, depth + 1) for w, m in kids]
            if rest:
                node.children.append(self.build(rest, inh, "", depth + 1))
        else:
            self.stats["cluster splits"] += 1
            node.children = self.cluster_split(ids, inherited | identity, depth)
        if len(node.children) == 1:          # nothing divided: a leaf
            node.children = []
        return node

    def cluster_split(self, ids, inherited, depth):
        from scipy.cluster.hierarchy import linkage
        if len(ids) < 4:
            return []
        Z = linkage(self.E[ids], method="ward")
        t = v1.build(Z, len(ids))              # v1 tree over positions 0..len-1, top level only
        out = []
        for ch in t.children:
            m = [ids[p] for p in ch.files]
            out.append(self.build(m, inherited, "", depth + 1))
        return out


def name_nodes(root, fwords):
    """Band children are named by their boundary word, the root and "(other)" by their identity,
    cluster children by v1's criterion."""
    v1.name_tree(root, fwords)                 # fills name/score/alt everywhere (v1 criterion)
    stack = [root]
    while stack:
        n = stack.pop()
        if n.word:
            n.alt = [n.word] + [a for a in n.alt if a != n.word][:2]
            n.name, n.score = n.word, 1.0
        elif getattr(n, "identity", None) and (n is root or not n.children or all(c.word for c in n.children)):
            n.alt = n.identity[:3]
            n.name = n.identity[0]
        stack += n.children


def descend3(tree, q_words, idf, task_ids):
    node, right, wrong = tree, 0, False
    while node.children:
        named = [ch for ch in node.children if ch.word and ch.word in q_words]
        if named:
            best = max(named, key=lambda ch: idf.get(ch.word, 0))
        else:
            best = max(node.children, key=lambda ch: sum(idf.get(w, 0) * ch.doc.get(w, 0) / node.doc[w]
                                                         for w in q_words if node.doc.get(w)))
        held = [len(task_ids & ch.fileset) for ch in node.children]
        if held[node.children.index(best)] == max(held) and max(held) > 0:
            right += 1
        else:
            wrong = True
        node = best
        if len(node.files) <= 50:
            break
    return right, not wrong, len(task_ids & node.fileset) >= v1.COVER * len(task_ids)


def add_docs(node, fwords):
    if node.children:
        node.doc = Counter()
        for ch in node.children:
            node.doc.update(add_docs(ch, fwords))
    else:
        node.doc = Counter(w for f in node.files for w in fwords[f])
    node.fileset = set(node.files)
    return node.doc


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
    bw = {i: band_words(c, f, defs) for i, f in enumerate(names)}
    pw = {i: band_words(c, f, {}) for i, f in enumerate(names)}       # path words only (no extension)

    # v2's change clusters for the hybrid: the four views with v2's weights, spectral embedding
    from scipy import sparse
    from sklearn.manifold import spectral_embedding
    wl, wc, ws, wp = V2_WEIGHTS
    S = (v2.tfidf_cos([words[f] for f in names], 0.2) * wl + v2.cochange(names, tasks) * wc
         + v1.structural(names)[0] * ws + v2.tfidf_cos([v2.path_words(c, f) for f in names], 0.3) * wp) / sum(V2_WEIGHTS)
    np.fill_diagonal(S, 0)
    nn = np.argpartition(-S, v1.KNN, axis=1)[:, :v1.KNN]
    rows = np.repeat(np.arange(len(names)), v1.KNN)
    A = sparse.csr_matrix((S[rows, nn.ravel()], (rows, nn.ravel())), shape=S.shape)
    del S
    E = spectral_embedding(A.maximum(A.T), n_components=v1.DIMS, random_state=1, drop_first=True)
    log("v2 embedding ready")

    test = [json.loads(l) for l in open(os.path.join(HERE, "..", "exp16.5", "tasks.jsonl"), encoding="utf-8")]
    fold = list(v1.folder_nodes(names).items())
    fsz = v2.coherence([(type("N", (), {"files": list(s)})(), 0) for _, s in fold], names, [t["gold"] for t in test])
    df = Counter(w for s in fwords.values() for w in s)
    idf = {w: math.log(len(names) / n) for w, n in df.items()}
    db = sqlite3.connect(os.path.join(v1.TMP, "exp16_plan", "units.db"))
    qsets = [("tasks as written", "tasks.jsonl"), ("Claude's paraphrases", "tasks_paraphrased.jsonl"),
             ("qwen's paraphrases", "tasks_qwen.jsonl")]
    queries = {}
    for label, fname in qsets:
        for r in map(json.loads, open(os.path.join(HERE, "..", "exp16.5", fname), encoding="utf-8")):
            if r.get("query"):
                q = r["query"]
            else:
                t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                q = f"{t}\n{d or ''}"
            queries[(label, r["task"])] = (q, r.get("expansion") or [], {idx[g] for g in r["gold"] if g in idx})

    out = [f"# exp17.2 — rubricator {VARIANT}: split by the bands of a word's share (RUBRICATOR §4c)", "",
           "v3.1 = v3 + an identity (ecotone) split first — the files without the node's strongest new identity word form "
           "another child — and boundary words taken from the path only (where the project put a file), defined names kept "
           "for names and descent. v3 alone: results_v3_bands.md.", "",
           "No word list of any kind. Compared with exp17.1 (v2: change clusters only) and the folder tree.", ""]
    summary = []
    for hi, lo in THRESHOLDS:
        b = Builder(bw, E, fwords, hi, lo, pw=pw, ecotone=True) if VARIANT == "v3.1" else Builder(bw, E, fwords, hi, lo)
        root = b.build(list(range(len(names))))
        name_nodes(root, fwords)
        nodes = v1.all_nodes(root)
        tag = f"{hi:g}/{lo:g}"
        # (a)
        rub = [(f"{n.name} (d{d})", set(n.files)) for n, d in nodes]
        sl = Counter()
        rows_a = []
        for (kind, g), ids in sorted(v1.slices(names).items()):
            r, fo = v1.smallest_cover(ids, rub), v1.smallest_cover(ids, fold)
            pr = len(ids & r[1]) / len(r[1])
            nm = r[0].split(" (")[0]
            sl[(kind, "n")] += 1
            sl[(kind, "pr")] += pr
            sl[(kind, "named")] += (nm == g or g.startswith(nm) or nm.startswith(g))
            rows_a.append(f"| {kind} {g} | {len(ids)} | {r[0]} | {len(r[1])} | {pr:.2f} | {len(fo[1])} | {len(ids & fo[1]) / len(fo[1]):.2f} |")
        # (b)
        rs = v2.coherence(nodes, names, [t["gold"] for t in test])
        # (c)
        rt = v2.to_tree(root)

        def copy_words(src, dst):
            dst.word = src.word
            for s_, d_ in zip(src.children, dst.children):
                copy_words(s_, d_)
        copy_words(root, rt)
        add_docs(rt, fwords)
        desc = {}
        for (label, task), (q, ex, ids) in queries.items():
            if not ids:
                continue
            for kind in ("raw", "translated"):
                qq = q + (" " + " ".join(ex) if kind == "translated" else "")
                right, allr, found = descend3(rt, set(c.words(qq)), idf, ids)
                d = desc.setdefault((label, kind), [0, 0, 0])
                d[0] += allr
                d[1] += found
                d[2] += 1
        w = lambda x, k: sum(v <= k for v in x)
        summary.append((tag, len(nodes), b.stats, sl, rs, desc))
        out += [f"## Thresholds > {hi:g} identity, {lo:g}–{hi:g} entities — {len(nodes)} nodes "
                f"({b.stats['identity splits']} identity splits, {b.stats['band splits']} band splits, {b.stats['cluster splits']} cluster splits)", "",
                f"(a) slices: rules purity **{sl[('rules', 'pr')] / sl[('rules', 'n')]:.2f}**, named {sl[('rules', 'named')]}/{sl[('rules', 'n')]}; "
                f"dialects purity **{sl[('dialect', 'pr')] / sl[('dialect', 'n')]:.2f}**, named {sl[('dialect', 'named')]}/{sl[('dialect', 'n')]} "
                f"(v2: exp17.1/results.md; folders: rules 0.00, dialects 1.00)", "",
                f"(b) test tasks with ≥ 2 files ({len(rs)}): median smallest node **{np.median(rs):.0f}** (folders {np.median(fsz):.0f}); "
                f"within ≤ 50: {w(rs, 50)}; ≤ 200: {w(rs, 200)}; smaller than the folder / larger: "
                f"{sum(a < b_ for a, b_ in zip(rs, fsz))} / {sum(a > b_ for a, b_ in zip(rs, fsz))}", "",
                "(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):", "",
                "| queries | raw | translated |", "|---|---|---|"]
        v2ref = {("tasks as written", "raw"): "14 / 5", ("tasks as written", "translated"): "22 / 10",
                 ("Claude's paraphrases", "raw"): "12 / 7", ("Claude's paraphrases", "translated"): "20 / 11",
                 ("qwen's paraphrases", "raw"): "23 / 13", ("qwen's paraphrases", "translated"): "23 / 12"}
        for label, _ in qsets:
            cells = []
            for kind in ("raw", "translated"):
                a_, f_, n_ = desc[(label, kind)]
                cells.append(f"{a_} / **{f_}**")
            out.append(f"| {label} | {cells[0]} | {cells[1]} |")
        out += ["", "<details><summary>slices, one by one</summary>", "",
                "| slice | files | v3 node | size | purity | folder size | folder purity |", "|---|---|---|---|---|---|---|"]
        out += rows_a + ["", "</details>", ""]
        if (hi, lo) == THRESHOLDS[0]:
            def show(n, d):
                if d > 3:
                    return
                kind = "band" if n.word else "cluster/other"
                out.append(f"{'  ' * d}- **{n.name}** ({len(n.files)}; {kind}; identity: {', '.join(getattr(n, 'identity', [])[:4])})")
                for ch in n.children:
                    show(ch, d + 1)
            out += ["### The tree (author's thresholds), four levels", ""]
            show(root, 0)
            out.append("")
            v2.to_html(root, names, titles_of, os.path.join(HERE, "tree.html"))
            json.dump([{"depth": d, "name": n.name, "score": round(n.score, 3), "alt": n.alt, "word": n.word,
                        "files": [names[i] for i in n.files]} for n, d in nodes],
                      open(os.path.join(HERE, "tree.json"), "w", encoding="utf-8"))
        log(f"thresholds {tag} done")
    out.append(f"\ntotal {time.time() - t0:.0f} s")
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
