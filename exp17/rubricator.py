"""exp17 — a first rubricator of sqlfluff (concepts/RUBRICATOR.md): a tree of named nodes, <= 7
children each, built from three views of the files, checked against the hierarchy the project wrote.

Files: the worktree of exp16.5 (the code before the 100 latest tasks), its tracked text files.
Views (each scaled so its 99th percentile of non-zero similarities is 1, then averaged):
  lexical      cosine of tf-idf over the file's words (identifiers split into parts, path words)
  evolutionary files changed in the same past task (exp16.5's past db, tasks <= 40 files, renames
               followed); a task of n files adds 1/(n-1) to each of its pairs; cosine-normalised
  structural   svitovyd map links of kind import / call / ref (expr = a bare word match, left out)
Tree: a k-nearest-neighbour graph of the similarity (k = 20), its spectral embedding (40 dims),
Ward linkage (v0, average linkage on 1 - similarity, chained: results_v0_average.md), turned top-down into a tree of <= 7 children
(the largest group split until there are 7), recursively until a node holds <= LEAF files.
Name of a node: the term with the best  min over its children of the share of the child's files that
hold the term  x  (1 - its share in the node's siblings) — it must fit every child and not the
neighbours (RUBRICATOR §4a). A leaf: its own share x (1 - siblings' share). The score is kept as the
node's "nameability".

Measured against the project's own hierarchy (the gold):
  rule groups  slice = src/sqlfluff/rules/<group>/XXnn.py + test/fixtures/rules/std_rule_cases/XXnn*.yml
  dialects     slice = src/sqlfluff/dialects/dialect_<d>*.py + test/fixtures/dialects/<d>/*
For each slice: the smallest node holding >= 80 % of it — its size, purity (slice files / node files),
its name — in the rubricator and in the folder tree. And the 100 tasks of exp16.5: does one node at
level L hold >= 80 % of a task's files (those existing at the cut), rubricator vs folders of depth L.

Run:  python rubricator.py     (needs exp16.5's cut: %TEMP%/exp16_plan/cut)
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TEMP", "/tmp")
CUT = os.path.join(TMP, "exp16_plan", "cut")
WT = os.path.join(CUT, "sqlfluff")
PAST_DB = os.path.join(CUT, "past.db")
MAX_TASK_FILES = 40
K = 7
LEAF = 25
KNN = 20
DIMS = 40
COVER = 0.8
GENERIC_SHARE = 0.2      # generic_words(): reported only, not used to filter names
# (2026-11-04: a hand-written list of sqlfluff words — sqlfluff, select, table, fixtures… — filtered the names
# here; project knowledge in the method, removed. A frequency filter in its place hid the same words, among
# them the ones that name a level well — so names are decided by the criterion alone)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_code():
    sys.argv = [sys.argv[0], "--db", PAST_DB, "--clone", WT, "--no-emb"]
    sys.path.insert(0, os.path.join(HERE, "..", "exp16.4"))
    import code2w as c
    return c, c.code_files(all_text=True), c.renames()   # every non-binary tracked file (2026-11-04)


# ── views ────────────────────────────────────────────────────────────────────

def scale(m):
    nz = m[m > 0]
    if nz.size:
        m /= np.percentile(nz, 99)
        np.clip(m, 0, 1, out=m)
    return m


def lexical(words, names):
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(analyzer=lambda x: x, min_df=2, max_df=0.2, sublinear_tf=True)
    X = v.fit_transform([words[f] for f in names])
    return scale((X @ X.T).toarray().astype(np.float32))


def cochange(names, now):
    idx = {f: i for i, f in enumerate(names)}
    db = sqlite3.connect(PAST_DB)
    files = defaultdict(set)
    for t, p in db.execute('SELECT TASK_NAME, PATH FROM "COMMIT" WHERE TASK_NAME IS NOT NULL AND TASK_NAME != ""'):
        if p:
            files[t].add(now(p))
    W = np.zeros((len(names), len(names)), dtype=np.float32)
    used = 0
    for fs in files.values():
        ids = sorted({idx[f] for f in fs if f in idx})
        if len(fs) > MAX_TASK_FILES or len(ids) < 2:
            continue
        used += 1
        w = 1.0 / (len(ids) - 1)
        for a in ids:
            for b in ids:
                if a != b:
                    W[a, b] += w
    d = np.sqrt(W.sum(1)) + 1e-9
    W = W / d[:, None] / d[None, :]
    return scale(W), used


def structural(names):
    idx = {f: i for i, f in enumerate(names)}
    A = np.zeros((len(names), len(names)), dtype=np.float32)
    cur = None
    n = 0
    for ln in open(os.path.join(WT, ".svitovyd", "map.txt"), encoding="utf-8", errors="replace"):
        if ln and not ln[0].isspace() and ln.strip() and not ln.startswith("#"):
            cur = idx.get(ln.strip().replace("\\", "/"))
        elif cur is not None and ln.strip().startswith("links"):
            m = re.match(r"\s*links\s+→\s+(.+?)\s+\((.*)\)\s*$", ln)
            if not m:
                continue
            kinds = {k.split(":")[0] for part in m.group(2).split(", ") for k in part.split(":")[0].split(",")}
            tgt = idx.get(m.group(1).replace("\\", "/"))
            if tgt is not None and tgt != cur and kinds & {"import", "call", "ref"}:
                A[cur, tgt] = A[tgt, cur] = 1
                n += 1
    d = np.sqrt(A.sum(1)) + 1e-9
    A = A / d[:, None] / d[None, :]
    return scale(A), n


# ── the tree ─────────────────────────────────────────────────────────────────

class Node:
    def __init__(self, files, children=()):
        self.files = files
        self.children = list(children)
        self.name, self.score, self.alt = "", 0.0, []


def build(Z, n_files):
    from scipy.cluster.hierarchy import to_tree
    root = to_tree(Z)

    def leaves(t):
        return t.pre_order()

    def expand(t, depth):
        groups = [t]
        while len(groups) < K:
            cand = [g for g in groups if not g.is_leaf()]
            if not cand:
                break
            g = max(cand, key=lambda x: x.count)
            if g.count <= LEAF and len(groups) > 1:
                break
            groups.remove(g)
            groups += [g.get_left(), g.get_right()]
        kids = []
        for g in sorted(groups, key=lambda x: -x.count):
            if g.count > LEAF and depth < 8:
                kids.append(expand(g, depth + 1))
            else:
                kids.append(Node(leaves(g)))
        return Node(leaves(t), kids)
    return expand(root, 0)


def generic_words(fwords, share=GENERIC_SHARE):
    """Words held by more than `share` of the files — learned, not listed."""
    df = Counter(w for ws in fwords.values() for w in ws)
    return {w for w, n in df.items() if n > share * len(fwords)}


def name_tree(root, fwords, exclude=frozenset()):
    # no stop list: a word common to all the siblings gets no contrast and is not a name there, but the
    # same word can be the best name one level up ("fixtures" tells the test data from the code at the top;
    # a global filter — hand-written or learned by frequency — hid it everywhere)

    def cov(files):
        c = Counter()
        for f in files:
            c.update(fwords[f])
        n = len(files)
        return {t: v / n for t, v in c.items()}

    def walk(node, siblings):
        sib = cov([f for s in siblings for f in s.files]) if siblings else {}
        if node.children:
            parts = [cov(c.files) for c in node.children]
            common = set.intersection(*(set(p) for p in parts))
            scores = {t: min(p[t] for p in parts) * (1 - sib.get(t, 0)) for t in common}
        else:
            own = cov(node.files)
            scores = {t: v * (1 - sib.get(t, 0)) for t, v in own.items()}
        scores = {t: s for t, s in scores.items() if t not in exclude and len(t) > 2 and not t.isdigit()}
        best = sorted(scores.items(), key=lambda kv: -kv[1])[:3]
        node.name, node.score = (best[0] if best else ("?", 0.0))
        node.alt = [t for t, _ in best]
        for c in node.children:
            walk(c, [s for s in node.children if s is not c])
    walk(root, [])


# ── the measures ─────────────────────────────────────────────────────────────

def all_nodes(root):
    out, stack = [], [(root, 0)]
    while stack:
        n, d = stack.pop()
        out.append((n, d))
        stack += [(c, d + 1) for c in n.children]
    return out


def folder_nodes(names):
    groups = defaultdict(set)
    for i, f in enumerate(names):
        parts = f.split("/")[:-1]
        for d in range(len(parts) + 1):
            groups["/".join(parts[:d]) or "."].add(i)
    return groups


def smallest_cover(slice_ids, candidates):
    best = None
    for key, files in candidates:
        hit = len(slice_ids & files)
        if hit >= COVER * len(slice_ids) and (best is None or len(files) < len(best[1])):
            best = (key, files)
    return best


def slices(names):
    out = {}
    for i, f in enumerate(names):
        m = re.match(r"src/sqlfluff/rules/([a-z_]+)/([A-Z]{2}\d{2})\.py$", f)
        if m:
            out.setdefault(("rules", m.group(1)), set()).add(i)
    codes = defaultdict(set)
    for (_, g), ids in out.items():
        codes[g] = {re.search(r"([A-Z]{2}\d{2})\.py$", names[i]).group(1) for i in ids}
    for i, f in enumerate(names):
        m = re.match(r"test/fixtures/rules/std_rule_cases/([A-Z]{2}\d{2})", f)
        if m:
            for g, cs in codes.items():
                if m.group(1) in cs:
                    out[("rules", g)].add(i)
    fx = {f.split("/")[3] for f in names if f.startswith("test/fixtures/dialects/") and f.count("/") >= 4}
    for d in fx:
        ids = {i for i, f in enumerate(names) if f.startswith(f"test/fixtures/dialects/{d}/")
               or re.match(rf"src/sqlfluff/dialects/dialect_{d}(_\w+)?\.py$", f)}
        if any(names[i].startswith("src/") for i in ids):
            out[("dialect", d)] = ids
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", default="1,1,1", help="weights of the views: lexical,co-change,structural")
    ap.add_argument("--name", default="", help="suffix of results_<name>.md / tree_<name>.json")
    a = ap.parse_args()
    wl, wc, ws = (float(x) for x in a.w.split(","))
    suffix = f"_{a.name}" if a.name else ""
    t0 = time.time()
    c, words, now = load_code()
    names = sorted(words)
    fwords = {i: set(w) for i, w in enumerate(words[f] for f in names)}
    log(f"{len(names)} files")
    S = lexical(words, names) * wl
    log("lexical done")
    co, used = cochange(names, now)
    S += co * wc
    del co
    log(f"co-change done ({used} past tasks)")
    st, links = structural(names)
    S += st * ws
    del st
    log(f"structural done ({links} links)")
    S /= (wl + wc + ws)
    np.fill_diagonal(S, 0)
    # v0 (average linkage on 1 - S) chained: most pairs are 0, the tree was "everything minus one file"
    # per level (results_v0_average.md). v1: a k-nearest-neighbour graph, its spectral embedding, Ward.
    from scipy import sparse
    from scipy.cluster.hierarchy import linkage
    from sklearn.manifold import spectral_embedding
    nn = np.argpartition(-S, KNN, axis=1)[:, :KNN]
    rows = np.repeat(np.arange(len(names)), KNN)
    vals = S[rows, nn.ravel()]
    del S
    A = sparse.csr_matrix((vals, (rows, nn.ravel())), shape=(len(names), len(names)))
    A = A.maximum(A.T)
    E = spectral_embedding(A, n_components=DIMS, random_state=1, drop_first=True)
    Z = linkage(E, method="ward")
    log("embedding + ward done")
    root = build(Z, len(names))
    name_tree(root, fwords)
    nodes = all_nodes(root)
    log(f"tree: {len(nodes)} nodes")

    rub = [(f"{n.name} (d{d})", set(n.files)) for n, d in nodes]
    fold = list(folder_nodes(names).items())
    out = [f"weights lexical / co-change / structural = {wl:g} / {wc:g} / {ws:g}", f"files {len(names)}; views: lexical tf-idf, co-change ({used} past tasks <= {MAX_TASK_FILES} files), "
           f"structural ({links} import/call/ref links); tree: {len(nodes)} nodes, <= {K} children, leaves <= {LEAF} files", ""]

    out += ["## The project's own hierarchy: the smallest node holding >= 80 % of a slice", "",
            "| slice | files | rubricator node (name) | size | purity | folder node | size | purity |",
            "|---|---|---|---|---|---|---|---|"]
    summary = Counter()
    for (kind, g), ids in sorted(slices(names).items()):
        r = smallest_cover(ids, rub)
        fo = smallest_cover(ids, fold)
        pr = len(ids & r[1]) / len(r[1])
        pf = len(ids & fo[1]) / len(fo[1])
        named = g in (r[0].split(" (")[0], ) or g.startswith(r[0].split(" (")[0])
        summary[(kind, "n")] += 1
        summary[(kind, "rub_better")] += pr > pf
        summary[(kind, "rub_purity")] += pr
        summary[(kind, "fold_purity")] += pf
        summary[(kind, "named")] += named
        out.append(f"| {kind} {g} | {len(ids)} | {r[0]} | {len(r[1])} | {pr:.2f} | {fo[0]} | {len(fo[1])} | {pf:.2f} |")
    out.append("")
    for kind in ("rules", "dialect"):
        n = summary[(kind, "n")]
        if n:
            out.append(f"{kind}: {n} slices; mean purity rubricator {summary[(kind, 'rub_purity')] / n:.2f} vs folders "
                       f"{summary[(kind, 'fold_purity')] / n:.2f}; rubricator purer in {summary[(kind, 'rub_better')]}; "
                       f"the node named after the slice in {summary[(kind, 'named')]}")

    tasks = [json.loads(l) for l in open(os.path.join(HERE, "..", "exp16.5", "tasks.jsonl"), encoding="utf-8")]
    idx = {f: i for i, f in enumerate(names)}
    by_level = defaultdict(list)
    for n, d in nodes:
        by_level[d].append(set(n.files))
    fold_by_depth = defaultdict(list)
    for key, files in fold:
        fold_by_depth[0 if key == "." else key.count("/") + 1].append(files)
    out += ["", "## The 100 latest tasks (exp16.5): one node holds >= 80 % of a task's files (existing at the cut)", "",
            "| level / depth | rubricator nodes | tasks | folders | tasks |", "|---|---|---|---|---|"]
    for L in range(1, 6):
        def held(groups):
            k = 0
            for t in tasks:
                ids = {idx[g] for g in t["gold"] if g in idx}
                if ids and any(len(ids & s) >= COVER * len(ids) for s in groups):
                    k += 1
            return k
        out.append(f"| {L} | {len(by_level[L])} | {held(by_level[L])} | {len(fold_by_depth[L])} | {held(fold_by_depth[L])} |")

    # size-aware: the smallest node holding >= 80 % of a task's files — a giant node holds every task
    def cover_sizes(groups):
        sizes = []
        for t in tasks:
            ids = {idx[g] for g in t["gold"] if g in idx}
            if not ids:
                continue
            fit = [len(s) for s in groups if len(ids & s) >= COVER * len(ids)]
            sizes.append(min(fit) if fit else len(names))
        return sizes
    rub_sets = [set(n.files) for n, _ in nodes]
    fold_sets = [f for _, f in fold]
    rs, fs = cover_sizes(rub_sets), cover_sizes(fold_sets)
    rng = np.random.default_rng(1)
    rand = []
    for _ in range(5):
        perm = rng.permutation(len(names))
        rand.append(np.median(cover_sizes([{int(perm[i]) for i in s} for s in rub_sets])))
    med = lambda x: float(np.median(x))
    within = lambda x, n: sum(1 for v in x if v <= n)
    out += ["", "## The 100 tasks, size-aware: the smallest node holding >= 80 % of a task's files", "",
            "| tree | median size | tasks within <= 50 files | within <= 200 | within <= 1000 |", "|---|---|---|---|---|",
            f"| rubricator | {med(rs):.0f} | {within(rs, 50)} | {within(rs, 200)} | {within(rs, 1000)} |",
            f"| folders | {med(fs):.0f} | {within(fs, 50)} | {within(fs, 200)} | {within(fs, 1000)} |",
            f"| rubricator with files shuffled (5 runs, median of medians) | {np.median(rand):.0f} | | | |"]

    out += ["", "## The tree, three levels (name, files, nameability; alternatives)", ""]

    def show(n, d):
        if d > 3:
            return
        out.append(f"{'  ' * d}- **{n.name}** ({len(n.files)}, {n.score:.2f}; {', '.join(n.alt[1:])})")
        for ch in n.children:
            show(ch, d + 1)
    show(root, 0)
    out.append(f"\ntotal {time.time() - t0:.0f} s")
    text = "\n".join(out)
    open(os.path.join(HERE, f"results{suffix}.md"), "w", encoding="utf-8").write(text + "\n")
    tree = [{"depth": d, "name": n.name, "score": round(n.score, 3), "alt": n.alt, "files": [names[i] for i in n.files]}
            for n, d in nodes]
    json.dump(tree, open(os.path.join(HERE, f"tree{suffix}.json"), "w", encoding="utf-8"))
    print(text[:6000])


if __name__ == "__main__":
    main()
