"""exp17.1 — rubricator v2 of sqlfluff (concepts/RUBRICATOR.md), on exp16.5's cut.

Changes against exp17 (v1):
  - a fourth view, the DECLARED one: tf-idf cosine of the path words (folder names, file name parts;
    words in > 30 % of paths left out) — it ties dialect_snowflake.py to fixtures/dialects/snowflake/*
    and AL06.py to AL06.yml with no knowledge of the layout, through rare shared path words;
  - names from the node's identifiers (svitovyd `defines` and their parts), path words and the titles of
    the past tasks that changed its files — not from the file text (the fixtures are SQL);
  - the view weights chosen on a VALIDATION set: the 100 latest past tasks (before the cut), left out of
    the co-change view while choosing; the 100 test tasks of exp16.5 are only reported;
  - the descent of queries through the tree (the use of a rubricator): at each level the child whose
    words (names, identifiers, past task titles) match the query best (share of the child's files holding
    the word x idf); the folder tree descended the same way for comparison;
  - tree.html: the tree to unfold by clicking, with sample files and past task titles per node.

Run:  python rubricator2.py      (needs exp16.5's cut and exp17/rubricator.py)
"""
from __future__ import annotations

import html
import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp17"))
import rubricator as v1  # noqa: E402

COVER = v1.COVER
N_VALID = 100
GRID = [(wl, 1.0, ws, wp) for wl in (0.2, 1.0) for ws in (0.0, 1.0) for wp in (0.0, 0.5, 1.0)]
TITLE_SHARE = 0.05       # reported only
# (2026-11-04: a hand-written list — fix, add, dialect, rule, fixture, statement, segment, grammar… — filtered
# names and queries here; sqlfluff knowledge in the method, removed; no stop list replaces it)
log = v1.log


# ── data ─────────────────────────────────────────────────────────────────────

def path_words(c, f):
    return [w for w in c.words(" ".join(re.split(r"[/._-]", f))) if not w.isdigit()]


def defines(names):
    out = defaultdict(set)
    cur = None
    idx = set(names)
    for ln in open(os.path.join(v1.WT, ".svitovyd", "map.txt"), encoding="utf-8", errors="replace"):
        if ln and not ln[0].isspace() and ln.strip() and not ln.startswith("#"):
            f = ln.strip().replace("\\", "/")
            cur = f if f in idx else None
        elif cur and ln.strip().startswith("defines"):
            for n in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\(ln:", ln):
                out[cur].add(n.lower())
                out[cur].update(v1_parts(n))
    return out


def v1_parts(n):
    sys.path.insert(0, os.path.join(HERE, "..", "exp16.4"))
    import code2w
    return code2w.parts(n)


def past_tasks(now):
    """[(name, first date, title, files)] of the past database, oldest first."""
    db = sqlite3.connect(v1.PAST_DB)
    title = dict(db.execute('SELECT NAME, TITLE FROM "TASK"'))
    files, first = defaultdict(set), {}
    for t, p, d in db.execute('SELECT TASK_NAME, PATH, CMT_DATE FROM "COMMIT" WHERE TASK_NAME IS NOT NULL AND TASK_NAME != ""'):
        if p:
            files[t].add(now(p))
            first[t] = min(first.get(t, d), d)
    return sorted(((t, first[t], title.get(t) or "", fs) for t, fs in files.items()), key=lambda x: x[1])


def cochange(names, tasks):
    idx = {f: i for i, f in enumerate(names)}
    W = np.zeros((len(names), len(names)), dtype=np.float32)
    for _, _, _, fs in tasks:
        ids = sorted({idx[f] for f in fs if f in idx})
        if len(fs) > v1.MAX_TASK_FILES or len(ids) < 2:
            continue
        w = 1.0 / (len(ids) - 1)
        for a in ids:
            W[a, ids] += w
            W[a, a] -= w
    d = np.sqrt(np.clip(W.sum(1), 0, None)) + 1e-9
    W = W / d[:, None] / d[None, :]
    return v1.scale(W)


def tfidf_cos(docs, max_df):
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(analyzer=lambda x: x, min_df=2, max_df=max_df, sublinear_tf=True).fit_transform(docs)
    return v1.scale((X @ X.T).toarray().astype(np.float32))


def tree_from(S, names):
    from scipy import sparse
    from scipy.cluster.hierarchy import linkage
    from sklearn.manifold import spectral_embedding
    S = S.copy()
    np.fill_diagonal(S, 0)
    nn = np.argpartition(-S, v1.KNN, axis=1)[:, :v1.KNN]
    rows = np.repeat(np.arange(len(names)), v1.KNN)
    A = sparse.csr_matrix((S[rows, nn.ravel()], (rows, nn.ravel())), shape=S.shape)
    A = A.maximum(A.T)
    E = spectral_embedding(A, n_components=v1.DIMS, random_state=1, drop_first=True)
    return v1.build(linkage(E, method="ward"), len(names))


def coherence(nodes, names, tasks):
    """Mean log2 of the smallest node holding >= 80 % of a task's files (multi-file tasks only)."""
    idx = {f: i for i, f in enumerate(names)}
    sets = [set(n.files) for n, _ in nodes]
    out = []
    for fs in tasks:
        ids = {idx[f] for f in fs if f in idx}
        if len(ids) < 2:
            continue
        out.append(min(len(s) for s in sets if len(ids & s) >= COVER * len(ids)))
    return out


# ── descent ──────────────────────────────────────────────────────────────────

class Tree:
    """A node: files (ids), children; doc = Counter of words over its files (share computed on demand)."""
    def __init__(self, files, children):
        self.files, self.children = files, children


def folder_tree(names):
    def make(prefix, ids):
        groups = defaultdict(list)
        leaf = []
        for i in ids:
            rest = names[i][len(prefix):].split("/")
            (groups[rest[0]] if len(rest) > 1 else leaf).append(i)
        kids = [make(prefix + g + "/", v) for g, v in sorted(groups.items())]
        kids += [Tree([i], []) for i in leaf] if kids else []
        return Tree(ids, kids if len(kids) > 1 or (kids and kids[0].children) else [])
    return make("", list(range(len(names))))


def to_tree(node):
    return Tree(list(node.files), [to_tree(c) for c in node.children])


def add_docs(node, fwords):
    """node.doc = Counter: in how many of the node's files each word is (bottom-up, once)."""
    if node.children:
        node.doc = Counter()
        for ch in node.children:
            node.doc.update(add_docs(ch, fwords))
    else:
        node.doc = Counter(w for f in node.files for w in fwords[f])
    node.fileset = set(node.files)
    return node.doc


def descend(tree, q_words, fwords, idf, task_ids):
    """Steps chosen right (the child holding most of the task's files), and the final node."""
    node, right, wrong_at = tree, 0, None
    while node.children:
        best, best_s = None, -1
        # where does each query word live: the share of the parent's files holding it that fall into the
        # child (a share of the child's own files favoured small children — a single README at the root won)
        for ch in node.children:
            s = sum(idf.get(w, 0) * ch.doc.get(w, 0) / node.doc[w] for w in q_words if node.doc.get(w))
            if s > best_s:
                best, best_s = ch, s
        held = [len(task_ids & ch.fileset) for ch in node.children]
        if held[node.children.index(best)] == max(held) and max(held) > 0:
            right += 1
        elif wrong_at is None:
            wrong_at = right
        node = best
        if len(node.files) <= 50:
            break
    found = len(task_ids & node.fileset) >= COVER * len(task_ids)
    return right, wrong_at is None, found, len(node.files)


# ── html ─────────────────────────────────────────────────────────────────────

def to_html(root, names, titles_of, path):
    def node(n, d):
        files = [names[i] for i in n.files]
        tc = Counter(t for i in n.files for t in titles_of.get(i, []))
        s = (f"<summary><b>{html.escape(n.name)}</b> — {len(files)} files, nameability {n.score:.2f}"
             f"<span class=alt>{html.escape(' · '.join(n.alt[1:]))}</span></summary>")
        body = ("<div class=info><div>" + "<br>".join(html.escape(f) for f in sorted(files)[:8])
                + (f"<br>… {len(files) - 8} more" if len(files) > 8 else "") + "</div>"
                + ("<div class=tasks>" + "<br>".join(html.escape(t[:90]) for t, _ in tc.most_common(5)) + "</div>" if tc else "")
                + "</div>")
        kids = "".join(node(c, d + 1) for c in n.children)
        return f"<details{' open' if d < 1 else ''}>{s}{body}{kids}</details>"
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>sqlfluff rubricator v2</title><style>
body{{font:14px system-ui,sans-serif;margin:20px;max-width:1100px}} details{{margin-left:18px;border-left:1px solid #ddd;padding-left:8px}}
summary{{cursor:pointer;padding:2px 0}} .alt{{color:#888;margin-left:10px;font-size:12px}}
.info{{display:flex;gap:30px;font-size:12px;color:#555;margin:4px 0 6px 14px}} .tasks{{color:#2a5}}
</style></head><body><h2>sqlfluff — rubricator v2 (exp17.1)</h2>
<p>Click a node to unfold it. Each node: its name (the term that fits all its children and not its siblings), the number of
files, the nameability (0–1) and other name candidates; inside: some of its files (left) and the titles of the past tasks that
changed them most often (green).</p>{node(root, 0)}</body></html>"""
    open(path, "w", encoding="utf-8").write(doc)


# ── run ──────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    c, words, now = v1.load_code()
    names = sorted(words)
    idx = {f: i for i, f in enumerate(names)}
    log(f"{len(names)} files")
    lex = tfidf_cos([words[f] for f in names], 0.2)
    pth = tfidf_cos([path_words(c, f) for f in names], 0.3)
    st, links = v1.structural(names)
    tasks = past_tasks(now)
    valid, train = tasks[-N_VALID:], tasks[:-N_VALID]
    co_train = cochange(names, [t for t in train])
    log(f"views ready; {len(tasks)} past tasks, validation = the latest {N_VALID}")

    vfiles = [t[3] for t in valid]
    grid = []
    for wl, wc, ws, wp in GRID:
        S = (lex * wl + co_train * wc + st * ws + pth * wp) / (wl + wc + ws + wp)
        root = tree_from(S, names)
        nodes = v1.all_nodes(root)
        sizes = coherence(nodes, names, vfiles)
        grid.append(((wl, wc, ws, wp), float(np.mean(np.log2(sizes))), float(np.median(sizes))))
        log(f"weights {wl}/{wc}/{ws}/{wp}: validation mean log2 size {grid[-1][1]:.2f}, median {grid[-1][2]:.0f}")
    best = min(grid, key=lambda g: g[1])[0]
    wl, wc, ws, wp = best
    co_all = cochange(names, tasks)
    S = (lex * wl + co_all * wc + st * ws + pth * wp) / (wl + wc + ws + wp)
    del lex, pth, st, co_all, co_train
    root = tree_from(S, names)
    del S

    # names from identifiers, path words and past task titles
    defs = defines(names)
    titles_of = defaultdict(list)
    for t, _, title, fs in tasks:
        if len(fs) <= v1.MAX_TASK_FILES:
            for f in fs:
                if f in idx:
                    titles_of[idx[f]].append(title)
    fwords = {}
    for i, f in enumerate(names):
        tw = {w for tl in titles_of.get(i, []) for w in c.words(tl)}
        fwords[i] = set(path_words(c, f)) | defs.get(f, set()) | tw
    tdf = Counter(w for _, _, title, _ in tasks for w in set(c.words(title)))
    template = {w for w, n in tdf.items() if n > TITLE_SHARE * len(tasks)}
    generic = v1.generic_words(fwords)
    # no stop list for names or queries (see exp17 name_tree): the criterion and idf decide; the frequent
    # words are only reported
    NAME_STOP = set()
    v1.name_tree(root, fwords)
    nodes = v1.all_nodes(root)
    log(f"final tree: weights {best}, {len(nodes)} nodes")

    out = ["# exp17.1 — results", "",
           "No stop list for names or queries (no project words removed by hand or by frequency): names come from the "
           "criterion alone, queries are weighed by idf. For reference — frequent words, kept: "
           f"{len(template)} in > {TITLE_SHARE:.0%} of past task titles ({', '.join(sorted(template))}); "
           f"{len(generic)} in > {v1.GENERIC_SHARE:.0%} of the files.", "",
           "## Weights of the views, chosen on the validation tasks (the 100 latest before the cut, out of co-change)", "",
           "| lexical | co-change | structural | declared (path words) | mean log2 node size | median |", "|---|---|---|---|---|---|"]
    for w, m, med in sorted(grid, key=lambda g: g[1]):
        out.append(f"| {w[0]:g} | {w[1]:g} | {w[2]:g} | {w[3]:g} | {m:.2f} | {med:.0f} |" + (" ← chosen" if w == best else ""))

    # (a) the declared hierarchy
    rub = [(f"{n.name} (d{d})", set(n.files)) for n, d in nodes]
    fold = list(v1.folder_nodes(names).items())
    out += ["", "## (a) Does the tree gather what the project itself named? (slices: a dialect = its dialect file + "
            "fixtures; a rule group = its rule files + their test cases)", "",
            "Smallest node holding ≥ 80 % of the slice: its size and purity (the slice's share of the node; 1 = exactly the slice).", "",
            "| slice | files | rubricator node | size | purity | folder node | size | purity |", "|---|---|---|---|---|---|---|---|"]
    summ = Counter()
    for (kind, g), ids in sorted(v1.slices(names).items()):
        r, fo = v1.smallest_cover(ids, rub), v1.smallest_cover(ids, fold)
        pr, pf = len(ids & r[1]) / len(r[1]), len(ids & fo[1]) / len(fo[1])
        nm = r[0].split(" (")[0]
        summ[(kind, "n")] += 1
        summ[(kind, "pr")] += pr
        summ[(kind, "pf")] += pf
        summ[(kind, "named")] += (nm == g or g.startswith(nm) or nm.startswith(g))
        out.append(f"| {kind} {g} | {len(ids)} | {r[0]} | {len(r[1])} | {pr:.2f} | {fo[0]} | {len(fo[1])} | {pf:.2f} |")
    out.append("")
    for kind in ("rules", "dialect"):
        n = summ[(kind, "n")]
        out.append(f"- {kind}: {n} slices; mean purity rubricator **{summ[(kind, 'pr')] / n:.2f}**, folders {summ[(kind, 'pf')] / n:.2f}; "
                   f"named after the slice: {summ[(kind, 'named')]}")

    # (b) task coherence on the test tasks
    test = [json.loads(l) for l in open(os.path.join(HERE, "..", "exp16.5", "tasks.jsonl"), encoding="utf-8")]
    rs = coherence(nodes, names, [t["gold"] for t in test])
    fsz = coherence([(type("N", (), {"files": list(s)})(), 0) for _, s in fold], names, [t["gold"] for t in test])
    w = lambda x, n: sum(v <= n for v in x)
    out += ["", "## (b) The 100 test tasks (after the cut): the smallest node holding ≥ 80 % of a task's files (tasks with ≥ 2 files)", "",
            "| tree | tasks | median size | within ≤ 50 | within ≤ 200 | smaller than the folder / larger |", "|---|---|---|---|---|---|",
            f"| rubricator v2 | {len(rs)} | {np.median(rs):.0f} | {w(rs, 50)} | {w(rs, 200)} | {sum(a < b for a, b in zip(rs, fsz))} / {sum(a > b for a, b in zip(rs, fsz))} |",
            f"| folders | {len(fsz)} | {np.median(fsz):.0f} | {w(fsz, 50)} | {w(fsz, 200)} | |",
            "| rubricator v1 (exp17, `all`) | 66 | 959 | 14 | 22 | 52 / 9 |"]

    # (c) the descent of queries
    df = Counter(w for s in fwords.values() for w in s)
    idf = {w: math.log(len(names) / n) for w, n in df.items()}
    rt, ft = to_tree(root), folder_tree(names)
    fw_folder = {i: set(path_words(c, names[i])) | defs.get(names[i], set())
                 | {w for tl in titles_of.get(i, []) for w in c.words(tl)} for i in range(len(names))}
    add_docs(rt, fwords)
    add_docs(ft, fw_folder)
    qsets = [("tasks as written", None), ("Claude's paraphrases", "tasks_paraphrased.jsonl"), ("qwen's paraphrases", "tasks_qwen.jsonl")]
    db = sqlite3.connect(os.path.join(v1.TMP, "exp16_plan", "units.db"))
    out += ["", "## (c) The descent of a query: at each level the child whose words match the query best", "",
            "right steps = the chosen child holds the most of the task's files; reached = a node ≤ 50 files holding ≥ 80 % of them "
            "(tasks with ≥ 1 file at the cut; translated = + the 10 D-masks words of exp16.5).", "",
            "| queries | tree | mean right steps | all steps right | reached ≤ 50 files with the task |", "|---|---|---|---|---|"]
    for label, fname in qsets:
        rows = [json.loads(l) for l in open(os.path.join(HERE, "..", "exp16.5", fname or "tasks.jsonl"), encoding="utf-8")]
        for kind in ("raw", "translated"):
            for tname, tree, fw in (("rubricator", rt, fwords), ("folders", ft, fw_folder)):
                rights, alls, founds, n = 0, 0, 0, 0
                for r in rows:
                    ids = {idx[g] for g in r["gold"] if g in idx}
                    if not ids:
                        continue
                    if r.get("query"):
                        q = r["query"]
                    else:
                        t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                        q = f"{t}\n{d or ''}"
                    if kind == "translated":
                        q += " " + " ".join(r.get("expansion") or [])
                    qw = set(c.words(q)) - NAME_STOP
                    right, all_right, found, _ = descend(tree, qw, fw, idf, ids)
                    rights += right
                    alls += all_right
                    founds += found
                    n += 1
                out.append(f"| {label}, {kind} | {tname} | {rights / n:.2f} | {alls}/{n} | {founds}/{n} |")
        log(f"descent done: {label}")

    out.append(f"\ntotal {time.time() - t0:.0f} s")
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    to_html(root, names, titles_of, os.path.join(HERE, "tree.html"))
    json.dump([{"depth": d, "name": n.name, "score": round(n.score, 3), "alt": n.alt, "files": [names[i] for i in n.files]}
               for n, d in nodes], open(os.path.join(HERE, "tree.json"), "w", encoding="utf-8"))
    print("\n".join(out))


if __name__ == "__main__":
    main()
