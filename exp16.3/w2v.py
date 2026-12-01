"""exp16.3 — word2vec trained on the project's own history as a translator from the task's
language to the project's: "* long identifiers alert" -> alias, max_alias_length, AL06.

Two corpora, both from the task database (mokosh, sqlfluff, texts cleaned by `mokosh clean`):
  A  the words of each task (TITLE + DESCRIPTION_CLEAN)
  B  the same words + the identifiers its commits touched: names on the +/- lines of DIFF and
     the changed files' names, written as "id:<name>" (and "id:<part>" for each part), so the
     people's word "alias" and the code's id:alias stay two words that co-occur
Tasks that changed more than MAX_FILES files (releases, mass refactors) are left out: they tie
everything to everything. No pair is chosen by hand; nothing knows where an answer lives.

word2vec CBOW learns to guess a word from the words around it — the question asked here:
  masks  every query word in turn replaced by "*", the others guess it (the author's idea);
         the guesses summed over the masks
  whole  all query words together guess one more word
The guesses are filtered to the project's vocabulary today (svitovyd map: defined names, their
parts, file names) and to the corpus's own side: A any word, B only id: words.

Measured on the 14 plain-language tasks of exp16.2:
  - translation: does the expansion (top 10 words) hold a word of the gold rule (its code, its
    pre-2.0 code, its config keys, its group)? The rule's words are read from its file for the
    measure only.
  - retrieval: the query alone vs the query + its expansion, given to svitovyd (files_for_text,
    the map) and gamayun (the ontology of the history): the gold rule file in the top 5.

Run:  python w2v.py [--db units.db] [--clone sqlfluff]   (default: %TEMP%/exp16_plan/…)
"""
from __future__ import annotations

import argparse
import ast
import glob
import os
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp16.2"))
from translator import TASKS  # noqa: E402

TMP = os.environ.get("TEMP", "/tmp")
ap = argparse.ArgumentParser()
ap.add_argument("--db", default=os.path.join(TMP, "exp16_plan", "units.db"))
ap.add_argument("--clone", default=os.path.join(TMP, "exp16_plan", "sqlfluff"))
ap.add_argument("--topn", type=int, default=10)
ARGS = ap.parse_args()

MAX_FILES = 40
MAX_IDS = 100            # identifiers of a task (its most frequent)
MAX_WORDS = 150          # words of a task text
COPIES = 3               # random orders of each task's bag of words
GROUP = {"AL": "aliasing", "AM": "ambiguous", "CP": "capitalisation", "CV": "convention",
         "LT": "layout", "RF": "references", "ST": "structure"}
STOP = set("""a an the to be should when are is was were it its this that these those of in on at by for
from with without as or and not no but if then than so we i you he she they them our your my me do does
did done have has had can could would will shall may might must make sure like one way stick out least
all any some each every there here which what who how why where also just only very too more most
into about after before over under up down get got use used using want need needs new same other""".split())
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def parts(name):
    """snake_case / CamelCase / dotted -> lower-case parts (>= 3 letters)."""
    out = []
    for p in re.split(r"[_.]+", name):
        out += re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|[A-Z]+|\d+", p)
    return [x.lower() for x in out if len(x) >= 3 and not x.isdigit()]


def words(text):
    """A text -> its lower-case words (identifiers split into their parts too), no stop words."""
    out = []
    for t in TOKEN.findall(text or ""):
        lo = t.lower()
        if "_" in t or re.search(r"[a-z][A-Z]", t):
            out += [p for p in parts(t) if p not in STOP]
            out.append(lo)
        elif len(lo) >= 2 and lo not in STOP:
            out.append(lo)
    return out


def identifier_like(t):
    return "_" in t or re.search(r"[a-z][A-Z]", t) or re.fullmatch(r"[A-Z]{1,3}\d{2,3}", t)


def ids_of(diff, path):
    """The identifiers of one (commit, file): its file name and the names on its changed lines."""
    c = Counter()
    stem = os.path.splitext(os.path.basename(path))[0]
    c[stem.lower()] += 3
    for d in path.split("/")[:-1][-2:]:
        c[d.lower()] += 1
    for ln in (diff or "").splitlines():
        if ln[:1] in "+-" and not ln.startswith(("+++", "---")):
            for t in TOKEN.findall(ln):
                if len(t) >= 3 and identifier_like(t):
                    c[t.lower()] += 1
                    for p in parts(t):
                        c[p] += 1
    return c


# ── the corpus ───────────────────────────────────────────────────────────────

def load_corpus():
    db = sqlite3.connect(ARGS.db)
    cols = {r[1] for r in db.execute('PRAGMA table_info("TASK")')}
    if "DESCRIPTION_CLEAN" not in cols:
        sys.exit("run `mokosh clean` on the database first")
    text = {n: f"{t or ''}\n{d or ''}" for n, t, d in db.execute('SELECT NAME, TITLE, DESCRIPTION_CLEAN FROM "TASK"')}
    files = defaultdict(set)
    idc = defaultdict(Counter)
    for name, path, diff in db.execute('SELECT TASK_NAME, PATH, DIFF FROM "COMMIT" WHERE TASK_NAME IS NOT NULL AND TASK_NAME != ""'):
        if name not in text or not path:
            continue
        files[name].add(path)
        if isinstance(diff, bytes):
            diff = diff.decode("utf-8", "replace")
        idc[name].update(ids_of(diff, path))
    A, B, skipped = [], [], 0
    for name, t in text.items():
        w = words(t)[:MAX_WORDS]
        if len(w) < 3:
            continue
        A.append(w)
        if not files.get(name):
            continue
        if len(files[name]) > MAX_FILES:
            skipped += 1
            continue
        ids = ["id:" + i for i, _ in idc[name].most_common(MAX_IDS)]
        B.append(w + ids)
    return A, B, skipped, len(text)


def project_vocab():
    """Today's code: names defined in the svitovyd map, their parts, the files' names."""
    vocab = set()
    mp = os.path.join(ARGS.clone, ".svitovyd", "map.txt")
    cur = None
    for ln in open(mp, encoding="utf-8", errors="replace"):
        if ln and not ln[0].isspace() and not ln.startswith("#") and ln.strip():
            cur = ln.strip()
            vocab.add(os.path.splitext(os.path.basename(cur))[0].lower())
        elif ln.strip().startswith("defines"):
            for n in re.findall(r"([A-Za-z_][A-Za-z0-9_.]*)\(ln:", ln):
                vocab.add(n.lower())
                vocab.update(parts(n))
    return vocab, mp


def gold_words(code):
    """The rule's own words — read from its file, for the measure only."""
    f = glob.glob(os.path.join(ARGS.clone, "src", "sqlfluff", "rules", "*", f"{code}.py"))[0]
    tree = ast.parse(open(f, encoding="utf-8").read())
    g = {code.lower(), GROUP[code[:2]]}
    for c in [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name.startswith("Rule_")]:
        g.add(c.name.lower())
        for st in c.body:
            if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name):
                t, v = st.targets[0].id, st.value
                if t == "name" and isinstance(v, ast.Constant):
                    g.add(v.value.lower())
                if t in ("config_keywords", "aliases") and isinstance(v, (ast.List, ast.Tuple)):
                    g.update(e.value.lower() for e in v.elts if isinstance(e, ast.Constant))
    return g, os.path.relpath(f, ARGS.clone).replace("\\", "/")


# ── translation ──────────────────────────────────────────────────────────────

def expand(model, q, how, side, vocab, topn):
    qw = [w for w in words(q) if w in model.wv.key_to_index]
    if not qw:
        return []
    allv = len(model.wv)
    score = Counter()
    contexts = [qw] if how == "whole" else [qw[:i] + qw[i + 1:] for i in range(len(qw))] if len(qw) > 1 else [qw]
    for ctx in contexts:
        for w, p in model.predict_output_word(ctx, topn=allv) or []:
            score[w] += p
    out, seen = [], set(qw)
    for w, _ in score.most_common():
        name = w[3:] if w.startswith("id:") else w
        if side == "B" and not w.startswith("id:"):
            continue
        if name in seen or name not in vocab or name in STOP:
            continue
        seen.add(name)
        out.append(name)
        if len(out) == topn:
            break
    return out


# ── retrieval ────────────────────────────────────────────────────────────────

def search_tools(vocab_map):
    sys.path.insert(0, r"C:\Projects\magura")
    from magura.triangulate import _gamayun, _svitovyd
    gdir = os.path.join(ARGS.clone, ".gamayun", "sqlfluff")

    def run(q):
        return {"svitovyd": [x["file"] for x in _svitovyd(q, vocab_map, 50, [])],
                "gamayun": [x["file"] for x in _gamayun(q, gdir, 50)]}
    return run


def rank(files, want):
    return next((i + 1 for i, f in enumerate(files) if any(f.endswith(w) for w in want)), None)


def main():
    from gensim.models import Word2Vec
    t0 = time.time()
    A, B, skipped, ntask = load_corpus()
    vocab, mp = project_vocab()
    t_corpus = time.time() - t0
    models = {}
    rnd = random.Random(1)
    for side, corpus in (("A", A), ("B", B)):
        t = time.time()
        # a task is a bag of words (identifiers are appended, not placed): three random orders of
        # it with a window of 15 let every word meet the rest at a cost CBOW can bear on a CPU
        bags = []
        for s in corpus:
            for _ in range(COPIES):
                b = list(s)
                rnd.shuffle(b)
                bags.append(b)
        rnd.shuffle(bags)
        models[side] = Word2Vec(bags, vector_size=100, window=15, min_count=2, sg=0, negative=10,
                                epochs=20, workers=1, seed=1)
        models[side].train_time = time.time() - t
    search = search_tools(mp)
    variants = [(s, h) for s in ("A", "B") for h in ("masks", "whole")]
    out = [f"corpus: {ntask} tasks; A {len(A)} texts, B {len(B)} texts with identifiers "
           f"({skipped} tasks over {MAX_FILES} files left out); read in {t_corpus:.0f} s; "
           f"vocab A {len(models['A'].wv)}, B {len(models['B'].wv)}, today's code {len(vocab)} names/parts; "
           f"training A {models['A'].train_time:.0f} s, B {models['B'].train_time:.0f} s", ""]
    hits = Counter()
    top5 = Counter()
    detail = []
    for q, code in TASKS:
        gold, gfile = gold_words(code)
        old = [w for w in gold if re.fullmatch(r"l\d{3}", w)]
        want = [gfile] + [f"src/sqlfluff/rules/{o.upper()}.py" for o in old]
        res = search(q)
        r0 = {t: rank(v, want) for t, v in res.items()}
        for t in r0:
            top5[("query", t)] += bool(r0[t] and r0[t] <= 5)
        detail.append(f"## {code}  {q}\n   gold words: {', '.join(sorted(gold))}\n"
                      f"   query alone: svitovyd {fmt(r0['svitovyd'])}, gamayun {fmt(r0['gamayun'])}")
        for s, h in variants:
            ex = expand(models[s], q, h, s, vocab, ARGS.topn)
            hit = next((i + 1 for i, w in enumerate(ex) if w in gold), None)
            hits[(s, h)] += bool(hit)
            res = search(q + " " + " ".join(ex))
            r = {t: rank(v, want) for t, v in res.items()}
            for t in r:
                top5[((s, h), t)] += bool(r[t] and r[t] <= 5)
            detail.append(f"   {s} {h:5}: {', '.join(ex)}\n"
                          f"            gold word {fmt(hit)}; svitovyd {fmt(r['svitovyd'])}, gamayun {fmt(r['gamayun'])}")
    n = len(TASKS)
    out.append(f"| variant | a gold word in the {ARGS.topn} | svitovyd top 5 | gamayun top 5 |")
    out.append("|---|---|---|---|")
    out.append(f"| query alone | — | {top5[('query', 'svitovyd')]}/{n} | {top5[('query', 'gamayun')]}/{n} |")
    for v in variants:
        out.append(f"| {v[0]} {v[1]} | {hits[v]}/{n} | {top5[(v, 'svitovyd')]}/{n} | {top5[(v, 'gamayun')]}/{n} |")
    out += ["", "A = task words only; B = task words + the identifiers of their commits (id: words); "
            "masks = each query word guessed by the others; whole = one more word guessed by all", ""]
    out += detail
    out.append(f"\ntotal {time.time() - t0:.0f} s")
    text = "\n".join(out)
    print(text)
    open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8").write(text + "\n")


def fmt(v):
    return f"#{v}" if v else "-"


if __name__ == "__main__":
    main()
