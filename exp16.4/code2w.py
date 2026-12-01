"""exp16.4 — the translator trained on the code itself, and the file enriched with its tasks.

exp16.3 trained word2vec on the task history: AL06 never came, because the history pairs
"alias length" with the rule once. The rule's words live in its code ("Enforce table alias
lengths", min_alias_length, Rule_AL06). Here, with no knowledge of the layout:

  C   word2vec on the code: every tracked text file of the repository (sources, docs, test
      fixtures) in chunks of CHUNK words in their own order — identifiers split into parts and
      kept whole, words of docstrings, comments and literals as they stand
  D   C + bags of a task's words and the code words of a file it changed (the file's 30 most
      characteristic words, tf-idf over files): the task's language meets the file's. Renames
      followed through git (L066.py -> AL06.py); tasks over MAX_FILES files left out; per file at
      most PER_FILE tasks, the most specific first (fewest files changed)

Translation as exp16.3 (CBOW guesses for a masked query word / the whole query, only words of
today's code, top 10; is a word of the gold rule among them; the query + the 10 words given to
svitovyd and gamayun). And the documents themselves as a search, no translation step:
  bm25 C   the file's code words (FTS5 BM25)
  bm25 D   the file's code words + the texts of its tasks
  emb D    granite-embedding:30m over the file in the task's language: its path and the titles and
           first lines of its tasks (simargl's code index — the code embedded — is exp16.2's 5/14)
The gold: the rule's file; measured on the 14 plain-language tasks of exp16.2.

Run:  python code2w.py   (defaults: %TEMP%/exp16_plan/{units.db, sqlfluff}; Ollama on localhost)
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import random
import re
import sqlite3
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp16.2"))
from translator import TASKS  # noqa: E402

TMP = os.environ.get("TEMP", "/tmp")
ap = argparse.ArgumentParser()
ap.add_argument("--db", default=os.path.join(TMP, "exp16_plan", "units.db"))
ap.add_argument("--clone", default=os.path.join(TMP, "exp16_plan", "sqlfluff"))
ap.add_argument("--host", default="http://localhost:11434")
ap.add_argument("--topn", type=int, default=10)
ap.add_argument("--no-emb", action="store_true")
ARGS = ap.parse_args()

CHUNK = 100
MAX_FILE_BYTES = 300_000
MAX_FILES = 40
PER_FILE = 20
TOP_CODE_WORDS = 30
MAX_WORDS = 150
EMB_MODEL = "granite-embedding:30m"
GROUP = {"AL": "aliasing", "AM": "ambiguous", "CP": "capitalisation", "CV": "convention",
         "LT": "layout", "RF": "references", "ST": "structure"}
STOP = set("""a an the to be should when are is was were it its this that these those of in on at by for
from with without as or and not no but if then than so we i you he she they them our your my me do does
did done have has had can could would will shall may might must make sure like one way stick out least
all any some each every there here which what who how why where also just only very too more most
into about after before over under up down get got use used using want need needs new same other
def self return import none true false class elif else try except finally raise pass lambda yield
while assert del global nonlocal async await str int bool list dict tuple set optional any cls
args kwargs param params returns type types typing""".split())
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
TEXT_EXT = {".py", ".sql", ".yml", ".yaml", ".md", ".rst", ".txt", ".cfg", ".toml", ".ini", ".rs", ".sqlfluff", ""}


def parts(name):
    out = []
    for p in re.split(r"[_.]+", name):
        out += re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|[A-Z]+|\d+", p)
    return [x.lower() for x in out if len(x) >= 3 and not x.isdigit()]


def words(text):
    out = []
    for t in TOKEN.findall(text or ""):
        lo = t.lower()
        if "_" in t or re.search(r"[a-z][A-Z]", t):
            out += [p for p in parts(t) if p not in STOP]
            out.append(lo)
        elif len(lo) >= 2 and lo not in STOP:
            out.append(lo)
    return out


# ── the code ─────────────────────────────────────────────────────────────────

def code_files(all_text=False):
    """{path: words} of the tracked files. Default (exp16.4 / 16.5, kept for reproducibility): only TEXT_EXT
    extensions, files <= MAX_FILE_BYTES, strict utf-8. all_text=True (the rubricator trees, exp17+, 2026-11-04):
    every tracked file that is not binary (no NUL byte in its first 8 KB), any size, undecodable bytes replaced —
    the size limit had dropped src/sqlfluff/dialects/dialect_snowflake.py (> 300 KB), the extension list the
    docs site's json / ts / vue / css."""
    out = subprocess.run(["git", "ls-files"], cwd=ARGS.clone, capture_output=True, text=True, encoding="utf-8").stdout
    files = {}
    for f in out.splitlines():
        ext = os.path.splitext(f)[1].lower()
        p = os.path.join(ARGS.clone, f)
        if not os.path.isfile(p):
            continue
        if all_text:
            with open(p, "rb") as fh:
                data = fh.read()
            if b"\x00" in data[:8192]:
                continue
            text = data.decode("utf-8", "replace")
        else:
            if ext not in TEXT_EXT or os.path.getsize(p) > MAX_FILE_BYTES:
                continue
            try:
                text = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
        files[f] = words(" ".join(re.split(r"[/._-]", f)) + "\n" + text)
    return files


def renames():
    """old path -> today's path, through every rename git recorded (oldest first, chains followed)."""
    out = subprocess.run(["git", "log", "-M", "--diff-filter=R", "--name-status", "--format=", "--reverse", "HEAD"],
                         cwd=ARGS.clone, capture_output=True, text=True, encoding="utf-8").stdout
    nxt = {}
    for ln in out.splitlines():
        p = ln.split("\t")
        if len(p) == 3 and p[0].startswith("R"):
            nxt[p[1]] = p[2]

    def now(path):
        seen = set()
        while path in nxt and path not in seen:
            seen.add(path)
            path = nxt[path]
        return path
    return now


def task_links(current, now):
    db = sqlite3.connect(ARGS.db)
    text = {n: f"{t or ''}\n{d or ''}" for n, t, d in db.execute('SELECT NAME, TITLE, DESCRIPTION_CLEAN FROM "TASK"')}
    title = {n: t or "" for n, t in db.execute('SELECT NAME, TITLE FROM "TASK"')}
    files = defaultdict(set)
    for name, path in db.execute('SELECT DISTINCT TASK_NAME, PATH FROM "COMMIT" WHERE TASK_NAME IS NOT NULL AND TASK_NAME != ""'):
        if name in text and path:
            files[name].add(path)
    per_file = defaultdict(list)
    big = 0
    for name, fs in files.items():
        if len(fs) > MAX_FILES:
            big += 1
            continue
        for f in fs:
            cur = now(f)
            if cur in current:
                per_file[cur].append((len(fs), name))
    for f in per_file:
        per_file[f] = [n for _, n in sorted(per_file[f])[:PER_FILE]]
    return text, title, per_file, big


def characteristic(files):
    df = Counter()
    for w in files.values():
        df.update(set(w))
    n = len(files)
    top = {}
    for f, w in files.items():
        tf = Counter(w)
        top[f] = [x for x, _ in sorted(tf.items(), key=lambda kv: -kv[1] * math.log(n / df[kv[0]]))[:TOP_CODE_WORDS]]
    return top


# ── the measure (as exp16.3) ─────────────────────────────────────────────────

def gold_words(code):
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


def project_vocab():
    vocab = set()
    for ln in open(os.path.join(ARGS.clone, ".svitovyd", "map.txt"), encoding="utf-8", errors="replace"):
        if ln and not ln[0].isspace() and not ln.startswith("#") and ln.strip():
            vocab.add(os.path.splitext(os.path.basename(ln.strip()))[0].lower())
        elif ln.strip().startswith("defines"):
            for n in re.findall(r"([A-Za-z_][A-Za-z0-9_.]*)\(ln:", ln):
                vocab.add(n.lower())
                vocab.update(parts(n))
    return vocab


def expand(model, q, how, vocab, topn):
    qw = [w for w in words(q) if w in model.wv.key_to_index]
    if not qw:
        return []
    score = Counter()
    contexts = [qw] if how == "whole" or len(qw) == 1 else [qw[:i] + qw[i + 1:] for i in range(len(qw))]
    for ctx in contexts:
        for w, p in model.predict_output_word(ctx, topn=len(model.wv)) or []:
            score[w] += p
    out, seen = [], set(qw)
    for w, _ in score.most_common():
        if w in seen or w not in vocab or w in STOP:
            continue
        seen.add(w)
        out.append(w)
        if len(out) == topn:
            break
    return out


def rank(files, want):
    return next((i + 1 for i, f in enumerate(files) if any(f.endswith(w) for w in want)), None)


def fmt(v):
    return f"#{v}" if v else "-"


# ── direct search over the file documents ────────────────────────────────────

def bm25_index(docs):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(d, tokenize='unicode61')")
    names = list(docs)
    db.executemany("INSERT INTO t(rowid, d) VALUES (?, ?)", [(i + 1, docs[f]) for i, f in enumerate(names)])

    def search(q, k=50):
        terms = [w for w in words(q) if w not in STOP]
        if not terms:
            return []
        rows = db.execute("SELECT rowid FROM t WHERE t MATCH ? ORDER BY rank LIMIT ?",
                          (" OR ".join(f'"{w}"' for w in dict.fromkeys(terms)), k)).fetchall()
        return [names[r[0] - 1] for r in rows]
    return search


def embed(texts):
    body = json.dumps({"model": EMB_MODEL, "input": texts}).encode()
    req = urllib.request.Request(ARGS.host + "/api/embed", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["embeddings"]


def emb_index(docs):
    names = list(docs)
    vecs = []
    for i in range(0, len(names), 16):
        vecs += embed([docs[f] for f in names[i:i + 16]])
    norm = [math.sqrt(sum(x * x for x in v)) or 1 for v in vecs]

    def search(q, k=50):
        qv = embed([q])[0]
        qn = math.sqrt(sum(x * x for x in qv)) or 1
        s = [(sum(a * b for a, b in zip(qv, v)) / (qn * n), f) for v, n, f in zip(vecs, norm, names)]
        return [f for _, f in sorted(s, reverse=True)[:k]]
    return search


# ── run ──────────────────────────────────────────────────────────────────────

def main():
    from gensim.models import Word2Vec
    sys.path.insert(0, r"C:\Projects\magura")
    from magura.triangulate import _gamayun, _svitovyd
    t0 = time.time()
    files = code_files()
    now = renames()
    text, title, per_file, big = task_links(set(files), now)
    top = characteristic(files)
    vocab = project_vocab()
    t_read = time.time() - t0
    rnd = random.Random(1)

    C = [w[i:i + CHUNK] for w in files.values() for i in range(0, len(w), CHUNK) if len(w[i:i + CHUNK]) >= 3]
    mixed = []
    for f, names in per_file.items():
        for n in names:
            for _ in range(2):
                b = words(text[n])[:MAX_WORDS] + top[f]
                rnd.shuffle(b)
                mixed.append(b)
    D = C + mixed
    rnd.shuffle(D)
    models, ttrain = {}, {}
    for side, corpus in (("C", C), ("D", D)):
        t = time.time()
        models[side] = Word2Vec(corpus, vector_size=100, window=10, min_count=2, sg=0, negative=10,
                                epochs=10, workers=4, seed=1)
        ttrain[side] = time.time() - t

    docC = {f: " ".join(w) for f, w in files.items()}
    docD = {f: docC[f] + "\n" + "\n".join(text[n] for n in per_file.get(f, [])) for f in files}
    searches = {"bm25 C": bm25_index(docC), "bm25 D": bm25_index(docD)}
    t_emb = 0
    if not ARGS.no_emb:
        t = time.time()
        docE = {f: (f + "\n" + "\n".join(f"{title[n]}. {' '.join(text[n].split()[:40])}" for n in per_file[f]))[:2000]
                for f in per_file}
        searches["emb D"] = emb_index(docE)
        t_emb = time.time() - t
    gdir = os.path.join(ARGS.clone, ".gamayun", "sqlfluff")
    mp = os.path.join(ARGS.clone, ".svitovyd", "map.txt")
    tools = {"svitovyd": lambda q: [x["file"] for x in _svitovyd(q, mp, 50, [])],
             "gamayun": lambda q: [x["file"] for x in _gamayun(q, gdir, 50)]}

    variants = [(s, h) for s in ("C", "D") for h in ("masks", "whole")]
    hits, top5, detail = Counter(), Counter(), []
    for q, code in TASKS:
        gold, gfile = gold_words(code)
        old = [w for w in gold if re.fullmatch(r"l\d{3}", w)]
        want = [gfile] + [f"src/sqlfluff/rules/{o.upper()}.py" for o in old]
        line = [f"## {code}  {q}"]
        r0 = {t: rank(fn(q), want) for t, fn in tools.items()}
        for t, v in r0.items():
            top5[("query", t)] += bool(v and v <= 5)
        direct = {s: rank(fn(q), want) for s, fn in searches.items()}
        for s, v in direct.items():
            top5[(s, "direct")] += bool(v and v <= 5)
        line.append("   query alone: " + ", ".join(f"{t} {fmt(v)}" for t, v in r0.items())
                    + " | direct: " + ", ".join(f"{s} {fmt(v)}" for s, v in direct.items()))
        for s, h in variants:
            ex = expand(models[s], q, h, vocab, ARGS.topn)
            hit = next((i + 1 for i, w in enumerate(ex) if w in gold), None)
            hits[(s, h)] += bool(hit)
            r = {t: rank(fn(q + " " + " ".join(ex)), want) for t, fn in tools.items()}
            for t, v in r.items():
                top5[((s, h), t)] += bool(v and v <= 5)
            line.append(f"   {s} {h:5}: {', '.join(ex)}\n            gold word {fmt(hit)}; "
                        + ", ".join(f"{t} {fmt(v)}" for t, v in r.items()))
        detail.append("\n".join(line))
        print(detail[-1], flush=True)

    n = len(TASKS)
    files_with_tasks = sum(1 for f in files if per_file.get(f))
    out = [f"code: {len(files)} files, {len(C)} chunks; tasks over {MAX_FILES} files left out: {big}; "
           f"files with tasks (renames followed): {files_with_tasks}; mixed bags {len(mixed)}; read {t_read:.0f} s; "
           f"vocab C {len(models['C'].wv)}, D {len(models['D'].wv)}; training C {ttrain['C']:.0f} s, D {ttrain['D']:.0f} s"
           + (f"; embedding {len(per_file)} file documents {t_emb:.0f} s" if t_emb else ""), "",
           f"| variant | a gold word in the {ARGS.topn} | svitovyd top 5 | gamayun top 5 |", "|---|---|---|---|",
           f"| query alone | — | {top5[('query', 'svitovyd')]}/{n} | {top5[('query', 'gamayun')]}/{n} |"]
    for v in variants:
        out.append(f"| {v[0]} {v[1]} | {hits[v]}/{n} | {top5[(v, 'svitovyd')]}/{n} | {top5[(v, 'gamayun')]}/{n} |")
    out += ["", "| direct search over the file documents | the rule file in the top 5 |", "|---|---|"]
    for s in searches:
        out.append(f"| {s} | {top5[(s, 'direct')]}/{n} |")
    out += ["", "C = word2vec on the code; D = C + a task's words with the code words of a file it changed; "
            "masks = each query word guessed by the others; whole = one more word guessed by all", ""] + detail
    out.append(f"\ntotal {time.time() - t0:.0f} s")
    res = "\n".join(out)
    open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8").write(res + "\n")
    print("\n".join(out[:16 + len(searches)]))


if __name__ == "__main__":
    main()
