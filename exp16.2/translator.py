"""exp16.2 — a translator from the task's language to the project's: a plain-language task in,
the project's identifiers out (the rule it is about, its name, its config keys).

The "training set" is the project's own pairs, no history: what the authors of the code wrote
next to the names —
  rules:   the first paragraph of a rule class's docstring -> Rule_XXnn, XXnn, its name, its
           config_keywords
  options: the "definition" of a config option in a rule group's __init__.py -> the option key
           (and through config_keywords, the rules that read it)
A query is answered with the pairs nearest to it — the "parrot of the project": it can only
answer with what is in its set.

Three translators, ranked by the gold rule's place among the rules they answer with:
  bm25   FTS5 BM25 (porter) over the descriptions
  emb    a small general embedding model (granite-embedding:30m on Ollama) over the same
         descriptions: it knows the general language (row ~ line), answers only with the project's
  rrf    both fused (reciprocal rank fusion, k = 60)

Run in the sqlfluff clone:  python translator.py [--host http://localhost:11434]
Writes pairs.json and results.txt beside this script.
"""
import ast
import glob
import json
import math
import os
import re
import sqlite3
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HOST = sys.argv[sys.argv.index("--host") + 1] if "--host" in sys.argv else "http://localhost:11434"
MODEL = "granite-embedding:30m"

TASKS = [  # (task in plain words, the gold rule) — the 12 of exp16.1/bridge, then AL06 without "alias"
    ("make sure built-in sql calls like sum and count are written in the same letter case", "CP03"),
    ("complain when a sql statement goes past 100 characters on one row", "LT05"),
    ("pick one way to write the inequality operator and stick to it", "CV01"),
    ("a column named select or order should be flagged", "RF04"),
    ("warn about tables listed with commas in the from clause and no condition between them", "AM08"),
    ("files should end with exactly one empty line at the bottom", "LT12"),
    ("a with block that nothing reads from should be reported", "ST03"),
    ("short names given to tables in from must be at least 3 letters", "AL06"),
    ("forbid dollar and hash signs in column names", "RF05"),
    ("nested selects inside from should be moved out", "ST05"),
    ("too many blank rows in a row between statements", "LT15"),
    ("the last select of a model should not use star", "CV13"),
    ("table column name length", "AL06"),
    ("change identifier length", "AL06"),
]
STOP = set("""a an the to be should when are is too we want i it them so that of in or on and must
make sure like with no between one way stick out at least all any change""".split())


# ── the pairs ────────────────────────────────────────────────────────────────

def build_pairs():
    pairs, key_rules = [], {}
    for f in sorted(glob.glob("src/sqlfluff/rules/*/[A-Z][A-Z][0-9][0-9].py")):
        code = os.path.basename(f)[:-3]
        tree = ast.parse(open(f, encoding="utf-8").read())
        for c in [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name.startswith("Rule_")]:
            doc = (ast.get_docstring(c) or "").split("\n\n")[0].strip()
            ids, keys = [c.name, code], []
            for st in c.body:
                if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name):
                    t = st.targets[0].id
                    if t == "name" and isinstance(st.value, ast.Constant):
                        ids.append(st.value.value)
                    if t == "config_keywords" and isinstance(st.value, ast.List):
                        keys = [e.value for e in st.value.elts if isinstance(e, ast.Constant)]
            for k in keys:
                key_rules.setdefault(k, []).append(code)
            pairs.append({"text": doc, "ids": ids + keys, "rules": [code], "kind": "rule"})
    for f in sorted(glob.glob("src/sqlfluff/rules/*/__init__.py")):
        src = open(f, encoding="utf-8").read()
        for m in re.finditer(r'"(\w+)":\s*\{(.*?)\n\s{8}\}', src, re.S):
            d = re.search(r'"definition":\s*\(?\s*((?:"[^"]*"\s*)+)', m.group(2))
            if d:
                text = " ".join(re.findall(r'"([^"]*)"', d.group(1)))
                pairs.append({"text": text, "ids": [m.group(1)], "rules": key_rules.get(m.group(1), []),
                              "kind": "option"})
    return pairs


# ── the translators ──────────────────────────────────────────────────────────

def bm25(pairs):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(d, tokenize='porter unicode61')")
    db.executemany("INSERT INTO t(rowid, d) VALUES (?, ?)", [(i + 1, p["text"]) for i, p in enumerate(pairs)])

    def rank(q):
        terms = [w for w in re.findall(r"[a-z0-9]+", q.lower()) if w not in STOP]
        if not terms:
            return []
        rows = db.execute("SELECT rowid FROM t WHERE t MATCH ? ORDER BY rank",
                          (" OR ".join(f'"{w}"' for w in terms),)).fetchall()
        return [r[0] - 1 for r in rows]
    return rank


def embed(texts):
    body = json.dumps({"model": MODEL, "input": texts}).encode()
    req = urllib.request.Request(HOST + "/api/embed", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["embeddings"]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1)


def emb(pairs):
    vecs = []
    for i in range(0, len(pairs), 16):
        vecs += embed([p["text"] for p in pairs[i:i + 16]])

    def rank(q):
        qv = embed([q])[0]
        return sorted(range(len(pairs)), key=lambda i: -cosine(qv, vecs[i]))
    return rank


def rrf(*rankers, k=60):
    def rank(q):
        score = {}
        for r in rankers:
            for pos, i in enumerate(r(q)):
                score[i] = score.get(i, 0) + 1 / (k + pos + 1)
        return sorted(score, key=lambda i: -score[i])
    return rank


def rule_rank(order, pairs, gold):
    """The gold rule's place among the distinct rules the answer names, in answer order."""
    seen = []
    for i in order:
        for r in pairs[i]["rules"]:
            if r not in seen:
                seen.append(r)
    return seen.index(gold) + 1 if gold in seen else None


def main():
    pairs = build_pairs()
    with open(os.path.join(HERE, "pairs.json"), "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=1)
    t0 = time.time()
    rb = bm25(pairs)
    re_ = emb(pairs)
    t_index = time.time() - t0
    rankers = {"bm25": rb, "emb": re_, "rrf": rrf(rb, re_)}
    out = [f"pairs: {len(pairs)} ({sum(p['kind'] == 'rule' for p in pairs)} rules, "
           f"{sum(p['kind'] == 'option' for p in pairs)} options); embedding {len(pairs)} descriptions: {t_index:.1f} s",
           "", f"{'gold':6} {'bm25':>5} {'emb':>5} {'rrf':>5}   answer of rrf (top 3)   | task"]
    top5 = {k: 0 for k in rankers}
    t1 = time.time()
    for q, gold in TASKS:
        ranks, answer = {}, None
        for name, r in rankers.items():
            order = r(q)
            ranks[name] = rule_rank(order, pairs, gold)
            top5[name] += bool(ranks[name] and ranks[name] <= 5)
            if name == "rrf":
                answer = ", ".join(pairs[i]["ids"][1] if pairs[i]["kind"] == "rule" else pairs[i]["ids"][0]
                                   for i in order[:3])
        f = lambda v: f"#{v}" if v else "-"
        out.append(f"{gold:6} {f(ranks['bm25']):>5} {f(ranks['emb']):>5} {f(ranks['rrf']):>5}   {answer:24.24} | {q}")
    out += ["", f"gold rule in the top 5, of {len(TASKS)}: {top5}",
            f"query time, all {len(TASKS)} tasks x 3 translators: {time.time() - t1:.1f} s"]
    text = "\n".join(out)
    print(text)
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
