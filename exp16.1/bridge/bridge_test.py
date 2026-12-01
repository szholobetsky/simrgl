"""Plain-language task -> the rule file it is about, without naming the rule.
Rank of the gold file in: BM25 over the code's own text (prose included), magura, gamayun compass."""
import glob
import json
import re
import sqlite3
import subprocess
import sys

TASKS = [  # (task in plain words, avoiding the rule's name and description words, gold file)
    ("make sure built-in sql calls like sum and count are written in the same letter case", "capitalisation/CP03.py"),
    ("complain when a sql statement goes past 100 characters on one row", "layout/LT05.py"),
    ("pick one way to write the inequality operator and stick to it", "convention/CV01.py"),
    ("a column named select or order should be flagged", "references/RF04.py"),
    ("warn about tables listed with commas in the from clause and no condition between them", "ambiguous/AM08.py"),
    ("files should end with exactly one empty line at the bottom", "layout/LT12.py"),
    ("a with block that nothing reads from should be reported", "structure/ST03.py"),
    ("short names given to tables in from must be at least 3 letters", "aliasing/AL06.py"),
    ("forbid dollar and hash signs in column names", "references/RF05.py"),
    ("nested selects inside from should be moved out", "structure/ST05.py"),
    ("too many blank rows in a row between statements", "layout/LT15.py"),
    ("the last select of a model should not use star", "convention/CV13.py"),
]
STOP = set("""a an the to be should when are is too we want i it them so that of in or on and
must make sure like with no between one way stick out at least all any""".split())


def bm25_ranker():
    files = glob.glob("src/sqlfluff/**/*.py", recursive=True) + glob.glob("docsv/**/*.md", recursive=True)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(path UNINDEXED, content, tokenize='porter unicode61')")
    db.executemany("INSERT INTO t VALUES (?,?)",
                   [(f.replace("\\", "/"), open(f, encoding="utf-8", errors="replace").read()) for f in files])

    def rank(q):
        terms = [w for w in re.findall(r"[a-z0-9]+", q.lower()) if w not in STOP]
        return [r[0] for r in db.execute("SELECT path FROM t WHERE t MATCH ? ORDER BY rank LIMIT 30",
                                         (" OR ".join(f'"{t}"' for t in terms),))]
    return rank


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def pos(paths, gold):
    return next((i + 1 for i, p in enumerate(paths) if p.replace("\\", "/").endswith(gold)), None)


bm25 = bm25_ranker()
print(f"{'gold':22} {'bm25':>5} {'magura':>7} {'compass':>8}   task")
hits = {"bm25": 0, "magura": 0, "compass": 0}
for q, gold in TASKS:
    b = pos(bm25(q), gold)
    m = pos([l.strip() for l in run(["magura", "triangulate", q, "--top-n", "10", "--singles", "3",
                                     "--format", "paths"]).splitlines() if l.strip()], gold)
    c_out = run(["gamayun", "compass", "--project", "sqlfluff", "--repo", ".", "--k", "10", q])
    c = pos(re.findall(r"^\s+\d+\.\s+(\S+)", c_out, re.M), gold)
    for k, v in (("bm25", b), ("magura", m), ("compass", c)):
        hits[k] += bool(v and v <= 5)
    f = lambda v: f"#{v}" if v else "-"
    print(f"{gold:22} {f(b):>5} {f(m):>7} {f(c):>8}   {q}")
print(f"\nin the top 5 of {len(TASKS)}: {hits}")
