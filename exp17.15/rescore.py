"""exp17.15, rescored (the author: the name need not be the developer's, it should say what the task is about).
A proposed name counts when it shares a word with the real name (compound <-> function_compound_body).
Candidates as in gap.py, and a short variant: names of 1-2 words only (capital runs first)."""
import json, os, posixpath, sqlite3, sys
from collections import defaultdict
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, r"C:\Projects\boyan"]
import gap
from boyan.text import STOP
db = sqlite3.connect(gap.DB)
out = ["# exp17.15 rescored — a name that says what the task is about", "",
       "A proposed name counts when it shares a word (≥ 3 letters, not a stop word) with the created file's name.", "",
       "| queries | candidates | word shared @1 | @3 | @5 | tasks with a shared word @3 |", "|---|---|---|---|---|---|"]
for label, fname in gap.QSETS:
    for kind in ("all", "short"):
        n = h1 = h3 = h5 = 0
        tasks = defaultdict(bool)
        for r in map(json.loads, open(os.path.join(gap.E165, fname), encoding="utf-8")):
            new = [f for f in r["gold"] if not os.path.isfile(os.path.join(gap.WT, f))]
            if not new:
                continue
            if r.get("query"):
                q = r["query"]
            else:
                t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                q = f"{t}\n{d or ''}"
            names = gap.names_from(q)
            if kind == "short":
                names = [x for x in names if x.count("_") <= 1]
            for f in new:
                n += 1
                real = {w for w in gap.stem(f).replace("-", "_").split("_") if len(w) >= 3 and w not in STOP}
                hit = lambda k: any(set(x.split("_")) & real for x in names[:k])
                h1 += hit(1); h3 += hit(3); h5 += hit(5)
                tasks[r["task"]] |= hit(3)
        pc = lambda x: f"{x / n:.0%}"
        out.append(f"| {label} | {kind} | {pc(h1)} | {pc(h3)} | {pc(h5)} | {sum(tasks.values())} / {len(tasks)} |")
text = "\n".join(out)
open(os.path.join(HERE, "results_rescored.md"), "w", encoding="utf-8").write(text + "\n")
print(text)
