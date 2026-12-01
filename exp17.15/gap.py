"""exp17.15 — GAP: the right place, no file. Can the name and the place of a file a task will create be proposed?

exp16.5's 100 future tasks: 149 of their 687 gold files (22 %) did not exist at the cut; 41 tasks create at least
one, and every one of them also changes an existing file (8674 CHECKPOINT: dialect_duckdb.py changed,
test/fixtures/dialects/duckdb/checkpoint.sql + .yml created). No search can find those files. A GAP line would
propose them: the place is known, the name comes from the task, and no file of that name is there.

  place  exp13.2's rules "a changed file -> (folder, extension) of the files created with it", learned from the
         past (git log --name-status of exp16.5's cut + the cut's task db), applied to magura's top 10 files
         for the query (exp17.9, bm25 neighbours; weight 1 / rank) — no gold file is used
  name   from the query: runs of CAPITAL words first (SQL commands: CHECKPOINT, EXECUTE IMMEDIATE ->
         execute_immediate), longest first; then every run of 1-3 content words, in the query's order;
         a name a file of the folder already has is not a gap and is skipped
Scored on the created gold files (the tasks that create files), per kind of query:
  folder hit@1 / @3, name hit@1 / @5 / anywhere, path hit = folder in the top 3 and name in the top 5
  (15 proposals per task), and the extension.

Run:  python gap.py      (a few seconds; no model)
"""
from __future__ import annotations

import json
import os
import posixpath
import re
import sqlite3
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp13.2"), os.path.join(HERE, "..", "exp13"), r"C:\Projects\boyan"]
import spawn                                          # noqa: E402  exp13.2's rules
from boyan.text import STOP                           # noqa: E402

TMP = os.environ.get("TEMP", "/tmp")
WT = os.path.join(TMP, "exp16_plan", "cut", "sqlfluff")
DB = os.path.join(TMP, "exp16_plan", "units.db")
E165 = os.path.join(HERE, "..", "exp16.5")
E179 = os.path.join(HERE, "..", "exp17.9", "tasks.jsonl")
QSETS = [("tasks as written", "tasks.jsonl"), ("Claude's paraphrases", "tasks_paraphrased.jsonl"),
         ("qwen's paraphrases", "tasks_qwen.jsonl")]
FOLDERS, NAMES = 3, 5


def stem(path):
    return posixpath.splitext(posixpath.basename(path))[0].lower()


def names_from(query):
    """Candidate names, best first: capital runs (longest first), then 1-3 content-word runs in order."""
    toks = re.findall(r"[A-Za-z][A-Za-z0-9_]*", query)
    caps, run = [], []
    for t in toks + ["."]:
        if len(t) >= 2 and t.isupper():
            run.append(t.lower())
        else:
            if run:
                caps += ["_".join(run[i:j]) for i in range(len(run)) for j in range(len(run), i, -1)]
            run = []
    caps = sorted(dict.fromkeys(caps), key=lambda n: -n.count("_"))
    words = [t.lower() for t in toks if len(t) >= 3 and t.lower() not in STOP]
    grams = ["_".join(words[i:i + n]) for i in range(len(words)) for n in (1, 2, 3) if i + n <= len(words)]
    return list(dict.fromkeys(caps + grams))


def main():
    commits = spawn.history(WT)
    by_task = spawn.tasks_of(DB, commits)
    rules, _, _, _ = spawn.learn(by_task, "dir")
    on_disk = defaultdict(set)                        # folder -> stems already there
    for d, _, fs in os.walk(WT):
        if ".git" in d:
            continue
        rel = os.path.relpath(d, WT).replace("\\", "/")
        on_disk["" if rel == "." else rel] |= {stem(f) for f in fs}
    w179 = {(r["set"], r["task"]): r for r in map(json.loads, open(E179, encoding="utf-8"))}
    db = sqlite3.connect(DB)
    rows, out = [], ["# exp17.15 — GAP: proposing the files a task will create", "",
                     f"Rules learned from {len(by_task)} past tasks (exp13.2's, folder level).", ""]
    table = ["| queries | created files (tasks) | folder hit@1 | folder hit@3 | name hit@1 | name hit@5 | name anywhere (candidates) | path hit (3 folders × 5 names) | extension right |",
             "|---|---|---|---|---|---|---|---|---|"]
    for label, fname in QSETS:
        n = f1 = f3 = n1 = n5 = nany = p = ext_ok = 0
        cands, ntasks = [], 0
        for r in map(json.loads, open(os.path.join(E165, fname), encoding="utf-8")):
            new = [f for f in r["gold"] if not os.path.isfile(os.path.join(WT, f))]
            if not new:
                continue
            ntasks += 1
            if r.get("query"):
                q = r["query"]
            else:
                t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (r["task"],)).fetchone()
                q = f"{t}\n{d or ''}"
            anchors = [(f, 1 / i) for i, f in enumerate(w179[(label, r["task"])]["bm25"], 1)]
            slots = spawn.predict(anchors, rules)
            folders = list(dict.fromkeys(s[0] for s in slots))
            exts = defaultdict(list)
            for fo, e in slots:
                exts[fo].append(e)
            names = names_from(q)
            cands.append(len(names))
            props = []
            for fo in folders[:FOLDERS]:
                gap = [x for x in names if x not in on_disk.get(fo, set())][:NAMES]
                props += [(fo, x) for x in gap]
            for f in new:
                n += 1
                fo, st, e = posixpath.dirname(f), stem(f), posixpath.splitext(f)[1]
                f1 += folders[:1] == [fo]
                f3 += fo in folders[:FOLDERS]
                nm = [x for x in names if x not in on_disk.get(fo, set())]
                n1 += nm[:1] == [st]
                n5 += st in nm[:NAMES]
                nany += st in names
                p += (fo, st) in props
                ext_ok += e in exts.get(fo, [])[:2]
                rows.append({"set": label, "task": r["task"], "file": f, "folders": folders[:FOLDERS],
                             "names": names[:8], "folder_hit": fo in folders[:FOLDERS], "name_rank":
                             (nm.index(st) + 1) if st in nm else None})
        pc = lambda x: f"{x} ({x / max(n, 1):.0%})"
        table.append(f"| {label} | {n} ({ntasks}) | {pc(f1)} | {pc(f3)} | {pc(n1)} | {pc(n5)} | {pc(nany)} "
                     f"({sum(cands) / max(len(cands), 1):.0f}) | {pc(p)} | {pc(ext_ok)} |")
    out += table + ["", "## Examples (the developers' text)", ""]
    for x in [x for x in rows if x["set"] == QSETS[0][0]][:25]:
        out.append(f"- {x['task']} `{x['file']}` — folder {'✓' if x['folder_hit'] else '✗'} ({', '.join(x['folders'][:2])}); "
                   f"name rank {x['name_rank'] or '—'} (first: {', '.join(x['names'][:5])})")
    with open(os.path.join(HERE, "gaps.jsonl"), "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    text = "\n".join(out)
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
