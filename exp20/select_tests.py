"""exp20 step 1a — the test set: the 200 tasks with the latest first commit (time cut).

python select_tests.py sonar|flink
Writes exp20/<project>/tests.jsonl: {task, title, desc (cleaned, first DESC_CHARS), first, gold}
and exp20/<project>/cut.json: {cut (UTC iso), n_past_tasks}.
Gold = every non-dot path the task's commits touched (cut.py later marks the files that did not
exist at the cut).
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections import defaultdict

from common import PROJECTS, N_TEST, pdir, parse_date, desc_part, clean


def hidden(path: str) -> bool:
    return any(p.startswith(".") and p not in (".", "..") for p in path.replace("\\", "/").split("/"))


def main(project: str) -> None:
    db = sqlite3.connect(PROJECTS[project]["db"])
    first: dict[str, object] = {}
    files: dict[str, set] = defaultdict(set)
    for sha, date, path, task in db.execute("SELECT SHA, CMT_DATE, PATH, TASK_NAME FROM COMMITS"):
        if not task:
            continue
        d = parse_date(date)
        if task not in first or d < first[task]:
            first[task] = d
        if path and not hidden(path):
            files[task].add(path)
    meta = {n: (t, ds) for n, t, ds in db.execute("SELECT NAME, TITLE, DESCRIPTION FROM TASKS")}
    cand = [t for t in first if t in meta and (meta[t][0] or "").strip() and files[t]]
    cand.sort(key=lambda t: first[t], reverse=True)
    test = cand[:N_TEST]
    cut = min(first[t] for t in test)
    out = os.path.join(pdir(project), "tests.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for t in sorted(test, key=lambda t: first[t]):
            title, desc = meta[t]
            f.write(json.dumps({"task": t, "title": clean(title), "desc": desc_part(desc),
                                "first": first[t].isoformat(), "gold": sorted(files[t])},
                               ensure_ascii=False) + "\n")
    past = sum(1 for t in first if first[t] < cut)
    json.dump({"cut": cut.isoformat(), "n_past_tasks": past, "n_test": len(test)},
              open(os.path.join(pdir(project), "cut.json"), "w"), indent=1)
    print(project, "cut", cut.isoformat(), "past tasks", past, "test", len(test),
          "empty desc", sum(1 for t in test if not clean(meta[t][1])))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
