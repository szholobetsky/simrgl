"""exp20 — the FUSE section of results2.md from per_query2.jsonl (no rerun)."""
import json, os, sys
from common import pdir, read_jsonl
from evaluate2 import fuse_report
p = sys.argv[1]
per, tasks, bases, W = {}, [], [], set()
for r in read_jsonl(os.path.join(pdir(p), "per_query2.jsonl")):
    if r["retriever"] != "FUSE":
        continue
    k = ("FUSE", r["base"], r["cond"], r["w"])
    per[(k, r["task"])] = (r["file"], r["module"])
    if r["task"] not in tasks: tasks.append(r["task"])
    if r["base"] not in bases: bases.append(r["base"])
    if r["w"]: W.add(r["w"])
L = fuse_report(tasks, bases, per, sorted(W))
path = os.path.join(pdir(p), "results2.md")
txt = open(path, encoding="utf-8").read()
if "## FUSE: RRF" not in txt:
    open(path, "a", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
