"""smart_search on the sqlfluff copy: are the 6 files a rule needs among the candidates, and
where does the decision model put them?

    python smart_search_eval.py [--model d1:3b] [--no-judge]

Run in a sqlfluff copy with its indexes and .1bcoder/glossary/sqlfluff-docs
(SQLFLUFF_WS, default the scratchpad copy of exp15.1).
"""
import argparse
import importlib.util
import json
import os
import sys
import time

sys.path.insert(0, r"C:\Projects\1bcoder")
_P = r"C:\Projects\1bcoder\_bcoder_data\flows\smart_search.py"
_spec = importlib.util.spec_from_file_location("smart_search_flow", _P)
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)

from search_queries import NEEDED, WS  # noqa: E402

TASK = "add a new lint rule that reports identifiers longer than 8 characters"

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="d1:3b")
ap.add_argument("--no-judge", action="store_true")
ap.add_argument("--kn", type=int, default=5)
ap.add_argument("--neighbours", action="store_true")
a = ap.parse_args()

t0 = time.time()
res = ss.smart_search(TASK, WS, k=10, kn=a.kn, neighbours_too=a.neighbours)
files = {r["path"]: r for r in res["files"]}
print(f"candidates and neighbours: {len(files)}  ({int(time.time() - t0)} s)")
for f, why in NEEDED.items():
    print(f"   {'in ' if f in files else 'OUT'}  {why:26} {f}  {files[f]['found_by'] if f in files else ''}")
if a.no_judge:
    sys.exit()

import jev  # noqa: E402
settings = dict(jev.load_settings(), model=a.model, host="http://localhost:11434", timeout=600)
t1 = time.time()
kept = ss.judge(res["files"], TASK, settings,
                progress=lambda i, n, r: print(f"  {i}/{n} {r.get('relevance')} {r.get('role')} {r['path']}", flush=True))
print(f"\njudged {len(files)} in {int(time.time() - t1)} s with {a.model}; kept {len(kept)}")
for i, r in enumerate(kept, 1):
    mark = "<-- needed" if r["path"] in NEEDED else ""
    print(f"  {i:3}. {r.get('relevance')} {str(r.get('role')):10} {r['path']} {mark}")
print("\nneeded files among the kept:")
paths = [r["path"] for r in kept]
for f, why in NEEDED.items():
    print(f"   {('#' + str(paths.index(f) + 1)) if f in paths else '—':>4}  {why:26} {f}")
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", ("nb_" if a.neighbours else "") +
                   f"smart_search_{a.model.replace(':', '_')}.json")
json.dump({"task": TASK, "model": a.model, "candidates": len(files), "kept": kept}, open(out, "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
