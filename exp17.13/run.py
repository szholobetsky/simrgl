"""exp17.13 — 1bcoder's /flow boyan with small local models: does a 1-3B model narrow a newcomer's task down
to its files by choosing among boyan's words?

The flow (C:\\Projects\\1bcoder\\_bcoder_data\\flows\\boyan.py) as it is: `boyan terms` -> the model picks 1-3 of
the words shown -> `boyan detail` -> narrower words, or (<= 12 files) the files and their own words -> DONE /
pick again / NONE; a dead end goes back one choice; <= 6 steps. A stand-in for 1bcoder's chat asks Ollama
(temperature 0, ctx 4096; qwen3 without thinking).

Models: gemma3:1b, qwen3:1.7b, qwen2.5-coder:3b-instruct (no plain qwen2.5:3b on this machine).
Tasks: 5 of exp16.5's newcomer paraphrases (Claude's), chosen for variety by a rule stated before the run —
<= 5 gold files, a code file among them, each from another part of the project:
  8659 DuckDB SET VARIABLE   8513 Databricks LIVE views   8658 SQLite upsert   8647 rule LT09   8617 reflow / LT05
Index: boyan's `past` index of exp16.5's cut (the past only; the D-masks model on).
Measured: gold files among the final files / among every set of files reached; confirmed (DONE); model calls;
seconds. Reference: magura's fused top 10 on the same query (exp17.9, bm25 neighbours).

Run:  python run.py      (Ollama on localhost; one model at a time)
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TEMP", "/tmp")
WT = os.path.join(TMP, "exp16_plan", "cut", "sqlfluff")
FLOW = r"C:\Projects\1bcoder\_bcoder_data\flows\boyan.py"
E165 = os.path.join(HERE, "..", "exp16.5", "tasks_paraphrased.jsonl")
E179 = os.path.join(HERE, "..", "exp17.9", "tasks.jsonl")
V = sys.argv[1] if len(sys.argv) > 1 else "v2"      # v1: the flow as first written; v2: after its fixes
MODELS = ["gemma3:1b", "qwen3:1.7b", "qwen2.5-coder:3b-instruct"]
TASKS = ["8659", "8513", "8658", "8647", "8617"]

spec = importlib.util.spec_from_file_location("_flow_boyan", FLOW)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


class Chat:
    def __init__(self, model):
        self.model, self.calls, self.messages, self._role = model, 0, [], ""

    def _sep(self, t):
        print(f"--- {t} ---")

    def _stream_chat(self, msgs):
        self.calls += 1
        body = {"model": self.model, "messages": msgs, "stream": False,
                "options": {"temperature": 0, "num_ctx": 4096}}
        if self.model.startswith("qwen3"):
            body["think"] = False
        req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        text = json.load(urllib.request.urlopen(req, timeout=900))["message"]["content"]
        print("llm:", text.strip()[:400])
        return text


def main():
    os.chdir(WT)
    prior = {r["task"]: r for r in map(json.loads, open(E165, encoding="utf-8"))}
    w179 = {r["task"]: r for r in map(json.loads, open(E179, encoding="utf-8")) if r["set"] == "Claude's paraphrases"}
    rows = []
    for model in MODELS:
        for t in TASKS:
            r = prior[t]
            gold = set(r["gold"])
            chat = Chat(model)
            buf = io.StringIO()
            t0 = time.time()
            with contextlib.redirect_stdout(buf):
                try:
                    res = F.boyan_flow(chat, r["query"], project="past")
                except Exception as e:                          # a failed run is a result too
                    res = {"path": [], "files": [], "words": [], "note": f"error: {e}", "confirmed": False, "seen": []}
                print(F._format(r["query"], res))
            sec = time.time() - t0
            reached = set(res["files"]) | {f for _, fs in res.get("seen", []) for f in fs}
            row = {"model": model, "task": t, "query": r["query"], "gold": sorted(gold),
                   "path": res["path"], "files": res["files"], "confirmed": res.get("confirmed", False),
                   "seen": res.get("seen", []), "note": res["note"], "calls": chat.calls, "seconds": round(sec, 1),
                   "gold_final": len(gold & set(res["files"])), "gold_reached": len(gold & reached),
                   "magura": len(gold & set(w179[t]["bm25"])), "log": buf.getvalue()}
            rows.append(row)
            print(f"{model:28s} {t}  final {row['gold_final']}/{len(gold)}  reached {row['gold_reached']}/{len(gold)}  "
                  f"magura {row['magura']}/{len(gold)}  {'DONE' if row['confirmed'] else '    '}  "
                  f"{row['calls']} calls {row['seconds']:.0f}s  path: {' -> '.join(' '.join(p) for p in row['path'])}", flush=True)
    with open(os.path.join(HERE, f"runs_{V}.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    out = [f"# exp17.13 {V} — /flow boyan with small models (5 newcomer paraphrases each)", "",
           "| model | gold in the final files | gold in any files reached | tasks with ≥ 1 gold reached | confirmed (DONE) | right when confirmed | model calls | seconds |",
           "|---|---|---|---|---|---|---|---|"]
    ng = sum(len(prior[t]["gold"]) for t in TASKS)
    for model in MODELS:
        rs = [x for x in rows if x["model"] == model]
        conf = [x for x in rs if x["confirmed"]]
        out.append(f"| {model} | {sum(x['gold_final'] for x in rs)} / {ng} | {sum(x['gold_reached'] for x in rs)} / {ng} | "
                   f"{sum(1 for x in rs if x['gold_reached'])} / 5 | {len(conf)} / 5 | {sum(1 for x in conf if x['gold_final'])} / {len(conf)} | "
                   f"{sum(x['calls'] for x in rs) / 5:.1f} | {sum(x['seconds'] for x in rs) / 5:.0f} |")
    out.append(f"| magura fused top 10 (exp17.9) | {sum(len(set(prior[t]['gold']) & set(w179[t]['bm25'])) for t in TASKS)} / {ng} | | "
               f"{sum(1 for t in TASKS if set(prior[t]['gold']) & set(w179[t]['bm25']))} / 5 | | | | |")
    out += ["", "## Paths", ""]
    for x in rows:
        out.append(f"- **{x['model']} · {x['task']}** — {' -> '.join(' '.join(p) for p in x['path']) or '(none)'}"
                   f" · final {x['gold_final']}/{len(x['gold'])}, reached {x['gold_reached']}/{len(x['gold'])}"
                   f"{' · DONE' if x['confirmed'] else ''}{' · ' + x['note'] if x['note'] else ''}")
    text = "\n".join(out)
    open(os.path.join(HERE, f"results_{V}.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
