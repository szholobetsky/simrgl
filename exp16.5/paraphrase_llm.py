"""exp16.5, variant 3 — a small local model paraphrases each of the 100 tasks into a newcomer's
words (variant 1 was written by Claude: paraphrased.jsonl).

The same input Claude saw: the task's TITLE + the first 450 characters of DESCRIPTION_CLEAN.
One task per call, the instructions first and identical in every call (Ollama keeps the computed
prefix, so only the task at the end is read anew), num_predict 1000 as a ceiling only.
Resumable: tasks already in the output are skipped.

Run:  python paraphrase_llm.py [--model qwen2.5-coder:3b] [--host http://localhost:11434] [--limit N]
Writes paraphrased_<model>.jsonl ({task, text, seconds, eval_tokens}) beside this script.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-coder:3b")
ap.add_argument("--host", default="http://localhost:11434")
ap.add_argument("--limit", type=int, default=0, help="only the first N tasks (a timing check)")
A = ap.parse_args()
DB = os.path.join(os.environ.get("TEMP", "/tmp"), "exp16_plan", "units.db")
OUT = os.path.join(HERE, "paraphrased_" + re.sub(r"[^A-Za-z0-9.]+", "_", A.model) + ".jsonl")

PREFIX = """You rewrite software issue reports the way a new user of a SQL checking tool would describe the problem in their own words.

Rules:
- Write 1 or 2 plain sentences about what the user sees or wants.
- Do not use any code names: no function, class, variable, setting or file names, nothing with an underscore or CamelCase, no rule codes like AL06 or LT05, no version numbers.
- Do not use the tool's own technical words (grammar, segment, dialect, fixture, parser, linter, rule, templater); say it in ordinary words ("the checker cannot read my query", "the automatic fix breaks the file").
- You may keep the names of databases and products the user knows (MySQL, Snowflake, DuckDB, Databricks) and SQL words the user types (SELECT, COPY, KILL).
- Answer with the rewritten text only, no introduction, no quotes.

The issue report:
"""


def tasks():
    names = [json.loads(l)["task"] for l in open(os.path.join(HERE, "tasks.jsonl"), encoding="utf-8")]
    db = sqlite3.connect(DB)
    for n in names:
        t, d = db.execute('SELECT TITLE, DESCRIPTION_CLEAN FROM "TASK" WHERE NAME = ?', (n,)).fetchone()
        yield n, f"Title: {t}\nDescription: {' '.join((d or '').split())[:450]}"


def generate(text):
    body = json.dumps({"model": A.model, "prompt": PREFIX + text + "\n\nRewritten:", "stream": False,
                       "keep_alive": "30m",
                       "options": {"num_predict": 1000, "temperature": 0.2, "seed": 1, "num_ctx": 4096}}).encode()
    req = urllib.request.Request(A.host + "/api/generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def main():
    done = set()
    if os.path.isfile(OUT):
        done = {json.loads(l)["task"] for l in open(OUT, encoding="utf-8")}
    n = 0
    with open(OUT, "a", encoding="utf-8") as f:
        for name, text in tasks():
            if name in done:
                continue
            if A.limit and n >= A.limit:
                break
            t = time.time()
            r = generate(text)
            out = " ".join((r.get("response") or "").split()).strip().strip('"')
            row = {"task": name, "text": out, "seconds": round(time.time() - t, 1),
                   "eval_tokens": r.get("eval_count"), "prompt_tokens": r.get("prompt_eval_count")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            print(f"{name} {row['seconds']} s, prompt {row['prompt_tokens']} tok (read anew), "
                  f"{row['eval_tokens']} out: {out[:110]}", flush=True)


if __name__ == "__main__":
    main()
