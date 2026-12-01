# exp15.1 — a real change in a real project: a new sqlfluff rule

**Question.** exp15 measured small models (2–3B) on calc.py — a toy. Here the task is a real change in
a real code base, and the model is bigger: can an agent find how sqlfluff writes and registers its
rules, write a new one the same way and check it? And which harness gets there — 1bcoder or pi?

**Task** (the same text for every harness):

> add a new lint rule to sqlfluff that reports identifiers (column, table and function names) longer
> than 8 characters. Find how the existing rules are written and registered, write the new rule the
> same way, and check it with python -m sqlfluff lint on a small SQL file.

**Project.** sqlfluff 4.4.0 (`C:\Projects\DAnotation\Ummon\STA-2\sqlfluff`, commit a776b314e) with its
`.simargl`, `.gamayun`, `.svitovyd` indexes. Every run works in a fresh local `git clone` of it
(in `%TEMP%\exp15_sqlfluff\<run>`), the indexes copied; the original is never touched. `PYTHONPATH`
points at the clone's `src`, so `python -m sqlfluff` — the agent's own checks and the bench's — runs
the clone, not the editable install of the original.

**Check** (`bench/bench_sqlfluff.py`, by running the clone): the rules `sqlfluff rules` lists now and
did not before; for each new one `sqlfluff lint --rules <code>` on
`SELECT customer_identifier, amount FROM transactions_history` (must report) and
`SELECT cust_id, amount FROM tx` (must not); the diff of `src`, `test`, `docsv`, `pyproject.toml`.

## Setup

- **Model:** gpt-oss:20b (MoE, 20.9B, MXFP4) on panteon.local — Ollama 0.35.0, CPU only (`size_vram`
  0): one turn takes about a minute. Context 32768 for both harnesses: 1bcoder `/ctx 32768`; pi
  through an Ollama alias `gpt-oss:20b-32k` (`num_ctx 32768`), because Ollama's `/v1` gives 4096
  otherwise (a 7 000-word test prompt was cut to 2 050 tokens).
- **1bcoder:** agent `coder2` (`bench/agents/coder2.txt`) — search_code, grep, read, replace_def,
  add_def, save_code, mkdir, run; `watch = true`; the `action-required` gate; 30 turns.
  `--presearch`: the script runs `/search_code` before the agent.
- **pi:** `pi -p -ne -nc --provider panteon --model gpt-oss:20b-32k`, one call with the task.
- One run per variant — a first look, not a measurement with spread.

## Folders

| | |
|---|---|
| `bench/bench_sqlfluff.py` | the bench (1bcoder, pi, aider; `--presearch`; `--recheck TAG`) |
| `bench/search_queries.py` | which query gives `/search_code` (and Magura) the files a rule needs |
| `bench/agents/coder2.txt`, `bench/action-required-dev.py` | the 1bcoder agent and gate of the runs |
| `runs/<run>/` | `log.txt`, `diff.patch`, `check.json`; pi's session in `pi-sessions/` |
| `results/sqlfluff.jsonl` | one line per valid run |
| `results/search_queries.txt` | the query comparison (§3 of SUMMARY) |
| `invalid/<reason>/` | the runs on Groq that a provider fault stopped (each folder named by it) |

Results and conclusions: `SUMMARY.md`.

## Reproduce

```
python bench/bench_sqlfluff.py gpt-oss:20b --host http://panteon.local:11434 --agent coder2 --wall 10800
python bench/bench_sqlfluff.py gpt-oss:20b --host http://panteon.local:11434 --agent coder2 --presearch
python bench/bench_sqlfluff.py gpt-oss:20b-32k --host panteon --agent pi --wall 7200
python bench/search_queries.py
```
