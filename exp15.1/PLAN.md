# exp15.1 — PLAN (retrospective: written 2026-11-04, after the runs)

## Why

exp15 measured small models on calc.py — a toy. The question moves to a real change in a real code base:
can an agent find how sqlfluff writes and registers its rules, write a new rule the same way and check it —
and which harness gets there, 1bcoder or pi? A bigger model (gpt-oss:20b) is used, so a failure is not
simply "the model is too small".

## Setup

- task (the same text for every harness): a sqlfluff rule reporting identifiers longer than 8 characters,
  written and registered as the existing rules are, checked with `python -m sqlfluff lint` on a small file;
- sqlfluff 4.4.0 (commit a776b314e) with its `.simargl`, `.gamayun`, `.svitovyd` indexes; every run in a fresh
  `git clone`, `PYTHONPATH` at the clone's `src`;
- gpt-oss:20b on CPU (panteon.local), context 32768 in both harnesses;
- 1bcoder agent `coder2` (search_code, grep, read, replace_def, add_def, save_code, mkdir, run; `watch = true`;
  the `action-required` gate; 30 turns), with and without `--presearch` (`/search_code` before the agent);
  pi with one call;
- one run per variant — a first look.

## Measures

- the rules `sqlfluff rules` lists after the run and not before;
- for each new rule: it reports `SELECT customer_identifier, amount FROM transactions_history` and does not
  report `SELECT cust_id, amount FROM tx`;
- the diff of `src`, `test`, `docsv`, `pyproject.toml`; the agent's own commands (what it searched, read);
- which search query gives `/search_code` and Magura the files a rule needs (`bench/search_queries.py`).

## Expectations (as they were)

- a 20B model finds the rule pattern (a `rules/<group>/XXnn.py` file, the group's `__init__.py`) by searching
  and reading; the harness decides how fast;
- `/search_code` (the pantheon's triangulation) gives the right files early.

## Threats

- one run per variant; CPU only (one turn ~1 min) limits the number of turns; provider faults on Groq runs
  (`invalid/`).
