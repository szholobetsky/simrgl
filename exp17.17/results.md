# exp17.17 — results (2026-11-05/06, as they stand)

No agent: a 1bcoder script does the search, the model only reads magura's top 5 and answers one question
("in which file is the logic, how does it work, what would change"). The 6 newcomer paraphrases of
exp17.14 / 17.16, exp17.16's worktree (the past's indexes). Models on the GPU host (192.168.0.229, Ollama,
`-16k` copies), thinking off (`/param think false`) for the models that have it.

- `fixed` — `magura triangulate "<task>" --top-n 5` (boyan's D-masks words added by magura itself) ->
  `/smartread $ 400` -> the question. The context is built once per task (`/ctx save`) and every model
  answers on the very same context (`/ctx load`).
- `walk` — `/flow boyan <task>` with the same model first; magura then gets the task + the words the walk
  chose (`{{boyan_words}}`).

## The file named first is a gold file (of 6 tasks)

The ceiling is **5 / 6**: in 8647 (LT09) no gold file is in magura's top 5.

| model | `fixed` | `walk` | seconds `fixed` / `walk` (mean) |
|---|---|---|---|
| lfm2.5:8b | **5** | **5** | 39 / 146 |
| lfm3:1.7b | **5** | **5** | 17 / 110 |
| gemma3:1b | 4 | **5** | 10 / 42 |
| qwen3:1.7b | 4 | 2 | 12 / 45 |
| qwen2.5-coder:1.5b-instruct | 2 | **5** | 11 / 40 |

Per task, `fixed` (the same top 5 for everyone):

| task | magura's top 5 (gold in bold) | lfm2.5:8b | lfm3:1.7b | gemma3:1b | qwen3:1.7b | qwen2.5-coder:1.5b |
|---|---|---|---|---|---|---|
| 8659 DuckDB SET | **duckdb**, sparksql, bigquery, ansi, ST05 | #1 | #1 | #1 | #1 | #1 |
| 8513 Databricks LIVE | sparksql, **databricks**, materialized view fixtures | **#2** | **#2** | #1 (sparksql) ✗ | **#2** | "databricks_dialect.py" ✗ (no such path) |
| 8658 SQLite upsert | **sqlite**, exasol, ansi, bigquery, LT02 | #1 | #1 | #1 | #1 | #1 |
| 8647 LT09 | LT05.yml, reindent, LT02, sequence, default_config (no gold) | ✗ | ✗ | ✗ | ✗ | ✗ |
| 8617 reflow / LT05 | **reindent**, **LT05.yml**, … | #1 | #1 | #1 | #1 | "reflow.py" ✗ |
| 8674 CHECKPOINT | **duckdb**, ansi, commands_test, commands, bigquery | #1 | #1 | #1 | commands.py ✗ | none named ✗ |

## What it shows

- **The idea works**: with the search done by a script, a 1.7B model names the right file at the ceiling
  (lfm3:1.7b 5 / 6 in 17 s a task) — not only the first of the list: on 8513 three of five chose
  `dialect_databricks.py` (#2) over `dialect_sparksql.py` (#1).
- **The limit is magura's top 5**, not the model: 8647 is lost by every model.
- **The walk** costs 3-5x the time; the first file is mostly the same. It helped qwen2.5-coder (2 -> 5: in
  `fixed` it wrote short or invented names — `databricks_dialect.py`, `reflow.py` —, the walk's context holds
  the full paths) and gemma3:1b (4 -> 5); it hurt qwen3:1.7b (4 -> 2: its walk went into tests and fixtures,
  ST05.yml, CV13.yml, dbt tests, and the answer followed the walk, not magura's list — on 8659 duckdb was #1
  in magura's list and it named ST05.yml). The walk's words hardly change magura's top 5.
- Scoring is strict: a path the answer names must be a gold path (or end like one).

## Not done yet

- The explanations ("how does it work, what would change") are not scored — the rubric of exp17.16 (0-3);
  the answers are in each run's `log.txt` (whole) and `check.json` (the last 4000 characters).
- `gold_in_top5` in `runs_*.jsonl` is wrong for `walk` (the paths of the walk's own output were counted);
  the first named file is not affected. Recounted from the log section after `magura triangulate`: the walk's
  top 5 holds about as much gold as `fixed`'s.
- qwen3:1.7b and LiquidAI lfm2.5-1.2b were planned on this machine's CPU — dropped (the author: models on the
  GPU host only); qwen3:1.7b was then run on the GPU host, lfm2.5-1.2b replaced by qwen2.5-coder:1.5b-instruct.
  VibeThinker is on neither host.

Files: `run.py`, `runs_<model>.jsonl`, `runs/<model>/<arm>__<task>/` (script, log, check.json),
`runs/_contexts/<task>/` (the shared context's build log); the contexts in the worktree's `.1bcoder/ctx/`.
