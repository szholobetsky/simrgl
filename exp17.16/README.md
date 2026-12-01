# exp17.16 — granite4.1:3b with good tools: 1bcoder (task_research) vs pi-dev

**Question.** Can a 3B model with the project's own tools (boyan, magura) get to the point of a task — the
files, the place in them, the idea of the change? Where does it get closer: 1bcoder with a script that fixes
the order (exp17.14's B→M), or pi-dev, a free agent with native tool calls?

## Setup

- **Model:** granite4.1:3b, Ollama on localhost (CPU), context 16 384 for both agents (Ollama's
  `OLLAMA_CONTEXT_LENGTH` here; 1bcoder gets `/ctx 16384`), one run at a time.
- **Code:** a worktree of exp16.5's cut (the commit before the 100 tasks), `%TEMP%/exp17_16/sqlfluff`, with
  every index of the past: `.simargl`, `.svitovyd`, `.gamayun/past`, `.boyan/past` (+ `gaps.json`).
- **Tasks (6):** exp16.5's newcomer paraphrases — exp17.14's five (8659 DuckDB SET VARIABLE, 8513 Databricks
  LIVE views, 8658 SQLite upsert, 8647 rule LT09, 8617 reflow / LT05) + **8674 DuckDB CHECKPOINT** (creates
  `checkpoint.sql` + `.yml`: the GAP case).
- **Arms:**

| arm | agent | tools | order |
|---|---|---|---|
| `1b` | 1bcoder `--scriptapply`: `/flow boyan <task>`, then `/ask` (read-only agent) | `/search_code` (= magura), `/read`, `/grep`, `/ls`, `/tree`, `/find_file` | fixed by the script: the walk first, then the agent calls magura itself with the words it picks from boyan's result |
| `pi` | `pi -p` (native tool calls, minimal prompt) | `read`, `bash` (no `edit` / `write`); `boyan terms`, `boyan detail --query`, `magura triangulate` described in the system prompt (`pi_tools.md`) | the model's |
| `pi+order` | the same | the same | + one paragraph: boyan first, then magura with its words (`pi_order.md`) |

The question is the same in substance (the `/ask` line of `task_research`; pi's names the tools instead of
"boyan's result above"). Nothing may be edited; whatever an agent changes or creates is restored after the
run and listed in `check.json` (`changed_by_agent`).

## The experimental complex (2026-11-05, second part: the GPU host)

Two machines: this one (CPU) runs the tools — boyan, magura (simargl's query embedding on the local Ollama,
granite-embedding:30m), the agents' processes, the worktree; the GPU host (192.168.0.229:11434, Ollama) runs
the language model, one model at a time. Each model gets a copy with `num_ctx 16384` (`<model>-16k`, made by
`/api/create`; the host's default was 4096, which pi would have got while 1bcoder and mini set 16k).

| harness | how it runs here | protocol |
|---|---|---|
| `1b` 1bcoder | `chat.py --scriptapply` (C:\Projects\1bcoder, this session's code), `/flow boyan` then `/ask` | text `ACTION:` lines, gates |
| `pi` pi-dev | `pi -p` provider `gpu` (~/.pi/agent/models.json, the `-16k` models added; a backup beside it) | native tool calls; read + bash |
| `mini` mini-swe-agent 2.4.6 | `mini_run.py` with its own venv (`%TEMP%/exp17_16/venv-mini`), the API (its CLI needs a Windows console); commands through Git Bash; its system prompt and templates as shipped, our task text + the tools' description | one ```bash block a turn, `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` |

Models (the names asked for -> the nearest on the host): qwen3:4b-2507 -> **qwen3:8b** (no 4B qwen3 there),
**gemma3:4b**, **granite4.2:3b**, **ministral-3:3b**, **nemotron-3-nano:4b**, **qwen3.5:2b**. Tasks for this
round (time: a couple of hours of power): 8674 (CHECKPOINT, GAP), 8659 (SET VARIABLE), 8647 (LT09); a run
stops at 8 minutes. `PYTHONWARNINGS=ignore` for every run (a `requests` version warning had reached the model
through boyan's output).

    for m in granite4.2:3b-16k ministral-3:3b-16k qwen3.5:2b-16k gemma3:4b-16k nemotron-3-nano:4b-16k qwen3:8b-16k; do
      python run.py 1b pi mini --gpu --model $m --tasks 8674,8659,8647 --wall 480; done

Results per model in `runs_<model>.jsonl`, `runs/<model>/<arm>__<task>/`.

First runs on the CPU (granite4.1:3b, 8674): 1bcoder named `dialect_duckdb.py` (320 s); pi stopped at once —
granite answered pi's first turn with an empty message (with pi's `docs` section left out of the system prompt
it called `boyan terms`); mini called boyan ten times with one general word each (`command`, `database`,
`sql` …), never `duckdb`, never magura, and was stopped — the choice `/flow boyan` closes (only the words shown)
is left open there.

## Measures

Automatic (`run.py`): gold files named in the answer (the first 10 paths named), gold files read (in the
agent's tool calls), boyan / magura calls, actions, seconds, timeout.

**"To the point" — by hand, rubric fixed before the runs** (each answer read against the task's real diff):

| score | meaning |
|---|---|
| 0 | the wrong place: no gold file, or a gold file only in a long list with no reason |
| 1 | the right file(s) proposed as the place of the change, with a reason that fits |
| 2 | + the right place inside: the class / segment / rule / grammar element the real change touches |
| 3 | + the right idea of the change (what to add or alter); for 8674 also the new fixture pair (GAP) |

References: magura alone on the same query (exp17.9 / 17.14: 7 of 15 gold for the five, 4 tasks); the walk
alone (exp17.14 granite: 4 / 15).

## Run

    python run.py                       # all arms, all tasks (~3-4 h on this CPU)
    python run.py 1b --tasks 8674       # one arm, one task

Files: `run.py`, `pi_tools.md`, `pi_order.md`; `runs/<arm>__<task>/` (log, script / pi sessions, check.json),
`runs.jsonl`.

## Results

(after the runs)
