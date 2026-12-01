# exp17.16 — results (2026-11-05/06, as they stand)

Three harnesses, one task each run, the same tools (boyan, magura), nothing edited (every run's changes
checked: none). Gold files of the task named in the answer (of 3); the "to the point" 0-3 not scored yet.

## Round 2 — GPU host, thinking off, task 8674 (DuckDB CHECKPOINT; creates checkpoint.sql + .yml)

Models on 192.168.0.229 (`-16k` copies), the tools on this machine's CPU. Thinking off where the model has it:
1bcoder `/param think false`, pi `--thinking off`, mini `think: false`. A run stops at 8 min (mini 10).

| model | 1bcoder (task_research) | pi | mini-swe-agent |
|---|---|---|---|
| granite4.2:3b | **2 / 3**, 172 s | 0 / 3, limit 480 s (15 actions) | 1 / 3, 248 s, stopped: RepeatedFormatError |
| ministral-3:3b | **1 / 3**, 73 s | 0 / 3, 5 s — an empty first reply | 0 / 3, 600 s, 19 turns, no answer |
| qwen3:4b | 0 / 3, limit 480 s (stuck in the walk) | **1 / 3**, 208 s (boyan twice, magura once) | 0 / 3, 202 s, RepeatedFormatError |
| gemma3:4b | 0 / 3, 90 s | — (no tool calls in the model) | 0 / 3, 45 s (boyan 3x) |

- 1bcoder reached a gold file with 2 of 4 models, pi with 1 of 3, mini with 1 of 4 — one task: a first look.
- **pi with local models**: granite (CPU, round 1) and ministral answer pi's first turn with an empty message
  (output tokens spent, no content) — a tool call lost between Ollama's OpenAI-compatible endpoint and pi,
  most likely; qwen3:4b works. To be found before anything is concluded about pi.
- **mini**: the "exactly one command in the block" rule breaks granite and qwen3:4b (RepeatedFormatError);
  ministral ran a `cd` elsewhere, got "no index here" and tried `boyan index …` itself (failed: no git
  repository there) — an agent with bash can rebuild an index: give it a copy, or forbid `boyan index`.
- **qwen3:4b in 1bcoder** hit the limit after the walk only (its log to read: thinking not off, or the walk
  looping).
- **Round 2 ran with Ollama's default sampling — to be redone.** The author: with `num_predict 700`,
  `temperature 0.2`, `repeat_penalty 1.2` qwen3:4b does not stall in 1bcoder. `run.py` now bakes these into an
  Ollama copy `<model>-s` for every harness alike (pi reaches Ollama through the OpenAI-compatible endpoint,
  which has no repeat_penalty); `--no-sampling` = round 2 as it was. The table above stays as the "no sampling"
  baseline.
- Against exp17.17 on the same task: without an agent (the script searches, the model reads the top 5) even
  1-2B models named `dialect_duckdb.py` first — at this size the script beats every agent.

## Round 1 — this machine's CPU, granite4.1:3b, task 8674 (pilot)

| harness | result |
|---|---|
| 1bcoder | 1 / 3 (`dialect_duckdb.py`), 320 s |
| pi | 0 / 3, 91 s, no tool call: an empty first reply under pi's full system prompt; without its `docs` section granite called `boyan terms` |
| mini | stopped after 10 turns: boyan called with one general word each time (`command`, `database`, `sql` …), never `duckdb`, never magura |

## Dropped

- Round 2's first start had thinking on (granite4.2:3b: 1bcoder at the 8-min limit, 0 / 3) — moved to
  `old_with_think/`.
- qwen3:8b (chosen by me for "qwen3:4b-2507", not on the host then — the wrong class of model): 1bcoder
  1 / 3 in 393 s, stopped — `dropped_qwen3_8b/`; replaced by qwen3:4b once the author pulled it.
- The planned 6 models × 3 tasks did not fit the power window (a run takes up to 8 min; boyan / magura calls
  cost 20-30 s each on the CPU); cut to task 8674 and four models.

Files: `run.py`, `mini_run.py`, `pi_tools.md`, `pi_order.md`, `gpu_run.log`, `runs_<model>.jsonl`,
`runs/<model>/<arm>__8674/`.
