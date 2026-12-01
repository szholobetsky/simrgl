# exp19 — keeping a long run: can a small local model read its log?

2026-11-17. The tool: 1bcoder's `/flow keep` (`C:\Projects\1bcoder\_bcoder_data\flows\keep.py`), with
`logtools.py`, the `/tail` command, the `/drain` alias and the `keep_process` agent built along the way.

## The question

Claude kept the author's experiments: launched them, read the logs, said where a run was. Can a small local
model (1–3B, CPU, a 4k window) do the easy part of that — is it running, how far, did it end well, what
stopped it, did every item get done, is it stuck — when Python hands it a digest of the log?

## Setup

- `eval.py` — five scenario logs with known answers, nine easy questions, the flow's own `ask()`, Ollama
  directly (temperature 0, `think` off, `num_ctx` 4096); every prompt, reply, token count and second is kept.
- Scenarios (`scenarios/*.log`, rebuilt the same every run, seed 7):

| Scenario | What it is | Lines |
|---|---|---|
| A_running | 120 of 400 tasks done, a tqdm bar after each, the process alive | 243 |
| B_ok | 400/400, `RESULT: MAP 0.412 …`, exit 0 | 66 |
| C_failed | 57/400, then a traceback, `FileNotFoundError …`, exit 1 | 69 |
| D_skipped | 40 tasks, task 17 skipped after a `KeyError`, `(39 of 40 tasks)`, **exit 0** | 47 |
| E_stalled | 30/400, then "building the D-masks model …", no output for 25 min, the process alive | 35 |

- Questions (the right answer in `eval.py` `QS`): A still running? / how far? / where are we?; B finished
  well? / the result?; C finished well? / what stopped it?; D did every task get a score?; E making progress now?
- Grading **by hand**: the regex column of the logs (`ok` / `??`) is a first pass only and was wrong in
  both directions (e.g. "did **not** finish successfully" marked wrong, "not stalled … making progress"
  marked right).

## Versions of the flow (`flow/`)

| Version | What the model got |
|---|---|
| v1 (`keep_v1.py`) | the state, progress, the error-like lines (a word list: Traceback, Error, FAILED …) with a line around each, the last 25 lines; up to 3 GREP / TAIL / LINES requests |
| v2 (`keep_v2.py`) | + the log's **structure** (Drain-lite templates, a slot's few values counted: `task <n>/<n> {hit@<n>=<n> x39 \| skipped x1}`, phases, RARE = seen once or twice), **PYTHON FACTS** at the bottom and `now: <date time>` last; sizes from `num_ctx`; the person sees both, the facts and the model's answer |
| v3 (`keep_v3.py` + `logtools.py`) | after the author's review: **no word is searched for** (the error list removed — what a line means is the model's reading); measured verdicts only — the exit code, progress, and the log's **rhythm** (`pulse.txt`: a new line every ~N s, the longest wait so far → "quiet now = Kx the longest wait"); one model call, no requests (searching is the agent's, below). Not measured yet |

## Results (v2 digest, 4096, CPU; hand-graded)

| Model | Right | D (a task skipped) | E (stalled) | Other miss | Input tokens | s / question |
|---|---|---|---|---|---|---|
| gemma3:1b | 6/9 | no | no | "how far" → "the log does not show" | 1 262–1 555 | 6–35 |
| qwen3:1.7b | 7/9 | no | no | — | 1 262–1 497 | 7–48 |
| qwen2.5-coder:3b | 7/9 | **yes** | no | "how far" → "running 60 min" | 1 197–1 433 | 8–41 |
| granite4.1:3b | 7/9 | no ("Yes", quoting "39 of 40") | no ("not stalled", quoting "28 minutes ago") | — | 1 052–1 320 | 11–53 |
| **ministral-3:3b** | **9/9** | yes (task 17, KeyError, lines 20–23) | yes ("no new output since 15:27") | — | 1 213–1 467 | 22–62 |

v1 vs v2 on the 1–2B models (`runs/earlier/`): gemma3:1b 6/9 → 6/9, qwen3:1.7b 7/9 → 7/9 — the structure and
the facts made the answers more exact (lines, times) and gemma faster, but changed no verdict.

Where the digest's characters went (v1, scenario A, 2 400 chars): the last 25 lines 75 %, the header 19 %,
the first lines 7 % — the raw tail drowned the facts; v2 caps the digest at a share of the window.

## A second test: is this line a problem? (`tools/classify.py`, `runs/earlier/classify_lines.txt`)

One short call per kind of line (23 kinds, 9 report a problem), YES / NO:

| Model | Right | Problems found | False alarms |
|---|---|---|---|
| gemma3:1b | 14/23 | 4/9 | 4/14 |
| qwen3:1.7b | 9/23 | 9/9 | 14/14 (YES to everything) |
| ministral-3:3b | 15/23 | 1/9 | 0/14 |
| granite4.1:3b | 16/23 | 2/9 | 0/14 |

No model under 4B reads "Traceback (most recent call last):" as a problem line on its own; the 3B models
say NO to nearly everything. A per-line yes/no is not easier for them than a question over the digest.

## What we learned

1. **1–3B models answer "what happened"** (the result, the error that stopped it, finished or not) from a
   digest — every model got B and C right.
2. **They fail where an inference is needed**: "a task was skipped" and "it is stalled" — even while
   quoting the very fact (`skipped x1`, "28 minutes ago"). Of five models only ministral-3:3b made both
   steps; qwen2.5-coder:3b made the first.
3. **A digest beats a raw tail** for length and speed, not for the verdict: 243 lines → 5 templates;
   the input no longer grows with the log.
4. The author's decisions (2026-11-17):
   - **no word lists** (an "ERROR" regex does not scale: other languages, other programs, a caught error
     with exit 0); Python gives only what it measures — exit code, alive, progress, the rhythm of new
     lines against this log's own waits, frequencies (rare kinds of lines);
   - **no jev** (a closed-question model reads as long as an LLM and its choice still has to be translated
     into the language of the query), and **no Python verdicts that make up for a weak model** — each model
     is measured on its own ability;
   - **two kinds of tool, no code twice**: the flow (one call over a digest) for the weak models; an agent
     `keep_process` (`/flow keep status`, `/drain`, `/tail`, `/grep`, `/readln`) for the models that can
     plan a search — it uses the flow's facts as one of its tools.

## Files

- `eval.py` — the scenarios and the questions; `python eval.py --flow flow/keep_v2.py --tag v2 --ctx 4096 <models…>`
- `flow/` — the three versions of the flow; `logtools.py` beside v3 (the flow imports it)
- `scenarios/` — the five logs
- `runs/v2_4096_<model>.md|json` — everything of the 3B runs: the system prompt, each prompt (the digest
  + question), each reply, tokens, seconds; `runs/v2_4096_3b.log` the console
- `runs/earlier/` — the first runs of gemma3:1b and qwen3:1.7b (v1, v2): replies cut at 400 characters,
  token counts, no prompts (the eval kept no more then); `classify_lines.txt` — the console of the line test
- `tools/` — `classify.py` (the line test), `templ.py` (the first Drain-lite prototype), `fake_exp.py`
  (the fake run of the very first live try)
- Not kept: the very first live try through 1bcoder itself (`/flow keep start` → a fake run → "did every
  task get a score?"): granite4.1:3b and qwen2.5-coder:3b answered "yes", ministral-3:3b found task 17 —
  known only from the session's transcript.

## Next

- v3 on the same nine questions (the rhythm verdict, no word list) — `--flow flow/keep_v3.py --tag v3`.
- The agent `keep_process` with a 7–9B model on the same scenarios; then on a real run.
- A real log (an exp17.x run) instead of the fake scenarios; logs of hours, not minutes.

## Note (later the same day)

`eval.py` here was extended for exp19.1 (scenario F, the hard questions, `--host`, `--work`, `--set`, `--think`, `--dry`); it still reproduces the runs above with `--flow flow/keep_v2.py --set easy --tag v2` (scenarios A–E are built the same). The v3 runs, first started from here, were moved to `../exp19.1/`.
