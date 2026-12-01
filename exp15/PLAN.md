# exp15 — small local models (1.7–3B, a few at 1B and 8B) as agents: 1bcoder, pi, aider

**Question.** Where are the limits of small local models (Ollama, 6 GB GPU, 8 k context) in agent
work — prose rewriting, step-by-step code fixes, one-prompt code fixes — and how much of the result
comes from the wrapper (1bcoder with scripts and a gate, pi, aider) rather than the model?

Part 1 is what was measured on 2026-10-29 (one clean pass); part 2 is what is still to measure.
README.md and SUMMARY.md come when part 2 is done.

## Setup (all runs in part 1)

- Ollama 0.40.13 on 192.168.0.229 (P106-100 6 GB, old i7, DDR3); one model at a time —
  `bench/run_queue.py`: a PID lock (a second queue refuses to start), the host must have nothing else
  loaded (`/api/ps`), the model is unloaded after its runs, a timeout or a stop kills the whole process
  tree, a hard stop time (`deadline.txt`).
- 1bcoder (`C:\Projects\1bcoder`, working tree of 2026-10-29 after 17:35): `/ctx 8192`,
  `/param num_ctx 8192`, `think=false`, `num_predict 3000`. Without `/ctx` 1bcoder takes the model's
  maximum: ministral-3:3b got 262 144 and HTTP 500 on the 6 GB card.
- Agents: `codex` (read, replace_def, add_def, save_code, mkdir), `writer` (read, save_code); gate
  `action-required` (copied as `action-required-dev`). Copies in `bench/`.
- pi: provider `gpu` (same host) in `~/.pi/agent/models.json`, `pi -p -ne -nc`, one call per task,
  `--continue`. Context: Ollama's default (pi sets none).
- aider 0.86.2: `ollama_chat/<model>`, `num_ctx 8192` via a model-settings file, `--no-git`,
  `--yes-always`, `--restore-chat-history`, aider's defaults otherwise (edit format `whole` chosen by
  aider, lint after an edit). aider does not turn thinking off.
- 3 runs per model and variant. A run whose log shows a server error (connection, 500) is marked
  `infra` and is not a result.
- Models: ministral-3:3b, qwen3.5:2b, granite4.1:3b, lfm3:1.7b, qwen2.5:3b; prose also gemma3:1b and
  lfm2.5:8b.

Folders: `bench/` scripts, agents, gate, the original calc.py; `results/*.jsonl` one file per phase;
`runs/` every calc run folder (log, final files, pi sessions, aider history); `prose/gate`,
`prose/nogate` every story run; `runs_earlier/` runs on older code before the clean pass (not
results); `invalid/` runs from the broken pass (two queues on one Ollama), the run with the wrong
context, results files of older code.

## Part 1 — measured

### 1.1 Prose: cat → dog (`bench_story.py`, results/prose*.jsonl)

Session 1: chat writes a story about a cat that ate a meteorite and became a "catorite"; the `writer`
agent saves it. Session 2: a new session, the agent rewrites story.md with a dog instead of the cat
(no hint about "dogorite"); also a plain chat rewrite saved by the script (`/save`, the model saves
nothing itself). Counted: cat/dog word forms left in the text.

Agent rewrote and saved the story, of 3 runs:

| model | with gate | without gate |
|---|---|---|
| gemma3:1b | 1 (not the story) | 0 |
| lfm2.5:8b | 2 | 3 |
| ministral-3:3b | 2 | 2 |
| qwen3.5:2b | 3 | 3 |
| granite4.1:3b | 2 | 3 |
| lfm3:1.7b | 2 | 2 |
| qwen2.5:3b | 0 | 2 |
| total | 12/21 | 15/21 |

- Every model but gemma3:1b saves through `/save_code` (session 1: 3/3; lfm2.5:8b 2/3 with gate).
- The usual miss: "cat" replaced, "catorite", "whiskers", "purrs" kept. No cat form left at all:
  agent with gate 2 (both qwen3.5:2b), without gate 3; chat: ministral-3:3b 2/3, granite 1/3.
- Nobody wrote "dogorite"; granite (no gate) wrote "dogrite", ministral (chat) "dogstarite".
- The gate did not help prose; qwen2.5:3b 0/3 with it, 2/3 without (logs not yet read).
- Found and fixed during the run: after a gate rejection 1bcoder added "Write a line like
  ACTION: /tree …" — the writer has no /tree, and it contradicted the gate's own hint (lfm2.5:8b
  spent a turn on it). Now "Do what the lines above say, or write 'task is done' to finish."
- Counting caveat: the cat pattern also counts "catching", "catcher".

### 1.2 calc: four steps and one prompt (`bench_def.py`, `bench_pi.py`, `bench_aider.py`)

calc.py (`bench/calc_original.py`): a broken indentation and a reversed zero check. Steps:
(1) fix the indentation, (2) divide(a, b) returns None for b = 0, (3) add add/sub/mult,
(4) create expr.py printing sub(mult(b,b), mult(4, mult(a,c))) for 1, 5, 6. Checked by running the
code: import, divide, add, sub, mult, expr = 6 points. One prompt: "fix all errors in calc.py and
add the remaining arithmetic functions" (5 points, no expr.py). In the 1bcoder script the steps are
separated by `/run python calc.py` and `/read calc.py` (the model sees the current file and the error).

Steps (points of 3 runs; total of 18):

| model | 1bcoder | aider | pi |
|---|---|---|---|
| granite4.1:3b | 6 6 3 = 15; duel 5 6 6 = 17 | 6 6 6 = **18** | 4 4 5 = 13 |
| ministral-3:3b | 4 5 2 = 11 | 6 6 6 = **18** | — |
| qwen3.5:2b | 5 5 6 = 16 | 6 6 = 12 of 12 (run 3 not reached) | — |
| qwen2.5:3b | 5 5 4 = 14 | — | — |
| lfm3:1.7b | infra (HTTP 500) | — | — |

One prompt (of 15):

| model | 1bcoder | aider | pi |
|---|---|---|---|
| granite4.1:3b | 15 (duel 15) | 15 | 15 |
| ministral-3:3b | 15 | 12 (divide raises ValueError for 0) | — |
| qwen3.5:2b | 5 0 0 = 5 (calc.py syntax broken twice) | stopped | — |
| qwen2.5:3b | 5 0 5 = 10 | — | — |
| lfm3:1.7b | infra (HTTP 500) | trial on CPU: 5/5 | — |

Controls on granite4.1:3b (steps, of 18): 1bcoder without `/run`/`/read` between the steps 6 5 4 = 15
(with them 17); pi with calc.py and its run output given before each task 0 1 5 = 6 — a failed
control: the state went in as pi `@files`, and granite then answered with code in the text instead of
editing (run 1: no tool call at all). Not a result about pi.

What the runs show:
- aider made no mistake in steps on three models; the most frequent 1bcoder/pi failure is a model that
  rewrites calc.py whole on step 3 and loses divide or the new functions.
- expr.py is the hardest step: `import add, sub, mult` instead of `from calc import …` (pi 3/3,
  qwen2.5, qwen3.5), or no file at all (ministral).
- The checks between steps add a little to 1bcoder (17 vs 15); without them it is still above pi (13).
- One prompt is easy for granite and ministral in any wrapper.
- Scoring caveat: the one-prompt task does not say divide must return None; CHECK wants None, so
  a raise loses a point (aider/ministral `ValueError`, the CPU trial of aider/granite
  `ZeroDivisionError`).
- lfm3:1.7b: every 1bcoder run got HTTP 500 from the GPU host on the agent's second request; the same
  message order sent by hand passes there, and the model works locally (aider 5/5). Cause not found.

## Part 2 — still to measure

Same host, same queue, same code; 3 runs each.

1. **lfm3:1.7b in 1bcoder.** Catch the exact request that gets HTTP 500 (the agent context file) and
   read Ollama's own error text; then rerun calc and one prompt.
2. **aider, the rest:** qwen3.5:2b one prompt, lfm3:1.7b, qwen2.5:3b (steps and one prompt).
3. **pi on the other models** (only granite so far).
4. **Why aider wins on calc.** Read the logs: lint after an edit, the whole file in every message,
   the `whole` format. Then decide what 1bcoder takes over (e.g. a syntax check after
   /save_code and /replace_def in the agent, the current file shown before each step).
5. **The pi control, redone:** the state (calc.py and the run output) as text inside the task, not
   as @files.
6. **Manual mode with gemma3:1b:** a person prepares the context (`/run` the error, `/read` the file,
   `/search_code`), the model makes one edit (/fim, /replace_def). Without this the claim "1bcoder
   works with 1B models in manual mode" has no numbers.
*Items 7–8 (sqlfluff) became exp15.1 — a new rule with gpt-oss:20b, 1bcoder against pi; see
`../exp15.1/SUMMARY.md`.*

7. **sqlfluff: a question for `/ask` (no --preplan).** Repo `C:\Projects\DAnotation\Ummon\STA-2\sqlfluff`
   (has `.simargl`, `.gamayun`, `.svitovyd`; no rule on identifier length yet — grep of src/sqlfluff for
   `max_identifier_length` / "identifier … too long" finds nothing). Task: "how do I add a new rule to
   sqlfluff that checks that identifiers (columns, tables, functions) are no longer than 8 characters".
   Every model; the agent's final answer saved per model; compared by a checklist:
   rules live in `src/sqlfluff/rules/<group>/`, one file a rule; a rule is a class of `BaseRule` with
   `_eval` returning `LintResult`; a similar rule named as a template; registration (`get_rules()` in
   the group's `__init__.py`); a config option (e.g. `max_identifier_length = 8`); tests in
   `test/fixtures/rules/std_rule_cases/*.yml`; no invented file or class (every named path checked on
   disk). The checklist items are to be verified against this checkout before the run.
   Before the run: how the answer is saved headless (`--scriptapply`), whether `AGENTS.md` in the repo
   stays; the simargl index of this repo uses `ollama://granite-embedding:30m` (one store
   `ollama://bge-large`), so `/search_code` embeds the query through Ollama — check which host.
8. **sqlfluff: implement the rule** (`/save_code` the rule file, `/replace_def` the registration), at
   three levels of help: L0 the task only, L1 a hint where rules live and how they are registered,
   L2 a short similar rule put into the context by the script. Checked by `sqlfluff lint` on a SQL with
   long and short names, no false positive on a clean SQL, the group's existing rule tests still pass.
9. **One big generation from one big prompt:** a selling HTML page for the pantheon mini-PC with a
   questionnaire (5–7 questions), an e-mail field with validation, the answers sent by `fetch` POST to a
   Google Apps Script URL kept in one constant (a Sheet). One reply + `/save_code`, `num_predict` ~8000.
   Checked: HTML parses, `node --check` on the scripts, the form has N questions, e-mail validation and
   the fetch to the constant, not cut off; screenshots of every page for a human verdict. Small models
   only — no reference model; the point is the limits.
10. **Scoring fixes before the next pass:** the cat pattern without "catching"/"catcher"; the
    one-prompt task says what divide returns for 0 (or CHECK accepts raise); read qwen2.5:3b's prose
    logs with the gate (0/3) and run 3 of its calc (expr shows the python path).
