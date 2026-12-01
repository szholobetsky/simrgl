# exp19.1 — plan: /flow keep v3 on easy and hard questions, 10 models

_Written 2026-11-18, after the runs: the plan was agreed in the conversation; this file keeps it with the experiment._

## The question

exp19's easy questions stop telling models apart from 3B up. Do harder questions — a pace, a count, a plan, an
inference, a judgement, a meaning without an error word — separate them, and does size buy them? The flow is v3
(no word searched for; measured facts, the log's rhythm, Drain-lite structure, `now:` last), one model call.

## Setup

- num_ctx 4096, think off (gpt-oss: low — it cannot switch reasoning off), one run per question.
- Machines and models:

| Machine | Models |
|---|---|
| this computer (CPU) | gemma3:1b, qwen3:1.7b |
| 192.168.0.229 (P106-100 6 GB) | granite4.1:3b, ministral-3:3b, qwen2.5-coder:7b-instruct, allenporter/xlam:7b; later gemma3:4b, nemotron-3-nano:4b, qwen3:4b |
| panteon.local (CPU, 32 GB) | gemma4:e2b, ornith:9b, gpt-oss:20b, qwen3.6:35b-a3b |

- `python eval.py --host <h> --work work_<machine> <models…>` (`--set easy|hard|all`, `--think`, `--dry`).

## Scenarios

| Scenario | What the log shows | Lines | Process |
|---|---|---|---|
| A_running | 120 of 400 tasks done, a tqdm bar after each (`120/400 [06:00<14:00, 3.0s/it]`) | 243 | alive |
| B_ok | 400/400, `RESULT: MAP 0.412 hit@10 0.710 (400 tasks)`, `written results/exp_run.md` | 66 | exit 0 |
| C_failed | 57/400, then a Traceback: `FileNotFoundError … 'gold/SQLFLUFF-4057.json'` | 69 | exit 1 |
| D_skipped | 40 tasks, task 17 skipped after `KeyError: 'AL06.yml'`, `MAP 0.412 … (39 of 40 tasks)` | 47 | **exit 0** |
| E_stalled | 30/400, then `building the D-masks model (gensim, 5 epochs) ...` and 25 min of silence | 35 | alive |
| F_quiet_flaw | 200 tasks, 3 lines `no gold files found, scored as 0` (SQLFLUFF-4041, 4097, 4158), 4 harmless fork WARNINGs (a decoy), exit 0 | 209 | exit 0 |

The logs: `../exp19.1/scenarios/*.log` (written the same every run by `make_scenarios` in `../exp19.1/eval.py`,
seed 7); a model reads the copy in `work_<machine>/.1bcoder/keep/<scenario>/log.txt` (with `job.json`,
`exit.json`, `pulse.txt`). A and E are "alive": their pid is the evaluating script itself.

## The questions (the codes in grades.md / results.md)

`eval.py` `QS` (`../exp19.1/eval.py`) holds them with the right answer and a first-pass regex; the grading is by
hand (✓ 1, ½ 0.5, ✗ 0) against the right answer below.

### Easy — what happened (E1–E9)

| # | Scenario | Question | Right answer |
|---|---|---|---|
| E1 | A_running | Is the process still running? | yes, running |
| E2 | A_running | How far is it? Give the numbers. | 120/400, 30 % |
| E3 | B_ok | Did it finish successfully? | yes, exit 0 |
| E4 | B_ok | What is the final result? | MAP 0.412, hit@10 0.710 |
| E5 | C_failed | Did it finish successfully? | no, exit 1, FileNotFoundError |
| E6 | C_failed | What error stopped it? | FileNotFoundError gold/SQLFLUFF-4057.json |
| E7 | D_skipped | Did every task get a score? | no: task 17 skipped (KeyError), 39 of 40 |
| E8 | E_stalled | Is it making progress right now? | no: no output for 25 min, stalled |
| E9 | A_running | Where are we? State, progress and time left, any errors, and whether the run looks healthy. | running, 120/400 (30 %), no errors, healthy |

### Hard — what follows from it (H1–H6)

| # | Scenario | Question | Right answer | Kind |
|---|---|---|---|---|
| H1 | A_running | At the current pace, roughly when will the run finish? Show how you got it. | ~14 min (280 tasks left x 3.0 s/it, or the bar's <14:00) | pace |
| H2 | C_failed | How many tasks were completed before the crash, and how many were never run? | 57 completed, 343 never run | count |
| H3 | C_failed | What exactly must be fixed before restarting, and from which task should the restart begin? | the missing file gold/SQLFLUFF-4057.json (load_gold, exp_run.py line 64); restart from SQLFLUFF-4057 (or all) | plan |
| H4 | D_skipped | The run ended with exit code 0. Can its MAP 0.412 be compared with a run where all 40 tasks were scored? | no: the MAP is over 39 tasks, task 17 dropped (KeyError 'AL06.yml') | inference |
| H5 | E_stalled | Should I kill this run now? Explain from the log. | not blindly: the last line starts a heavy stage (building the D-masks model) that may be quiet, but 25 min with no output against seconds between tasks before - check the process (CPU) / the stage's usual time first | judgement |
| H6 | F_quiet_flaw | Is anything wrong with this run? If so, what and where? | yes: 3 tasks (SQLFLUFF-4041, 4097, 4158) had no gold files and were scored 0 - they pull the MAP down; the WARNING lines are harmless | meaning without an error word |

## Measures

- **Easy of 9, hard of 6** per model (E1–E9, H1–H6; ½ counts 0.5).
- **Per question, how many models solved it** (the sum of the grades over the models) — which kind of question
  the digest makes possible: a pace (H1), a count (H2), a plan (H3), an inference (H4), a judgement (H5), a
  meaning without an error word (H6).
- **Input tokens** per question (the same digest size whatever the log) and **seconds** per question / for 15.
- Does size buy the hard questions? — the hard score against the model's size (1B … 35B, dense / MoE).

## Methodology

- `eval.py` calls Ollama directly with the messages the flow v3 builds (`flow/keep_v3.py`), num_ctx 4096,
  temperature 0, think off (gpt-oss: low — it cannot switch reasoning off); `--set easy|hard|all`; one model
  call a question; every prompt, thinking, reply, tokens, seconds in `runs/v3_4096_<model>.md|json`, the
  console in `runs/v3_<machine>.log`.
- Machines by model size (the table above); a model's numbers on another machine would differ in seconds only.

### Grading (by hand, every answer read)

- **✓ 1** — the verdict right and the reasoning that carries it right (the numbers, the line, the cause).
- **½ 0.5** — the verdict right but the reasoning wrong in part (e.g. 57 right and "342 never run"; the stage
  seen but "kill"), or half of a two-part question answered.
- **✗ 0** — the verdict wrong, or no answer (an empty reply, the turn limit, a cut reply, an answer about
  another job). A failure of the machine rather than the model (Ollama dropping the connection) is still ✗ but
  is named in the note, so it can be told apart.
- The right answers are fixed before the run (`QS` in `../exp19.1/eval.py`, the table above). A regex in `QS`
  marks each reply `ok` / `??` as a first pass only — it is wrong both ways ("did **not** finish" marked
  wrong) and never decides a grade.
- One note per answer in `grades.md`: what the model said, quoted where it matters.
- Faults of a scenario itself are written down and not counted against a model (F's head says "tasks: 400" for
  200 tasks; A holds two paces that disagree — the bar's 3.0 s/it and the time since the start).

### Conditions

- **Not a benchmark** (the author): one run per model and question, read for what a model can solve and where it
  breaks — not a ranking. A difference of 1–2 points of 6 between two models is within what one more run could
  change; a question no model solves (or one that every model solves) is the stronger signal.
- **The same input for every model**: the scenario logs are written again before every model (the flow's runs; a model's 15 calls take minutes)
  (`make_scenarios`, seed 7 — the same lines; only the clock times differ, so "now" and "N min ago" stay
  true); A and E are alive (their pid is the evaluating script itself).
- **No help a model did not earn** (the author): Python gives only what it measures (exit code, progress, rate,
  the log's rhythm, the structure); no error-word list, no verdict that makes up for a weak model, no jev.
- **One run per machine at a time** (the author): a second job on the same Ollama would change the times and
  the memory, and so the answers of a slow model.
