# exp19.3 — purpose-built keep_* tools or the tools a model has seen a million times?

**Status**: planned (2026-11-17), to run when 192.168.0.229 and panteon.local are free.
**Idea** (the author): give the same log-keeping task to general coding agents — pi and a SWE-agent-style
bash agent — on the same small models, and see what works better: the unique tools built for the job
(`/keep_status`, `/drain`, the digest of exp19 / exp19.1 / exp19.2) or the tools every model has seen in
training (`tail`, `grep`, `cat`, `wc`, `head`, `ps` / `tasklist` in a shell) but that were not made for it.

## The question

A small model knows `grep -c` and `tail -n 50` from millions of examples; it has never seen `/keep_status`.
Familiar tools cost nothing to learn but give raw text (a 243-line log, numbers to count by hand); the
keep tools give exact measured facts and the log's structure but must be learned from one line of help.
Which wins for a 3B model, per kind of question (what happened / an inference / a count / a judgement)?

## Arms (the same 6 scenarios × 15 questions as exp19.1; `../exp19.1/eval.py` builds them)

| Arm | Tools | Exp |
|---|---|---|
| F — flow | none: one call over the digest (measured facts + structure + tail) | exp19.1 |
| K — 1bcoder agent `keep_process` | `/keep_list`, `/keep_status`, `/drain`, `/tail`, `/grep`, `/readln` | exp19.2 |
| P — pi | pi's own: read, bash (grep, tail, cat …), edit/write unused | exp19.3 |
| S — **mini-swe-agent** 2.4.6 (Princeton, the SWE-agent team's bash-only agent; already used in exp17.16) | bash only (Git Bash), one ```mswea_bash_command block a turn, `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` | exp19.3 |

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

## Models (3–4B, on 192.168.0.229, P106-100 6 GB)

pi cannot set num_ctx and the host's default is 4096, so exp17.16 made `-16k` variants on 229 (`/api/create`);
they are in pi's provider `gpu` (`~/.pi/agent/models.json`): granite4.2:3b-16k, ministral-3:3b-16k, and of the
qwens qwen3:4b-16k (no 3B qwen has a -16k variant there; another can be made the same way).

- qwen3:4b-16k (or a -16k variant of a 3B qwen, made for this)
- granite4.2:3b-16k
- ministral-3:3b-16k

The same three in K (exp19.2) and, for F, in exp19.1's way, so the arms compare per model; context 16k in
every agent arm (exp17.16 used 16k for pi, mini and 1bcoder alike).

## Fairness

- The same task text in every arm: "Job `<job>` is in `.1bcoder/keep/<job>/` (log.txt; job.json; exit.json once
  it ended). `<question>`" — P and S get the files, not the digest; they may read anything there.
- A and E must be alive while asked (the runner's own pid, as in exp19.2); P and S can only tell "alive"
  by a process list or by the absence of exit.json — that difference is part of what is measured.
- num_ctx 16k in every agent arm (the `-16k` models; K rerun at 16k for these three); temperature 0 where the
  agent lets us set it; one run per question; a time limit per question (10 min).
- Kept: every transcript (pi sessions, mini-swe-agent trajectories), tool calls, seconds, tokens if given.
- Graded by hand with the rubric of `../exp19.1/eval.py` (`EASY`, `HARD`).

## Measures

- right answers easy / hard per arm × model (the grades of exp19.1);
- tool calls per question and which tools (does a familiar tool get used well — `grep -c skipped`, `tail`?);
- seconds per question; context used;
- failure kinds: never looked, looked but misread, counted wrong, judged wrong.

## Methodology

- `agents_eval.py`: one run of pi (`pi -p` with read + bash, edit / write off, `--thinking off`, a session
  folder per question) or mini-swe-agent 2.4.6 (`mini_one.py`, its own `mini_textbased.yaml`, bash through Git
  Bash, Ollama through litellm) per question, in a work folder holding the scenario jobs; ≤ 600 s a question
  (`--wall`), ≤ 30 steps (mini).
- The task text is the same for both: the job's folder (`log.txt`, `job.json`, `exit.json` once it ended) and
  the question — the agents get the files, not the digest.
- Kept per question: `result.json` (status, seconds, the actions, the answer, the task), the agent's own output,
  pi's session; graded by the rubric below, against the same model's flow (exp19.1) and agent (exp19.2).
- Comparison per model: pi / mini against 1bcoder's flow and agent for the same model (granite4.2 stands for
  exp19.1/19.2's granite4.1 — the author: close enough).
- A model that cannot finish a question on its machine at all (gpt-oss:20b on panteon's CPU: no answer in
  600 s at 32k, 16k or 8k) is recorded as not feasible there, with every try in a table — not graded.
- Stopped arms are recorded with what they did before the stop (mini: three RepeatedFormatError, no command).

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
- **The same input for every model**: the scenario logs are written again before every question
  (`make_scenarios`, seed 7 — the same lines; only the clock times differ, so "now" and "N min ago" stay
  true); A and E are alive (their pid is the evaluating script itself).
- **No help a model did not earn** (the author): Python gives only what it measures (exit code, progress, rate,
  the log's rhythm, the structure); no error-word list, no verdict that makes up for a weak model, no jev.
- **One run per machine at a time** (the author): a second job on the same Ollama would change the times and
  the memory, and so the answers of a slow model.

## Hypotheses

1. On "what happened" (E3–E6) every arm is right — the line is there to read.
2. On a count over the log (E7 skipped, H2 57/343) the familiar tools can win if the model thinks of
   `grep -c` — but a 3B model rarely plans that; the structure (`{… x39 | skipped x1}`) gives it for free.
3. On "is it stuck" (E8, H5) only the arms with measured time (F, K) can know the quiet time — P and S must
   compare file times with `date` themselves.
4. On a meaning without an error word (H6) no arm helps much (exp19.1: no model got it).

## To prepare

- mini-swe-agent: exp17.16 ran 2.4.6 from its own venv `%TEMP%/exp17_16/venv-mini` through the API
  (`exp17.16/mini_run.py`: DefaultAgent, its `mini_textbased.yaml` prompts as shipped, commands through Git Bash
  — its LocalEnvironment uses cmd.exe on Windows —, Ollama through litellm `ollama_chat/`, a step and a wall
  limit instead of a cost limit; the CLI `mini` needs a real Windows console). **That venv is broken now**
  (2026-11-17: `python.exe` is there, `pyvenv.cfg` is gone — TEMP was cleaned): make it again, e.g.
  `exp19.3/venv-mini` (`python -m venv` + `pip install mini-swe-agent==2.4.6`), with the author's go-ahead.
  Reuse `mini_run.py`'s way, our task text instead of exp17.16's.
- pi: installed (0.99.1); provider `gpu` (229) with the `-16k` models in `~/.pi/agent/models.json`;
  `pi -p` with read + bash (no edit / write), as in exp17.16 (`run.py`, `pi_tools.md`).
- A runner `agents_eval.py` here: builds the scenarios (`../exp19.1/eval.py` `make_scenarios`), runs pi /
  mini per question in the work folder, keeps the transcripts (pi sessions, mini trajectories); grading by hand.
