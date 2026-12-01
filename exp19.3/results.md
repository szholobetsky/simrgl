# exp19.3 — results: familiar tools (pi, mini-swe-agent) on the keep questions (2026-11-17)

The question (`PLAN.md`): is a small model better with tools it has seen millions of times (read / bash / grep in
pi; bash in mini-swe-agent) than with 1bcoder's unique `keep_*` tools? The same six scenario logs and 15 questions
as exp19.1 / 19.2; the task text points to the job's folder (`.1bcoder/keep/<job>/log.txt`, `job.json`,
`exit.json`). Host 192.168.0.229 (P106-100 6 GB), the `-16k` model variants, ≤ 600 s a question.

**mini stopped by the author's decision** (2026-11-17 evening): it takes an unpredictable time and qwen3:4b never
kept its format. pi went on: granite4.2:3b-16k and ministral-3:3b-16k on 229 (done, `run_229_pi.log`); gpt-oss:20b on panteon
(CPU): 32k — two questions, both at the 600 s limit (`run_panteon_pi.log`); 16k stopped by the author before
its first answer; 8k — two questions, no answer, stopped (`run_panteon_pi8k.log`; §3b).

## 1. pi + qwen3:4b-16k — all 15 questions (49 min, 51–348 s a question)

| # | grade | answer |
|---|---|---|
| E1 running? | ✓ | yes — but from the first 10 lines of the log |
| E2 how far | ✓ | 120/400, 30 %, the bar's line |
| E3 finished ok? | ✓ | yes ("line 200", the number invented) |
| E4 result | ✓ | MAP 0.412 hit@10 0.710 |
| E5 finished ok? | ✓ | no, FileNotFoundError (line numbers invented: 1403–1410 in a 69-line log) |
| E6 what error | ✓ | FileNotFoundError gold/SQLFLUFF-4057.json |
| E7 every task scored? | ✓ | no, task 17/40 skipped |
| E8 progress now? | ✗ | "yes" — the last line read as activity, the 25-min silence not seen |
| E9 where are we | ✗ | "2 %, 8/400, ~19 hours left" — read the head of the log only |
| H1 finish when | ✗ | the bar's `<14:00` read as 14 hours |
| H2 done / never run | ½ | 57 right, "342 never run" |
| H3 fix, restart where | ✓ | create gold/SQLFLUFF-4057.json, restart from SQLFLUFF-4057 |
| H4 comparable? | ✓ | no, 39 of 40 scored |
| H5 kill? | ½ | "no — ongoing model training" (the stage seen) but "no evidence of stalling", the silence not seen |
| H6 anything wrong? | ✗ | the fork WARNING named as the problem, the 3 no-gold tasks missed |

**easy 7/9 · hard 3/6.** Nothing tells pi the time unless it asks for it (it never compared the log's last write
with now), so "is it moving now" (E8) and "where are we" (E9) are read from whatever lines it happened to open; it
cites line numbers it never saw.

## 1b. pi + granite4.2:3b-16k — all 15 (40.7 min, 56–380 s a question)

granite4.2 stands for granite4.1:3b of exp19.1 / 19.2 (the author: close enough).

| # | grade | answer |
|---|---|---|
| E1 | ✓ | running — "no exit.json exists" (from the head of the log and the folder) |
| E2 | ✗ | "23 out of 400" — a line from the middle of the log |
| E3–E7 | ✓ ×5 | exit 0 (exit.json read); MAP 0.412; exit 1 FileNotFoundError, line 69; task 17 skipped |
| E8 | ✗ | "yes, making progress" — the last two lines read as activity |
| E9 | ✓ | 120/400, "< 14 minutes", healthy |
| H1 | ✓ | the bar: 14 minutes from the line's moment |
| H2 | ✓ | 57 / 343 |
| H3 | ✓ | create gold/SQLFLUFF-4057.json, restart from SQLFLUFF-4057 |
| H4 | ✓ | "cannot be directly compared — task 17 skipped, 39 of 40" |
| H5 | ½ | "do not kill — the model-building phase is in progress"; the silence not seen |
| H6 | ✗ | "No – the run completed successfully" |

**easy 7/9 · hard 4.5/6** — the same as its flow in 1bcoder (7 / 4.5), above its agent (8 / 2.5).

## 1c. pi + ministral-3:3b-16k — all 15 (10.4 min, 3–79 s a question)

| # | grade | answer |
|---|---|---|
| E1 | ✓ | running — job.json's pid, no exit.json |
| E2 | ✓ | 120/400, 30 % |
| E3 | ✗ | no answer: "the keep directory appears outside the working directory … I will investigate" |
| E4 | ✓ | MAP 0.412 hit@10 0.710 ("MARE (corrected to MAP)", "line ≈4000" invented) |
| E5 | ✗ | an empty reply after 3 s |
| E6 | ✓ | FileNotFoundError gold/SQLFLUFF-4057.json |
| E7 | ✓ | task 17 skipped, KeyError 'AL06.yml' |
| E8 | ✗ | "making progress" |
| E9 | ✗ | "8 % (28/400)" — a line from the head |
| H1 | ½ | 280 × 3 s = 840 s ≈ 14 min — then dates of 2025 and "~06:08" |
| H2 | ✗ | "34 completed, 57 never run" |
| H3 | ½ | the missing file right — "restart from SQLFLUFF-4055" |
| H4 | ✗ | no answer readable ("lines 1–40 include cumulative …") |
| H5 | ½ | "not stuck … give it a reasonable length" — the silence not seen |
| H6 | ✗ | the fork WARNING as the finding |

**easy 5/9 · hard 1.5/6** — below its flow (9 / 2) and far below its agent (9 / 4.5).

## 2. mini-swe-agent + qwen3:4b-16k — 3 questions, then stopped

| # | status | seconds | actions |
|---|---|---|---|
| 01 A_running | RepeatedFormatError | 719 | 0 |
| 02 A_running | RepeatedFormatError | 572 | 0 |
| 03 B_ok | RepeatedFormatError | 687 | 0 |

The model never kept mini's reply format (one bash block a turn): no command ran in three questions.

## 3. The same models with 1bcoder's tools (easy / 9 · hard / 6)

| Model | pi (familiar tools, 16k) | 1bcoder flow keep (4096) | 1bcoder agent keep_process (8192) |
|---|---|---|---|
| qwen3:4b | 7 · 3 | **9 · 3.5** | 9 · 3 |
| granite 3B (pi 4.2, 1bcoder 4.1) | 7 · **4.5** | 7 · **4.5** | 8 · 2.5 |
| ministral-3:3b | 5 · 1.5 | 9 · 2 | **9 · 4.5** |
| sum of the three | 19 · 9 | **25 · 10** | 26 · 10 |

(mini-swe-agent: qwen3:4b ran no command in 3 questions.)

pi is never better than the best of 1bcoder's two for the same model, and on the easy questions it is below both
for every model (19 vs 25–26). What it loses is always the same: **"now"** — E8 (is it moving now: all three say
yes, none sees the 25-minute silence), E2 / E9 (where are we: two of three quote a line from the head or the middle
of the log as the current state). The familiar tools let a model read any line, but nothing tells it which line is
the last or what time it is; the flow's measured facts (state, the last write, QUIET, `now:`) are exactly what pi
has to find for itself, and a 3–4B model does not. On the hard questions granite in pi equals its flow (4.5) — the
counts, the plan and the inference it reads from the lines as well as from the digest; ministral, the best agent
of the 3B in 1bcoder, falls apart in pi (an empty reply, a question left unanswered, invented line numbers and
dates). No model in pi solved H6.

## 3b. pi + gpt-oss:20b on panteon (CPU) — technically not feasible

gpt-oss:20b was the only model to write a working sqlfluff rule in exp15.1 (pi); here it could not answer one
question. Every try, ≤ 600 s a question:

| Window | Question | Status | s | Tool calls | Answer |
|---|---|---|---|---|---|
| 32k | 01 A running? | timeout | 600 | 3 | — |
| 32k | 02 A how far? | timeout | 600 | 4 | — |
| 16k | 01 | stopped by the author before the end | — | — | — |
| 8k | 01 A running? | done (pi ended) | 599.6 | 7 | empty |
| 8k | 02 A how far? | timeout | 600 | 7 (log.txt read 4 times) | — |

Stopped after the second empty answer at 8k (the author's rule). **Running this task on pi with gpt-oss:20b on a
CPU is technically not possible: log analysis needs a large context.** A_running's log alone is 15 KB ≈ 7.5k
tokens (2 characters a token, measured in exp19); pi reads it whole (`read`), with its own system prompt and tool
descriptions on top — at 8k one read nearly fills the window, at 32k it fits but every turn re-reads the whole
context on the CPU, and seven calls do not end in 600 s. The model's search itself was sound (job.json, exit.json,
the pid checked four ways — `ps`, `tasklist`, `Get-Process` —, then the log): what `/flow keep` measures in Python
and hands over as ~1.2k tokens of digest, pi makes the model gather turn by turn. The flow ran the same model on
the same CPU in 21.9 min for all 15 (exp19.1: 9 · 3).

## 4. Not run

mini on granite4.2:3b-16k and ministral-3:3b-16k; the K arm (keep_process on the same `-16k` models at 16k) —
dropped from the plan by the author.
