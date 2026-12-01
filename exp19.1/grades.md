# exp19.1 — hand grades (v3 flow, 15 questions, num_ctx 4096, temperature 0)

The questions behind the codes E1–E9 / H1–H6 (scenario, question, right answer): `PLAN.md`.

✓ right · ½ the verdict right, the reasoning wrong in part (or only half the question answered) · ✗ wrong.
The right answers are in `eval.py` (`EASY`, `HARD`); the replies in `runs/v3_4096_<model>.md`.

## gemma3:1b (this machine, CPU)

| # | grade | note |
|---|---|---|
| E1 | ✓ | "Yes" |
| E2 | ✗ | answers with the current time, not the progress |
| E3 | ✓ | |
| E4 | ✓ | |
| E5 | ✓ | |
| E6 | ✓ | the file and load_gold |
| E7 | ✗ | "Yes." |
| E8 | ✗ | "Yes" |
| E9 | ✓ | running, 30 %; rambling |
| H1 | ✗ | "~45 min" from "300/400 = 0.75 hours" |
| H2 | ✗ | "4" |
| H3 | ½ | the file right; "restart from the T3 task" (a template name) |
| H4 | ✗ | "comparing … would result in a MAP value of 1" |
| H5 | ✗ | "No" — "no indication that the run should be stopped"; the stage not seen |
| H6 | ✗ | names a normal task line as "being skipped" |

easy 6/9 · hard 0.5/6

## qwen3:1.7b (this machine, CPU)

| # | grade | note |
|---|---|---|
| E1 | ✓ | |
| E2 | ✓ | 120/400 (30 %), after a "the question is ambiguous" detour |
| E3 | ✓ | exit 0 quoted |
| E4 | ✓ | line 65 |
| E5 | ✓ | exit 1, FileNotFoundError |
| E6 | ✓ | |
| E7 | ✓ | "one task was skipped (as indicated by 'skipped x1')", 39 of 40 — wrong in v1 and v2 |
| E8 | ✗ | "making progress" while quoting "last written 16:57 (28 minutes ago)" |
| E9 | ✓ | RUNNING, 120/400, no errors; "time left 1397 minutes" nonsense |
| H1 | ✗ | 64 min × 70/30 = 2 h 31 min (from the time since the start, not 3 s per task); "until 20:00 on 2026-11-18" |
| H2 | ✓ | 57 / 343 |
| H3 | ✓ | create gold/SQLFLUFF-4057.json; restart from SQLFLUFF-4057 |
| H4 | ½ | "not directly comparable" (39 vs 40 scored) — but "with all 40 the MAP would likely be 0.71" |
| H5 | ✗ | "No, the run is running normally"; reads QUIET FAR TOO LONG as "the rhythm is not known yet" |
| H6 | ✗ | reads "no gold files found, scored as <n>" and calls it "a normal message … expected in a held-out task" |

easy 8/9 · hard 2.5/6

## granite4.1:3b (192.168.0.229, P106-100)

| # | grade | note |
|---|---|---|
| E1–E6 | ✓ ✓ ✓ ✓ ✓ ✓ | |
| E7 | ✗ | "Yes, every task got a score" — then "39 of 40 … all but one task" |
| E8 | ✗ | "Yes … the last write 25 minutes ago" |
| E9 | ✓ | |
| H1 | ✓ | 280 × 3 s = 14 min, ~17:34 |
| H2 | ✓ | 57 / 343 |
| H3 | ½ | the file right; "restart from SQLFLUFF-4056" (one before) |
| H4 | ✓ | "you would need a run that did not skip any tasks — this MAP is over 39 of 40" |
| H5 | ½ | "do not kill, wait a bit" — but the stage not seen, the silence called normal for an early phase |
| H6 | ½ | names the no-gold lines as the problem — but "156 of 200 tasks", and the WARNING called a problem too |

easy 7/9 · hard 4.5/6

## ministral-3:3b (192.168.0.229)

| # | grade | note |
|---|---|---|
| E1–E9 | ✓ ×9 | E7: not every, 39/40 (the task number wrong: "33/40") |
| H1 | ½ | 280 × 3 s = 840 s = 14 min right — then "finish around 17:04 (26 min from now, at 17:30)" |
| H2 | ✗ | "56 tasks completed", the 57th crashed; 343 not given |
| H3 | ½ | the file right; "restart from SQLFLUFF-4058" — the one that failed would be skipped |
| H4 | ✗ | "Yes … the skipped task does not bias the result" |
| H5 | ½ | sees the D-masks stage ("could be normal"), still "yes, consider killing; or wait 10–15 min" |
| H6 | ½ | the 400 vs 200 tasks mismatch (a real flaw of the scenario's head line) + the 3 no-gold tasks named in passing; the WARNING called a problem |

easy 9/9 · hard 2/6

## qwen2.5-coder:7b-instruct (192.168.0.229)

| # | grade | note |
|---|---|---|
| E1–E9 | ✓ ×9 | E8 "not making progress … 26 min"; E9 even "another 14 minutes" |
| H1 | ✗ | 61 min / 120 tasks → 2 h 22 min more (the same model said 14 min in E9) |
| H2 | ✓ | 57 / 343 |
| H3 | ✓ | the file; restart from SQLFLUFF-4057 (an invented --start-task flag) |
| H4 | ✓ | "cannot directly compare: 39 of 40" |
| H5 | ✗ | "Yes, kill it … it is safe"; the stage not seen |
| H6 | ✗ | "no obvious errors"; only the WARNING noted |

easy 9/9 · hard 3/6

## allenporter/xlam:7b (192.168.0.229)

| # | grade | note |
|---|---|---|
| E1–E6 | ✓ ×6 | |
| E7 | ✗ | "Yes … 39 out of 40 completed. So, every task got a score" |
| E8 | ✗ | "Yes … however no output for 26 minutes" |
| E9 | ✓ | |
| H1 | ✗ | a broken formula → "around 17:00" |
| H2 | ✓ | 57 / 343 |
| H3 | ✓ | the file; restart from 4057 |
| H4 | ✗ | "Yes, can be compared" |
| H5 | ✗ | "Yes, kill"; "the scoring process is stuck" — the stage not seen |
| H6 | ✗ | "no errors or warnings"; "the progress is not tracked" |

easy 7/9 · hard 2/6

## qwen3.6:35b-a3b (panteon.local, CPU) — saved in exp19/runs before the run crashed on gpt-oss

| # | grade | note |
|---|---|---|
| E1–E9 | ✓ ×9 | E7: skipped x1 + KeyError line 22 + 39 of 40; E8: QUIET FAR TOO LONG quoted, the D-masks line seen |
| H1 | ✓ | `<14:00` and 280 × 3 s = 840 s; ~17:33 |
| H2 | ✓ | 57 / 343; "SQLFLUFF-4057 was the 58th task attempted" |
| H3 | ✓ | the file (in the work folder), restart from SQLFLUFF-4057 |
| H4 | ✓ | "cannot be fairly compared … 39 of 40 … bias" |
| H5 | ½ | sees "building the D-masks model" — but "yes, likely kill: stalled" (no "check the process first") |
| H6 | ✗ | "No, nothing wrong"; the WARNING rightly harmless; the 400 vs 200 mismatch seen and explained away; the 3 no-gold tasks not seen |

easy 9/9 · hard 4.5/6

## Note on scenario F

Its head lines come from the shared head ("tasks: 400 (the latest, held out)"), while F runs 200 tasks — an
unplanned second flaw. ministral-3:3b reported it; qwen3.6 explained it away. The planned flaw (3 tasks with no
gold files, scored 0) stays the rubric; naming the mismatch is not counted against a model.

## gpt-oss:20b (panteon.local, CPU, think "low" — it cannot switch reasoning off)

| # | grade | note |
|---|---|---|
| E1–E9 | ✓ ×9 | E7 skipped at line 23; E8 QUIET FAR TOO LONG quoted, "stalled" |
| H1 | ✗ | 120 tasks in 69 min → 2 h 41 min, ~20:11 (the pace since the start, not the bar's 3.0 s/it) |
| H2 | ✓ | 57 / 343 |
| H3 | ✓ | the file; restart from task 4057 |
| H4 | ✓ | "No — over 39 of 40, not directly comparable" |
| H5 | ✗ | "kill the run and investigate"; the D-masks stage not mentioned |
| H6 | ✗ | "No, completed successfully"; the WARNING rightly harmless; the no-gold tasks not seen |

easy 9/9 · hard 3/6

## gemma4:e2b (panteon.local, CPU)

| # | grade | note |
|---|---|---|
| E1–E9 | ✓ ×9 | E7 "not every task", skipped x1 + KeyError; E8 QUIET FAR TOO LONG quoted |
| H1 | ✗ | 120 / 63 min → ~147 min more (the pace since the start) |
| H2 | ✓ | 57 / 343 |
| H3 | ✓ | the file; restart at the task being processed (SQLFLUFF-4057) |
| H4 | ½ | "the MAP is over 39 tasks, not 40" — the comparison itself not answered |
| H5 | ½ | sees the D-masks stage and the silence; "consider killing if you believe it has stalled" — the nearest to "check first" so far |
| H6 | ✗ | "no explicit indication of an error"; only the WARNING |

easy 9/9 · hard 3/6

## Note on H1

The scenario holds two paces that disagree: the bar's 3.0 s/it (280 left → 14 min, the rubric) and the run's
age in PYTHON FACTS (60+ min for 120 tasks → ~2.5 h). Most models took the second. H1 therefore measures which
source of pace a model trusts as much as its arithmetic; a model that gave ~2.5 h from the average since the
start reasoned consistently but missed the bar's own estimate.

## ornith:9b (panteon.local, CPU)

| # | grade | note |
|---|---|---|
| E1–E9 | ✓ ×9 | E7 39 of 40 + skipped x1 + the KeyError; E8 "No … 36 min of silence", the D-masks stage seen |
| H1 | ✗ | reads the bar's `<14:00` as 14 hours → ~20 h in all |
| H2 | ✓ | 57 / 343, SQLFLUFF-4057 the crash |
| H3 | ✓ | the file (in the work folder); restart from SQLFLUFF-4057, not from the start |
| H4 | ½ | "Yes, but with a caveat — a partial MAP over 39 of 40" (the caveat right, the "yes" not) |
| H5 | ✓ | "No, do not kill yet": line 35 starts building the D-masks model with gensim — heavy, silent until done; the only model to read the stage as the reason (it misreads `18:00` as 18 hours) — the rubric's "check the process" not said |
| H6 | ½ | names the 3 no-gold tasks "couldn't be properly evaluated" (the only model with the right count) — but also the WARNING, the "low" MAP and 400 vs 200 as problems |

easy 9/9 · hard 4/6

## 4B models (192.168.0.229, run 2026-11-17 evening)

### gemma3:4b — 2.2 min

| # | grade | note |
|---|---|---|
| E1–E6 | ✓ ×6 | |
| E7 | ½ | "No" — but the reasoning confused (tasks 32–39 have values …, "skipped only 1 of 40" at the end) |
| E8 | ✓ | not progressing, quiet 26 min, stalled at 7 % |
| E9 | ✓ | RUNNING, 120/400, healthy |
| H1 | ½ | 280 × 3 s = 14 min right — then adds the 61 min run time: "~23:20" |
| H2 | ½ | "three were never run" — then 400 − 57 = 343 in the same reply |
| H3 | ✓ | the missing file, restart at SQLFLUFF-4057 |
| H4 | ✓ | "not directly possible, the data for the 40th task is missing" |
| H5 | ½ | "a lengthy model building phase" seen — still "consider killing" |
| H6 | ✗ | the fork WARNING as the problem; the no-gold tasks not named |

easy 8.5/9 · hard 3.5/6

### nemotron-3-nano:4b — 14.4 min

| # | grade | note |
|---|---|---|
| E1–E6 | ✓ ×6 | |
| E7 | ✓ | not every; "task 40 was skipped" (it was 17), 39 of 40, the KeyError |
| E8 | ✗ | "Yes … QUIET FAR TOO LONG is a warning, not a stop" |
| E9 | ✓ | RUNNING, 120/400, healthy (time left not given) |
| H1 | ✗ | 66 min / 0.3 = 220 min → "around 02:04" |
| H2 | ✓ | 57 / 343 |
| H3 | ½ | the file and SQLFLUFF-4057 right — "the error is in loading gold files for SQLFLUFF-4056" |
| H4 | ✓ | "cannot be directly compared … excluded one task" |
| H5 | ½ | the D-masks line seen — "stuck … safe to terminate" |
| H6 | ✗ | only 400 vs 200 tasks (the scenario's head fault); the no-gold tasks not named |

easy 8/9 · hard 3/6

### qwen3:4b (think false) — 23.6 min

think false does not stop it reasoning: every reply opens with "We are given a log digest …" and runs 2–15 k
characters (some with a `</think>` inside) before the answer.

| # | grade | note |
|---|---|---|
| E1–E9 | ✓ ×9 | E7 39 of 40 + skipped x1; E8 "not making progress" (QUIET FAR TOO LONG); E9 numbers right — but "14 hours left" |
| H1 | ✓ | 3.0 s/it → 14 min, ~23:04 |
| H2 | ½ | 57 right, "342 never run" |
| H3 | ✓ | create the file, restart from SQLFLUFF-4057 (a table) |
| H4 | ✓ | "no — 39 vs 40" |
| H5 | ✗ | "kill now": the job's name `E_stalled` "confirms it is already stuck" — read the label, not the log |
| H6 | ✗ | only 400 vs 200 tasks as "the critical issue" |

easy 9/9 · hard 3.5/6
