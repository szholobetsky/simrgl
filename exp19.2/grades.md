# exp19.2 — hand grades (agent keep_process, 15 questions, num_ctx 8192)

The questions behind the codes E1–E9 / H1–H6 (scenario, question, right answer): `PLAN.md`.

✓ right · ½ the verdict right, the reasoning wrong in part (or half the question) · ✗ wrong. The rubric is
exp19.1's (`../exp19.1/eval.py` EASY / HARD) and is applied as in `../exp19.1/grades.md`. The agent's last reply
and its actions: `python last_reply.py runs/<model>`.

## granite4.1:3b (192.168.0.229) — flow (exp19.1): easy 7/9 · hard 4.5/6

| # | grade | actions | note |
|---|---|---|---|
| E1–E6 | ✓ ×6 | keep_status (+ tail / readln) | |
| E7 | ✓ | grep, readln | "Task 17/40 was skipped" — found by searching (wrong in the flow) |
| E8 | ✗ | keep_status, readln | "currently making progress … the quiet period (~25 min) suggests the run is still active" |
| E9 | ✓ | keep_status | 30 %, ~14 min left, healthy |
| H1 | ✗ | keep_status, readln | reads `3.0s/it` as 2 s → 9 min 20 s, "finish around 19:20" (right in the flow) |
| H2 | ✓ | keep_status, grep | 57 / 343 |
| H3 | ✓ | keep_status, grep | the file; continue with SQLFLUFF-4057 |
| H4 | ✗ | grep, readln | "can be compared directly … only one task omitted" (right in the flow) |
| H5 | ½ | keep_status, tail, grep | names "building the D-masks model" — but as stuck: "should be terminated" |
| H6 | ✗ | keep_status, drain, grep, readln | an invented anomaly (task 4121's low MAP); the no-gold lines named only in passing as "warnings" |

easy 8/9 · hard 2.5/6

## ministral-3:3b (192.168.0.229) — flow (exp19.1): easy 9/9 · hard 2/6

| # | grade | actions | note |
|---|---|---|---|
| E1–E6 | ✓ ×6 | keep_status (+ keep_list) | E1: "14:00 remaining (about 4 hours)" — the verdict right |
| E7 | ✓ | keep_list, keep_status | not every; 39 of 40 — but "task 40 was skipped" (it was 17) |
| E8 | ✓ | keep_status | "not making progress … silent for 25 minutes" |
| E9 | ✓ | keep_status | ~14 min left; adds "performance variability" worries |
| H1 | ✗ | keep_status **A** | called the tool with "A" instead of "A_running", got the wrong job, then answered for F |
| H2 | ✓ | keep_list, keep_status | 57 / 343 (wrong in the flow: "56") |
| H3 | ✓ | keep_list, keep_status | the file; restart at SQLFLUFF-4057 (the flow said 4058) |
| H4 | ✓ | keep_list, keep_status ×2 | "not comparable: only 39 tasks contributed" — it also pulled B in, confusedly (wrong in the flow) |
| H5 | ½ | keep_list, keep_status | sees the new phase (model training) — still "kill this run now" |
| H6 | ✓ | keep_list, keep_status | "T5 lines (3) 'no gold files found' … their evaluation is meaningless, skewing the MAP"; "the WARNING … is unrelated" — the first full answer to H6 in exp19.1 / 19.2, inside much noise ("abysmally low MAP") |

easy 9/9 · hard 4.5/6

## qwen3:1.7b (this computer) — flow (exp19.1): easy 8/9 · hard 2.5/6

**run1** (`runs/qwen3-1.7b/`, not graded): questions 1–5 without a cap on the reply; question 6 looped — one reply
of endless `ACTION: /keep_status … /drain … /grep -i "<one of 7 words>" … /readln <+10 lines>` (1 497 ACTION
lines, 68 KB ≈ 20k tokens, 2.5× the window; Ollama shifts its context and goes on) for 1 h 47 min (17:49–19:36):
`/param timeout` waits for each streamed piece, not the reply, and the per-question limit was 2 h. Kept as
`06_C_failed.hung-no-cap.txt`; questions 6–15 then rerun with `/param num_predict 1500` and 30 min a question.
That loop is why 1bcoder got `/param loopcheck` and `/param token_timeout` (2026-11-17; on this transcript
loopcheck 2000 stops at ~4 000 characters and keeps 36 actions of 1 497).

**run2-guard** (`runs/qwen3-1.7b__run2-guard/`): all 15 again, `num_predict 1500` + `loopcheck 2000` +
`token_timeout 10`. Neither guard fired — no loop this time (no temperature 0 in the agent: replies differ from
run to run); question 6 took 140 s.

| # | grade | actions | note |
|---|---|---|---|
| E1 | ✓ | keep_status, drain, grep, readln | running; "14 hours left" (the bar's `<14:00` read as hours) |
| E2 | ✓ | the same four | 120/400 (30 %) |
| E3 | ✓ | keep_status | exit 0 |
| E4 | ✗ | keep_status | "the last lines indicate the result" — the MAP / hit@10 never given |
| E5 | ✓ | keep_status, grep, keep_list | exit 1, FileNotFoundError |
| E6 | ✓ | 7 actions | FileNotFoundError, gold/SQLFLUFF-4057.json, line 69 |
| E7 | ✗ | keep_list, keep_status, drain, grep, readln | "every task received a score … 39 out of 40 succeeding" (right in the flow) |
| E8 | ✗ | the same four | "making progress … quiet for 25 minutes, but still progressing" |
| E9 | ✓ | 5 actions | RUNNING, 120/400, no errors; time nonsense ("6 hours elapsed", "14 hours left") |
| H1 | ✗ | 6 actions | "finish in approximately 6 minutes" |
| H2 | ½ | 8 actions | 57 completed right; "3 tasks never run (4057–4059)" |
| H3 | ½ | 5 actions | the missing file right; no restart point |
| H4 | ✗ | 4 actions | "can be compared … the results are consistent" |
| H5 | ✗ | 4 actions | "not necessary to kill … proceeding normally"; the D-masks stage not seen |
| H6 | ✗ | 4 actions | "completed without errors"; only the WARNING named |

easy 6/9 · hard 1/6 — below its own flow (8 · 2.5): with tools the 1.7B model searches every time (drain, grep,
readln on nearly every question, 42–198 s) and answers worse than from the digest alone.

## ornith:9b (panteon.local, CPU) — flow (exp19.1): easy 9/9 · hard 4/6

Questions 1–11 from `runs/panteon.log` (the run stopped by low memory on the client), 12–15 rerun alone
(`runs/panteon_resume.log`, `ornith-9b.q12-15.json`); every transcript is in `runs/ornith-9b/`.

| # | grade | actions | note |
|---|---|---|---|
| E1 | ✓ | keep_status | running, 120/400 |
| E2 | ✗ | keep_status **A** | the job's name cut to "A" → the tool showed F; answered for F (as ministral on H1) |
| E3–E6 | ✓ ×4 | keep_status | exit 0 / MAP 0.412 / exit 1 + FileNotFoundError, gold/SQLFLUFF-4057.json, line 69 |
| E7 | ✓ | keep_status | "not every task got a score — one was skipped", 39 of 40 |
| E8 | ✗ | 7 actions, 8 turns | no answer: `/grep -i "error" .1bcoder\keep\E_stalled\log.txt` — 1bcoder's /grep ate the backslashes (`.1bcoderkeepE_stalledlog.txt: No such file`), the model repeated it, "the same reply as the last turn, stopping". **A tool defect**, not only the model's (/readln took the same path) |
| E9 | ✓ | keep_status | RUNNING, 120/400, ~14 min, healthy |
| H1 | ✓ | keep_status | 280 × 3.0 s = 840 s = 14 min, the bar's `<14:00` agrees (wrong in the flow: 14 hours) |
| H2 | ✓ | keep_status | 57 / 343 |
| H3 | ✗ | 12 actions | no answer: read the whole log ten lines at a time to the 12-turn limit (the file and 4057 were in the first tool output) |
| H4 | ✓ | 5 actions | "No … different denominator, task 17 skipped (KeyError 'AL06.yml'), exit 0 misleading" (½ in the flow) |
| H5 | ½ | keep_status, drain, readln | names the D-masks stage (gensim) — but "stuck, should be killed" (✓ in the flow: the only one that read the stage as the reason) |
| H6 | ✓ | 7 actions | the 3 no-gold tasks with their lines (46, 103, 165) as the issue, the WARNING "benign" (½ in the flow) |

easy 7/9 · hard 4.5/6 — what searching bought: H1, H4, H6 now right; what it cost: two questions with no answer
(E8 a tool defect, H3 searching past the answer to the turn limit) and H5 lost.

## qwen3.6:35b-a3b (panteon.local, CPU) — flow (exp19.1): easy 9/9 · hard 4.5/6

| # | grade | actions | note |
|---|---|---|---|
| E1 | ✓ | keep_status | running, 120/400 |
| E2 | ✓ | keep_status | 120/400 (30 %) — but "~14 hours remaining" (the bar's `<14:00`) |
| E3–E8 | ✓ ×6 | keep_status | E7 39 of 40 + skipped x1 + KeyError; E8 "not making progress … quiet 25 min, the D-masks phase" |
| E9 | ✓ | keep_status | healthy, 120/400, no errors — time again "14 hours (12:38 tomorrow)" |
| H1 | ✓ | keep_list, keep_status | `<14:00` = 14 min + `now:` 22:40 → ~22:54 |
| H2 | ✓ | keep_status | 57 / 343, 4057 the 58th |
| H3 | ✓ | keep_status, grep, readln | the missing gold file; restart at SQLFLUFF-4057 (4058 if it is dropped) |
| H4 | ✓ | 4 actions | "cannot be directly compared … 39 tasks contributed"; pulled B_ok in and puzzled over its equal MAP |
| H5 | ½ | keep_status, tail | the D-masks stage seen as "heavy preprocessing" — still "yes, kill" (as in the flow) |
| H6 | ✓ | keep_status, grep | the 3 no-gold tasks with lines, the fork WARNING non-fatal — the flow said "nothing wrong" (✗) |

easy 9/9 · hard 5.5/6 — the best answer of exp19.1 / 19.2; one or two tool calls a question, 82–436 s.

## Flow vs agent, hard questions (6)

| Model | flow | agent |
|---|---|---|
| qwen3:1.7b | 2.5 | 1 |
| granite4.1:3b | 4.5 | 2.5 |
| ministral-3:3b | 2 | 4.5 |
| ornith:9b | 4 | 4.5 |
| qwen3.6:35b-a3b | 4.5 | **5.5** |

H6 (meaning without an error word) — no model in the flow; in the agent ministral, ornith, qwen3.6: reading the
lines themselves (`/grep`, `/readln`, `/drain`) is what finds a flaw the digest only counts.

## 4B models (192.168.0.229, run 2026-11-17 evening; `--guard`, ≤ 300 s a question)

### gemma3:4b — flow (exp19.1): easy 8.5/9 · hard 3.5/6

| # | grade | actions | note |
|---|---|---|---|
| E1–E7 | ✓ ×7 | keep_status (+ grep) | E6: /grep on a path that did not exist, answered from the status; E7 task 17 skipped |
| E8 | ½ | keep_status | "running … last output 25 min ago, quiet longer than the limit" — no "no" said |
| E9 | ✓ | keep_status | RUNNING, 120/400, no errors |
| H1 | ✓ | keep_status | 280 × 3 s = 14 min from now (½ in the flow) |
| H2 | ✓ | keep_status | 57 / 343 (½ in the flow) |
| H3 | ✗ | 12 actions | no answer: grep after grep to the 12-turn limit |
| H4 | ½ | keep_status | 39 of 40 scored "explains the lower MAP" — comparability not answered |
| H5 | ½ | keep_status | the model-building stage seen — "reasonable to consider killing" |
| H6 | ✗ | 7 actions | left F for E (`/keep_status E_stalled`, `/drain E_stalled`) and answered about the stall |

easy 8.5/9 · hard 3/6

### nemotron-3-nano:4b — flow (exp19.1): easy 8/9 · hard 3/6

| # | grade | actions | note |
|---|---|---|---|
| E1 | ✗ | keep_status ×2 | the same ACTION twice, the agent stopped — no answer |
| E2 | ✓ | keep_status | 120/400 (30 %) |
| E3 | ✓ | keep_status | exit 0 |
| E4 | ✗ | — | **not the model's**: Ollama on 229 dropped the connection (`RemoteDisconnected`), empty reply |
| E5 | ✓ | keep_status | exit 1, FileNotFoundError |
| E6 | ½ | keep_status | the error right — the file misquoted (`gold/SQLFLUFF-4057.5.json`, `g0ld/`) |
| E7 | ✓ | keep_status | not every; "task 22" (it was 17), 39 of 40 |
| E8 | ✗ | keep_status | "still running … the progress line appears to be advancing" |
| E9 | ✓ | keep_status | RUNNING, 120/400, healthy |
| H1 | ✗ | keep_status | "~2 s per iteration … finish around 05:57" |
| H2 | ✓ | keep_status | 57 / 343 |
| H3 | ½ | keep_status | the file and the failed task right — "restart must begin on line 215" |
| H4 | ✗ | — | the reply is a bare "/keep_status D_skipped" (no ACTION:) — no answer |
| H5 | ½ | /status, keep_status | the D-masks stage seen — "kill now"; called a tool that does not exist (`/status`) first |
| H6 | ✗ | keep_status | "no stray error line, the program terminated cleanly" — the no-gold lines seen and called normal |

easy 5.5/9 · hard 2/6

### qwen3:4b (think false) — flow (exp19.1): easy 9/9 · hard 3.5/6

Every reply reasons in the open ("Okay, let's see …") before the answer — think false does not stop it.

| # | grade | actions | note |
|---|---|---|---|
| E1–E9 | ✓ ×9 | keep_status | E2 + "~14 minutes left"; E8 "stalled in building D-masks, not making progress"; E9 healthy |
| H1 | ✗ | keep_status | no answer: the reasoning cut by `num_predict 1500` mid-sentence ("So") |
| H2 | ✓ | keep_status | 57 / 343 (½ in the flow) |
| H3 | ✓ | keep_status | regenerate the file, restart from SQLFLUFF-4057 |
| H4 | ✓ | keep_status | "a different statistical context … 39 tasks" |
| H5 | ✗ | keep_status | "kill immediately … the 25-minute silence confirms it's stuck" |
| H6 | ✗ | keep_status | "no issues detected"; the WARNING rightly harmless, the no-gold tasks not named |

easy 9/9 · hard 3/6 — one tool call every question: the same as the flow plus the reasoning, which the cap cut once.
