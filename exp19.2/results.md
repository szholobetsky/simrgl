# exp19.2 — results: the agent keep_process vs the flow keep (2026-11-17)

The questions behind the codes E1–E9 / H1–H6 (scenario, question, right answer): `PLAN.md`.

The question: does a model answer better about a long run when it may search the log itself (the agent
`keep_process`: `/keep_status`, `/drain`, `/tail`, `/grep`, `/readln`) than from one digest (the flow `/flow keep`,
one call)? Strong models should gain, weak ones may lose. This is not a benchmark: one run per model, read for
what a model can solve and where it breaks.

- Scenarios and questions: exp19.1's six logs (A running, B finished, C failed, D a task skipped with exit 0,
  E stalled in a silent stage, F a quiet flaw) and its 15 questions (9 easy, 6 hard: H1 pace, H2 count, H3 plan,
  H4 inference, H5 judgement "kill?", H6 meaning without an error word).
- Flow: exp19.1 (`../exp19.1/grades.md`), num_ctx 4096. Agent: here (`grades.md`), num_ctx 8192, ≤ 12 turns,
  `num_predict 1500`; qwen3:1.7b also `--guard` (loopcheck 2000 + token_timeout 10).
- Grades by hand: ✓ 1, ½ 0.5, ✗ 0. Transcripts: `runs/<model>/`; `python last_reply.py runs/<model>`.
- Machines: qwen3:1.7b this computer (CPU), granite4.1:3b and ministral-3:3b 192.168.0.229 (P106-100 6 GB),
  ornith:9b and qwen3.6:35b-a3b panteon.local (CPU, 32 GB).

## 1. Totals

| Model | flow easy / 9 | flow hard / 6 | agent easy / 9 | agent hard / 6 | hard: flow → agent |
|---|---|---|---|---|---|
| qwen3:1.7b | 8 | 2.5 | 6 | 1 | −1.5 |
| granite4.1:3b | 7 | 4.5 | 8 | 2.5 | −2 |
| ministral-3:3b | 9 | 2 | 9 | 4.5 | **+2.5** |
| gemma3:4b | 8.5 | 3.5 | 8.5 | 3 | −0.5 |
| nemotron-3-nano:4b | 8 | 3 | 5.5 | 2 | −1 |
| qwen3:4b (think false) | 9 | 3.5 | 9 | 3 | −0.5 |
| ornith:9b | 9 | 4 | 7 | 4.5 | +0.5 |
| qwen3.6:35b-a3b | 9 | 4.5 | 9 | **5.5** | +1 |

The strong models gain on the hard questions (qwen3.6 5.5 — the best answer of exp19.1 / 19.2); every model up to
4B loses (qwen3:1.7b, granite4.1:3b, the three 4B). ministral-3:3b is the exception: a small model that behaves as a strong one in the
agent.

## 2. Hard questions one by one (flow → agent)

| Question | qwen3:1.7b | granite4.1:3b | ministral-3:3b | ornith:9b | qwen3.6:35b-a3b |
|---|---|---|---|---|---|
| H1 pace → finish time | ✗ → ✗ | ✓ → ✗ | ½ → ✗ | ✗ → **✓** | ✓ → ✓ |
| H2 done / never run | ✓ → ½ | ✓ → ✓ | ✗ → **✓** | ✓ → ✓ | ✓ → ✓ |
| H3 what to fix, restart where | ✓ → ½ | ½ → **✓** | ½ → **✓** | ✓ → ✗ | ✓ → ✓ |
| H4 MAP over 39 of 40 comparable? | ½ → ✗ | ✓ → ✗ | ✗ → **✓** | ½ → **✓** | ✓ → ✓ |
| H5 kill the run? | ✗ → ✗ | ½ → ½ | ½ → ½ | ✓ → ½ | ½ → ½ |
| H6 the quiet flaw (3 tasks without gold, scored 0) | ✗ → ✗ | ½ → ✗ | ½ → **✓** | ½ → **✓** | ✗ → **✓** |
| sum | 2.5 → 1 | 4.5 → 2.5 | 2 → 4.5 | 4 → 4.5 | 4.5 → 5.5 |

## 3. Easy questions: what was lost in the agent

| Model | flow | agent | lost in the agent |
|---|---|---|---|
| qwen3:1.7b | 8 | 6 | E4 result never given, E7 "every task got a score", E8 "still progressing" |
| granite4.1:3b | 7 | 8 | E8 "the quiet period suggests the run is still active" (E7 found by searching, wrong in the flow) |
| ministral-3:3b | 9 | 9 | — |
| ornith:9b | 9 | 7 | E2 the job's name cut to "A" (another job read); E8 no answer — a 1bcoder `/grep` defect (below) |
| qwen3.6:35b-a3b | 9 | 9 | — (E2 / E9 "14 hours left": the bar's `<14:00` read as hours, the numbers right) |

## 4. Time (15 questions)

| Model | flow | agent | agent / flow |
|---|---|---|---|
| qwen3:1.7b (CPU) | 8.3 min | 26.6 min | 3.2× |
| granite4.1:3b (GPU) | 1.6 min | 4.2 min | 2.6× |
| ministral-3:3b (GPU) | 19.4 min | 8.8 min | 0.5× (the flow's replies were long) |
| ornith:9b (CPU) | 31.1 min | 62.3 min | 2.0× |
| qwen3.6:35b-a3b (CPU) | 14.7 min | 35.1 min | 2.4× |

qwen3.6 searches sparingly (one `/keep_status` on every easy question, 2–4 actions on the hard ones); ornith reads
far past the answer (H3: the log ten lines at a time to the 12-turn limit, no answer, though the file and the task
were in the first tool output).

## 5. What the agent gives, and what it does not

1. **H6 — meaning without an error word.** In the flow no model of the ten in exp19.1 gave the full answer; in the
   agent three of five did (ministral, ornith, qwen3.6): they read the lines themselves (`/grep`, `/readln`,
   `/drain`), named the 3 no-gold tasks with their line numbers and called the WARNING harmless. The digest counts
   the rare lines; what they mean is read only in the lines — by a model strong enough to look.
2. **Checking the numbers in the log.** ornith H1 (14 hours in the flow → 14 minutes) and H4, ministral H2 / H4:
   a model that looks at the line itself corrects what it misread in the digest.
3. **Judgement (H5) is not helped.** Every model sees the silent D-masks stage and still follows "QUIET FAR TOO
   LONG" to "kill" (ornith was the only one to say "wait" — in the flow, and lost it in the agent).
4. **Weak models lose.** With tools qwen3:1.7b and granite4.1:3b search on nearly every question and answer worse
   than from the digest alone: the flow for the weak models, the agent for the strong — confirmed except for
   ministral-3:3b.
5. **Costs.** ~2–3× the time; failure modes of their own: no final answer (turn limit, a repeated action), the
   job's name cut to its first letter (ornith E2, ministral H1 — the tool then shows another job).

## 6. Defects found

- **1bcoder `/grep` ate Windows backslashes** (posix shlex in `_grep_parse`): `/grep -i "error"
  .1bcoder\keep\E_stalled\log.txt` → `.1bcoderkeepE_stalledlog.txt: No such file`; ornith repeated it and the agent
  stopped without an answer (E8). `/readln` took the same path. Fixed 2026-11-18 (`_grep_parse`: on Windows no escape character; a missing
  path goes through `/read`'s path fixer and says so — `grep: X: not found - searched Y instead`); the runs here are
  from before the fix.
- qwen3:1.7b run1 looped 1 h 47 min on one reply (1 497 ACTION lines) → `/param loopcheck`, `/param token_timeout`
  in 1bcoder; run2 with them did not loop (`grades.md`).
- Scenario F's head says "tasks: 400" for 200 tasks (exp19.1's note); naming it is not counted against a model.

## 7. The 4B models (229, 2026-11-17 evening, `--guard`, ≤ 300 s a question)

| Question | gemma3:4b | nemotron-3-nano:4b | qwen3:4b |
|---|---|---|---|
| H1 pace | ½ → ✓ | ✗ → ✗ | ✓ → ✗ (cut by `num_predict`) |
| H2 count | ½ → ✓ | ✓ → ✓ | ½ → ✓ |
| H3 plan | ✓ → ✗ (12 greps, no answer) | ½ → ½ | ✓ → ✓ |
| H4 inference | ✓ → ½ | ✓ → ✗ (no answer) | ✓ → ✓ |
| H5 kill? | ½ → ½ | ½ → ½ | ✗ → ✗ |
| H6 quiet flaw | ✗ → ✗ (answered for job E) | ✗ → ✗ | ✗ → ✗ |
| sum | 3.5 → 3 | 3 → 2 | 3.5 → 3 |

| Model | flow | agent |
|---|---|---|
| gemma3:4b | 2.2 min | 6.1 min |
| nemotron-3-nano:4b | 14.4 min | 7.5 min |
| qwen3:4b | 23.6 min | 13.3 min |

None of the three gains: no H6 (gemma left job F for E), the search either not used (qwen3:4b one
`/keep_status` a question — the flow's digest again, plus open reasoning that the cap cut once) or not ended
(gemma H3, nemotron E1 / H4: the same ACTION repeated, a bare command without `ACTION:`). nemotron's E4 is
lost to 229's Ollama dropping the connection, not to the model. The line between the flow's models and the
agent's lies above 4B — with ministral-3:3b the exception.
