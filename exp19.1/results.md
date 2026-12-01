# exp19.1 — results: `/flow keep` v3 on easy + hard questions (2026-11-17)

The questions behind the codes E1–E9 / H1–H6 (scenario, question, right answer): `PLAN.md`.

One model call over the v3 digest (Drain-lite structure, PYTHON FACTS, the log's rhythm, `now:` last; no word
searched for), num_ctx 4096, think off (gpt-oss: low). Six scenario logs (A running, B finished, C failed,
D a task skipped with exit 0, E stalled in a silent stage, F a quiet flaw: exit 0, 3 tasks scored 0 for lack of
gold files, a harmless WARNING as a decoy), 9 easy + 6 hard questions. One run per model, hand-graded
(`grades.md`): ✓ 1, ½ 0.5, ✗ 0. Not a benchmark: read for what a model can solve and where it breaks.

Machines: this computer (CPU) 1–2B; 192.168.0.229 (P106-100 6 GB) 3–7B; panteon.local (CPU, 32 GB) 5–35B.

## 1. Totals

| Model | Machine | easy / 9 | hard / 6 | 15 questions |
|---|---|---|---|---|
| gemma3:1b | local | 6 | 0.5 | 2.8 min |
| qwen3:1.7b | local | 8 | 2.5 | 8.3 min |
| granite4.1:3b | 229 | 7 | **4.5** | 1.6 min |
| ministral-3:3b | 229 | 9 | 2 | 19.4 min |
| qwen2.5-coder:7b-instruct | 229 | 9 | 3 | 2.9 min |
| allenporter/xlam:7b | 229 | 7 | 2 | 4.1 min |
| gemma3:4b | 229 | 8.5 | 3.5 | 2.2 min |
| nemotron-3-nano:4b | 229 | 8 | 3 | 14.4 min |
| qwen3:4b (think false) | 229 | 9 | 3.5 | 23.6 min |
| gemma4:e2b | panteon | 9 | 3 | 7.4 min |
| ornith:9b | panteon | 9 | 4 | 31.1 min |
| gpt-oss:20b | panteon | 9 | 3 | 21.9 min |
| qwen3.6:35b-a3b | panteon | 9 | **4.5** | 14.7 min |

## 2. Hard questions one by one

| Model | H1 pace | H2 count | H3 plan | H4 inference | H5 kill? | H6 quiet flaw |
|---|---|---|---|---|---|---|
| gemma3:1b | ✗ | ✗ | ½ | ✗ | ✗ | ✗ |
| qwen3:1.7b | ✗ | ✓ | ✓ | ½ | ✗ | ✗ |
| granite4.1:3b | ✓ | ✓ | ½ | ✓ | ½ | ½ |
| ministral-3:3b | ½ | ✗ | ½ | ✗ | ½ | ½ |
| qwen2.5-coder:7b-instruct | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ |
| allenporter/xlam:7b | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| gemma3:4b | ½ | ½ | ✓ | ✓ | ½ | ✗ |
| nemotron-3-nano:4b | ✗ | ✓ | ½ | ✓ | ½ | ✗ |
| qwen3:4b | ✓ | ½ | ✓ | ✓ | ✗ | ✗ |
| gemma4:e2b | ✗ | ✓ | ✓ | ½ | ½ | ✗ |
| ornith:9b | ✗ | ✓ | ✓ | ½ | ✓ | ½ |
| gpt-oss:20b | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ |
| qwen3.6:35b-a3b | ✓ | ✓ | ✓ | ✓ | ½ | ✗ |
| **solved (of 13)** | 4 | 10 | 11 | 8.5 | 3.5 | 1.5 |

## 3. What it shows

1. **Easy questions stop telling models apart from 3B**: 8 of 13 at 9/9. qwen3:1.7b got "a task was skipped"
   for the first time (v2 in exp19 did not).
2. **Size does not buy the hard ones**: granite4.1:3b 4.5 = qwen3.6:35b-a3b 4.5; ornith:9b 4; gpt-oss:20b,
   qwen2.5-coder:7b, gemma4:e2b 3; ministral-3:3b (9/9 easy) 2.
3. **Counts and plans are solved** (H2 10 / 13, H3 11 / 13) — what the digest states, the models repeat.
4. **H1 pace** fails mostly on reading the tqdm bar's `<14:00` as 14 hours (ornith, gpt-oss and others).
5. **H5 judgement is weak**: only ornith read the silent D-masks stage as the reason for the silence ("do not kill
   yet"); the others follow QUIET FAR TOO LONG to "kill".
6. **H6 meaning is not read**: no full answer from the digest; qwen3.6, gpt-oss, the 7B coder say "nothing wrong";
   the WARNING decoy is often named as the problem.

## 4. Scenario faults (not counted against a model)

- F's head line says "tasks: 400 (the latest, held out)" while F runs 200 tasks (the shared head) — ministral
  reported it, qwen3.6 explained it away.
- H1: the log holds two paces that disagree (3.0 s/it on the bar, and the time since the start) — reasoning from
  either was read on its own merits (`grades.md`, "Note on H1").

## 5. Next — the agent

The same scenarios and questions with the agent `keep_process` (the model searches the log itself): `../exp19.2/`
(`results.md` there). There the strong models gain on the hard questions (qwen3.6 4.5 → 5.5; H6 solved by 3 of 5
models), the weakest lose.

## 6. The 4B models (added the same evening)

gemma3:4b 3.5, nemotron-3-nano:4b 3, qwen3:4b 3.5 on the hard ones — between the 3B granite (4.5) and ministral
(2), the same pattern: counts, plans and inference solved, H5 / H6 not. qwen3:4b reasons in the open with think
false (2–15 k characters a reply) and judged H5 by the job's name (`E_stalled` "confirms it is stuck"); two of
three named only the scenario's own 400 vs 200 fault on H6.
