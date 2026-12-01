# exp19 — results: can a small local model read a digest of its log? (2026-11-17)

The questions behind the codes E1–E9 / H1–H6 (scenario, question, right answer): `PLAN.md`.

`/flow keep` (1bcoder), one model call over a digest of a long run's log; 5 scenario logs (A running, B finished,
C failed, D a task skipped with exit 0, E stalled) × 9 easy questions; Ollama, num_ctx 4096, CPU; one run per
model, hand-graded. Details: `README.md`.

## 1. Digest v2 (Drain-lite structure + PYTHON FACTS + `now:`)

| Model | Right / 9 | D: a task skipped | E: stalled | Other miss | Input tokens | s / question |
|---|---|---|---|---|---|---|
| gemma3:1b | 6 | no | no | "how far" → "the log does not show" | 1 262–1 555 | 6–35 |
| qwen3:1.7b | 7 | no | no | — | 1 262–1 497 | 7–48 |
| qwen2.5-coder:3b | 7 | **yes** | no | "how far" → "running 60 min" | 1 197–1 433 | 8–41 |
| granite4.1:3b | 7 | no ("Yes", quoting "39 of 40") | no ("not stalled", quoting "28 minutes ago") | — | 1 052–1 320 | 11–53 |
| **ministral-3:3b** | **9** | yes (task 17, KeyError, lines 20–23) | yes ("no new output since 15:27") | — | 1 213–1 467 | 22–62 |

v1 (the tail + lines found by an error-word list) → v2 changed nothing for the 1–2B models.

## 2. A second test: is this line a problem? (`tools/classify.py`, `runs/earlier/classify_lines.txt`)

| Model | Right / 23 | Problems found / 9 | False alarms / 14 |
|---|---|---|---|
| gemma3:1b | 14 | 4 | 4 |
| qwen3:1.7b | 9 | 9 | 14 (YES to everything) |
| ministral-3:3b | 15 | 1 | 0 |
| granite4.1:3b | 16 | 2 | 0 |

No model below 4B calls a Traceback a problem line by line.

## 3. What it shows

1. Every model says **what happened** (the result, the error, finished or not) from 1.0–1.6k tokens of digest.
2. Only ministral-3:3b **infers** "a task was skipped" and "it is stalled"; the others quote the very fact and
   conclude the opposite.
3. Decisions taken after it (the author): no word lists, no jev, no Python verdicts that make up for a weak model;
   the flow for the weak models, the agent `keep_process` for the strong — v3 of the digest (`flow/keep_v3.py`).

## 4. Next

- v3 on harder questions and more models: `../exp19.1/results.md`.
- The agent `keep_process` vs the flow: `../exp19.2/results.md`.
- Unique `keep_*` tools vs familiar ones (pi, mini-swe-agent): `../exp19.3/results.md`.
