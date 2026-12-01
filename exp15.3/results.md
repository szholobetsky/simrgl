# exp15.3 — results (run 2: GPU host, one code, 2026-11-06 20:36–21:50)

calc in four steps, 1bcoder agent `codex`, 5 runs per model and arm, points of 6 (import, divide, add, sub,
mult, expr). The code: 1bcoder with every fix of 2026-11-06 (README). The baseline is exp15 (`read`, 3 runs,
older 1bcoder — no `read` arm on today's code, so a gain cannot be told apart from the fixes).

| model | `watch` | `watch_agent` | exp15 `read` |
|---|---|---|---|
| granite4.1:3b (Q4_K_M) | **29 / 30** (6 6 5 6 6) | 17 / 30 (3 2 5 5 2) | 15 / 18 (6 6 3) |
| ministral-3:3b (Q4_K_M) | 22 / 30 (5 0 6 5 6) | **28 / 30** (6 5 6 5 6) | 11 / 18 (4 5 2) |
| qwen3.5:2b (Q8_0) | 17 / 30 (2 2 5 5 3) | **25 / 30** (5 5 5 5 5) | 16 / 18 (5 5 6) |
| qwen2.5:3b (Q4_K_M) | **24 / 30** (6 5 5 6 2) | 19 / 30 (5 5 2 6 1) | 14 / 18 (5 5 4) |
| all | 92 / 120 (0.77) | 89 / 120 (0.74) | 56 / 72 (0.78) |

## What it shows

- **No gain from watch as a whole**: 0.77 and 0.74 against exp15's 0.78. The best arm differs per model
  (granite and qwen2.5 better with `watch`, ministral and qwen3.5 with `watch_agent`), by 5–12 points of 30 —
  with 5 runs and the model's default temperature this is not told apart from chance.
- **ministral gained** (0.61 → 0.73 / 0.93), **qwen3.5 lost** (0.89 → 0.57 / 0.83) — on different 1bcoder
  code; the cause is not separated.
- **Where the points go** (runs of 10 per model where the check failed): expr — qwen3.5 9, qwen2.5 6, ministral 4,
  granite 3; add/sub/mult (calc.py overwritten by a part) — granite, qwen3.5, qwen2.5 3 runs each, ministral 1;
  divide lost — 2 each but qwen3.5.
- **The step-3 failure stays**: a model saves only the new functions (or only `divide`) with /save_code as the
  whole file. The diff after an overwrite is read (granite and qwen3.5 named what was lost) but does not stop
  it: granite swung between the two halves for 20 turns (`watch_agent` #2: a loop of period 2, not caught by
  the "same reply" stop). granite used /replace_def or /add_def in 1 run of 10 (/save_code for everything else);
  ministral, qwen3.5 and qwen2.5 use them in most runs, and still lose functions with /save_code at times.
- **Step 4 (expr.py) is the weak step of the small models**: a folder `expr/` or `expr.py/` (ministral,
  qwen3.5 — even with the false mkdir sentence fixed), no ACTION at all (qwen3.5), `import add` /
  `calc.add` as modules (qwen2.5), the functions defined inside expr.py instead of imported (granite,
  qwen3.5 — scored 1 by CHECK, which reads only the output).

## Hypothesis (the author): sequential models and state models

`read` (exp15) worked better for qwen3.5, `watch` for granite and ministral:

| model | exp15 `read` | best `watch` arm here |
|---|---|---|
| qwen3.5:2b | **0.89** | 0.83 (`watch_agent`), 0.57 (`watch`) |
| granite4.1:3b | 0.83 | **0.97** (`watch`) |
| ministral-3:3b | 0.61 | **0.93** (`watch_agent`) |
| qwen2.5:3b | 0.78 | 0.80 (`watch`), 0.63 (`watch_agent`) — no clear side |

The hypothesis: **qwen is a model of sequential output** — it rebuilds the file from the sequence of its
copies and changes in the history (the copies of `read` are its material, a file shown once, current, takes it
away); **granite and ministral start from the current state** and do not try to rebuild the sequence in their
heads (old copies only mislead them, the one current file is what they need). If so, the right context depends
on the model: copies with history for the first kind, `watch` for the second.

Not tested: exp15 ran on older 1bcoder (the gains of granite / ministral may come from the fixes of
2026-11-06), 3–5 runs per cell, and qwen2.5 sits between the two. A test: the same code, `read` vs `watch`, the
two qwen and the two others, more runs.

## Not settled

> **The author considers these next steps not actual and not needed — at least for now.** Kept as a record only.

- `read` on today's code (the baseline) — the only way to say what watch gives.
- Why granite's `watch_agent` is worse: the arms differ only in the agent's own /read and the files it writes
  being watched; granite hardly reads. `/param log true` would show the requests.
- CHECK: expr should also require `from calc import` (two points granted for code that did not import).
- Findings for the write-command check (README "Seen in run 2"): ACTION lines inside a ``` block run as
  commands; /save_code into a folder answers the OS's "Permission denied"; the gate's "use a line like ACTION:
  /read …" and "add … ACTION: /save_code expr.py" name the command / file for the model; `shapes.py` from the
  prompt's example used as a real file; /add_def names only the first of several functions; the period-2 loop.
