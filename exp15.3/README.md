# exp15.3 — `/watch` instead of `/read` in 1bcoder: calc in four steps

**What it is about.** Does a watched file, read from disk into every request and never stored, help a small
model edit a file step by step?

**Why.** In exp15 aider beat 1bcoder on calc (18 vs 15–17 of 18, granite4.1:3b). The usual 1bcoder failure:
on the third step the model rewrote calc.py whole from an old copy in its history and lost `divide` or the
new functions. aider puts the current file into every request once. 1bcoder's `/read` leaves a copy per read.
`/watch` and agent `--watch` (2026-10-30) were built from that, but never measured. The baseline is exp15
itself (the author: no `read` arm here; one `read` run started and was dropped, `dropped_read/`). If `watch_agent` clearly
helps, editing agents (`codex`, `coder`, …) get `watch = true` instead of a plain read.

**How.** exp15's bench (the same `calc_original.py`, the four agent steps, agent `codex`, gate
`action-required`, ctx 8192, `num_predict 3000`, thinking off), 1bcoder only, today's code. Two arms are run (`read` is described for reference):

| arm | what changes |
|---|---|
| `read` | exp15's script as it was: `/read calc.py` between the steps, every read a copy in the history; the agent's own `/read` stores one too (the baseline) |
| `watch` | `/watch calc.py` at the start instead of the script's `/read` lines; the `/run` checks stay; the agent unchanged |
| `watch_agent` | `watch` + `--watch` on every `/agent`: the agent's `/read` becomes a watch, a file it writes (expr.py) is watched from then on |

Models: granite4.1:3b, ministral-3:3b, qwen3.5:2b (exp15's) and qwen2.5-coder:3b-instruct (exp15 had
qwen2.5:3b, not on this machine — compare loosely). 2026-11-06: the GPU host was off, so this machine's CPU
(localhost Ollama), 3 runs per model and arm, arms interleaved, 40 min per run, HTTP timeout 900 s.
The `read` arm stays in `run.py` (`--arms read`), not run.

Scored as exp15: the final folder run by `CHECK`, 6 points (import, divide 10/2 and 5/0, add, sub, mult,
expr.py prints 1). Also the seconds and the edit commands seen in the log.

The exp15 numbers (`../exp15/results/calc.jsonl`, 3 runs, older code): granite 6, 6, 3; ministral 4, 5, 2;
qwen3.5 5, 5, 6; qwen2.5 5, 5, 4 (on a GPU, older code).

Run: `python run.py [--models …] [--arms …] [--runs 5] [--host …] [--dry]` → `results.jsonl`,
`runs/<model>__<arm>__<n>/` (bench.txt, log.txt, the final calc.py / expr.py).

**Status.** Run 2 (GPU, one code) complete 2026-11-06 21:50 — `results.md`. The CPU runs are in `old_runs/`.

**Seen in the dropped `read` run (granite):** on step 2 the model wrote only `divide` and saved it with
`/save_code calc.py` — the whole file replaced, the `if __name__` block gone for good, though the full copy
was one message above; then ~20 turns of the same `/save_code` + "task is done" (an ACTION beside the done
line never ends the step — the same loop as exp15's granite run 2, 44 turns). Fixed before this run
(the author, 2026-11-06): a reply identical to the last turn's ends the agent like an empty reply (in a
plan: goes to the next step) — `chat.py`, `tests/test_agent_same_reply.py`. exp15's numbers had the loop.

**The overwrite diff (2026-11-06 15:59).** The author's idea: when `/save_code` overwrites an existing file,
the tool result shows the diff (every removed line in full), so the model sees what it lost — no ban, no
check. In 1bcoder from 15:59: granite's six runs and ministral's `watch` #1 ran without it, every run from
ministral's `watch_agent` #1 on with it. If ministral uses `/save_code` on calc.py, granite is rerun with
the diff (the author).

Seen so far: granite used only `/save_code` (never `/add_def` / `/replace_def`) and lost `divide` in 5 of
6 runs on step 3 (the three new functions saved as the whole file, then "the functions have been added");
ministral `watch` #1 edited with `/replace_def` (2) and `/save_code calc.py` (1), and wrote expr.py as
`/mkdir expr` + `/save_code expr` — a file named `expr`, hence "expr missing".

**The mkdir sentence (2026-11-06 16:13).** codex told the model "ACTION: /mkdir <path> to create a
directory before writing a new file into it" — false: /save_code creates the folders of its file itself.
Ministral followed it (`/mkdir expr`, `/mkdir expr.py`, `/mkdir exprs`, `/mkdir -p runs`) and lost expr in its
first three runs. The sentence is fixed (the author: fix the lie, keep the command) in `agents/codex.txt`, 1bcoder's
codex / coder / advance / terminator and the /save_code and /mkdir help; the runs from this time on have it.

**The block before the ACTION (2026-11-06 16:58).** qwen3.5 `watch` #1, step 1: its reply quoted the broken
calc.py in one ``` block and wrote the fix in a later one, then `ACTION: /replace_def calc.py`; /replace_def
took the FIRST block with a definition (the quote), replaced `divide` by itself and said "lines 1-5 replaced"
— the file unchanged, the model spent the step on why. Fixed (the author): /replace_def, /add_def and
/save_code take the block(s) written right before their own ACTION line (no ACTION line: as before, the
first); a /replace_def that changes nothing says "no change … unchanged". qwen3.5 `watch` #1 ran on the old
code — not a result about watch. At the end of the queue granite, ministral and that qwen run are run again
on one code.

**To fix after the queue (seen, not changed).**
- qwen3.5 `watch_agent` #1, step 3: seven `ACTION: /save_code` with no file name running; each time the tool
  answered only `usage: /save_code <file> ...` — no word that nothing ran or was saved; the model said "I
  will overwrite the entire content…" and repeated it. Plan (the author): in an agent, a result that starts
  with `usage:` gets `NOT DONE — wrong usage, the command did not run and nothing changed:` in front — one
  rule for every command, the file name not filled in for the model.

**Stopped 2026-11-06 ~18:20 (no power to go on).** Done: granite 6, ministral 6, qwen3.5 3 (watch #1, watch_agent #1 on
older code, watch #2 0/6: calc.py rewritten as a self-importing test script, the diff seen and read right, the
functions added below it — no import understanding); a qwen3.5 watch_agent #2 run was cut off (its folder
is incomplete). Not run: qwen3.5 watch/watch_agent #3, qwen2.5-coder. The runs span six versions of 1bcoder
(the fixes above) — not one measure of watch; next: the write-command check, then one clean run with `read`
as the baseline on that code. Also seen: /add_def says "add added at line 21" for four functions (names
only the first).

## Run 2 — GPU host, one code (2026-11-06 20:35)

The CPU runs (15 of 24, six versions of 1bcoder) moved to `old_runs/` (`dropped_read/` copied there too — the
original folder is locked by Windows). Everything run again on 192.168.0.229, on the code with every fix
above: granite4.1:3b, ministral-3:3b, qwen3.5:2b (Q8_0 — the others Q4_K_M), qwen2.5:3b (exp15's own; the
host has no qwen2.5-coder:3b), `watch` and `watch_agent`, 5 runs each (40), 15 min a run; the queue waits
while the host has another model loaded. Log `gpu_run.log`, results `results.jsonl`, `runs/`.

**Seen in run 2 (not changed while it runs).**
- granite `watch_agent` #2: a period-2 loop on step 3 — `/save_code` of add/sub/mult (diff: divide lost), then of
  divide alone (diff: the three lost), 20 turns; the "same reply as last turn" stop needs "n+1 = n-1" too. granite
  read the diff but treats /save_code as "write this piece", never writes both halves, never picks /add_def.
- granite `watch_agent` #1: expr.py defined add/sub/mult itself instead of importing them — CHECK scored it 1
  (only the output is checked; should also check `from calc import`).
- ministral `watch` #2 (0/6): inside one ``` block — code, prose, `ACTION: /read calc.py`, `---`, code — then
  `ACTION: /save_code calc.py`; the loop ran the ACTION lines inside the block (three actions in one turn) and
  /save_code saved the prose into calc.py. ACTION lines inside a fence should not be commands. The gate's
  "use a line like ACTION: /read calc.py" sent it to read again when the file was already done.
- ministral `watch` #1: `/mkdir expr` + `expr/expr.py` again, with the fixed sentence — its own reading of the task.
