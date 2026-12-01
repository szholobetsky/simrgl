# exp15 — summary: small local models as agents (calc, prose)

Setup, per-run tables and the list of what is still to measure: `PLAN.md`. The sqlfluff task (a real
change in a real project, bigger models) is **exp15.1**, apart from this one.

## What was measured (2026-10-29, one clean pass)

Ollama 0.40.13 on a P106-100 (6 GB), one model at a time; context 8192 for every model; thinking off;
3 runs per model and variant. Models: ministral-3:3b, qwen3.5:2b, granite4.1:3b, lfm3:1.7b,
qwen2.5:3b; prose also gemma3:1b and lfm2.5:8b. Wrappers: 1bcoder (agent `codex`, scripts with
`/run` + `/read` between the steps, the `action-required` gate), pi, aider.

## Conclusions

1. **2–3B models can work as agents on a small task.** calc in four steps (fix the indentation, fix
   the zero division, add three functions, write a second file that imports them): 1bcoder gave
   11–16 of 18 points per model, granite4.1:3b 15–17. One prompt for the whole job: granite and
   ministral 15 of 15 in every wrapper.
2. **On this task aider was the best wrapper, not 1bcoder.** Steps, of 18: aider 18 / 18 / 12 of 12
   (granite, ministral, qwen3.5 — the third qwen3.5 run not reached), 1bcoder 15–17 / 11 / 16,
   pi (granite only) 13. The usual 1bcoder and pi failure: on the third step the model rewrites
   calc.py whole and loses `divide` or the new functions. aider's lint did not fire in any run (no
   "Fix any errors" in 22 logs); what differs is the context — aider puts the current file, read from
   disk, after the history and before the new message in every request, once; 1bcoder's `/read`
   left a copy per read in the history. → `/watch` and agent `--watch` in 1bcoder (2026-10-30),
   not yet measured on calc.
3. **The checks between the steps help 1bcoder a little.** granite, steps: 17 of 18 with `/run`
   + `/read` between the steps, 15 without; still above pi (13). The pi control with the same checks
   failed as a control (the state given as `@files` made granite answer in text, 6 of 18) — not a
   result about pi.
4. **Ultra-small models (1B) do not work as agents.** gemma3:1b saved nothing through the agent
   (0 of 3) in prose; earlier runs on older code (`runs_earlier/`) agree. 1bcoder's manual mode
   with them (a person prepares the context) is not measured — no numbers for that claim yet.
5. **Prose: saving works, replacing every form does not.** Every model but gemma3:1b saves the text
   through `/save_code`; the miss is "cat" replaced, "catorite", "whiskers", "purrs" kept. No model
   wrote "dogorite" (granite once "dogrite"). The gate did not help prose (12 of 21 rewrites saved
   with it, 15 without; qwen2.5:3b 0 of 3 with, 2 of 3 without).
6. **lfm3:1.7b not measured in 1bcoder**: every run got HTTP 500 from the GPU host on the agent's
   second request; the same message order sent by hand passes, and on CPU the model works (aider
   5 of 5). Cause not found.

## What the bench found in 1bcoder (fixed during exp15)

- after a gate rejection 1bcoder added "Write a line like ACTION: /tree" — tools the agent does not
  have, against the gate's own hint;
- without `/ctx` 1bcoder sent the model's maximum context (ministral-3:3b: 262 144 → HTTP 500);
- the bench's own failures (two queues on one Ollama; a timeout that left a child running) — fixed
  with one queue process, a PID lock, a whole-tree kill and a stop time (`bench/run_queue.py`).

## Scoring caveats

- the one-prompt task does not say what `divide` returns for 0; CHECK wants None, so a `raise` loses
  a point (aider/ministral, aider/granite on CPU);
- the prose pattern counts "catching", "catcher" as cat forms;
- 3 runs per variant: differences of one or two points are within the noise.
