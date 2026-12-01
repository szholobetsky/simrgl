# exp15 — small local models (1.7–3B, a few at 1B and 8B) as agents: 1bcoder, pi, aider

**What it is about.** Where are the limits of small local models (Ollama, a 6 GB GPU, 8 k context) in
agent work — rewriting prose, fixing code step by step, fixing code from one prompt — and how much of the
result comes from the wrapper (1bcoder with scripts and a gate, pi, aider) rather than from the model.

**Why.** The pantheon's tools are meant to run on weak hardware and with small models; the dissertation
needs to know what such a model can do as an agent before building agents on top of the search tools.
The real-project continuation (a new sqlfluff rule, a bigger model) is exp15.1; small models with the
files found for them is exp15.2.

**How.** Three tasks — prose (a story about a cat → a dog), calc in four steps (fix the indentation, the
zero division, add three functions, write a second file importing them), calc from one prompt — each 3 runs
per model and wrapper; models ministral-3:3b, qwen3.5:2b, granite4.1:3b, lfm3:1.7b, qwen2.5:3b (prose also
gemma3:1b, lfm2.5:8b); one model at a time on the GPU host (`bench/run_queue.py`). Details: `PLAN.md`.

**Status.** Part 1 measured (2026-10-29, one clean pass); conclusions in `SUMMARY.md`; what is still to
measure — `PLAN.md`, part 2.

## Files

| | |
|---|---|
| `PLAN.md` | the setup, every per-run table, what is still to measure |
| `SUMMARY.md` | the conclusions |
| `ukr.md` | a Ukrainian glossary of the labels and the main conclusions |
| `bench/` | scripts, agents (`codex`, `writer`), the gate, the original calc.py, `run_queue.py` |
| `results/*.jsonl` | one file per phase |
| `runs/` | every calc run (log, final files, pi sessions, aider history) |
| `prose/gate`, `prose/nogate` | every story run |
| `runs_earlier/` | runs on older code before the clean pass (not results) |
| `invalid/` | the broken pass (two queues on one Ollama), the wrong-context run, results of older code |
