# exp19.3 — familiar tools (pi, mini-swe-agent) on the keep questions

Is a small model better with tools it has seen millions of times (pi: read / bash / grep; mini-swe-agent: bash)
than with 1bcoder's own keep tools? exp19.1's six scenarios and fifteen questions; the task text points to the
job's folder. Plan: `PLAN.md`; results: `results.md` (per question, and pi vs 1bcoder's flow and agent).

## Files

- `agents_eval.py` — the arms `pi` and `mini` (`--arms`, `--host`, `--provider`, `--work`, `--only`, `--wall`
  seconds a question, `--steps`, `--dry`); `mini_one.py` — one mini-swe-agent run (its venv: `venv-mini/`)
- `runs/<arm>/<model>/<nn>_<job>/` — `result.json` (status, seconds, actions, the answer, the task text),
  `log.txt` (what the agent printed — not the scenario log), `pi-sessions/` (pi's own session);
  `runs/pi_<model>.json`
- `run_229*.log`, `run_panteon_pi*.log` — the console of each run (the 32k / 16k / 8k tries of gpt-oss:20b)
- `custom_ctx_models_removed_2026-11-18.json` — the `-16k` / `-8k` / `-32k` Ollama variants removed from 229 and
  panteon afterwards (modelfile + parameters, to recreate them with `ollama create`)
- `work_*` — the work folders (the scenario jobs in `.1bcoder/keep/`)

## The raw logs

What pi / mini read: `work_<machine>/.1bcoder/keep/<scenario>/log.txt` (with `job.json`, `exit.json`), rebuilt
before every question — the same files as `../exp19.1/scenarios/*.log` (seed 7, checked 2026-11-18).
