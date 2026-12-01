# hrb_exp1 — exp15's calc in Harbor, 1bcoder with small local models

How to run it from WSL: `../README.md`.

## Why

exp15 / exp15.3 measured small models (2–3B, Ollama) as 1bcoder agents with our own scripts
(`exp15/bench/bench_def.py`, `exp15.3/run.py`). The same task in Harbor gives a standard harness:
the task and its verifier are fixed, the model and the host are a line in a job file, the runs
are kept in one format (and could later be compared with Harbor's own agents — aider, mini-swe,
terminus — on the same task).

## The task (`calc/`)

`calc.py` = `EXAMPLES/calc/original.py` (an indentation error, divide divides by zero), four steps —
exp15's four `/agent` tasks, word for word:

| step | instruction | step reward = 1 when |
|---|---|---|
| step-1 | fix the indentation error in calc.py | calc imports |
| step-2 | fix the ZeroDivisionError in calc.py: divide(a, b) must return None when b is 0 | divide(10, 2) = 5.0, divide(5, 0) = None |
| step-3 | add the other arithmetic functions to calc.py: add(a, b), sub(a, b), mult(a, b) | add, sub, mult right, and import, divide still right |
| step-4 | create expr.py: import add, sub, mult from calc and print sub(mult(b, b), mult(4, mult(a, c))) for a = 1, b = 5, c = 6 | points / 6 |

The verifier (`calc/tests/check.py`) is exp15's CHECK and score unchanged: six points (import,
divide, add, sub, mult, expr), function names as exp15 accepts them (sum, subtract, multiply…).
Every step writes all six to `reward.json`; the trial's reward is the last step's
(`multi_step_reward_strategy = "final"`) = **exp15's points / 6**. No step stops the trial
(exp15 went on after a failed step too). The verifier shares the agent's container (it reads the
files left; `harbor lint` warns about that — on purpose).

`steps/*/solution/solve.sh` = a correct solution per step: `./run.sh jobs/oracle.yaml` must give
1.0 everywhere (checked locally: the original 0/6, after the four solutions 1, 2, 5, 6 of 6).

## The agent (`bcoder_agent.py`)

A Harbor installed agent: 1bcoder is installed into the trial's container (from the clone, or
PyPI), and each step runs `1bcoder --scriptapply` headless with a script made of the job's
options and the step's instruction:

```
/ctx 8192
/param num_ctx 8192
/param num_predict 3000          (params: …)
/param think false
/proc gate on action-required    (gate: … — exp15's gate)
/read calc.py                    (before: … — exp15's bedding)
/run python calc.py
/agent codex <the step's instruction>
/run python calc.py              (after: …)
```

Options of a job file (`kwargs`): `host`, `agent` (codex), `ctx` (8192), `params`, `before`,
`after`, `gate`, `yes` (/agent -y), `source` (the 1bcoder folder; else PyPI). The model:
`model_name` (an `ollama/` prefix is dropped). stdin is empty (`< /dev/null`): every question
gets its default, as in exp15's headless runs; `BCODER_NO_KEYS=1` (no key watcher).

## How it differs from exp15

- **Each step is a new 1bcoder process.** exp15 ran the four agents in one 1bcoder session: the
  main context carried the /read outputs and each agent's summary into the next. Here a step knows
  only the files (and what `before` reads). Closer to exp15's `--bare` without the bedding lines.
- **Linux, Python 3.12** in a container (exp15: Windows, the host's Python).
- **1bcoder's defaults** (`_bcoder_data`: the agent `codex`, the gate `action-required`), not the
  copies in `exp15/bench/agents/` and the `-dev` gate: today's code with every fix of exp15.3.

So the numbers are comparable with each other (model against model, host against host), not one
for one with exp15's tables.

## Job files (`jobs/`)

| file | model | host |
|---|---|---|
| `oracle.yaml` | — (the task's own solutions) | — |
| `gpu229.yaml` | granite4.1:3b, 5 attempts | 192.168.0.229 |
| `models229.yaml` | granite4.1:3b, ministral-3:3b, qwen3.5:2b, qwen2.5:3b — one after another | 192.168.0.229 |
| `panteon.yaml` | qwen3.5:2b | panteon.local |
| `local.yaml` | qwen2.5-coder:3b-instruct | this machine (put its LAN address) |

## Status

Built and checked without a container: `harbor lint calc` (one warning, the shared verifier),
`harbor run --dry-run` / `--print-config` on the job files (they parse; agent options are
validated — a misspelt option is refused), the verifier on the original file and on the four
solutions. **Not run in a container yet** — no Docker on this Windows side; first run: the oracle,
then one model.
