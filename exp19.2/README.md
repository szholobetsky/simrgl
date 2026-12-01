# exp19.2 — the agent keep_process vs the flow keep

Can a model answer better about a long run when it searches the log itself (1bcoder's agent `keep_process`:
`/keep_status`, `/drain`, `/tail`, `/grep`, `/readln`) than from one digest (`/flow keep`, exp19.1)? exp19.1's six
scenarios and fifteen questions, num_ctx 8192, one run per model, hand-graded.

Results: `results.md` (tables flow → agent); grades with a note per answer: `grades.md`.

## Files

- `agent_eval.py` — one real 1bcoder run per question (`--scriptapply`: `/ctx`, `/param think`, `/param timeout`,
  `/param num_predict 1500`, `--guard` = loopcheck 2000 + token_timeout 10, `--timeout` seconds a question, `--run`,
  `--only`, `--dry`); the scenarios and questions come from `../exp19.1/eval.py`
- `last_reply.py` — the agent's last reply and its actions per transcript: `python last_reply.py runs/<model>`
- `runs/<model>/<nn>_<job>.txt` — everything 1bcoder printed for a question; `runs/<model>.json` — the summary;
  `runs/*.log` — the console of each run (`229.log`, `229_4b.log`, `panteon.log`, `panteon_resume.log`, `local_*.log`)
- `work_*` — the work folders (the scenario jobs in `.1bcoder/keep/`, the flow, the agent file, the `/drain` alias)

## The raw logs

The scenario logs the agent read: `work_<machine>/.1bcoder/keep/<scenario>/log.txt` (with `job.json`,
`exit.json`, `pulse.txt`), rebuilt before every question — the same files as `../exp19.1/scenarios/*.log`
(A_running, B_ok, C_failed, D_skipped, E_stalled, F_quiet_flaw; seed 7, checked 2026-11-18).
