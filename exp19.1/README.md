# exp19.1 — /flow keep v3 on easy and hard questions, 10 models from 1B to 35B

2026-11-17. The digest of 1bcoder's `/flow keep` v3 (`flow/keep_v3.py` + `flow/logtools.py`: no word searched for,
measured facts, the log's rhythm, Drain-lite structure, `now:` last) given to ten local models; nine easy questions
(as exp19) and six hard ones. Hand-graded: `grades.md`. Concept: `concepts/KEEP_PROCESS.md`.

## Setup

- `eval.py` — six scenario logs (`scenarios/`, rebuilt the same every run, seed 7) and fifteen questions with their
  right answers (`EASY`, `HARD`); the flow's own `ask()` — one call, no searching —; Ollama directly, temperature 0,
  num_ctx 4096 for every model (the same digest), thinking off (gpt-oss: "low", it cannot be switched off).
- Scenarios: A running (120/400), B finished well (exit 0, MAP 0.412), C failed (traceback, FileNotFoundError,
  exit 1), D task 17 skipped after a KeyError but exit 0 ("39 of 40"), E alive and silent 25 min after "building
  the D-masks model", **F** (new) — exit 0, no error word anywhere, but 3 tasks had no gold files and were scored 0;
  a harmless repeated WARNING as a decoy.
- Hard questions: H1 when will A finish (~14 min: 280 × 3.0 s/it, or the bar's `<14:00`); H2 how many done / never
  run in C (57 / 343); H3 what to fix and where to restart C (gold/SQLFLUFF-4057.json; from 4057); H4 is D's MAP
  comparable to a 40-task run (no: 39 of 40); H5 should E be killed (not blindly: a heavy, silent stage has begun —
  check first); H6 is anything wrong with F (yes: 3 tasks scored 0 for lack of gold files; the WARNING is harmless).
- Machines (one run per machine at a time): this computer (CPU) — 1–2B; 192.168.0.229 (P106-100, 6 GB) — 3–7B;
  panteon.local (CPU, 32 GB) — 5–35B, dense and MoE.

## Results (✓ = 1, ½ = verdict right, reasoning partly wrong)

| Model | Machine | Easy /9 | Hard /6 | E7 skipped | E8 stalled | s / question (median) |
|---|---|---|---|---|---|---|
| gemma3:1b | CPU | 6 | 0.5 | ✗ | ✗ | 6–19 (10) |
| qwen3:1.7b | CPU | 8 | 2.5 | ✓ | ✗ | 18–81 (30) |
| granite4.1:3b | 229 | 7 | **4.5** | ✗ | ✗ | 1–22 (6) |
| ministral-3:3b | 229 | **9** | 2 | ✓ | ✓ | 18–196 (62) |
| allenporter/xlam:7b | 229 | 7 | 2 | ✗ | ✗ | 4–50 (15) |
| qwen2.5-coder:7b-instruct | 229 | **9** | 3 | ✓ | ✓ | 3–36 (10) |
| gemma4:e2b | panteon | **9** | 3 | ✓ | ✓ | 7–46 (32) |
| ornith:9b | panteon | **9** | 4 | ✓ | ✓ | 58–218 (120) |
| gpt-oss:20b (think low) | panteon | **9** | 3 | ✓ | ✓ | 28–94 (72) |
| qwen3.6:35b-a3b | panteon | **9** | **4.5** | ✓ | ✓ | 31–101 (60) |

Input: 1 024–1 357 tokens a question for every model (the digest is the same size whatever the log).

Per hard question (sum over the ten models): H1 2.5 · H2 8 · H3 8.5 · H4 5.5 · H5 3 · H6 1.5.

## What we learned

1. **The easy questions stop telling models apart from 3B up**: seven of ten got 9/9. The v3 digest (no word list,
   rarity by frequency) brought qwen3:1.7b its first "a task was skipped" (wrong in v1 and v2).
2. **Easy and hard measure different things.** ministral-3:3b is 9/9 easy but 2/6 hard (counts wrong: "56
   completed"; "14 min … finish at 17:04"); granite4.1:3b is 7/9 easy but 4.5/6 hard, level with qwen3.6:35b-a3b.
   Size does not buy the hard questions: gpt-oss:20b 3/6, the 7B coder 3/6, the 3B granite 4.5/6.
3. **Counting and planning from the log (H2, H3) are solved** by most models from 3B.
4. **H1 shows which source of pace a model trusts.** The digest holds two that disagree — the bar's 3.0 s/it
   (→ 14 min) and the run's age in PYTHON FACTS (60+ min for 120 tasks → ~2.5 h). Most models took the second;
   ornith read `<14:00` as 14 hours. Only granite4.1:3b and qwen3.6 used the bar.
5. **Judgement is the weak spot (H5).** Most models advise killing E because PYTHON FACTS says QUIET FAR TOO LONG;
   only ornith:9b read line 35 ("building the D-masks model") as the reason for the silence and said wait.
   The measured verdict is followed more readily than the meaning of the line beside it.
6. **Meaning without an error word (H6) is not read** — the author's argument from the other side: the line
   "no gold files found, scored as 0" stands in the structure as T5 x3, and no model gave the full answer;
   granite, ministral and ornith named it among other "problems" (the harmless WARNING, a "low" MAP), ornith alone
   with the right count. qwen3.6:35b-a3b, gpt-oss:20b and the 7B coder answered "nothing wrong".

## Faults of this experiment

- **F's head line** is the shared one ("tasks: 400"), while F runs 200 tasks — an unplanned second flaw; models
  that named it were not marked down (ministral reported it; qwen3.6 explained it away).
- **H1 is ambiguous** (two paces in one digest, see above); read it as "which pace does the model trust".
- One run per model, temperature 0; the 1–2B runs on this computer overlapped in part with exp19.2's runs here
  (seconds only, not answers).
- gpt-oss:20b's first five answers were lost when the eval crashed printing U+2011 to a cp1251 console
  (`runs/v3_panteon_first.log`); it was rerun whole from this folder with the console fixed.

## Files

- `eval.py` — the scenarios, the 15 questions, `--host`, `--work`, `--set easy|hard|all`, `--think`, `--dry`
- `flow/keep_v3.py`, `flow/logtools.py` — the flow as measured
- `scenarios/` — the six logs
- `runs/v3_4096_<model>.md|json` — every prompt (the digest + question), thinking, reply, tokens, seconds;
  `runs/v3_local.log`, `v3_229.log`, `v3_panteon_first.log` (qwen3.6; crashed on gpt-oss), `v3_panteon_rest.log`
- `grades.md` — the hand grades with a note per answer
- `work_*` — the work folders (the scenario jobs in `.1bcoder/keep/`)

## The raw logs

The six scenario logs, as files: `scenarios/A_running.log`, `B_ok.log`, `C_failed.log`, `D_skipped.log`,
`E_stalled.log`, `F_quiet_flaw.log` (243 / 66 / 69 / 47 / 35 / 209 lines). `make_scenarios` in `eval.py` writes
them the same every run (seed 7); the copy a model read is `work_<machine>/.1bcoder/keep/<scenario>/log.txt`,
beside its `job.json`, `exit.json` and `pulse.txt` (what Python reads for the state and the rhythm) — identical to
`scenarios/` (checked 2026-11-18, also for exp19.2 and exp19.3). In alkonost: the project `exp19.1/work_229` holds
them as jobs (Keep → Status / Drain / Tail), or Files → `exp19.1/scenarios/…` → ⏳ Keep attach.

## Next

exp19.2 — the agent `keep_process` (searches with `/keep_status`, `/drain`, `/grep`, `/tail`, `/readln`) on the same
scenarios and questions; exp19.3 — general agents (pi, mini-swe-agent) with familiar tools only.
