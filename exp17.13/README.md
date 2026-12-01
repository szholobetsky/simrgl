# exp17.13 — 1bcoder's /flow boyan with small local models

**Question.** Can a 1–3B model narrow a newcomer's task down to its files by choosing among boyan's words
("you give it a word, it gives you ten")? `/flow boyan` (`C:\Projects\1bcoder\_bcoder_data\flows\boyan.py`):
1. `boyan terms` gives the project's words for the task;
2. the model picks 1–3 of the words shown;
3. `boyan detail` gives narrower words, or (≤ 12 files) the files and their own words;
4. the model says DONE, picks again, or says NONE;
5. a dead end goes back one choice; ≤ 6 steps.

**Setup** (`run.py`):
- models: gemma3:1b, qwen3:1.7b (no thinking), qwen2.5-coder:3b-instruct (the nearest to qwen2.5:3b here);
  Ollama, temperature 0, ctx 4096; a stand-in for 1bcoder's chat;
- 5 of exp16.5's newcomer paraphrases, chosen for variety by a rule stated before the run (≤ 5 gold files, a
  code file among them, each from another part of the project): 8659 DuckDB SET VARIABLE, 8513 Databricks
  LIVE views, 8658 SQLite upsert, 8647 rule LT09, 8617 reflow / LT05;
- boyan's `past` index of exp16.5's cut (the past only, D-masks on);
- reference: magura's fused top 10 on the same query (exp17.9).

Two runs: **v1** = the flow as first written; **v2** = after three fixes the v1 logs called for (below).

## Results (`results_v1.md`, `results_v2.md`, `runs_*.jsonl` with every step's log)

| model | v1: gold in the final files · tasks with ≥ 1 | v2 | v2: confirmed (DONE) · right when confirmed | v2: model calls · seconds per task |
|---|---|---|---|---|
| gemma3:1b | 2 / 15 · 2 / 5 | 1 / 15 · 1 / 5 | 3 / 5 · 1 / 3 | 3.0 · 22 |
| qwen3:1.7b | 2 / 15 · 2 / 5 | 3 / 15 · 3 / 5 | 1 / 5 · 0 / 1 | 5.4 · 38 |
| qwen2.5-coder:3b | 1 / 15 · 1 / 5 | **4 / 15 · 3 / 5** | 3 / 5 · **3 / 3** | 1.6 · 18 |
| magura, fused top 10 (exp17.9) | **7 / 15 · 4 / 5** | | | |

(gold files in the final files are the same as in any files reached in every run: nothing right was passed
by on the way.)

## What v1 showed, and the fixes

1. **The first list missed the task's own key words.** For «DuckDB … SET VARIABLE» it had no `duckdb`, no
   `variable`, but `broken`, `put`, `side`: the query's words were ranked rarest first, and the rarest words of
   a project are accidents in test names (`broken` → one file, LT15.yml — and the models took it).
   Fix: a query word must lead to ≥ 2 files; folder names, names and groups first (`duckdb`, `postgres`),
   then the rest in the query's order, up to 10.
2. **qwen3 chased test-function names in circles** (`flowreferencesegment` ↔ `applychangesintostatementsegment`).
   Fix: a leaf's words list the code's own names before tests; words already chosen on the path are not
   offered again.

## What it shows

1. **The flow works mechanically, but no 1–3B model beats magura.** The best (qwen2.5-coder:3b, v2) reaches
   4 of 15 gold files in 3 of 5 tasks; magura's fusion alone gives 7 of 15 in 4 of 5, with no model.
2. **The three models fail in three different ways:**
   - **gemma3:1b agrees with anything.** In v1 it said DONE in 5 of 5 tasks, 2 right. Its "yes" carries no
     information.
   - **qwen3:1.7b rarely stops.** It said DONE once in 10 runs and walks down test names until the step
     limit, so it is slow (5–6 calls, ~40 s).
   - **qwen2.5-coder:3b is the most useful.** When it says DONE it is right (3 / 3), but it answers NONE at the
     very first step on the two rule tasks (LT09, LT05). It also often picks the first words of the list
     (`comprehension install sampling`, `joinclausesegment expectation silver` = boyan's names, which head the
     list): partly position, not understanding.
3. **The first list decides most of it.** v1 → v2 changed the first step and the leaf's word order only, and
   moved qwen2.5 from 1 to 4 gold files.
4. 5 tasks per model is a first look; the differences between the models are not tests of significance.

## Next

- A model that can choose: granite4.1:3b, ministral-3:3b, or 7B. On the hand-tried cases granite4.1:3b went
  back from dead ends and reached the PostGIS fixtures.
- The flow next to magura, not instead of it: magura's top files as the start, the flow for the words and the
  files magura misses.
- Shuffle the first list (or put the query's own words first), to tell understanding from position.
