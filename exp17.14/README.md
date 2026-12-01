# exp17.14 — boyan and magura: which goes first?

**Question.** exp17.13: the small models' walk through boyan's words alone stays below magura. Is the walk
useful next to magura, and in which order?
- **B→M, study first**: the walk, then magura on the query + boyan's D-masks words + the words the model chose
  on its path + the first words of the last files it reached; the walk's files go into the fusion as a sixth
  list.
- **M→B, search first**: magura as it is; the walk starts from boyan's words for magura's top 10 files (the
  names holding them, their file names) instead of `boyan terms`; files the model confirms (DONE) go first,
  then magura's list.

**Setup** (`order.py`): granite4.1:3b, ministral-3:3b, then qwen3.5:2b (no thinking); Ollama, temperature 0. The
flow is exp17.13 v2. The same 5 newcomer paraphrases as exp17.13. Magura alone = exp17.9 (the query + D-masks
words, boyan as the fifth source; the dot-path filter off as there).

## Results (`results.md`, `results_qwen3.5-2b.md`, `runs*.jsonl` with every step's log)

Gold files in the final top 10 (of 15) · tasks with ≥ 1 (of 5):

| model | magura alone | flow alone | B→M | M→B |
|---|---|---|---|---|
| granite4.1:3b | 7 · 4 | 4 · 3 | **8 · 5** | 7 · 4 |
| ministral-3:3b | 7 · 4 | 2 · 2 | 7 · 4 | 7 · 4 |
| qwen3.5:2b | 7 · 4 | 1 · 1 | 7 · 4 | 7 · 4 |

## What it shows

1. **B→M never made magura worse, and once made it better.** On 8647 (rule LT09), where magura found nothing,
   granite's chosen words `distinct top comment` brought a gold file in; granite's B→M had a gold file in all 5
   tasks.
2. **M→B changed nothing.** No model confirmed its files (DONE) on a walk started from magura's files, so
   magura's list stayed as it was.
3. **The walk alone is worse than magura with every model** (granite 4, ministral 2, qwen3.5 1 of 15).
4. The weaker the model, the more the words it chooses are test names (`test_fail_missing_clause`,
   `test_pass_duckdb_single_key_unpivot_output_aliases`); magura's fusion absorbs them without harm (B→M =
   magura for ministral and qwen3.5).
5. 5 tasks, one gold file of difference: a first look. The order to keep for the product is B→M — the walk
   enriches magura's query, magura still does the search.
