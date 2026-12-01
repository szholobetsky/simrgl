# exp17.12 — a bridge from everyday words: granite instead of the project-only word2vec

**Question.** exp17.11 showed that a newcomer's paraphrase loses 82 % of the developers' words that point to
the gold files, and boyan's D-masks words bring back about 5 %. The D-masks model (word2vec on the project
only) knows the newcomer's words, but only in the project's sense (`flavour` → pathlib). Can a general model
bridge everyday words to the project's? granite-embedding:30m (Ollama, already used by simargl) is tried here
(`bridge.py`, `step2.py`; exp16.5's cut, the past only).

## Step 1 — what each bridge brings back, no live run (`step1.md`, `step1.jsonl`, 33 min)

What is appended to the query:
- **D**: boyan's 10 D-masks words.
- **N**: boyan's 3 names from the neighbour tasks.
- **BD-k**: the k names whose description (the name, its files' commonest path words, the titles of the past
  tasks it explains best) is nearest by BM25.
- **GD-k**: the same, nearest by granite.
- **GW-10**: the 10 words of the code (12 401, each embedded alone) nearest to the query by granite.

| added | newcomer: lost pointers back | qwen | added words that point to the gold |
|---|---|---|---|
| D | 7.4 % | 5.6 % | 20–24 % |
| N | 1.1 % | 0.7 % | 39–48 % |
| BD-10 | 2.4 % | 2.0 % | 16–20 % |
| GD-10 | 3.8 % | 2.6 % | 21–27 % |
| **GW-10** | **15.6 %** | **13.2 %** | **71–76 %** |

Without the commonest pointers (`test`, `dialect`, `statement`…): GW-10 13.3 % vs D 8.6 % (newcomer), 11.2 %
vs 6.2 % (qwen). The names' descriptions (GD, BD) bring back less than D. granite's words are the project's
own identifiers, often test functions: «flush data to disk, CHECKPOINT» → `duckdb`, `flush`,
`dialect_duckdb`, `test_duckdb_fixtures`; «removing a materialized view on Databricks» →
`drop_materialized_view`, `dropmaterializedviewstatementsegment`.

## Step 2 — in magura's fusion (`step2.md`, `step2.jsonl`; 400 live triangulations, 33 min)

Variants:
- **A**: plain magura.
- **W**: the query + the D-masks words (exp17.9 bm25 — as boyan works now).
- **GW**: the query + granite's 10 code words instead of the D-masks words.
- **D+GW**: both.

boyan's files are the fifth source in W, GW and D+GW; its names were identical to exp17.9's in 200 / 200
queries. The dot-path filter is off, as in exp17.9.

| queries | A | W | GW | D+GW |
|---|---|---|---|---|
| Claude's paraphrases | 119 · 83 | **133** · 83 | 126 · 80 | 132 · 83 |
| qwen's paraphrases | 94 · 63 | 107 · 66 | **112 · 72** | 110 · 70 |

(gold files in the fused top 10 · tasks with ≥ 1)

Per task, better / worse:
- GW vs W: newcomer **4 / 13 (p = 0.049)**, qwen 11 / 5;
- D+GW vs W: 4 / 7, 6 / 4;
- GW vs A: qwen 19 / 3 (p = 0.001).

## What it shows

1. **Bringing back the right words is not the same as finding the right files.** GW-10 brings back twice the
   lost pointers, yet in the fusion it loses to the D-masks words on the newcomer's paraphrases (126 vs 133,
   4 better / 13 worse, p = 0.049).
2. **It helps where the query is poorest.** On qwen's paraphrases GW is the best variant: 112 gold files and
   72 tasks with ≥ 1, against 107 and 66. Those queries are short, vague or copied from the prompt; granite's
   words then add what is not there at all.
3. **Why it loses on good paraphrases** (a reading, not measured): granite's words are long identifiers, many
   of them test functions (`test_pass_duckdb_…`). svitovyd matches them exactly and pulls test files up, and
   simargl's embedding of the query is diluted by them. The D-masks words are short project words that every
   source can use.
4. **Both together (D+GW) ≈ W.** Nothing gained, nothing lost.
5. **For the product:** keep the D-masks words. granite's bridge is worth trying only for poor queries, for
   example when the query has few of the project's own words (exp16.5 counted that share); that rule needs
   its own measurement. The names' descriptions (GD) are not a bridge.
