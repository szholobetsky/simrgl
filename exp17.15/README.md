# exp17.15 — GAP: the right place, no file

**Question.** In exp16.5's 100 future tasks, 149 of 687 gold files (22 %) did not exist at the cut. 41 tasks
create at least one, and every one of them also changes an existing file: 8674 CHECKPOINT changes
`dialect_duckdb.py` and creates `test/fixtures/dialects/duckdb/checkpoint.sql` + `.yml`. No search can find a
file that does not exist yet. Can a GAP line propose it — the place, the name, the extension — with no model?

**Method** (`gap.py`, seconds, no model):
- **place**: exp13.2's rules «a changed file → (folder, extension) of the files created with it», learned from
  4 247 past tasks (git log of the cut + the cut's db). They are applied to magura's top 10 files for the query
  (exp17.9, bm25), weight 1 / rank; no gold file is used;
- **name**: from the query — runs of CAPITAL words first (SQL commands), longest first, then every run of 1–3
  content words in the query's order; a name a file of that folder already has is not a gap;
- **scored**: on the 149 created files of the 41 tasks, per kind of query.

## Results (`results.md`, `gaps.jsonl`)

Per created file (149):

| queries | folder hit@1 | folder hit@3 | name hit@5 | name anywhere (candidates) | path hit (3 folders × 5 names) | extension right |
|---|---|---|---|---|---|---|
| tasks as written | 44 % | **87 %** | 4 % | 62 % (577) | 4 % | 94 % |
| Claude's paraphrases | 79 % | **88 %** | 7 % | 9 % (30) | 7 % | 94 % |
| qwen's paraphrases | 50 % | 57 % | 9 % | 17 % (67) | 8 % | 91 % |

Per task (41): the folder of at least one created file is in the top 3 in 34 / 34 / 27 tasks; a created file's
name is in the top 5 in 3 / 5 / 7.

## What it shows

1. **The place is predictable, the name is not.** With a good query, the folder of a created file is among
   three proposed in 87–88 % of the files and 34 of 41 tasks; the extension is right in 91–94 %. This needs no
   model: the project's history (rules) plus magura's files.
2. **Names from the query's words almost never match.** Only 4–9 % are in the top 5. The developers' text holds
   the name somewhere in 62 % of the cases, but among 577 candidates. The real names are the developer's
   choice (`function_compound_body`, `struct_type_field_collate`); a query's word gives it rarely
   (`checkpoint`, rank 3 in 8674).
3. **For the product:** a GAP line should give the place and the naming pattern of the neighbours, not a name:

   ```
   GAP: test/fixtures/dialects/duckdb/<name>.sql + .yml   (a new pair, like set.sql/set.yml, copy.sql/copy.yml)
   ```

   The name is for the model (or the person) that reads the task: it knows what the feature is called.
4. Scoring retrieval on such tasks should drop the created files (or count them apart): 22 % of the gold of
   exp16.5 cannot be retrieved by any method.

## Rescored: a name that says what the task is about (`rescore.py`, `results_rescored.md`)

The author's correction: the name need not be the developer's; it should say what the task is about (if the
task is about CHECKPOINT, `checkpoint` is the right proposal, whatever the developer later calls it). A
proposed name now counts when it shares a word (≥ 3 letters, not a stop word) with the created file's name
(`compound` ↔ `function_compound_body`). "short" = only names of 1–2 words, capital runs first.

| queries | candidates | word shared @1 | @3 | @5 | tasks with a shared word @3 |
|---|---|---|---|---|---|
| tasks as written | short | **49 %** | **68 %** | 77 % | 28 / 41 |
| Claude's paraphrases | all | 25 % | 40 % | 42 % | 23 / 41 |
| qwen's paraphrases | short | 35 % | 50 % | 55 % | 25 / 41 |

(all rows in `results_rescored.md`). So from the developers' text the first proposed name already holds a word of
the real name in half the files, and one of three in two thirds; from a newcomer's paraphrase in a quarter / 40 %.
The metric is lenient (one shared word), but this is what a GAP line should carry:

```
GAP: test/fixtures/dialects/duckdb/checkpoint.sql + .yml   (no "checkpoint" here; neighbours: set.sql/set.yml, copy.sql/copy.yml)
```
