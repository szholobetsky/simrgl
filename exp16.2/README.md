# exp16.2 — a translator from the task's language to the project's

**Question.** exp16.1 showed that every search tool of the pantheon finds the right files only when the
task already holds the project's key word: "alias" leads straight to the aliasing rules, "AL06" is the
answer itself. A person new to a project does not know these words. Can the project itself translate
"table column name length" into "alias" — with no task history, no LLM call?

**Idea** (the author's): a small model answers not the question it is asked but the nearest question of
its training set. Here that is wanted: a *parrot of the project* — asked "table column name length", it
repeats the nearest thing it learned, `max_alias_length`. Its training set comes from the project itself:
what the authors of the code wrote next to the names.

**Project.** sqlfluff 4.4.0 (commit a776b314e), the clone of exp16.1 (`%TEMP%\exp16_plan\sqlfluff`).

> **Caveat — the pairs are biased; the result is inflated.** The extractors below were written for
> sqlfluff's known layout (`rules/*/XXnn.py` → `Rule_*` docstring, `name`, `config_keywords`;
> `rules/*/__init__.py` → `"definition"`): knowledge of where the answer lives, gained in exp15 /
> exp16.1, built into the training set. On another project they find nothing, and here the set is
> almost exactly the set of answers (79 rules among 79 candidates). The numbers below show what a parrot
> does *given* the right corpus, not that the corpus can be found without knowing the project. An honest
> version needs pairs any project has without knowing its layout — a definition and the text attached to
> it (a comment above, a docstring below, a literal beside), over the whole code.

## The pairs (`pairs.json`, 115)

- **79 rules**: the first paragraph of a rule class's docstring → `Rule_XXnn`, `XXnn`, its `name`, its
  `config_keywords` ("Enforce table alias lengths in from clauses and join conditions." →
  `Rule_AL06 AL06 aliasing.length min_alias_length max_alias_length`).
- **36 options**: the `"definition"` of a config option in a rule group's `__init__.py` → the key
  ("The maximum length of an alias to allow without raising a violation." → `max_alias_length`), and
  through `config_keywords` the rules that read it.

## Three translators (`translator.py`)

- **bm25** — FTS5 BM25 (porter) over the 115 descriptions.
- **emb** — granite-embedding:30m (Ollama, CPU) over the same descriptions: a small *general* model —
  it knows that a row is a line, a dollar sign a special character — that can only answer with the
  project's pairs.
- **rrf** — both fused (reciprocal rank fusion, k = 60).

Measure: the gold rule's place among the rules the answer names. Tasks: the 12 plain-language tasks of
`exp16.1/bridge` (written without the rule's code, name or description words) and two AL06 tasks
without "alias".

## Results (`results.txt`, 2026-11-02)

| gold | bm25 | emb | rrf | task |
|---|---|---|---|---|
| CP03 | #13 | #17 | #11 | make sure built-in sql calls like sum and count are written in the same letter case |
| LT05 | – | **#4** | #17 | complain when a sql statement goes past 100 characters on one row |
| CV01 | #2 | **#1** | #2 | pick one way to write the inequality operator and stick to it |
| RF04 | #5 | #13 | #5 | a column named select or order should be flagged |
| AM08 | – | #32 | #41 | warn about tables listed with commas in the from clause and no condition between them |
| LT12 | #1 | #1 | #1 | files should end with exactly one empty line at the bottom |
| ST03 | – | #68 | #68 | a with block that nothing reads from should be reported |
| AL06 | #2 | #2 | #1 | short names given to tables in from must be at least 3 letters |
| RF05 | – | **#1** | #14 | forbid dollar and hash signs in column names |
| ST05 | #12 | **#5** | #7 | nested selects inside from should be moved out |
| LT15 | #1 | #1 | #1 | too many blank rows in a row between statements |
| CV13 | #1 | #1 | #1 | the last select of a model should not use star |
| AL06 | #2 | **#1** | #2 | table column name length |
| AL06 | #2 | #2 | #2 | change identifier length |

Gold rule in the top 5: **bm25 8/14, emb 10/14, rrf 8/14**. Embedding the 115 descriptions: 21.6 s on CPU,
once; a query ~1–2 s.

Against the tools of exp16.1/bridge on the same 12 tasks (the rule *file* in the top 5): BM25 over the
whole code 2/12, magura 1/12, gamayun compass 0/12. The translator: bm25 6/12, **emb 8/12**, rrf 6/12.
Not quite the same game — the translator ranks 79 rules, the tools rank ~1 000 files — but that is the
point: it searches only the part of the project written in the user's language and answers with names.

## What it shows

1. **"table column name length" → `AL06`, `aliasing.length`, `max_alias_length`** — the translation asked
   for, with no history and no LLM: the rule's own description says "table alias lengths".
2. **The small general model is the better parrot** (10/14 vs 8/14): it bridges what the project's words do
   not — "row" → `LT05` (Line is too long), "dollar and hash signs" → `RF05` (special characters),
   "nested selects" → `ST05` (subqueries). BM25 cannot: those words are not in the descriptions.
3. **RRF hurts here** (8/14): BM25 returns only the descriptions with a common word; a pair the embedding
   ranks first but BM25 never names gets half the score — `RF05` falls from #1 to #14, `LT05` from #4 to
   #17. The same flaw as in magura's fusion (a single source's find buried); take the better translator,
   or fuse with BM25 only as a tie-breaker.
4. **Still missed**: `ST03` "a with block that nothing reads from" (unused CTE: "with block" ≠ "CTE" even
   for the embedding), `AM08` (implicit cross join), `CP03` (capitalisation: "letter case" ranked far).
   Domain synonyms a general 30m model does not hold; candidates: a glossary, or a bedding that names them.

## simargl alone: past tasks as the parrot's pairs (`simargl_alone.py`, `simargl_alone.txt`)

No pairs chosen by hand: the training set is the task history (a past task's text → the files its
commits changed), searched by meaning (`simargl search --mode task`: the nearest past tasks → their
files); beside it simargl's embedding of the code files (`--mode file`). The gold rule file counts also
under its pre-2.0 path (`rules/L066.py` for AL06, from the rule's `aliases`) — the history knows the old
names. Top 50 per query; 553 s for 42 queries on CPU (each call loads the index again).

| gold | past tasks, granite-embedding:30m | past tasks, bge-large | code files, granite-embedding:30m | task |
|---|---|---|---|---|
| CP03 | – | #48 | – | built-in sql calls … same letter case |
| LT05 | #26 | #34 | – | statement goes past 100 characters on one row |
| CV01 | – | – | **#1** | inequality operator |
| RF04 | – | – | – | a column named select or order |
| AM08 | – | – | – | tables listed with commas … no condition |
| LT12 | #15 | #27 | **#5** | end with exactly one empty line |
| ST03 | – | – | – | a with block that nothing reads from |
| AL06 | #9 | – | – | short names given to tables … at least 3 letters |
| RF05 | #41 | – | – | dollar and hash signs in column names |
| ST05 | #30 | – | #7 | nested selects inside from |
| LT15 | **#2** | – | **#1** | too many blank rows |
| CV13 | **#2** | – | **#2** | the last select of a model … star |
| AL06 | **#3** | – | – | table column name length |
| AL06 | #14 | – | **#5** | change identifier length |

Gold in the top 5: **past tasks (granite) 3/14, past tasks (bge-large) 0/14, code files 5/14**; the two
granite indexes together 6/14 (they find different tasks: history — "table column name length" → AL06 #3;
code — the inequality operator, the trailing newline).

- **History does translate**, weakly: "table column name length" → AL06 (#3) through past tasks about alias
  length — the translation asked for, from pairs nobody chose. But mostly the gold is far (#9–#41): the
  nearest past tasks changed many files, and the rule file is one of them.
- **bge-large on the history found nothing** in the top 5 — to look at (its index may cover another range
  of tasks, or other units); not the model's size alone.
- **Code embedding (5/14) beats the history (3/14)** here; neither comes near the biased translator above
  (10/14) — the gap is what knowing where the answer lives was worth.

## Next

- **A file document in the task language** (the author's idea): to each file add the texts of the past
  tasks that changed it (doc2query from the real history, renames followed: `L066.py` → `AL06.py`) — one
  index where a file is found by its name, its content and the words of the people who changed it.
  Measure on the same 14 tasks.

- The translator as a step before the search: task → the project's names (top 3 rules, their keys) →
  `git grep` / the second hop of exp16.1 (the names a found file defines) → `/smartread` → the bedding.
- More pairs from the code (function docstrings, error messages, docs headings) — the parrot answers only
  with what is in its set; the rule descriptions cover rules, not the core.
- The same on another project (sonar, flink) and with task history pairs (task title → changed names).
