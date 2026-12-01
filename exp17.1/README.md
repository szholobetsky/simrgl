# exp17.1 — rubricator v2 of sqlfluff

**Question.** exp17 (v1) held a task's files in far smaller nodes than folders but did not gather the
hierarchy the project named (dialects, rule groups) and named its upper nodes badly. v2 adds a fourth,
"declared" view (path words), takes names from identifiers / path words / past task titles, chooses the
view weights on validation tasks, and adds the use itself: a query descending the tree.

**Data.** exp16.5's cut (5 935 files, the past database, the svitovyd map). Validation: the 100 latest
past tasks (before the cut), left out of the co-change view while choosing the weights. Test: exp16.5's
100 tasks after the cut, with their three kinds of query.

## Method (`rubricator2.py`, 190 s on the CPU)

- views: lexical (tf-idf of the file text), co-change (past tasks), structural (svitovyd import/call/ref),
  **declared** (tf-idf of the path words: folder names, file-name parts; words in > 30 % of paths left out);
- 12 weight combinations, each a tree (kNN graph → spectral embedding → Ward → ≤ 7 children, leaves ≤ 25
  files), scored on validation by the mean log2 size of the smallest node holding ≥ 80 % of a task's files;
- names: the min-coverage × sibling-contrast criterion over the node's identifiers (svitovyd `defines` and
  parts), path words and past task titles — **no stop list** (see below);
- descent: at each level the child that receives the largest idf-weighted share of the query words' files in
  the parent ("where does the word live"); right step = the chosen child holds the most of the task's files;
  the folder tree is descended the same way.
- `tree.html` — the tree, unfolded by clicking; `tree.json` — the nodes (preorder, with depth);
  `../exp17/tree_viewer.py` opens either as a collapsible desktop tree.

## Results (`results.md`)

**Weights** (validation): lexical 0.2 / co-change 1 / structural 1 / declared 1 is best (mean log2 size 9.39;
the worst, all lexical and no structure, 10.24) — the declared view helps, the lexical one is better small.

**(a) The project's own slices — still not gathered**: dialect slices purity 0.11 (v1 0.04; folders 1.00 for
the fixtures alone), rule groups 0.03; named after the slice 2 of 39.

**(b) A test task's files** (66 tasks with ≥ 2 files at the cut):

| tree | median smallest node | within ≤ 50 | within ≤ 200 | smaller than the folder / larger |
|---|---|---|---|---|
| folders | 5 935 (the root) | 2 | 7 | |
| rubricator v1 (exp17) | 959 | 14 | 22 | 52 / 9 |
| **rubricator v2** | **447** | **16** | **24** | **58 / 8** |

**(c) Descent of the queries** (97 tasks with a file at the cut). The trees differ in depth, so "mean right
steps" compares within a tree only; "all steps right" and "reached" compare across trees.

| queries | rubricator: all steps right | reached ≤ 50 files with the task | folders: all steps right | reached |
|---|---|---|---|---|
| tasks as written, raw | 14 | 5 | 11 | 8 |
| tasks as written, translated | **22** | 10 | 13 | 10 |
| Claude's paraphrases, raw | 12 | 7 | 10 | 5 |
| Claude's paraphrases, translated | 20 | **11** | 22 | 10 |
| qwen's paraphrases, raw | 23 | **13** | 14 | 8 |
| qwen's paraphrases, translated | 23 | 12 | 17 | 9 |

(the first descent — score = the share of the child's own files holding the word — favoured tiny children,
a single README at the root won every time: 0–5 of 97; replaced by the share of the word's files.)

## A correction (2026-11-04): no stop list

The first run of v2 filtered names and queries with a hand-written list (fix, add, dialect, rule, fixture,
statement, segment, grammar…, and v1's sqlfluff, select, table, fixtures…) — knowledge of sqlfluff put into the
method, not something that carries to another project; the author caught it. A frequency filter in its place
would be no better: the words in > 5 % of past task titles are add, create, dialect, **fix**, **postgres**,
**snowflake**, sql, support, table, **tsql** — it would hide the dialect names and `fix` (sqlfluff's second
command beside `lint`); "fixtures" (in 89 % of the paths) is the best name of the test-data branch one level up.
So no filter: a word common to all the siblings gets no contrast and is not a name *there*, the criterion is
level-aware; queries are weighed by idf. The numbers above are of the run without any list; the tree, the
weights and (a)–(b) are unchanged (the list touched only names and query words), the descent moved by 1–3 tasks.

## What it shows

1. v2 holds a task's files tighter than v1 (median 447 vs 959; 58 of 66 smaller than any folder).
2. **Descent works only a little**: at best 12 of 97 queries end in a node of ≤ 50 files holding the task —
   slightly above the folders (8–10), and the D-masks translation helps the descent too (14 → 23 all steps
   right on the developers' tasks). A bag-of-words choice among siblings is weak: a node is described by all
   its files' words, the query by a few.
3. The declared hierarchy and good upper names still do not come from these views: a slice the project named
   (a dialect) is a folder fact more than a change fact. The rubricator finds the hierarchy of change; to keep
   the names, the next version should take the declared tree as the upper levels (folders / rule codes as given)
   and let the change hierarchy split and re-join below — a hybrid, rather than one more weight.

## Keyness and bands (`keyness.py`, `keyness.md`, `bands.md`)

- **Keyness against other projects** (G², sonarqube + flink maps as "the world"): the most key words of `src/` are sqlfluff,
  dialect(s), rules / rule, segment, keywords, grammar, linter — validate (#174) and check (#72) are general code words, not
  this project's; "rule" only moderately key (SonarQube is a rule engine too: the reference decides).
- **Bands without a reference** (the author's proposal): a word's share of a scope's files — > 0.5 the scope itself,
  0.1–0.5 its main entities. Applied to `src/sqlfluff/rules/` the entity band is exactly the rule groups (layout, convention,
  structure, aliasing, references, ambiguous) — what the clustering did not gather; the share of past task titles holding a
  word tells domain entities (dialect, statement, rule, segment) from the language's machinery (eval, init, get, logger).
  Written into `concepts/RUBRICATOR.md` §4c with what can be built on it (v3: split by the bands).

## Next

- Hybrid tree: the declared levels on top, the clustered ones below; vertical slices attached across folders.
- Descent by a better chooser: embedding of the node's past tasks (simargl-like) or jev `choice` with the
  node names; measure against magura's direct search (exp16.5) on the same queries.

## Rerun on every file (2026-11-04)

The numbers above were computed on 5 935 files: a 300 KB limit (inherited from exp16.4) dropped `src/sqlfluff/dialects/dialect_snowflake.py` and `CHANGELOG.md`, an extension list the docs site's json / ts / vue / css. Rerun on every non-binary tracked file (5 972; `code2w.code_files(all_text=True)`); the earlier results are kept as `results*_5935.md`. Validation now chose weights **0.2 / 1 / 0 / 0** (lexical 0.2, co-change 1, no structural, no declared; was 0.2 / 1 / 1 / 1). (b) median smallest node **339** (was 447), within ≤ 50: 19, 62 / 69 smaller than the folder. (a) dialects purity 0.05, 0 named. (c) reached ≤ 50 files with the task, of 100: tasks as written 9 raw / 11 translated (folders 3 / 4); Claude's paraphrases 8 / 10 (folders 2 / 5); qwen's 6 / 9 (folders 2 / 3) — the rubricator above the folders in every row.
