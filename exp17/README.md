# exp17 — a first rubricator of sqlfluff (concepts/RUBRICATOR.md)

**Question.** Can the files of a project be clustered into a tree of named rubrics (≤ 7 children a node),
from what the tools already know — the words (lexical), what changed together (co-change, the task
history), who looks at whom (svitovyd links) — so that (a) the hierarchy the project wrote itself comes
back (rule groups: `AL06.py` + `AL06.yml` under `aliasing`; dialects: `dialect_snowflake.py` + the
Snowflake fixtures) with the right names, and (b) the files a task changes lie in one small node —
better than in the folder tree?

**Data.** exp16.5's cut of sqlfluff: the worktree before the 100 latest tasks (5 935 tracked text files),
the past database (3 450 past tasks ≤ 40 files for co-change), the svitovyd map of the worktree (19 965
import / call / ref links). The 100 latest tasks are future to everything here.

## Method (`rubricator.py`)

- three similarity matrices, each scaled (99th percentile of non-zero = 1) and weighted: lexical — tf-idf
  cosine of the files' words (identifier parts, path words); co-change — 1/(n−1) per pair of a past task of
  n files, cosine-normalised; structural — svitovyd links of kind import / call / ref (not `expr`);
- v0: average linkage on 1 − similarity — **chained** (most pairs are 0): every level was "everything
  minus one or two files" (`results_v0_average.md`);
- v1: a 20-nearest-neighbour graph, its spectral embedding (40 dims), Ward linkage; turned top-down into a
  tree of ≤ 7 children (the largest group split until there are 7), leaves ≤ 25 files;
- a node's name: the term with the best (min over the children of the share of the child's files holding
  it) × (1 − its share in the node's siblings) — RUBRICATOR §4a.
- variants of the view weights lexical / co-change / structural: `all` 1/1/1, `lowlex` 0.2/1/1,
  `nolex` 0/1/1 (`results_<variant>.md`, `tree_<variant>.json`).

## Results (2026-11-04; ~30 s a run on the CPU)

**(a) The project's own hierarchy — not recovered.** The smallest node holding ≥ 80 % of a dialect slice
(dialect file + its fixtures) is a node of thousands of files (purity 0.04–0.05 in every variant; the folder
`test/fixtures/dialects/<d>` holds the fixtures alone at purity 1.00); a rule group slice (`XXnn.py` +
`XXnn*.yml`) — purity 0.02–0.06 (the folders need the repository root: 0.00). No node is named after its
slice. The reason is visible in the tree: **the fixtures cluster by SQL construct, across dialects** —
nodes `role`, `resignal`, `sequence`, `prepare`, `diagnostics`, `show_statement` each hold the fixtures of
one statement in several dialects. Their text says what statement they are; nothing in the text, and
little in the history, says which dialect folder they live in.

**(b) The files of a task — held much more tightly than by folders.** The smallest node holding ≥ 80 % of
a future task's files:

| variant | all 100 tasks: median node size | within ≤ 50 files | tasks with ≥ 2 files (66): median | within ≤ 50 | ≤ 200 | smaller than the folder / larger |
|---|---|---|---|---|---|---|
| folders | 4 557 | 6 | 5 935 (the root) | 2 | 7 | |
| rubricator `all` | **131** | **45** | 959 | **14** | 22 | **52 / 9** |
| rubricator `lowlex` | 169 | 39 | **231** | 12 | **23** | **56 / 10** |
| rubricator `nolex` | 759 | 13 | 1 216 | 6 | 11 | 51 / 15 |
| `all`, files shuffled over the same tree | 3 383 | | | | | |

80 of the 100 tasks change both `src/` and `test/`, so the folder that holds a task is usually the root;
the rubricator puts a task's files in a node of a few dozen to a few hundred files — the vertical slice the
concept predicted (a Rust-parser task in the 16-file node `frame`: `frame.rs`, `helpers.rs`, the README).
The lexical view matters: without it the nodes grow (`nolex`).

**(c) Names — poor.** The upper levels are named by fixture SQL words and generic words (`python`,
`statement`, `foo`, `https`, `table1`); a few lower nodes are named well (`sqlmesh` 25 files, nameability
1.00; `frame`, `lex`, `segments`, `workspace`, `ubuntu` — the CI workflows). The name criterion works where
a node is coherent and its words are identifiers; over SQL fixture text it picks the fixtures' vocabulary.

## A correction (2026-11-04)

The names were first filtered by a hand-written list of words (sqlfluff, select, table, column, fixtures, …) —
project knowledge in the method; removed, with no frequency filter in its place (exp17.1 README: such a filter
would hide `snowflake`, `fix`, `fixtures`). Names now come from the criterion alone; the tree and every number
above are unchanged (the list touched only names) — the root is now `sql`, its test-data branch `fixtures`.

## What it shows

1. **Two hierarchies, not one.** The hierarchy the project *declared* (folders, rule groups, dialects) and
   the one its *changes* follow are different: a task touches a feature across code and tests (and the
   fixtures of one statement across dialects); the rubricator from co-change + words + links finds the
   second one, folders keep the first. For finding a task's files the second is what matters (b); for
   naming, the first has the names (a, c).
2. **A rubricator is worth building** — the task-coherence gain is large and leak-free (the tasks are after
   everything the tree was built from): 52 of 66 multi-file tasks lie in a smaller node than any folder that
   holds them.
3. **What to change** (v2): names from identifiers and path words of the node and from the past tasks that
   changed it, not from file text (fixtures are SQL); the declared hierarchy as a prior (folders / rule codes
   / dialect names as extra views or as name candidates) so the tree keeps `snowflake` where the slice is
   real; weights tuned on task coherence (here `lowlex` is best on multi-file tasks, `all` on all tasks);
   then the descent of exp16.5's queries through the tree (RUBRICATOR §6).

## Rerun on every file (2026-11-04)

The numbers above were computed on 5 935 files: a 300 KB limit (inherited from exp16.4) dropped `src/sqlfluff/dialects/dialect_snowflake.py` and `CHANGELOG.md`, an extension list the docs site's json / ts / vue / css. Rerun on every non-binary tracked file (5 972; `code2w.code_files(all_text=True)`); the earlier results are kept as `results*_5935.md`. Multi-file test tasks: 69 (was 66). `lowlex`: median smallest node 282 (was 231), 60 / 9 smaller than the folder (was 56 / 10); `all`: 1 796 (was 959) — the conclusion holds (task files far tighter than in folders, 5 972 = the root), the best variant is `lowlex`. Slices still not gathered (dialects purity 0.04).
