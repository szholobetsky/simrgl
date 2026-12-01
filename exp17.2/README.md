# exp17.2 — rubricator v3: split by the bands of a word's share

**Question** (the author's proposal, RUBRICATOR §4c): build the tree top-down from the bands of a word's
share of a node's files — > 0.5 the node's identity (its name), 0.1–0.5 its main entities (the boundaries
between its children) — instead of clustering first and naming after (v1, v2). Do the names and the
project's own hierarchy come back, and does the tree still hold a task's files together?

**Data, measures**: as exp17.1 — exp16.5's cut of sqlfluff (5 935 files), (a) the slices the project named
(a dialect = dialect file + fixtures; a rule group = rule files + their test cases), (b) the smallest node
holding ≥ 80 % of a test task's files (66 tasks with ≥ 2 files), (c) the descent of exp16.5's queries.
No word list of any kind.

## Method (`rubricator3.py`, ~2.5 min)

- words of a file: path words without the extension + the names it defines (svitovyd map); a node's
  identity = words in > HI of its files (not an ancestor's), entities = words in LO–HI;
- children chosen for mutual exclusivity (files × (1 − overlap with the other candidates)), ≤ 7, the rest a
  child "(other)" re-banded; a node the bands cannot split is split by v2's change clusters (hybrid);
- **v3** — boundaries from all the band words (`results_v3_bands.md`, `tree_v3_bands.json`);
- **v3.1** — first an **identity (ecotone) split**: the files *without* the node's strongest new identity word are
  another child (the author's forest / field: "test" at the root parts the test data from the code); boundaries
  from the **path words only** (where the project put the file; defined names kept for names and descent)
  (`results.md`, `tree.json`, `tree.html`);
- thresholds (HI, LO) = (0.5, 0.1) — the author's — and (0.5, 0.05), (0.3, 0.1).

## Results

| tree | (a) dialects purity / named | (a) rule groups purity | (b) median smallest node | (b) within ≤ 50 | (b) smaller than folder / larger | (c) best "reached" of 97 |
|---|---|---|---|---|---|---|
| folders | 1.00 (fixtures only) | 0.00 | 5 935 | 2 | | 8–10 |
| v2 (exp17.1, change clusters) | 0.11 / 2 | 0.03 | **447** | **16** | **58 / 8** | **13** |
| v3, 0.5 / 0.1 | 0.03 / 0 | 0.00 | 5 935 | 5 | 22 / 15 | 3 |
| v3.1, 0.5 / 0.1 | 0.07 / 1 | 0.00 | 5 935 | 10 | 17 / 7 | 4 |
| **v3.1, 0.5 / 0.05** | **0.34 / 9** | 0.00 | 5 935 | 10 | 13 / 5 | 5 |
| v3.1, 0.3 / 0.1 | 0.07 / 1 | 0.00 | 5 935 | 10 | 16 / 7 | 4 |

- **v3** (bands over everything): the root of the repository is 90 % fixtures, so its 0.1–0.5 band is the fixtures'
  content — SQL statements (`select`, `create`, `table`, `ansi`) and YAML service fields (`file`, `hash`); the tree
  split the fixtures by statement and the code dissolved.
- **v3.1**: the top is meaningful — `test` | the rest (src, docs, plugins), `test` → `fixtures` → `dialects`, the rest →
  `src` → `sqlfluff` | `sqlfluffrs`, `docsv`, `github`; with LO = 0.05 the dialects come back with their names (9 of
  28 named, purity 0.34 — the fixtures part; the dialect file lies in the `src` branch).
- **But a task's files are torn apart**: the first boundary (test | code) separates exactly what 80 of the 100 tasks
  change together; the median smallest node is the repository root again, the rule-group slices (rule in `src`,
  its cases in `test`) cannot be gathered at all, and the descent falls below v2.

## What it shows

1. **The bands name and the declared hierarchy comes back where a scope is one population** (`src/sqlfluff/rules/`
   → the rule groups; the dialect folders → the dialects); at the root the scope is two populations (test data,
   code) and the bands describe the larger one — the ecotone split fixes the top.
2. **Two hierarchies cannot be one tree.** The declared one (where the project put the files, what it called them)
   and the change one (what a task changes together: code + its fixtures + config) cross each other at the very top.
   A tree that follows the first tears every vertical slice; a tree that follows the second (v2) holds the slices
   but has no names. exp17 → 17.2 measured both sides of it.
3. **So the rubricator is two facets, linked**: the change tree for finding (v2), the band tree for naming and
   orientation (v3.1), and a node of the change tree described by the band entities of its files across the
   declared branches — e.g. a change node = {`dialects/snowflake` fixtures, `dialect_snowflake.py`} named
   "snowflake: dialect + fixtures". The descent then goes by names (band facet) into a change node (facet two).

## Next

- Faceted rubricator: v2's change tree, each node named by the band identities/entities of its files in the
  declared tree (the identity words its files share across branches); descent by those names.
- Sensitivity: LO = 0.05 recovers the dialects (9 / 28) where 0.1 does not (1 / 28) — the author's 0.1 is right for a
  scope like `src/`, too coarse for 28 sibling dialects of ~3 % each: LO may need to follow the number of siblings.

## Rerun on every file (2026-11-04)

The numbers above were computed on 5 935 files: a 300 KB limit (inherited from exp16.4) dropped `src/sqlfluff/dialects/dialect_snowflake.py` and `CHANGELOG.md`, an extension list the docs site's json / ts / vue / css. Rerun on every non-binary tracked file (5 972; `code2w.code_files(all_text=True)`); the earlier results are kept as `results*_5935.md`. 17.2 now reads exp17.1's chosen weights for its cluster fallback (0.2 / 1 / 0 / 0). v3.1 with 0.5 / 0.05: dialects purity 0.34, named 9 / 28 (unchanged); the test tasks' files still torn (median smallest node = the root, 5 972). The conclusion holds.
