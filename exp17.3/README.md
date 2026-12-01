# exp17.3 — faceted rubricator: the change tree named by the declared categories

**Question** (the author's, after exp17.2): keep the tree that holds a task's files together (v2, exp17.1 — change
clusters) and take its names from the declared hierarchy (the band tree v3.1, exp17.2): a change node is named by the
declared rubrics its files belong to, across branches (a dialect file in `src` + its fixtures in `test` → "snowflake").

**Method** (`facets.py`, writes exp17.3 and exp17.4; ~1 min): the v2 tree (weights 0.2 / 1 / 1 / 1, spectral embedding,
Ward, ≤ 7 children — the same tree as exp17.1); the band tree v3.1 with thresholds 0.5 / 0.05; each file's declared
categories = the boundary words and identities on its path in the band tree; a change node named by v1's criterion (min
coverage of its children × contrast with its siblings) over those categories — shown as **v2 name ‖ declared categories**.
Measures as exp17.1: (a) the node gathering a slice carries its name, (b) a test task's files (the tree is v2's: median
447), (c) the descent with the labels — **override** (a child whose label the query names wins) or **bonus** (the named
label words add their idf to v2's "where does the word live").

## Results (`results.md`)

- (a) rule groups named 0 / 11, dialects 2 / 28 — as v2's own names.
- (c) all steps right / reached ≤ 50 files with the task (of 97):

| queries | override, raw | override, translated | bonus, raw | bonus, translated | v2 (no labels): raw, translated |
|---|---|---|---|---|---|
| tasks as written | 4 / 4 | 4 / 4 | 14 / 5 | 23 / 11 | 14 / 5, 22 / 10 |
| Claude's paraphrases | 9 / 5 | 8 / 5 | 12 / 7 | 20 / 11 | 12 / 7, 20 / 11 |
| qwen's paraphrases | 7 / 4 | 3 / 1 | 23 / 13 | 23 / 12 | 23 / 13, 23 / 12 |

Top of the tree: `test ‖ fixtures + test` → `support ‖ dialects + fixtures` → `fixtures ‖ dialects + fixtures` →
{ `add ‖ dialects + fixtures` (4 580), `linter ‖ autofix + linter`, `sequence ‖ sequence + create`, `sqlmesh ‖ sqlfluff +
plugins`, `metas ‖ metas + jinja` }; `fix ‖ dialects + fixtures` (447, the code) → { `rules ‖ rules + fixtures`, `core ‖
core + init`, `parser ‖ parser + core`, `sqlfluff ‖ eval + rule`, `utils ‖ utils + init` }; `docs ‖ docs + source`.

## What it shows (exp17.3 and exp17.4 together)

1. **The names read better**: the change nodes now say what they are in the project's words — `fix | rules` (447 files:
   the code — rules, core, parser), `metas | templater`, `sql | exasol`, `athena | athena`, `docs ‖ docs + source`,
   `linter ‖ autofix + linter`; the faceted label shows which declared rubrics a change node spans.
2. **The names do not gather what the tree does not**: (a) is unchanged (dialects 2 / 28, rule groups 0 / 11) — the change
   node that holds a dialect's slice is large and mixed (the change tree does not gather dialects); a name cannot make it purer.
3. **The names do not help the descent**: as an order they hurt — labels hold common words (`test`, `dialects`, `sql`) that
   every query names; as a hint they change nothing (± 1 task). The descent is limited by the tree itself — its top is a chain
   (5 935 → 5 681 → 5 024 → 4 580 files) with small siblings, so every query passes the same giant nodes — and by a
   bag-of-words choice among siblings.
4. Next: balance the top of the change tree (a split must not peel off small groups), and choose among siblings by something
   better than words (an embedding of the node's past tasks; jev `choice` over the node names).

## Rerun on every file (2026-11-04)

The numbers above were computed on 5 935 files: a 300 KB limit (inherited from exp16.4) dropped `src/sqlfluff/dialects/dialect_snowflake.py` and `CHANGELOG.md`, an extension list the docs site's json / ts / vue / css. Rerun on every non-binary tracked file (5 972; `code2w.code_files(all_text=True)`); the earlier results are kept as `results*_5935.md`. The tree is now v2 with exp17.1's new weights; a **no labels** descent on the same tree was added as the baseline (instead of numbers copied from exp17.1). Reached of 100 — no labels / override / bonus, raw: tasks as written 9 / 4 / 9, Claude's 8 / 4 / 8, qwen's 6 / 1 / 6; translated: 11 / 2 / 11, 10 / 0 / 10, 9 / 0 / 9. Labels as a hint change nothing, as an order they hurt — the conclusion holds. (a) dialects named 0 / 28.
