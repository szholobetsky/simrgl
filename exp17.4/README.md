# exp17.4 — hybrid: the change tree, each branch with its band word ("v2 name | band word")

**Question** (the author's): build the tree as v2 (change clusters), then for each branch find its word by the band
method — the identity of the branch's own files — and show both: **v2 name | band word** (the author's example
"mysql | templater").

**Method** (`../exp17.3/facets.py`): the same v2 tree as exp17.3; the band word of a branch = the word held by > 0.5 of its
files (path words without extension + defined names) that was not an identity of a change ancestor ("—" if none).
Measures and descent modes (override / bonus) as exp17.3.

## Results (`results.md`)

- (a) rule groups named 0 / 11, dialects 2 / 28.
- (c) all steps right / reached ≤ 50 files with the task (of 97):

| queries | override, raw | override, translated | bonus, raw | bonus, translated | v2 (no labels): raw, translated |
|---|---|---|---|---|---|
| tasks as written | 4 / 2 | 5 / 3 | 15 / 5 | 23 / 11 | 14 / 5, 22 / 10 |
| Claude's paraphrases | 11 / 4 | 13 / 5 | 12 / 7 | 20 / 11 | 12 / 7, 20 / 11 |
| qwen's paraphrases | 7 / 3 | 6 / 2 | 22 / 12 | 23 / 12 | 23 / 13, 23 / 12 |

Top of the tree: `test | test` → `support | —` → `fixtures | —` → { `add | —` (4 580), `linter | linter`, `sql | exasol`,
`sequence | sequence`, `sqlmesh | sqlmesh`, `metas | templater` }; `fix | rules` (447: the code) → { `rules | rule`,
`yml | rule`, `core | core`, `parser | core`, `sqlfluff | sqlfluff`, `utils | utils` }; `docs | docs`; `athena | athena`.

## What it shows

As exp17.3 (see its README): the second word makes a branch readable (`metas | templater`, `fix | rules`), `—` marks a
branch with no word in more than half of its files (a mixed node — itself a signal); the names gather nothing new and do
not move the descent — the tree's chain-like top and the bag-of-words choice are the limit, not the names.

## Rerun on every file (2026-11-04)

The numbers above were computed on 5 935 files: a 300 KB limit (inherited from exp16.4) dropped `src/sqlfluff/dialects/dialect_snowflake.py` and `CHANGELOG.md`, an extension list the docs site's json / ts / vue / css. Rerun on every non-binary tracked file (5 972; `code2w.code_files(all_text=True)`); the earlier results are kept as `results*_5935.md`. Same tree and baseline as exp17.3. Reached of 100 — no labels / override / bonus, raw: tasks as written 9 / 7 / 9, Claude's 8 / 5 / 8, qwen's 6 / 0 / 6; translated: 11 / 7 / 11, 10 / 7 / 10, 9 / 2 / 10. The conclusion holds.
