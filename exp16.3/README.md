# exp16.3 — word2vec on the project's own history as a translator

**Question** (the author's): train word2vec on the task texts of the project itself and let it
guess a masked word of the query — "`*` long identifiers alert", "too `*` identifiers alert", … —
choosing only words that exist in the project (svitovyd's names, gamayun's terms). Does it
translate "too long names should complain" into `alias`, `max_alias_length`, `AL06`?

**Project.** sqlfluff (the exp16.1 clone, `%TEMP%\exp16_plan\sqlfluff`); the task database is a copy
of `C:\Projects\DAnotation\Ummon\STA-2\sqlfluff\units.db` (4 346 tasks, 52 323 commit × file rows).

## First: the task texts were not clean (→ `mokosh clean`)

GitHub, not Jira: no Atlassian markup (1 task with `{code}`), but markdown and templates —
fenced code in 3 913 of 4 346 descriptions, URLs in 3 700, checkboxes in 2 761, HTML in 2 536, and
the pull request template in ~2 700: its lines name `test/fixtures/rules/std_rule_cases`, "rule test
cases", "dialects" — every task would "say" rules and fixtures. Comments are mostly bots (codecov
tables, ```` ```diff ````). Added to mokosh (2026-11-03): `mokosh clean <db>` (also at the end of
`mokosh ingest`) — no knowledge of the project: bot sections ("auto-generated … cubic"), HTML
comments/tags, fenced code, images, URLs, @mentions, #refs, markdown markers out; inline `code` kept
(a person naming an identifier); a line in ≥ 1 % of the tasks (≥ 20) is a template's (2 % kept the
issue template: issues are ~85 of 4 346). Written into `DESCRIPTION_CLEAN` / `COMMENTS_CLEAN` beside
the raw columns (earlier measurements stay valid), the learned template lines into `MOKOSH_META`.
Here: descriptions 5.8 → 1.9 M characters (44 template lines), comments 9.5 → 2.5 M (53).

## Setup (`w2v.py`)

- **A** — each task's words (TITLE + DESCRIPTION_CLEAN; identifiers also split into parts), stop
  words out, ≤ 150 words.
- **B** — the same + the identifiers its commits touched, as `id:<name>` / `id:<part>`: the changed
  files' names and the identifier-like tokens (snake_case, CamelCase, `L066`-like codes) on the +/-
  lines of their DIFF, the task's 100 most frequent. Tasks over 40 files (releases, mass refactors)
  left out (96). Pairs nobody chose — git gives them.
- gensim 4.4 CBOW, 100 dims, a task as a bag of words (3 random orders, window 15), 20 epochs.
- Guesses (`predict_output_word`): **masks** — each query word guessed by the others, summed;
  **whole** — one more word guessed by all. Kept only words of today's code (svitovyd map: defined
  names, their parts, file names; 12 683); B keeps only `id:` words. Top 10.
- Measured on the 14 plain-language tasks of exp16.2: a word of the gold rule among the 10 (its code,
  pre-2.0 code, config keys, group — read from the rule file for the measure only); and the query
  alone vs query + the 10 words given to svitovyd (map) and gamayun (history ontology): the rule
  file in the top 5.

## Results (`results.txt`, 2026-11-03; 7 min on CPU, most of it reading the diffs)

| variant | a gold word in the 10 | svitovyd top 5 | gamayun top 5 |
|---|---|---|---|
| query alone | — | 1/14 | 0/14 |
| A masks | 3/14 | 1/14 | 2/14 |
| A whole | 4/14 | 1/14 | 3/14 |
| B masks | 3/14 | 0/14 | 2/14 |
| B whole | 3/14 | 0/14 | 2/14 |

Found: LT15 "too many blank rows" → `lt15`, `maximum_empty_lines_between_statements` (#1 in every
variant, gamayun #1); ST05 "nested selects" → `subquery`, `st05`, `forbid_subquery_in` (B #1, gamayun
#1); CV13 → `cv13` (#2–#8); CP03 (#5). **AL06 — in none**: "table column name length" →
`table_name`, `column_name`, `max_line_length`; B → test-fixture names.

## What it shows

1. **The parrot repeats only what the history said, and here it said it once.** 33 tasks mention
   alias + length/short/long; exactly one of them changed L066/AL06 — #3384 "New rule L066 for
   enforcing table alias lengths". The other 10 tasks that touched the rule are refactors (mypy,
   type annotations, the rule recoding). One pair in 4 300 is below what word2vec learns (and what
   any statistic over the history can). The concepts people keep talking about translate (LT15,
   ST05: dozens of tasks); a rule written once and never discussed does not — the same limit simargl's
   history index showed (exp16.2: AL06 #3 by luck of that one task's words).
2. **The identifiers of the diffs are noisy.** B's guesses are dominated by test names and fixture
   ids (`test_pass_column_exp_without_alias_if_bracketed`, `testtable`, `segmentgenerator`): a rule's
   commit changes many YAML test cases, and their names outnumber the rule's own. B is not better than
   A on any measure.
3. **An expansion helps gamayun a little, svitovyd not at all** (gamayun 0 → 2–3/14; svitovyd 1 → 0–1):
   the added words are the history's words, which gamayun is built from; to the map they are more
   names to match, mostly the wrong ones.
4. Masks vs whole: no difference worth naming (3 vs 3–4).

Against exp16.2 on the same 14: simargl's two granite indexes together 6/14 (10 slots), the biased
translator (rule docstrings) 10/14. word2vec over the history is below both.

## Next

- **Pairs from the code, unbiased**: a definition and the text attached to it (the docstring under,
  the comment above, the literal beside) over the whole code, with no knowledge of the layout — the
  rule's own docstring "Enforce table alias lengths" is where the words of AL06 are, not the history.
- B with the identifiers weighed (IDF over tasks; source files over tests) — only if the code pairs
  do not cover it.
- The once-touched problem is general: report per task how many history pairs back its gold, to
  separate "the method fails" from "the history has nothing to learn from".
