# exp17.14 — which goes first, boyan or magura (5 newcomer paraphrases)

Gold files in the final top 10 (sum of 15) · tasks with ≥ 1 (of 5)

| model | magura alone | flow alone | B→M (walk, then magura with its words) | M→B (magura, then the walk from its files) |
|---|---|---|---|---|
| granite4.1:3b | 7 / 15 · 4 | 4 / 15 · 3 | 8 / 15 · 5 | 7 / 15 · 4 |
| ministral-3:3b | 7 / 15 · 4 | 2 / 15 · 2 | 7 / 15 · 4 | 7 / 15 · 4 |

## Per task

- **granite4.1:3b · 8659** magura 1 · flow 0 · B→M 1 · M→B 1 of 3 — B→M path: (none); M→B path: (none)
- **granite4.1:3b · 8513** magura 3 · flow 0 · B→M 3 · M→B 3 of 4 — B→M path: (none); M→B path: databricks sparksql -> test_pass_redshift_array_unnest test_pass_redshift_object_unpivot
- **granite4.1:3b · 8658** magura 1 · flow 1 · B→M 1 · M→B 1 of 4 — B→M path: conflict another checker -> get_violations; M→B path: (none)
- **granite4.1:3b · 8647** magura 0 · flow 1 · B→M 1 · M→B 0 of 2 — B→M path: distinct top comment -> comments; M→B path: (none)
- **granite4.1:3b · 8617** magura 2 · flow 2 · B→M 2 · M→B 2 of 2 — B→M path: long comment template -> test_fail_line_too_long_with_comments_1; M→B path: rebreak linter -> lint_line_length
- **ministral-3:3b · 8659** magura 1 · flow 0 · B→M 1 · M→B 1 of 3 — B→M path: duckdb put small -> test_fail_missing_clause test_pass_duckdb_single_key_unpivot_output_aliases -> test_fail_missing_clause_and_stmt_subquery -> cv12 yml; M→B path: (none)
- **ministral-3:3b · 8513** magura 3 · flow 0 · B→M 3 · M→B 3 of 4 — B→M path: joinclausesegment expectation primitivetypesegment; M→B path: dialect view keywords (DONE)
- **ministral-3:3b · 8658** magura 1 · flow 1 · B→M 1 · M→B 1 of 4 — B→M path: upsert conflict; M→B path: conflict merge (DONE)
- **ministral-3:3b · 8647** magura 0 · flow 0 · B→M 0 · M→B 0 of 2 — B→M path: select distinct top -> test_fail_select_distinct_star; M→B path: merge dialect -> priority_keyword_merge (DONE)
- **ministral-3:3b · 8617** magura 2 · flow 1 · B→M 2 · M→B 2 of 2 — B→M path: reindent block_comment templatesegment -> _fix_long_line_with_comment; M→B path: reindent untaken warn (DONE)
