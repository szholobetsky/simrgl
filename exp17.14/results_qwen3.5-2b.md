# exp17.14 — which goes first, boyan or magura (5 newcomer paraphrases)

Gold files in the final top 10 (sum of 15) · tasks with ≥ 1 (of 5)

| model | magura alone | flow alone | B→M (walk, then magura with its words) | M→B (magura, then the walk from its files) |
|---|---|---|---|---|
| qwen3.5:2b | 7 / 15 · 4 | 1 / 15 · 1 | 7 / 15 · 4 | 7 / 15 · 4 |

## Per task

- **qwen3.5:2b · 8659** magura 1 · flow 0 · B→M 1 · M→B 1 of 3 — B→M path: duckdb duck put -> test_fail_missing_clause test_pass_duckdb_single_key_unpivot_output_aliases test_pass_redshift_array_unnest; M→B path: createfunctionstatementsegment dialect unordered -> src sqlfluff dialects
- **qwen3.5:2b · 8513** magura 3 · flow 0 · B→M 3 · M→B 3 of 4 — B→M path: (none); M→B path: (none)
- **qwen3.5:2b · 8658** magura 1 · flow 0 · B→M 1 · M→B 1 of 4 — B→M path: (none); M→B path: (none)
- **qwen3.5:2b · 8647** magura 0 · flow 0 · B→M 0 · M→B 0 of 2 — B→M path: query starts select -> test_fail_select_distinct_star; M→B path: (none)
- **qwen3.5:2b · 8617** magura 2 · flow 1 · B→M 2 · M→B 2 of 2 — B→M path: long comment end -> test_fail_line_too_long_with_comments_1 -> test_fail_line_too_long_with_comments_1_no_newline piece repeating -> test_for_loop_repeating_elements_starts_with_literal test_for_loop_starting_with_templated_piece foo_table; M→B path: lt05 reindent -> compensation desired following
