# exp17.13 v2 — /flow boyan with small models (5 newcomer paraphrases each)

| model | gold in the final files | gold in any files reached | tasks with ≥ 1 gold reached | confirmed (DONE) | right when confirmed | model calls | seconds |
|---|---|---|---|---|---|---|---|
| gemma3:1b | 1 / 15 | 1 / 15 | 1 / 5 | 3 / 5 | 1 / 3 | 3.0 | 22 |
| qwen3:1.7b | 3 / 15 | 3 / 15 | 3 / 5 | 1 / 5 | 0 / 1 | 5.4 | 38 |
| qwen2.5-coder:3b-instruct | 4 / 15 | 4 / 15 | 3 / 5 | 3 / 5 | 3 / 3 | 1.6 | 18 |
| magura fused top 10 (exp17.9) | 7 / 15 | | 4 / 5 | | | | |

## Paths

- **gemma3:1b · 8659** — (none) · final 0/3, reached 0/3 · the model chose none of the words shown
- **gemma3:1b · 8513** — streaming view -> stream createfunctionstatementsegment · final 0/4, reached 0/4 · stopped after 6 steps
- **gemma3:1b · 8658** — conflict · final 1/4, reached 1/4 · DONE
- **gemma3:1b · 8647** — reindent top comment · final 0/2, reached 0/2 · DONE
- **gemma3:1b · 8617** — fix file comments · final 0/2, reached 0/2 · DONE
- **qwen3:1.7b · 8659** — subquery right side -> test_fail_subquery_right_join test_fail_later_table_first_right test_fail_missing_clause_and_stmt_subquery · final 0/3, reached 0/3 · DONE
- **qwen3:1.7b · 8513** — view flow materialized -> createviewstatementsegment flowreferencesegment applychangesintostatementsegment · final 1/4, reached 1/4 · stopped after 6 steps
- **qwen3:1.7b · 8658** — different conflicts several -> conflict -> yml conflictclausesegment test_fail_postgres_on_conflict_returning -> test fixtures rules · final 1/4, reached 1/4 · stopped after 6 steps
- **qwen3:1.7b · 8647** — query starts top -> test_fail_select_distinct_star test_fail_select_star_no_from test_fail_select_star_with_group_by -> cv13 yml -> test plugins sqlfluff · final 0/2, reached 0/2 · stopped after 6 steps
- **qwen3:1.7b · 8617** — long comment end -> test_long_jinja_comment test_long_jinja_comment_ignore test_block_comment_single_line_noqa · final 1/2, reached 1/2 · stopped after 6 steps
- **qwen2.5-coder:3b-instruct · 8659** — comprehension install sampling · final 1/3, reached 1/3 · DONE
- **qwen2.5-coder:3b-instruct · 8513** — joinclausesegment expectation silver · final 2/4, reached 2/4 · DONE
- **qwen2.5-coder:3b-instruct · 8658** — sqlite insert conflict · final 1/4, reached 1/4 · DONE
- **qwen2.5-coder:3b-instruct · 8647** — (none) · final 0/2, reached 0/2 · the model chose none of the words shown
- **qwen2.5-coder:3b-instruct · 8617** — (none) · final 0/2, reached 0/2 · the model chose none of the words shown
