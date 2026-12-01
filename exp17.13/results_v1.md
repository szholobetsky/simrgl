# exp17.13 — /flow boyan with small models (5 newcomer paraphrases each)

| model | gold in the final files | gold in any files reached | tasks with ≥ 1 gold reached | confirmed (DONE) | right when confirmed | model calls | seconds |
|---|---|---|---|---|---|---|---|
| gemma3:1b | 2 / 15 | 2 / 15 | 2 / 5 | 5 / 5 | 2 / 5 | 2.4 | 21 |
| qwen3:1.7b | 2 / 15 | 2 / 15 | 2 / 5 | 0 / 5 | 0 / 0 | 6.0 | 42 |
| qwen2.5-coder:3b-instruct | 1 / 15 | 1 / 15 | 1 / 5 | 3 / 5 | 1 / 3 | 2.2 | 21 |
| magura fused top 10 (exp17.9) | 7 / 15 | | 4 / 5 | | | | |

## Paths

- **gemma3:1b · 8659** — comprehension right · final 1/3, reached 1/3 · DONE
- **gemma3:1b · 8513** — working pipeline · final 0/4, reached 0/4 · DONE
- **gemma3:1b · 8658** — conflict · final 1/4, reached 1/4 · DONE
- **gemma3:1b · 8647** — correction · final 0/2, reached 0/2 · DONE
- **gemma3:1b · 8617** — tags · final 0/2, reached 0/2 · DONE
- **qwen3:1.7b · 8659** — createfunctionstatementsegment such queries -> accessstatementsegment aggregateorderbyclause asaliasoperatorsegment · final 0/3, reached 0/3 · stopped after 6 steps
- **qwen3:1.7b · 8513** — view flow materialized -> createviewstatementsegment flowreferencesegment applychangesintostatementsegment -> createdatabricksfunctionstatementsegment createflowstatementsegment -> flowreferencesegment applychangesintostatementsegment -> altercatalogstatementsegment createflowstatementsegment -> flowreferencesegment applychangesintostatementsegment · final 1/4, reached 1/4 · stopped after 6 steps
- **qwen3:1.7b · 8658** — several different stops -> skip_stop_index_backward_to_code trim_to_terminator whole · final 0/4, reached 0/4 · stopped after 6 steps
- **qwen3:1.7b · 8647** — distinct handling newline -> test_fail_simple_fix_bigquery_intersect_distinct_before_and_after test_single_distinct_no_from test_single_newline_no_from · final 1/2, reached 1/2 · stopped after 6 steps
- **qwen3:1.7b · 8617** — lt05 contains tags -> test_fail_jinja_tags_across_segment_boundaries -> test_fail_segment_contains_multiple_templated_slices_last_one_bad -> test_fail_jinja_tags_across_segment_boundaries -> test_fail_jinja_tags_multiple_spaces test_fail_jinja_tags_no_space test_fail_jinja_tags_no_space_no_content -> test_fail_jinja_tags_across_segment_boundaries · final 0/2, reached 0/2 · stopped after 6 steps
- **qwen2.5-coder:3b-instruct · 8659** — broken · final 0/3, reached 0/3 · DONE
- **qwen2.5-coder:3b-instruct · 8513** — pipeline view silver -> createfunctionstatementsegment unordered permission · final 0/4, reached 0/4 · DONE
- **qwen2.5-coder:3b-instruct · 8658** — conflicts second · final 1/4, reached 1/4 · DONE
- **qwen2.5-coder:3b-instruct · 8647** — (none) · final 0/2, reached 0/2 · the model chose none of the words shown
- **qwen2.5-coder:3b-instruct · 8617** — (none) · final 0/2, reached 0/2 · the model chose none of the words shown
