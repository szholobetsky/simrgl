# exp17.12 step 1 — what each bridge brings back

## Claude's paraphrases (100 tasks; 1633 pointers in the developers' text, 1412 lost by the paraphrase)

| added | words | lost pointers back | tasks with ≥ 1 back | added words that point to the gold | gold files in the names' files |
|---|---|---|---|---|---|
| D | 10 | 104 (7.4%) | 58 | 24% | — |
| N | 3 | 15 (1.1%) | 13 | 48% | 73 of 687 |
| BD-3 | 3 | 17 (1.2%) | 16 | 32% | 90 of 687 |
| BD-10 | 10 | 34 (2.4%) | 28 | 20% | 126 of 687 |
| GD-3 | 3 | 21 (1.5%) | 19 | 41% | 106 of 687 |
| GD-10 | 10 | 54 (3.8%) | 43 | 27% | 209 of 687 |
| GW-10 | 10 | 220 (15.6%) | 83 | 71% | — |

## qwen's paraphrases (100 tasks; 1633 pointers in the developers' text, 1218 lost by the paraphrase)

| added | words | lost pointers back | tasks with ≥ 1 back | added words that point to the gold | gold files in the names' files |
|---|---|---|---|---|---|
| D | 10 | 68 (5.6%) | 40 | 20% | — |
| N | 3 | 9 (0.7%) | 8 | 39% | 75 of 687 |
| BD-3 | 3 | 10 (0.8%) | 6 | 28% | 68 of 687 |
| BD-10 | 10 | 24 (2.0%) | 18 | 16% | 109 of 687 |
| GD-3 | 3 | 12 (1.0%) | 10 | 32% | 82 of 687 |
| GD-10 | 10 | 32 (2.6%) | 27 | 21% | 126 of 687 |
| GW-10 | 10 | 161 (13.2%) | 73 | 76% | — |

## Examples (Claude's paraphrases, the first 12 tasks)

- **8684** Update the TLS library used by the fast native code part to its newest patch release.
  - D: builds, once, entirely, versions, directly, path, uses, paths, multi, entry
  - GD-3: patches, patch, byte · BD-3: github, installed, notes
  - GW-10: updated, latest, patch, patch_lcov, _iter_source_fix_patches, update, test_rebuild_leaves_other_versions_untouched, ttl, test_pass_update_cte, https
  - lost and brought back — D: — · GD-10: — · GW-10: —

- **8665** Messages meant for debugging from the fast native reader end up mixed into the normal output; they should go to the error stream instead.
  - D: message, compilation, print, success, machine, even, plain, unfixable, passed, takes
  - GD-3: debug, quiet, respace · BD-3: formatters, go, specific
  - GW-10: errors, message, debug, test_testing_logging_error_message, messages, test_fail_multiple_final_newlines, test_unparsable_fix_output, print_out_residual_error_counts, test__parser__grammar_bracketed_error_modes, expected_trailing_message
  - lost and brought back — D: — · GD-10: — · GW-10: parser

- **8682** In MySQL stored procedures the code inside BEGIN END blocks, conditions and lists of assignments is not pushed in when the tool reformats it.
  - D: procedure, block, nested, wrapped, transaction, nest, definitions, bodies, proc, test_begin_end
  - GD-3: reporting, alignment, execute · BD-3: stored, reporting, pull
  - GW-10: stored_procedure_begin_end, test_pass_begin_end_statement_brackets_tsql, procedural_statements, stored_procedured_mixed_statements, alter_procedure, procedures, stored_procedure_simple, my_procedure, myprocedure, prepared_statements
  - lost and brought back — D: nested, test, transaction · GD-10: — · GW-10: alter, statement, statements, test

- **8659** DuckDB lets me put a calculation or a small subquery on the right side of SET VARIABLE, but the tool says my query is broken.
  - D: calls, expressions, referenced, parses, such, queries, checks, simplified, against, avoid
  - GD-3: comprehension, install, structs · BD-3: structs, comprehension, al03
  - GW-10: set_variable, duckdb, test_pass_subquery_used_in_set, test_pass_duckdb_quoted_select_single_quote_table, issue_3572_correlated_subquery_2, correlated_subquery_in_later_set_expression_branch, subquery, test_pass_duckdb_columns_expression, test_unfixable_ambiguous_reference_subquery, issue_3572_correlated_subquery_1
  - lost and brought back — D: — · GD-10: — · GW-10: expression, reference, test

- **8683** Clicking the picture in the top bar of the documentation website should take me back to the main homepage.
  - D: origin, branch, hard, link, instead, naming, above, robust, page, indentation
  - GD-3: contributing, vitepress, guides · BD-3: called, libraries, contributing
  - GW-10: homepage, docs, doc, document, documentation, page, master_doc, pages, test___main___help, document_configuration
  - lost and brought back — D: — · GD-10: vitepress · GW-10: —

- **8672** When I write a DuckDB statement that exports a table to a CSV file with options like a separator or a header, the checker cannot read it.
  - D: copy, format, parquet, stdin, compression, export, my_table, filename, folder, omit
  - GD-3: comprehension, structs, install · BD-3: parsed, structs, comprehension
  - GW-10: test_pass_duckdb_quoted_select_single_quote_table, test_pass_duckdb_naked_select_double_quoted_table, check_table, duckdb, test_pass_duckdb_columns_expression, test_pass_duckdb_quoted_select_naked_table, delta_read_table, test_fail_duckdb_single_quote_select_naked_table, duckdb_dialect, test_pass_duckdb_exclude_expression
  - lost and brought back — D: copy · GD-10: — · GW-10: dialect, test

- **8674** DuckDB has a command to flush data to disk, CHECKPOINT, and the checker reports an error on it.
  - D: stdin, duckdb_dialect, output, omitted, omit, column_index, extension, factorial, columnindexsegment, arithmetic
  - GD-3: comprehension, install, structs · BD-3: structs, comprehension, install
  - GW-10: duckdb, duck, test_pass_duckdb_from_first_syntax, test_pass_positional_join_duckdb, flush, duckdb_dialect, test_noop_positional_join_duckdb, test_duckdb_fixtures, dialect_duckdb, test_pass_duckdb_replace_expression
  - lost and brought back — D: dialect · GD-10: — · GW-10: dialect, fixtures

- **8531** In MySQL procedures with several commands between BEGIN and END the tool silently misunderstands the block as a transaction and checks the wrong thing.
  - D: stored, procedure, commit, pair, blocks, wrapped, longer, nested, level, atomic
  - GD-3: transactions, deletestatementsegment, reporting · BD-3: reporting, transactions, collationreferencesegment
  - GW-10: stored_procedure_begin_end, test_pass_begin_end_statement_brackets_tsql, test_pass_single_statement_no_begin_end, test_pass_single_statement_with_begin_end, begin_end, test_pass_atomic_begin_end_block, track_block_end, test_pass_multiple_statements_with_begin_end, test_begin_end, start_transaction
  - lost and brought back — D: nested, procedure · GD-10: — · GW-10: procedure, single, statement, statements, test

- **8513** On Databricks, creating pipeline views marked LIVE or STREAMING LIVE stopped working, although plain Spark still accepts them.
  - D: sources, silver, refresh, createviewstatementsegment, delta, constraintstatementsegment, view, flow, materialized, sparksql
  - GD-3: dlt, expectation, describe · BD-3: dlt, datasource, joinclausesegment
  - GW-10: databricks_dlt_create_view, databricks, test_pass_ignore_comment_clauses_databricks_create_view, test_pass_databricks_lambda_filter, databricks_test, test_pass_databricks_lambdas, databricks_dlt_apply_changes_into, create_streamlit, spark, test_fail_databricks_real_consecutive_semicolons
  - lost and brought back — D: createviewstatementsegment, materialized, sparksql, view · GD-10: — · GW-10: changes, create, test, view

- **8515** Spark and Databricks scripts that run a SQL string dynamically with EXECUTE IMMEDIATE cannot be read at all.
  - D: script, ddl, catalog, sparksql, opaque, udf, shipped, filter, string_literal, silver
  - GD-3: immediate, joinclausesegment, magic · BD-3: execute, immediate, dlt
  - GW-10: execute_immediate, execute_immediate_patterns, execute_script, spark, databricks_test, execute, databricks, test_pass_databricks_star_except, function_reads_sql, test_pass_sparksql_star_except
  - lost and brought back — D: literal, sparksql · GD-10: — · GW-10: sparksql, test

- **8658** SQLite lets an INSERT handle several different conflicts one after another, but the checker stops at the second one.
  - D: conflict, nothing, upsert, implementation, exasol, fixes, brackets, author, scope, closing
  - GD-3: conflict, specific, ctedefinitionsegment · BD-3: ctedefinitionsegment, conflict, colors
  - GW-10: test_sqlite_create_trigger_after_insert_reference, insertions, conflict_clause, test__fix__merge_source_patches_skips_conflicting_insertions_at_same_point, test_fail_sqlite_update_returning, insertion, conflicts, conflict, sqlite, test_fail_prefer_quoted_identifiers_sqlite_no_fix
  - lost and brought back — D: conflict, upsert · GD-10: conflict · GW-10: clause, conflict, reference, returning, test, update

- **8519** Removing a materialized view on Databricks gives an error, only removing an ordinary view works.
  - D: createviewstatementsegment, create_view_statement, evolving, views, lateral, my_view, expectation, create_view, new_view, view_mv
  - GD-3: expectation, magic, materialize · BD-3: expectation, dlt, unreserved
  - GW-10: drop_materialized_view, alter_materialized_view, alter_materialized_view_set_unset, create_materialized_view, refresh_materialized_view, databricks_dlt_create_view, dropmaterializedviewstatementsegment, cte_in_materialized_view, test_pass_ignore_comment_clauses_databricks_create_view, alter_materialized_view_set_options
  - lost and brought back — D: statement · GD-10: — · GW-10: drop, test

total 1984 s
