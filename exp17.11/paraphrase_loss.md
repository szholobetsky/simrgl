# exp17.11 aside — what a paraphrase loses that no translator brings back

## Claude's paraphrases

pointers in the developers' text: 1633 — kept 221 (14%), recovered by D-masks / names 81 (5%), lost 1331 (82%)

most often lost: test 71, fixtures 62, dialect 52, dialects 40, sqlfluff 34, segment 33, statement 30, grammar 22, create 21, reference 20, table 19, rules 17, file 16, cases 15, clause 14, rule 14, select 14, name 12, fail 11, expression 10, format 10, src 10, function 9, std 8, alter 8, changes 8, bracketed 8, keywords 8, docsv 8, default 7, values 7, column 7, sparksql 7, comment 7, ansi 7, unreserved 7, schema 6, alias 6, sequence 6, version 6

recovered: sparksql 5, docs 4, sphinx 3, nested 2, comments 2, releases 2, transaction 1, copy 1, procedure 1, view 1, materialized 1, createviewstatementsegment 1, conflict 1, upsert 1, sql 1, cache 1, trailing 1, newline 1, lt05 1, sqlplus 1, delete 1, update 1, createtablestatementsegment 1, forbid 1, break 1

- **8580** «LT05: add a list_wrapping option to fill long lists»
  - paraphrase: When a list of columns is too wide, the tool puts every item on its own line; I would like an option to fill each line with as many items as fit.
  - lost: balance, calls, cases, characters, check, clause, combo, comma, comment, config, configuration, core, current, default, docs, docsv, element, elements, exclude, exclude_rules, fail, fix, fixtures, function, implicit, implicit_indents, indent, indentation, indented, indents, invalid, issue, jinja, length, limit, limits, line_position, lines, long, lt05, lt09, macro, max, max_line_length, operator, order, point, points, position, reindent, rejects, render, rule, rules, select, source, sqlfluff, std, target, templated, test, text, trailing, validate, value · recovered: break, layout

- **8636** «docs: retire legacy Sphinx source after VitePress cutover»
  - paraphrase: Remove the old documentation generator and everything tied to it now that the new documentation website is live.
  - lost: add, api, build, check, ci, cli, commit, config, configuration, custom, default, dependencies, development, dialect, dialects, diff, docsv, files, fork, generate, gettingstarted, git, github, guide, guides, hosting, html, index, internals, layout, level, merge, policy, pre, production, python, readme, reference, references, release, replace, rules, shared, source, sqlfluff, stable, starter, templating, test, tests, tox, troubleshooting, version, vitepress · recovered: docs, sphinx

- **8682** «fix(mysql): indent procedural bodies, conditions and assignment lists»
  - paraphrase: In MySQL stored procedures the code inside BEGIN END blocks, conditions and lists of assignments is not pushed in when the tool reformats it.
  - lost: alter, assignment, body, cases, clause, compound, condition, contents, continue, create, cursor, declare, default, delimiter, dialect, elseif, event, expression, fixtures, forms, found, grammar, handler, ifexpressionstatement, ifstatementlistsegment, indent, inline, insert, invalid, loop, lt02, mariadb, names, rather, repeat, row, rule, rules, segment, select, sqlfluff, statement, statements, std, syntax, table, test, trigger, update, view · recovered: nested, transaction

- **8393** «Parse redundant brackets around a join used as a join target»
  - paraphrase: A join wrapped in extra brackets and used as the target of another join cannot be read, in every database flavour.
  - lost: alias, aliases, ansi, bracketed, case, cases, clause, clickhouse, defined, dialect, element, empty, expression, fail, file, fixtures, fromexpressionelementsegment, fromexpressionsegment, get_from_expression_element_alias, get_join_clause_aliases, grammar, group, hive, inside, joinclausesegment, limit, mysql, nested, postgres, rf01, rules, segment, select, single, snowflake, sparksql, specific, sql, statement, statements, still, table, test, two, whole · recovered: outer

- **8531** «fix(mysql): parse BEGIN...END bodies as compound statements»
  - paraphrase: In MySQL procedures with several commands between BEGIN and END the tool silently misunderstands the block as a transaction and checks the wrong thing.
  - lost: body, clause, close, compound, create, data, definition, dialect, dialects, empty, error, event, file, fixtures, forms, function, functiondefinitiongrammar, grammar, iterate, iteratestatementsegment, label, labelled, loop, mariadb, modifies, open, option, rather, repeat, segment, single, statement, statements, test, transactionstatementsegment, trigger, user · recovered: nested, procedure

- **8577** «Oracle: parse common SQL*Plus SET commands»
  - paraphrase: Oracle deployment scripts that start with settings like SET DEFINE OFF are not understood, and then nothing after them gets checked.
  - lost: batch, bind, capitalisation, column, comment, dialect, end, file, files, fixtures, keywords, level, mypy, name, names, null, reserved, rules, section, segment, sqlplussetstatementsegment, statement, substitution, table, test, timing, unreserved, update, values, variable, variables · recovered: sqlplus

- **8650** «perf(rust): cut frame-engine allocation and copying»
  - paraphrase: Make the fast native reader faster by avoiding so much memory reservation and copying while it works.
  - lost: arc, check, check_and_handle_table_frame_cache, children, combine, combining, commit, complete, context, element, empty, engine, frame, framecontext, grammar, handle, ids, key, match, number, parse, push, read, result, stack, table, tableparseframe, tables, terminator · recovered: cache

- **8522** «SparkSQL/Databricks: accept NOT NULL and COLLATE on a struct field»
  - paraphrase: On Spark and Databricks a field inside a nested record type cannot be marked as required or given a text sorting rule without an error.
  - lost: ansi, array, binary, clause, collate, column, comment, dialect, dialects, element, file, fixtures, format, grammar, identifier, inherits, reference, schema, segment, sequence, sparksql, sqlfluff, src, statement, struct, structtypeschemasegment, table, test · recovered: sql

## qwen's paraphrases

pointers in the developers' text: 1633 — kept 415 (25%), recovered by D-masks / names 60 (4%), lost 1158 (71%)

most often lost: test 70, fixtures 59, dialect 46, dialects 36, segment 28, sqlfluff 25, statement 22, grammar 21, rules 16, reference 16, table 14, rule 13, cases 13, select 13, name 12, file 11, sparksql 10, src 10, clause 9, format 9, fail 9, std 8, expression 8, function 8, docsv 8, sql 7, changes 7, fix 7, unreserved 7, keywords 7, create 6, alter 6, bracketed 6, column 6, nested 5, default 5, values 5, user 5, sequence 5, check 5

recovered: dialects 3, trailing 2, schema 2, ansi 2, rf01 2, fixtures 2, nested 1, materialized 1, values 1, newline 1, templated 1, lt05 1, sqlplus 1, variable 1, postgres_nondocs_keywords 1, brackets 1, position 1, line_position 1, indents 1, points 1, mariadb 1, user 1, published 1, assemble 1, channel 1

- **8682** «fix(mysql): indent procedural bodies, conditions and assignment lists»
  - paraphrase: The checker cannot read my query. The automatic fix breaks the file.
  - lost: alter, assignment, begin, body, cases, clause, code, compound, condition, contents, continue, create, cursor, declare, default, delimiter, dialect, elseif, event, expression, fixtures, forms, found, grammar, handler, ifexpressionstatement, ifstatementlistsegment, indent, inline, insert, invalid, loop, lt02, mariadb, mysql, names, nested, rather, repeat, row, rule, rules, segment, select, sql, sqlfluff, statement, statements, std, stored, syntax, table, test, transaction, trigger, update, view

- **8636** «docs: retire legacy Sphinx source after VitePress cutover»
  - paraphrase: The checker cannot read my query. The automatic fix breaks the file.
  - lost: add, api, build, check, ci, cli, commit, config, configuration, custom, default, dependencies, development, dialect, dialects, diff, docs, docsv, files, fork, generate, gettingstarted, git, github, guide, guides, hosting, html, index, internals, layout, level, merge, policy, pre, production, python, readme, reference, references, release, replace, rules, shared, source, sphinx, sqlfluff, stable, starter, templating, test, tests, tox, troubleshooting, version, vitepress

- **8580** «LT05: add a list_wrapping option to fill long lists»
  - paraphrase: When I run the query, the checker splits long comma-separated lists at every comma, which I find annoying. I want to add a list_wrapping option to the indentation section. The default should be one_per_line, which keeps the current layout. With fill, the checker should put as many list elements on each line as fit in max_line_length. I've seen alanmcruickshank support this as point 2 in the commen
  - lost: balance, break, calls, cases, characters, check, clause, combo, config, configuration, core, docs, docsv, element, exclude, exclude_rules, fail, fix, fixtures, function, implicit, implicit_indents, indented, invalid, issue, jinja, limit, limits, lt05, lt09, macro, operator, order, reindent, rejects, render, rule, rules, select, source, sqlfluff, std, target, templated, test, text, trailing, validate, value · recovered: indents, line_position, points, position

- **8393** «Parse redundant brackets around a join used as a join target»
  - paraphrase: When I try to run my SQL query, the checker shows an error because of redundant brackets around a join used as a join target. It's not specific to any dialect, as it fails in MySQL, PostgreSQL, and other databases. The issue is in the base grammar, not the MySQL dialect. I need to fix the join target grammar to remove the redundant brackets.
  - lost: alias, aliases, bracketed, case, cases, clause, clickhouse, defined, element, empty, expression, fail, file, fixtures, fromexpressionelementsegment, fromexpressionsegment, get_from_expression_element_alias, get_join_clause_aliases, group, hive, inside, joinclausesegment, limit, nested, outer, postgres, rules, segment, select, single, snowflake, sparksql, statement, still, table, test, two, whole · recovered: ansi, rf01, statements

- **8531** «fix(mysql): parse BEGIN...END bodies as compound statements»
  - paraphrase: The checker cannot read my query correctly. It treats BEGIN...END blocks as transaction starts instead of compound statements, which breaks the file. The automatic fix breaks the file as well.
  - lost: body, clause, close, create, data, definition, dialect, dialects, empty, error, event, fixtures, forms, function, functiondefinitiongrammar, grammar, iterate, iteratestatementsegment, label, labelled, loop, mariadb, modifies, mysql, open, option, procedure, rather, repeat, segment, single, sql, statement, test, transactionstatementsegment, trigger, user · recovered: nested

- **8609** «docs: refine historical versions index»
  - paraphrase: The checker cannot read my query. The automatic fix breaks the file.
  - lost: assemble, both, build, builder, development, docs, docsv, entries, existing, final, first, html, major, manifest, page, project, redirect, release, releases, robots, rules, run, series, site, sphinx, stable, test, validation, version, versions

- **8650** «perf(rust): cut frame-engine allocation and copying»
  - paraphrase: The checker cannot read my query. The automatic fix breaks the file.
  - lost: arc, cache, check, check_and_handle_table_frame_cache, children, combine, combining, commit, complete, context, element, empty, engine, frame, framecontext, grammar, handle, ids, key, match, number, parse, push, result, stack, table, tableparseframe, tables, terminator

- **8577** «Oracle: parse common SQL*Plus SET commands»
  - paraphrase: When using Oracle, the SQL*Plus SET commands like `SET SCAN ON` and `SET SCAN OFF` are handled correctly, but other commands like `SET DEFINE OFF` are not. This means that scripts with `&` symbols in string literals are not parsed correctly, and scripts starting with `SET DEFINE OFF` are not linted. The tool should be updated to handle more SQL*Plus SET commands and system variables.
  - lost: batch, bind, capitalisation, column, comment, dialect, end, file, files, fixtures, keywords, level, mypy, name, names, null, reserved, rules, section, segment, sqlplussetstatementsegment, statement, substitution, table, test, timing, unreserved, update, values · recovered: sqlplus, variable

