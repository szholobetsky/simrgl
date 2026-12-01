# exp17.1 — results

No stop list for names or queries (no project words removed by hand or by frequency): names come from the criterion alone, queries are weighed by idf. For reference — frequent words, kept: 10 in > 5% of past task titles (add, create, dialect, fix, postgres, snowflake, sql, support, table, tsql); 11 in > 20% of the files.

## Weights of the views, chosen on the validation tasks (the 100 latest before the cut, out of co-change)

| lexical | co-change | structural | declared (path words) | mean log2 node size | median |
|---|---|---|---|---|---|
| 0.2 | 1 | 0 | 0 | 9.52 | 1587 | ← chosen
| 0.2 | 1 | 1 | 1 | 9.71 | 2099 |
| 0.2 | 1 | 1 | 0.5 | 9.72 | 3020 |
| 0.2 | 1 | 1 | 0 | 9.79 | 2699 |
| 0.2 | 1 | 0 | 1 | 9.96 | 3561 |
| 0.2 | 1 | 0 | 0.5 | 10.02 | 1977 |
| 1 | 1 | 0 | 0 | 10.26 | 5733 |
| 1 | 1 | 1 | 0.5 | 10.39 | 3315 |
| 1 | 1 | 1 | 0 | 10.48 | 5492 |
| 1 | 1 | 0 | 0.5 | 10.50 | 3596 |
| 1 | 1 | 1 | 1 | 10.60 | 3716 |
| 1 | 1 | 0 | 1 | 10.78 | 3895 |

## (a) Does the tree gather what the project itself named? (slices: a dialect = its dialect file + fixtures; a rule group = its rule files + their test cases)

Smallest node holding ≥ 80 % of the slice: its size and purity (the slice's share of the node; 1 = exactly the slice).

| slice | files | rubricator node | size | purity | folder node | size | purity |
|---|---|---|---|---|---|---|---|
| dialect ansi | 421 | add (d4) | 4033 | 0.09 | test/fixtures/dialects/ansi | 419 | 1.00 |
| dialect athena | 103 | add (d4) | 4033 | 0.02 | test/fixtures/dialects/athena | 101 | 1.00 |
| dialect bigquery | 291 | dialects (d5) | 2592 | 0.09 | test/fixtures/dialects/bigquery | 289 | 1.00 |
| dialect clickhouse | 117 | dialects (d5) | 2592 | 0.04 | test/fixtures/dialects/clickhouse | 115 | 1.00 |
| dialect databricks | 121 | support (d2) | 5497 | 0.02 | test/fixtures/dialects/databricks | 119 | 1.00 |
| dialect db2 | 47 | add (d4) | 4033 | 0.01 | test/fixtures/dialects/db2 | 45 | 1.00 |
| dialect doris | 95 | add (d4) | 4033 | 0.02 | test/fixtures/dialects/doris | 93 | 1.00 |
| dialect duckdb | 84 | dialects (d5) | 2592 | 0.03 | test/fixtures/dialects/duckdb | 83 | 1.00 |
| dialect exasol | 123 | test (d0) | 5972 | 0.02 | test/fixtures/dialects/exasol | 121 | 1.00 |
| dialect flink | 36 | add (d4) | 4033 | 0.01 | test/fixtures/dialects/flink | 34 | 1.00 |
| dialect greenplum | 25 | add (d4) | 4033 | 0.01 | test/fixtures/dialects/greenplum | 23 | 1.00 |
| dialect hive | 95 | dialects (d5) | 2592 | 0.03 | test/fixtures/dialects/hive | 93 | 1.00 |
| dialect impala | 19 | sql (d7) | 115 | 0.14 | test/fixtures/dialects/impala | 17 | 1.00 |
| dialect mariadb | 449 | sql (d3) | 4601 | 0.08 | test/fixtures/dialects/mariadb | 447 | 1.00 |
| dialect materialize | 35 | support (d2) | 5497 | 0.01 | test/fixtures/dialects/materialize | 33 | 1.00 |
| dialect mysql | 428 | sql (d3) | 4601 | 0.07 | test/fixtures/dialects/mysql | 426 | 1.00 |
| dialect oracle | 205 | support (d2) | 5497 | 0.04 | test/fixtures/dialects/oracle | 203 | 1.00 |
| dialect postgres | 343 | add (d4) | 4033 | 0.07 | test/fixtures/dialects/postgres | 341 | 1.00 |
| dialect redshift | 161 | support (d2) | 5497 | 0.03 | test/fixtures/dialects/redshift | 159 | 1.00 |
| dialect snowflake | 481 | support (d2) | 5497 | 0.09 | test/fixtures/dialects/snowflake | 479 | 1.00 |
| dialect soql | 8 | select (d8) | 63 | 0.11 | test/fixtures/dialects/soql | 7 | 1.00 |
| dialect sparksql | 269 | add (d4) | 4033 | 0.06 | test/fixtures/dialects/sparksql | 267 | 1.00 |
| dialect sqlite | 77 | add (d4) | 4033 | 0.02 | test/fixtures/dialects/sqlite | 75 | 1.00 |
| dialect starrocks | 33 | support (d5) | 452 | 0.06 | test/fixtures/dialects/starrocks | 31 | 1.00 |
| dialect teradata | 38 | dialects (d5) | 2592 | 0.01 | test/fixtures/dialects/teradata | 37 | 1.00 |
| dialect trino | 51 | dialects (d5) | 2592 | 0.02 | test/fixtures/dialects/trino | 49 | 1.00 |
| dialect tsql | 365 | add (d4) | 4033 | 0.08 | test/fixtures/dialects/tsql | 363 | 1.00 |
| dialect vertica | 89 | dialects (d5) | 2592 | 0.03 | test/fixtures/dialects/vertica | 87 | 1.00 |
| rules aliasing | 22 | rule (d3) | 244 | 0.09 | . | 5972 | 0.00 |
| rules ambiguous | 18 | rule (d3) | 244 | 0.07 | . | 5972 | 0.00 |
| rules capitalisation | 11 | test (d0) | 5972 | 0.00 | . | 5972 | 0.00 |
| rules convention | 26 | rule (d3) | 244 | 0.11 | . | 5972 | 0.00 |
| rules jinja | 2 | rule (d3) | 244 | 0.01 | . | 5972 | 0.00 |
| rules layout | 40 | rule (d3) | 244 | 0.13 | . | 5972 | 0.01 |
| rules oracle | 2 | rule (d3) | 244 | 0.01 | . | 5972 | 0.00 |
| rules postgres | 4 | rule (d3) | 244 | 0.02 | . | 5972 | 0.00 |
| rules references | 14 | rule (d3) | 244 | 0.06 | . | 5972 | 0.00 |
| rules structure | 24 | rule (d3) | 244 | 0.09 | . | 5972 | 0.00 |
| rules tsql | 8 | rule (d3) | 244 | 0.03 | . | 5972 | 0.00 |

- rules: 11 slices; mean purity rubricator **0.06**, folders 0.00; named after the slice: 0
- dialect: 28 slices; mean purity rubricator **0.05**, folders 1.00; named after the slice: 0

## (b) The 100 test tasks (after the cut): the smallest node holding ≥ 80 % of a task's files (tasks with ≥ 2 files)

| tree | tasks | median size | within ≤ 50 | within ≤ 200 | smaller than the folder / larger |
|---|---|---|---|---|---|
| rubricator v2 | 69 | 339 | 19 | 24 | 62 / 6 |
| folders | 69 | 5972 | 2 | 10 | |
| rubricator v1 (exp17, `all`) | 66 | 959 | 14 | 22 | 52 / 9 |

## (c) The descent of a query: at each level the child whose words match the query best

right steps = the chosen child holds the most of the task's files; reached = a node ≤ 50 files holding ≥ 80 % of them (tasks with ≥ 1 file at the cut; translated = + the 10 D-masks words of exp16.5).

| queries | tree | mean right steps | all steps right | reached ≤ 50 files with the task |
|---|---|---|---|---|
| tasks as written, raw | rubricator | 4.41 | 16/100 | 9/100 |
| tasks as written, raw | folders | 1.39 | 10/100 | 3/100 |
| tasks as written, translated | rubricator | 4.65 | 19/100 | 11/100 |
| tasks as written, translated | folders | 1.42 | 12/100 | 4/100 |
| Claude's paraphrases, raw | rubricator | 4.20 | 11/100 | 8/100 |
| Claude's paraphrases, raw | folders | 1.35 | 11/100 | 2/100 |
| Claude's paraphrases, translated | rubricator | 4.38 | 14/100 | 10/100 |
| Claude's paraphrases, translated | folders | 1.52 | 21/100 | 5/100 |
| qwen's paraphrases, raw | rubricator | 4.24 | 11/100 | 6/100 |
| qwen's paraphrases, raw | folders | 1.36 | 14/100 | 2/100 |
| qwen's paraphrases, translated | rubricator | 4.40 | 15/100 | 9/100 |
| qwen's paraphrases, translated | folders | 1.44 | 17/100 | 3/100 |

total 468 s
