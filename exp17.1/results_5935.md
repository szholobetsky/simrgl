# exp17.1 — results

No stop list for names or queries (no project words removed by hand or by frequency): names come from the criterion alone, queries are weighed by idf. For reference — frequent words, kept: 10 in > 5% of past task titles (add, create, dialect, fix, postgres, snowflake, sql, support, table, tsql); 12 in > 20% of the files.

## Weights of the views, chosen on the validation tasks (the 100 latest before the cut, out of co-change)

| lexical | co-change | structural | declared (path words) | mean log2 node size | median |
|---|---|---|---|---|---|
| 0.2 | 1 | 1 | 1 | 9.39 | 2183 | ← chosen
| 0.2 | 1 | 0 | 0.5 | 9.44 | 1018 |
| 1 | 1 | 1 | 0 | 9.50 | 1641 |
| 0.2 | 1 | 0 | 0 | 9.55 | 2410 |
| 0.2 | 1 | 1 | 0.5 | 9.55 | 2004 |
| 1 | 1 | 0 | 0.5 | 9.64 | 3070 |
| 0.2 | 1 | 0 | 1 | 9.68 | 3113 |
| 0.2 | 1 | 1 | 0 | 9.70 | 1198 |
| 1 | 1 | 1 | 0.5 | 9.72 | 1053 |
| 1 | 1 | 1 | 1 | 9.98 | 4184 |
| 1 | 1 | 0 | 1 | 10.15 | 4106 |
| 1 | 1 | 0 | 0 | 10.24 | 4119 |

## (a) Does the tree gather what the project itself named? (slices: a dialect = its dialect file + fixtures; a rule group = its rule files + their test cases)

Smallest node holding ≥ 80 % of the slice: its size and purity (the slice's share of the node; 1 = exactly the slice).

| slice | files | rubricator node | size | purity | folder node | size | purity |
|---|---|---|---|---|---|---|---|
| dialect ansi | 421 | sql (d4) | 3958 | 0.09 | test/fixtures/dialects/ansi | 419 | 1.00 |
| dialect athena | 103 | _hash (d5) | 3421 | 0.03 | test/fixtures/dialects/athena | 101 | 1.00 |
| dialect bigquery | 291 | _hash (d5) | 3421 | 0.07 | test/fixtures/dialects/bigquery | 289 | 1.00 |
| dialect clickhouse | 117 | _hash (d5) | 3421 | 0.03 | test/fixtures/dialects/clickhouse | 115 | 1.00 |
| dialect databricks | 121 | fixtures (d2) | 5024 | 0.02 | test/fixtures/dialects/databricks | 119 | 1.00 |
| dialect db2 | 47 | _hash (d5) | 3421 | 0.01 | test/fixtures/dialects/db2 | 45 | 1.00 |
| dialect doris | 95 | _hash (d5) | 3421 | 0.03 | test/fixtures/dialects/doris | 93 | 1.00 |
| dialect duckdb | 84 | _hash (d5) | 3421 | 0.02 | test/fixtures/dialects/duckdb | 83 | 1.00 |
| dialect exasol | 123 | fixtures (d2) | 5024 | 0.02 | test/fixtures/dialects/exasol | 121 | 1.00 |
| dialect flink | 36 | _hash (d5) | 3421 | 0.01 | test/fixtures/dialects/flink | 34 | 1.00 |
| dialect greenplum | 25 | _hash (d5) | 3421 | 0.01 | test/fixtures/dialects/greenplum | 23 | 1.00 |
| dialect hive | 95 | _hash (d5) | 3421 | 0.03 | test/fixtures/dialects/hive | 93 | 1.00 |
| dialect impala | 19 | impala (d7) | 18 | 0.89 | test/fixtures/dialects/impala | 17 | 1.00 |
| dialect mariadb | 449 | add (d3) | 4580 | 0.08 | test/fixtures/dialects/mariadb | 447 | 1.00 |
| dialect materialize | 35 | fixtures (d2) | 5024 | 0.01 | test/fixtures/dialects/materialize | 33 | 1.00 |
| dialect mysql | 428 | add (d3) | 4580 | 0.08 | test/fixtures/dialects/mysql | 426 | 1.00 |
| dialect oracle | 205 | _hash (d5) | 3421 | 0.05 | test/fixtures/dialects/oracle | 203 | 1.00 |
| dialect postgres | 343 | _hash (d5) | 3421 | 0.08 | test/fixtures/dialects/postgres | 341 | 1.00 |
| dialect redshift | 161 | sql (d4) | 3958 | 0.03 | test/fixtures/dialects/redshift | 159 | 1.00 |
| dialect snowflake | 480 | add (d3) | 4580 | 0.10 | test/fixtures/dialects/snowflake | 479 | 1.00 |
| dialect soql | 8 | _hash (d5) | 3421 | 0.00 | test/fixtures/dialects/soql | 7 | 1.00 |
| dialect sparksql | 269 | _hash (d5) | 3421 | 0.07 | test/fixtures/dialects/sparksql | 267 | 1.00 |
| dialect sqlite | 77 | _hash (d5) | 3421 | 0.02 | test/fixtures/dialects/sqlite | 75 | 1.00 |
| dialect starrocks | 33 | _hash (d7) | 107 | 0.26 | test/fixtures/dialects/starrocks | 31 | 1.00 |
| dialect teradata | 38 | teradata (d8) | 34 | 1.00 | test/fixtures/dialects/teradata | 37 | 1.00 |
| dialect trino | 51 | _hash (d5) | 3421 | 0.01 | test/fixtures/dialects/trino | 49 | 1.00 |
| dialect tsql | 365 | _hash (d5) | 3421 | 0.09 | test/fixtures/dialects/tsql | 363 | 1.00 |
| dialect vertica | 89 | _hash (d5) | 3421 | 0.02 | test/fixtures/dialects/vertica | 87 | 1.00 |
| rules aliasing | 22 | fix (d2) | 447 | 0.05 | . | 5935 | 0.00 |
| rules ambiguous | 18 | fix (d2) | 447 | 0.04 | . | 5935 | 0.00 |
| rules capitalisation | 11 | fix (d2) | 447 | 0.02 | . | 5935 | 0.00 |
| rules convention | 26 | fix (d2) | 447 | 0.06 | . | 5935 | 0.00 |
| rules jinja | 2 | fix (d2) | 447 | 0.00 | . | 5935 | 0.00 |
| rules layout | 40 | fix (d2) | 447 | 0.09 | . | 5935 | 0.01 |
| rules oracle | 2 | fix (d2) | 447 | 0.00 | . | 5935 | 0.00 |
| rules postgres | 4 | fix (d2) | 447 | 0.01 | . | 5935 | 0.00 |
| rules references | 14 | fix (d2) | 447 | 0.03 | . | 5935 | 0.00 |
| rules structure | 24 | fix (d2) | 447 | 0.05 | . | 5935 | 0.00 |
| rules tsql | 8 | fix (d2) | 447 | 0.02 | . | 5935 | 0.00 |

- rules: 11 slices; mean purity rubricator **0.03**, folders 0.00; named after the slice: 0
- dialect: 28 slices; mean purity rubricator **0.11**, folders 1.00; named after the slice: 2

## (b) The 100 test tasks (after the cut): the smallest node holding ≥ 80 % of a task's files (tasks with ≥ 2 files)

| tree | tasks | median size | within ≤ 50 | within ≤ 200 | smaller than the folder / larger |
|---|---|---|---|---|---|
| rubricator v2 | 66 | 447 | 16 | 24 | 58 / 8 |
| folders | 66 | 5935 | 2 | 7 | |
| rubricator v1 (exp17, `all`) | 66 | 959 | 14 | 22 | 52 / 9 |

## (c) The descent of a query: at each level the child whose words match the query best

right steps = the chosen child holds the most of the task's files; reached = a node ≤ 50 files holding ≥ 80 % of them (tasks with ≥ 1 file at the cut; translated = + the 10 D-masks words of exp16.5).

| queries | tree | mean right steps | all steps right | reached ≤ 50 files with the task |
|---|---|---|---|---|
| tasks as written, raw | rubricator | 4.31 | 14/97 | 5/97 |
| tasks as written, raw | folders | 1.46 | 11/97 | 8/97 |
| tasks as written, translated | rubricator | 4.62 | 22/97 | 10/97 |
| tasks as written, translated | folders | 1.49 | 13/97 | 10/97 |
| Claude's paraphrases, raw | rubricator | 3.70 | 12/97 | 7/97 |
| Claude's paraphrases, raw | folders | 1.42 | 10/97 | 5/97 |
| Claude's paraphrases, translated | rubricator | 4.24 | 20/97 | 11/97 |
| Claude's paraphrases, translated | folders | 1.59 | 22/97 | 10/97 |
| qwen's paraphrases, raw | rubricator | 4.02 | 23/97 | 13/97 |
| qwen's paraphrases, raw | folders | 1.43 | 14/97 | 8/97 |
| qwen's paraphrases, translated | rubricator | 4.38 | 23/97 | 12/97 |
| qwen's paraphrases, translated | folders | 1.48 | 17/97 | 9/97 |

total 196 s
