weights lexical / co-change / structural = 0 / 1 / 1
files 5935; views: lexical tf-idf, co-change (3450 past tasks <= 40 files), structural (19965 import/call/ref links); tree: 256 nodes, <= 7 children, leaves <= 25 files

## The project's own hierarchy: the smallest node holding >= 80 % of a slice

| slice | files | rubricator node (name) | size | purity | folder node | size | purity |
|---|---|---|---|---|---|---|---|
| dialect ansi | 421 | sqlfluff (d5) | 5626 | 0.06 | test/fixtures/dialects/ansi | 419 | 1.00 |
| dialect athena | 103 | dialects (d6) | 4256 | 0.02 | test/fixtures/dialects/athena | 101 | 1.00 |
| dialect bigquery | 291 | dialects (d6) | 4256 | 0.06 | test/fixtures/dialects/bigquery | 289 | 1.00 |
| dialect clickhouse | 117 | dialects (d6) | 4256 | 0.03 | test/fixtures/dialects/clickhouse | 115 | 1.00 |
| dialect databricks | 121 | select (d7) | 2287 | 0.05 | test/fixtures/dialects/databricks | 119 | 1.00 |
| dialect db2 | 47 | dialects (d6) | 4256 | 0.01 | test/fixtures/dialects/db2 | 45 | 1.00 |
| dialect doris | 95 | sqlfluff (d5) | 5626 | 0.02 | test/fixtures/dialects/doris | 93 | 1.00 |
| dialect duckdb | 84 | select (d7) | 2287 | 0.03 | test/fixtures/dialects/duckdb | 83 | 1.00 |
| dialect exasol | 123 | dialects (d6) | 4256 | 0.03 | test/fixtures/dialects/exasol | 121 | 1.00 |
| dialect flink | 36 | dialects (d2) | 5872 | 0.01 | test/fixtures/dialects/flink | 34 | 1.00 |
| dialect greenplum | 25 | select (d7) | 2287 | 0.01 | test/fixtures/dialects/greenplum | 23 | 1.00 |
| dialect hive | 95 | dialects (d6) | 4256 | 0.02 | test/fixtures/dialects/hive | 93 | 1.00 |
| dialect impala | 19 | select (d7) | 2287 | 0.01 | test/fixtures/dialects/impala | 17 | 1.00 |
| dialect mariadb | 449 | dialects (d6) | 4256 | 0.10 | test/fixtures/dialects/mariadb | 447 | 1.00 |
| dialect materialize | 35 | dialects (d6) | 4256 | 0.01 | test/fixtures/dialects/materialize | 33 | 1.00 |
| dialect mysql | 428 | sqlfluff (d5) | 5626 | 0.07 | test/fixtures/dialects/mysql | 426 | 1.00 |
| dialect oracle | 205 | dialects (d6) | 4256 | 0.04 | test/fixtures/dialects/oracle | 203 | 1.00 |
| dialect postgres | 343 | dialects (d6) | 4256 | 0.07 | test/fixtures/dialects/postgres | 341 | 1.00 |
| dialect redshift | 161 | dialects (d6) | 4256 | 0.03 | test/fixtures/dialects/redshift | 159 | 1.00 |
| dialect snowflake | 480 | dialects (d6) | 4256 | 0.09 | test/fixtures/dialects/snowflake | 479 | 1.00 |
| dialect soql | 8 | sqlfluff (d8) | 722 | 0.01 | test/fixtures/dialects/soql | 7 | 1.00 |
| dialect sparksql | 269 | dialects (d6) | 4256 | 0.06 | test/fixtures/dialects/sparksql | 267 | 1.00 |
| dialect sqlite | 77 | dialects (d6) | 4256 | 0.02 | test/fixtures/dialects/sqlite | 75 | 1.00 |
| dialect starrocks | 33 | dialects (d6) | 71 | 0.38 | test/fixtures/dialects/starrocks | 31 | 1.00 |
| dialect teradata | 38 | dialects (d6) | 4256 | 0.01 | test/fixtures/dialects/teradata | 37 | 1.00 |
| dialect trino | 51 | dialects (d6) | 4256 | 0.01 | test/fixtures/dialects/trino | 49 | 1.00 |
| dialect tsql | 365 | dialects (d6) | 4256 | 0.08 | test/fixtures/dialects/tsql | 363 | 1.00 |
| dialect vertica | 89 | dialects (d6) | 4256 | 0.02 | test/fixtures/dialects/vertica | 87 | 1.00 |
| rules aliasing | 22 | sqlfluff (d5) | 5626 | 0.00 | . | 5935 | 0.00 |
| rules ambiguous | 18 | select (d7) | 759 | 0.02 | . | 5935 | 0.00 |
| rules capitalisation | 11 | sqlfluff (d5) | 5626 | 0.00 | . | 5935 | 0.00 |
| rules convention | 26 | select (d6) | 1216 | 0.02 | . | 5935 | 0.00 |
| rules jinja | 2 | select (d7) | 759 | 0.00 | . | 5935 | 0.00 |
| rules layout | 40 | sqlfluff (d5) | 5626 | 0.01 | . | 5935 | 0.01 |
| rules oracle | 2 | sqlfluff (d5) | 5626 | 0.00 | . | 5935 | 0.00 |
| rules postgres | 4 | rule (d9) | 30 | 0.13 | . | 5935 | 0.00 |
| rules references | 14 | sqlfluff (d5) | 5626 | 0.00 | . | 5935 | 0.00 |
| rules structure | 24 | sqlfluff (d5) | 5626 | 0.00 | . | 5935 | 0.00 |
| rules tsql | 8 | sqlfluff (d5) | 5626 | 0.00 | . | 5935 | 0.00 |

rules: 11 slices; mean purity rubricator 0.02 vs folders 0.00; rubricator purer in 11; the node named after the slice in 0
dialect: 28 slices; mean purity rubricator 0.05 vs folders 1.00; rubricator purer in 0; the node named after the slice in 0

## The 100 latest tasks (exp16.5): one node holds >= 80 % of a task's files (existing at the cut)

| level / depth | rubricator nodes | tasks | folders | tasks |
|---|---|---|---|---|
| 1 | 7 | 97 | 12 | 51 |
| 2 | 7 | 97 | 32 | 45 |
| 3 | 7 | 97 | 47 | 44 |
| 4 | 11 | 97 | 118 | 16 |
| 5 | 12 | 97 | 49 | 0 |

## The 100 tasks, size-aware: the smallest node holding >= 80 % of a task's files

| tree | median size | tasks within <= 50 files | within <= 200 | within <= 1000 |
|---|---|---|---|---|
| rubricator | 759 | 13 | 40 | 61 |
| folders | 4557 | 6 | 38 | 48 |
| rubricator with files shuffled (5 runs, median of medians) | 4256 | | | |

## The tree, three levels (name, files, nameability; alternatives)

- **test** (5935, 0.93; fixtures, select)
  - **file** (5911, 0.13; statement, yml)
    - **dialects** (5872, 0.36; sqlfluff, test)
      - **sql** (5786, 0.15; dialects, drop)
      - **literal** (30, 0.21; keyword, yml)
      - **flink** (26, 1.00; create, connector)
      - **dialect** (12, 0.92; sqlfluff, dialects)
      - **credential** (6, 1.00; tsql, appcred)
      - **mysub** (6, 1.00; subscription, postgres)
      - **my_config** (6, 1.00; configuration, search)
    - **macros** (12, 0.99; nested, jinja)
    - **macros** (11, 0.63; jinja, multiple)
    - **authorization** (4, 0.99; session, postgres)
    - **acc** (4, 1.00; sparksql, array)
    - **mysql** (4, 0.91; literal, b01)
    - **escapes** (4, 1.00; quote, double)
  - **sqlfluffignore** (5, 1.00; linter, path)
  - **filters** (4, 1.00; library, jinja)
  - **model** (4, 0.98; weights, model3)
  - **nth_value** (4, 1.00; nth, parentheses)
  - **ansi** (4, 0.87; intersect, set_expression)
  - **counter** (3, 0.99; limit, ansi)

total 23 s
