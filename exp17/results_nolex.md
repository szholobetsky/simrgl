weights lexical / co-change / structural = 0 / 1 / 1
files 5972; views: lexical tf-idf, co-change (3523 past tasks <= 40 files), structural (20028 import/call/ref links); tree: 152 nodes, <= 7 children, leaves <= 25 files

## The project's own hierarchy: the smallest node holding >= 80 % of a slice

| slice | files | rubricator node (name) | size | purity | folder node | size | purity |
|---|---|---|---|---|---|---|---|
| dialect ansi | 421 | sqlfluff (d6) | 5583 | 0.06 | test/fixtures/dialects/ansi | 419 | 1.00 |
| dialect athena | 103 | dialects (d7) | 4166 | 0.02 | test/fixtures/dialects/athena | 101 | 1.00 |
| dialect bigquery | 291 | dialects (d7) | 4166 | 0.06 | test/fixtures/dialects/bigquery | 289 | 1.00 |
| dialect clickhouse | 117 | dialects (d7) | 4166 | 0.03 | test/fixtures/dialects/clickhouse | 115 | 1.00 |
| dialect databricks | 121 | dialects (d7) | 4166 | 0.03 | test/fixtures/dialects/databricks | 119 | 1.00 |
| dialect db2 | 47 | dialects (d7) | 4166 | 0.01 | test/fixtures/dialects/db2 | 45 | 1.00 |
| dialect doris | 95 | sqlfluff (d5) | 5680 | 0.02 | test/fixtures/dialects/doris | 93 | 1.00 |
| dialect duckdb | 84 | dialects (d7) | 4166 | 0.02 | test/fixtures/dialects/duckdb | 83 | 1.00 |
| dialect exasol | 123 | dialects (d7) | 4166 | 0.03 | test/fixtures/dialects/exasol | 121 | 1.00 |
| dialect flink | 36 | dialects (d2) | 5910 | 0.01 | test/fixtures/dialects/flink | 34 | 1.00 |
| dialect greenplum | 25 | dialects (d7) | 4166 | 0.01 | test/fixtures/dialects/greenplum | 23 | 1.00 |
| dialect hive | 95 | dialects (d7) | 4166 | 0.02 | test/fixtures/dialects/hive | 93 | 1.00 |
| dialect impala | 19 | dialects (d7) | 4166 | 0.00 | test/fixtures/dialects/impala | 17 | 1.00 |
| dialect mariadb | 449 | dialects (d7) | 4166 | 0.10 | test/fixtures/dialects/mariadb | 447 | 1.00 |
| dialect materialize | 35 | keyword (d8) | 1620 | 0.02 | test/fixtures/dialects/materialize | 33 | 1.00 |
| dialect mysql | 428 | sqlfluff (d6) | 5583 | 0.07 | test/fixtures/dialects/mysql | 426 | 1.00 |
| dialect oracle | 205 | dialects (d7) | 4166 | 0.04 | test/fixtures/dialects/oracle | 203 | 1.00 |
| dialect postgres | 343 | dialects (d7) | 4166 | 0.08 | test/fixtures/dialects/postgres | 341 | 1.00 |
| dialect redshift | 161 | dialects (d7) | 4166 | 0.03 | test/fixtures/dialects/redshift | 159 | 1.00 |
| dialect snowflake | 481 | dialects (d7) | 4166 | 0.10 | test/fixtures/dialects/snowflake | 479 | 1.00 |
| dialect soql | 8 | bigquery (d9) | 221 | 0.04 | test/fixtures/dialects/soql | 7 | 1.00 |
| dialect sparksql | 269 | dialects (d7) | 4166 | 0.06 | test/fixtures/dialects/sparksql | 267 | 1.00 |
| dialect sqlite | 77 | dialects (d7) | 4166 | 0.02 | test/fixtures/dialects/sqlite | 75 | 1.00 |
| dialect starrocks | 33 | properties (d6) | 51 | 0.53 | test/fixtures/dialects/starrocks | 31 | 1.00 |
| dialect teradata | 38 | keyword (d8) | 1620 | 0.02 | test/fixtures/dialects/teradata | 37 | 1.00 |
| dialect trino | 51 | start (d8) | 143 | 0.29 | test/fixtures/dialects/trino | 49 | 1.00 |
| dialect tsql | 365 | dialects (d7) | 4166 | 0.08 | test/fixtures/dialects/tsql | 363 | 1.00 |
| dialect vertica | 89 | dialects (d7) | 4166 | 0.02 | test/fixtures/dialects/vertica | 87 | 1.00 |
| rules aliasing | 22 | sqlfluff (d6) | 5583 | 0.00 | . | 5972 | 0.00 |
| rules ambiguous | 18 | sqlfluff (d6) | 5583 | 0.00 | . | 5972 | 0.00 |
| rules capitalisation | 11 | sqlfluff (d6) | 5583 | 0.00 | . | 5972 | 0.00 |
| rules convention | 26 | sqlfluff (d7) | 1254 | 0.02 | . | 5972 | 0.00 |
| rules jinja | 2 | jinja (d9) | 101 | 0.02 | . | 5972 | 0.00 |
| rules layout | 40 | sqlfluff (d6) | 5583 | 0.01 | . | 5972 | 0.01 |
| rules oracle | 2 | sqlfluff (d6) | 5583 | 0.00 | . | 5972 | 0.00 |
| rules postgres | 4 | rule (d9) | 37 | 0.11 | . | 5972 | 0.00 |
| rules references | 14 | sqlfluff (d6) | 5583 | 0.00 | . | 5972 | 0.00 |
| rules structure | 24 | sqlfluff (d6) | 5583 | 0.00 | . | 5972 | 0.00 |
| rules tsql | 8 | sqlfluff (d6) | 5583 | 0.00 | . | 5972 | 0.00 |

rules: 11 slices; mean purity rubricator 0.02 vs folders 0.00; rubricator purer in 11; the node named after the slice in 1
dialect: 28 slices; mean purity rubricator 0.06 vs folders 1.00; rubricator purer in 0; the node named after the slice in 0

## The 100 latest tasks (exp16.5): one node holds >= 80 % of a task's files (existing at the cut)

| level / depth | rubricator nodes | tasks | folders | tasks |
|---|---|---|---|---|
| 1 | 7 | 100 | 12 | 48 |
| 2 | 7 | 100 | 34 | 41 |
| 3 | 7 | 100 | 49 | 39 |
| 4 | 15 | 100 | 119 | 10 |
| 5 | 7 | 99 | 49 | 0 |

## The 100 tasks, size-aware: the smallest node holding >= 80 % of a task's files

| tree | median size | tasks within <= 50 files | within <= 200 | within <= 1000 |
|---|---|---|---|---|
| rubricator | 1215 | 7 | 22 | 38 |
| folders | 5972 | 7 | 41 | 45 |
| rubricator with files shuffled (5 runs, median of medians) | 4166 | | | |

## The tree, three levels (name, files, nameability; alternatives)

- **test** (5972, 0.92; fixtures, sql)
  - **literal** (5949, 0.10; keyword, yml)
    - **dialects** (5910, 0.37; sqlfluff, fixtures)
      - **file** (5798, 0.27; parse, python)
      - **fixtures** (34, 0.12; clause, literal)
      - **mysql** (28, 0.92; function, quoted_identifier)
      - **flink** (26, 1.00; create, connector)
      - **dialect** (12, 0.92; sqlfluff, dialects)
      - **credential** (6, 1.00; tsql, ssw0rd)
      - **my_config** (6, 1.00; configuration, search)
    - **macros** (16, 0.74; nested, jinja)
    - **macros** (7, 0.98; jinja, multiple)
    - **acc** (4, 1.00; sparksql, array)
    - **escapes** (4, 1.00; quote, double)
    - **mysql** (4, 0.91; literal, b01)
    - **oracle** (4, 0.96; numeric, ex_col)
  - **filters** (4, 1.00; library, jinja)
  - **model** (4, 0.98; weights, model3)
  - **nth_value** (4, 1.00; nth, parentheses)
  - **ansi** (4, 0.87; intersect, set_expression)
  - **authorization** (4, 0.99; session, postgres)
  - **counter** (3, 0.99; limit, ansi)

total 21 s
