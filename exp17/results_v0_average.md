files 5935; views: lexical tf-idf, co-change (3450 past tasks <= 40 files), structural (19965 import/call/ref links); tree: 639 nodes, <= 7 children, leaves <= 25 files

## The project's own hierarchy: the smallest node holding >= 80 % of a slice

| slice | files | rubricator node (name) | size | purity | folder node | size | purity |
|---|---|---|---|---|---|---|---|
| dialect ansi | 421 | identifier (d4) | 5651 | 0.07 | test/fixtures/dialects/ansi | 419 | 1.00 |
| dialect athena | 103 | identifier (d4) | 5651 | 0.02 | test/fixtures/dialects/athena | 101 | 1.00 |
| dialect bigquery | 291 | identifier (d4) | 5651 | 0.05 | test/fixtures/dialects/bigquery | 289 | 1.00 |
| dialect clickhouse | 117 | element (d5) | 3562 | 0.03 | test/fixtures/dialects/clickhouse | 115 | 1.00 |
| dialect databricks | 121 | identifier (d4) | 5651 | 0.02 | test/fixtures/dialects/databricks | 119 | 1.00 |
| dialect db2 | 47 | identifier (d4) | 5651 | 0.01 | test/fixtures/dialects/db2 | 45 | 1.00 |
| dialect doris | 95 | dialects (d6) | 1047 | 0.09 | test/fixtures/dialects/doris | 93 | 1.00 |
| dialect duckdb | 84 | element (d5) | 3562 | 0.02 | test/fixtures/dialects/duckdb | 83 | 1.00 |
| dialect exasol | 123 | identifier (d4) | 5651 | 0.02 | test/fixtures/dialects/exasol | 121 | 1.00 |
| dialect flink | 36 | dialects (d6) | 1047 | 0.03 | test/fixtures/dialects/flink | 34 | 1.00 |
| dialect greenplum | 25 | identifier (d4) | 5651 | 0.00 | test/fixtures/dialects/greenplum | 23 | 1.00 |
| dialect hive | 95 | element (d5) | 3562 | 0.02 | test/fixtures/dialects/hive | 93 | 1.00 |
| dialect impala | 19 | impala (d9) | 16 | 1.00 | test/fixtures/dialects/impala | 17 | 1.00 |
| dialect mariadb | 449 | identifier (d4) | 5651 | 0.06 | test/fixtures/dialects/mariadb | 447 | 1.00 |
| dialect materialize | 35 | identifier (d4) | 5651 | 0.01 | test/fixtures/dialects/materialize | 33 | 1.00 |
| dialect mysql | 428 | identifier (d4) | 5651 | 0.06 | test/fixtures/dialects/mysql | 426 | 1.00 |
| dialect oracle | 205 | identifier (d4) | 5651 | 0.04 | test/fixtures/dialects/oracle | 203 | 1.00 |
| dialect postgres | 343 | identifier (d4) | 5651 | 0.06 | test/fixtures/dialects/postgres | 341 | 1.00 |
| dialect redshift | 161 | identifier (d4) | 5651 | 0.03 | test/fixtures/dialects/redshift | 159 | 1.00 |
| dialect snowflake | 480 | identifier (d4) | 5651 | 0.08 | test/fixtures/dialects/snowflake | 479 | 1.00 |
| dialect soql | 8 | soql (d8) | 22 | 0.36 | test/fixtures/dialects/soql | 7 | 1.00 |
| dialect sparksql | 269 | identifier (d4) | 5651 | 0.04 | test/fixtures/dialects/sparksql | 267 | 1.00 |
| dialect sqlite | 77 | element (d5) | 3562 | 0.02 | test/fixtures/dialects/sqlite | 75 | 1.00 |
| dialect starrocks | 33 | dialects (d6) | 1047 | 0.03 | test/fixtures/dialects/starrocks | 31 | 1.00 |
| dialect teradata | 38 | identifier (d4) | 5651 | 0.01 | test/fixtures/dialects/teradata | 37 | 1.00 |
| dialect trino | 51 | identifier (d4) | 5651 | 0.01 | test/fixtures/dialects/trino | 49 | 1.00 |
| dialect tsql | 365 | identifier (d4) | 5651 | 0.06 | test/fixtures/dialects/tsql | 363 | 1.00 |
| dialect vertica | 89 | identifier (d4) | 5651 | 0.02 | test/fixtures/dialects/vertica | 87 | 1.00 |
| rules aliasing | 22 | rules (d8) | 139 | 0.14 | . | 5935 | 0.00 |
| rules ambiguous | 18 | element (d5) | 3562 | 0.01 | . | 5935 | 0.00 |
| rules capitalisation | 11 | policy (d9) | 25 | 0.36 | . | 5935 | 0.00 |
| rules convention | 26 | rules (d8) | 139 | 0.17 | . | 5935 | 0.00 |
| rules jinja | 2 | fix_str (d9) | 58 | 0.03 | . | 5935 | 0.00 |
| rules layout | 40 | dialect (d7) | 686 | 0.05 | . | 5935 | 0.01 |
| rules oracle | 2 | dialect (d7) | 686 | 0.00 | . | 5935 | 0.00 |
| rules postgres | 4 | force_enable (d9) | 9 | 0.44 | . | 5935 | 0.00 |
| rules references | 14 | references (d9) | 36 | 0.39 | . | 5935 | 0.00 |
| rules structure | 24 | ansi (d6) | 1326 | 0.02 | . | 5935 | 0.00 |
| rules tsql | 8 | identifier (d4) | 5651 | 0.00 | . | 5935 | 0.00 |

rules: 11 slices; mean purity rubricator 0.15 vs folders 0.00; rubricator purer in 11; the node named after the slice in 1
dialect: 28 slices; mean purity rubricator 0.08 vs folders 1.00; rubricator purer in 0; the node named after the slice in 2

## The 100 latest tasks (exp16.5): one node holds >= 80 % of a task's files (existing at the cut)

| level / depth | rubricator nodes | tasks | folders | tasks |
|---|---|---|---|---|
| 1 | 7 | 97 | 12 | 51 |
| 2 | 7 | 97 | 32 | 45 |
| 3 | 7 | 97 | 47 | 44 |
| 4 | 7 | 96 | 118 | 16 |
| 5 | 23 | 88 | 49 | 0 |

## The tree, three levels (name, files, nameability; alternatives)

- **dialects** (5935, 0.75; )
  - **dialects** (5925, 0.08; )
    - **dialects** (5913, 0.00; )
      - **?** (5900, 0.00; )
      - **varchar** (3, 0.94; ansi, create)
      - **drop** (3, 0.92; ansi, view)
      - **ansi** (2, 0.87; create, database)
      - **union** (2, 0.95; ansi, dialects)
      - **reconfigure** (2, 1.00; override, tsql)
      - **drop** (1, 0.92; alter, exists)
    - **dialect** (6, 0.92; dialects, bigquery)
    - **nbar** (2, 1.00; sparksql, col)
    - **bar** (1, 0.92; join, ansi)
    - **union** (1, 0.95; snowflake, order)
    - **union** (1, 0.95; sparksql, col)
    - **table1** (1, 0.93; snowflake, dialects)
  - **mariadb** (4, 0.46; dialect, sparksql)
  - **sparksql** (2, 0.95; integer, parse)
  - **table1** (1, 0.93; update, mysql)
  - **table1** (1, 0.93; mariadb, update)
  - **table1** (1, 0.93; update, mysql)
  - **table1** (1, 0.93; mariadb, update)

total 22 s
