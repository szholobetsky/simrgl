weights lexical / co-change / structural = 1 / 1 / 1
files 5972; views: lexical tf-idf, co-change (3523 past tasks <= 40 files), structural (20028 import/call/ref links); tree: 543 nodes, <= 7 children, leaves <= 25 files

## The project's own hierarchy: the smallest node holding >= 80 % of a slice

| slice | files | rubricator node (name) | size | purity | folder node | size | purity |
|---|---|---|---|---|---|---|---|
| dialect ansi | 421 | table (d4) | 3360 | 0.11 | test/fixtures/dialects/ansi | 419 | 1.00 |
| dialect athena | 103 | dialects (d3) | 3931 | 0.02 | test/fixtures/dialects/athena | 101 | 1.00 |
| dialect bigquery | 291 | table (d4) | 3360 | 0.07 | test/fixtures/dialects/bigquery | 289 | 1.00 |
| dialect clickhouse | 117 | table (d4) | 3360 | 0.03 | test/fixtures/dialects/clickhouse | 115 | 1.00 |
| dialect databricks | 121 | sqlfluff (d1) | 5772 | 0.02 | test/fixtures/dialects/databricks | 119 | 1.00 |
| dialect db2 | 47 | table (d4) | 3360 | 0.01 | test/fixtures/dialects/db2 | 45 | 1.00 |
| dialect doris | 95 | table (d4) | 3360 | 0.03 | test/fixtures/dialects/doris | 93 | 1.00 |
| dialect duckdb | 84 | table (d4) | 3360 | 0.02 | test/fixtures/dialects/duckdb | 83 | 1.00 |
| dialect exasol | 123 | file (d0) | 5972 | 0.02 | test/fixtures/dialects/exasol | 121 | 1.00 |
| dialect flink | 36 | dialects (d3) | 3931 | 0.01 | test/fixtures/dialects/flink | 34 | 1.00 |
| dialect greenplum | 25 | table (d4) | 3360 | 0.01 | test/fixtures/dialects/greenplum | 23 | 1.00 |
| dialect hive | 95 | table (d4) | 3360 | 0.03 | test/fixtures/dialects/hive | 93 | 1.00 |
| dialect impala | 19 | table (d4) | 3360 | 0.01 | test/fixtures/dialects/impala | 17 | 1.00 |
| dialect mariadb | 449 | fixtures (d2) | 5368 | 0.08 | test/fixtures/dialects/mariadb | 447 | 1.00 |
| dialect materialize | 35 | table (d4) | 3360 | 0.01 | test/fixtures/dialects/materialize | 33 | 1.00 |
| dialect mysql | 428 | fixtures (d2) | 5368 | 0.07 | test/fixtures/dialects/mysql | 426 | 1.00 |
| dialect oracle | 205 | dialects (d3) | 3931 | 0.05 | test/fixtures/dialects/oracle | 203 | 1.00 |
| dialect postgres | 343 | table (d4) | 3360 | 0.08 | test/fixtures/dialects/postgres | 341 | 1.00 |
| dialect redshift | 161 | fixtures (d2) | 5368 | 0.03 | test/fixtures/dialects/redshift | 159 | 1.00 |
| dialect snowflake | 481 | fixtures (d2) | 5368 | 0.08 | test/fixtures/dialects/snowflake | 479 | 1.00 |
| dialect soql | 8 | file (d5) | 1796 | 0.00 | test/fixtures/dialects/soql | 7 | 1.00 |
| dialect sparksql | 269 | table (d4) | 3360 | 0.07 | test/fixtures/dialects/sparksql | 267 | 1.00 |
| dialect sqlite | 77 | table (d4) | 3360 | 0.02 | test/fixtures/dialects/sqlite | 75 | 1.00 |
| dialect starrocks | 33 | table (d4) | 3360 | 0.01 | test/fixtures/dialects/starrocks | 31 | 1.00 |
| dialect teradata | 38 | table (d4) | 3360 | 0.01 | test/fixtures/dialects/teradata | 37 | 1.00 |
| dialect trino | 51 | table (d4) | 3360 | 0.01 | test/fixtures/dialects/trino | 49 | 1.00 |
| dialect tsql | 365 | dialects (d3) | 3931 | 0.08 | test/fixtures/dialects/tsql | 363 | 1.00 |
| dialect vertica | 89 | table (d4) | 3360 | 0.03 | test/fixtures/dialects/vertica | 87 | 1.00 |
| rules aliasing | 22 | rules (d4) | 205 | 0.11 | . | 5972 | 0.00 |
| rules ambiguous | 18 | rules (d4) | 205 | 0.09 | . | 5972 | 0.00 |
| rules capitalisation | 11 | sqlfluff (d1) | 5772 | 0.00 | . | 5972 | 0.00 |
| rules convention | 26 | rules (d4) | 205 | 0.13 | . | 5972 | 0.00 |
| rules jinja | 2 | select (d3) | 959 | 0.00 | . | 5972 | 0.00 |
| rules layout | 40 | rules (d4) | 205 | 0.19 | . | 5972 | 0.01 |
| rules oracle | 2 | rules (d4) | 205 | 0.01 | . | 5972 | 0.00 |
| rules postgres | 4 | rules (d4) | 205 | 0.02 | . | 5972 | 0.00 |
| rules references | 14 | rules (d4) | 205 | 0.07 | . | 5972 | 0.00 |
| rules structure | 24 | rules (d4) | 205 | 0.11 | . | 5972 | 0.00 |
| rules tsql | 8 | rules (d4) | 205 | 0.04 | . | 5972 | 0.00 |

rules: 11 slices; mean purity rubricator 0.07 vs folders 0.00; rubricator purer in 11; the node named after the slice in 0
dialect: 28 slices; mean purity rubricator 0.04 vs folders 1.00; rubricator purer in 0; the node named after the slice in 0

## The 100 latest tasks (exp16.5): one node holds >= 80 % of a task's files (existing at the cut)

| level / depth | rubricator nodes | tasks | folders | tasks |
|---|---|---|---|---|
| 1 | 7 | 93 | 12 | 48 |
| 2 | 17 | 86 | 34 | 41 |
| 3 | 25 | 68 | 49 | 39 |
| 4 | 48 | 56 | 119 | 10 |
| 5 | 99 | 39 | 49 | 0 |

## The 100 tasks, size-aware: the smallest node holding >= 80 % of a task's files

| tree | median size | tasks within <= 50 files | within <= 200 | within <= 1000 |
|---|---|---|---|---|
| rubricator | 205 | 39 | 45 | 60 |
| folders | 5972 | 7 | 41 | 45 |
| rubricator with files shuffled (5 runs, median of medians) | 4650 | | | |

## The tree, three levels (name, files, nameability; alternatives)

- **file** (5972, 0.45; sqlfluff, run)
  - **sqlfluff** (5772, 0.20; tests, python)
    - **fixtures** (5368, 0.32; test, sqlfluff)
      - **dialects** (3931, 0.31; fixtures, sql)
      - **select** (959, 0.09; table, sqlfluff)
      - **snowflake** (176, 0.94; reference, statement_terminator)
      - **create** (172, 0.19; dialects, adding)
      - **curcursor** (51, 0.70; mariadb, mysql)
      - **resignal** (48, 1.00; signal, resignal_segment)
      - **table1** (31, 0.66; update, share)
    - **name** (225, 0.28; python, path)
      - **sqlfluffrs** (46, 0.62; lexer, rust)
      - **example** (44, 0.54; default, configuration)
      - **result** (36, 0.47; match, string)
      - **project** (34, 0.67; guide, com)
      - **docs** (26, 0.55; source, files)
      - **workflows** (25, 0.62; github, actions)
      - **detection** (14, 0.97; words, policy)
    - **show** (60, 0.89; database, dialects)
      - **show_statement** (25, 0.53; keyword, parse)
      - **tables** (24, 0.25; sparksql, database)
      - **table** (11, 0.48; customer, sparksql)
    - **diagnostics** (32, 1.00; condition, variable)
      - **parse** (24, 0.44; file, fixture)
      - **session** (8, 0.42; mariadb, mysql)
    - **name** (31, 0.34; sqlmesh, models)
      - **sqlmesh** (25, 0.67; templater, sqlfluff)
      - **errors** (6, 0.61; created, dialects)
    - **sequence** (30, 0.88; seq, create)
      - **parse** (19, 0.57; file, fixture)
      - **table** (11, 0.49; value, next)
    - **prepare** (26, 0.99; statement, deallocate)
      - **statement_name** (14, 0.36; name, variable)
      - **segment** (12, 0.57; parse, file)
  - **quoted_literal** (74, 0.31; auto, quoted)
    - **azure** (25, 0.66; storage, core)
    - **stage** (18, 0.45; stage_path, data)
    - **comment** (13, 0.63; replace, root)
    - **iam_role** (10, 0.74; redshift, secret)
    - **redshift** (8, 0.77; default, iam_role)
  - **docsv** (38, 0.91; vitepress, vite)
    - **root** (16, 0.63; builds, site)
    - **env** (12, 0.56; lines, sql)
    - **reader** (10, 0.66; theme, label)
  - **script** (27, 0.98; exasol, create)
    - **dot** (15, 0.61; script_content, content)
    - **varchar** (12, 0.24; replace, segment)
  - **truncate** (21, 0.99; table, truncate_table)
  - **some_table2** (20, 1.00; some_table1, some_table)
  - **databricks** (20, 0.98; command, magic)

total 30 s
