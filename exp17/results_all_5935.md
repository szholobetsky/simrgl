weights lexical / co-change / structural = 1 / 1 / 1
files 5935; views: lexical tf-idf, co-change (3450 past tasks <= 40 files), structural (19965 import/call/ref links); tree: 530 nodes, <= 7 children, leaves <= 25 files

## The project's own hierarchy: the smallest node holding >= 80 % of a slice

| slice | files | rubricator node (name) | size | purity | folder node | size | purity |
|---|---|---|---|---|---|---|---|
| dialect ansi | 421 | start (d4) | 3383 | 0.11 | test/fixtures/dialects/ansi | 419 | 1.00 |
| dialect athena | 103 | dialects (d3) | 3958 | 0.02 | test/fixtures/dialects/athena | 101 | 1.00 |
| dialect bigquery | 291 | start (d4) | 3383 | 0.07 | test/fixtures/dialects/bigquery | 289 | 1.00 |
| dialect clickhouse | 117 | start (d4) | 3383 | 0.03 | test/fixtures/dialects/clickhouse | 115 | 1.00 |
| dialect databricks | 121 | sqlfluff (d1) | 5640 | 0.02 | test/fixtures/dialects/databricks | 119 | 1.00 |
| dialect db2 | 47 | start (d4) | 3383 | 0.01 | test/fixtures/dialects/db2 | 45 | 1.00 |
| dialect doris | 95 | start (d4) | 3383 | 0.03 | test/fixtures/dialects/doris | 93 | 1.00 |
| dialect duckdb | 84 | start (d4) | 3383 | 0.02 | test/fixtures/dialects/duckdb | 83 | 1.00 |
| dialect exasol | 123 | sql (d0) | 5935 | 0.02 | test/fixtures/dialects/exasol | 121 | 1.00 |
| dialect flink | 36 | dialects (d3) | 3958 | 0.01 | test/fixtures/dialects/flink | 34 | 1.00 |
| dialect greenplum | 25 | start (d4) | 3383 | 0.01 | test/fixtures/dialects/greenplum | 23 | 1.00 |
| dialect hive | 95 | dialects (d3) | 3958 | 0.02 | test/fixtures/dialects/hive | 93 | 1.00 |
| dialect impala | 19 | dialects (d3) | 3958 | 0.00 | test/fixtures/dialects/impala | 17 | 1.00 |
| dialect mariadb | 449 | fixtures (d2) | 5295 | 0.08 | test/fixtures/dialects/mariadb | 447 | 1.00 |
| dialect materialize | 35 | fixtures (d2) | 5295 | 0.01 | test/fixtures/dialects/materialize | 33 | 1.00 |
| dialect mysql | 428 | fixtures (d2) | 5295 | 0.07 | test/fixtures/dialects/mysql | 426 | 1.00 |
| dialect oracle | 205 | dialects (d3) | 3958 | 0.05 | test/fixtures/dialects/oracle | 203 | 1.00 |
| dialect postgres | 343 | start (d4) | 3383 | 0.08 | test/fixtures/dialects/postgres | 341 | 1.00 |
| dialect redshift | 161 | fixtures (d2) | 5295 | 0.03 | test/fixtures/dialects/redshift | 159 | 1.00 |
| dialect snowflake | 480 | dialects (d3) | 3958 | 0.10 | test/fixtures/dialects/snowflake | 479 | 1.00 |
| dialect soql | 8 | start (d4) | 3383 | 0.00 | test/fixtures/dialects/soql | 7 | 1.00 |
| dialect sparksql | 269 | dialects (d3) | 3958 | 0.06 | test/fixtures/dialects/sparksql | 267 | 1.00 |
| dialect sqlite | 77 | start (d4) | 3383 | 0.02 | test/fixtures/dialects/sqlite | 75 | 1.00 |
| dialect starrocks | 33 | start (d4) | 3383 | 0.01 | test/fixtures/dialects/starrocks | 31 | 1.00 |
| dialect teradata | 38 | start (d4) | 3383 | 0.01 | test/fixtures/dialects/teradata | 37 | 1.00 |
| dialect trino | 51 | start (d4) | 3383 | 0.01 | test/fixtures/dialects/trino | 49 | 1.00 |
| dialect tsql | 365 | start (d4) | 3383 | 0.09 | test/fixtures/dialects/tsql | 363 | 1.00 |
| dialect vertica | 89 | start (d4) | 3383 | 0.02 | test/fixtures/dialects/vertica | 87 | 1.00 |
| rules aliasing | 22 | select (d3) | 959 | 0.02 | . | 5935 | 0.00 |
| rules ambiguous | 18 | select (d3) | 959 | 0.02 | . | 5935 | 0.00 |
| rules capitalisation | 11 | sqlfluff (d1) | 5640 | 0.00 | . | 5935 | 0.00 |
| rules convention | 26 | select (d3) | 959 | 0.03 | . | 5935 | 0.00 |
| rules jinja | 2 | select (d3) | 959 | 0.00 | . | 5935 | 0.00 |
| rules layout | 40 | select (d3) | 959 | 0.04 | . | 5935 | 0.01 |
| rules oracle | 2 | select (d3) | 959 | 0.00 | . | 5935 | 0.00 |
| rules postgres | 4 | select (d3) | 959 | 0.00 | . | 5935 | 0.00 |
| rules references | 14 | select (d3) | 959 | 0.01 | . | 5935 | 0.00 |
| rules structure | 24 | select (d3) | 959 | 0.02 | . | 5935 | 0.00 |
| rules tsql | 8 | select (d3) | 959 | 0.01 | . | 5935 | 0.00 |

rules: 11 slices; mean purity rubricator 0.02 vs folders 0.00; rubricator purer in 11; the node named after the slice in 0
dialect: 28 slices; mean purity rubricator 0.04 vs folders 1.00; rubricator purer in 0; the node named after the slice in 0

## The 100 latest tasks (exp16.5): one node holds >= 80 % of a task's files (existing at the cut)

| level / depth | rubricator nodes | tasks | folders | tasks |
|---|---|---|---|---|
| 1 | 7 | 92 | 12 | 51 |
| 2 | 21 | 92 | 32 | 45 |
| 3 | 27 | 76 | 47 | 44 |
| 4 | 39 | 47 | 118 | 16 |
| 5 | 86 | 40 | 49 | 0 |

## The 100 tasks, size-aware: the smallest node holding >= 80 % of a task's files

| tree | median size | tasks within <= 50 files | within <= 200 | within <= 1000 |
|---|---|---|---|---|
| rubricator | 131 | 45 | 53 | 67 |
| folders | 4557 | 6 | 38 | 48 |
| rubricator with files shuffled (5 runs, median of medians) | 3383 | | | |

## The tree, three levels (name, files, nameability; alternatives)

- **sql** (5935, 0.50; sqlfluff, file)
  - **sqlfluff** (5640, 0.16; tests, test)
    - **fixtures** (5295, 0.29; test, sqlfluff)
      - **dialects** (3958, 0.59; terminator, statement_terminator)
      - **select** (959, 0.15; table, foo)
      - **role** (172, 0.27; create, dialects)
      - **dialects** (85, 0.18; generate_parse_fixture_yml, altering)
      - **resignal** (48, 1.00; signal, mariadb)
      - **example** (42, 0.94; bigquery, example_dataset)
      - **table1** (31, 0.65; update, share)
    - **parser** (172, 0.42; src, dialect)
      - **lex** (41, 0.33; dialects, sqlfluffrs)
      - **sqlfluff** (30, 0.68; core, segments)
      - **variant** (27, 0.79; table, grammar)
      - **impl** (23, 0.65; clone, pub)
      - **test** (23, 0.44; file, source)
      - **capitalisation** (14, 0.99; words, policy)
      - **workspace** (14, 0.83; cargo, toml)
    - **show** (60, 0.89; database, dialects)
      - **show_statement** (21, 0.60; match, files)
      - **athena** (18, 0.25; sparksql, table)
      - **table** (11, 0.48; customer, sparksql)
      - **sam** (10, 0.77; suj, userdb)
    - **diagnostics** (32, 1.00; condition, variable)
      - **origin** (16, 0.46; class_origin, info)
      - **match** (10, 0.51; files, generate_parse_fixture_yml)
      - **numeric** (6, 0.31; local, session)
    - **sequence** (30, 0.88; seq, create)
      - **naked_identifier** (19, 0.57; match, files)
      - **table** (11, 0.49; next, value)
    - **prepare** (26, 0.99; statement, mariadb)
      - **statement_name** (15, 0.33; name, variable)
      - **segment** (11, 0.63; naked_identifier, match)
    - **sqlmesh** (25, 1.00; plugins, templater)
  - **sqlfluff** (124, 0.35; https, docs)
    - **rule** (28, 0.41; configuration, rst)
      - **files** (20, 0.45; sql, config)
      - **issues** (8, 0.56; base, plugin)
    - **hub** (24, 0.45; work, git)
    - **lint** (22, 0.56; project, sql)
    - **ubuntu** (18, 0.76; jobs, workflows)
    - **site** (12, 0.79; page, text)
    - **ansi** (11, 0.64; segments, dialect)
    - **readme** (9, 0.50; blob, including)
  - **csv** (76, 0.37; auto, quoted_literal)
    - **data** (18, 0.41; element, column)
    - **azure** (18, 0.84; core, net)
    - **redshift** (16, 0.86; iam_role, iam)
    - **stage** (16, 0.49; stage_path, comparison)
    - **start** (8, 0.60; mystage, end_bracket)
  - **script** (33, 0.62; word, exasol)
    - **create** (25, 0.84; function, replace)
    - **sqlcmd** (8, 0.25; tsql, folder_4)
  - **databricks** (21, 0.98; command, magic)
  - **truncate** (21, 0.99; table, truncate_table)
  - **some_table2** (20, 1.00; some_table1, some_table)

total 33 s
