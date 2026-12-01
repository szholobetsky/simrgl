weights lexical / co-change / structural = 0.2 / 1 / 1
files 5935; views: lexical tf-idf, co-change (3450 past tasks <= 40 files), structural (19965 import/call/ref links); tree: 509 nodes, <= 7 children, leaves <= 25 files

## The project's own hierarchy: the smallest node holding >= 80 % of a slice

| slice | files | rubricator node (name) | size | purity | folder node | size | purity |
|---|---|---|---|---|---|---|---|
| dialect ansi | 421 | table (d5) | 3676 | 0.09 | test/fixtures/dialects/ansi | 419 | 1.00 |
| dialect athena | 103 | table (d4) | 4477 | 0.02 | test/fixtures/dialects/athena | 101 | 1.00 |
| dialect bigquery | 291 | table (d5) | 3676 | 0.07 | test/fixtures/dialects/bigquery | 289 | 1.00 |
| dialect clickhouse | 117 | table (d5) | 3676 | 0.03 | test/fixtures/dialects/clickhouse | 115 | 1.00 |
| dialect databricks | 121 | fixtures (d2) | 5390 | 0.02 | test/fixtures/dialects/databricks | 119 | 1.00 |
| dialect db2 | 47 | table (d5) | 3676 | 0.01 | test/fixtures/dialects/db2 | 45 | 1.00 |
| dialect doris | 95 | table (d5) | 3676 | 0.03 | test/fixtures/dialects/doris | 93 | 1.00 |
| dialect duckdb | 84 | table (d5) | 3676 | 0.02 | test/fixtures/dialects/duckdb | 83 | 1.00 |
| dialect exasol | 123 | test (d0) | 5935 | 0.02 | test/fixtures/dialects/exasol | 121 | 1.00 |
| dialect flink | 36 | table (d4) | 4477 | 0.01 | test/fixtures/dialects/flink | 34 | 1.00 |
| dialect greenplum | 25 | table (d5) | 3676 | 0.01 | test/fixtures/dialects/greenplum | 23 | 1.00 |
| dialect hive | 95 | table (d5) | 3676 | 0.02 | test/fixtures/dialects/hive | 93 | 1.00 |
| dialect impala | 19 | computed (d7) | 190 | 0.08 | test/fixtures/dialects/impala | 17 | 1.00 |
| dialect mariadb | 449 | fixtures (d2) | 5390 | 0.07 | test/fixtures/dialects/mariadb | 447 | 1.00 |
| dialect materialize | 35 | fixtures (d2) | 5390 | 0.01 | test/fixtures/dialects/materialize | 33 | 1.00 |
| dialect mysql | 428 | fixtures (d2) | 5390 | 0.07 | test/fixtures/dialects/mysql | 426 | 1.00 |
| dialect oracle | 205 | sqlfluff (d3) | 4991 | 0.04 | test/fixtures/dialects/oracle | 203 | 1.00 |
| dialect postgres | 343 | table (d5) | 3676 | 0.08 | test/fixtures/dialects/postgres | 341 | 1.00 |
| dialect redshift | 161 | fixtures (d2) | 5390 | 0.03 | test/fixtures/dialects/redshift | 159 | 1.00 |
| dialect snowflake | 480 | fixtures (d2) | 5390 | 0.07 | test/fixtures/dialects/snowflake | 479 | 1.00 |
| dialect soql | 8 | table (d7) | 88 | 0.08 | test/fixtures/dialects/soql | 7 | 1.00 |
| dialect sparksql | 269 | table (d5) | 3676 | 0.06 | test/fixtures/dialects/sparksql | 267 | 1.00 |
| dialect sqlite | 77 | table (d5) | 3676 | 0.02 | test/fixtures/dialects/sqlite | 75 | 1.00 |
| dialect starrocks | 33 | create (d6) | 189 | 0.16 | test/fixtures/dialects/starrocks | 31 | 1.00 |
| dialect teradata | 38 | table (d5) | 3676 | 0.01 | test/fixtures/dialects/teradata | 37 | 1.00 |
| dialect trino | 51 | table (d5) | 3676 | 0.01 | test/fixtures/dialects/trino | 49 | 1.00 |
| dialect tsql | 365 | table (d5) | 3676 | 0.08 | test/fixtures/dialects/tsql | 363 | 1.00 |
| dialect vertica | 89 | table (d5) | 3676 | 0.02 | test/fixtures/dialects/vertica | 87 | 1.00 |
| rules aliasing | 22 | rules (d6) | 231 | 0.09 | . | 5935 | 0.00 |
| rules ambiguous | 18 | rules (d6) | 231 | 0.07 | . | 5935 | 0.00 |
| rules capitalisation | 11 | rules (d6) | 231 | 0.04 | . | 5935 | 0.00 |
| rules convention | 26 | rules (d6) | 231 | 0.11 | . | 5935 | 0.00 |
| rules jinja | 2 | rules (d6) | 231 | 0.01 | . | 5935 | 0.00 |
| rules layout | 40 | rules (d6) | 231 | 0.14 | . | 5935 | 0.01 |
| rules oracle | 2 | rules (d6) | 231 | 0.01 | . | 5935 | 0.00 |
| rules postgres | 4 | rules (d6) | 231 | 0.02 | . | 5935 | 0.00 |
| rules references | 14 | rules (d6) | 231 | 0.05 | . | 5935 | 0.00 |
| rules structure | 24 | rules (d6) | 231 | 0.10 | . | 5935 | 0.00 |
| rules tsql | 8 | rules (d6) | 231 | 0.03 | . | 5935 | 0.00 |

rules: 11 slices; mean purity rubricator 0.06 vs folders 0.00; rubricator purer in 11; the node named after the slice in 0
dialect: 28 slices; mean purity rubricator 0.04 vs folders 1.00; rubricator purer in 0; the node named after the slice in 0

## The 100 latest tasks (exp16.5): one node holds >= 80 % of a task's files (existing at the cut)

| level / depth | rubricator nodes | tasks | folders | tasks |
|---|---|---|---|---|
| 1 | 7 | 97 | 12 | 51 |
| 2 | 15 | 91 | 32 | 45 |
| 3 | 23 | 85 | 47 | 44 |
| 4 | 41 | 78 | 118 | 16 |
| 5 | 36 | 70 | 49 | 0 |

## The 100 tasks, size-aware: the smallest node holding >= 80 % of a task's files

| tree | median size | tasks within <= 50 files | within <= 200 | within <= 1000 |
|---|---|---|---|---|
| rubricator | 169 | 39 | 54 | 65 |
| folders | 4557 | 6 | 38 | 48 |
| rubricator with files shuffled (5 runs, median of medians) | 3676 | | | |

## The tree, three levels (name, files, nameability; alternatives)

- **test** (5935, 0.92; sql, fixtures)
  - **sqlfluff** (5765, 0.23; file, files)
    - **fixtures** (5390, 0.28; test, tests)
      - **sqlfluff** (4991, 0.22; yml, file)
      - **dialects** (104, 0.19; fixtures, sql)
      - **auto** (99, 0.26; tests, hash)
      - **table1** (65, 0.45; mariadb, mysql)
      - **show** (55, 0.98; keyword, dialects)
      - **curcursor** (50, 0.50; fetch, close)
      - **sqlmesh** (26, 1.00; plugins, templater)
    - **sqlfluff** (188, 0.23; path, docs)
      - **default** (38, 0.47; configuration, multiple)
      - **working** (32, 0.43; build, package)
      - **yml** (31, 0.50; workflows, github)
      - **script** (27, 0.51; scripts, build)
      - **dialects** (26, 0.48; ansi, test)
      - **rst** (19, 0.52; pre, rules)
      - **sqlfluffignore** (15, 0.95; fixtures, linter)
    - **object** (70, 0.33; object_reference, raw_comparison_operator)
      - **data** (23, 0.40; replace, pattern)
      - **copy** (23, 0.66; file_format, path)
      - **tsql** (16, 0.96; credential, scoped)
      - **azure_tenant_id** (8, 0.94; tenant, role)
    - **prepare** (47, 0.33; statement, statement_terminator)
      - **statement_name** (21, 0.37; name, execute)
      - **prepare** (14, 0.55; segment, dynam)
      - **execute** (12, 0.54; prepared, stmt)
    - **snowflake** (28, 0.90; dcm, define)
      - **define** (24, 0.50; project, dcm)
      - **create** (4, 0.50; my_dcm_project, level)
    - **databricks** (22, 0.98; command, magic)
    - **sequence** (20, 0.96; increment, exists)
  - **resignal** (48, 1.00; signal, mariadb)
    - **name** (22, 0.36; testcondition, mariadb)
    - **s02** (16, 1.00; sqlstate, condition)
    - **message** (10, 0.84; text, message_text)
  - **word** (37, 0.55; run, script)
    - **exasol** (25, 0.64; replace, script)
    - **statement_terminator** (12, 0.75; materialize, object)
  - **diagnostics** (32, 1.00; condition, variable)
    - **yml** (18, 0.48; please, fixture)
    - **session** (8, 0.69; info, origin)
    - **numeric** (6, 0.31; local, session)
  - **truncate** (21, 0.99; table, truncate_table)
  - **some_table2** (20, 1.00; some_table1, some_table)
  - **redshift** (12, 0.97; datashare, salesshare)

total 36 s
