weights lexical / co-change / structural = 0.2 / 1 / 1
files 5972; views: lexical tf-idf, co-change (3523 past tasks <= 40 files), structural (20028 import/call/ref links); tree: 516 nodes, <= 7 children, leaves <= 25 files

## The project's own hierarchy: the smallest node holding >= 80 % of a slice

| slice | files | rubricator node (name) | size | purity | folder node | size | purity |
|---|---|---|---|---|---|---|---|
| dialect ansi | 421 | dialects (d5) | 3466 | 0.10 | test/fixtures/dialects/ansi | 419 | 1.00 |
| dialect athena | 103 | sql (d4) | 4417 | 0.02 | test/fixtures/dialects/athena | 101 | 1.00 |
| dialect bigquery | 291 | dialects (d5) | 3466 | 0.07 | test/fixtures/dialects/bigquery | 289 | 1.00 |
| dialect clickhouse | 117 | dialects (d5) | 3466 | 0.03 | test/fixtures/dialects/clickhouse | 115 | 1.00 |
| dialect databricks | 121 | fixtures (d2) | 5529 | 0.02 | test/fixtures/dialects/databricks | 119 | 1.00 |
| dialect db2 | 47 | dialects (d5) | 3466 | 0.01 | test/fixtures/dialects/db2 | 45 | 1.00 |
| dialect doris | 95 | dialects (d5) | 3466 | 0.03 | test/fixtures/dialects/doris | 93 | 1.00 |
| dialect duckdb | 84 | dialects (d5) | 3466 | 0.02 | test/fixtures/dialects/duckdb | 83 | 1.00 |
| dialect exasol | 123 | test (d0) | 5972 | 0.02 | test/fixtures/dialects/exasol | 121 | 1.00 |
| dialect flink | 36 | sql (d4) | 4417 | 0.01 | test/fixtures/dialects/flink | 34 | 1.00 |
| dialect greenplum | 25 | dialects (d5) | 3466 | 0.01 | test/fixtures/dialects/greenplum | 23 | 1.00 |
| dialect hive | 95 | sql (d4) | 4417 | 0.02 | test/fixtures/dialects/hive | 93 | 1.00 |
| dialect impala | 19 | sql (d4) | 4417 | 0.00 | test/fixtures/dialects/impala | 17 | 1.00 |
| dialect mariadb | 449 | fixtures (d2) | 5529 | 0.07 | test/fixtures/dialects/mariadb | 447 | 1.00 |
| dialect materialize | 35 | fixtures (d2) | 5529 | 0.01 | test/fixtures/dialects/materialize | 33 | 1.00 |
| dialect mysql | 428 | fixtures (d2) | 5529 | 0.06 | test/fixtures/dialects/mysql | 426 | 1.00 |
| dialect oracle | 205 | select (d3) | 4911 | 0.04 | test/fixtures/dialects/oracle | 203 | 1.00 |
| dialect postgres | 343 | dialects (d5) | 3466 | 0.08 | test/fixtures/dialects/postgres | 341 | 1.00 |
| dialect redshift | 161 | fixtures (d2) | 5529 | 0.03 | test/fixtures/dialects/redshift | 159 | 1.00 |
| dialect snowflake | 481 | fixtures (d2) | 5529 | 0.08 | test/fixtures/dialects/snowflake | 479 | 1.00 |
| dialect soql | 8 | select (d7) | 435 | 0.02 | test/fixtures/dialects/soql | 7 | 1.00 |
| dialect sparksql | 269 | sql (d4) | 4417 | 0.06 | test/fixtures/dialects/sparksql | 267 | 1.00 |
| dialect sqlite | 77 | dialects (d5) | 3466 | 0.02 | test/fixtures/dialects/sqlite | 75 | 1.00 |
| dialect starrocks | 33 | create (d6) | 173 | 0.18 | test/fixtures/dialects/starrocks | 31 | 1.00 |
| dialect teradata | 38 | dialects (d5) | 3466 | 0.01 | test/fixtures/dialects/teradata | 37 | 1.00 |
| dialect trino | 51 | dialects (d5) | 3466 | 0.01 | test/fixtures/dialects/trino | 49 | 1.00 |
| dialect tsql | 365 | dialects (d5) | 3466 | 0.09 | test/fixtures/dialects/tsql | 363 | 1.00 |
| dialect vertica | 89 | dialects (d5) | 3466 | 0.02 | test/fixtures/dialects/vertica | 87 | 1.00 |
| rules aliasing | 22 | rules (d5) | 282 | 0.08 | . | 5972 | 0.00 |
| rules ambiguous | 18 | rules (d5) | 282 | 0.06 | . | 5972 | 0.00 |
| rules capitalisation | 11 | rules (d5) | 282 | 0.04 | . | 5972 | 0.00 |
| rules convention | 26 | rules (d5) | 282 | 0.09 | . | 5972 | 0.00 |
| rules jinja | 2 | rules (d5) | 282 | 0.01 | . | 5972 | 0.00 |
| rules layout | 40 | rules (d5) | 282 | 0.14 | . | 5972 | 0.01 |
| rules oracle | 2 | rules (d5) | 282 | 0.01 | . | 5972 | 0.00 |
| rules postgres | 4 | baserule (d6) | 49 | 0.08 | . | 5972 | 0.00 |
| rules references | 14 | rules (d5) | 282 | 0.04 | . | 5972 | 0.00 |
| rules structure | 24 | rules (d5) | 282 | 0.08 | . | 5972 | 0.00 |
| rules tsql | 8 | rules (d5) | 282 | 0.03 | . | 5972 | 0.00 |

rules: 11 slices; mean purity rubricator 0.06 vs folders 0.00; rubricator purer in 11; the node named after the slice in 0
dialect: 28 slices; mean purity rubricator 0.04 vs folders 1.00; rubricator purer in 0; the node named after the slice in 0

## The 100 latest tasks (exp16.5): one node holds >= 80 % of a task's files (existing at the cut)

| level / depth | rubricator nodes | tasks | folders | tasks |
|---|---|---|---|---|
| 1 | 7 | 100 | 12 | 48 |
| 2 | 15 | 95 | 34 | 41 |
| 3 | 19 | 87 | 49 | 39 |
| 4 | 39 | 76 | 119 | 10 |
| 5 | 56 | 66 | 49 | 0 |

## The 100 tasks, size-aware: the smallest node holding >= 80 % of a task's files

| tree | median size | tasks within <= 50 files | within <= 200 | within <= 1000 |
|---|---|---|---|---|
| rubricator | 189 | 42 | 51 | 67 |
| folders | 5972 | 7 | 41 | 45 |
| rubricator with files shuffled (5 runs, median of medians) | 3942 | | | |

## The tree, three levels (name, files, nameability; alternatives)

- **test** (5972, 0.92; sql, fixtures)
  - **file** (5801, 0.22; sqlfluff, files)
    - **fixtures** (5529, 0.33; test, sql)
      - **select** (4911, 0.23; sqlfluff, select_clause_element)
      - **snowflake** (213, 0.89; auto, object)
      - **role** (152, 0.30; dialects, adding)
      - **dialects** (103, 0.20; fixtures, sql)
      - **keyword** (74, 0.24; dialects, database)
      - **curcursor** (50, 0.44; fetch, close)
      - **sqlmesh** (26, 1.00; plugins, templater)
    - **sqlfluff** (133, 0.36; main, docs)
      - **docsv** (27, 0.68; shared, site)
      - **yml** (24, 0.59; workflows, ubuntu)
      - **rule** (18, 0.54; allows, rules)
      - **quality** (18, 0.67; changes, full)
      - **docsv** (17, 0.58; scripts, lines)
      - **rst** (17, 0.59; source, violations)
      - **available** (12, 0.44; install, python)
    - **statement** (46, 0.34; prepare, statement_terminator)
      - **prepare** (20, 0.65; dynam, mariadb)
      - **statement_name** (15, 0.52; name, execute)
      - **prepared** (11, 0.53; execute, stmt)
    - **snowflake** (28, 0.90; dcm, define)
      - **define** (24, 0.50; dcm, project)
      - **error** (4, 0.50; level, exists)
    - **table1** (25, 0.74; for_clause, update)
    - **sequence** (20, 0.96; increment, exists)
    - **databricks** (20, 0.97; command, magic)
  - **resignal** (48, 1.00; signal, resignal_segment)
    - **testcondition** (21, 0.38; name, mysql)
    - **sqlstate** (16, 1.00; s02, condition)
    - **info** (11, 0.86; message, message_text)
  - **word** (38, 0.55; run, quote)
    - **exasol** (25, 0.66; replace, script)
    - **statement_terminator** (13, 0.77; materialize, object)
  - **diagnostics** (32, 1.00; condition, variable)
    - **origin** (16, 0.38; class_origin, info)
    - **terminator** (10, 0.51; get_diagnostics_segment, adding)
    - **numeric** (6, 0.31; session, local)
  - **truncate** (21, 0.99; table, truncate_table)
  - **some_table1** (20, 1.00; some_table2, some_table)
  - **redshift** (12, 0.97; datashare, salesshare)

total 32 s
