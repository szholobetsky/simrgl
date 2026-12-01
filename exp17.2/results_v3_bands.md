# exp17.2 — rubricator v3: split by the bands of a word's share (RUBRICATOR §4c)

v3.1 = v3 + an identity (ecotone) split first — the files without the node's strongest new identity word form another child — and boundary words taken from the path only (where the project put a file), defined names kept for names and descent. v3 alone: results_v3_bands.md.

No word list of any kind. Compared with exp17.1 (v2: change clusters only) and the folder tree.

## Thresholds > 0.5 identity, 0.1–0.5 entities — 743 nodes (0 identity splits, 145 band splits, 36 cluster splits)

(a) slices: rules purity **0.00**, named 0/11; dialects purity **0.03**, named 0/28 (v2: exp17.1/results.md; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (69): median smallest node **5972** (folders 5972); within ≤ 50: 8; ≤ 200: 10; smaller than the folder / larger: 25 / 10

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 13 / **7** | 15 / **8** |
| Claude's paraphrases | 7 / **1** | 14 / **4** |
| qwen's paraphrases | 9 / **2** | 15 / **6** |

<details><summary>slices, one by one</summary>

| slice | files | v3 node | size | purity | folder size | folder purity |
|---|---|---|---|---|---|---|
| dialect ansi | 421 | test (d0) | 5972 | 0.07 | 419 | 1.00 |
| dialect athena | 103 | test (d0) | 5972 | 0.02 | 101 | 1.00 |
| dialect bigquery | 291 | test (d0) | 5972 | 0.05 | 289 | 1.00 |
| dialect clickhouse | 117 | test (d0) | 5972 | 0.02 | 115 | 1.00 |
| dialect databricks | 121 | test (d0) | 5972 | 0.02 | 119 | 1.00 |
| dialect db2 | 47 | test (d0) | 5972 | 0.01 | 45 | 1.00 |
| dialect doris | 95 | test (d0) | 5972 | 0.02 | 93 | 1.00 |
| dialect duckdb | 84 | test (d0) | 5972 | 0.01 | 83 | 1.00 |
| dialect exasol | 123 | test (d0) | 5972 | 0.02 | 121 | 1.00 |
| dialect flink | 36 | test (d0) | 5972 | 0.01 | 34 | 1.00 |
| dialect greenplum | 25 | test (d0) | 5972 | 0.00 | 23 | 1.00 |
| dialect hive | 95 | test (d0) | 5972 | 0.02 | 93 | 1.00 |
| dialect impala | 19 | test (d0) | 5972 | 0.00 | 17 | 1.00 |
| dialect mariadb | 449 | test (d0) | 5972 | 0.08 | 447 | 1.00 |
| dialect materialize | 35 | test (d0) | 5972 | 0.01 | 33 | 1.00 |
| dialect mysql | 428 | test (d0) | 5972 | 0.07 | 426 | 1.00 |
| dialect oracle | 205 | test (d0) | 5972 | 0.03 | 203 | 1.00 |
| dialect postgres | 343 | test (d0) | 5972 | 0.06 | 341 | 1.00 |
| dialect redshift | 161 | test (d0) | 5972 | 0.03 | 159 | 1.00 |
| dialect snowflake | 481 | test (d0) | 5972 | 0.08 | 479 | 1.00 |
| dialect soql | 8 | test (d0) | 5972 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | test (d0) | 5972 | 0.05 | 267 | 1.00 |
| dialect sqlite | 77 | test (d0) | 5972 | 0.01 | 75 | 1.00 |
| dialect starrocks | 33 | test (d0) | 5972 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | test (d0) | 5972 | 0.01 | 37 | 1.00 |
| dialect trino | 51 | test (d0) | 5972 | 0.01 | 49 | 1.00 |
| dialect tsql | 365 | test (d0) | 5972 | 0.06 | 363 | 1.00 |
| dialect vertica | 89 | test (d0) | 5972 | 0.01 | 87 | 1.00 |
| rules aliasing | 22 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules ambiguous | 18 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules capitalisation | 11 | sql (d1) | 2459 | 0.00 | 5972 | 0.00 |
| rules convention | 26 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules jinja | 2 | sql (d1) | 2459 | 0.00 | 5972 | 0.00 |
| rules layout | 40 | test (d0) | 5972 | 0.01 | 5972 | 0.01 |
| rules oracle | 2 | sql (d1) | 2459 | 0.00 | 5972 | 0.00 |
| rules postgres | 4 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules references | 14 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules structure | 24 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules tsql | 8 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |

</details>

### The tree (author's thresholds), four levels

- **test** (5972; cluster/other; identity: test, fixtures, dialects)
  - **select** (852; band; identity: )
    - **ansi** (197; band; identity: )
      - **simple** (25; band; identity: )
      - **table** (25; band; identity: create, group, column, clause)
      - **clause** (4; band; identity: )
      - **fixtures** (143; cluster/other; identity: )
    - **bigquery** (115; band; identity: )
      - **function** (13; band; identity: _hash, hash, file)
      - **file** (49; band; identity: _hash, hash)
      - **sql** (53; cluster/other; identity: )
    - **table** (53; band; identity: create)
      - **doris** (16; band; identity: )
      - **hive** (6; band; identity: )
      - **athena** (5; band; identity: )
      - **file** (8; band; identity: _hash, hash)
      - **query** (6; band; identity: with, rules, nested, cte)
      - **clause** (12; cluster/other; identity: )
    - **file** (227; band; identity: _hash, hash)
      - **mysql** (38; band; identity: )
      - **mariadb** (37; band; identity: )
      - **sparksql** (30; band; identity: )
      - **fix** (122; cluster/other; identity: )
    - **sql** (260; cluster/other; identity: )
      - **mysql** (37; band; identity: )
      - **mariadb** (37; band; identity: )
      - **sparksql** (28; band; identity: )
      - **fix** (158; cluster/other; identity: )
  - **create** (896; band; identity: )
    - **table** (382; band; identity: )
      - **doris** (51; band; identity: hash)
      - **file** (163; band; identity: hash, _hash)
      - **sql** (168; cluster/other; identity: )
    - **snowflake** (89; band; identity: file, _hash, hash)
      - **integration** (10; band; identity: )
      - **policy** (10; band; identity: )
      - **_hash** (69; cluster/other; identity: )
    - **file** (209; band; identity: hash, _hash)
      - **view** (34; band; identity: )
      - **function** (29; band; identity: )
      - **postgres** (22; band; identity: )
      - **tsql** (20; band; identity: )
      - **add** (104; cluster/other; identity: )
    - **sql** (216; cluster/other; identity: )
      - **view** (36; band; identity: )
      - **function** (28; band; identity: )
      - **postgres** (22; band; identity: )
      - **tsql** (20; band; identity: )
      - **add** (110; cluster/other; identity: )
  - **table** (336; band; identity: )
    - **alter** (95; band; identity: )
      - **snowflake** (18; band; identity: )
      - **bigquery** (20; band; identity: )
      - **column** (6; band; identity: )
      - **_hash** (51; cluster/other; identity: _hash, hash, file)
    - **drop** (48; band; identity: )
      - **ansi** (9; band; identity: )
      - **doris** (8; band; identity: )
      - **_hash** (31; cluster/other; identity: )
    - **sparksql** (33; band; identity: )
      - **delta** (8; band; identity: )
      - **spark3** (25; cluster/other; identity: )
    - **file** (58; band; identity: _hash, hash)
      - **mysql** (7; band; identity: )
      - **mariadb** (7; band; identity: )
      - **ansi** (6; band; identity: )
      - **tsql** (6; band; identity: )
      - **hive** (11; band; identity: insert)
      - **support** (21; cluster/other; identity: )
    - **dialect** (102; cluster/other; identity: )
      - **hive** (11; band; identity: insert)
      - **rules** (13; band; identity: rule)
      - **src** (14; band; identity: sqlfluffrs, parser, driven, match)
      - **dialects** (64; cluster/other; identity: )
  - **file** (1429; band; identity: hash, _hash)
    - **mysql** (149; band; identity: )
      - **index** (17; band; identity: )
      - **function** (15; band; identity: )
      - **declare** (117; cluster/other; identity: )
    - **snowflake** (149; band; identity: )
      - **alter** (56; band; identity: )
      - **support** (93; cluster/other; identity: )
    - **mariadb** (146; band; identity: )
      - **index** (18; band; identity: )
      - **_hash** (128; cluster/other; identity: )
    - **support** (985; cluster/other; identity: )
      - **postgres** (125; band; identity: )
      - **tsql** (122; band; identity: )
      - **fix** (738; cluster/other; identity: )
  - **sql** (2459; cluster/other; identity: )
    - **linter** (260; band; identity: autofix)
      - **ansi** (127; band; identity: )
      - **bigquery** (26; band; identity: templating)
      - **indentation** (22; band; identity: sqlite)
      - **config** (11; band; identity: )
      - **fix** (74; cluster/other; identity: )
    - **sqlfluff** (303; band; identity: src)
      - **dialect** (34; band; identity: keywords, unreserved, reserved)
      - **core** (54; band; identity: init)
      - **init** (44; band; identity: )
      - **plugins** (97; band; identity: templater, dbt)
      - **get** (11; band; identity: rule, rules, eval, _eval)
      - **rules** (50; band; identity: rule, eval, _eval)
      - **add** (13; cluster/other; identity: )
    - **test** (1896; cluster/other; identity: )
      - **fixtures** (1562; cluster/other; identity: )
      - **fix** (123; cluster/other; identity: )
      - **sqlfluffrs** (93; cluster/other; identity: sqlfluffrs, src)
      - **jinja** (51; cluster/other; identity: templater, jinja, macros)
      - **docs** (40; cluster/other; identity: docsv)
      - **diagnostics** (16; cluster/other; identity: diagnostics, condition, variable)
      - **databricks** (11; cluster/other; identity: databricks, magic, bare)

## Thresholds > 0.5 identity, 0.05–0.5 entities — 899 nodes (0 identity splits, 139 band splits, 64 cluster splits)

(a) slices: rules purity **0.00**, named 0/11; dialects purity **0.25**, named 7/28 (v2: exp17.1/results.md; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (69): median smallest node **5972** (folders 5972); within ≤ 50: 8; ≤ 200: 11; smaller than the folder / larger: 16 / 6

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 19 / **7** | 19 / **7** |
| Claude's paraphrases | 14 / **1** | 10 / **1** |
| qwen's paraphrases | 10 / **1** | 14 / **3** |

<details><summary>slices, one by one</summary>

| slice | files | v3 node | size | purity | folder size | folder purity |
|---|---|---|---|---|---|---|
| dialect ansi | 421 | ansi (d1) | 595 | 0.71 | 419 | 1.00 |
| dialect athena | 103 | test (d0) | 5972 | 0.02 | 101 | 1.00 |
| dialect bigquery | 291 | test (d0) | 5972 | 0.05 | 289 | 1.00 |
| dialect clickhouse | 117 | support (d1) | 3280 | 0.03 | 115 | 1.00 |
| dialect databricks | 121 | support (d1) | 3280 | 0.03 | 119 | 1.00 |
| dialect db2 | 47 | support (d1) | 3280 | 0.01 | 45 | 1.00 |
| dialect doris | 95 | test (d0) | 5972 | 0.02 | 93 | 1.00 |
| dialect duckdb | 84 | support (d1) | 3280 | 0.02 | 83 | 1.00 |
| dialect exasol | 123 | support (d1) | 3280 | 0.04 | 121 | 1.00 |
| dialect flink | 36 | support (d1) | 3280 | 0.01 | 34 | 1.00 |
| dialect greenplum | 25 | support (d1) | 3280 | 0.01 | 23 | 1.00 |
| dialect hive | 95 | support (d1) | 3280 | 0.02 | 93 | 1.00 |
| dialect impala | 19 | test (d0) | 5972 | 0.00 | 17 | 1.00 |
| dialect mariadb | 449 | mariadb (d1) | 453 | 0.99 | 447 | 1.00 |
| dialect materialize | 35 | support (d1) | 3280 | 0.01 | 33 | 1.00 |
| dialect mysql | 428 | mysql (d1) | 436 | 0.98 | 426 | 1.00 |
| dialect oracle | 205 | support (d1) | 3280 | 0.06 | 203 | 1.00 |
| dialect postgres | 343 | postgres (d2) | 328 | 0.98 | 341 | 1.00 |
| dialect redshift | 161 | support (d1) | 3280 | 0.04 | 159 | 1.00 |
| dialect snowflake | 481 | snowflake (d2) | 451 | 0.96 | 479 | 1.00 |
| dialect soql | 8 | test (d0) | 5972 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | test (d0) | 5972 | 0.05 | 267 | 1.00 |
| dialect sqlite | 77 | support (d1) | 3280 | 0.02 | 75 | 1.00 |
| dialect starrocks | 33 | support (d1) | 3280 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | support (d1) | 3280 | 0.01 | 37 | 1.00 |
| dialect trino | 51 | trino (d5) | 43 | 1.00 | 49 | 1.00 |
| dialect tsql | 365 | tsql (d1) | 361 | 0.94 | 363 | 1.00 |
| dialect vertica | 89 | support (d1) | 3280 | 0.02 | 87 | 1.00 |
| rules aliasing | 22 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules ambiguous | 18 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules capitalisation | 11 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules convention | 26 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules jinja | 2 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules layout | 40 | test (d0) | 5972 | 0.01 | 5972 | 0.01 |
| rules oracle | 2 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules postgres | 4 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules references | 14 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules structure | 24 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules tsql | 8 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |

</details>

## Thresholds > 0.3 identity, 0.1–0.3 entities — 713 nodes (0 identity splits, 141 band splits, 37 cluster splits)

(a) slices: rules purity **0.01**, named 0/11; dialects purity **0.03**, named 0/28 (v2: exp17.1/results.md; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (69): median smallest node **3673** (folders 5972); within ≤ 50: 12; ≤ 200: 21; smaller than the folder / larger: 39 / 7

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 11 / **5** | 13 / **7** |
| Claude's paraphrases | 9 / **2** | 13 / **4** |
| qwen's paraphrases | 14 / **4** | 21 / **9** |

<details><summary>slices, one by one</summary>

| slice | files | v3 node | size | purity | folder size | folder purity |
|---|---|---|---|---|---|---|
| dialect ansi | 421 | test (d0) | 5972 | 0.07 | 419 | 1.00 |
| dialect athena | 103 | test (d0) | 5972 | 0.02 | 101 | 1.00 |
| dialect bigquery | 291 | test (d0) | 5972 | 0.05 | 289 | 1.00 |
| dialect clickhouse | 117 | test (d0) | 5972 | 0.02 | 115 | 1.00 |
| dialect databricks | 121 | test (d0) | 5972 | 0.02 | 119 | 1.00 |
| dialect db2 | 47 | test (d0) | 5972 | 0.01 | 45 | 1.00 |
| dialect doris | 95 | test (d0) | 5972 | 0.02 | 93 | 1.00 |
| dialect duckdb | 84 | test (d0) | 5972 | 0.01 | 83 | 1.00 |
| dialect exasol | 123 | test (d0) | 5972 | 0.02 | 121 | 1.00 |
| dialect flink | 36 | test (d0) | 5972 | 0.01 | 34 | 1.00 |
| dialect greenplum | 25 | test (d0) | 5972 | 0.00 | 23 | 1.00 |
| dialect hive | 95 | test (d0) | 5972 | 0.02 | 93 | 1.00 |
| dialect impala | 19 | test (d0) | 5972 | 0.00 | 17 | 1.00 |
| dialect mariadb | 449 | test (d0) | 5972 | 0.08 | 447 | 1.00 |
| dialect materialize | 35 | test (d0) | 5972 | 0.01 | 33 | 1.00 |
| dialect mysql | 428 | test (d0) | 5972 | 0.07 | 426 | 1.00 |
| dialect oracle | 205 | test (d0) | 5972 | 0.03 | 203 | 1.00 |
| dialect postgres | 343 | test (d0) | 5972 | 0.06 | 341 | 1.00 |
| dialect redshift | 161 | test (d0) | 5972 | 0.03 | 159 | 1.00 |
| dialect snowflake | 481 | test (d0) | 5972 | 0.08 | 479 | 1.00 |
| dialect soql | 8 | test (d0) | 5972 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | test (d0) | 5972 | 0.05 | 267 | 1.00 |
| dialect sqlite | 77 | test (d0) | 5972 | 0.01 | 75 | 1.00 |
| dialect starrocks | 33 | test (d0) | 5972 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | test (d0) | 5972 | 0.01 | 37 | 1.00 |
| dialect trino | 51 | support (d2) | 3673 | 0.01 | 49 | 1.00 |
| dialect tsql | 365 | test (d0) | 5972 | 0.06 | 363 | 1.00 |
| dialect vertica | 89 | test (d0) | 5972 | 0.01 | 87 | 1.00 |
| rules aliasing | 22 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules ambiguous | 18 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules capitalisation | 11 | support (d2) | 3673 | 0.00 | 5972 | 0.00 |
| rules convention | 26 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules jinja | 2 | sql (d6) | 31 | 0.06 | 5972 | 0.00 |
| rules layout | 40 | test (d0) | 5972 | 0.01 | 5972 | 0.01 |
| rules oracle | 2 | rules (d5) | 167 | 0.01 | 5972 | 0.00 |
| rules postgres | 4 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules references | 14 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules structure | 24 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |
| rules tsql | 8 | test (d0) | 5972 | 0.00 | 5972 | 0.00 |

</details>


total 69 s
