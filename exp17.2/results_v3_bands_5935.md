# exp17.2 — rubricator v3: split by the bands of a word's share (RUBRICATOR §4c)

No word list of any kind. Compared with exp17.1 (v2: change clusters only) and the folder tree.

## Thresholds > 0.5 identity, 0.1–0.5 entities — 811 nodes (144 band splits, 46 cluster splits)

(a) slices: rules purity **0.00**, named 0/11; dialects purity **0.03**, named 0/28 (v2: rules 0.03, 0 named; dialects 0.11, 2 named; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (66): median smallest node **5935** (v2 447, folders 5935); within ≤ 50: 5 (v2 16); ≤ 200: 8 (v2 24); smaller than the folder / larger: 22 / 15 (v2 58 / 8)

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 8 / **3** (v2 14 / 5) | 10 / **3** (v2 22 / 10) |
| Claude's paraphrases | 7 / **1** (v2 12 / 7) | 10 / **3** (v2 20 / 11) |
| qwen's paraphrases | 9 / **1** (v2 23 / 13) | 14 / **3** (v2 23 / 12) |

<details><summary>slices, one by one</summary>

| slice | files | v3 node | size | purity | folder size | folder purity |
|---|---|---|---|---|---|---|
| dialect ansi | 421 | test (d0) | 5935 | 0.07 | 419 | 1.00 |
| dialect athena | 103 | test (d0) | 5935 | 0.02 | 101 | 1.00 |
| dialect bigquery | 291 | test (d0) | 5935 | 0.05 | 289 | 1.00 |
| dialect clickhouse | 117 | test (d0) | 5935 | 0.02 | 115 | 1.00 |
| dialect databricks | 121 | test (d0) | 5935 | 0.02 | 119 | 1.00 |
| dialect db2 | 47 | test (d0) | 5935 | 0.01 | 45 | 1.00 |
| dialect doris | 95 | test (d0) | 5935 | 0.02 | 93 | 1.00 |
| dialect duckdb | 84 | test (d0) | 5935 | 0.01 | 83 | 1.00 |
| dialect exasol | 123 | test (d0) | 5935 | 0.02 | 121 | 1.00 |
| dialect flink | 36 | test (d0) | 5935 | 0.01 | 34 | 1.00 |
| dialect greenplum | 25 | test (d0) | 5935 | 0.00 | 23 | 1.00 |
| dialect hive | 95 | test (d0) | 5935 | 0.02 | 93 | 1.00 |
| dialect impala | 19 | test (d0) | 5935 | 0.00 | 17 | 1.00 |
| dialect mariadb | 449 | test (d0) | 5935 | 0.08 | 447 | 1.00 |
| dialect materialize | 35 | test (d0) | 5935 | 0.01 | 33 | 1.00 |
| dialect mysql | 428 | test (d0) | 5935 | 0.07 | 426 | 1.00 |
| dialect oracle | 205 | test (d0) | 5935 | 0.03 | 203 | 1.00 |
| dialect postgres | 343 | test (d0) | 5935 | 0.06 | 341 | 1.00 |
| dialect redshift | 161 | test (d0) | 5935 | 0.03 | 159 | 1.00 |
| dialect snowflake | 480 | test (d0) | 5935 | 0.08 | 479 | 1.00 |
| dialect soql | 8 | test (d0) | 5935 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | test (d0) | 5935 | 0.05 | 267 | 1.00 |
| dialect sqlite | 77 | test (d0) | 5935 | 0.01 | 75 | 1.00 |
| dialect starrocks | 33 | test (d0) | 5935 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | test (d0) | 5935 | 0.01 | 37 | 1.00 |
| dialect trino | 51 | test (d0) | 5935 | 0.01 | 49 | 1.00 |
| dialect tsql | 365 | test (d0) | 5935 | 0.06 | 363 | 1.00 |
| dialect vertica | 89 | test (d0) | 5935 | 0.01 | 87 | 1.00 |
| rules aliasing | 22 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules ambiguous | 18 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules capitalisation | 11 | fix (d1) | 2209 | 0.00 | 5935 | 0.00 |
| rules convention | 26 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules jinja | 2 | fix (d1) | 2209 | 0.00 | 5935 | 0.00 |
| rules layout | 40 | test (d0) | 5935 | 0.01 | 5935 | 0.01 |
| rules oracle | 2 | fix (d1) | 2209 | 0.00 | 5935 | 0.00 |
| rules postgres | 4 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules references | 14 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules structure | 24 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules tsql | 8 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |

</details>

### The tree (author's thresholds), four levels

- **test** (5935; cluster/other; identity: test, fixtures, dialects)
  - **select** (852; band; identity: )
    - **ansi** (197; band; identity: )
      - **simple** (25; band; identity: )
      - **table** (25; band; identity: create, group, column, clause)
      - **clause** (4; band; identity: )
      - **fixtures** (143; cluster/other; identity: )
    - **bigquery** (115; band; identity: )
      - **function** (13; band; identity: _hash, hash, file)
      - **file** (49; band; identity: hash, _hash)
      - **sql** (53; cluster/other; identity: )
    - **table** (53; band; identity: create)
      - **doris** (16; band; identity: )
      - **hive** (6; band; identity: )
      - **athena** (5; band; identity: )
      - **file** (8; band; identity: hash, _hash)
      - **query** (6; band; identity: with, subqueries, from, rule)
      - **clause** (12; cluster/other; identity: )
    - **file** (227; band; identity: hash, _hash)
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
      - **policy** (10; band; identity: )
      - **integration** (10; band; identity: )
      - **yml** (69; cluster/other; identity: )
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
  - **ansi** (330; band; identity: )
    - **file** (102; band; identity: hash, _hash)
      - **drop** (16; band; identity: )
      - **statement** (11; band; identity: )
      - **table** (8; band; identity: )
      - **dialects** (67; cluster/other; identity: )
    - **autofix** (228; cluster/other; identity: linter, autofix)
      - **config** (39; band; identity: )
      - **lt02** (17; band; identity: indent)
      - **sql** (172; cluster/other; identity: )
  - **table** (309; band; identity: )
    - **alter** (90; band; identity: )
      - **snowflake** (18; band; identity: )
      - **bigquery** (20; band; identity: )
      - **mariadb** (9; band; identity: )
      - **column** (4; band; identity: )
      - **partition** (39; cluster/other; identity: _hash, hash, file)
    - **drop** (39; band; identity: )
      - **doris** (8; band; identity: )
      - **snowflake** (4; band; identity: )
      - **bigquery** (4; band; identity: )
      - **external** (4; band; identity: )
      - **sql** (19; cluster/other; identity: )
    - **sparksql** (33; band; identity: )
      - **delta** (8; band; identity: )
      - **spark3** (25; cluster/other; identity: )
    - **file** (52; band; identity: hash, _hash)
      - **mysql** (7; band; identity: )
      - **mariadb** (7; band; identity: )
      - **tsql** (6; band; identity: )
      - **hive** (11; band; identity: insert)
      - **support** (21; cluster/other; identity: )
    - **dialect** (95; cluster/other; identity: )
      - **hive** (11; band; identity: insert)
      - **rules** (12; band; identity: rule)
      - **src** (14; band; identity: sqlfluffrs, parser, driven, child)
      - **fixtures** (58; cluster/other; identity: )
  - **file** (1339; band; identity: hash, _hash)
    - **snowflake** (149; band; identity: )
      - **alter** (56; band; identity: )
      - **support** (93; cluster/other; identity: )
    - **mysql** (149; band; identity: )
      - **index** (17; band; identity: )
      - **function** (15; band; identity: )
      - **declare** (117; cluster/other; identity: )
    - **mariadb** (146; band; identity: )
      - **index** (18; band; identity: )
      - **fixtures** (128; cluster/other; identity: )
    - **support** (895; cluster/other; identity: )
      - **postgres** (125; band; identity: )
      - **tsql** (121; band; identity: )
      - **support** (649; cluster/other; identity: )
  - **fix** (2209; cluster/other; identity: )
    - **sqlfluff** (302; band; identity: src)
      - **dialect** (32; band; identity: keywords, unreserved, reserved)
      - **core** (60; band; identity: init)
      - **init** (44; band; identity: )
      - **plugins** (93; band; identity: templater, dbt)
      - **get** (11; band; identity: rule, eval, rules, _eval)
      - **rules** (50; band; identity: eval, rule, _eval)
      - **utils** (12; cluster/other; identity: )
    - **src** (49; band; identity: sqlfluffrs)
      - **lib** (8; band; identity: )
      - **token** (13; band; identity: )
      - **parser** (7; band; identity: with, code)
      - **mod** (3; band; identity: templater)
      - **python** (7; band; identity: )
      - **test** (11; cluster/other; identity: )
    - **test** (1858; cluster/other; identity: )
      - **dialects** (1591; cluster/other; identity: )
      - **templater** (80; cluster/other; identity: jinja, templater)
      - **docsv** (52; cluster/other; identity: docsv)
      - **handler** (48; cluster/other; identity: )
      - **docs** (47; cluster/other; identity: docs, source)
      - **github** (21; cluster/other; identity: github, workflows)
      - **label** (19; cluster/other; identity: label)

## Thresholds > 0.5 identity, 0.05–0.5 entities — 990 nodes (134 band splits, 70 cluster splits)

(a) slices: rules purity **0.01**, named 1/11; dialects purity **0.25**, named 7/28 (v2: rules 0.03, 0 named; dialects 0.11, 2 named; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (66): median smallest node **3138** (v2 447, folders 5935); within ≤ 50: 7 (v2 16); ≤ 200: 14 (v2 24); smaller than the folder / larger: 35 / 8 (v2 58 / 8)

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 14 / **6** (v2 14 / 5) | 11 / **5** (v2 22 / 10) |
| Claude's paraphrases | 15 / **1** (v2 12 / 7) | 12 / **2** (v2 20 / 11) |
| qwen's paraphrases | 16 / **2** (v2 23 / 13) | 20 / **4** (v2 23 / 12) |

<details><summary>slices, one by one</summary>

| slice | files | v3 node | size | purity | folder size | folder purity |
|---|---|---|---|---|---|---|
| dialect ansi | 421 | ansi (d1) | 594 | 0.71 | 419 | 1.00 |
| dialect athena | 103 | test (d0) | 5935 | 0.02 | 101 | 1.00 |
| dialect bigquery | 291 | test (d0) | 5935 | 0.05 | 289 | 1.00 |
| dialect clickhouse | 117 | add (d1) | 3138 | 0.03 | 115 | 1.00 |
| dialect databricks | 121 | add (d1) | 3138 | 0.03 | 119 | 1.00 |
| dialect db2 | 47 | add (d1) | 3138 | 0.01 | 45 | 1.00 |
| dialect doris | 95 | add (d1) | 3138 | 0.02 | 93 | 1.00 |
| dialect duckdb | 84 | add (d1) | 3138 | 0.02 | 83 | 1.00 |
| dialect exasol | 123 | add (d1) | 3138 | 0.04 | 121 | 1.00 |
| dialect flink | 36 | add (d1) | 3138 | 0.01 | 34 | 1.00 |
| dialect greenplum | 25 | add (d1) | 3138 | 0.01 | 23 | 1.00 |
| dialect hive | 95 | add (d1) | 3138 | 0.02 | 93 | 1.00 |
| dialect impala | 19 | add (d1) | 3138 | 0.01 | 17 | 1.00 |
| dialect mariadb | 449 | mariadb (d1) | 453 | 0.99 | 447 | 1.00 |
| dialect materialize | 35 | add (d1) | 3138 | 0.01 | 33 | 1.00 |
| dialect mysql | 428 | mysql (d1) | 436 | 0.98 | 426 | 1.00 |
| dialect oracle | 205 | add (d1) | 3138 | 0.06 | 203 | 1.00 |
| dialect postgres | 343 | postgres (d2) | 334 | 0.96 | 341 | 1.00 |
| dialect redshift | 161 | add (d1) | 3138 | 0.04 | 159 | 1.00 |
| dialect snowflake | 480 | snowflake (d1) | 452 | 0.96 | 479 | 1.00 |
| dialect soql | 8 | test (d0) | 5935 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | test (d0) | 5935 | 0.05 | 267 | 1.00 |
| dialect sqlite | 77 | add (d1) | 3138 | 0.02 | 75 | 1.00 |
| dialect starrocks | 33 | add (d1) | 3138 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | add (d1) | 3138 | 0.01 | 37 | 1.00 |
| dialect trino | 51 | trino (d5) | 42 | 1.00 | 49 | 1.00 |
| dialect tsql | 365 | tsql (d1) | 361 | 0.94 | 363 | 1.00 |
| dialect vertica | 89 | add (d1) | 3138 | 0.03 | 87 | 1.00 |
| rules aliasing | 22 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules ambiguous | 18 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules capitalisation | 11 | rules (d2) | 212 | 0.04 | 5935 | 0.00 |
| rules convention | 26 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules jinja | 2 | rules (d2) | 212 | 0.01 | 5935 | 0.00 |
| rules layout | 40 | test (d0) | 5935 | 0.01 | 5935 | 0.01 |
| rules oracle | 2 | rules (d2) | 212 | 0.01 | 5935 | 0.00 |
| rules postgres | 4 | postgres (d2) | 334 | 0.01 | 5935 | 0.00 |
| rules references | 14 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules structure | 24 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules tsql | 8 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |

</details>

## Thresholds > 0.3 identity, 0.1–0.3 entities — 677 nodes (123 band splits, 39 cluster splits)

(a) slices: rules purity **0.01**, named 0/11; dialects purity **0.03**, named 0/28 (v2: rules 0.03, 0 named; dialects 0.11, 2 named; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (66): median smallest node **3548** (v2 447, folders 5935); within ≤ 50: 11 (v2 16); ≤ 200: 16 (v2 24); smaller than the folder / larger: 35 / 9 (v2 58 / 8)

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 10 / **5** (v2 14 / 5) | 13 / **7** (v2 22 / 10) |
| Claude's paraphrases | 8 / **2** (v2 12 / 7) | 12 / **4** (v2 20 / 11) |
| qwen's paraphrases | 10 / **3** (v2 23 / 13) | 12 / **3** (v2 23 / 12) |

<details><summary>slices, one by one</summary>

| slice | files | v3 node | size | purity | folder size | folder purity |
|---|---|---|---|---|---|---|
| dialect ansi | 421 | test (d0) | 5935 | 0.07 | 419 | 1.00 |
| dialect athena | 103 | test (d0) | 5935 | 0.02 | 101 | 1.00 |
| dialect bigquery | 291 | test (d0) | 5935 | 0.05 | 289 | 1.00 |
| dialect clickhouse | 117 | test (d0) | 5935 | 0.02 | 115 | 1.00 |
| dialect databricks | 121 | test (d0) | 5935 | 0.02 | 119 | 1.00 |
| dialect db2 | 47 | test (d0) | 5935 | 0.01 | 45 | 1.00 |
| dialect doris | 95 | test (d0) | 5935 | 0.02 | 93 | 1.00 |
| dialect duckdb | 84 | test (d0) | 5935 | 0.01 | 83 | 1.00 |
| dialect exasol | 123 | test (d0) | 5935 | 0.02 | 121 | 1.00 |
| dialect flink | 36 | test (d0) | 5935 | 0.01 | 34 | 1.00 |
| dialect greenplum | 25 | test (d0) | 5935 | 0.00 | 23 | 1.00 |
| dialect hive | 95 | test (d0) | 5935 | 0.02 | 93 | 1.00 |
| dialect impala | 19 | test (d0) | 5935 | 0.00 | 17 | 1.00 |
| dialect mariadb | 449 | test (d0) | 5935 | 0.08 | 447 | 1.00 |
| dialect materialize | 35 | test (d0) | 5935 | 0.01 | 33 | 1.00 |
| dialect mysql | 428 | test (d0) | 5935 | 0.07 | 426 | 1.00 |
| dialect oracle | 205 | test (d0) | 5935 | 0.03 | 203 | 1.00 |
| dialect postgres | 343 | test (d0) | 5935 | 0.06 | 341 | 1.00 |
| dialect redshift | 161 | test (d0) | 5935 | 0.03 | 159 | 1.00 |
| dialect snowflake | 480 | test (d0) | 5935 | 0.08 | 479 | 1.00 |
| dialect soql | 8 | test (d0) | 5935 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | test (d0) | 5935 | 0.05 | 267 | 1.00 |
| dialect sqlite | 77 | test (d0) | 5935 | 0.01 | 75 | 1.00 |
| dialect starrocks | 33 | test (d0) | 5935 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | test (d0) | 5935 | 0.01 | 37 | 1.00 |
| dialect trino | 51 | dialects (d10) | 788 | 0.05 | 49 | 1.00 |
| dialect tsql | 365 | test (d0) | 5935 | 0.06 | 363 | 1.00 |
| dialect vertica | 89 | test (d0) | 5935 | 0.01 | 87 | 1.00 |
| rules aliasing | 22 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules ambiguous | 18 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules capitalisation | 11 | fix (d4) | 351 | 0.03 | 5935 | 0.00 |
| rules convention | 26 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules jinja | 2 | fix (d4) | 351 | 0.01 | 5935 | 0.00 |
| rules layout | 40 | test (d0) | 5935 | 0.01 | 5935 | 0.01 |
| rules oracle | 2 | fix (d4) | 351 | 0.01 | 5935 | 0.00 |
| rules postgres | 4 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules references | 14 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules structure | 24 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules tsql | 8 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |

</details>


total 153 s
