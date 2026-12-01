# exp17.2 — rubricator v3.1: split by the bands of a word's share (RUBRICATOR §4c)

v3.1 = v3 + an identity (ecotone) split first — the files without the node's strongest new identity word form another child — and boundary words taken from the path only (where the project put a file), defined names kept for names and descent. v3 alone: results_v3_bands.md.

No word list of any kind. Compared with exp17.1 (v2: change clusters only) and the folder tree.

## Thresholds > 0.5 identity, 0.1–0.5 entities — 762 nodes (22 identity splits, 142 band splits, 40 cluster splits)

(a) slices: rules purity **0.00**, named 0/11; dialects purity **0.07**, named 1/28 (v2: exp17.1/results.md; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (69): median smallest node **5972** (folders 5972); within ≤ 50: 5; ≤ 200: 10; smaller than the folder / larger: 15 / 6

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 5 / **0** | 4 / **1** |
| Claude's paraphrases | 13 / **3** | 12 / **1** |
| qwen's paraphrases | 11 / **5** | 8 / **4** |

<details><summary>slices, one by one</summary>

| slice | files | v3 node | size | purity | folder size | folder purity |
|---|---|---|---|---|---|---|
| dialect ansi | 421 | dialects (d3) | 4557 | 0.09 | 419 | 1.00 |
| dialect athena | 103 | dialects (d3) | 4557 | 0.02 | 101 | 1.00 |
| dialect bigquery | 291 | dialects (d3) | 4557 | 0.06 | 289 | 1.00 |
| dialect clickhouse | 117 | dialects (d3) | 4557 | 0.03 | 115 | 1.00 |
| dialect databricks | 121 | dialects (d3) | 4557 | 0.03 | 119 | 1.00 |
| dialect db2 | 47 | dialects (d3) | 4557 | 0.01 | 45 | 1.00 |
| dialect doris | 95 | dialects (d3) | 4557 | 0.02 | 93 | 1.00 |
| dialect duckdb | 84 | dialects (d3) | 4557 | 0.02 | 83 | 1.00 |
| dialect exasol | 123 | dialects (d3) | 4557 | 0.03 | 121 | 1.00 |
| dialect flink | 36 | dialects (d3) | 4557 | 0.01 | 34 | 1.00 |
| dialect greenplum | 25 | dialects (d3) | 4557 | 0.01 | 23 | 1.00 |
| dialect hive | 95 | dialects (d3) | 4557 | 0.02 | 93 | 1.00 |
| dialect impala | 19 | dialects (d3) | 4557 | 0.00 | 17 | 1.00 |
| dialect mariadb | 449 | dialects (d3) | 4557 | 0.10 | 447 | 1.00 |
| dialect materialize | 35 | dialects (d3) | 4557 | 0.01 | 33 | 1.00 |
| dialect mysql | 428 | dialects (d3) | 4557 | 0.09 | 426 | 1.00 |
| dialect oracle | 205 | dialects (d3) | 4557 | 0.04 | 203 | 1.00 |
| dialect postgres | 343 | dialects (d3) | 4557 | 0.07 | 341 | 1.00 |
| dialect redshift | 161 | dialects (d3) | 4557 | 0.03 | 159 | 1.00 |
| dialect snowflake | 481 | dialects (d3) | 4557 | 0.11 | 479 | 1.00 |
| dialect soql | 8 | dialects (d3) | 4557 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | dialects (d3) | 4557 | 0.06 | 267 | 1.00 |
| dialect sqlite | 77 | dialects (d3) | 4557 | 0.02 | 75 | 1.00 |
| dialect starrocks | 33 | dialects (d3) | 4557 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | dialects (d3) | 4557 | 0.01 | 37 | 1.00 |
| dialect trino | 51 | trino (d9) | 41 | 1.00 | 49 | 1.00 |
| dialect tsql | 365 | dialects (d3) | 4557 | 0.08 | 363 | 1.00 |
| dialect vertica | 89 | dialects (d3) | 4557 | 0.02 | 87 | 1.00 |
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

### The tree (author's thresholds), four levels

- **test** (5972; cluster/other; identity: test, fixtures, dialects)
  - **test** (5388; band; identity: fixtures, dialects)
    - **fixtures** (5216; band; identity: dialects)
      - **dialects** (4557; band; identity: file)
      - **add** (659; cluster/other; identity: )
    - **fix** (172; cluster/other; identity: )
      - **core** (67; band; identity: parser)
      - **dialects** (17; band; identity: )
      - **rules** (36; band; identity: std)
      - **not** (52; cluster/other; identity: )
  - **docs** (584; cluster/other; identity: src, sqlfluff)
    - **src** (345; band; identity: sqlfluff)
      - **sqlfluff** (276; band; identity: )
      - **sqlfluffrs** (69; cluster/other; identity: sqlfluffrs)
    - **update** (239; cluster/other; identity: )
      - **docsv** (68; band; identity: )
      - **sqlfluffrs** (34; band; identity: )
      - **docs** (57; band; identity: source)
      - **update** (80; cluster/other; identity: )

## Thresholds > 0.5 identity, 0.05–0.5 entities — 845 nodes (20 identity splits, 122 band splits, 52 cluster splits)

(a) slices: rules purity **0.00**, named 0/11; dialects purity **0.34**, named 9/28 (v2: exp17.1/results.md; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (69): median smallest node **5972** (folders 5972); within ≤ 50: 5; ≤ 200: 10; smaller than the folder / larger: 8 / 5

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 13 / **1** | 11 / **1** |
| Claude's paraphrases | 16 / **3** | 13 / **2** |
| qwen's paraphrases | 16 / **5** | 16 / **5** |

<details><summary>slices, one by one</summary>

| slice | files | v3 node | size | purity | folder size | folder purity |
|---|---|---|---|---|---|---|
| dialect ansi | 421 | ansi (d5) | 353 | 0.99 | 419 | 1.00 |
| dialect athena | 103 | dialects (d3) | 4557 | 0.02 | 101 | 1.00 |
| dialect bigquery | 291 | dialects (d3) | 4557 | 0.06 | 289 | 1.00 |
| dialect clickhouse | 117 | _hash (d4) | 1949 | 0.05 | 115 | 1.00 |
| dialect databricks | 121 | _hash (d4) | 1949 | 0.05 | 119 | 1.00 |
| dialect db2 | 47 | _hash (d4) | 1949 | 0.02 | 45 | 1.00 |
| dialect doris | 95 | dialects (d3) | 4557 | 0.02 | 93 | 1.00 |
| dialect duckdb | 84 | _hash (d4) | 1949 | 0.04 | 83 | 1.00 |
| dialect exasol | 123 | dialects (d3) | 4557 | 0.03 | 121 | 1.00 |
| dialect flink | 36 | dialects (d3) | 4557 | 0.01 | 34 | 1.00 |
| dialect greenplum | 25 | dialects (d3) | 4557 | 0.01 | 23 | 1.00 |
| dialect hive | 95 | dialects (d3) | 4557 | 0.02 | 93 | 1.00 |
| dialect impala | 19 | dialects (d3) | 4557 | 0.00 | 17 | 1.00 |
| dialect mariadb | 449 | mariadb (d4) | 447 | 1.00 | 447 | 1.00 |
| dialect materialize | 35 | dialects (d3) | 4557 | 0.01 | 33 | 1.00 |
| dialect mysql | 428 | mysql (d4) | 426 | 1.00 | 426 | 1.00 |
| dialect oracle | 205 | oracle (d5) | 173 | 1.00 | 203 | 1.00 |
| dialect postgres | 343 | postgres (d4) | 281 | 1.00 | 341 | 1.00 |
| dialect redshift | 161 | dialects (d3) | 4557 | 0.03 | 159 | 1.00 |
| dialect snowflake | 481 | snowflake (d4) | 479 | 1.00 | 479 | 1.00 |
| dialect soql | 8 | _hash (d4) | 1949 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | sparksql (d5) | 235 | 1.00 | 267 | 1.00 |
| dialect sqlite | 77 | dialects (d3) | 4557 | 0.02 | 75 | 1.00 |
| dialect starrocks | 33 | dialects (d3) | 4557 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | _hash (d4) | 1949 | 0.02 | 37 | 1.00 |
| dialect trino | 51 | trino (d6) | 43 | 1.00 | 49 | 1.00 |
| dialect tsql | 365 | tsql (d4) | 363 | 1.00 | 363 | 1.00 |
| dialect vertica | 89 | _hash (d4) | 1949 | 0.04 | 87 | 1.00 |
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

## Thresholds > 0.3 identity, 0.1–0.3 entities — 752 nodes (60 identity splits, 116 band splits, 41 cluster splits)

(a) slices: rules purity **0.00**, named 0/11; dialects purity **0.07**, named 1/28 (v2: exp17.1/results.md; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (69): median smallest node **5972** (folders 5972); within ≤ 50: 5; ≤ 200: 10; smaller than the folder / larger: 11 / 6

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 6 / **0** | 4 / **1** |
| Claude's paraphrases | 14 / **3** | 13 / **2** |
| qwen's paraphrases | 11 / **5** | 9 / **4** |

<details><summary>slices, one by one</summary>

| slice | files | v3 node | size | purity | folder size | folder purity |
|---|---|---|---|---|---|---|
| dialect ansi | 421 | dialects (d3) | 4557 | 0.09 | 419 | 1.00 |
| dialect athena | 103 | dialects (d3) | 4557 | 0.02 | 101 | 1.00 |
| dialect bigquery | 291 | dialects (d3) | 4557 | 0.06 | 289 | 1.00 |
| dialect clickhouse | 117 | dialects (d3) | 4557 | 0.03 | 115 | 1.00 |
| dialect databricks | 121 | dialects (d3) | 4557 | 0.03 | 119 | 1.00 |
| dialect db2 | 47 | dialects (d3) | 4557 | 0.01 | 45 | 1.00 |
| dialect doris | 95 | dialects (d3) | 4557 | 0.02 | 93 | 1.00 |
| dialect duckdb | 84 | dialects (d3) | 4557 | 0.02 | 83 | 1.00 |
| dialect exasol | 123 | dialects (d3) | 4557 | 0.03 | 121 | 1.00 |
| dialect flink | 36 | dialects (d3) | 4557 | 0.01 | 34 | 1.00 |
| dialect greenplum | 25 | dialects (d3) | 4557 | 0.01 | 23 | 1.00 |
| dialect hive | 95 | dialects (d3) | 4557 | 0.02 | 93 | 1.00 |
| dialect impala | 19 | dialects (d3) | 4557 | 0.00 | 17 | 1.00 |
| dialect mariadb | 449 | dialects (d3) | 4557 | 0.10 | 447 | 1.00 |
| dialect materialize | 35 | dialects (d3) | 4557 | 0.01 | 33 | 1.00 |
| dialect mysql | 428 | dialects (d3) | 4557 | 0.09 | 426 | 1.00 |
| dialect oracle | 205 | dialects (d3) | 4557 | 0.04 | 203 | 1.00 |
| dialect postgres | 343 | dialects (d3) | 4557 | 0.07 | 341 | 1.00 |
| dialect redshift | 161 | dialects (d3) | 4557 | 0.03 | 159 | 1.00 |
| dialect snowflake | 481 | dialects (d3) | 4557 | 0.11 | 479 | 1.00 |
| dialect soql | 8 | dialects (d3) | 4557 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | dialects (d3) | 4557 | 0.06 | 267 | 1.00 |
| dialect sqlite | 77 | dialects (d3) | 4557 | 0.02 | 75 | 1.00 |
| dialect starrocks | 33 | dialects (d3) | 4557 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | dialects (d3) | 4557 | 0.01 | 37 | 1.00 |
| dialect trino | 51 | trino (d9) | 41 | 1.00 | 49 | 1.00 |
| dialect tsql | 365 | dialects (d3) | 4557 | 0.08 | 363 | 1.00 |
| dialect vertica | 89 | dialects (d3) | 4557 | 0.02 | 87 | 1.00 |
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


total 70 s
