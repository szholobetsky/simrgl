# exp17.2 — rubricator v3.1: split by the bands of a word's share (RUBRICATOR §4c)

v3.1 = v3 + an identity (ecotone) split first — the files without the node's strongest new identity word form another child — and boundary words taken from the path only (where the project put a file), defined names kept for names and descent. v3 alone: results_v3_bands.md.

No word list of any kind. Compared with exp17.1 (v2: change clusters only) and the folder tree.

## Thresholds > 0.5 identity, 0.1–0.5 entities — 833 nodes (21 identity splits, 137 band splits, 46 cluster splits)

(a) slices: rules purity **0.00**, named 0/11; dialects purity **0.07**, named 1/28 (v2: rules 0.03, 0 named; dialects 0.11, 2 named; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (66): median smallest node **5935** (v2 447, folders 5935); within ≤ 50: 10 (v2 16); ≤ 200: 12 (v2 24); smaller than the folder / larger: 17 / 7 (v2 58 / 8)

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 5 / **2** (v2 14 / 5) | 4 / **2** (v2 22 / 10) |
| Claude's paraphrases | 12 / **4** (v2 12 / 7) | 11 / **2** (v2 20 / 11) |
| qwen's paraphrases | 6 / **3** (v2 23 / 13) | 6 / **3** (v2 23 / 12) |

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
| dialect snowflake | 480 | dialects (d3) | 4557 | 0.11 | 479 | 1.00 |
| dialect soql | 8 | dialects (d3) | 4557 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | dialects (d3) | 4557 | 0.06 | 267 | 1.00 |
| dialect sqlite | 77 | dialects (d3) | 4557 | 0.02 | 75 | 1.00 |
| dialect starrocks | 33 | dialects (d3) | 4557 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | dialects (d3) | 4557 | 0.01 | 37 | 1.00 |
| dialect trino | 51 | trino (d9) | 41 | 1.00 | 49 | 1.00 |
| dialect tsql | 365 | dialects (d3) | 4557 | 0.08 | 363 | 1.00 |
| dialect vertica | 89 | dialects (d3) | 4557 | 0.02 | 87 | 1.00 |
| rules aliasing | 22 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules ambiguous | 18 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules capitalisation | 11 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules convention | 26 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules jinja | 2 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules layout | 40 | test (d0) | 5935 | 0.01 | 5935 | 0.01 |
| rules oracle | 2 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules postgres | 4 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules references | 14 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules structure | 24 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules tsql | 8 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |

</details>

### The tree (author's thresholds), four levels

- **test** (5935; cluster/other; identity: test, fixtures, dialects)
  - **test** (5378; band; identity: fixtures, dialects)
    - **fixtures** (5206; band; identity: dialects)
      - **dialects** (4557; band; identity: file)
      - **add** (649; cluster/other; identity: )
    - **fix** (172; cluster/other; identity: )
      - **core** (67; band; identity: parser)
      - **dialects** (17; band; identity: )
      - **rules** (36; band; identity: std)
      - **not** (52; cluster/other; identity: )
  - **docs** (557; cluster/other; identity: src, sqlfluff)
    - **src** (343; band; identity: sqlfluff)
      - **sqlfluff** (274; band; identity: )
      - **sqlfluffrs** (69; cluster/other; identity: sqlfluffrs)
    - **update** (214; cluster/other; identity: )
      - **docsv** (51; band; identity: )
      - **sqlfluffrs** (31; band; identity: )
      - **github** (22; band; identity: )
      - **docs** (53; band; identity: source)
      - **update** (57; cluster/other; identity: )

## Thresholds > 0.5 identity, 0.05–0.5 entities — 879 nodes (20 identity splits, 117 band splits, 53 cluster splits)

(a) slices: rules purity **0.00**, named 0/11; dialects purity **0.34**, named 9/28 (v2: rules 0.03, 0 named; dialects 0.11, 2 named; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (66): median smallest node **5935** (v2 447, folders 5935); within ≤ 50: 10 (v2 16); ≤ 200: 12 (v2 24); smaller than the folder / larger: 13 / 5 (v2 58 / 8)

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 12 / **4** (v2 14 / 5) | 10 / **3** (v2 22 / 10) |
| Claude's paraphrases | 15 / **3** (v2 12 / 7) | 12 / **2** (v2 20 / 11) |
| qwen's paraphrases | 12 / **5** (v2 23 / 13) | 12 / **5** (v2 23 / 12) |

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
| dialect snowflake | 480 | snowflake (d4) | 479 | 1.00 | 479 | 1.00 |
| dialect soql | 8 | _hash (d4) | 1949 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | sparksql (d5) | 235 | 1.00 | 267 | 1.00 |
| dialect sqlite | 77 | dialects (d3) | 4557 | 0.02 | 75 | 1.00 |
| dialect starrocks | 33 | dialects (d3) | 4557 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | _hash (d4) | 1949 | 0.02 | 37 | 1.00 |
| dialect trino | 51 | trino (d6) | 43 | 1.00 | 49 | 1.00 |
| dialect tsql | 365 | tsql (d4) | 363 | 1.00 | 363 | 1.00 |
| dialect vertica | 89 | _hash (d4) | 1949 | 0.04 | 87 | 1.00 |
| rules aliasing | 22 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules ambiguous | 18 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules capitalisation | 11 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules convention | 26 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules jinja | 2 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules layout | 40 | test (d0) | 5935 | 0.01 | 5935 | 0.01 |
| rules oracle | 2 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules postgres | 4 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules references | 14 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules structure | 24 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules tsql | 8 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |

</details>

## Thresholds > 0.3 identity, 0.1–0.3 entities — 815 nodes (60 identity splits, 110 band splits, 46 cluster splits)

(a) slices: rules purity **0.00**, named 0/11; dialects purity **0.07**, named 1/28 (v2: rules 0.03, 0 named; dialects 0.11, 2 named; folders: rules 0.00, dialects 1.00)

(b) test tasks with ≥ 2 files (66): median smallest node **5935** (v2 447, folders 5935); within ≤ 50: 10 (v2 16); ≤ 200: 12 (v2 24); smaller than the folder / larger: 16 / 7 (v2 58 / 8)

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97):

| queries | raw | translated |
|---|---|---|
| tasks as written | 6 / **2** (v2 14 / 5) | 4 / **2** (v2 22 / 10) |
| Claude's paraphrases | 13 / **4** (v2 12 / 7) | 11 / **2** (v2 20 / 11) |
| qwen's paraphrases | 7 / **3** (v2 23 / 13) | 5 / **3** (v2 23 / 12) |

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
| dialect snowflake | 480 | dialects (d3) | 4557 | 0.11 | 479 | 1.00 |
| dialect soql | 8 | dialects (d3) | 4557 | 0.00 | 7 | 1.00 |
| dialect sparksql | 269 | dialects (d3) | 4557 | 0.06 | 267 | 1.00 |
| dialect sqlite | 77 | dialects (d3) | 4557 | 0.02 | 75 | 1.00 |
| dialect starrocks | 33 | dialects (d3) | 4557 | 0.01 | 31 | 1.00 |
| dialect teradata | 38 | dialects (d3) | 4557 | 0.01 | 37 | 1.00 |
| dialect trino | 51 | trino (d9) | 41 | 1.00 | 49 | 1.00 |
| dialect tsql | 365 | dialects (d3) | 4557 | 0.08 | 363 | 1.00 |
| dialect vertica | 89 | dialects (d3) | 4557 | 0.02 | 87 | 1.00 |
| rules aliasing | 22 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules ambiguous | 18 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules capitalisation | 11 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules convention | 26 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules jinja | 2 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules layout | 40 | test (d0) | 5935 | 0.01 | 5935 | 0.01 |
| rules oracle | 2 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules postgres | 4 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules references | 14 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules structure | 24 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |
| rules tsql | 8 | test (d0) | 5935 | 0.00 | 5935 | 0.00 |

</details>


total 61 s
