# exp17.4 hybrid — results

A change tree (v2, exp17.1), each branch with its band word beside its v2 name (the identity of its files' words, share > 0.5, not a change ancestor's identity): **v2 name | band word**.

(b) the tree is v2's: median smallest node holding a test task's files 447, 58 / 66 smaller than the folder.

(a) the node gathering a slice carries the slice's name: rule groups 0/11, dialects 2/28 (v2's names: 0/11, 2/28; band tree v3.1: dialects 9/28)

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97); **override** = a child whose label the query names wins outright, **bonus** = the named label words add their idf to "where does the word live" (v2's descent, no labels, in brackets):

| queries | override, raw | override, translated | bonus, raw | bonus, translated |
|---|---|---|---|---|
| tasks as written | 4 / **2** (v2 14 / 5) | 5 / **3** (v2 22 / 10) | 15 / **5** (v2 14 / 5) | 23 / **11** (v2 22 / 10) |
| Claude's paraphrases | 11 / **4** (v2 12 / 7) | 13 / **5** (v2 20 / 11) | 12 / **7** (v2 12 / 7) | 20 / **11** (v2 20 / 11) |
| qwen's paraphrases | 7 / **3** (v2 23 / 13) | 6 / **2** (v2 23 / 12) | 22 / **12** (v2 23 / 13) | 23 / **12** (v2 23 / 12) |

<details><summary>slices, one by one</summary>

| slice | files | node (label) | size | purity | named |
|---|---|---|---|---|---|
| dialect ansi | 421 | sql | — | 3958 | 0.09 |  |
| dialect athena | 103 | _hash | — | 3421 | 0.03 |  |
| dialect bigquery | 291 | _hash | — | 3421 | 0.07 |  |
| dialect clickhouse | 117 | _hash | — | 3421 | 0.03 |  |
| dialect databricks | 121 | fixtures | — | 5024 | 0.02 |  |
| dialect db2 | 47 | _hash | — | 3421 | 0.01 |  |
| dialect doris | 95 | _hash | — | 3421 | 0.03 |  |
| dialect duckdb | 84 | _hash | — | 3421 | 0.02 |  |
| dialect exasol | 123 | fixtures | — | 5024 | 0.02 |  |
| dialect flink | 36 | _hash | — | 3421 | 0.01 |  |
| dialect greenplum | 25 | _hash | — | 3421 | 0.01 |  |
| dialect hive | 95 | _hash | — | 3421 | 0.03 |  |
| dialect impala | 19 | impala | impala | 18 | 0.89 | yes |
| dialect mariadb | 449 | add | — | 4580 | 0.08 |  |
| dialect materialize | 35 | fixtures | — | 5024 | 0.01 |  |
| dialect mysql | 428 | add | — | 4580 | 0.08 |  |
| dialect oracle | 205 | _hash | — | 3421 | 0.05 |  |
| dialect postgres | 343 | _hash | — | 3421 | 0.08 |  |
| dialect redshift | 161 | sql | — | 3958 | 0.03 |  |
| dialect snowflake | 480 | add | — | 4580 | 0.10 |  |
| dialect soql | 8 | _hash | — | 3421 | 0.00 |  |
| dialect sparksql | 269 | _hash | — | 3421 | 0.07 |  |
| dialect sqlite | 77 | _hash | — | 3421 | 0.02 |  |
| dialect starrocks | 33 | _hash | table | 107 | 0.26 |  |
| dialect teradata | 38 | teradata | teradata | 34 | 1.00 | yes |
| dialect trino | 51 | _hash | — | 3421 | 0.01 |  |
| dialect tsql | 365 | _hash | — | 3421 | 0.09 |  |
| dialect vertica | 89 | _hash | — | 3421 | 0.02 |  |
| rules aliasing | 22 | fix | rules | 447 | 0.05 |  |
| rules ambiguous | 18 | fix | rules | 447 | 0.04 |  |
| rules capitalisation | 11 | fix | rules | 447 | 0.02 |  |
| rules convention | 26 | fix | rules | 447 | 0.06 |  |
| rules jinja | 2 | fix | rules | 447 | 0.00 |  |
| rules layout | 40 | fix | rules | 447 | 0.09 |  |
| rules oracle | 2 | fix | rules | 447 | 0.00 |  |
| rules postgres | 4 | fix | rules | 447 | 0.01 |  |
| rules references | 14 | fix | rules | 447 | 0.03 |  |
| rules structure | 24 | fix | rules | 447 | 0.05 |  |
| rules tsql | 8 | fix | rules | 447 | 0.02 |  |

</details>

## The tree, four levels

- **test | test** (5935)
  - **support | —** (5681)
    - **fixtures | —** (5024)
      - **add | —** (4580)
      - **linter | linter** (205)
      - **_hash | file** (115)
      - **sql | exasol** (44)
      - **sequence | sequence** (30)
      - **sqlmesh | sqlmesh** (27)
      - **metas | metas** (23)
    - **fix | rules** (447)
      - **rules | rule** (94)
      - **yml | cases** (89)
      - **core | core** (65)
      - **parser | core** (62)
      - **test | —** (57)
      - **sqlfluff | sqlfluff** (45)
      - **utils | utils** (35)
    - **show | show** (54)
      - **add | _hash** (21)
      - **athena | athena** (17)
      - **sparksql | —** (16)
    - **docs | docs** (52)
      - **configuration | —** (22)
      - **documentation | —** (20)
      - **create | —** (10)
    - **label | label** (44)
      - **label | mysql** (17)
      - **multiple | _hash** (17)
      - **support | —** (10)
    - **select | select** (38)
      - **qualify | —** (20)
      - **union | ansi** (18)
    - **begin | begin** (22)
  - **mariadb | —** (99)
    - **condition | condition** (24)
    - **sql | —** (20)
    - **signal | signal** (20)
    - **handler | handler** (16)
    - **sqlexception | sqlexception** (15)
    - **resignal | resignal** (4)
  - **docsv | docsv** (56)
    - **docs | —** (21)
    - **fix | —** (19)
    - **configuration | configuration** (8)
    - **guide | guide** (8)
  - **outfile | outfile** (30)
    - **terminated | —** (20)
    - **escaped | escaped** (6)
    - **clickhouse | _hash** (4)
  - **autofix | autofix** (25)
  - **github | github** (24)
  - **truncate | truncate** (20)

total 62 s
