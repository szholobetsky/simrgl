# exp17.3 faceted — results

A change tree (v2, exp17.1) named over the files' declared categories (their path in the band tree v3.1, 0.5 / 0.05): **v2 name ‖ declared categories**.

(b) the tree is v2's: median smallest node holding a test task's files 447, 58 / 66 smaller than the folder.

(a) the node gathering a slice carries the slice's name: rule groups 0/11, dialects 2/28 (v2's names: 0/11, 2/28; band tree v3.1: dialects 9/28)

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97); **override** = a child whose label the query names wins outright, **bonus** = the named label words add their idf to "where does the word live" (v2's descent, no labels, in brackets):

| queries | override, raw | override, translated | bonus, raw | bonus, translated |
|---|---|---|---|---|
| tasks as written | 4 / **4** (v2 14 / 5) | 4 / **4** (v2 22 / 10) | 14 / **5** (v2 14 / 5) | 23 / **11** (v2 22 / 10) |
| Claude's paraphrases | 9 / **5** (v2 12 / 7) | 8 / **5** (v2 20 / 11) | 12 / **7** (v2 12 / 7) | 20 / **11** (v2 20 / 11) |
| qwen's paraphrases | 7 / **4** (v2 23 / 13) | 3 / **1** (v2 23 / 12) | 23 / **13** (v2 23 / 13) | 23 / **12** (v2 23 / 12) |

<details><summary>slices, one by one</summary>

| slice | files | node (label) | size | purity | named |
|---|---|---|---|---|---|
| dialect ansi | 421 | sql ‖ dialects + file | 3958 | 0.09 |  |
| dialect athena | 103 | _hash ‖ file + hash | 3421 | 0.03 |  |
| dialect bigquery | 291 | _hash ‖ file + hash | 3421 | 0.07 |  |
| dialect clickhouse | 117 | _hash ‖ file + hash | 3421 | 0.03 |  |
| dialect databricks | 121 | fixtures ‖ dialects + test | 5024 | 0.02 |  |
| dialect db2 | 47 | _hash ‖ file + hash | 3421 | 0.01 |  |
| dialect doris | 95 | _hash ‖ file + hash | 3421 | 0.03 |  |
| dialect duckdb | 84 | _hash ‖ file + hash | 3421 | 0.02 |  |
| dialect exasol | 123 | fixtures ‖ dialects + test | 5024 | 0.02 |  |
| dialect flink | 36 | _hash ‖ file + hash | 3421 | 0.01 |  |
| dialect greenplum | 25 | _hash ‖ file + hash | 3421 | 0.01 |  |
| dialect hive | 95 | _hash ‖ file + hash | 3421 | 0.03 |  |
| dialect impala | 19 | impala ‖ impala + create | 18 | 0.89 | yes |
| dialect mariadb | 449 | add ‖ dialects + test | 4580 | 0.08 |  |
| dialect materialize | 35 | fixtures ‖ dialects + test | 5024 | 0.01 |  |
| dialect mysql | 428 | add ‖ dialects + test | 4580 | 0.08 |  |
| dialect oracle | 205 | _hash ‖ file + hash | 3421 | 0.05 |  |
| dialect postgres | 343 | _hash ‖ file + hash | 3421 | 0.08 |  |
| dialect redshift | 161 | sql ‖ dialects + file | 3958 | 0.03 |  |
| dialect snowflake | 480 | add ‖ dialects + test | 4580 | 0.10 |  |
| dialect soql | 8 | _hash ‖ file + hash | 3421 | 0.00 |  |
| dialect sparksql | 269 | _hash ‖ file + hash | 3421 | 0.07 |  |
| dialect sqlite | 77 | _hash ‖ file + hash | 3421 | 0.02 |  |
| dialect starrocks | 33 | _hash ‖ hash + create | 107 | 0.26 |  |
| dialect teradata | 38 | teradata ‖ teradata + create | 34 | 1.00 | yes |
| dialect trino | 51 | _hash ‖ file + hash | 3421 | 0.01 |  |
| dialect tsql | 365 | _hash ‖ file + hash | 3421 | 0.09 |  |
| dialect vertica | 89 | _hash ‖ file + hash | 3421 | 0.02 |  |
| rules aliasing | 22 | fix ‖ dialects + test | 447 | 0.05 |  |
| rules ambiguous | 18 | fix ‖ dialects + test | 447 | 0.04 |  |
| rules capitalisation | 11 | fix ‖ dialects + test | 447 | 0.02 |  |
| rules convention | 26 | fix ‖ dialects + test | 447 | 0.06 |  |
| rules jinja | 2 | fix ‖ dialects + test | 447 | 0.00 |  |
| rules layout | 40 | fix ‖ dialects + test | 447 | 0.09 |  |
| rules oracle | 2 | fix ‖ dialects + test | 447 | 0.00 |  |
| rules postgres | 4 | fix ‖ dialects + test | 447 | 0.01 |  |
| rules references | 14 | fix ‖ dialects + test | 447 | 0.03 |  |
| rules structure | 24 | fix ‖ dialects + test | 447 | 0.05 |  |
| rules tsql | 8 | fix ‖ dialects + test | 447 | 0.02 |  |

</details>

## The tree, four levels

- **test ‖ test + fixtures** (5935)
  - **support ‖ dialects + test** (5681)
    - **fixtures ‖ dialects + test** (5024)
      - **add ‖ dialects + test** (4580)
      - **linter ‖ autofix + linter** (205)
      - **_hash ‖ file + dialects** (115)
      - **sql ‖ file + dialects** (44)
      - **sequence ‖ sequence + create** (30)
      - **sqlmesh ‖ sqlfluff + plugins** (27)
      - **metas ‖ metas + jinja** (23)
    - **fix ‖ dialects + test** (447)
      - **rules ‖ rules + fixtures** (94)
      - **yml ‖ cases + std** (89)
      - **core ‖ core + init** (65)
      - **parser ‖ parser + core** (62)
      - **test ‖ dialects + parser** (57)
      - **sqlfluff ‖ eval + rule** (45)
      - **utils ‖ utils + init** (35)
    - **show ‖ show + sparksql** (54)
      - **add ‖ sparksql + athena** (21)
      - **athena ‖ athena + show** (17)
      - **sparksql ‖ sparksql + redshift** (16)
    - **docs ‖ docs + source** (52)
      - **configuration ‖ configuration + partials** (22)
      - **documentation ‖ contributing + guides** (20)
      - **create ‖ reference + contributing** (10)
    - **label ‖ file + label** (44)
      - **label ‖ label + mysql** (17)
      - **multiple ‖ multiple + mariadb** (17)
      - **support ‖ oracle + loop** (10)
    - **select ‖ select + file** (38)
      - **qualify ‖ qualify + bigquery** (20)
      - **union ‖ select + union** (18)
    - **begin ‖ begin + end** (22)
  - **mariadb ‖ mysql + mariadb** (99)
    - **condition ‖ sqlstate + condition** (24)
    - **sql ‖ linter + autofix** (20)
    - **signal ‖ signal + multiple** (20)
    - **handler ‖ handler + mariadb** (16)
    - **sqlexception ‖ handler + mysql** (15)
    - **resignal ‖ signal + mariadb** (4)
  - **docsv ‖ docsv + src** (56)
    - **docs ‖ generate + main** (21)
    - **fix ‖ development + usage** (19)
    - **configuration ‖ configuration + templating** (8)
    - **guide ‖ guide + usage** (8)
  - **outfile ‖ outfile + fields** (30)
    - **terminated ‖ hash + mariadb** (20)
    - **escaped ‖ hash + mariadb** (6)
    - **clickhouse ‖ clickhouse + hash** (4)
  - **autofix ‖ autofix + linter** (25)
  - **github ‖ github + src** (24)
  - **truncate ‖ truncate + table** (20)

total 60 s
