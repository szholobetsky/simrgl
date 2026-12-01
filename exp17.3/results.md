# exp17.3 faceted — results

A change tree (v2, exp17.1) named over the files' declared categories (their path in the band tree v3.1, 0.5 / 0.05): **v2 name ‖ declared categories**.

(b) the tree is v2's (weights (0.2, 1.0, 0.0, 0.0), chosen in exp17.1): see exp17.1/results.md.

(a) the node gathering a slice carries the slice's name: rule groups 0/11, dialects 0/28 (band tree v3.1: see exp17.2)

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97); **override** = a child whose label the query names wins outright, **bonus** = the named label words add their idf to "where does the word live"; **no labels** = v2's own descent on this same tree:

| queries | no labels (v2), raw | no labels, translated | override, raw | override, translated | bonus, raw | bonus, translated |
|---|---|---|---|---|---|---|
| tasks as written | 16 / **9** | 19 / **11** | 5 / **4** | 3 / **2** | 16 / **9** | 18 / **11** |
| Claude's paraphrases | 11 / **8** | 14 / **10** | 6 / **4** | 3 / **0** | 11 / **8** | 14 / **10** |
| qwen's paraphrases | 11 / **6** | 15 / **9** | 1 / **1** | 1 / **0** | 11 / **6** | 15 / **9** |

<details><summary>slices, one by one</summary>

| slice | files | node (label) | size | purity | named |
|---|---|---|---|---|---|
| dialect ansi | 421 | add ‖ dialects + file | 4033 | 0.09 |  |
| dialect athena | 103 | add ‖ dialects + file | 4033 | 0.02 |  |
| dialect bigquery | 291 | dialects ‖ file + hash | 2592 | 0.09 |  |
| dialect clickhouse | 117 | dialects ‖ file + hash | 2592 | 0.04 |  |
| dialect databricks | 121 | support ‖ dialects + test | 5497 | 0.02 |  |
| dialect db2 | 47 | add ‖ dialects + file | 4033 | 0.01 |  |
| dialect doris | 95 | add ‖ dialects + file | 4033 | 0.02 |  |
| dialect duckdb | 84 | dialects ‖ file + hash | 2592 | 0.03 |  |
| dialect exasol | 123 | test ‖ test + fixtures | 5972 | 0.02 |  |
| dialect flink | 36 | add ‖ dialects + file | 4033 | 0.01 |  |
| dialect greenplum | 25 | add ‖ dialects + file | 4033 | 0.01 |  |
| dialect hive | 95 | dialects ‖ file + hash | 2592 | 0.03 |  |
| dialect impala | 19 | sql ‖ table + hash | 115 | 0.14 |  |
| dialect mariadb | 449 | sql ‖ dialects + file | 4601 | 0.08 |  |
| dialect materialize | 35 | support ‖ dialects + test | 5497 | 0.01 |  |
| dialect mysql | 428 | sql ‖ dialects + file | 4601 | 0.07 |  |
| dialect oracle | 205 | support ‖ dialects + test | 5497 | 0.04 |  |
| dialect postgres | 343 | add ‖ dialects + file | 4033 | 0.07 |  |
| dialect redshift | 161 | support ‖ dialects + test | 5497 | 0.03 |  |
| dialect snowflake | 481 | support ‖ dialects + test | 5497 | 0.09 |  |
| dialect soql | 8 | select ‖ file + select | 63 | 0.11 |  |
| dialect sparksql | 269 | add ‖ dialects + file | 4033 | 0.06 |  |
| dialect sqlite | 77 | add ‖ dialects + file | 4033 | 0.02 |  |
| dialect starrocks | 33 | support ‖ file + dialects | 452 | 0.06 |  |
| dialect teradata | 38 | dialects ‖ file + hash | 2592 | 0.01 |  |
| dialect trino | 51 | dialects ‖ file + hash | 2592 | 0.02 |  |
| dialect tsql | 365 | add ‖ dialects + file | 4033 | 0.08 |  |
| dialect vertica | 89 | dialects ‖ file + hash | 2592 | 0.03 |  |
| rules aliasing | 22 | rule ‖ rules + rule | 244 | 0.09 |  |
| rules ambiguous | 18 | rule ‖ rules + rule | 244 | 0.07 |  |
| rules capitalisation | 11 | test ‖ test + fixtures | 5972 | 0.00 |  |
| rules convention | 26 | rule ‖ rules + rule | 244 | 0.11 |  |
| rules jinja | 2 | rule ‖ rules + rule | 244 | 0.01 |  |
| rules layout | 40 | rule ‖ rules + rule | 244 | 0.13 |  |
| rules oracle | 2 | rule ‖ rules + rule | 244 | 0.01 |  |
| rules postgres | 4 | rule ‖ rules + rule | 244 | 0.02 |  |
| rules references | 14 | rule ‖ rules + rule | 244 | 0.06 |  |
| rules structure | 24 | rule ‖ rules + rule | 244 | 0.09 |  |
| rules tsql | 8 | rule ‖ rules + rule | 244 | 0.03 |  |

</details>

## The tree, four levels

- **test ‖ test + fixtures** (5972)
  - **test ‖ dialects + test** (5705)
    - **support ‖ dialects + test** (5497)
      - **sql ‖ dialects + file** (4601)
      - **_hash ‖ file + dialects** (339)
      - **rule ‖ rules + rule** (244)
      - **_hash ‖ file + create** (115)
      - **fix ‖ src + sqlfluff** (94)
      - **oracle ‖ oracle + hash** (64)
      - **parser ‖ core + parser** (40)
    - **signal ‖ mysql + file** (48)
      - **name ‖ signal + hash** (22)
      - **sqlstate ‖ condition + hash** (14)
      - **multiple ‖ multiple + hash** (8)
      - **mysql ‖ mysql + condition** (4)
    - **statement ‖ file + mariadb** (48)
      - **prepared ‖ mysql + redshift** (21)
      - **prepare ‖ mysql + mariadb** (14)
      - **prepared ‖ hash + mariadb** (13)
    - **docs ‖ docsv + src** (44)
      - **api ‖ generate + main** (18)
      - **picker ‖ vitepress + theme** (15)
      - **adopt ‖ vitepress + theme** (11)
    - **sqlmesh ‖ sqlfluff + plugins** (27)
      - **fixtures ‖ sqlmesh + templater** (20)
      - **init ‖ src + sqlfluff** (7)
    - **sequence ‖ sequence + create** (21)
    - **databricks ‖ databricks + magic** (20)
  - **rust ‖ src + sqlfluff** (124)
    - **token ‖ table + child** (28)
      - **src ‖ sqlfluffrs + token** (19)
      - **utils ‖ utils + rust** (9)
    - **test ‖ tests + dialects** (24)
    - **pyo3 ‖ python + error** (22)
    - **frame ‖ table + child** (17)
    - **cp04 ‖ rules + rule** (15)
    - **workspace ‖ edition + name** (12)
    - **concept ‖ parser + table** (6)
  - **word ‖ create + hash** (39)
    - **exasol ‖ exasol + hash** (25)
    - **dialect ‖ materialize + statement** (14)
  - **diagnostics ‖ diagnostics + condition** (32)
    - **yml ‖ hash + mariadb** (21)
    - **session ‖ condition + variable** (11)
  - **select ‖ select + update** (31)
    - **yml ‖ hash + mariadb** (22)
    - **sql ‖ update + mysql** (9)
  - **truncate ‖ truncate + table** (21)
  - **table ‖ table + create** (20)

total 68 s
