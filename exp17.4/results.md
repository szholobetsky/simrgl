# exp17.4 hybrid — results

A change tree (v2, exp17.1), each branch with its band word beside its v2 name (the identity of its files' words, share > 0.5, not a change ancestor's identity): **v2 name | band word**.

(b) the tree is v2's (weights (0.2, 1.0, 0.0, 0.0), chosen in exp17.1): see exp17.1/results.md.

(a) the node gathering a slice carries the slice's name: rule groups 0/11, dialects 0/28 (band tree v3.1: see exp17.2)

(c) descent — all steps right / reached ≤ 50 files holding ≥ 80 % of the task (of 97); **override** = a child whose label the query names wins outright, **bonus** = the named label words add their idf to "where does the word live"; **no labels** = v2's own descent on this same tree:

| queries | no labels (v2), raw | no labels, translated | override, raw | override, translated | bonus, raw | bonus, translated |
|---|---|---|---|---|---|---|
| tasks as written | 16 / **9** | 19 / **11** | 8 / **7** | 8 / **7** | 16 / **9** | 19 / **11** |
| Claude's paraphrases | 11 / **8** | 14 / **10** | 8 / **5** | 12 / **7** | 11 / **8** | 14 / **10** |
| qwen's paraphrases | 11 / **6** | 15 / **9** | 1 / **0** | 2 / **2** | 11 / **6** | 17 / **10** |

<details><summary>slices, one by one</summary>

| slice | files | node (label) | size | purity | named |
|---|---|---|---|---|---|
| dialect ansi | 421 | add | — | 4033 | 0.09 |  |
| dialect athena | 103 | add | — | 4033 | 0.02 |  |
| dialect bigquery | 291 | dialects | — | 2592 | 0.09 |  |
| dialect clickhouse | 117 | dialects | — | 2592 | 0.04 |  |
| dialect databricks | 121 | support | — | 5497 | 0.02 |  |
| dialect db2 | 47 | add | — | 4033 | 0.01 |  |
| dialect doris | 95 | add | — | 4033 | 0.02 |  |
| dialect duckdb | 84 | dialects | — | 2592 | 0.03 |  |
| dialect exasol | 123 | test | test | 5972 | 0.02 |  |
| dialect flink | 36 | add | — | 4033 | 0.01 |  |
| dialect greenplum | 25 | add | — | 4033 | 0.01 |  |
| dialect hive | 95 | dialects | — | 2592 | 0.03 |  |
| dialect impala | 19 | sql | create | 115 | 0.14 |  |
| dialect mariadb | 449 | sql | — | 4601 | 0.08 |  |
| dialect materialize | 35 | support | — | 5497 | 0.01 |  |
| dialect mysql | 428 | sql | — | 4601 | 0.07 |  |
| dialect oracle | 205 | support | — | 5497 | 0.04 |  |
| dialect postgres | 343 | add | — | 4033 | 0.07 |  |
| dialect redshift | 161 | support | — | 5497 | 0.03 |  |
| dialect snowflake | 481 | support | — | 5497 | 0.09 |  |
| dialect soql | 8 | select | hash | 63 | 0.11 |  |
| dialect sparksql | 269 | add | — | 4033 | 0.06 |  |
| dialect sqlite | 77 | add | — | 4033 | 0.02 |  |
| dialect starrocks | 33 | support | hash | 452 | 0.06 |  |
| dialect teradata | 38 | dialects | — | 2592 | 0.01 |  |
| dialect trino | 51 | dialects | — | 2592 | 0.02 |  |
| dialect tsql | 365 | add | — | 4033 | 0.08 |  |
| dialect vertica | 89 | dialects | — | 2592 | 0.03 |  |
| rules aliasing | 22 | rule | rules | 244 | 0.09 |  |
| rules ambiguous | 18 | rule | rules | 244 | 0.07 |  |
| rules capitalisation | 11 | test | test | 5972 | 0.00 |  |
| rules convention | 26 | rule | rules | 244 | 0.11 |  |
| rules jinja | 2 | rule | rules | 244 | 0.01 |  |
| rules layout | 40 | rule | rules | 244 | 0.13 |  |
| rules oracle | 2 | rule | rules | 244 | 0.01 |  |
| rules postgres | 4 | rule | rules | 244 | 0.02 |  |
| rules references | 14 | rule | rules | 244 | 0.06 |  |
| rules structure | 24 | rule | rules | 244 | 0.09 |  |
| rules tsql | 8 | rule | rules | 244 | 0.03 |  |

</details>

## The tree, four levels

- **test | test** (5972)
  - **test | —** (5705)
    - **support | —** (5497)
      - **sql | —** (4601)
      - **_hash | snowflake** (339)
      - **rule | rules** (244)
      - **_hash | hash** (115)
      - **fix | —** (94)
      - **oracle | oracle** (64)
      - **parser | core** (40)
    - **signal | signal** (48)
      - **name | mariadb** (22)
      - **sqlstate | condition** (14)
      - **multiple | multiple** (8)
      - **mysql | mysql** (4)
    - **statement | —** (48)
      - **prepared | —** (21)
      - **prepare | prepare** (14)
      - **prepared | prepared** (13)
    - **docs | docsv** (44)
      - **api | —** (18)
      - **picker | —** (15)
      - **adopt | —** (11)
    - **sqlmesh | sqlmesh** (27)
      - **fixtures | —** (20)
      - **init | —** (7)
    - **sequence | sequence** (21)
    - **databricks | databricks** (20)
  - **rust | sqlfluffrs** (124)
    - **token | —** (28)
      - **src | —** (19)
      - **utils | parser** (9)
    - **test | —** (24)
    - **pyo3 | —** (22)
    - **frame | parser** (17)
    - **cp04 | rules** (15)
    - **workspace | cargo** (12)
    - **concept | parser** (6)
  - **word | create** (39)
    - **exasol | —** (25)
    - **dialect | —** (14)
  - **diagnostics | diagnostics** (32)
    - **yml | file** (21)
    - **session | mysql** (11)
  - **select | select** (31)
    - **yml | lock** (22)
    - **sql | —** (9)
  - **truncate | truncate** (21)
  - **table | table** (20)

total 71 s
