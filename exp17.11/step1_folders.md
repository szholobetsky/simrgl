# exp17.11 step 1 — boyan's own list on the queries that name a group (a folder name)

34 groups. Queries naming one: tasks as written 95, Claude's paraphrases 45, qwen's paraphrases 53

Gold files in boyan's list, top 10 / top 50 (sum over the queries naming a group):

| queries | n | B0 | G1 query + names | G2 names only from the group | G3 + 2 group names |
|---|---|---|---|---|---|
| tasks as written | 95 | 103 / 106 | 103 / 106 | 82 / 84 | 104 / 119 |
| Claude's paraphrases | 45 | 37 / 37 | 36 / 39 | 33 / 37 | 41 / 46 |
| qwen's paraphrases | 53 | 45 / 46 | 50 / 51 | 34 / 37 | 53 / 58 |

Per query vs B0, top 10, better / worse (sign test p):

| queries | G1 | G2 | G3 |
|---|---|---|---|
| tasks as written | 1 / 1 (p = 1.00) | 8 / 13 (p = 0.38) | 5 / 4 (p = 1.00) |
| Claude's paraphrases | 5 / 6 (p = 1.00) | 5 / 8 (p = 0.58) | 5 / 2 (p = 0.45) |
| qwen's paraphrases | 9 / 4 (p = 0.27) | 7 / 13 (p = 0.26) | 8 / 1 (p = 0.04) |

Group words in the queries: grammar 60, sqlfluff 49, parser 46, snowflake 42, databricks 38, reference 37, rules 30, clickhouse 20, nested 17, sparksql 17, postgres 17, source 16, ansi 15, cli 15, oracle 15, core 14, config 13, references 12, dbt 11, segments 11
