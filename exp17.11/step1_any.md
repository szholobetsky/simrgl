# exp17.11 step 1 — boyan's own list on the queries that name a group (any word)

155 groups. Queries naming one: tasks as written 100, Claude's paraphrases 86, qwen's paraphrases 99

Gold files in boyan's list, top 10 / top 50 (sum over the queries naming a group):

| queries | n | B0 | G1 query + names | G2 names only from the group | G3 + 2 group names |
|---|---|---|---|---|---|
| tasks as written | 100 | 113 / 120 | 107 / 111 | 101 / 103 | 112 / 130 |
| Claude's paraphrases | 86 | 60 / 60 | 57 / 59 | 50 / 54 | 65 / 70 |
| qwen's paraphrases | 99 | 72 / 75 | 73 / 74 | 54 / 56 | 76 / 84 |

Per query vs B0, top 10, better / worse (sign test p):

| queries | G1 | G2 | G3 |
|---|---|---|---|
| tasks as written | 1 / 2 (p = 1.00) | 6 / 7 (p = 1.00) | 4 / 5 (p = 1.00) |
| Claude's paraphrases | 7 / 10 (p = 0.63) | 5 / 13 (p = 0.10) | 5 / 2 (p = 0.45) |
| qwen's paraphrases | 11 / 7 (p = 0.48) | 5 / 13 (p = 0.10) | 7 / 2 (p = 0.18) |

Group words in the queries: fix 86, query 75, parse 67, table 62, grammar 60, statement 60, cases 57, segment 55, check 50, sqlfluff 49, create 48, code 47, parser 46, snowflake 42, databricks 38, reference 37, line 35, statements 35, error 35, case 33
