# exp17.7 — the ceiling for pairs of names (oracle)

For each future task the best single name, the best union and the best intersection of two names of the vocabulary, by Dice with the task's real files (those that existed at the cut). An oracle: the files are known; it shows how much a second name could add, not how often it can be found from the query.

## anchors (352 names) — 100 future tasks

| description of a task | mean Dice (ceiling) | tasks with Dice ≥ 0.5 | tasks it beats one name by ≥ 0.1 |
|---|---|---|---|
| one name | 0.504 | 56 | |
| two names, union (∪) | 0.522 | 62 | 9 |
| two names, intersection (∩) | 0.569 | 63 | 50 |
| the best of the three per task | 0.657 | 76 | |

By the size of a task (files at the cut): mean Dice one name / ∪ / ∩

| task size | tasks | one | ∪ | ∩ |
|---|---|---|---|---|
| 1 file | 31 | 0.522 | 0.522 | 0.802 |
| 2–3 files | 42 | 0.562 | 0.575 | 0.560 |
| 4–10 files | 21 | 0.381 | 0.432 | 0.362 |
| > 10 files | 6 | 0.440 | 0.461 | 0.149 |

Examples where a pair beats one name most:

- 8555 «StarRocks: PARTITION BY LIST is not supported, and fails to parse vali» (1 files): one `anchor:distribution` 0.29 → ∩ `anchor:dialect , anchor:expressions` 1.00
- 8575 «Hive/Impala: support the NULL-safe equals operator `<=>`» (1 files): one `anchor:setexpressionsegment` 0.40 → ∩ `anchor:primitivetypesegment , anchor:setexpressionsegment` 1.00
- 8365 «Snowflake: DCM DEFINE gaps (DEFINE PIPE, DEFINE FILE FORMAT, external » (3 files): one `anchor:stage` 0.25 → ∩ `anchor:stage , anchor:define` 0.80
- 8674 «DuckDB: Parse CHECKPOINT statements» (1 files): one `anchor:comprehension` 0.50 → ∩ `anchor:createfunctionstatementsegment , anchor:comprehension` 1.00
- 8526 «Redshift: parse array accessors in SUPER paths in the FROM clause» (1 files): one `anchor:isolation` 0.50 → ∩ `anchor:permission , anchor:isolation` 1.00
- 8617 «LT05: Do not move a trailing comment that contains a template tag» (2 files): one `anchor:rebreak` 0.57 → ∩ `anchor:rebreak , anchor:indents` 1.00
- 8476 «fix(diff-quality): skip linting when no eligible files remain» (2 files): one `anchor:quality` 0.57 → ∩ `anchor:plugin , anchor:quality` 1.00
- 8515 «SparkSQL: support EXECUTE IMMEDIATE» (1 files): one `anchor:joinclausesegment` 0.67 → ∩ `anchor:createfunctionstatementsegment , anchor:primitivetypesegment` 1.00
- 8519 «Databricks: parse DROP MATERIALIZED VIEW» (1 files): one `anchor:expectation` 0.67 → ∩ `anchor:mask , anchor:expectation` 1.00
- 8644 «build(deps): bump shell-quote from 1.8.3 to 1.12.0 in /docsv» (1 files): one `anchor:pnpm` 0.67 → ∩ `anchor:pnpm , anchor:settings` 1.00

## all names (400) — 100 future tasks

| description of a task | mean Dice (ceiling) | tasks with Dice ≥ 0.5 | tasks it beats one name by ≥ 0.1 |
|---|---|---|---|
| one name | 0.606 | 69 | |
| two names, union (∪) | 0.619 | 75 | 6 |
| two names, intersection (∩) | 0.633 | 71 | 46 |
| the best of the three per task | 0.735 | 87 | |

By the size of a task (files at the cut): mean Dice one name / ∪ / ∩

| task size | tasks | one | ∪ | ∩ |
|---|---|---|---|---|
| 1 file | 31 | 0.637 | 0.637 | 0.925 |
| 2–3 files | 42 | 0.697 | 0.701 | 0.594 |
| 4–10 files | 21 | 0.451 | 0.499 | 0.394 |
| > 10 files | 6 | 0.348 | 0.371 | 0.241 |

Examples where a pair beats one name most:

- 8684 «build(deps): bump rustls from 0.23.37 to 0.23.45 in /sqlfluffrs» (1 files): one `jira:deps` 0.67 → ∩ `jira:prep , jira:deps` 1.00
- 8683 «docs: link navbar logo to sqlfluff.com» (1 files): one `jira:docsv` 0.67 → ∩ `jira:publishing , jira:docsv` 1.00
- 8674 «DuckDB: Parse CHECKPOINT statements» (1 files): one `code:objectliteralelementsegment` 0.67 → ∩ `code:lambda , code:objectliteralelementsegment` 1.00
- 8515 «SparkSQL: support EXECUTE IMMEDIATE» (1 files): one `jira:history` 0.67 → ∩ `code:loaddatasegment , jira:history` 1.00
- 8519 «Databricks: parse DROP MATERIALIZED VIEW» (1 files): one `code:propertynamesegment` 0.67 → ∩ `code:parameterized , code:propertynamesegment` 1.00
- 8644 «build(deps): bump shell-quote from 1.8.3 to 1.12.0 in /docsv» (1 files): one `path:pnpm` 0.67 → ∩ `jira:dependencies , path:pnpm` 1.00
- 8640 «build(deps): bump joi from 17.13.3 to 17.13.8 in /docsv» (1 files): one `path:pnpm` 0.67 → ∩ `jira:dependencies , path:pnpm` 1.00
- 8639 «build(deps): bump postcss from 8.5.14 to 8.5.28 in /docsv» (1 files): one `path:pnpm` 0.67 → ∩ `jira:dependencies , path:pnpm` 1.00
- 8630 «build(deps): bump axios from 1.16.1 to 1.20.0 in /docsv» (1 files): one `path:pnpm` 0.67 → ∩ `jira:dependencies , path:pnpm` 1.00
- 8618 «build(deps): bump github/issue-labeler from 3.4 to 3.5 in the github-a» (1 files): one `jira:labeler` 0.67 → ∩ `jira:labeler , path:workflows` 1.00

