# exp17.16 part 2 — RM3 weighed by rarity (idf), voted with D-masks

A plain magura · M10 boyan today · V10 / V20 part 1's vote (RM3 without idf) · V10i / V20i vote with RM3-idf

M10 rerun gives part 1's top 10 in 300 of 300 queries.

## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10

| queries | A | M10 | V10 | V20 | V10i | V20i |
|---|---|---|---|---|---|---|
| tasks as written (100) | 144 · 89 · 0.371 | 153 · 90 · 0.424 | 154 · 88 · 0.412 | 152 · 87 · 0.412 | 155 · 89 · 0.420 | 157 · 89 · 0.426 |
| Claude's paraphrases (100) | 120 · 82 · 0.315 | 131 · 81 · 0.328 | 127 · 79 · 0.309 | 129 · 81 · 0.324 | 128 · 80 · 0.319 | 137 · 83 · 0.348 |
| qwen's paraphrases (100) | 94 · 63 · 0.244 | 109 · 68 · 0.294 | 106 · 65 · 0.283 | 105 · 67 · 0.286 | 110 · 66 · 0.299 | 108 · 65 · 0.287 |

## Per task: better / worse (sign test p)

| queries | V10i vs M10 | V20i vs M10 | V10i vs V10 | V20i vs V20 | V20i vs A |
|---|---|---|---|---|---|
| tasks as written | 3 / 1 (p = 0.625) | 5 / 1 (p = 0.219) | 2 / 2 (p = 1.000) | 4 / 1 (p = 0.375) | 15 / 8 (p = 0.210) |
| Claude's paraphrases | 6 / 10 (p = 0.454) | 10 / 6 (p = 0.454) | 7 / 4 (p = 0.549) | 7 / 2 (p = 0.180) | 19 / 11 (p = 0.200) |
| qwen's paraphrases | 7 / 6 (p = 1.000) | 5 / 6 (p = 1.000) | 7 / 3 (p = 0.344) | 5 / 2 (p = 0.453) | 16 / 7 (p = 0.093) |

Words V20i adds beyond the D-masks words, the most frequent: support (38), alter (32), const (26), view (25), create (24), table (21), dialect (21), evaluates (20), partition (19), oracle (19), rule (18), bigquery (18), expression (18), drop (16), st10 (16), snowflake (15), statement (15), big (15), clause (14), dbt (14), filename (14), add (13), introduces (13), stdin (13), interval (12)

total 693 s
