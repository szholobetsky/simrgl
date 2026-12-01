# exp17.8 — D-masks words and the vocabulary together

A plain magura · B + D-masks words (exp16.5) · C + vocab as the fifth source (exp17.6) · D1 words + vocab chosen from the query as is · D2 words + vocab chosen from the query with the words.

## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10

| queries | A | B | C | D1 | D2 |
|---|---|---|---|---|---|
| tasks as written | 141 · 90 · 0.372 | 146 · 89 · 0.394 | 142 · 90 · 0.391 | 145 · 90 · 0.410 | 145 · 89 · 0.411 |
| Claude's paraphrases | 119 · 83 · 0.318 | 136 · 85 · 0.358 | 130 · 83 · 0.338 | 144 · 87 · 0.390 | 141 · 87 · 0.373 |
| qwen's paraphrases | 94 · 63 · 0.252 | 100 · 65 · 0.267 | 105 · 66 · 0.287 | 109 · 68 · 0.296 | 106 · 68 · 0.286 |

## Per task: better / worse (sign test p)

| queries | D1 vs A | D2 vs A | D1 vs B (adding the vocab to the words) | D1 vs C (adding the words to the vocab) |
|---|---|---|---|---|
| tasks as written | 11 / 7 (p = 0.481) | 12 / 8 (p = 0.503) | 7 / 5 (p = 0.774) | 7 / 4 (p = 0.549) |
| Claude's paraphrases | 21 / 5 (p = 0.002) | 20 / 6 (p = 0.009) | 6 / 3 (p = 0.508) | 15 / 6 (p = 0.078) |
| qwen's paraphrases | 13 / 2 (p = 0.007) | 12 / 2 (p = 0.013) | 7 / 1 (p = 0.070) | 4 / 0 (p = 0.125) |

total 4444 s
