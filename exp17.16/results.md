# exp17.16 — boyan's words: masks vs vote (D-masks + RM3) in magura's search

A plain magura · M10 boyan today (10 D-masks words) · V10 / V20 vote of D-masks and RM3, 10 / 20 words;
boyan's names' files the fifth list in M10, V10, V20.

## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10

| queries | A | M10 | V10 | V20 |
|---|---|---|---|---|
| tasks as written (100) | 144 · 89 · 0.371 | 153 · 90 · 0.424 | 154 · 88 · 0.412 | 152 · 87 · 0.412 |
| Claude's paraphrases (100) | 120 · 82 · 0.315 | 131 · 81 · 0.328 | 127 · 79 · 0.309 | 129 · 81 · 0.324 |
| qwen's paraphrases (100) | 94 · 63 · 0.244 | 109 · 68 · 0.294 | 106 · 65 · 0.283 | 105 · 67 · 0.286 |

## Per task: better / worse (sign test p)

| queries | M10 vs A | V10 vs A | V20 vs A | V10 vs M10 | V20 vs M10 | V20 vs V10 |
|---|---|---|---|---|---|---|
| tasks as written | 15 / 8 (p = 0.210) | 14 / 8 (p = 0.286) | 15 / 9 (p = 0.307) | 5 / 3 (p = 0.727) | 4 / 4 (p = 1.000) | 3 / 4 (p = 1.000) |
| Claude's paraphrases | 14 / 9 (p = 0.405) | 13 / 11 (p = 0.839) | 16 / 10 (p = 0.327) | 6 / 11 (p = 0.332) | 6 / 5 (p = 1.000) | 9 / 6 (p = 0.607) |
| qwen's paraphrases | 14 / 4 (p = 0.031) | 16 / 8 (p = 0.152) | 15 / 9 (p = 0.307) | 5 / 9 (p = 0.424) | 4 / 8 (p = 0.388) | 4 / 4 (p = 1.000) |

total 1041 s
