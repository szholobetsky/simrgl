# exp17.11 step 2 — G3 in magura's fusion (the queries where boyan's list changed)

A = plain magura (exp16.5) · B0 = boyan + D-masks words, bm25 neighbours (exp17.9) · G3 = the same with the group's two best names added to boyan's

## Gold files in the fused top 10 (sum) · tasks with ≥ 1

| queries | n | A | B0 | G3 |
|---|---|---|---|---|
| tasks as written | 94 | 127 · 86 | 140 · 86 | 141 · 87 |
| Claude's paraphrases | 45 | 67 · 45 | 69 · 44 | 66 · 45 |
| qwen's paraphrases | 51 | 63 · 44 | 71 · 45 | 70 · 45 |

## Per task: better / worse (sign test p)

| queries | G3 vs B0 | G3 vs A |
|---|---|---|
| tasks as written | 4 / 3 (p = 1.000) | 16 / 6 (p = 0.052) |
| Claude's paraphrases | 1 / 3 (p = 0.625) | 3 / 4 (p = 1.000) |
| qwen's paraphrases | 2 / 3 (p = 1.000) | 9 / 5 (p = 0.424) |

total 591 s
