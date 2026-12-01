# exp17.9 — boyan as built: exp17.8's D1 from the package

A plain magura (exp16.5) · D1 exp17.8 (the experiment's own code) · boyan (simargl neighbours) · boyan (bm25 neighbours)

## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10

| queries | A | D1 exp17.8 | boyan simargl | boyan bm25 |
|---|---|---|---|---|
| tasks as written | 141 · 90 · 0.372 | 145 · 90 · 0.410 | 150 · 91 · 0.422 | 155 · 90 · 0.430 |
| Claude's paraphrases | 119 · 83 · 0.318 | 144 · 87 · 0.390 | 135 · 82 · 0.341 | 133 · 83 · 0.347 |
| qwen's paraphrases | 94 · 63 · 0.252 | 109 · 68 · 0.296 | 104 · 66 · 0.279 | 107 · 66 · 0.293 |

## Per task: better / worse (sign test p)

| queries | boyan simargl vs A | boyan bm25 vs A | boyan simargl vs D1 exp17.8 | bm25 vs simargl |
|---|---|---|---|---|
| tasks as written | 12 / 5 (p = 0.143) | 18 / 8 (p = 0.076) | 3 / 0 (p = 0.250) | 10 / 8 (p = 0.815) |
| Claude's paraphrases | 16 / 6 (p = 0.052) | 17 / 6 (p = 0.035) | 3 / 10 (p = 0.092) | 4 / 6 (p = 0.754) |
| qwen's paraphrases | 11 / 3 (p = 0.057) | 14 / 5 (p = 0.064) | 0 / 4 (p = 0.125) | 8 / 6 (p = 0.791) |

total 4946 s
