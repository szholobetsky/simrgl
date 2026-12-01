# exp17.12 step 2 — granite's code words in magura's query

A = plain magura · W = + D-masks words (exp17.9 bm25) · GW = + granite's 10 code words instead · D+GW = both

## Gold files in the fused top 10 (sum) · tasks with ≥ 1 · mean recall@10

| queries | A | W | GW | D+GW |
|---|---|---|---|---|
| Claude's paraphrases | 119 · 83 · 0.318 | 133 · 83 · 0.347 | 126 · 80 · 0.314 | 132 · 83 · 0.339 |
| qwen's paraphrases | 94 · 63 · 0.252 | 107 · 66 · 0.293 | 112 · 72 · 0.315 | 110 · 70 · 0.314 |

## Per task: better / worse (sign test p)

| queries | GW vs W | D+GW vs W | GW vs A | D+GW vs A |
|---|---|---|---|---|
| Claude's paraphrases | 4 / 13 (p = 0.049) | 4 / 7 (p = 0.549) | 12 / 11 (p = 1.000) | 16 / 9 (p = 0.230) |
| qwen's paraphrases | 11 / 5 (p = 0.210) | 6 / 4 (p = 0.754) | 19 / 3 (p = 0.001) | 15 / 3 (p = 0.008) |

boyan's names identical to exp17.9's: 200 / 200
total 1957 s
