# exp17.6 — results: query -> a name of the vocabulary -> files; the vocabulary as magura's fifth source

Vocabulary: exp17.5 anchors, 352 names. Translator: the 30 nearest past tasks (simargl, task mode) vote for names by similarity x Dice. 100 future tasks, three kinds of query.

## 1. Translation: the chosen name against the oracle (the best name of the vocabulary for the task's files)

| queries | mean Dice top-1 | best of top-3 | oracle (ceiling) | oracle's name chosen top-1 / in top-3 |
|---|---|---|---|---|
| tasks as written | 0.218 | 0.269 | 0.427 | 45 / 59 |
| Claude's paraphrases | 0.176 | 0.221 | 0.427 | 38 / 50 |
| qwen's paraphrases | 0.149 | 0.191 | 0.427 | 31 / 44 |

## 2–3. Files: gold files in the top 10 (sum) · tasks with ≥ 1 · mean recall@10

| queries | plain magura (exp16.5) | the top name's files | the top-3 names' files | **magura + vocab (5th source)** | 5th source vs plain: better / worse (p) |
|---|---|---|---|---|---|
| tasks as written | 141 · 90 · 0.372 | 79 · 64 · 0.208 | 97 · 69 · 0.260 | **142 · 90 · 0.391** | 6 / 5 (p = 1.000) |
| Claude's paraphrases | 119 · 83 · 0.318 | 68 · 54 · 0.164 | 87 · 61 · 0.224 | **130 · 83 · 0.338** | 8 / 1 (p = 0.039) |
| qwen's paraphrases | 94 · 63 · 0.252 | 54 · 48 · 0.146 | 78 · 56 · 0.214 | **105 · 66 · 0.287** | 10 / 3 (p = 0.092) |

total 1715 s
