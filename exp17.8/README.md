# exp17.8 — D-masks words and the vocabulary together

**Question** (the author's, 2026-11-04): two translators each helped magura on a newcomer's query — the D-masks
words appended to the query (exp16.5) and the vocabulary as a fifth source (exp17.6). Do they add up? Plan and
expectations: `PLAN.md`.

**Method** (`combine.py`, 74 min on the CPU, 600 live triangulations): exp16.5's cut, indexes, 100 future tasks and
three kinds of query; exp17.6's vocabulary (anchors) and name translator. A plain magura · B + D-masks words
(exp16.5) · C + vocab as the fifth source (exp17.6) · **D1** words in magura's query + vocab names chosen from the
query as is · **D2** the same, vocab names chosen from the query with the words.

## Results (`results.md`, `tasks.jsonl`)

Gold files in the fused top 10 · tasks with ≥ 1 · mean recall@10:

| queries | A plain | B words | C vocab | **D1 both** | D2 both (names from the query + words) |
|---|---|---|---|---|---|
| tasks as written | 141 · 90 · 0.372 | 146 · 89 · 0.394 | 142 · 90 · 0.391 | **145 · 90 · 0.410** | 145 · 89 · 0.411 |
| Claude's paraphrases | 119 · 83 · 0.318 | 136 · 85 · 0.358 | 130 · 83 · 0.338 | **144 · 87 · 0.390** | 141 · 87 · 0.373 |
| qwen's paraphrases | 94 · 63 · 0.252 | 100 · 65 · 0.267 | 105 · 66 · 0.287 | **109 · 68 · 0.296** | 106 · 68 · 0.286 |

Per task, better / worse (sign test):

| queries | D1 vs A | D1 vs B (the vocab added to the words) | D1 vs C (the words added to the vocab) |
|---|---|---|---|
| tasks as written | 11 / 7 (p = 0.48) | 7 / 5 | 7 / 4 |
| Claude's paraphrases | **21 / 5 (p = 0.002)** | 6 / 3 | 15 / 6 (p = 0.08) |
| qwen's paraphrases | **13 / 2 (p = 0.007)** | 7 / 1 (p = 0.07) | 4 / 0 |

## What it shows

1. **The two translators add up**: on the newcomer's paraphrases 119 → 144 gold files (B alone 136, C alone 130), 21
   tasks better, 5 worse, p = 0.002 — the strongest result of exp16–17; recall 0.318 → 0.390. **A newcomer's query
   with both translators finds more than the developers' own task text with plain magura** (144 vs 141).
2. On qwen's paraphrases 94 → 109 (13 / 2, p = 0.007) — the small model's poor queries are helped too.
3. On the developers' tasks a small, unproven gain (141 → 145, recall 0.372 → 0.410; 11 / 7) — no harm.
4. **D1 ≥ D2**: choose the vocabulary names from the query as is; the appended words confuse the name translator a little
   (Claude's 144 → 141).
5. The parts of the gain: the words add to the vocabulary on the paraphrases (D1 vs C 15 / 6), the vocabulary adds to the
   words less (D1 vs B 6 / 3 and 7 / 1) — the two act differently (query words for svitovyd's matching vs a separate list
   of named files), so most of their gains do not overlap.

## For the product (discussion of 2026-11-04)

Both belong together: the vocabulary (names from the files and Jira) and the D-masks model are built at index time from
the same data (mokosh's tasks, the code, svitovyd's map) and answer one question — "how does this project call what the
query asks about". As an **independent** source of magura (not mixed into each tool: triangulation's strength is the
independence of its sources, and svitovyd reads only its map), with the D-masks words given to magura's query.
Whether it is a new tool of the pantheon (its own index, API and a "map of concepts" UI) — the author's decision.
