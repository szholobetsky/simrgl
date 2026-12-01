# exp17.9 — PLAN: boyan as built — does the product keep exp17.8's gain?

## Why

exp17.8 measured the combination (D-masks words in magura's query + the vocabulary as a fifth source) with the
experiments' own scripts. The product, `C:\Projects\boyan` (2026-11-04), rebuilds both itself:

- the vocabulary — the same recipe; on exp16.5's cut 352 names, 347 identical to exp17.5's;
- the D-masks model — the same recipe but trained on **every** non-binary tracked file (exp16.5's on a list of
  extensions ≤ 300 KB: no extension list in a product meant for Java, Go, …). The guessed words differ;
- the neighbours that vote for the names — simargl's index (as measured) or boyan's own FTS5 bm25 (no
  embedding model; new, never measured).

Does the package reproduce D1, and how much do the bm25 neighbours lose?

## Setup

exp16.5's cut, indexes and the 100 future tasks × three kinds of query (the developers' text, Claude's newcomer
paraphrases, qwen2.5-coder:3b's paraphrases). `boyan index <worktree> --db past.db --simargl <worktree>/.simargl/default`.
Per query: `Index.search(query)` → names (from the query as is), their files, the D-masks words; magura triangulate
on query + words with boyan's files as the fifth source (simargl + gamayun + svitovyd + boyan).

| variant | neighbours |
|---|---|
| boyan simargl | simargl's index of past tasks (granite-embedding:30m), K = 30 |
| boyan bm25 | boyan's FTS5 word index of past tasks, K = 30 |

Both use the same words (the model's). Against A (plain magura, exp16.5) and exp17.8's D1.

## Measures

Gold files in the fused top 10, tasks with ≥ 1, mean recall@10; per task better / worse, sign test.

## Expectations

- boyan simargl ≈ exp17.8's D1 (± a few files: other words);
- boyan bm25 a little below on paraphrases (a newcomer's words meet few task words), close on the developers' text.
