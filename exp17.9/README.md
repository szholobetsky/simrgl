# exp17.9 — boyan as built: does the product keep exp17.8's gain?

**Question.** exp17.8 measured the D-masks words in magura's query together with the vocabulary as a fifth
source, using the experiments' own scripts. The package `C:\Projects\boyan` rebuilds both parts itself. Does it
keep the gain? How much is lost when the neighbour tasks come from boyan's own word index (bm25) instead of
simargl's? Plan and expectations: `PLAN.md`.

**Method** (`boyan_e2e.py`, 82 min on the CPU, 600 live triangulations):
- exp16.5's cut and the 100 future tasks × three kinds of query;
- `boyan index <worktree> --db past.db --simargl <worktree>/.simargl/default`;
- per query, `Index.search(query)` gives the names, their files and the D-masks words; then magura runs on the
  query + the words, with boyan's files as the fifth source (exp17.8's D1);
- two ways to find the neighbours: simargl's index (as measured before), and bm25 (boyan's own FTS5).

## Results (`results.md`, `tasks.jsonl`)

Gold files in the fused top 10 · tasks with ≥ 1 · mean recall@10:

| queries | A plain magura | D1 exp17.8 | **boyan, simargl neighbours** | **boyan, bm25 neighbours** |
|---|---|---|---|---|
| tasks as written | 141 · 90 · 0.372 | 145 · 90 · 0.410 | 150 · 91 · 0.422 | **155** · 90 · 0.430 |
| Claude's paraphrases | 119 · 83 · 0.318 | **144** · 87 · 0.390 | 135 · 82 · 0.341 | 133 · 83 · 0.347 |
| qwen's paraphrases | 94 · 63 · 0.252 | **109** · 68 · 0.296 | 104 · 66 · 0.279 | 107 · 66 · 0.293 |

Per task, better / worse (sign test):

| queries | boyan simargl vs A | boyan bm25 vs A | boyan simargl vs D1 exp17.8 | bm25 vs simargl |
|---|---|---|---|---|
| tasks as written | 12 / 5 (p = 0.14) | 18 / 8 (p = 0.08) | 3 / 0 | 10 / 8 |
| Claude's paraphrases | 16 / 6 (p = 0.05) | **17 / 6 (p = 0.035)** | 3 / 10 (p = 0.09) | 4 / 6 |
| qwen's paraphrases | 11 / 3 (p = 0.06) | 14 / 5 (p = 0.06) | 0 / 4 | 8 / 6 |

How far the package is from the experiments' parts:

| queries | D-masks words shared with exp16.5's (of 10) | the 3 names identical to exp17.6's |
|---|---|---|
| tasks as written | 5.6 | 67 / 100 |
| Claude's paraphrases | 4.6 | 67 / 100 |
| qwen's paraphrases | 5.0 | 53 / 100 |

## What it shows

1. **The package keeps a gain on every kind of query:**
   - on the developers' own text it is larger than exp17.8's: 141 → 150 / 155 (bm25: 18 tasks better,
     8 worse);
   - on the newcomer's paraphrases: 119 → 133–135 (bm25: 17 / 6, p = 0.035);
   - on qwen's paraphrases: 94 → 104–107.
2. **On the paraphrases it is below exp17.8** (newcomer 144 → 135; 10 tasks worse against 3 better). The two
   parts differ from the measured ones:
   - **the D-masks model:** it is trained on every non-binary file, not on exp16.5's extension list
     (≤ 300 KB), so only about half of the guessed words are the same;
   - **the neighbours' votes:** the past tasks' files are now read as today's paths (renames followed), so 1
     to 1.5 queries in 3 get other names.

   The gain therefore depends on details of the model's corpus. It is not a fixed property of the method.
3. **bm25 neighbours are as good as simargl's.** They are not significantly different on any query kind
   (10 / 8, 4 / 6, 8 / 6), and bm25 is better on the developers' text (155 vs 150). That makes them the right
   default:
   - no embedding model and no Ollama;
   - boyan does not ask simargl, so the two sources of magura stay independent.

## For the product

- Keep bm25 as the default neighbours. `--simargl` gives nothing measurable.
- The newcomer gain is about 2 / 3 of exp17.8's (+14–16 instead of +25 gold files).
- Next, an ablation inside the package: train the D-masks model on exp16.5's corpus (`--masks-corpus
  text-ext`) with every other part kept. If the newcomer gain comes back to ~144, the corpus is the cause. Then
  choose by measurement, not by size: a list of extensions is project-specific, and "every file" lets YAML / SQL
  fixtures dominate the model.
