# exp17.6 — PLAN: end to end — a query → a name of the project's vocabulary → files; the vocabulary as magura's fifth source

## Why

exp17.5 built the project's smallest vocabulary from the files and Jira only (names = a word + the files it
points to) and showed that it can *describe* a future task far better than any tree (Dice 0.50–0.61 against
0.11–0.27). That was an oracle measure: the task's real files were known and the best name was looked up. The
open question is whether a name can be *chosen from the query* — and whether that helps find the files, alone
or inside magura. The user's language is still not used to build anything: the translator learns only from the
past tasks (their text and their files).

## Setup

- the cut, indexes and test tasks of exp16.5 (code before the 100 latest tasks; simargl / gamayun / svitovyd on
  the past only);
- the vocabulary: exp17.5 anchors (352 names — words both the code and the tracker use);
- the translator: the query → simargl task search (the 30 nearest past tasks) → every name scored by
  Σ similarity × Dice(name's files, the neighbour's files); top-1 / top-3 names; a name's files ranked by how
  many neighbour tasks changed them;
- queries: the three kinds of exp16.5 — the tasks as written, Claude's newcomer paraphrases, qwen's paraphrases.

## Measures

1. **translation** — Dice of the chosen name (top-1, best of top-3) with the task's real files; the oracle
   (the best name for those files) as the ceiling; how often the oracle's name is chosen;
2. **files from the name alone** — gold files in the top 10 of the chosen names' files vs plain magura;
3. **the fifth source** — magura triangulate live with a fourth list "vocab" (the chosen names' files) in its RRF:
   gold files in the fused top 10, recall@10, tasks better / worse than plain magura, sign test.

## Expectations

- translation well below the oracle (the query has to be understood); best on the developers' tasks, worst on
  qwen's;
- the name's files alone below magura (one name holds part of a task), but close on short / single-module tasks;
- as a fifth source a small gain — largest on the newcomer's paraphrases, where magura lost most (exp16.5:
  141 → 119) — or none, if the vocab list only repeats simargl (both read the same past tasks).

## Threats

- the translator and simargl share the neighbours (the same index): the fifth source may be correlated with the
  first; the gain then shows how much the vocabulary's grouping adds beyond the neighbours' files;
- 100 tasks — read the sign test, not the sums;
- the vocabulary reaches 31 % of the files: tasks outside it cannot be helped by a name.
