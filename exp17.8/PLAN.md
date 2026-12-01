# exp17.8 — PLAN: D-masks words and the vocabulary together

## Why

Two translators helped magura on a newcomer's paraphrases, each on its own: the D-masks words appended to the
query (exp16.5: 119 → 136 gold files) and the vocabulary as a fifth source (exp17.6: 119 → 130). They act
differently — more query words (mostly for svitovyd's word matching) vs a separate list of named files — so they
may add up. Does the combination beat each alone, and does it still not hurt the developers' tasks?

## Setup

exp16.5's cut, indexes, 100 future tasks and three kinds of query; exp17.6's vocabulary (anchors) and translator.

| variant | magura's query | fifth source (vocab) |
|---|---|---|
| A | as is | — (exp16.5) |
| B | + the 10 D-masks words | — (exp16.5) |
| C | as is | names from the query as is (exp17.6) |
| D1 | + the D-masks words | names from the query **as is** |
| D2 | + the D-masks words | names from the query **with the words** |

D1 vs D2: do the appended words help or confuse the name translator itself.

## Measures

Gold files in the fused top 10, tasks with ≥ 1, mean recall@10; per task better / worse with a sign test:
D vs A (the total gain), D1 vs B (what the vocabulary adds to the words), D1 vs C (what the words add to the
vocabulary).

## Expectations

- on the newcomer's and qwen's paraphrases D1 above both B and C (the gains partly add up), but less than their
  sum (both lift the same files sometimes);
- on the developers' tasks no gain and no harm (both alone were neutral there);
- D2 ≤ D1 on the developers' tasks (long queries plus words shift simargl's neighbours), ≈ D1 on paraphrases.

## Threats

As exp17.6: 100 tasks — read the sign test; the vocabulary translator and simargl share an index.
