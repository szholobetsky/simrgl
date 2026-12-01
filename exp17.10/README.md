# exp17.10 — should boyan's words go only to svitovyd and gamayun?

**Question.** exp16.5 measured each source alone with boyan's words added to the query:
- svitovyd gained on every kind of query (developers 70 → 82);
- simargl lost on the developers' own text (161 → 155) but gained on the paraphrases;
- gamayun barely moved.

exp17.8 / exp17.9 gave the words to every source. Would the fusion be better if svitovyd and gamayun got the
words and simargl the query as typed? The decision rule was set before the run: route the words only if B is
better on the developers' text and not worse on the newcomer's.

**Method** (`words_to.py`, 463 s, 100 live triangulations): the first 50 of exp16.5's 100 future tasks ×
two kinds of query (the developers' text, Claude's newcomer paraphrases). Everything else is exp17.9's bm25
variant: the same boyan index, and boyan's words and names were identical to exp17.9's in 100 / 100 queries.
- **B**: words to svitovyd + gamayun; simargl answers through a runner given the raw query (magura not changed).
- **W**: words to every source (exp17.9 bm25, read from its tasks.jsonl).
- **A**: plain magura (exp16.5).

## Results (`results.md`, `tasks.jsonl`)

Gold files in the fused top 10 · tasks with ≥ 1 · mean recall@10:

| queries | A | W words to all | B words to svitovyd + gamayun |
|---|---|---|---|
| tasks as written | 76 · 43 · 0.357 | **82** · 43 · 0.407 | 78 · 43 · 0.390 |
| Claude's paraphrases | 60 · 41 · 0.296 | **68** · 40 · 0.317 | 67 · 41 · 0.328 |

Per task, better / worse:

| queries | B vs W | B vs A | W vs A |
|---|---|---|---|
| tasks as written | 0 / 3 | 6 / 5 | 9 / 5 |
| Claude's paraphrases | 3 / 3 | 6 / 3 | 8 / 3 |

## What it shows

1. **No: B is not better than W anywhere.** On the developers' text, where it was expected to help, it is
   worse (82 → 78; 0 tasks better, 3 worse). On the paraphrases it is equal (3 / 3).
2. **A source alone does not predict the fusion.** Alone, simargl lost files with the words (exp16.5). In the
   fusion its word-shifted list agrees more with svitovyd's and boyan's, which also got the words, and the
   agreement lifts the right files. Taking the words from simargl removes that agreement.
3. 50 tasks per kind catch only large differences; this one is small (p = 0.25), but it points against B.

## For the product

Keep magura as it is: boyan's words go to every source (`words=True`). No `--words-to` option.
