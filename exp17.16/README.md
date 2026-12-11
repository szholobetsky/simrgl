# exp17.16 — boyan's words in magura's search: D-masks alone vs the vote with RM3

**Question.** exp20 §7.9 found that the vote of boyan's D-masks words and RM3's words (the words of the nearest
past tasks) brings back more of a query's lost project terms than either alone, on three projects. That is a
measure of words. Does it give more gold files in magura's search, where boyan's words are used?

**Method** (`run.py`, 17 min on the CPU, 1 200 triangulations):
- the stand of exp17.8 / 17.9: exp16.5's cut of sqlfluff (`2dd9c7c7ef`, the same commit; 1 test commit in
  it, as before), the 100 future tasks × three kinds of query;
- rebuilt on 2026-12-06 (exp17.9's `%TEMP%` copy was gone, kept as `%TEMP%\exp16_plan_broken_20261206`):
  `git clone --shared` of `C:\Projects\DAnotation\Ummon\STA-2\sqlfluff`, its `units.db` copied and
  `mokosh clean`ed, exp16.5's `last100.py` for the tests / cut / past db, the indexes by today's tools;
  boyan as built (`C:\Projects\boyan`, bm25 neighbours, 346 names);
- variants on the same indexes:
  - **A** plain magura (simargl + gamayun + svitovyd);
  - **M10** boyan today: its names' files the fifth list + its 10 D-masks words in the query;
  - **V10 / V20** the same, the words = `boyan expand --words-mode vote` (D-masks + RM3 voted), 10 / 20 words.

## Results (`results.md`, `tasks.jsonl`)

Gold files in the fused top 10 · tasks with ≥ 1:

| queries | A | M10 | V10 | V20 |
|---|---|---|---|---|
| tasks as written | 144 · 89 | 153 · 90 | **154** · 88 | 152 · 87 |
| Claude's paraphrases | 120 · 82 | **131** · 81 | 127 · 79 | 129 · 81 |
| qwen's paraphrases | 94 · 63 | **109** · 68 | 106 · 65 | 105 · 67 |

Per task against M10 (better / worse): V10 5 / 3, 6 / 11, 5 / 9; V20 4 / 4, 6 / 5, 4 / 8 — none significant.

## What it shows

1. **The stand reproduces exp17.9**: A 144 / 120 / 94 (then 141 / 119 / 94), M10 153 / 131 / 109 (exp17.9
   bm25: 155 / 133 / 107).
2. **The vote does not help the search.** It is never better than the D-masks words alone by more than one
   file, and it is 2–4 files worse on both kinds of paraphrase, at 10 and at 20 words.
3. **Why:** RM3's words are the project's frequent words, not the task's: `support`, `add`, `dialect`,
   `table`, `statement`, `sqlfluff`, `fix`, `test` lead the words V20 adds. 96 % of them are words of the
   code too, so they count as project terms in exp20's measure, but every source of magura already finds the
   common places through them. exp20 §7.5 saw the same: restoring terms is not finding files.
4. The restoration measure (exp20) and the search (here) disagree. A translator for magura is chosen on the
   search.

## Part 2: RM3 weighed by rarity (`run_idf.py` → `results_idf.md`, `tasks_idf.jsonl`; 12 min)

A word's RM3 score × log(N / df) over the past tasks (4 075 in tasks.db). M10 rerun: the same top 10 in 300 of
300 queries (the stand is deterministic). V10i / V20i: the vote of 10 / 20 D-masks words and 10 / 20 RM3-idf
words, 10 / 20 words kept.

| queries | A | M10 | V10 | V20 | V10i | V20i |
|---|---|---|---|---|---|---|
| tasks as written | 144 | 153 | 154 | 152 | 155 | **157** |
| Claude's paraphrases | 120 | 131 | 127 | 129 | 128 | **137** |
| qwen's paraphrases | 94 | **109** | 106 | 105 | 110 | 108 |
| all | 358 | 393 | 387 | 386 | 393 | **402** |

- Rarity removes the frequent words (`fix`, `test`, `sqlfluff` gone from the top; `add` 94 → 13); the words
  RM3 adds now name the task (`alter`, `view`, `partition`, `oracle`, `interval`, `st10`).
- V20i vs M10: 5 / 1, 10 / 6, 5 / 6 tasks better / worse — **not significant** (p ≥ 0.2); qwen's no gain.
- V10i = M10 (393): at the same number of words the vote gives nothing. Of V20i's 20 words ~2 are in both
  lists, ~9 D-masks only, ~9 RM3 only, and all 10 of M10 are among them: V20i ≈ M10 + ~10 rare RM3 words.

## For the product (the author's decision, 2026-12-06)

- boyan: `--words-mode vote` = D-masks + RM3 weighed by rarity (`Index.rm3(idf=True)`), `--n-words` /
  `top_words` (the web UI's Search tab: a mode select and the number of words, 10 / 20 / 50); the default
  mode stays `masks`, 10 words. The product's vote / 20 gives exp17.16's V20i words exactly (45 of 45 queries).
- magura asks boyan for the vote, 20 words (`BOYAN_WORDS_MODE`, `BOYAN_WORDS` in `magura/triangulate.py`, the
  Remote source too); an index without tasks.db gives its 10 D-masks words.
- The gain is not significant on one project; a second project (SonarQube / Flink of exp20) would settle it.
