# exp16.4 — the translator trained on the code; the file enriched with its tasks

**Question** (the author's): exp16.3 trained word2vec on the task history and AL06 never came —
the history pairs "alias length" with the rule once. The rule's words live in its code. (1) Train
word2vec on the clean code: from `length` and `name`, does it reach `alias` / `AL06`? (2) As
simargl does: a file + the texts of every task that touched it — a richer file. Too much text for
word2vec?

**Project.** sqlfluff, the exp16.1 clone; tasks from the copy of `units.db` cleaned by `mokosh clean`
(exp16.3). Measured on the same 14 plain-language tasks (exp16.2).

## Setup (`code2w.py`)

- **C** — word2vec (CBOW, 100 dims, window 10, 10 epochs) on every tracked text file of the repository
  (6 071: sources, docs, 5 300 test fixtures), chunks of 100 words in their own order: identifiers split
  into parts and kept whole, docstring / comment / literal words as they stand, Python keywords out.
  No knowledge of the layout.
- **D** — C + bags of a task's words with the 30 most characteristic code words (tf-idf over files) of
  a file it changed, 2 random orders each. Renames followed through git (2 836; `L066.py` → `AL06.py`),
  tasks over 40 files left out (96), ≤ 20 tasks per file, the most specific first (fewest files).
  26 374 bags. Not too much text: the whole run trains in 37 s (C) and 85 s (D) on the CPU.
- Translation as exp16.3: masked / whole-query guesses, only words of today's code, top 10; a word of the
  gold rule among them (its code, pre-2.0 code, config keys, group, name); the query + the 10 words given
  to svitovyd and gamayun.
- The file documents as a search, no translation: **bm25 C** (code words), **bm25 D** (+ the task texts),
  **emb D** (granite-embedding:30m over the file in the task language: path + titles and first lines of
  its tasks; 4 969 files, 19 min on the CPU).

## Results (`results.txt`, 2026-11-03; 25 min, of it 19 the embedding)

| variant | a gold word in the 10 | svitovyd top 5 | gamayun top 5 |
|---|---|---|---|
| query alone | — | 1/14 | 0/14 |
| C masks | 2/14 | 1/14 | 0/14 |
| C whole | 3/14 | 1/14 | 0/14 |
| D masks | **5/14** | 1/14 | 2/14 |
| D whole | 4/14 | 1/14 | 2/14 |

| direct search over the file documents | the rule file in the top 5 |
|---|---|
| bm25 C | 2/14 |
| bm25 D | 2/14 |
| emb D | 2/14 |

Found words: LT15 (`maximum_empty_lines…`), ST05, RF05, and AL06 at the edge — "change identifier
length" → `max_alias_length` / `min_alias_length` #10 in C whole and D; "table column name length" →
`max_alias_length` #10 (D masks), and **`alias` #4–#5 in C** (the code alone made `name` + `length`
→ `alias`, the translation asked for; `alias` is not counted as a gold word — the group is
`aliasing`). "short names given to tables" → `aliases` (C), `alias_single_char_identifiers` (D) —
near, not the rule.

## What it shows

1. **The code knows the words the history does not.** For AL06 the code-trained model brings `alias`,
   `max_alias_length`, `min_alias_length` into the ten, where exp16.3 (history) brought `table_name`,
   `varchar`, test names. Not at the top: `length` is everywhere in the code (`max_line_length`,
   `output_line_length`, `slice_length`), and LT05's words outrank AL06's.
2. **Code + tasks (D) is the best translator measured without bias**: 5/14 against 3–4 (history, exp16.3)
   and 2–3 (code alone). The code gives the names, the tasks the people's words for them.
3. **A translation that is near is not yet a file.** Ten words, of them one or two right, given to svitovyd
   or gamayun, change nothing (svitovyd 1/14 in every variant; gamayun 0 → 2): the wrong words outvote the
   right one. Taking the expansion as a query needs its words weighed (the guess's probability), or one
   word, not ten.
4. **The file documents searched directly are weak here** (2/14 each): 6 071 files, 5 300 of them test
   fixtures that repeat a rule's words (`AL06.yml` holds `max_alias_length` too); bm25 C puts AL06.py at #6
   and #9. emb D finds the files whose tasks say the same (CV13 #1, LT12 #3) — a rule with one task stays
   unfound, as in exp16.3.
5. Against exp16.2 on the same 14: simargl's two granite indexes 6/14 (10 slots); the biased translator
   (rule docstrings → rule) 10/14. Nothing here reaches them; the gap is the knowledge of where the
   answer lives — which the code-trained model approaches (it finds the rule's own words) but does not
   turn into a rank.

## Next

- Use the translation by weight: the query + the guesses weighted by probability (or the single best
  `id`-like guess) into BM25 / svitovyd, and the guesses as a **filter** — files that define a guessed
  name (svitovyd: `max_alias_length` → the files defining it) rather than more query words.
- Separate test fixtures from sources in the candidates (by a path rule learned, not written: files
  never imported / no definitions), or report both ranks.
- Definition-level documents instead of files (a docstring and its class, not a 10 000-line dialect).
