# exp16.5 — SUMMARY

> Status (2026-11-04): **all three parts done**, plus a baseline rubric measure. Method and
> expectations: PLAN.md.

## Conclusions

| queries (100 latest sqlfluff tasks) | fused raw | fused translated | better / worse | sign test |
|---|---|---|---|---|
| 1 — as written by the developers | 141 (0.372) | 146 (0.394) | 9 / 5 | p = 0.42 |
| 2 — Claude's newcomer paraphrases | 119 (0.318) | **136 (0.358)** | **19 / 7** | **p = 0.03** |
| 3 — qwen2.5-coder:3b paraphrases | 94 (0.252) | 100 (0.267) | 7 / 1 | p = 0.07 |

(gold files in magura's fused top 10, summed; mean recall@10 in brackets)

1. **A newcomer's words cost recall** (H2 confirmed): 141 → 119 (Claude) → 94 (qwen). simargl loses
   most in absolute terms (161 → 143 → 107), svitovyd 70 → 54 → 44. gamayun is the exception: better on
   short questions (73 → 109 → 84) — its term ranking suffers from long descriptions with SQL and logs.
2. **The D-masks translator helps where the words are missing** (H3 confirmed): no proven gain on the
   developers' tasks, a real one on a newcomer's paraphrases (+17 files, 19 / 7, p = 0.03), a small one
   on qwen's (+6; 7 / 1). It recovers most of the loss on Claude's paraphrases (136 of the 141 the
   originals had). svitovyd gains in every part (12 / 4, 14 / 5, **15 / 3 with p = 0.008**).
3. **Per-source routing (H4) holds only for the developers' tasks**: there the appended words hurt
   simargl (2 / 7); on short paraphrases simargl gains too (13 / 10; qwen 6 / 1). Translating always is
   as good as any switch tried (part 2).
4. **H1 needs the right measure**: code-shaped tokens 4.7 % (originals) → 1.1 % (Claude) → 1.6 % (qwen);
   the "names of today's code" share measures nothing (map name parts are ordinary English words).
5. **H5 refuted in its form**: qwen's paraphrases are not between — they are the worst queries of all
   (94). Not because they keep project words (1.6 %), but because a 3B model loses the content: 9 of 100
   are the instruction's own example sentence verbatim ("The checker cannot read my query. The automatic
   fix breaks the file." — 0 gold files found for them), others retell the PR or misread it. A local model
   that writes the query for a user is not a free step; its paraphrase can be worse than the user's own.
6. **A folder is a poor rubric** (baseline for `concepts/RUBRICATOR.md`, `results_rubric.txt`): the
   folder holding most of a task's changed files is magura's first folder in only 20 / 100 (depth 3–4,
   originals), in the first three in 38–46; the translation does not change it. The main "rubric" is most
   often a fixture folder (`test/fixtures/dialects/snowflake` 11, `…/databricks` 8, `…/mysql` 5 …): a
   dialect task changes `src/sqlfluff/dialects/dialect_<x>.py` and many fixtures — 80 of 100 tasks change
   both `src/` and `test/`. The real rubric ("Snowflake") is a vertical slice across folders — what the
   rubricator is to build.

For the product (`concepts/CONTEXT_BEDDING.md`, discussion of 2026-11-04): the translator earns its place
for a newcomer's question, not for a developer's task; as a preprocessing step of magura it does no harm
on the developers' tasks (+5, within chance) and helps the newcomer, so it can stay on always; the model
is built at index time next to simargl's index. The next step is the rubric layer, not more translated words.

## Part 3 — qwen2.5-coder:3b-instruct paraphrases (`paraphrased_qwen2.5_coder_3b_instruct.jsonl`, `results_qwen.txt`, `tasks_qwen.jsonl`)

`paraphrase_llm.py`: the same input and rules as Claude's, one task per call, the instructions as an
identical prefix, num_predict ≤ 1000 (the longest answer 193 tokens), temperature 0.2. 21 min on the
CPU for 100 (median 10 s; the first call 275 s — loading the model). 46 words per query on average
(Claude 20), code-shaped tokens 1.6 %; 9 answers are the instruction's example sentence verbatim.

| source | query | gold files in top 10 | tasks with ≥ 1 | recall@10 | at the cut | translated better / worse |
|---|---|---|---|---|---|---|
| **fused** | raw | 94 | 63 | 0.252 | 0.407 | |
| **fused** | translated | 100 | 65 | 0.267 | 0.431 | 7 / 1 (p = 0.07) |
| simargl | raw | 107 | 59 | 0.301 | 0.441 | |
| simargl | translated | 115 | 60 | 0.312 | 0.465 | 6 / 1 |
| gamayun | raw | 84 | 58 | 0.219 | 0.375 | |
| gamayun | translated | 89 | 62 | 0.230 | 0.386 | 6 / 1 |
| svitovyd | raw | 44 | 39 | 0.120 | 0.219 | |
| svitovyd | translated | 57 | 47 | 0.159 | 0.260 | **15 / 3 (p = 0.008)** |

## Rubric baseline — the folder (`results_rubric.txt`)

Rubric = a file's folder cut to D path levels (24 / 42 / 75 distinct among the gold files at depth 2 / 3 / 4);
the task's main rubric = the folder holding most of its changed files; predicted = the folders of
magura's fused top 10 in order of first appearance.

| queries | depth | raw top-1 | raw top-3 | translated top-1 | translated top-3 |
|---|---|---|---|---|---|
| originals | 3 | 20 | 41 | 16 | 46 |
| originals | 4 | 20 | 38 | 17 | 43 |
| Claude paraphrases | 3 | 14 | 54 | 13 | 55 |
| Claude paraphrases | 4 | 12 | 48 | 13 | 47 |
| qwen paraphrases | 3 | 13 | 48 | 16 | 50 |
| qwen paraphrases | 4 | 13 | 40 | 14 | 39 |

## Part 2 — Claude's paraphrases in a newcomer's words (`results_paraphrased.txt`, `tasks_paraphrased.jsonl`)

The queries: 1–2 sentences per task (PLAN.md, part 2) — 20 words on average against 72 in the title +
first 450 characters of the original; code-shaped tokens (snake_case, CamelCase, rule codes, dotted
names) 1.1 % against 4.7 % — the 21 left are product names (MySQL, DuckDB, ClickHouse, GitLab) and one
SQL word a user types (`SEMANTIC_VIEW`). (The script's own "names of today's code" share — 0.73 vs 0.76
— measures nothing: the map's name parts are ordinary English words, file, query, table.)

| source | query | gold files in top 10 | tasks with ≥ 1 | recall@10 | at the cut | translated better / worse (sign test) |
|---|---|---|---|---|---|---|
| **fused** | raw | 119 | 83 | 0.318 | 0.503 | |
| **fused** | translated | **136** | **85** | **0.358** | **0.546** | **19 / 7 (p = 0.03)** |
| simargl | raw | 143 | 73 | 0.353 | 0.529 | |
| simargl | translated | 147 | 76 | 0.372 | 0.548 | 13 / 10 (p = 0.68) |
| gamayun | raw | 109 | 79 | 0.292 | 0.477 | |
| gamayun | translated | 113 | 79 | 0.313 | 0.489 | 12 / 10 |
| svitovyd | raw | 54 | 50 | 0.149 | 0.277 | |
| svitovyd | translated | 64 | 56 | 0.166 | 0.300 | 14 / 5 (p = 0.06) |

Against part 1 (the originals): fused raw 141 → **119** on paraphrases, simargl 161 → 143 (recall 0.435
→ 0.353), svitovyd 70 → 54 — a newcomer's words cost a sixth of the found files. **gamayun rose**:
73 → 109 (0.175 → 0.292) — its naive Bayes over terms does better on a short, clean question than on a
long description with SQL, logs and templates (the paraphrases are 4 times shorter; length and wording
are confounded here).

The translation **recovers most of the loss**: fused 119 → 136 (the originals gave 141), 19 tasks better,
7 worse — the first gain in exp16 beyond chance. Unlike part 1, simargl does not lose (13 / 10): a short
question plus ten project words is closer to past tasks than the question alone. Offline from the
saved per-source top 10s, translating for svitovyd only is not better here (126 vs 131 for all
translated) — the per-source routing of part 1 does not hold for a newcomer's query.

A switch "translate only a query with no code-shaped token" (offline): originals 142 (vs 141 raw, 146
always), paraphrases 136 (= always) — no better than always translating.

## Part 1 — the tasks as written

**Question** (the author's): take real tasks, translate each with exp16.4's best translator
(D-masks: word2vec on the code + bags of a task's words with the code words of the files it
changed; each query word guessed by the others), and compare magura's triangulation on the task as
written vs the task + its 10 guessed words — which gives more of the files the task really changed?

**Split in time, no leak** (the author's suggestion: the latest tasks and a clone from before them).
- test: the 100 tasks of sqlfluff with the latest first commit (2026-09-09 … 2026-10-08)
- cut: the clone's last commit before the first of them (`2dd9c7c7ef`, a git worktree)
- past: the database without any commit from the cut on → 4 246 tasks, 51 636 commit rows
- built on the past only: the svitovyd map of the worktree (134 s), gamayun (11 s), simargl task index
  (granite-embedding:30m, 840 s on the CPU), the D model (5 935 files, 26 352 bags, 68 s). Nothing in the
  person's registries (temporary home / `GAMAYUN_HOME`).
- one test commit is in the cut: `--before` took the cut at #8461's own commit (same second) — one task
  of 100, it gained 0 → 1 with the translation; it does not change the picture.

Queries: raw = TITLE + DESCRIPTION_CLEAN (`mokosh clean`); translated = raw + the 10 D-masks guesses for
its first 40 words. magura triangulate (simargl + gamayun + svitovyd, RRF k = 60), fused top 10, and each
source's own top 10. Gold = every file the task changed (97 tasks have one that existed at the cut).

## Results (`results.txt`, `tasks.jsonl`, 2026-11-04)

| source | query | gold files in top 10 | tasks with ≥ 1 | recall@10 | recall@10, gold existing at the cut | translated better / worse / same |
|---|---|---|---|---|---|---|
| **fused** | raw | 141 | 90/100 | 0.372 | 0.565 | |
| **fused** | translated | **146** | 89/100 | **0.394** | **0.586** | 9 / 5 / 86 |
| simargl | raw | **161** | 87/100 | **0.435** | **0.629** | |
| simargl | translated | 155 | 86/100 | 0.428 | 0.613 | 2 / 7 / 91 |
| gamayun | raw | 73 | 38/100 | 0.175 | 0.227 | |
| gamayun | translated | 71 | 38/100 | 0.181 | 0.228 | 4 / 6 / 90 |
| svitovyd | raw | 70 | 56/100 | 0.182 | 0.313 | |
| svitovyd | translated | **82** | **61/100** | **0.205** | **0.337** | **12 / 4** / 84 |

(The "at the cut" column is recounted from `tasks.jsonl` with `git ls-files` of the worktree; the script's
own counted only text files.)

Fused again offline from the saved per-source top 10s (approximate): all raw 140 / 0.372; all translated
141 / 0.381; **only svitovyd translated, simargl and gamayun raw: 146 / 0.392** — the gain without the loss.

## What it shows

1. **A small gain, not a proven one.** The fused top 10 holds 5 more gold files (141 → 146; recall
   0.372 → 0.394); 9 tasks better, 5 worse — on 100 tasks within chance (sign test p ≈ 0.4).
2. **The translation helps the source that matches words and hurts the one that embeds meaning.**
   svitovyd (task words → identifiers of the map): 12 better / 4 worse, 56 → 61 tasks with a hit. simargl
   (granite over the past tasks): 2 better / 7 worse — ten appended words shift the task's embedding away
   from what the task says. gamayun: no change.
3. So the translation, if used, is a per-source preprocessing: for the lexical sources (svitovyd; BM25),
   not for the embedding — offline that keeps simargl's raw strength and adds svitovyd's gain.
4. **Real tasks need translating less than the plain-language ones.** The 100 are written by the project's
   developers, in the project's words already (simargl alone: 0.63 recall at the cut). The 14 tasks of
   exp16.2 (a newcomer's words, no rule name) are where a translator matters — there exp16.4 found the
   rule's words but not the file. The two measures answer different questions: who the user is.
5. Simargl over the past tasks remains the strongest single source (0.629) — above the fusion (0.565): the
   other two sources pull files in that are not the task's (as exp13 found: fusion not better than the
   best single when one source dominates).

## Next

- The translator as a fifth source of triangulation (its guesses → the files defining them through the map),
  so RRF weighs it and its single finds show apart — vs per-source preprocessing of svitovyd.
- The same split on the 14-style plain-language queries (a newcomer's question about a recent task),
  where the translation should matter most.
- Fused vs simargl alone: weigh the sources (exp10/exp13) before adding a fifth.
