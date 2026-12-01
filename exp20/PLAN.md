# exp20 — PLAN: boyan on its own (for the conference paper, `article_v4.md`)

## Why

Every earlier check of boyan (exp17.6–17.14) measured it inside magura's fusion, with simargl,
gamayun and svitovyd: tools that are not published. For the paper, boyan has to show its value on its
own. It sits in front of a retrieval system that is already published (the semantic fingerprints of
our ITB-2025 / ITIA-2026 papers = exp2 / exp3), and it competes with the textbook alternatives
(query expansion by pseudo-relevance feedback), not with our own tools.

The question: **how much does a query lose when it is written without the project's words, and how
much of that loss does boyan's translation recover, compared with generic expansion?**

## Setup

- **Projects**: SonarQube (`C:\Projects\Data\sonar.db` + clone `Data\sonarqube`) first; Apache Flink
  (`flink.db` + `Data\flink`) second, the same datasets as the published papers. sqlfluff (exp16.5's
  cut) optional, as the project boyan was developed on.
- **Test tasks**: 200 per project.
  - **Main split = time cut**: the 200 latest tasks, everything built on the past only. That means a git
    worktree at the last commit before the first test task, the task db without commits from the cut
    on, and boyan, the map and the fingerprints all built from that. boyan reads the **code**, so a
    `modn` split (test tasks spread over the years, today's code) would let it see the result of the
    task in today's code (exp13: code indexes flattered).
  - **Secondary = `modn`** (exp3's 200 test tasks), boyan built from the db without those tasks, code
    at its last commit in the db. Only for comparison with the published numbers. The leak is named.
- **Gold**: the files (and modules, exp3's definition) the test task changed. Files the task created
  are counted apart: they cannot be retrieved (exp17.15: 22 % of sqlfluff's gold files).

## Three query sets (+ controls)

| id | query | how |
|---|---|---|
| **O** | the original: TITLE + DESCRIPTION (exp3's best source, locked finding 3) | from the db |
| **G** | the generalized query: every project-specific term replaced by a general one | a local model, **two prompts**: one for the title, one for the description (its first ~600 characters) |
| **B** | the translated query: G + boyan's project words | `boyan expand` / `search` on G: D-masks words + the names' own words, appended (exp17.8 D1) |
| B+L | B, and boyan's own file list fused with the retriever's list (RRF k = 60) | "integration" in the paper, part 3 of the scheme |
| *controls* | | |
| G+RM3 | G + the same number of words from pseudo-relevance feedback (RM3 over past tasks, BM25) | the classic expansion [2]: are the gains just "more words"? |
| G+rnd | G + the same number of random boyan vocabulary names | are the gains just "project-shaped words"? |
| G+orc | G + the terms the generalization removed (O's project terms missing in G) | the ceiling of any translator |
| O+B | O + boyan's words | does the translation hurt a query that is already good? (exp16.5: +5, within chance) |

The generalization prompt (one model for all tasks, temperature 0.2). Rules as in exp16.5, without
naming sqlfluff's or sonar's words. **The example of the form is abstract** (Working Conventions:
`component_1`, `SETTING_1`). exp16.5's qwen 3B copied a concrete example into 9 of 100 queries. Checks
after each answer: not empty; not the prompt's own text; no CamelCase, `_`, `ABC-123` codes or file
names. A failed answer is asked again, at most twice, and still-failed answers are counted and kept.
Model: `qwen3.6:35b-a3b` on panteon.local (CPU, 32 GB; `think: false`). The GPU machine of exp2 /
exp3 is not available. exp16.5 found that 3B paraphrases lose the content. Measured on one sonar task:
the model loads in ~46 s, then ~12 s a call (~170 prompt tokens, ~100 generated at ~8.7 tok/s), and
the translation was good ("Quality Gate Widget for SonarCloud" became "the status display tool for the
cloud service").

**Manipulation check (the generalization did its job):** the share of a query's tokens that are
project terms (code-shaped tokens, boyan vocabulary names, identifiers of the svitovyd map), in O → G
→ B. **Meaning check:** 30 random G read by the author against O (keeps the meaning: yes / partly /
no). G that lost the meaning are reported, not removed.

## Retrievers (all published or textbook, none of the pantheon's)

1. **Fingerprint** = exp3's method, rebuilt as one standalone script (numpy, no Qdrant). A file's or
   module's fingerprint is the mean embedding of the past tasks that changed it (avg, w1000,
   title+desc). The models are `bge-large` (exp2's best on sonar, MAP 0.37) and
   `granite-embedding:30m` (exp12), both through this machine's Ollama on CPU. A query is ranked by
   cosine. Ollama's bge-large is a GGUF copy, not sentence-transformers, so the validation below also
   checks that. **It is validated first**: on O with the `modn` split it must give exp3's published MAP. If
   it does not, use exp3's own pipeline.
2. **BM25 over past tasks** (BugLocator-style, [11]): a file's score is the sum of the scores of the
   past tasks that changed it. Lexical matching is where a vocabulary gap should hurt most and a
   translation should help most.
3. **boyan alone** (`boyan search`: the names' files): boyan as a retriever by itself, to show what it
   gives without any other system.

## Measures

- **Retrieval** (exp3's `utils.calculate_metrics_for_query`): MAP, MRR, P@1/5/10, R@1/5/10, at file
  and module level, per query set × retriever.
- **Loss and recovery**: loss = M(O) − M(G); recovery = (M(B) − M(G)) / (M(O) − M(G)), and the same
  for RM3 / rnd / orc. The headline number of the paper: *boyan recovers X % of the loss, RM3 Y %, the
  ceiling Z %*.
- **Significance**: per query AP paired, Wilcoxon signed-rank + bootstrap 95 % CI of the mean
  difference; better / worse / same counts with a sign test (as exp16.5).
- **Back-translation agreement** (the author's idea). boyan returns words, not a sentence, so the
  measure is on term sets, not BLEU. Tokens are split by identifier (camelCase, `_`), lower-cased and
  stemmed (one stem: alias / aliasing, as `boyan detail`).
  - **term recall** = |boyan words ∩ R| / |R|, R = the project terms of O missing in G (what the
    generalization removed);
  - **term precision** = the share of boyan's words found in O;
  - **gold-word precision** = the share of boyan's words that are words of the gold files (paths +
    defined names). This is the fairer reference: the original task may not use the code's word
    either (AL06), and a word the code uses is right even if the reporter did not write it;
  - the same three for RM3's words, as the baseline.
- **Per-query regression**: does term recall predict the AP gain (Spearman)? It ties the two halves of
  the paper together: the translation helps *because* it brings back the project's words.

## Hypotheses

- **H1**: G loses: M(G) < M(O) on every retriever, BM25 most, the fingerprint (embedding) least
  (exp16.5: simargl 161 → 143, svitovyd 70 → 54).
- **H2**: B recovers a significant part of the loss (exp16.5 / 17.8 on sqlfluff: most of it), more
  on BM25 than on the fingerprint.
- **H3**: B > G+RM3 and B > G+rnd. The gain is the project's grounding, not more words. *If refuted*,
  boyan's translator is not better than textbook expansion, and the paper says so.
- **H4**: O+B ≈ O (no harm on a good query).
- **H5**: boyan's term recall and gold-word precision are above RM3's, and they correlate with the AP
  gain.

## Steps

1. `cut.py` per project: the test list (latest 200), the cut commit, the worktree, the past-only db
   (temporary homes, nothing in the person's registries).
2. `boyan index <worktree> --db <past db>` (+ `svitovyd index` of the worktree). For sonar it is the
   **first build outside sqlfluff**. That is itself a result: does the vocabulary form on Java +
   Jira? `boyan names --tree` is looked at before anything else.
3. `generalize.py`: the two prompts, resumable jsonl, the checks above.
4. `translate.py`: B, the controls (RM3, rnd, orc), and boyan's file lists.
5. `fingerprint.py` (validated on exp3's numbers) and `bm25.py`.
6. `evaluate.py`: every table above, `results.md`, then `README.md` / `SUMMARY.md` and `ukr.md`.

Time (measured 2026-11-28, no GPU):
- generalization on panteon: 400 calls × ~12 s ≈ 1.5 h per project, under 3 h for sonar + flink;
- embeddings of the past tasks on this CPU: granite ~1 min for sonar's 9 799 tasks and ~2 min for
  flink's 17 074; bge-large ~13 min and ~23 min. Each set is embedded once and reused for every
  query set;
- boyan + svitovyd on a worktree: CPU, minutes (not yet measured on a repo of sonar's size; gensim
  D-masks is the longest step).

## Threats to validity

- The generalizer is a model: it may keep project terms (the manipulation check counts them) or lose
  the meaning (the meaning check). That makes G an approximation of a newcomer, not a newcomer. The
  hand-written newcomer paraphrases of exp16.5 (sqlfluff, 100) are a second, independent G.
- Time cut vs `modn`: the time cut is honest for boyan, but exp3 found that recent tasks inflate
  module MAP. The comparison is within one split (O vs G vs B), so the inflation is the same for all
  three.
- The appended words lengthen the query, which can hurt an embedding (exp16.5: simargl on the
  developers' text). That is reported as it is, and B+L is the variant that does not touch the query.
- boyan was designed on sqlfluff. Sonar / Flink are its first other projects: a weak result there may
  be a tuning issue, not a principle (report both).
