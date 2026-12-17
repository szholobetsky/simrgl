# exp20 — boyan on its own: does project-grounded translation recover what a newcomer's words lose?

> **Status (2026-11-28, running):** SonarQube is in progress and Flink is queued.
> The generalizer runs on panteon, one process at a time, sonar then flink.
> **Results: `results.md`** (2026-12-17). Its §6 lists where the wording below is too strong or differs from the raw files; the raw files are right.
> This README is written so that another session can write the paper's *Evaluation* section from it
> without re-deriving anything. The paper draft is `article_v4.md` (section "Planned evaluation" is
> to be replaced). The plan with the hypotheses is in `PLAN.md`. This file is what was actually done.

## 1. Why this experiment exists

Every earlier measurement of boyan (exp16.5, exp17.6–17.14) ran inside **magura's** fusion with
simargl, gamayun and svitovyd. Those tools are not published, so a conference paper cannot rest on
them. exp20 measures boyan **alone**, in front of retrievers that are either published by us
(semantic fingerprints, ITB-2025 / ITIA-2026 = exp2 / exp3) or textbook (BM25, RM3). The question:

> A query written without the project's words loses retrieval quality. How much of that loss does
> boyan's translation into the project's vocabulary recover, compared with generic query expansion
> and with an oracle?

## 2. Design in one table

| element | choice | why |
|---|---|---|
| projects | **SonarQube** (`C:\Projects\Data\sonar.db`, clone `Data\sonarqube`), then **Apache Flink** (`flink.db`, `Data\flink`) | the datasets of the published papers; boyan was built on sqlfluff, so these are its first other projects |
| test set | the **200 tasks with the latest first commit** (`select_tests.py`) | |
| split | **time cut**: everything is built only from what existed before the first test task | boyan reads the *code*; with exp3's `modn` split it would see the test task's result in today's code (exp13: code indexes are flattered) |
| query sets | O, G, B (+ controls, §3) | the author's design: original → generalized by a local model → translated back by boyan |
| retrievers | fingerprints (bge-large, granite-embedding:30m), BM25 over past tasks, boyan alone | none of the unpublished tools |
| measures | MAP, MRR, P@K, R@K (exp3's definitions), recovery, paired tests, back-translation term agreement | §5 |

### Cut details (`cut.py`, numbers in `<p>/cut.json`)

| | SonarQube | Flink |
|---|---|---|
| first test task's first commit (= cut) | 2024-07-30 20:02:34 UTC | 2024-08-27 01:27:33 UTC |
| cut commit (first parent of HEAD, committer date < cut − 1 s) | `98894e1b6e6f` (2024-07-29) | `ae4eb7dc3ae3` (2024-08-26) |
| past tasks (past.db) | 9 579 (9 500 with non-dot files) | 16 868 |
| test commits that are ancestors of the cut commit | 0 of 400 checked | 0 of 306 |
| gold files existing at the cut | 4 302 of 5 288 (81 %); 6 tasks with none | (see `flink/cut.json` / run log) |
| last task in the test set | 2024-10-25 | 2024-10-31 |

- The repository at the cut is a `git clone --shared --no-checkout` of the original clone, checked
  out at the cut commit, in `C:\Projects\Data\exp20\<p>\repo`. The original clones are only read.
  Flink needed `core.longpaths=true` (Windows), set in this clone only.
- `past.db` is a copy of the task db with every commit row dated ≥ cut deleted, every commit row of a
  test task deleted, and tasks left without a commit deleted.
- Sonar's public mirror pushes in daily batches (committer times ≈ 20:02 UTC). Several test tasks
  therefore share a first-commit second. That is why the cut commit is taken strictly before the cut.
  An inclusive `--before` picked the first test commit itself in the first try, and that try was
  discarded.

## 3. The query sets (`queries.py` → `<p>/queries.jsonl`)

| id | text | role |
|---|---|---|
| **O** | title + description (cleaned of Jira markup, `common.clean`; the first 800 characters, `DESC_CHARS`) | the developers' own words. Locked finding 3: title + description is the best source |
| **G** | the same, rewritten by `qwen3.6:35b-a3b` without the project's terms (`generalize.py`) | a stand-in for a newcomer |
| **B** | G + boyan's words for G | **the treatment** |
| **B+L** | RRF (k = 60) of the retriever's list for B and boyan's own file list for G | the paper's "integration": boyan's files as an extra list |
| **G+L** | RRF of the retriever's list for G (query untouched) and boyan's file list for G | the list alone, no change to the query |
| **OB** | O + boyan's words for O | does the translation hurt a good query? |
| RM3 | G + the same number of words from pseudo-relevance feedback | the textbook expansion: is it just "more words"? |
| RND | G + the same number of random names of boyan's vocabulary (seeded by task) | is it just "project-shaped words"? |
| ORC | G + the project terms of O that G lost | the ceiling: a perfect translator gives back exactly these |

O and G see **the same 800 characters** of the description, so a difference between them is
vocabulary, not length.

### The generalizer (`generalize.py`)

- Model `qwen3.6:35b-a3b` (MoE, 3B active) on panteon.local (CPU, 32 GB), `think: false`,
  temperature 0.2, num_ctx 4096. The GPU machine of exp2/exp3 was not available.
- **Two prompts per task**: the title alone, then the description (the original title given "only
  for context; do not repeat it"). The full text of the rules is `RULES` in `generalize.py`: replace
  every product-specific term (the product's name, editions, components, screens, widgets, settings,
  classes, methods, files, APIs, error codes, jargon) with a general everyday word; write nothing
  code-like; widely known languages and technologies may stay; keep the meaning and the length; add
  no facts. **No example** in the prompt. exp16.5's 3B model copied a concrete example into 9 of 100
  answers, and the project rule is that examples are abstract or absent.
- Checks per answer (`problems`): empty, a copy of the input, a copy of the instructions, or
  code-shaped tokens (CamelCase inside a word, `_`, an issue key, a dotted name, a path, a
  file extension). On a failure the model is asked again, at most twice, and told which tokens
  remain. The last answer is kept, and `check_*.left` records what is left.
- Measured speed: ~12 s for a short call, 20–40 s for a task (title + description). That is
  ~1.5–2 h per 200 tasks.
- Example (SONAR, the first trial): "Handle private projects in Quality Gate Widget for SonarCloud"
  became "Support private accounts in the status display tool for the cloud service".

### boyan's words (B)

`boyan.search.Index(d).search(G)` with the defaults, as the product runs:

- `words` = the 10 D-masks guesses (each query word masked in turn, CBOW guesses it from the others,
  only words of the cut's code kept);
- `names` = the top 3 names of boyan's vocabulary. The 30 nearest past tasks (boyan's own FTS5 BM25,
  no embedding model) vote similarity × Dice;
- B appends words + names, deduplicated (exp17.8 "D1");
- `files_boyan_G` = the files of those names, ranked by the neighbours' votes (≤ 50). This is
  "boyan alone" and the L list.

### The controls

- **RM3** (`bm25.Past.rm3_terms`): the top 10 past tasks by BM25 for G. Each word gets
  Σ P(w | task) × (the task's score / Σ scores), the RM1 relevance model. The query's own words are
  left out, and the top k are kept, k = |boyan's words| for that task. The words are appended
  unweighted, the same treatment boyan's get. This is the classic RM3 expansion set with the
  interpolation replaced by appending, so the comparison is word set vs word set.
- **ORC** (`queries.lost_terms`): O's words, identifier-split, lower-cased and stemmed (`common.words`),
  that are not in G, not stop words, ≥ 3 letters, and known to the cut's code (boyan's
  `code_words.txt`, i.e. the svitovyd map's defined names, their parts and file stems).

## 4. Retrievers

1. **Semantic fingerprints** (`fingerprint.py`, the method of exp2/exp3, standalone):
   - a past task's text is title + cleaned description (≤ 2 000 characters), embedded by this
     machine's Ollama (`bge-large:latest`, exp2's best on sonar; `granite-embedding:30m`, exp12's
     best on CPU) and normalized;
   - a target's fingerprint is the mean of the embeddings of the past tasks that changed it (`avg`,
     locked finding 1);
   - **files**: all past tasks (exp3's best window for files), only files in the cut's tree;
   - **modules**: exp3's definition, the first path segment (`utils.extract_module_path`), window =
     the last 1 000 past tasks (exp3's w1000). On sonar that gives 21 modules, and most code lies in
     `server/`, so the module level is easy and close to its ceiling;
   - the query is embedded the same way and ranked by cosine, top 100.
   - *Caveat for the paper*: Ollama's bge-large is a GGUF copy, and exp3 used sentence-transformers.
     Absolute numbers may differ a little from the published ones. The comparison inside exp20 is
     unaffected (one model for all sets). A `modn` replication of the published MAP was planned as a
     check, but was not run within the time available (unless §7 says otherwise).
2. **BM25 over past tasks** (`bm25.py`, BugLocator-style): k1 1.2, b 0.75, over identifier-split,
   stemmed words, with boyan's stop list (English function words + programming keywords, nothing
   project-specific). A file's score is Σ over the top 50 past tasks of score / |files of the task|
   (BugLocator's similar-report score). Modules are scored the same way. Only files in the cut's tree.
3. **boyan alone**: `files_boyan_G` / `files_boyan_O` (≤ 50 files). Modules come in the order of their
   first file.

## 5. Measures (`evaluate.py` → `<p>/results.md`, `per_query.jsonl`, `rankings.jsonl`)

- **Gold.** Files: the task's changed files **that existed at the cut**, because a created file
  cannot be retrieved (exp17.15). Modules: the first segment of every gold file, created ones too.
- **Per query** (exp3's `calculate_metrics_for_query`, re-implemented): AP over the top 100,
  **AP@10** = exp3's MAP (only the top 10 retrieved, divided by |gold|), RR, P@1/3/5/10,
  R@1/3/5/10/50/100. Means over the tasks give MAP / MRR / P@K / R@K.
- **Loss and recovery.** loss = MAP(O) − MAP(G); recovery of a set X = (MAP(X) − MAP(G)) / loss.
- **Significance**, paired per task: Wilcoxon signed-rank; bootstrap 95 % CI of the mean
  difference (5 000 resamples); better / worse counts with a sign (binomial) test.
- **Back-translation agreement.** boyan returns words, not a sentence, so BLEU-style comparison does
  not apply. Term sets are identifier-split, lower-cased and stemmed (one stem: alias / aliasing):
  - *recall of R*: R = the terms G lost (ORC's words); the share of R that the added words give back
    (tasks with R ≠ ∅);
  - *precision vs O*: the share of the added words found in O;
  - *gold-word precision*: the share of the added words that are words of the gold files (path words
    + the names they define in the svitovyd map). This is the fairer reference, because the
    reporter may not have used the code's word either (AL06);
  - the same for RM3's and RND's words, as baselines.
- **Does agreement predict the gain?** Spearman between boyan's recall of R and AP(B) − AP(G) per task.
- **Manipulation check**: code-shaped tokens per word in O vs G; words per query; answers retried or
  left with code-shaped tokens.

## 6. Files and how to rerun

| file | step | output |
|---|---|---|
| `common.py` | paths, test set reader, Jira cleaning, tokenization (`words`, `code_shaped`) | |
| `select_tests.py <p>` | 1a | `<p>/tests.jsonl`, `<p>/cut.json` |
| `cut.py <p>` | 1b | `Data\exp20\<p>\repo`, `past.db`; `<p>/gold.json`; cut commit in `cut.json` (~5 min) |
| `svitovyd index <repo> --name <p>` | map | `<repo>/.svitovyd/<p>/map.txt` (~5 min sonar) |
| `mokosh clean past.db` | cleaned texts for boyan | `DESCRIPTION_CLEAN` |
| `build_boyan.py <p>` | 3 | `Data\exp20\<p>\boyan\` (no registry; sonar 656 s) |
| `generalize.py sonar flink` | 2 | `<p>/generalized.jsonl`, resumable. **One process only** (panteon is a CPU machine) |
| `prep_emb.py <p>` | embeddings cache | `Data\exp20\<p>\emb_<model>.npy` |
| `queries.py <p>` | 4 | `<p>/queries.jsonl` |
| `evaluate.py <p>` | 5 | `<p>/results.md`, `per_query.jsonl`, `rankings.jsonl` |
| `logs/` | the runs' logs | |

Big artifacts live outside the repo, in `C:\Projects\Data\exp20\<p>\`. Only jsonl / md files are in
`exp20/`.

### boyan's index on sonar (the first build outside sqlfluff)

`meta.json`: 10 863 text files, 9 579 past tasks (9 500 with files), texts cleaned, **400 names**
(the cap), 48 groups (`test, web, ws, js, components, db, ce, task, apps, project, scanner, issue,
rule, plugin, user, settings …`), files reachable through a name 5 103 / 10 863, mean best Dice
over past tasks 0.184, D-masks trained, GAP rules 70 394. Names are project words such as
`gates, facet, queue, usergroups, marketplace, projectactivity, l10n, saml, sidebar, treemap`.
Two queries in G-style words:

- "the page that lists problems found in code shows wrong date filter": names `lock, sidebar, picker`;
  files `CreationDateFacet.tsx, PeriodFilter.tsx, Sidebar.tsx`;
- "support private accounts in the status display tool for the cloud service": names
  `encoded, saml, l10n`; words `providers, organization, login, bitbucket …`. This one misses: the
  status display is a "quality gate badge".

The vocabulary forms on Java + Jira without changes to boyan. Its cap of 400 names is reached, which
suggests a bigger project wants more names. That is noted, not tuned.

## 7. Results

### 7.0 How the design changed on the day (2026-11-28) — read first

1. **qwen3.6:35b-a3b, "general words" (§3, the RULES prompt)** — panteon, both projects:
   `<p>/generalized_qwen36.jsonl`, sonar results `sonar/results_qwen36.md`. The author's verdict:
   lint → "static code analysis" is not a generalization but a road elsewhere; those measures are
   not interesting.
2. **granite4.2:3b, "retell in simple words"** (`--style plain`, no rules, no checks; the author:
   almost natural, *not* "wrong synonyms") — panteon: `generalized_granite3b.jsonl`,
   `results_granite3b.md` (both projects). **No gap at all**: a model that reads the terms keeps them.
3. **Wrong synonyms on purpose** (`--style synonym`, the author: "переклад із поганими синонімами",
   models that fit wholly in 6 GB VRAM, host 192.168.0.229): `ministral-3:3b` (2.7 GB in VRAM) and
   `llama3.1:8b-instruct-q4_K_S` (5.05 GB) → `generalized_syn_ministral3b.jsonl`,
   `generalized_syn_llama8b.jsonl`. Prompt (`generalize.SYN_RULE`): "Rewrite this {issue title |
   issue description} the way a person who confuses the terms would write it: replace every
   technical term and every name of a part of the software with a wrong synonym, a different word
   with a related but not the same meaning. Do not keep any of the original terms. Keep everything
   else." No checks, no retries.
4. **Two bases with no model** (proposed by Claude, accepted): **OT** = O with the project's terms
   removed (every token that looks like code or holds a stem the code knows and < 2 % of past tasks
   use; stop words kept) — a deterministic, reproducible gap whose exact repair is known (ORC);
   **TI** = the title alone (a natural short query).
5. **The weight of the added words** (the author: "виправ ситуацію з вагою слів"). In
   `results_<tag>.md` the translator's words were appended to the text, i.e. weighed like the
   user's own words; OB < O showed that this alone costs AP. `evaluate2.py`: an added word weighs
   **W** of one query word — BM25: base terms 1, added terms not in the base W; fingerprints:
   q = normalize(n · e(base) + W · k · e(added)), n / k = the base's / the added terms (the same
   share as in BM25). The grid W ∈ {0.1, 0.2, 0.3, 0.5, 1} is reported whole; **no W was chosen on
   the test tasks** — a paper must either report the curve or fix W beforehand (e.g. 0.3) and say so.
   The same W applies to B, RM3, RND and ORC.
6. **D-masks made fast** for the new runs: `fastmasks.py` computes boyan's `masks.expand` as one
   matrix product (the same CBOW-mean softmax gensim computes); identical words on 8 of 8 checked
   queries, 0.04 s instead of ~5 s. boyan itself is not changed (the function is swapped in-process).
   (Worth porting into boyan.)
7. **ORC fixed** in `queries2.py`: surface forms (lower-case identifier parts), not the crude stems
   (`rul`, `rat`) of `queries.py`.

New files: `queries2.py` → `<p>/queries2.jsonl` (one row per task × base: `text`, `add` = {B, RM3,
RND, ORC}, `files_boyan`), `evaluate2.py` → `<p>/results2.md`, `<p>/per_query2.jsonl`, the query
embedding caches `Data/exp20/<p>/qemb2_<model>.pkl`; logs `logs/queries2_*.log`, `logs/eval2_*.log`,
`logs/generalize_syn.log`. The bases now: O, OT, TI, G_qwen36, G_granite3b, G_syn_ministral3b,
G_syn_llama8b.

### 7.1 The gap each base makes (file AP over the top 100, no added words)

| base | sonar BM25 | sonar FP-bge | sonar FP-granite | flink BM25 | flink FP-bge | flink FP-granite | terms of O lost / query (sonar, flink) |
|---|---|---|---|---|---|---|---|
| O | 0.305 | 0.256 | 0.256 | 0.118 | 0.130 | 0.138 | 0, 0 |
| OT (terms removed) | 0.283 | 0.208 | 0.204 | 0.066 | 0.060 | 0.050 | 6.7, 6.5 |
| TI (title only) | 0.294 | 0.225 | 0.243 | 0.115 | 0.131 | 0.139 | 5.0, 4.4 |
| G qwen3.6 general | 0.291 | 0.236 | 0.241 | 0.086 | 0.079 | 0.095 | 3.2, 4.0 |
| G granite 3b plain | 0.312 | 0.236 | 0.241 | 0.116 | 0.141 | 0.143 | 2.4, 3.2 |
| G ministral 3b wrong synonyms | 0.213 | 0.170 | 0.151 | 0.041 | 0.047 | 0.033 | 5.4, 5.5 |
| G llama 8b wrong synonyms | 0.219 | 0.217 | 0.180 | 0.052 | 0.065 | 0.056 | 3.9, 3.6 |

The plain retelling makes no gap; the general one a small gap (flink only); OT a clear one; wrong
synonyms the largest (flink loses 55–75 % of AP).

### 7.2 Does boyan's translation recover it? (file level)

Share of the lost terms (ORC) that the added words contain (stems), tasks with a lost term:

| base | sonar B / RM3 / RND | flink B / RM3 / RND |
|---|---|---|
| OT | 0.107 / 0.110 / 0.015 | 0.102 / 0.108 / 0.008 |
| TI | 0.113 / 0.069 / 0.006 | 0.045 / 0.044 / 0.003 |
| G qwen3.6 | 0.131 / 0.105 / 0.008 | 0.089 / 0.076 / 0.008 |
| G granite 3b | 0.072 / 0.036 / 0.003 | 0.148 / 0.085 / 0.001 |
| G ministral syn | 0.025 / 0.035 / 0.006 | 0.033 / 0.022 / 0.004 |
| G llama syn | 0.082 / 0.082 / 0.010 | 0.076 / 0.060 / 0.001 |

boyan brings back ~3–15 % of the lost terms: 10–20× chance, about RM3's level (higher on the
model retellings, equal on OT), and almost nothing after wrong synonyms (a wrong word in the context
makes D-masks guess wrong too).

Retrieval, weighted words (`results2.md`, paired Wilcoxon over tasks):
- **BM25**: boyan's words never help significantly at any W, on any base, in either project
  (differences within ±0.01; at W = 1 they hurt, as before). RM3 neither.
- **Fingerprints, sonar**: B > base is significant at W ≤ 0.3 on most bases but tiny (+0.002 …
  +0.008); after ministral's wrong synonyms +0.018 … +0.025 (p < 0.01) — **but RM3 and random
  names give as much** (B − RM3, B − RND not significant, often negative). On sonar the gain of
  adding *any* project words to an embedded query is a shift toward the project's centroid, not
  translation.
- **Fingerprints, flink**: boyan's words help O (granite FP 0.138 → 0.155 at W = 0.3, p < 0.001;
  B > RND p 0.001–0.014), OT (bge 0.060 → 0.072, p 0.002) and the plain retelling (B > RND
  p ≤ 0.02) — **B ≈ RM3** (no significant difference), B > RND. Not after wrong synonyms.
- **ORC** (the exact lost terms) recovers OT fully on sonar BM25 (0.283 → 0.310 at W = 1) and most
  of it elsewhere; after wrong synonyms even ORC recovers little (sonar 0.213 → 0.229, flink
  0.041 → 0.052): wrong words mislead, adding the right ones does not cancel them.
- **+L at file level** (RRF with boyan's own files) hurts BM25 everywhere (−0.03 … −0.11), is
  neutral with fingerprints.

### 7.3 boyan's file list at module level (the robust result)

Module AP, FP alone → FP + L (RRF with boyan's files); every Wilcoxon p < 0.05 unless marked:

| base | sonar bge | sonar granite | flink bge | flink granite |
|---|---|---|---|---|
| O | 0.737 → 0.829 | 0.700 → 0.816 | 0.515 → 0.619 | 0.554 → 0.624 |
| OT | 0.788 → 0.836 | 0.791 → 0.846 | 0.435 → 0.511 | 0.434 → 0.516 |
| TI | 0.637 → 0.829 | 0.679 → 0.837 | 0.522 → 0.633 | 0.533 → 0.643 |
| G qwen3.6 | 0.763 → 0.808 (p 0.15) | 0.742 → 0.804 (p 0.05) | 0.478 → 0.562 | 0.509 → 0.567 |
| G granite 3b | 0.732 → 0.825 | 0.687 → 0.810 | 0.525 → 0.599 | 0.543 → 0.607 |
| G ministral syn | 0.719 → 0.778 (p 0.06) | 0.712 → 0.779 | 0.436 → 0.485 | 0.489 → 0.515 (p 0.09) |
| G llama syn | 0.748 → 0.731 (n.s.) | 0.709 → 0.704 (n.s.) | 0.470 → 0.512 | 0.510 → 0.523 (n.s.) |

+0.05 … +0.19 module AP with every base but the worst queries, in both projects; the largest gain
on the shortest query (title only, sonar +0.19). Caveat: BM25 over past tasks alone is higher at
module level (sonar O 0.910, flink 0.692), and +L hurts BM25 (−0.01 … −0.05); boyan alone: sonar
0.766, flink 0.531 (O). So boyan's names lift an embedding retriever's modules to near BM25, they do
not beat the history's own lexical search.

### 7.4 Honest summary for the paper

- A vocabulary gap is hard to make naturally: a model that reads the terms keeps them (plain
  retelling: no gap). It appears when terms are removed (OT), when only the title is given (embeddings),
  or when wrong synonyms are forced.
- boyan's translation (D-masks words + names) finds lost project terms at 10–20× chance and on par
  with or above RM3 — **without the query's own retrieval run** (RM3 needs BM25 over the past tasks;
  boyan needs only its index) — but as query words it does not move file-level retrieval beyond what
  RM3 or even random project names do; weighting (W ≤ 0.3) removes the harm of W = 1, not more.
- boyan's file list (its names → files) is a useful *independent* list at module level: +0.05 …
  +0.19 module AP for embedding retrievers in both projects.
- Wrong synonyms break every method, the exact-term oracle included.
- Earlier tables (`results_<tag>.md`) are W = 1 and the old ORC (stems); prefer `results2.md`.

### 7.5 Why exp16.5 / 17.8 gained and 7.1–7.4 did not: boyan translates into the code's language

The author asked why the gain of exp17.8 (newcomer 119 → 144) did not show. exp16.5's per-source
table answers it: the translated words helped **svitovyd** (task words → identifiers of the code:
44 → 57 gold files, 15 / 3, p = 0.008) and hardly **simargl** (past tasks: 143 → 147, 13 / 10, n.s.;
on the developers' text 161 → 155). D-masks words are chosen from `code_words` by construction —
they speak the code's language, not the tracker's — and 7.1–7.4 measured only retrievers over past
tasks (simargl's row). In magura boyan acts twice: its names' files are the fifth list of the RRF
and its words go into every source's query (`magura/triangulate.py`).

Added (no pantheon tool): **CODE** = BM25 over the files of the code at the cut (`code_index.py`:
path words + identifier-split stemmed words of the text, tracked non-binary files ≤ 300 KB, no dot
paths; sonar 10 863 files, flink 19 706), weighted like BM25 above; **FUSE** = RRF(history BM25,
CODE, FP-bge-large), the parts asked raw / with the same added words / + boyan's files (`results2.md`
§ FUSE, built for sonar by `fuse_from_per.py`); **routed** = boyan's words to CODE only
(`routed.py` → `results_routed.md`, exp16.5's best variant "only svitovyd translated").

**CODE, file AP, W = 0.3 (B − base: Wilcoxon p, better / worse):**

| base | sonar base → +B | p | vs RND p | vs RM3 | flink base → +B | p | vs RND p | vs RM3 |
|---|---|---|---|---|---|---|---|---|
| O | 0.147 → 0.154 | 0.001 (84/51) | 0.0006 | n.s. | 0.177 → 0.192 | 0.002 (82/55) | 3e-05 | **+0.015, p 0.044** |
| OT | 0.067 → 0.086 | 1e-07 (84/29) | 0.0003 | n.s. | 0.032 → 0.051 | 0.0002 (63/30) | 2e-07 | n.s. |
| TI | 0.107 → 0.118 | 0.001 | 0.08 | n.s. | 0.188 → 0.206 | 0.027 | 0.004 | n.s. |
| G granite 3b | 0.121 → 0.131 | 2e-07 | 6e-05 | n.s. | 0.142 → 0.158 | 0.033 | 0.002 | n.s. (p 0.07) |
| G qwen3.6 | 0.088 → 0.091 | 0.004 | 0.02 | RM3 better | 0.039 → 0.042 | n.s. | 0.013 | n.s. |
| G syn llama | 0.058 → 0.064 | 7e-05 | n.s. | RM3 better | 0.035 → 0.042 | n.s. | 0.021 | n.s. |
| G syn ministral | 0.049 → 0.055 | 1e-06 | 0.004 | n.s. | 0.013 → 0.014 | n.s. | n.s. | RM3 better |

**The exp16.5 pattern reproduces**: where the words meet the code, boyan's translation helps on
every base but the worst, in both projects, always above random project names, at RM3's level
(above it once: flink O). RM3 needs a BM25 run over the past tasks; boyan only its index.
+L on CODE (RRF with boyan's files) also gains (sonar OT 0.067 → 0.124).

**But it does not carry into the fusion.** FUSE / routed: no significant gain anywhere at file
level (sonar R0 0.303 — not above history BM25 alone, 0.305 —; flink R0 0.224, routed boyan words
+0.001 … +0.008, n.s.); boyan's files as a fourth list hurt the file level on flink (0.224 → 0.190)
and give module AP +0.01 … +0.025 n.s. on sonar. In exp17.8 the code source (svitovyd) was a strong
part of magura's fusion; here CODE is the weakest part on sonar and the gain is diluted.

### 7.6 boyan brings back the words of the code that must change (`restore.py` → `restore.md`)

No retrieval: the words themselves, for every degraded query of 7.1 (both projects, all saved
variants). R = the project terms of O the degraded query lost; "gold" = the **rare** words (< 2 % of
past tasks) of the files the task changed: path words + the names those files define (svitovyd map);
common path words (sonar, server, main) are left out, else any project word scores. Per query, from
the degraded text alone; Wilcoxon B vs RM3 over tasks.

| degraded query | lost terms back: B / RM3 / RND (sonar) | (flink) | words of the changed files newly added per query: B / RM3 / RND (sonar) | p B vs RM3 | (flink) | p |
|---|---|---|---|---|---|---|
| O − project terms | 0.107 / 0.110 / 0.015 | 0.102 / 0.108 / 0.008 | **0.69** / 0.30 / 0.26 | 2e-06 | **0.91** / 0.40 / 0.25 | 1e-09 |
| title only | **0.113** / 0.069 / 0.006 (p 0.002) | 0.045 / 0.044 / 0.003 | **0.95** / 0.36 / 0.29 | 7e-13 | **1.35** / 0.43 / 0.21 | 9e-17 |
| qwen3.6, general words | 0.131 / 0.105 / 0.008 | 0.089 / 0.076 / 0.008 | **0.67** / 0.34 / 0.24 | 2e-05 | **0.61** / 0.39 / 0.30 | 0.0005 |
| granite 3b, simple words | **0.072** / 0.036 / 0.003 (p 0.02) | **0.148** / 0.085 / 0.001 (p 0.001) | **0.88** / 0.33 / 0.24 | 3e-09 | **1.24** / 0.46 / 0.26 | 2e-13 |
| ministral 3b, wrong synonyms | 0.025 / 0.035 / 0.006 | 0.033 / 0.022 / 0.004 | 0.28 / 0.26 / 0.29 | 0.77 | 0.32 / 0.21 / 0.27 | 0.02 |
| llama 8b, wrong synonyms | 0.082 / 0.082 / 0.010 | 0.076 / 0.060 / 0.001 | 0.45 / 0.31 / 0.31 | 0.05 | 0.54 / 0.35 / 0.24 | 0.01 |

Share of boyan's added words that are rare words of the changed files: 0.05–0.12 vs RM3 0.02–0.04,
random names 0.02 (wrong synonyms: 0.03–0.05). **The finding**: from a degraded query alone, boyan
brings back the lost project terms at RM3's level (above it on the plain retelling and the title)
and names the code that must change **2–3× as often as RM3** (p ≤ 10⁻⁵ on every realistic degraded
query of both projects), without a retrieval run. RM3's words are the tracker's (project, issue,
display); boyan's are the code's (`rocksdbstatebackend`, `regexp`, `substring`, `scim`,
`qualitygate`). Wrong synonyms leave little to translate from (≈ chance on sonar). This is what
7.5 sees in retrieval: the words help the search that reads the code. Examples (3 per variant,
chosen at random, seed 1) in `restore.md`.

Other differences from exp16.5 / 17.8 worth stating in the paper: there the queries were Claude's
newcomer paraphrases and qwen2.5-coder:3b's (the gap was made by a reader who did not know the
code), the measure was gold files in the fused top 10 (+25 of 687 gold files, 100 tasks), and
sqlfluff's issues are written by its users (the tracker and the code differ in vocabulary), while
SonarQube's and Flink's Jira tasks are written by the developers themselves in the code's terms.

### 7.7 Restoring the project's TERMS: lost terms back / lost terms (2026-11-29)

The author's redirection after 7.1–7.6: the paper answers only **can we bring back the terms of O
that the degradation removed or replaced** — no retrieval. Per task i and degraded query:

- **term** of a project (`terms2.py`, fixed before scoring): a word (identifier-split, stemmed) that
  (1) the code knows (a part of an identifier the code defines — svitovyd map — or a path word),
  (2) ≥ 5 past tasks use, (3) encodes a place: a file or folder (any level) that ≥ 1/3 of those tasks
  changed and ≥ 5× as often as past tasks in general (the lift). v1 had no lift: sonar's hub
  `core.properties` (changed by every third UI task) made `button`, `help`, `title` terms; v1 kept as
  `terms2_v1.md`. sonar 407 terms (`scanner`, `facet`, `qualitygate`, `cpd`), flink 758 (`planner`,
  `rocksdb`, `kryo`, `barrier`, `netty`; also short parts: `py`, `st`, `rel`).
- **T_i** = the terms of O absent from the degraded query (terms; mean 1.5–2.2), **V_i** = how many
  of them are among the translator's words, **R_i = V_i / T_i** (0…1); tables give the mean R_i over
  the tasks with T_i ≥ 1 (48–116 per row). Word budget: K D-masks words + 3 names ≈ 13 / 23 / 53
  words at K = 10 / 20 / 50, and every other translator gets as many.

The translators:

| label | what | script |
|---|---|---|
| B | boyan as is (D-masks words + 3 names) | terms2 |
| RM3 | pseudo-relevance feedback (Lavrenko & Croft): the words of the 10 past tasks nearest by BM25, weighted by tf / task length × the task's share of the BM25 score (`bm25.py` `rm3_terms`; strictly RM1's word choice) | terms2 |
| RND | random boyan names (chance) | terms2 |
| E1 | granite-embedding:30m (local Ollama): the whole query vs each code word alone (exp17.12 GW) | terms3 |
| E2 | the author's bridge idea, literally: each FOREIGN word of the query (one the project never uses) vs each code word alone | terms3 |
| E3 | the query vs each code word's CONTEXT (the word + titles of ≤ 5 past tasks using it + ≤ 10 identifiers holding it) | terms3 |
| B+E1, B+E3 | half of boyan's D-masks words + its 3 names, the rest from E (concatenation) | terms3 |
| V3, V(·,·) | **vote fusion, as with files** (the author's rule, stated before it was computed): words in 3 lists first, then in 2, then each list's best in turns; budget in stems = the stems of boyan's list | terms4 |
| ORACLE | per task the best of B / RM3 / E3 (the ceiling of choosing one; not a method) | terms4 |

Candidates of E1–E3 = every word the code knows (sonar 14 109, flink 34 771), **not** the term list
the measure scores (agreed variant (a): a method must not choose from the answer set).

Results, mean R_i (paired Wilcoxon against RM3 in the files):

| | sonar K = 10 | flink K = 10 | what it says |
|---|---|---|---|
| B vs RM3 | B higher on 4 of 6 (title 0.178 vs 0.071, p 0.01; qwen 0.168 vs 0.098, p 0.05); equal on wrong synonyms | B higher on 2 (title, granite; n.s.), lower on 3 (O − terms 0.080 vs 0.105; qwen 0.083 vs 0.135; ministral 0.024 vs 0.064) | mixed: boyan wins on sonar, not on flink; at K = 50 RM3 catches up |
| E1, E2 (word vs word) | 0.01–0.11 | 0.00–0.04 | **the literal bridge fails**: "foreign" words are mostly not substitutes (rule keys `s6680`, `classes`, `funny`), a code word alone (`qualitygat`) means nothing to a general model |
| E3 (word in context) | ≈ RM3; wrong synonyms ministral 0.108 vs 0.065 (K = 50: 0.233 vs 0.159, p 0.04) | below RM3 (0.03–0.10); ministral 0.066 ≈ 0.064 | the context is what makes the embedding useful; the wrong-synonym gain of sonar does not repeat on flink |
| B+E3 (concatenation) | best on sonar (chosen there, after seeing it) | not above RM3 on 3 of 6 | **does not replicate**: with a fixed budget concatenation averages the two (half the places go to the weaker one) |
| precision by votes (all six degraded queries) | 1 vote 0.9 % (189 / 20 019) · 2 votes 5.1 % (45 / 876) · 3 votes 15.4 % (4 / 26) | 0.8 % (154 / 19 985) · 7.1 % (44 / 623) · 20.0 % (4 / 20) | **agreement predicts a term**: 5–9× for two votes, ~20× for three — but three votes are rare (20–26 words over 560–580 queries) |
| V3 vs RM3 | V3 higher on 6 of 6 at K = 10, 20 and 50 | higher on 3 of 6 at K = 10 (granite 0.212 vs 0.108, p 0.02; llama 0.131 vs 0.090, p 0.05), 5 of 6 at K = 20 and 50 (llama K = 50: 0.272 vs 0.196, p 0.006) | **the first result that holds on both projects**: V3 ≥ RM3 in 31 of 36 cells, its losses (flink K = 10 O − terms, qwen, ministral; ministral K = 50) not significant; not above boyan alone at short budgets on sonar (title 0.154 vs 0.178, n.s.) — the gain is stability across projects, not the peak |
| ORACLE | 0.18–0.28 | 0.13–0.25 | choosing the translator per query still has room |

Threats specific to 7.7: many comparisons (≈ 7 variants × 6 degraded queries × 3 K) — trust rows with
p ≤ 0.015 and a direction stable across K; T_i is small (≈ 2 terms), so R_i takes few values; the
term definition reads the whole past (it is the ruler, not shown to the translators); E3's context
uses past task titles, so E3 needs a history too (a code-only E3 for a project without history is
not measured); E3's embeddings: a handful of texts embedded twice gave a slightly different vector
(one sonar cell 0.113 vs 0.107).

Files (all in `exp20/`):

| file | what |
|---|---|
| `terms2.py` → `terms2.md` | the term definition, the sample of terms, R_i of B / RM3 / RND at K = 10, 20, 50, 12 random examples per project; `terms2_v1.md` = v1 (no lift) |
| `terms3.py` → `terms3.md` | E1, E2, E3, B+E1, B+E3 against B / RM3 / RND, with p against RM3 |
| `terms4.py` → `terms4.md` | the vote fusion V3 and the pairs, ORACLE, precision by votes |
| `hard.py` → `hard_cases.md` | **to read by eye**: per project and degraded query, how many tasks with ≥ 2 lost terms got none back from B, RM3, E3 and V3 (K = 10), and 5 of them at random — the original, the degraded text, the lost terms with the place each encodes, every translator's words |
| `<p>/queries2.jsonl` | the degraded queries themselves (`base`, `text`) and the saved B / RM3 / RND words (`add`; `add.ORC` = the lost words of the OLD broad definition of 7.6, not terms2's) |
| `<p>/generalized_*.jsonl` | the models' raw retellings (qwen3.6, granite, ministral and llama wrong synonyms) |
| `Data/exp20/<p>/emb_terms3_granite.pkl` | granite vectors of the code words, their contexts, the queries (cache) |

How often nothing comes back (`hard_cases.md`): of the tasks with ≥ 2 lost terms, none brought back
by any of B, RM3, E3, V3 at K = 10 — sonar 32 % (granite, 6 of 19) … 64 % (ministral, 41 of 64),
flink 49 % (title, 17 of 35) … 69 % (ministral, 46 of 67). Reading them shows a case the measure does
not count: the translators often land on the right place with other words of it (SONAR-22306 lost
`anchor`, `interactive`, `descendant`; boyan gave `aria`, `focus`, `keyboard` — the same
accessibility code).

### 7.8 The controlled substitution on three projects, and SQLFluff (2026-11-30)

`subst.py` (ministral-3:3b; a term → synonym / generic word / description, put in mechanically) →
`subst_eval.py` (R_i of B, DM, NM, RM3, RND, E2, E3, V3, V4, pairs, ORACLE; precision by votes) →
`subst_eval_ministral3b_<p>.md`. SQLFluff joined exp20 the same day: the db is a copy of the mokosh db
of `C:\Projects\DAnotation\Ummon\STA-2\sqlfluff` (read only) in `Data\sqlfluff.db`, `mokosh clean`
run on the copy and the clean texts put in place of the raw ones, tables renamed TASKS / COMMITS
(`common.py`); cut 2026-07-28 (commit ba911518e42f), 4 141 past tasks, 0 test commits in the cut, 73 %
of the gold files exist at the cut; 411 terms; 199 of 200 tasks have terms, 893 replaced words, mean
T_i ≈ 3.9 (SonarQube 2.1, Flink 1.9).

Mean R_i over the three replacements (the article's Table 1):

| project | words | RM3 | B (project expander) | E3 (CE) | V3 |
|---|---|---|---|---|---|
| SonarQube | 13 | 0.22 | 0.28 | 0.14 | **0.34** |
| SonarQube | 50 | 0.34 | 0.40 | 0.28 | **0.49** |
| Flink | 13 | 0.23 | 0.16 | 0.11 | **0.26** |
| Flink | 50 | 0.36 | 0.24 | 0.21 | **0.43** |
| SQLFluff | 13 | 0.17 | 0.17 | 0.10 | **0.22** |
| SQLFluff | 50 | 0.32 | 0.30 | 0.21 | **0.37** |

V3 vs RM3: SonarQube p ≤ 0.004 in all 6 cells, SQLFluff p ≤ 0.027 in all 6, Flink p ≤ 0.043 at K = 50
only. Precision by votes at K = 10 (1 / 2 / 3 votes): SonarQube 1.4 / 12.9 / 25.5 %, Flink 1.2 / 10.7 /
21.7 %, SQLFluff 1.8 / 15.0 / 45.5 %.

Incident: the SQLFluff substitutions started on panteon, were moved to host 229 (a power cut was
coming); `TaskStop` ended the shell but not its python child, so the panteon process (still one
process on panteon) kept writing beside 229's: 36 tasks twice. The python process was stopped, the
first row per task kept (`sqlfluff/subst_ministral3b_with_dups.jsonl` = the file before), the
evaluation rerun; the numbers moved by ≤ 0.01.

**Superseded for the paper by §7.9** (the table above mixes evidence: B = D-masks words + boyan's 3
names, and every list's budget S = the stems of boyan's list, so "13" is not a chosen length).

### 7.9 Clean lists: a fixed budget, names apart, four sources (2026-11-30 / 12-01; the article's Table 1)

Why (the author): (b) in the paper is the word model only, but B also held boyan's 3 names; the names
are feedback from similar past tasks (30 bm25 neighbours vote similarity × Dice for vocabulary names),
the same evidence as RM3, so in V3 the past tasks voted twice. Fix: every list gets exactly N words
(`--budget N`), B = the D-masks guesses only (`--no-names`), the names a list of their own (NMS =
`ix.translate(top=N)`, `--four`). Compared: V3 = vote of RM3 / B / E3; V4N = vote of RM3 / NMS / B / E3;
CAT3 = plain concatenation of the tops 4:3:3 (RM3 / B / E3), CAT4 = 3:3:2:2 (RM3 / B / E3 / NMS).

```
python subst_eval.py sonar flink sqlfluff --ks N --budget N --no-names --four
  -> subst_eval_ministral3b_K<N>_budget<N>_nonames_four.md     (N = 10, 15, 20, 50; flink also 13)
```

Mean R_i over the three replacements (synonym / generic word / description):

| project | N | RM3 | NMS | B (word model) | E3 | V3 | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|
| SonarQube | 10 | 0.197 | 0.093 | 0.249 | 0.131 | 0.309 | 0.306 | 0.306 | 0.302 |
| SonarQube | 15 | 0.230 | 0.102 | 0.275 | 0.157 | 0.364 | 0.374 | | |
| SonarQube | 20 | 0.245 | 0.108 | 0.302 | 0.178 | 0.389 | **0.407** | | |
| SonarQube | 50 | 0.343 | 0.143 | 0.376 | 0.280 | 0.485 | **0.509** | 0.471 | 0.486 |
| Flink | 10 | 0.217 | 0.019 | 0.152 | 0.095 | 0.213 | 0.199 | 0.212 | 0.192 |
| Flink | 13 | 0.246 | 0.023 | 0.163 | 0.110 | 0.251 | 0.226 | 0.260 | |
| Flink | 15 | 0.265 | 0.025 | 0.165 | 0.119 | 0.276 | 0.250 | | |
| Flink | 20 | 0.289 | 0.031 | 0.182 | 0.131 | 0.309 | **0.303** | | |
| Flink | 50 | 0.351 | 0.082 | 0.236 | 0.198 | 0.425 | **0.416** | 0.422 | 0.398 |
| SQLFluff | 10 | 0.145 | 0.036 | 0.144 | 0.085 | 0.188 | 0.187 | 0.179 | 0.176 |
| SQLFluff | 15 | 0.180 | 0.042 | 0.167 | 0.103 | 0.228 | 0.229 | | |
| SQLFluff | 20 | 0.199 | 0.052 | 0.192 | 0.122 | 0.253 | **0.254** | | |
| SQLFluff | 50 | 0.305 | 0.088 | 0.275 | 0.193 | 0.343 | **0.347** | 0.331 | 0.326 |

(empty: not computed at that N; bold = the article's Table 1, N = 20 and 50, four sources.)

Paired Wilcoxon of V4N against RM3 (per replacement): SonarQube p < 0.001 at 20 and 50; SQLFluff
20: 1.9e-05 / 0.017 / 0.0027, 50: 4.3e-05 / 0.32 / 0.15; Flink 20: 0.54 / 0.86 / 0.59 (n.s.), 50:
0.045 / 0.055 / 0.037.

Precision by votes of the four lists, N = 20, substitutions only (1 vote / 2 or more): SonarQube
0.8 / 8.5 %, Flink 0.6 / 8.2 %, SQLFluff 1.3 / 11.9 % — about ten times (the article's figure).

What it shows:
- N = 10 is the weakest point: on Flink the vote is not above RM3 (V3 0.213, V4N 0.199 vs 0.217).
  From N = 15 V3 > RM3 everywhere, from N = 20 V4N too; on Flink not significant below N = 50.
- The old Flink 0.26 (§7.8) came mostly from the length (≈ 13) and from RM3 getting fewer words in
  the old setup (S < 13 for some tasks): with exactly 13, RM3 0.246, V3 0.251. A check "exactly 10
  with names" was void — the names stand at the end of boyan's list and the budget cut them off.
- The names alone are the weakest list (0.02–0.14); as a fourth voter they lift SonarQube (+0.018 at
  20, +0.024 at 50), barely move SQLFluff, and lower Flink (where they almost never hit).
- Vote vs plain concatenation of the tops: the vote is never worse (12 pairs) but only slightly
  better: three sources +0.003…+0.014, four +0.007…+0.023 (significance not computed). Most of the
  gain comes from mixing different sources at all; agreement mainly tells which words to trust.

Long-vote lists (V3L50 / V3L100, `--vote-k`, 2026-11-30, old setup with names): slightly better at
50, worse at 100 (agreement on the project's common words) — not in the paper (the author: no
numbers published, so no conclusion either).

## 8. For the session that writes the paper

- **Where it goes:** replace "Planned evaluation" in `article_v4.md` with *Experimental setup*
  (§2–§5 here, condensed) and *Results* (§7), then write *Conclusions*. Keep the paper's style: short
  declarative sentences, no numbers that are not in `results.md`.
- **Terms to use:** "project vocabulary" (boyan's names), "translator" (D-masks), "integration"
  (B+L). In §3 of the paper these are parts 1–3 of the conceptual scheme. G is "a generalized query"
  or "a query without the project's vocabulary". Never claim it is a real newcomer's query (§9).
- **What to cite** (already in the draft's references): RM3 / query expansion [2, 3, 4], BugLocator
  [11] for BM25 over past reports, our fingerprints papers for the retriever. Add Robertson & Zaragoza
  (BM25) and Lavrenko & Croft 2001 (relevance models, RM1/RM3) if the venue wants them, and Cormack
  et al. 2009 for RRF.
- **Do not** mention magura, simargl, gamayun or svitovyd as part of the method. svitovyd is used
  only to produce the list of defined names (a parser output) and mokosh only to clean texts. Say
  "a static index of the identifiers defined in the code". exp16.5 / exp17.x results may be cited
  only as "preliminary results on another project" if at all.
- **Honest framing:** if B does not beat RM3, the paper says so. The contribution then shifts to
  the vocabulary for people (names, §8's examples) and the term agreement.

## 9. Threats to validity (to carry into the paper)

- G is produced by a model: it is an approximation of a newcomer. It may keep project words (the
  manipulation check counts them) or lose the meaning. A reading of 30 random G by the author is
  planned and not done yet.
- A model with general knowledge may know SonarQube / Flink from public data. That makes G easier
  than a real newcomer's query, so the loss is underestimated, not overestimated.
- Time cut: one window of tasks (Jul–Oct 2024); exp3 found recent test tasks inflate module MAP.
  The comparison is within the split, and the inflation is the same for O, G and B.
- Appending words lengthens the query, which can hurt an embedding retriever. G+L / B+L are the
  variants that do not change it.
- boyan's parameters were set on sqlfluff (400 names cap, top 3 names, 10 words). They were not
  tuned for sonar or flink.
- A single run of a stochastic generalizer (temperature 0.2); no repeats.
