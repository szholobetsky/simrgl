# exp20 — results: can the project's words lost from a query be brought back?

Numbers are taken from the raw files linked under each table. Where `README.md` says something else, the raw file is
followed and the difference is listed in §6.

**In short**

1. **Yes, in part.** A list of 20 words brings back 25–41 % of the project's terms that were replaced in a query, a
   list of 50 words 35–51 %. The best method is a vote of four word sources (§1).
2. **The vote is above every single source on average on all three projects.** Against the standard method (RM3) it is
   clearly better on SonarQube, better on SQLFluff mostly with 20 words, and on Flink only with 50 words.
3. **A word named by two or more sources is a lost term about ten times as often** as a word named by one (§2).
4. **Bringing words back is not the same as finding files.** The added words help a search that reads the code a
   little; they do not help a search over past tasks, nor a fusion of several searches (§4).

## What was measured

- **Projects**: SonarQube, Apache Flink, SQLFluff. The test set is the 200 latest tasks of each; every source was built
  only from the code and the tasks before them (9 579 / 16 868 / 4 141 past tasks; `<project>/cut.json`).
- **Project term**: a word the code knows, used by ≥ 5 past tasks, of which at least a third changed one file or folder,
  ≥ 5 times as often as tasks in general (407 / 758 / 411 terms).
- **Broken query**: the task's title and the start of its description, in which a small model (ministral-3:3b) named a
  replacement for every term and a script put it in. Three kinds: synonym, generic word, description.
- **Restoration R**: the share of a query's lost terms that are in the proposed list. The tables give the mean over the
  tasks that lost at least one term.
- **Really counted**: 117–118 tasks on SonarQube, 86–88 on Flink, 198–199 on SQLFluff. The other tasks of the 200 hold
  no term to replace. A query lost 2.1 / 1.9 / 3.9 terms on average.
- **p** is the paired Wilcoxon test over the tasks; below 0.05 the difference is unlikely to be chance ("n.s." = not
  significant). There is no correction for the many comparisons.

The sources of words; every list has the same length N, counted in word stems:

| label | source |
|---|---|
| RM3 | the words of the 10 most similar past tasks (the standard query expansion) |
| NMS | boyan's concept names that similar past tasks point to |
| B | the project's own word model (word2vec on its code and tasks): each query word is hidden and guessed |
| E3 | a general embedding model (granite-embedding:30m) that compares the query with every code word in its context |
| **V4N** | the vote of the four: words in most lists first, then the best of each list in turns |
| V3 | the vote without the names (RM3, B, E3) |

## 1. Main table: share of the replaced terms brought back

Mean of the three kinds of replacement.

| project | N | RM3 | NMS | B | E3 | V3 | **V4N** | V4N against RM3: p for synonym / generic / description |
|---|---|---|---|---|---|---|---|---|
| SonarQube | 20 | 0.245 | 0.108 | 0.302 | 0.178 | 0.389 | **0.407** | < 0.001 in all three |
| SonarQube | 50 | 0.343 | 0.143 | 0.376 | 0.280 | 0.485 | **0.509** | < 0.001 in all three |
| Flink | 20 | 0.289 | 0.031 | 0.182 | 0.131 | 0.309 | **0.303** | 0.54 / 0.86 / 0.59 (n.s.) |
| Flink | 50 | 0.351 | 0.082 | 0.236 | 0.198 | 0.425 | **0.416** | 0.045 / 0.055 / 0.037 |
| SQLFluff | 20 | 0.199 | 0.052 | 0.192 | 0.122 | 0.253 | **0.254** | < 0.001 / 0.017 / 0.003 |
| SQLFluff | 50 | 0.305 | 0.088 | 0.275 | 0.193 | 0.343 | **0.347** | < 0.001 / 0.32 / 0.15 |

Raw: [N = 20](subst_eval_ministral3b_K20_budget20_nonames_four.md),
[N = 50](subst_eval_ministral3b_K50_budget50_nonames_four.md).

- **No single source wins everywhere.** B has the highest mean on SonarQube, but not significantly above RM3 (p ≥ 0.096).
  On Flink RM3 is above B (p 0.016–0.049 at N = 20). On SQLFluff the two are equal (p ≥ 0.12 at N = 20).
- **The names (NMS) are the weakest source.** As a fourth voter they help on SonarQube, change nothing on SQLFluff and
  slightly lower the result on Flink.
- **Chance is far below**: random project names bring back 0.004–0.029 at N = 20.
- **There is room left**: choosing the best of RM3, B and E3 for each task (which no method can know) would give
  0.451 / 0.411 / 0.309 at N = 20.

**Shorter lists.** The same means for other N:

| project | N | RM3 | V3 | V4N |
|---|---|---|---|---|
| SonarQube | 10 | 0.197 | 0.309 | 0.306 |
| SonarQube | 15 | 0.230 | 0.364 | 0.374 |
| Flink | 10 | 0.217 | 0.213 | 0.199 |
| Flink | 15 | 0.265 | 0.276 | 0.250 |
| SQLFluff | 10 | 0.145 | 0.188 | 0.187 |
| SQLFluff | 15 | 0.180 | 0.228 | 0.229 |

On Flink a vote of short lists is not above RM3; V4N passes it only from N = 20. Raw:
[10](subst_eval_ministral3b_K10_budget10_nonames_four.md), [15](subst_eval_ministral3b_K15_budget15_nonames_four.md),
[13, Flink only](subst_eval_ministral3b_K13_budget13_nonames_four.md).

## 2. Agreement shows which words to trust

The share of proposed words that are lost terms (four sources, N = 20, the three replacements together):

| project | named by 1 source | named by 2 or more | times |
|---|---|---|---|
| SonarQube | 0.8 % (190 / 24 039) | 8.5 % (164 / 1 921) | 11 |
| Flink | 0.6 % (119 / 18 620) | 8.2 % (89 / 1 080) | 13 |
| SQLFluff | 1.3 % (541 / 41 623) | 11.9 % (342 / 2 867) | 9 |

Even an agreed word is wrong about nine times out of ten: the list is a hint to choose from, not a corrected query.

**Is the vote better than simply joining the tops of the lists?** Only slightly. Over every N that was run, the vote
differs from plain joining by −0.008 … +0.016 with three sources and −0.004 … +0.022 with four; it is lower in 3 of 26
comparisons, all on Flink. Significance was not computed. Most of the gain comes from mixing different sources.

## 3. Secondary check: other broken queries (SonarQube and Flink)

Six other ways to lose terms: terms deleted by a rule, the title alone, and four retellings by language models. This is
the older setup: B includes 3 boyan names, and lists are about 13 / 22 / 51 words long.

- V3 is at or above RM3 in 31 of 36 cells (2 projects × 6 queries × 3 lengths). On SonarQube it is higher in all 18, on
  Flink in 13 of 18. Few single cells are significant ([terms4.md](terms4.md)).
- Comparing the query with a code word **alone** (E1, E2) fails: 0.00–0.11 at the shortest length. Only with the word's
  context (E3) does the general model help ([terms3.md](terms3.md)).
- Of the tasks that lost ≥ 2 terms, 32–64 % on SonarQube and 49–69 % on Flink got none back from any method
  ([hard_cases.md](hard_cases.md)).
- boyan's words name the code that must change more often than RM3's: 0.67–0.95 against 0.30–0.36 new words of the
  changed files per query on SonarQube, 0.61–1.35 against 0.39–0.46 on Flink (p ≤ 0.0005). This holds for the deleted
  terms, the title and the two plain retellings; after forced wrong synonyms the lead is small or absent
  ([restore.md](restore.md)).

## 4. Do the words help to find files? (SonarQube and Flink)

AP (average precision: 1 = all the right files come first) over the top 100 files; 194 and 187 tasks with a file that
existed before the task. Here B is boyan's words **with** its 3 names; an added word weighs 0.3 of a query word.

**Search over the text of the code** (BM25, plain word search):

| query | SonarQube: query → + B | p | + RM3 | Flink: query → + B | p | + RM3 |
|---|---|---|---|---|---|---|
| original | 0.147 → 0.154 | 0.001 | 0.152 | 0.177 → 0.192 | 0.002 | 0.176 |
| terms deleted | 0.067 → 0.086 | < 0.001 | 0.076 | 0.032 → 0.051 | < 0.001 | 0.043 |
| title only | 0.107 → 0.118 | 0.001 | 0.125 | 0.188 → 0.206 | 0.027 | 0.195 |
| simple retelling (granite 3B) | 0.121 → 0.131 | < 0.001 | 0.132 | 0.142 → 0.158 | 0.033 | 0.146 |

The words help, but hardly more than RM3's: at this weight B is significantly above RM3 only on Flink's original query (p 0.044).
After retellings in general words or wrong synonyms the gain is ≤ 0.007 and on Flink not significant.

**Search over past tasks and the fusion** (a file scores through the past tasks that changed it):

| query | SonarQube: past tasks, query → + B | SonarQube: fusion, query → + B | Flink: past tasks | Flink: fusion |
|---|---|---|---|---|
| original | 0.305 → 0.306 | 0.303 → 0.283 | 0.118 → 0.114 | 0.224 → 0.215 |
| terms deleted | 0.282 → 0.283 | 0.252 → 0.223 | 0.066 → 0.072 | 0.082 → 0.093 |
| title only | 0.294 → 0.297 | 0.286 → 0.259 | 0.115 → 0.110 | 0.207 → 0.207 |

None of these changes is significant. The fusion joins past tasks, code and the embedding search (fingerprints).

- **Embedding search** (fingerprints: a file = the mean of its past tasks' vectors): on SonarQube the gain from B is
  small or none, and RM3 is often significantly better (terms deleted, bge-large: 0.200 with B, 0.234 with RM3, p < 0.001). On
  Flink B helps the original query (granite 0.138 → 0.155, p < 0.001) at about RM3's level.
- **Modules instead of files**: joining boyan's own list of files to the embedding search raises module AP, e.g. for the
  original query with bge-large 0.737 → 0.829 on SonarQube and 0.515 → 0.619 on Flink (both p < 0.001). Plain word
  search over past tasks alone is still higher (0.910 and 0.692).
- **With the replaced terms of §1** (SonarQube only, about 13 words): V3 raises the code search by 0.003–0.008 AP
  (p ≤ 0.001) and changes neither the past-task search nor the fusion significantly.

Raw: [sonar/results2.md](sonar/results2.md), [flink/results2.md](flink/results2.md), [search_eval.md](search_eval.md);
words sent to the code search only: [sonar](sonar/results_routed.md), [flink](flink/results_routed.md).

## 5. What this does not show

- **No real newcomer took part.** The queries were broken by a model; a person may describe a symptom or not name the
  thing at all. The check of 30 retellings by eye ([sonar/meaning_check.md](sonar/meaning_check.md)) has no verdicts.
- **The vote was tested only against RM3**, not against the best single source of each project. "Better than every
  source" is a comparison of means.
- **Only the exact term counts.** Another right word of the same place in the code is a miss.
- **One run** of one replacing model. It left a fault in 9 / 12 / 58 tasks (SonarQube / Flink / SQLFluff); those terms
  are not counted as lost.
- **Search (§4) was not measured with V4N**, nor on SQLFluff at all; with replaced terms only on SonarQube.
- **The choice of N = 20 and 50 and of four sources was made after seeing results** on the same tasks.

## 6. Where README.md differs from the raw files

| README | raw files |
|---|---|
| §7.2: boyan's words never help BM25 over past tasks significantly | 4 of 70 cells are significantly better, by ≤ 0.005: SonarQube original query (W = 0.1, p 0.003; W = 0.2, p 0.013), Flink granite retelling (W = 0.3 and 0.5) |
| §7.2: on SonarQube fingerprints B − RM3 is not significant | RM3 is significantly better in many cells, e.g. terms deleted at every W (p ≤ 0.0012) |
| §7.2: after wrong synonyms even the exact terms recover little (0.213 → 0.229, 0.041 → 0.052) | that is W = 0.3; at W = 1 it is 0.213 → 0.260 and 0.041 → 0.071 |
| §7.2: boyan's file list hurts BM25 everywhere, −0.03 … −0.11, and is neutral with fingerprints | −0.123 … +0.004 (Flink title: 0.115 → 0.119); with fingerprints it is significantly worse after wrong synonyms |
| §7.5: B helps the code search on every base but the worst, in both projects | on Flink not significant for three of seven queries, as README's own table shows |
| §7.6: p ≤ 10⁻⁵ and 2–3 times RM3 on every realistic query | Flink, qwen retelling: p 0.00045, 0.61 against 0.39 (1.6 times) |
| §7.9: the vote is never worse than joining; three sources +0.003 … +0.014 | worse in 3 of 26 comparisons (Flink, N = 13, 15, 20); in README's own 12 pairs the minimum is +0.001 |
| §7.9: empty cells of CAT3 / CAT4 were not computed | they are in the raw files for N = 13, 15 and 20 |
| the status note: "Results: not yet" | outdated: §7 of README holds the results |
