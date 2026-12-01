UDC 004.416.6

# RESTORING A SOFTWARE PROJECT'S TERMS IN A NEWCOMER'S QUERY: THE AGREEMENT OF THREE EXPANDERS

Oleg Andriichuk¹, Stanislav Zholobetskyi²

Institute for Information Recording of the National Academy of Sciences of Ukraine, Kyiv, Ukraine

*Draft v6, 2026-11-30: a short conference paper on term restoration only (source: exp20, `README.md` §7.7, `terms4.md`, `subst_eval_ministral3b_sonar.md`, `subst_eval_ministral3b_flink.md`, `related_work.md`). v5 (query translation and retrieval) is kept as is.*

A person new to a software project does not know its terms and describes a task in other words. We ask a narrow question: given such a query, can the project's own terms be restored? We define a term of a project as a word that the code knows, that past tasks use often, and that points to one place in the code. We degrade 200 recent tasks of SonarQube and of Apache Flink by replacing only their terms with a synonym, a generic word or a short description, and we measure the share of the replaced terms that an expander brings back. Three expanders of different nature are compared: relevance-model feedback from past tasks (RM3), a word model of the project's code and change history, and a general embedding model applied to code words in their context. Their agreement predicts a term: a word proposed by two of them is a lost term 9 times as often as a word proposed by one (12.9 % against 1.4 % on SonarQube, 10.7 % against 1.2 % on Flink). A vote fusion that puts the agreed words first restores 33–35 % of the replaced terms in 13 words on SonarQube against 21–23 % for RM3 (p ≤ 0.004), and 41–51 % against 33–37 % in 51 words on both projects (p ≤ 0.043). With 13 words on Flink the fusion is not worse than RM3, but the difference is not significant.

**Keywords:** vocabulary mismatch, query expansion, relevance feedback, word embeddings, rank fusion, mining software repositories, concept location

## Introduction

A product that has lived for a decade has a language of its own: names of components, rule codes, configuration keys. For SQLFluff the project's word is *linter*; a newcomer says *checker*, *formatter* or "a tool that checks code style". Each is right in plain English, and none matches the project. Furnas et al. called this the vocabulary problem [1]. For a newcomer, and for a code assistant that reads the newcomer's request, the first step of any task is to find the project's own words for what was asked.

The usual way to evaluate a remedy is retrieval: expand the query and see whether more relevant files are found. In our earlier experiments on SonarQube and Flink that design did not separate the methods. The Jira tasks of these projects are written by developers in the code's own terms, and after two terms of a query are replaced, the rest of the query still finds similar past tasks (Section "Results"). We therefore ask the question directly, at the level of words: *how many of the replaced terms can be brought back from the degraded query alone?*

## Problem statement

Given a software project: its code at a moment *t* and its past tasks before *t*, each linked to the files it changed. Given a query *q* in which the project's terms were replaced by other words. Let *T(q)* be the set of the project's terms of the original query that *q* no longer contains. An expander proposes *n* words *E(q)*. The restoration of one query is

  *R(q) = |E(q) ∩ T(q)| / |T(q)|*,

the share of the lost terms brought back (from 0 to 1). We report its mean over the queries with |T(q)| ≥ 1. All expanders get the same budget *n*. Constraints: the project's own data only, no external service, ordinary hardware.

## Related work

**Query expansion and its evaluation.** Relevance models add words of the top-ranked documents [2, 3]; RM3 interpolates them with the query and is the standard baseline. Word embeddings propose neighbours of the query words [4, 5]; a model trained on a narrow corpus close to the query expands it better than a global one [6], yet a general embedding expansion stays below RM3 [5]. Contextual models score expansion terms in context [7], and a masked language model can propose expansion words by hiding each query word in turn [8]. Expansion is usually evaluated by retrieval. Custis and Al-Kofahi degraded queries by removing terms and measured retrieval at different levels of mismatch [9]; we degrade in a similar spirit but measure the terms themselves.

**Combining expanders.** Several expansion methods can be combined by rank aggregation: Singh and Sharan merge the term lists of four statistical methods by Borda count [10], and a simple combination of methods outperforms each alone [11]. Vote fusion of ranked lists goes back to CombMNZ [12] and reciprocal rank fusion [13]. In these works the combined methods read the same feedback documents.

**Software engineering.** Query reformulation for concept location and bug localization is surveyed by Rahman and Roy [14]; Sisman and Kak reformulate queries by term proximity in the code [15]. Embeddings trained on software text link natural language to code [16, 17]. These methods are evaluated by retrieval on reports written by the project's own users and developers.

What we add: (i) a direct, word-level measure of restoration with a term defined by its place in the code and a controlled substitution of the terms; (ii) three expanders of different nature, which read different evidence; (iii) the observation that their agreement predicts a project term, and a fusion built on it.

## Method

**Terms of a project.** A word (identifiers split into parts, lower-cased, stemmed) is a term if, before any result is computed:
1. the code knows it: it is a part of an identifier defined in the code (taken from a static index of the identifiers defined in the code) or a word of a file path;
2. at least 5 past tasks use it;
3. it points to a place: there is a file or a folder (at any level) that at least 1/3 of those tasks changed, and at least 5 times as often as past tasks in general change it.

Condition 3 with its lift was added after a first version admitted hub words: one SonarQube resource file is changed by every third interface task, which made *button*, *help* and *title* "terms". SonarQube has 407 terms (*scanner*, *facet*, *qualitygate*, *cpd*), Flink 758 (*planner*, *rocksdb*, *kryo*, *barrier*, *netty*).

**Expanders.**
- **RM3** — the words of the 10 past tasks that BM25 finds for the degraded query, each weighted by its frequency in a task times the task's share of the BM25 score [2, 3].
- **Project word model (MWE, masked-word expansion).** A CBOW word2vec model [18] trained on the project only: the code cut into 100-word chunks, and for every past task a bag of its words together with the 30 most characteristic words (tf-idf) of each file it changed. Each query word is hidden in turn and the model predicts it from the others; the predictions are summed, and only words the code knows and the query lacks are kept. The expander also adds three concept names of the project's vocabulary (a word of past task titles that points to files, chosen so that the names explain the files of past tasks); the ablation shows that they add little.
- **Contextual embedding of code words (CE).** A general embedding model (granite-embedding, 30 M parameters, run locally) compares the degraded query with a short context of each word the code knows: the word, the titles of up to 5 past tasks that use it, and up to 10 identifiers that contain it. The candidates are all words the code knows (14 109 on SonarQube, 34 771 on Flink), not the list of terms that is scored.

**Vote fusion (V3).** Each expander gives a ranked list of *n* stems. A stem's votes are the number of lists that hold it. The fused list takes the stems with three votes first, then with two (each level ordered by the mean rank), then the remaining stems of the three lists in turns, until *n*.

## Experimental setup

**Data and time cut.** For each project the test set is the 200 tasks with the latest first commit; the code is taken at the commit before the first of them, and the history keeps only earlier tasks (9 579 past tasks for SonarQube, 16 868 for Flink). The original query O is the title and the first 800 characters of the description.

**Controlled substitution.** A small model (ministral-3, 3 B parameters, run locally, temperature 0.2) receives the original query and the list of its words that are terms, and for each term returns three replacements a person who does not know the project might use: a *synonym*, a *generic* word, and a short *description* of 2–6 words; none may contain the term. The replacements are inserted into the text mechanically, so the structure of the query is kept and only the terms change. A replacement that still contains the term is returned to the model at most twice; what remains counts as not lost. On SonarQube 124 of 200 tasks have terms (267 replaced words; 9 tasks kept a problem), on Flink 100 (216; 12).

**Other degradations.** For comparison we also use six degradations of the whole query from our earlier experiment: the terms removed by a rule, the title alone, two retellings in general words (qwen3.6 35B, granite 3B) and two retellings with deliberately wrong synonyms (ministral 3B, llama 3.1 8B).

**Budget and tests.** The project word model gives K words plus three names; *n* = the number of their stems (≈ 13 at K = 10, the setting of an interactive tool, and ≈ 51 at K = 50). Every expander gets *n*. Differences are tested per query with the paired Wilcoxon signed-rank test. As a ceiling we report the oracle that, for every query, picks the best of the three expanders.

## Results

**Restoration after a substitution** (Table 1). On SonarQube the fusion restores a third of the replaced terms in 13 words and half in 51 words, significantly more than RM3 in every cell. On Flink it is not worse than RM3 in any cell and significantly better with 51 words; with 13 words the difference is not significant. The fusion takes most of what choosing the best expander per query could give (the oracle).

*Table 1. Mean share of the replaced terms brought back, R. Queries with at least one replaced term: SonarQube 117–118, Flink 86–88; on average 2.1 and 1.9 terms were replaced. p — fusion against RM3.*

| project | replacement | words *n* | RM3 | project expander | CE | **fusion V3** | p | oracle |
|---|---|---|---|---|---|---|---|---|
| SonarQube | synonym | 13 | 0.207 | 0.270 | 0.157 | **0.350** | 1·10⁻⁵ | 0.406 |
| SonarQube | generic word | 13 | 0.217 | 0.277 | 0.136 | **0.350** | 3·10⁻⁵ | 0.399 |
| SonarQube | description | 13 | 0.234 | 0.285 | 0.140 | **0.327** | 0.004 | 0.430 |
| SonarQube | synonym | 51 | 0.337 | 0.387 | 0.282 | **0.482** | 4·10⁻⁵ | 0.553 |
| SonarQube | generic word | 51 | 0.330 | 0.413 | 0.267 | **0.478** | 4·10⁻⁵ | 0.562 |
| SonarQube | description | 51 | 0.363 | 0.406 | 0.290 | **0.510** | 2·10⁻⁴ | 0.577 |
| Flink | synonym | 13 | 0.236 | 0.187 | 0.109 | **0.293** | 0.15 | 0.374 |
| Flink | generic word | 13 | 0.229 | 0.122 | 0.104 | **0.230** | 0.82 | 0.355 |
| Flink | description | 13 | 0.239 | 0.170 | 0.116 | **0.250** | 0.75 | 0.379 |
| Flink | synonym | 51 | 0.366 | 0.291 | 0.213 | **0.449** | 0.017 | 0.517 |
| Flink | generic word | 51 | 0.343 | 0.212 | 0.220 | **0.408** | 0.043 | 0.496 |
| Flink | description | 51 | 0.358 | 0.228 | 0.187 | **0.421** | 0.029 | 0.496 |

No single expander is the best on both projects: the project word model leads on SonarQube, RM3 on Flink. The fusion is the only method that is not below RM3 anywhere.

**Agreement predicts a term** (Table 2). Of the words proposed by one expander, about 1 % are lost terms; of the words proposed by two, 11–13 %; of the words all three propose, 22–26 %. Three votes are rare (23–51 words over all queries), so the fusion gains mostly from the two-vote level.

*Table 2. Share of the proposed words that are lost terms, by the number of expanders proposing them (13 words each, the three substitutions together; hits / proposed).*

| votes | SonarQube | Flink |
|---|---|---|
| 1 | 1.4 % (219 / 15 811) | 1.2 % (159 / 13 059) |
| 2 | 12.9 % (110 / 856) | 10.7 % (57 / 534) |
| 3 | 25.5 % (13 / 51) | 21.7 % (5 / 23) |

**Other degradations.** On the six degradations of the whole query (36 cells: 2 projects × 6 degradations × 3 budgets) the fusion is above RM3 in 31 cells; the five cells below are on Flink (the terms removed, the qwen retelling and the wrong synonyms of ministral), none significant. Wrong synonyms leave the least to restore: on Flink with 13 words the fusion restores 4.9 % against RM3's 6.4 %, and even the oracle only 12.8 %. Where the whole query is rewritten in general words, the restoration is lower than after a substitution (e.g. SonarQube, granite retelling: 0.192 against 0.093 for RM3 with 13 words).

**Ablation.** Within the project expander the word model does almost all the work: alone it restores 0.25–0.29 on SonarQube and 0.13–0.18 on Flink (13 words), within 0.02 of the expander with the names; the three concept names alone restore 3.6–4.8 % and 0.6–1.1 %. Voting the word model and the names as two separate lists (four lists in total) is not consistently better than V3. With 13 words on Flink the pair of RM3 and the project expander is as good as all three (0.222–0.279); the contextual embedding adds with the larger budget (V3 0.408–0.449 against 0.364–0.428 for the pair).

**Do the restored words help to find the code?** On SonarQube we added the words to the query (each weighing 0.3 of a query word) and searched with BM25 over the code. With the description substitution the share of the changed files in the top 10 grew from 0.179 to 0.206 with the fusion's words (p = 0.002), more than with the exact lost terms (0.189). A word that is not the lost term can still lead to the right file. For a search over past tasks the substitution of two terms costs little (0.343 → 0.337 in the top 10), so there is little to restore there. We did not run this check on Flink.

## Discussion

The three expanders read different evidence. RM3 reads the tracker: the words of similar past tasks. The project word model reads the link between the tracker and the code: which code words accompany which task words. The contextual embedding reads general English, anchored to the project through the context of each code word. When two of them propose the same word, the two kinds of evidence agree, and the word is a term an order of magnitude more often. That explains why the fusion is the only method that is never below RM3, although neither component is the best on both projects.

The literal bridge — a foreign query word to its nearest code word by a general model — did not work (2–6 % restored even after a substitution): the substitutes are often ordinary words the project also uses (*queue*, *review*), and a code word alone (*qualitygat*, *cpd*) means little to a general model. The context of the code word is what makes the general model useful.

For the evaluation of expansion the measure matters. Retrieval on these projects barely reacts to a substitution of two terms, because the rest of the query still matches the tracker. The share of restored terms isolates the expander from the retrieval system and from the redundancy of the query.

## Threats to validity

- The substitutions are made by a model, not by newcomers. A model may know public projects: one replacement described a build plug-in by its function (*shadow* → *jar merger*). This makes the queries easier than a real newcomer's. The model is of a different family than the embedding model that searches, but both know general English.
- The three kinds of replacement (synonym, generic word, description) gave close results; the small model may not separate them well. The pairs are saved and were not read in full by a person.
- The term definition reads the whole history before the cut; it is the ruler, not an input of the expanders. The contextual embedding uses past task titles too, so a project without history is not covered.
- The fusion and the budgets were fixed before the substitution experiment; the variant B+CE was rejected after SonarQube when Flink did not confirm it. Many comparisons are made; we rely on the direction across budgets and projects and on p ≤ 0.004.
- One cut, one model run (temperature 0.2), two projects whose trackers are written by developers.

## Conclusions

On SonarQube and Apache Flink, with the project's terms of 200 recent tasks replaced by a synonym, a generic word or a description:

1. The agreement of expanders of different nature predicts a project term: a word proposed by two expanders is a lost term about 9 times as often as a word proposed by one.
2. A vote fusion of RM3, a word model of the project's code and change history, and a contextual embedding of code words restores 33–35 % of the replaced terms in 13 words on SonarQube against 21–23 % for RM3, and 41–51 % against 33–37 % in 51 words on both projects. It is never below RM3; with 13 words on Flink the difference is not significant.
3. No single expander is the best on both projects, so a tool should not rely on one.

Future work: real newcomers' queries (pairs of duplicate issues, where two people describe one problem in different words), a project without history, and the restored terms inside a code-search agent.

## References

*(full entries to be completed; numbering follows the text; see `related_work.md`)*

1. Furnas, G. W., Landauer, T. K., Gomez, L. M., Dumais, S. T. The vocabulary problem in human-system communication. Communications of the ACM, 1987.
2. Lavrenko, V., Croft, W. B. Relevance-based language models. SIGIR 2001, 120–127.
3. Abdul-Jaleel, N., Allan, J., Croft, W. B., Diaz, F., Larkey, L., Li, X., Smucker, M. D., Wade, C. UMass at TREC 2004: Novelty and HARD. TREC 2004. *(author list to check)*
4. Kuzi, S., Shtok, A., Kurland, O. Query expansion using word embeddings. CIKM 2016.
5. Roy, D., Paul, D., Mitra, M., Garain, U. Using word embeddings for automatic query expansion. Neu-IR @ SIGIR 2016, arXiv:1606.07608.
6. Diaz, F., Mitra, B., Craswell, N. Query expansion with locally-trained word embeddings. ACL 2016, 367–377.
7. Naseri, S., Dalton, J., Yates, A., Allan, J. CEQE: Contextualized embeddings for query expansion. ECIR 2021.
8. Dibia, V. NeuralQA: A usable library for question answering (contextual query expansion + BERT) on large datasets. arXiv:2007.15211, 2020. *(venue to confirm)*
9. Custis, T., Al-Kofahi, K. A new approach for evaluating query expansion: query-document term mismatch. SIGIR 2007, 575–582.
10. Singh, J., Sharan, A. Relevance feedback based query expansion model using Borda count and semantic similarity approach. Computational Intelligence and Neuroscience, 2015.
11. Pérez-Agüera, J. R., Araujo, L. Comparing and combining methods for automatic query expansion. arXiv:0804.2057, 2008.
12. Fox, E. A., Shaw, J. A. Combination of multiple searches. TREC-2, 1994.
13. Cormack, G. V., Clarke, C. L. A., Büttcher, S. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. SIGIR 2009.
14. Rahman, M. M., Roy, C. K. A systematic review of automated query reformulations in source code search. ACM TOSEM, 2023.
15. Sisman, B., Kak, A. C. Assisting code search with automatic query reformulation for bug localization. MSR 2013.
16. Ye, X., Shen, H., Ma, X., Bunescu, R., Liu, C. From word embeddings to document similarities for improved information retrieval in software engineering. ICSE 2016, 404–415.
17. Sachdev, S., Li, H., Luan, S., Kim, S., Sen, K., Chandra, S. Retrieval on source code: a neural code search. MAPL 2018, 31–41.
18. Mikolov, T., Chen, K., Corrado, G., Dean, J. Efficient estimation of word representations in vector space. ICLR Workshop 2013.
