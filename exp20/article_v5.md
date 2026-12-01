UDC 004.416.6

# PROJECT-GROUNDED QUERY TRANSLATION: BRIDGING THE VOCABULARY GAP BETWEEN A NEWCOMER AND A SOFTWARE PROJECT

Oleg Andriichuk¹, Stanislav Zholobetskyi²

Institute for Information Recording of the National Academy of Sciences of Ukraine, Kyiv, Ukraine

*Draft v5, 2026-11-28: v4 + experimental setup, results and conclusions (source: exp20, `README.md` §7, `restore.md`, `<project>/results2.md`).*

Task-to-code retrieval systems learn from a project's history and depend heavily on the surface form of words. A query finds the right modules when it uses the words of past tasks and of the code. A person who does not know the project's terminology asks in other words, and the system loses relevant results. We propose project-grounded query translation. It is built from the project's own code and issue tracker, with no external knowledge source. It translates a query from the user's vocabulary into the vocabulary of the project, and it shows the user the project's own terms for what they asked about. We argue that each building block of the approach is known and already implemented elsewhere. What is new is the source of the knowledge (the project's own linked history of tasks and code) and the kind of query the system is built for (a query from someone outside the project). We evaluate the translator on SonarQube and Apache Flink with 200 future tasks each, degraded in six ways. From a degraded query alone, the translator names words of the code that must change two to three times as often as relevance-model feedback (RM3) does, and it improves BM25 search over the code on every realistic degraded query in both projects. Its words do not improve search over past tasks, and the list of files of its concepts improves module-level retrieval by embeddings.

**Keywords:** mining software repositories, vocabulary mismatch, query expansion, query reformulation, feature location, concept location, project glossary, task-to-code retrieval, semantic fingerprints

## Introduction

Popular software products live for many years. Over a decade of development, a product accumulates thousands of modules, tens of thousands of tasks, and a language of its own: names of components, internal abbreviations, rule codes, configuration keys. The people who built the product speak this language fluently. Sooner or later, though, the product is handed to someone who does not: a new developer joining the team, a contractor taking over maintenance, or a support engineer answering a customer.

For such a person, every task starts with a search, and the search often fails. The newcomer does not know what the thing they need is called in this project. So they choose a synonym, which is a perfectly reasonable word in plain English, and the search returns nothing useful. For SQLFluff, the project's own word is *linter*. A newcomer may say beautifier, fixer, checker, syntax analyser, static code analyser, code reviewer, or code formatter. They may also say "a system that checks naming conventions, code style, style guides, or coding standards". Each of these is correct in plain English, and none of them matches the project. Furnas et al. described this vocabulary problem decades ago: people rarely choose the same word for the same thing [1]. The cost is time: hours of reading code and asking colleagues before the first line of a fix is written.

Our earlier work built semantic fingerprints of software modules from historical task descriptions and evaluated them on Apache Flink and SonarQube [our ITB-2025 / ITIA-2026 papers]. In those experiments, the query was a task from Jira. Such a task is written by a business analyst, a project manager, or a tester. These are people who know the project and use its terminology, so the fingerprint meets a query in the language it was trained on. A newcomer's query does not. Semantic fingerprinting, like other mining-software-repositories (MSR) systems, depends strongly on the surface form of words, so the vocabulary gap directly costs retrieval quality exactly where help is needed most.

Bringing these words to a common denominator is a clear and important task. Its solution does more than improve search. It also shows a developer how to talk about the project, how to understand it, and how to phrase tasks and questions, both to the code and to a semantic search system.

## Problem statement

Given a software project with its source code and its history, where each historical task is linked to the files or modules it changed. Given a query written in a vocabulary the project does not use.

The goal is twofold:

1. return a ranked list of the modules (files) that the query most likely concerns;
2. name the project's own concepts behind the query, that is, the identifiers and terms the project uses for that place in the code.

The second output is aimed at the person. It turns "the length of table names" into the project's own name for it.

Constraints: everything is built from the project's own data, offline, on ordinary hardware, without external services.

## Conceptual scheme

The approach has three parts, all built at indexing time from the same data as the retrieval system itself.

1. **Project vocabulary.** A controlled vocabulary of project concepts. Each concept is a term that appears both in the task history and in the code, together with the set of modules it covers. Concepts are selected so that, together, they explain the modules changed by past tasks.
2. **Translator.** A model of word co-occurrence between the language of tasks and the language of code. It is learned from the pairs "task text – code of the modules this task changed". Given the words of a query, it proposes project words.
3. **Integration.** The translated words are added to the query, and the concepts' modules are offered as an additional, independent list of candidates. The person also sees the project terms, so the next query can be asked in the project's language.

The translator does not replace the retrieval system. It sits in front of it, as a pre-processing step that any existing system (such as semantic fingerprints) can use unchanged.

## Related work

Consider a newcomer to SQLFluff who wants to change how the tool treats long table aliases. They type "warn about long table names". The project calls this rule AL06, and its setting is `max_alias_length`. Not one word of the query appears in the rule's code. The query is not wrong; it is simply in another vocabulary.

The first remedy that comes to mind is to add the missing words to the query. This is query expansion, one of the oldest techniques of information retrieval: Rocchio feedback and relevance models such as RM3 add terms from the top-ranked documents, and Carpineto and Romano survey dozens of variants [2]. These methods are ready to use in Lucene, Anserini and Pyserini. Kuzi et al. replaced feedback documents with word embeddings, adding the nearest neighbours of the query words [3].

General embeddings, however, know general English. Asked for neighbours of "length" and "name", they are more likely to offer "size" or "title" than "alias". Diaz, Mitra and Craswell showed that embeddings trained on a narrow corpus close to the query expand it better than global ones [4]. For a software project, the narrowest relevant corpus is the project itself.

Even inside one project, two languages meet. Tasks are written in the language of users and managers; code is written in identifiers. They resemble two natural languages more than two styles of one. Cross-lingual retrieval solves the same problem with aligned documents: Vulić and Moens merged each pair of aligned documents into one text and trained embeddings on it, so words of both languages share one space [5]. A project's history provides such pairs for free: each task is linked to the code it changed.

Software engineering has studied this gap for over a decade under the name of query reformulation. Haiduc et al. predicted the quality of a developer's query and chose a reformulation strategy for it [6]. Rahman and Roy classified bug reports by what they contain and reformulated each kind differently [7]; their systematic review covers the field [8]. Other work built software-specific thesauri from comments and Stack Overflow, such as SEthesaurus [9], or learned embeddings that link natural language to API names from documentation [10]. These resources are shared by the whole field, though. They know that "dir" means "directory", but they cannot know that in this project "long names" means AL06.

Knowing the right words does not yet give the right files. Here the project's history helps again. BugLocator ranks files by how similar past bug reports were to the new one [11]. Gandhi, Gao and Callan retrieve over commit messages and rerank the results with a neural model [12]. In both, past tasks act as a bridge from a description to code.

The newcomer needs one more thing: to learn what the concept is called, so that the next question is asked in the project's language. Biggerstaff et al. named this the concept assignment problem, which is relating human concepts to their realisation in code [13]. Feature location research has developed many techniques for it, surveyed by Dit et al. [14]. Requirements engineering extracts and clusters glossary terms from documents [15]. Such glossaries are written for people, but they are not tied to the files they describe.

Today the most visible answer is a large language model. Recent agents rewrite a bug report into a structured query before retrieval and then navigate the repository [16, 17]. The model's knowledge, however, is general. It extracts identifiers that are already in the report and guesses others from public code. A newcomer's report has no identifiers to extract, and a project's private vocabulary is not in the model's training data.

Each of these ideas is therefore known, and most are implemented and available. What the reviewed work has in common is how it is evaluated: on reports written by the project's own users and developers, who already speak its language. What remains open is the combination we study. The source of knowledge is the project's own linked history of tasks and code, turned into a vocabulary of concepts with their modules. The target is a query from someone who does not yet know that vocabulary.


## Experimental setup

**Data and split.** We use the datasets of our earlier fingerprint studies: SonarQube (Jira tasks linked to Git commits) and Apache Flink. For each project the test set is the 200 tasks with the latest first commit. Everything else is built only from what existed before the first of them: the code is checked out at the last commit before that moment (SonarQube 2024-07-29, Flink 2024-08-26), and the history keeps only the tasks and commits dated earlier (9 579 and 16 868 past tasks). No commit of a test task is an ancestor of the cut. The gold set of a test task is the set of files it changed that already existed at the cut (81 % of the gold files of SonarQube, 76 % of Flink); 194 and 187 tasks have at least one such file. A module is the first segment of a path, as in our earlier work. A time cut, rather than a random split, is required because the translator reads the code: with a random split it would see the result of a test task in the code.

**Queries.** The original query O is the task's title and the first 800 characters of its cleaned description. Six degraded versions imitate a person who does not know the project's vocabulary; none of them is a real newcomer's query.

1. *O − terms*: O with the project's terms removed, without a model. A token is removed if it looks like code (CamelCase, an underscore, a dotted or file name, an issue key) or contains a word that the code defines and that fewer than 2 % of past tasks use. Function words stay.
2. *Title only*: the title alone, a natural short query.
3. *General words*: qwen3.6 (35B, 3B active) rewrites the title and the description separately so that "a person who has never seen this software product could have written them", replacing product-specific terms with general words.
4. *Simple words*: granite4.2 (3B) "retells the issue in simple words", with no rules.
5. *Wrong synonyms*: ministral-3 (3B) and llama3.1 (8B, 4-bit) rewrite the text "the way a person who confuses the terms would write it", replacing every technical term with "a different word with a related but not the same meaning" (two variants).

The models ran locally (Ollama, temperature 0.2, one run each). The two wrong-synonym models fit entirely into 6 GB of video memory.

**Translator.** The project vocabulary, the translator and the concept list are built once from the code at the cut and the past tasks, with no external data:

- *vocabulary*: words of past task titles that are also path words or parts of identifiers defined in the code (a static index of the identifiers defined in each file), covering at least 2 files and at most 30 % of the files; concepts are chosen greedily so that together they explain the files changed by past tasks (facility location by the Dice coefficient), at most 400 concepts;
- *translator*: a word2vec CBOW model trained on the project's files and on documents that join a past task's words with the characteristic words of the files it changed; for a query, each word is masked in turn and guessed from the others, and the ten best guesses among the code's own words are kept;
- *concepts for a query*: the 30 past tasks nearest to the query by BM25 vote for concepts by similarity × Dice; the three best concepts are added to the words, and their files, ranked by the votes, form the concept list (at most 50 files).

All parameters were set on another project (SQLFluff) and not tuned for SonarQube or Flink. On both projects the vocabulary reached the 400-concept cap; its concepts reach 47 % of SonarQube's files and 25 % of Flink's.

**Controls.** The translator's words (B) are compared with three other word sets of the same size: RM3 feedback terms (the relevance model over the 10 best past tasks for the degraded query) [2, 18]; random concepts of the same vocabulary (RND), which control for adding any project words; and the oracle (ORC), the project terms of O that the degraded query lost, which is the ceiling of a perfect translator.

**Retrievers.** Three retrievers that use no tool of ours other than the translator:

1. *History BM25*: BM25 [19] over past tasks; a file is scored by the sum, over the 50 best past tasks that changed it, of the task's score divided by the number of files the task changed (BugLocator's similar-report score [11]);
2. *Semantic fingerprints*: the mean embedding of the past tasks that changed a file (all past tasks) or a module (the last 1 000), with bge-large and granite-embedding-30m, ranked by cosine;
3. *Code BM25*: BM25 over the files of the code at the cut, each file represented by its path words and the identifier-split words of its text.

We also fuse the three with reciprocal rank fusion (RRF, k = 60) [20].

**Weighting.** An added word is not a word of the user. Each added word therefore weighs W of one query word: in BM25 its term weight is W, and for the fingerprints the query vector is the normalized sum of the base embedding weighted by its number of terms and the embedding of the added words weighted by W times their number. We report W = 0.3. The whole grid W ∈ {0.1, 0.2, 0.3, 0.5, 1} was computed, and no weight was selected on the test tasks. Appending the words unweighted (W = 1) costs precision even on the original query.

**Measures.** File and module level: average precision over the top 100 (MAP), and also MRR, P@K and R@K as in our earlier work. Differences are paired over tasks (Wilcoxon signed-rank test; better / worse counts). Two word-level measures do not depend on any retriever: *recall of lost terms*, the share of the oracle's terms that the added words contain; and *new code words*, the number of added words that are rare words (used by fewer than 2 % of past tasks) of the files the task changed — their path words and the identifiers they define — and are not in the degraded query. Common path words (such as the product's name) are excluded; otherwise any project word would score.

## Results

**How much a degraded query loses.** Table 1 gives file-level MAP without any added words.

*Table 1. File-level MAP of each query (history BM25 / fingerprints with bge-large / code BM25) and the number of project terms of O it lost.*

| query | SonarQube | Flink | lost terms per query (S / F) |
|---|---|---|---|
| original O | 0.305 / 0.256 / 0.147 | 0.118 / 0.130 / 0.177 | 0 / 0 |
| O − terms | 0.283 / 0.208 / 0.067 | 0.066 / 0.060 / 0.032 | 7.2 / 6.8 |
| title only | 0.294 / 0.225 / 0.107 | 0.115 / 0.131 / 0.188 | 6.4 / 6.8 |
| general words | 0.291 / 0.236 / 0.088 | 0.086 / 0.079 / 0.039 | 3.8 / 4.3 |
| simple words | 0.312 / 0.236 / 0.121 | 0.116 / 0.141 / 0.142 | 3.5 / 4.3 |
| wrong synonyms (3B) | 0.213 / 0.170 / 0.049 | 0.041 / 0.047 / 0.013 | 6.0 / 5.7 |
| wrong synonyms (8B) | 0.219 / 0.217 / 0.058 | 0.052 / 0.065 / 0.035 | 4.4 / 3.9 |

Retelling in simple words loses almost nothing: a model that reads the project's terms keeps most of them. Removing the terms costs the code search most (SonarQube −54 %, Flink −82 %) and history BM25 least. Wrong synonyms hurt every retriever.

**The translator names the code that must change.** Table 2 measures the added words themselves.

*Table 2. Recall of the lost terms, and new code words per query (words of the changed files absent from the degraded query): translator (B) / RM3 / random concepts. p: Wilcoxon, B vs RM3 on new code words.*

| query | recall, SonarQube | recall, Flink | new code words, SonarQube | p | new code words, Flink | p |
|---|---|---|---|---|---|---|
| O − terms | 0.107 / 0.110 / 0.015 | 0.102 / 0.108 / 0.008 | **0.69** / 0.30 / 0.26 | 2·10⁻⁶ | **0.91** / 0.40 / 0.25 | 10⁻⁹ |
| title only | **0.113** / 0.069 / 0.006 | 0.045 / 0.044 / 0.003 | **0.95** / 0.36 / 0.29 | 7·10⁻¹³ | **1.35** / 0.43 / 0.21 | 9·10⁻¹⁷ |
| general words | 0.131 / 0.105 / 0.008 | 0.089 / 0.076 / 0.008 | **0.67** / 0.34 / 0.24 | 2·10⁻⁵ | **0.61** / 0.39 / 0.30 | 5·10⁻⁴ |
| simple words | **0.072** / 0.036 / 0.003 | **0.148** / 0.085 / 0.001 | **0.88** / 0.33 / 0.24 | 3·10⁻⁹ | **1.24** / 0.46 / 0.26 | 2·10⁻¹³ |
| wrong synonyms (3B) | 0.025 / 0.035 / 0.006 | 0.033 / 0.022 / 0.004 | 0.28 / 0.26 / 0.29 | 0.77 | 0.32 / 0.21 / 0.27 | 0.02 |
| wrong synonyms (8B) | 0.082 / 0.082 / 0.010 | 0.076 / 0.060 / 0.001 | 0.45 / 0.31 / 0.31 | 0.05 | 0.54 / 0.35 / 0.24 | 0.01 |

The translator brings back the lost terms 10–20 times as often as random concepts and at least as often as RM3. It is better than RM3 on the title and the simple retelling (SonarQube p = 0.002 and 0.02, Flink p = 0.001 on the simple retelling). It names the words of the code that must change two to three times as often as RM3, on every realistic degraded query of both projects. The two sets differ in kind. RM3 returns the tracker's words (*project*, *issue*, *display*). The translator returns the code's: for "Move RocksDB backend to its own package" it proposes *rocksdbstatebackend*, *statebackend*, *rocksdboptions*; for a new string function ENDSWITH, *regexp*, *substring*, *trim*; for automatic provisioning of user accounts, *scim*. After wrong synonyms little is left to translate from, and on SonarQube the effect is near chance.

**Search over the code.** The translator's words help the retriever that reads the code (Table 3).

*Table 3. Code BM25, file-level MAP without → with the translator's words (W = 0.3); in brackets: tasks better / worse, Wilcoxon p; and p of B against random concepts.*

| query | SonarQube | vs RND | Flink | vs RND |
|---|---|---|---|---|
| original O | 0.147 → 0.154 (84/51, 0.001) | 6·10⁻⁴ | 0.177 → 0.192 (82/55, 0.002) | 3·10⁻⁵ |
| O − terms | 0.067 → 0.086 (84/29, 10⁻⁷) | 3·10⁻⁴ | 0.032 → 0.051 (63/30, 2·10⁻⁴) | 2·10⁻⁷ |
| title only | 0.107 → 0.118 (85/47, 0.001) | 0.08 | 0.188 → 0.206 (74/58, 0.03) | 0.004 |
| general words | 0.088 → 0.091 (75/47, 0.004) | 0.02 | 0.039 → 0.042 (n.s.) | 0.01 |
| simple words | 0.121 → 0.131 (99/40, 2·10⁻⁷) | 6·10⁻⁵ | 0.142 → 0.158 (76/61, 0.03) | 0.002 |
| wrong synonyms (3B) | 0.049 → 0.055 (75/32, 10⁻⁶) | 0.004 | 0.013 → 0.014 (n.s.) | n.s. |
| wrong synonyms (8B) | 0.058 → 0.064 (77/37, 7·10⁻⁵) | n.s. | 0.035 → 0.042 (n.s.) | 0.02 |

The gain is significant on every query of SonarQube and on the original, term-removed, title-only and simply retold queries of Flink. It is above that of random concepts and at the level of RM3 (no significant difference, except Flink's original query, where the translator is better: +0.015, p = 0.044). RM3, however, needs a retrieval run over the past tasks for every query; the translator needs only its index. The direction is the same for W from 0.1 to 0.5; appended unweighted (W = 1), the words lose most of the gain. The concept list fused with code BM25 by RRF also helps (SonarQube, O − terms: 0.067 → 0.124).

**Search over the history.** For history BM25 and the fingerprints, the translator's words do not help. In BM25 the differences stay within ±0.01 for every weight and query. For the fingerprints the small significant gains (for example Flink, original query, granite-embedding: 0.138 → 0.155, p < 0.001) are matched by RM3, and on SonarQube even by random concepts: adding any project words moves an embedded query toward the project as a whole. The same holds for the fusion of the three retrievers. Whether the words go to every retriever or only to the code search, and whether the concept list is added as a fourth list, no file-level gain is significant (several losses are). On SonarQube the fusion itself (0.303) does not exceed history BM25 alone (0.305).

**Concepts for modules.** At module level the concept list is a useful independent list (Table 4).

*Table 4. Module-level MAP: fingerprints (bge-large) alone → fused with the concept list by RRF. All differences p < 0.05 unless marked.*

| query | SonarQube | Flink |
|---|---|---|
| original O | 0.737 → 0.829 | 0.515 → 0.619 |
| O − terms | 0.788 → 0.836 | 0.435 → 0.511 |
| title only | 0.637 → 0.829 | 0.522 → 0.633 |
| general words | 0.763 → 0.808 (p = 0.15) | 0.478 → 0.562 |
| simple words | 0.732 → 0.825 | 0.525 → 0.599 |
| wrong synonyms (3B) | 0.719 → 0.778 (p = 0.06) | 0.436 → 0.485 |
| wrong synonyms (8B) | 0.748 → 0.731 (n.s.) | 0.470 → 0.512 |

The largest gain is on the shortest query (title only, SonarQube +0.19). The picture is the same with granite-embedding. History BM25 alone remains higher at module level (SonarQube 0.910, Flink 0.692), and the concept list does not improve it.

## Discussion

The translator speaks the language of the code. Its guesses are restricted to the code's own words, and they are learned from pairs of task text and changed code. That is why its words help the search that reads the code and not the search that reads past tasks, which already speak the tracker's language. Preliminary results on another project (SQLFluff, 100 tasks, newcomer paraphrases) showed the same split: the translated words helped a search over the identifiers of the code and hardly helped a search over past tasks. RM3 is the mirror image: its words come from past tasks, so they are the tracker's words.

The vocabulary gap is hard to produce in these two projects. Their Jira tasks are written by the developers themselves, in the terms of the code, and a model that rewrites such a task keeps the terms it reads. Only removing the terms, keeping the title, or forcing wrong synonyms opened a large gap. A real newcomer may fall in between: unaware of the terms, but not choosing wrong words on purpose.

Wrong synonyms break every method, the oracle included: on Flink, adding back the exact lost terms recovers only 0.041 → 0.052. A wrong word does not only fail to match; it matches something else. A translator that works from the context of the query cannot undo it, because the context is wrong too.

For the person, the result is direct: from a vague query the system can show the code's own names for the place in question, two to three times as often as feedback from past tasks can.

## Threats to validity

- The degraded queries are produced by rules and by models. They approximate a newcomer and are not real newcomers' queries. A model may know SonarQube or Flink from public data, which makes its rewrites easier than a real newcomer's, so the loss is underestimated.
- One time window per project (July–October 2024) and one run of each model (temperature 0.2).
- The translator's parameters were set on another project and not tuned; this works against it.
- The word-level measures use the gold files: they measure the translation, they are not retrieval results. The rare-word threshold (2 % of past tasks) is the same one that defines the lost terms.
- The weight W was not chosen on the test tasks; the whole grid is reported, and the conclusions on code search hold for W from 0.1 to 0.5.
- The fingerprints use embedding models served by Ollama, which may give slightly different absolute numbers than our earlier work; all comparisons here are within one setup.

## Conclusions

We proposed project-grounded query translation: a vocabulary of project concepts and a translator, both built only from the project's own code and linked task history. On SonarQube and Apache Flink, with 200 future tasks each and six kinds of degraded query, three findings hold.

1. From a degraded query alone, the translator names the words of the code that must change two to three times as often as RM3 feedback, and it recovers the lost project terms at least as well, without a retrieval run.
2. Its words improve BM25 search over the code on every realistic degraded query in both projects, significantly more than random project words do. They do not improve search over past tasks, which already speak the tracker's language.
3. The files of the concepts it chooses, used as an additional list, improve module-level retrieval by semantic fingerprints by 0.05–0.19 MAP.

The translator is therefore a bridge to the language of the code, not of the tracker. It belongs in front of a code search, and its terms belong in front of the person. Future work: real newcomers' queries, the translator inside a code-search agent, and a fusion in which the code search is strong enough for its gain to carry through.

## References

*(full entries to be completed; numbering follows the text)*


1. Furnas, G. W., Landauer, T. K., Gomez, L. M., Dumais, S. T. The vocabulary problem in human-system communication. Communications of the ACM, 1987.
2. Carpineto, C., Romano, G. A survey of automatic query expansion in information retrieval. ACM Computing Surveys, 2012.
3. Kuzi, S., Shtok, A., Kurland, O. Query expansion using word embeddings. CIKM 2016.
4. Diaz, F., Mitra, B., Craswell, N. Query expansion with locally-trained word embeddings. ACL 2016.
5. Vulić, I., Moens, M.-F. Bilingual word embeddings from non-parallel document-aligned data applied to bilingual lexicon induction. ACL 2015.
6. Haiduc, S. et al. Automatic query reformulations for text retrieval in software engineering. ICSE 2013.
7. Rahman, M. M., Roy, C. K. Improving IR-based bug localization with context-aware query reformulation. ESEC/FSE 2018.
8. Rahman, M. M., Roy, C. K. A systematic review of automated query reformulations in source code search. ACM TOSEM, 2023.
9. Chen, C., Xing, Z., Wang, X. Unsupervised software-specific morphological forms inference from informal discussions. ICSE 2017.
10. Ye, X., Shen, H., Ma, X., Bunescu, R., Liu, C. From word embeddings to document similarities for improved information retrieval in software engineering. ICSE 2016.
11. Zhou, J., Zhang, H., Lo, D. Where should the bugs be fixed? More accurate information retrieval-based bug localization based on bug reports. ICSE 2012.
12. Gandhi, S., Gao, L., Callan, J. Repository-level code search with neural retrieval methods. arXiv:2502.07067, 2025.
13. Biggerstaff, T. J., Mitbander, B. G., Webster, D. The concept assignment problem in program understanding. ICSE 1993.
14. Dit, B., Revelle, M., Gethers, M., Poshyvanyk, D. Feature location in source code: a taxonomy and survey. Journal of Software: Evolution and Process, 2013.
15. Arora, C., Sabetzadeh, M., Briand, L., Zimmer, F. Automated extraction and clustering of requirements glossary terms. IEEE TSE, 2017.
16. Caumartin, G., Melo, G. Reformulate, retrieve, localize: agents for repository-level bug localization. BoatSE 2026 (arXiv:2512.07022).
17. Al Mamun, M. A., Uddin, G. BLAgent: agentic RAG for file-level bug localization. ACM TOSEM, 2026 (arXiv:2605.17965).
18. Lavrenko, V., Croft, W. B. Relevance-based language models. SIGIR 2001.
19. Robertson, S., Zaragoza, H. The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval, 2009.
20. Cormack, G. V., Clarke, C. L. A., Büttcher, S. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. SIGIR 2009.
