UDC 004.416.6

# PROJECT-GROUNDED QUERY TRANSLATION: BRIDGING THE VOCABULARY GAP BETWEEN A NEWCOMER AND A SOFTWARE PROJECT

Oleg Andriichuk¹, Stanislav Zholobetskyi²

Institute for Information Recording of the National Academy of Sciences of Ukraine, Kyiv, Ukraine

*Draft v4, 2026-11-27. No numbers and no final methodology yet: these will be added after the evaluation (section "Planned evaluation").*

Task-to-code retrieval systems learn from a project's history and depend heavily on the surface form of words. A query finds the right modules when it uses the words of past tasks and of the code. A person who does not know the project's terminology asks in other words, and the system loses relevant results. We propose project-grounded query translation. It is built from the project's own code and issue tracker, with no external knowledge source. It translates a query from the user's vocabulary into the vocabulary of the project, and it shows the user the project's own terms for what they asked about. We argue that each building block of the approach is known and already implemented elsewhere. What is new is the source of the knowledge (the project's own linked history of tasks and code) and the kind of query the system is built for (a query from someone outside the project).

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

## Planned evaluation

The check we can perform at this stage is narrow and honest. We take queries that are deliberately poor, written without the project's vocabulary. We translate them into the project's language and pass them to the existing semantic fingerprinting system from our earlier work, on the same datasets. We then compare MAP, MRR and Recall@K in three conditions: the original task, the poor query, and the translated poor query. The questions are how much the poor query loses and how much of that loss the translation recovers.

## Conclusions

To be written after the evaluation.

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
