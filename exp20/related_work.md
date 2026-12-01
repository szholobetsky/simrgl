# exp20 — related work found (2026-11-30, web search; abstracts / bibliographic records unless marked "read")

What the term-restoration paper (README §7.7) must cite and what it must not claim as new.

## Already done by others

| what we do | prior work | how close |
|---|---|---|
| RM1 / RM3 feedback words | Lavrenko & Croft, Relevance-Based Language Models, SIGIR 2001, 120–127 (**read**: AP, TREC title queries 101–150: average precision 0.2021 → 0.2617, +29.5 %, p 0.0017; 151–200: 0.2878 → 0.3182, +10.6 %, p 0.097 n.s.; vs Ponte's expansion better on one set, worse on the other; Table 1 shows the model's words, not scored). RM3 = the interpolation with the query: Abdul-Jaleel et al., UMass at TREC 2004 (not read) | the competitor |
| degrading queries on purpose to evaluate expansion | **Custis & Al-Kofahi, A new approach for evaluating query expansion: query-document term mismatch, SIGIR 2007, 575–582, doi 10.1145/1277741.1277840** — queries degraded by removing terms, expansion measured across mismatch levels (abstract only) | **close to our method**: they remove terms and measure retrieval; we remove / substitute terms and measure the terms brought back |
| term-level judgement of expansion terms | NTCIR-5 WEB Query Term Expansion subtask (Yoshioka) — expansion terms judged by documents holding the expansion term but lacking an original term | a per-term measure, retrieval-based |
| combining expansion terms of several methods by rank aggregation | **Singh & Sharan 2015** (Hindawi, doi 10.1155/2015/568197): Borda count over the term lists of IG, co-occurrence, KLD, RSV (all from the same feedback documents) + word2vec filter; 2017 follow-up (IJCIS 10(1) 34–55) + genetic selection; Pérez-Agüera & Araujo 2008, Comparing and Combining Methods for Automatic Query Expansion (arXiv 0804.2057): a simple combination beats each method | **V3's mechanism is not new** (vote / rank fusion of expansion terms) |
| vote fusion of ranked lists | Fox & Shaw, Combination of multiple searches, TREC-2 1994 (CombSUM / CombMNZ); Cormack et al. 2009 RRF | the fusion rule itself |
| word embeddings trained on software-engineering text to bridge natural language and code | Ye, Shen, Ma, Bunescu, Liu, From word embeddings to document similarities for improved IR in software engineering, ICSE 2016, 404–415 (API docs, tutorials; bug localization) | close to D-masks' idea (a model of the project's language), different corpus (docs, not code + task / changed-file bags) |
| query reformulation for bug localization / concept location | Sisman & Kak, MSR 2013 (term proximity, PRF; > 4 000 queries, 2 projects); Rahman & Roy: QUICKAR (ASE 2016, Stack Overflow), ACER (camel-case entities, co-occurrence), BLIZZARD (report quality → reformulation), systematic review TOSEM 2023 (arXiv 2108.09646) | the SE field our paper belongs to; they measure retrieval |
| embedding-based query expansion | Kuzi, Shtok, Kurland CIKM 2016; Roy et al. 2016; Diaz, Mitra, Craswell ACL 2016 (locally trained); Zamani & Croft 2016 | E1 / E2 / E3 family |

## The project word model (D-masks; in the paper: **masked-word expansion, MWE**) — predecessors (checked 2026-11-30)

What it is: a word2vec CBOW model trained on the project's code (100-word chunks) and on issue–change
bags (an issue's words + the 30 most characteristic tf-idf words of a file it changed, shuffled,
twice); each query word is hidden in turn, the others predict it through the CBOW output layer, the
scores are summed, only words the code knows and the query lacks are kept.

| what | prior work | checked |
|---|---|---|
| CBOW itself | Mikolov, Chen, Corrado, Dean, Efficient estimation of word representations in vector space, ICLR Workshop 2013 | known |
| word2vec query expansion (kNN of the query terms) | Roy, Paul, Mitra, Garain, Using word embeddings for automatic query expansion, Neu-IR @ SIGIR 2016, arXiv 1606.07608 — **significant gain over the baseline but below RM3**; Kuzi, Shtok, Kurland, Query expansion using word embeddings, CIKM 2016 | yes |
| embeddings trained on the target corpus beat global ones | **Diaz, Mitra, Craswell, Query expansion with locally-trained word embeddings, ACL 2016, 367–377, doi 10.18653/v1/P16-1035** — the closest: a corpus- / query-specific model | yes |
| hiding each query word and predicting it (masked LM) to expand | **Dibia, NeuralQA: a usable library for question answering (contextual query expansion + BERT) on large datasets, arXiv 2007.15211 (2020; EMNLP demo — venue to confirm)** — each query token masked in turn, BERT's top-n predictions added. **The masking mechanism is not ours**; ours: a static CBOW of the project instead of a general BERT, and the code-vocabulary filter | yes (abstract-level) |
| contextual embeddings for PRF expansion | Naseri, Dalton, Yates, Allan, CEQE: Contextualized embeddings for query expansion, ECIR 2021, doi 10.1007/978-3-030-72113-8_31 — PRF + BERT vectors, **no masking** (cite only for contextual expansion, i.e. near our E3) | yes |
| embeddings bridging natural language and code; documents mixing text and code | Ye, Shen, Ma, Bunescu, Liu, ICSE 2016, 404–415 (API docs, tutorials) | yes |
| unsupervised embeddings trained on a code corpus for code search | Sachdev, Li, Luan, Kim, Sen, Chandra, Retrieval on source code: a neural code search, MAPL @ PLDI 2018, 31–41 | yes |
| a joint space of descriptions and code (supervised) | Gu, Zhang, Kim, Deep code search, ICSE 2018 | known; related only |

What MWE may claim (still to check): the training corpus that ties an issue's words to the
characteristic words of the files it changed (the change history, not documentation) and the
masked prediction with a static project model restricted to the code's words.

## Not found (weak evidence: a few searches, not a survey)

- An automatically chosen controlled vocabulary of a project's concept names from its change history
  (boyan's names: facility location by Dice over past tasks' files).
- Fusion of expanders of **different kinds** — the tracker's statistics (RM3), a model of the code and
  the tasks (D-masks), a general model of the world (E3) — and the finding that their **agreement
  predicts a project term** (precision 1 / 2 / 3 votes: 1.4 % / 12.9 % / 25.5 %, sonar substitution).
  Singh & Sharan fuse methods that read the same feedback documents.
- Restoration measured as **terms brought back**, a term defined as a word that encodes a place in
  the code, and the degradation as a controlled substitution (synonym / generic word / description).

## To check before the paper claims novelty

- The full text of Custis & Al-Kofahi 2007 (how they degrade, whether they score terms).
- Rahman & Roy's TOSEM review: any reformulation that fuses several term sources by agreement.
- "query term prediction" / "missing term" work (e.g. Zhao's CMU thesis, Modeling and Solving Term
  Mismatch for Full-Text Retrieval — predicts P(term | relevant), a term-level view of mismatch).
