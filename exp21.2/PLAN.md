# exp21.2 — метод, зафіксований до запуску на SonarQube і Flink (записано 2026-12-16)

**Method ("map + text")**: equal RRF (k = 60) of three lists of 50 files each — `svitovyd search`, `svitovyd find`
(both over the map, rules:3) and BM25 (k1 1.2, b 0.75) over the full text with names split. Exactly the
"dvozir + BM25 split" of exp21.1. No weight, threshold or stop list is changed for these projects.

**Data**: exp20's 200 latest tasks of each project, the code just before them (`C:\Projects\Data\exp20\<p>\repo`),
gold = the changed files that are on the map (the same files for every method). One run.

**Texts of a task**: title; title + first 60 words of the description; the same rewritten in general words by
qwen3.6:35b (good rewrite) and by ministral-3:3b (a poor one, as it came) — exp20's files, title + 60 words.

**Main question**: does map + text find a right file in the top 10 more often than BM25 (names split) alone?
One value per task = in how many of its four texts a right file is found; two-sided sign test, each project apart.
- better with p < 0.05 on both projects -> the thesis holds;
- on one only -> partly, said so; on none -> no paper with this thesis, and the README says so.

**Also reported, whatever comes out**: each method alone, dvozir (the map's two searches) vs BM25, gold files in the top 10,
MRR, the worst gap to the best; and the time: building the map / the BM25 index, loading, one query.
