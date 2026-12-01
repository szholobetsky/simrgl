# exp17.11 — group names that expand ("postgres" → psql, pgvector, postgis, …)

**Question.** boyan's vocabulary names what changes together (exp17.5). Narrow names (psql, pgvector,
postgis) win the greedy choice; a broad word such as postgres (374 files) never does, because its Dice with a
4-file task is about 0.02. A person who does not know which narrow name applies writes the broad word. Would
boyan answer better if a query naming such a group were read as if it listed the group's names? Tested
outside the package first (`groups.py`, exp16.5's cut, the past only), before deciding whether boyan should
do it.

**A group** is a candidate the greedy choice did not take that:
- holds whole chosen names: ≥ 80 % of each name's files lie inside it, and there are ≥ 2 such names;
- is used by past task titles (≥ 5);
- (step 1b) is a folder's name.

**Ways to use a group named in the query** (boyan's own list of files):
- **B0**: boyan as it is.
- **G1**: the group's names appended to the query, literally "as if listed"; this also changes the neighbour tasks.
- **G2**: the three names chosen only among the group's names (the group as a filter).
- **G3**: B0's three names plus the group's two best names, by the same neighbour votes.

## Step 1 — boyan's own list, no live run (`step1_*.md`, `step1_*.jsonl`)

**1a, any word** (155 groups): `fix`, `table`, `query`, `create` become groups of unrelated names; nearly every
query names one (100 / 86 / 99). G3 best, but small: newcomer 60 → 65, qwen 72 → 76 (top 10).

**1b, folder names only** (34 groups): snowflake (17 names), postgres (9), tsql (22), bigquery, dbt, oracle,
redshift, sparksql, databricks, jinja, rules (64), templater, parser, cli, lexer, reflow, …

Gold files in boyan's list, top 10 / top 50, on the queries naming a group:

| queries | n | B0 | G1 | G2 | G3 |
|---|---|---|---|---|---|
| tasks as written | 95 | 103 / 106 | 103 / 106 | 82 / 84 | **104 / 119** |
| Claude's paraphrases | 45 | 37 / 37 | 36 / 39 | 33 / 37 | **41 / 46** |
| qwen's paraphrases | 53 | 45 / 46 | 50 / 51 | 34 / 37 | **53 / 58** |

Per query vs B0, top 10, better / worse: G3 5 / 4, 5 / 2, **8 / 1 (p = 0.04)**; G2 worse everywhere
(8 / 13, 5 / 8, 7 / 13); G1 even.

## What step 1 shows

1. **A group helps when it adds to the names, not when it replaces them.** G3 (+ the group's two best names)
   gains on every kind of query, most on the paraphrases and in the top 50. G2 (choose only inside the group)
   loses: the right file often sits in a name outside the group (the rule, the parser), and a filter drops it.
2. **Groups must be the project's own proper names.** Any-word groups (`fix`, `table`) are noise; folder
   names (dialects, `templater`, `parser`, `reflow`) are the real ones.
3. This is boyan's list alone; step 2 checks magura's fusion.

## Step 2 — in magura's fusion (`step2.py`, `step2.md`, `step2.jsonl`; 190 live triangulations, 10 min)

The queries where G3 changed boyan's list (94 / 45 / 51). The query + exp17.9's D-masks words, boyan's G3 list
as the fifth source; against exp17.9's bm25 run (B0) and plain magura (A). The dot-path filter of 2026-11-05
is switched off in this run, because exp17.9 ran before it.

Gold files in the fused top 10 · tasks with ≥ 1:

| queries | n | A | B0 | G3 |
|---|---|---|---|---|
| tasks as written | 94 | 127 · 86 | 140 · 86 | 141 · 87 |
| Claude's paraphrases | 45 | 67 · 45 | 69 · 44 | 66 · 45 |
| qwen's paraphrases | 51 | 63 · 44 | 71 · 45 | 70 · 45 |

G3 vs B0, better / worse: 4 / 3, 1 / 3, 2 / 3. Nothing.

## What it shows

1. **The gain of step 1 does not reach the fusion.** boyan's own list gets better with the group's names
   (qwen 45 → 53, p = 0.04), but magura's top 10 does not move (+1, −3, −1).
2. The other sources already read the group word. simargl and gamayun learned "postgres" from 242 task
   titles, and svitovyd finds it in the identifiers. So the files the group adds to boyan's list are already in
   the fusion (as in the hand-made example, `scratchpad/postgres_query.py`: the word alone brought
   `dialect_postgres.py` and its fixtures in through simargl / gamayun / svitovyd).
3. **For the product:** group names are worth having for people (the map's top level, nesting in the bubbles,
   "postgres = psql, pgvector, postgis…" in boyan's answer), not for search. Build them as folder-name groups
   (step 1b) and show them; do not change the names boyan gives magura.

## Aside — what a paraphrase loses that no translator brings back (`paraphrase_loss.py`, `paraphrase_loss.md`)

A "pointer" = a word of the developers' text that points to the gold files: a path word of a gold file or a part
of a name a gold file defines. Of 1 633 pointers in the 100 developers' texts:
- the newcomer paraphrases kept 14 %, boyan's D-masks words and names brought back 5 %, and 82 % were lost;
- qwen's paraphrases kept 25 %, 4 % came back, and 71 % were lost.

**What is lost.**
1. **The project's conventions, not its meaning.** The most often lost pointers are `test` 71, `fixtures` 62,
   `dialect` 52, `dialects` 40, `sqlfluff` 34, `segment` 33, `statement` 30, `grammar` 22. A developer writes
   where the change goes (a dialect's grammar segment and its test fixtures); a newcomer describes what goes
   wrong. No word of the query maps to them: they come from knowing how a change of this kind is made (the
   "vertical slice", exp16.5 / RUBRICATOR).
2. **The project's terms said in everyday words.** «text sorting rule» = COLLATE, «marked as required» = NOT
   NULL, «nested record type» = struct, «database flavour» = dialect, «pushed in» = indent, «the fast native
   reader» = the Rust parser (sqlfluffrs), «TLS library» = rustls. The D-masks model knows 99 % of the
   newcomer's words, but in the project's sense: `flavour` → pathlib (PurePosixPath), `pushed` → T-SQL batch
   segments, `native` → `get_native_ast`, `sorting` → noise (Dutch test strings). The model is good inside the
   project's language (`collate` → collation_reference, `struct` → struct_type_schema, `indent` → indents); the
   bridge from everyday English is not in the project's texts. It needs general knowledge: a general
   embedding model (simargl), a glossary written in plain words (docs), or an LLM.
3. **Nothing to recover.** About ten of qwen's paraphrases copied the prompt's example («The checker cannot read
   my query. The automatic fix breaks the file.»). A long description compressed into one sentence also drops
   its details (the list of config keys in 8580).
