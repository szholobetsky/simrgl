# exp17.7 — the ceiling for pairs of names (oracle)

**Question** (the author's, 2026-11-04): exp17.5's oracle describes a task by one name. A task may be better
described by two — "a rule forbidding a symbol in names" = alias ∩ special characters (a combination of two
concepts: the intersection of their files), or a task touching two parts (the union). Before building a
translator for pairs: how much could a second name add at best?

**Method** (`pairs.py`, seconds): for each of the 100 future tasks (exp16.5), the task's real files that existed
at the cut; the best single name, the best union and the best intersection of two names of exp17.5's vocabularies
(anchors 352, all 400), by Dice with those files. An oracle (the files are known) — the ceiling, not what a
translator can find from the query.

## Results (`results.md`)

| anchors (352) | mean Dice | tasks ≥ 0.5 | tasks beating one name by ≥ 0.1 |
|---|---|---|---|
| one name | 0.504 | 56 | |
| two names, union (∪) | 0.522 | 62 | 9 |
| two names, intersection (∩) | 0.569 | 63 | 50 |
| the best of the three per task | 0.657 | 76 | |

(all names, 400: one 0.606 · ∪ 0.619 · ∩ 0.633 · best of three 0.735.)

By task size (anchors), one / ∪ / ∩: 1 file (31 tasks) 0.52 / 0.52 / **0.80**; 2–3 files (42) 0.56 / 0.58 / 0.56;
4–10 files (21) 0.38 / 0.43 / 0.36; > 10 files (6) 0.44 / 0.46 / 0.15.

## What it shows

1. **The union barely helps** (+0.02; 9 tasks): the second half of a vertical slice (the fixtures) has no name —
   the anchors point at code files.
2. **The intersection's gain is mostly a fingerprint, not a concept.** It is concentrated in one-file tasks
   (0.52 → 0.80): with 352 names almost any single file can be cut out by two names that happen to occur in it,
   and the oracle, knowing the file, finds such a pair. Some pairs are concepts — `stage ∩ define` (Snowflake
   DEFINE STAGE), `rebreak ∩ indents` (LT05 and reflow), `plugin ∩ quality` (the diff-quality plugin) — others are
   coincidences: `mask ∩ expectation` for "Databricks DROP MATERIALIZED VIEW", `createfunctionstatementsegment ∩
   comprehension` for "DuckDB CHECKPOINT". A translator cannot guess a coincidence from the query.
3. **So: one name first.** A pair is worth building only with a meaning condition — the two names occur together in
   past task titles (people talk about that combination); then the intersection is the nested layer (a broad +
   a fine name) rather than a fingerprint. The union needs names for the parts that have none (fixtures, docs).

## Next

- Pairs restricted to names co-occurring in Jira titles: the ceiling again, then a translator for them.
- Names for the uncovered parts (declared / band names: fixtures by dialect, docs), then the union again.
