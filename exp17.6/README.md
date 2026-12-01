# exp17.6 — end to end: a query → a name of the project's vocabulary → files; the vocabulary as magura's fifth source

**Question** (the author's, 2026-11-04): exp17.5 showed the vocabulary can *describe* a task (an oracle). Can a
name be *chosen from the query*, do its files help, and how much does the vocabulary add to magura as a fifth
source — on queries from three sources (the developers' tasks, a newcomer's paraphrases by Claude, by qwen 3B)?
Plan, expectations and threats: `PLAN.md`.

**Method** (`e2e.py`, 29 min on the CPU): exp16.5's cut and indexes; the vocabulary = exp17.5's anchors (352 names,
built from the files and Jira only). Translator: the query → simargl task search → the 30 nearest past tasks →
each name scored Σ similarity × Dice(name's files, the neighbour's files); top-1 / top-3. A name's files ranked by
how many neighbours changed them. Fifth source: magura `triangulate` live with a fourth list `vocab` (the top-3
names' files) in its RRF. Gold here = every file the task changed (incl. new files), so the oracle is 0.427, not
exp17.5's 0.504 (files existing at the cut only).

## Results (`results.md`, `tasks.jsonl`)

**1. Translation** — the chosen name against the oracle:

| queries | Dice top-1 | best of top-3 | oracle (ceiling) | oracle's name chosen top-1 / in top-3 |
|---|---|---|---|---|
| tasks as written | 0.218 | 0.269 | 0.427 | **45** / 59 |
| Claude's paraphrases | 0.176 | 0.221 | 0.427 | 38 / 50 |
| qwen's paraphrases | 0.149 | 0.191 | 0.427 | 31 / 44 |

**2–3. Files** — gold files in the top 10 · tasks with ≥ 1 · mean recall@10:

| queries | plain magura | top name's files | top-3 names' files | **magura + vocab** | vocab vs plain: better / worse |
|---|---|---|---|---|---|
| tasks as written | 141 · 90 · 0.372 | 79 · 64 · 0.208 | 97 · 69 · 0.260 | **142 · 90 · 0.391** | 6 / 5 (p = 1.0) |
| Claude's paraphrases | 119 · 83 · 0.318 | 68 · 54 · 0.164 | 87 · 61 · 0.224 | **130 · 83 · 0.338** | **8 / 1 (p = 0.04)** |
| qwen's paraphrases | 94 · 63 · 0.252 | 54 · 48 · 0.146 | 78 · 56 · 0.214 | **105 · 66 · 0.287** | 10 / 3 (p = 0.09) |

## What it shows

1. **The query can be translated into the vocabulary**: the oracle's own name is chosen first for 45 of the developers'
   tasks, 38 of the newcomer's and 31 of qwen's paraphrases (of 352 names) — with no user language in the translator's
   making (it reads only past tasks and their files). Half of the ceiling is lost on understanding the query (Dice 0.22
   of 0.43).
2. **The names' files alone are below magura** (79–97 vs 141): one name holds part of a task; the vocabulary is a
   description, not a search engine.
3. **As a fifth source the vocabulary helps exactly where magura is weak**: on the newcomer's paraphrases +11 gold
   files (119 → 130; 8 tasks better, 1 worse, p = 0.04), on qwen's +11 (94 → 105; 10 / 3, p = 0.09); on the developers'
   tasks no change (141 → 142, 6 / 5). It never hurts much (worse in 1–5 tasks).
4. Against exp16.5's D-masks translation on the same paraphrases (119 → 136): the word translator gained more; the two
   act differently (more query words for svitovyd vs a list of named files) and can be combined.

## Next

- Both at once: D-masks words + the vocab source; and the vocab source with the top-1 name only (less noise).
- The translator's misses: tasks where the oracle's name was not in the top 3 — what kind (new files, cross-module).
- Pairs only where the two names co-occur in Jira titles (exp17.7); names for fixtures through co-change (the vertical slice).
