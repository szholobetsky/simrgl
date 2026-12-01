# exp17.5 — the smallest vocabulary: names from the files and Jira that explain the tasks

**Question** (the author's, 2026-11-04): the goal is not a pretty tree of files but the smallest conceptual
structure of the project — names whose layers point most unambiguously to its files and modules; the
user's language is ignored here (it is translated to this vocabulary later): **everything is built from the
files and from the tasks (Jira)**. Nested layers (node1 / node1.4 / node1.4.2 — the path jev would be asked
along) are wanted, flat ones may be tried.

**Idea.** A good vocabulary explains the tasks briefly: the files of a task are described by one name that
covers them and little else (minimum description length over the history). Measured on the future.

## Method (`vocab.py`, ~15 s)

- a **name** = a word + the files it points to: `path` (files whose path holds the word), `code` (files defining the
  name or a part of it, svitovyd map), `jira` (files changed by ≥ 2 past tasks whose title holds it); names over 30 %
  of the files dropped;
- a name explains a task by the **Dice coefficient** (= F1) of their file sets; a vocabulary by its best name;
- **greedy facility location** on the 4 065 past tasks (exp16.5's cut, ≤ 40 files): each step adds the name raising
  the sum of the tasks' best Dice most (submodular — the greedy choice is within 1 − 1/e of the best);
- measured on the **100 future tasks** (exp16.5), against every folder, every node of the change tree (v2, exp17.1) and
  of the band tree (v3.1, exp17.2) taken as names;
- layers: **nested** (parent = the smallest broader name holding ≥ 80 % of the files) and **flat** (by size: broad
  > 200 files, middle 21–200, fine ≤ 20; by source);
- two modes: **all** (path / code / jira names) and **anchors** (`VOCAB_MODE=anchors`: a word that is both in past task
  titles and in the code — a path word or a defined name —, with the files the code points it to: the word the
  people and the code both use for the same thing).

## Results (`results.md`, `results_anchors.md`)

| names (future tasks) | how many | mean best Dice | tasks with Dice ≥ 0.5 | files reachable |
|---|---|---|---|---|
| every folder | 353 | 0.114 | 3 | 100 % |
| every node of the change tree (v2) | 538 | 0.201 | 3 | 100 % |
| every node of the band tree (v3.1) | 762 | 0.266 | 17 | 100 % |
| **vocabulary, all** | 400 | **0.606** | **69** | 18 % |
| **vocabulary, anchors** | 352 | 0.504 | 56 | 31 % |

How large (future tasks, anchors): 50 names 0.271 · 100 → 0.354 · 150 → 0.451 · 200 → 0.487 · 300 → 0.496 · all 1 520
candidates 0.528 — the curve flattens at ~150–200 names. (all: 100 → 0.424, 200 → 0.537, 400 → 0.606, all 4 344 → 0.671.)

- **all**: the first names are `jira:complete`, `jira:field`, `jira:enable`, `code:loaddatasegment` … — words that happen to
  label pairs of files changed together again and again; 386 of 400 are fine (≤ 20 files): the vocabulary memorises the
  recurring change pairs. Explains the future best, names the least.
- **anchors**: rule codes (`rf03`, `cv11`, `al07`, `st03`, `rf06`), grammar segments (`createfunctionstatementsegment`,
  `joinclausesegment`, `ctedefinitionsegment`), `dialect` (114 files), `workflows`, `contributing`, `respace`, `reindent` —
  names of the project's things, said both in the code and in the tracker.
- **Nested layers hardly form**: 285 (all) / 308 (anchors) roots, depth ≤ 3, a median of 1 child: the objective "one name
  explains a task" rewards fine names; a broad name (`snowflake`: the dialect file + hundreds of fixtures) explains a
  3-file task badly and is never chosen.
- **AL06**: no name of the vocabulary points to it except `anchor:eval` (85 files — every rule has an `eval`): the recent
  history did not touch AL06; a vocabulary learned from changes names what changes, not the whole system (18–31 % of the
  files are reachable).

## What it shows

1. **A vocabulary learned from the tasks explains future tasks 2–5 times better than any tree** (Dice 0.50–0.61 vs
   0.11–0.27): the project's "conceptual structure" seen by its changes is a flat set of ~150–300 fine names, not a tree
   of folders or clusters. This is the leaf layer the author asked for — names that point unambiguously to files.
2. **Anchors are the names a translator can aim at**: words the code and the tracker share (rule codes, segments,
   `dialect`, `reindent`), at a cost of ~0.1 Dice against free names.
3. **The upper layers need another objective.** Facility location with one name per task never picks a broad name; a
   nested structure needs a task explained by a *path* of names (broad + fine: `snowflake / createfunctionstatementsegment`)
   — a hierarchical description length: a broad name pays for itself when many fine names share it.
4. **Coverage**: names for what does not change (stable rules like AL06, most fixtures) must come from the code alone —
   the band / identity names of exp17.2 — so the full vocabulary = learned fine names (what changes) + declared names
   (what exists).

## Next

- Hierarchical description length: explain a task by the cheapest path of names (a broad name + a fine one); a broad
  name chosen when it shortens many paths — this is where the nested layers (and jev's path) should come from.
- Close the coverage with declared names (bands) for files no task names.
- Then the translator's target: the user's words → the anchors (exp16 methods), measured on the 14 plain-language tasks.
