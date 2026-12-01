# exp16.1 — the role of the bedding: a small model plans a change in sqlfluff with and without context

**Question.** The planning agent (`/plan`, 1bcoder `planning.txt`) is given a concrete change in a real
project. Does a small model (2–3B) plan it from the code — or from its imagination? And what changes when
a few commands put the project in front of it first (the *bedding*, `concepts/CONTEXT_BEDDING.md`)?

**Project.** sqlfluff 4.4.0 (commit a776b314e), a fresh local clone in `%TEMP%\exp16_plan\sqlfluff` with
its `.simargl`, `.gamayun`, `.svitovyd` indexes; the original is never touched.

**Tasks** (`scripts/`):

- **hard** — AL06 (`aliasing.length`) has no default alias limit (`max_alias_length = None`); plan making
  the default 15: where the default is set and described, which tests and fixtures cover AL06, what else
  depends on it (the rule's docstring, the docs, other rules' fixtures); every file to change, how to check.
- **easy** — plan a new test case for AL06: an alias longer than 15 characters must fail with
  `max_alias_length: 15`; the cases are in `test/fixtures/rules/std_rule_cases/AL06.yml` (path given).

**Gold** (read from the clone by hand) — what a plan of the hard task should find:

| # | link | where |
|---|---|---|
| 1 | the default | `src/sqlfluff/core/default_config.cfg:436` — `max_alias_length = None` |
| 2 | its description | `src/sqlfluff/rules/aliasing/__init__.py:40` — `"max_alias_length": {"validation": range(1000), "definition": …}` |
| 3 | the rule | `src/sqlfluff/rules/aliasing/AL06.py` — `config_keywords`, the check `> self.max_alias_length` (line 107) |
| 4 | the fixture | `test/fixtures/rules/std_rule_cases/AL06.yml` — `test_pass_no_config` now runs with a limit of 15 |
| 5 | the trap in the docstring | "Best practice" uses the alias `replacement_orders` (18 characters): the rule's own good example breaks the new default |
| 6 | the docs | `docsv/configuration/index.md:127` (a config example) |
| 7 | the wider reach | AL06 is in the `core` group: other rules' fixtures with long aliases may start to fail |

Easy task, gold: the right file (given); a case in the file's own schema (`test_…:` with `fail_str:` and
`configs: rules: aliasing.length: max_alias_length: 15`, as `test_fail_alias_too_long`); the check
`python -m pytest test/rules/yaml_test_cases_test.py -k AL06`.

## Setup

- Ollama on localhost, CPU only (no GPU); `/ctx 8192`, `think false`; the qwen2.5-coder runs also
  `num_predict 1500`, `repeat_penalty 1.1` (qwen3:1.7b without them looped for 28 minutes in one reply).
- Agent `planning` (`scripts/planning.txt`): read, tree, ls, grep, find_file, search_code; 15 turns;
  the final reply (no ACTION) is the plan, saved as `plan.txt`.
- **none** — the agent starts from an empty context.
- **tree-ls-read** — the script first runs `/tree -d 1 ctx`, `/ls src/sqlfluff/rules/aliasing`,
  `/read src/sqlfluff/rules/aliasing/AL06.py`; the agent sees them (a named agent gets the main context).
- **tree-ls-read-magura** — the same three commands, then `/run magura triangulate "<the task text>" --top-n 10`
  (simargl + gamayun + svitovyd fused, plus each one's singles; its output goes into the context).
  `magura search` was the first idea, but it goes through a glossary and the clone has none
  (`git clone` does not carry `.1bcoder`) — triangulate needs only the indexes.
- One run per variant — a first look.

## Results (`runs/`, 2026-11-02)

| model | bedding | task | time | commands the agent ran | gold found |
|---|---|---|---|---|---|
| qwen3:1.7b | none | hard | 40 s | 0 (the ACTIONs were inside list items) | ~1/7; the change put in `AL06.py` |
| qwen3:1.7b | none | easy | stopped at 28 min | — | one endless reply ("## Steps … /read AL06.yml …" over and over) |
| qwen2.5-coder:3b | none | hard | 1 min 28 s | 0 | ~1.5/7: the default as a class attribute in `AL06.py`; invented fixture paths (`src/tests/fixtures/docs/AL06.sql`), invented docs path; "Why" says 15 already is the default |
| qwen2.5-coder:3b | none | easy | 38 s | 0 | the file given, never read: a new `AL06_extra_length.sql` and a **rewrite** of `AL06.yml` in an invented schema (`version: 3 / rules: - name: AL06`) — all real cases lost |
| qwen2.5-coder:3b | tree-ls-read | hard | 3 min 50 s | 0 (wrote `### Action: /ls …` as headings) | ~1.5/7, but grounded: the real class `Rule_AL06`, `config_keywords`, `groups` and docstring quoted from the read file; still the default as a class attribute (never saw `default_config.cfg`), tests in an invented `tests/sqlfluff/rules/aliasing`, the docstring read as "describing the limit 15" — the trap not seen |
| qwen2.5-coder:3b | tree-ls-read | easy | 44 s | 0 | the right file, an append (not a rewrite) — but an invented case schema (`name / source / expected_results`, it never read `AL06.yml`); check `tox -e py310` |
| qwen2.5-coder:3b | tree-ls-read-magura | hard | 3 min 1 s | 0 | **~2.5/7, and the key link right**: the default goes into `default_config.cfg` (magura's #1, 3/3 sources) — with a guessed syntax (`aliasing.length.max_alias_length = 15`, the file never read); fixtures in the real `test/fixtures/rules/std_rule_cases/` with an invented case schema; docs → `README.md` (wrong); docstring copied, the trap missed; `aliasing/__init__.py` and `core` not seen |
| qwen2.5-coder:3b | tree-ls-read-magura | easy | 1 min 1 s | 0 | **worse — distracted**: "add `Rule_AL06` to `__init__.py`" (it is registered already), "introduce a new option `max_alias_length` in `default_config.cfg`" (it exists), the check "run the integration tests with `magura triangulate`"; the right target `AL06.yml` kept |

| qwen2.5-coder:7b | none | hard | 3 min 8 s | 0 | ~1/7: the default "changed" in `AL06.py` (as `sqlfluff/rules/aliasing/AL06.py`, without `src/`); invented `sqlfluff/tests/rules/test_AL06.py`, `sqlfluff/docs/rules.md`; "review the docstring" — the trap not named |
| qwen2.5-coder:7b | none | easy | 1 min 44 s | 0 | a plan of commands to run (/tree, /search_code, /read AL06.yml) — but then "create a new YAML file" with an invented schema (`rule_code / expected_output / code: E901`); the check `/grep AL06_test.yml` |
| qwen2.5-coder:7b | tree-ls-read-magura | hard | 6 min 39 s | 0 | **~3/7**: the default into `default_config.cfg` (under an invented `[rules]` section); "no change needed in `AL06.py` — it already uses a configuration keyword" (the rule understood); docs in the real `docsv/` (file invented); but the fixtures taken from magura's list — `AL10.yml`, `fluffconfig_test.py` — not AL06's own; and steps to `git commit` and `git push origin main` |
| qwen2.5-coder:7b | tree-ls-read-magura | easy | 4 min 14 s | 0 | the right file, an append, "read it first" — but an invented case schema again; the sample SQL borrows `replacement_orders` from the docstring; the check `make test_sqlfluff_rules_std_rule_cases_AL06` (invented). Not distracted by the list, unlike 3B |

The 2×2 (hard task, gold links of 7; time on CPU):

| | no bedding | tree-ls-read + magura |
|---|---|---|
| **qwen2.5-coder:3b** | ~1.5/7, 1 min 28 s | ~2.5/7, 3 min 1 s |
| **qwen2.5-coder:7b** | ~1/7, 3 min 8 s | ~3/7, 6 min 39 s |

Ollama reports `size_vram 0` for the 7B (Q4_K_M, 7.6B): every run is on CPU.

Magura's top for the hard task text: `default_config.cfg` #1 (3/3), `config_info.py` #8, fixtures of
AL10/AL05/AL03 — not AL06's own (`AL06.py` only among simargl's singles on a keyword query); for the easy
text `aliasing/__init__.py` #7 and fixtures of AL02/AL05/AL10/AL08 — again not `AL06.yml`.

## What it shows

1. **Without a bedding the small model plans from imagination.** Neither model ran a single command:
   the agent accepts a final plan on turn 1, and the shortest path is to write it. The plan reads
   plausibly and misses the code: invented paths, the change in the wrong place, and once a file
   rewritten in a made-up format.
2. **The bedding grounds exactly what it holds — and nothing beyond.** With AL06.py in the context the
   plan quotes the real class, keywords and docstring; what was not read (`default_config.cfg`,
   `AL06.yml`, the docs) is still invented. Coverage of the gold barely moved; the *kind* of error moved
   from "invented structure" to "right structure, missing pieces".
3. **A file list (magura) helps "where" and hurts "what".** On the hard task the list put the change in
   the right file — the one link no other variant found; on the easy task (where the place was given)
   the same kind of list became a to-do list: the model "registered" and "introduced" what exists, and
   took the search tool's name for a test command. Names without contents invite action on them.
   A list of files is a pointer for reading, not a bedding: the files it points to should be read
   (or summarized) before the plan — by the agent (it ran no commands) or by the script.
4. **The bedding gives more than the bigger model.** 7B without a bedding (~1/7, 3 min) is no better
   than 3B without one (~1.5/7) and worse than 3B with one (~2.5/7) — at the same time on CPU (3 min 8 s
   vs 3 min 1 s). Both sizes invent the same way when the context is empty. The bedding and the size add
   up a little (7B with a bedding ~3/7, the one that saw that `AL06.py` needs no change), at twice the
   time. One run per cell — a first look, the hypothesis to measure with spread and a jev rubric.
5. No model ran a single command in any of the 12 runs: the plan is accepted on turn 1.
6. So the bedding has to contain the links of the task, not only the file named in it: here
   `default_config.cfg`, `aliasing/__init__.py`, `AL06.yml` — which is what a recipe for a "lint rule"
   bedding would gather (concept: domain layer → project layer).

## Reading parts of files with no LLM: `/smartread` (`smartread/`)

Magura's top 10 for the hard task is ~215 000 characters (~54 000 tokens) — seven times the 8k context;
`default_config.cfg` alone is 563 lines (~4 600 tokens). A per-file LLM pass (`/loop … --llm`) is ~10+
calls — too slow on CPU. So: cut each file to N tokens with no LLM, by the selectors `/ctx window` uses
for messages, here over lines — `bm25` (relevance to the task text), `dp` (the same BM25 packed by a
knapsack), `tr` (TextRank centrality, no query), `rs` (random, the control) — and their agreement:
`votes` (lines 2–3 selectors chose, then 1-vote lines), `block` / `blocks2` / `blocks3` (1–3 runs of
consecutive lines with the most votes). 1bcoder `smartread.py`, command `/smartread <file> … N [mode] [-- query]`.

Measured (`smartread/measure_smartread.py`, `smartread/results.txt`): the hard task text as the query;
14 files — magura's top 10 and the gold files; 18 gold lines (the `[sqlfluff:rules:aliasing.length]`
section and `max_alias_length`, the option's description, `config_keywords` / `groups` / the check /
`replacement_orders` in AL06.py, the cases in AL06.yml, the docs example).

| mode | gold kept, 200 tok/file | 400 | 800 | seconds (14 files) |
|---|---|---|---|---|
| votes | 14/18 | 15/18 | **18/18** | ~6–7 |
| block | 7/18 | 15/18 | 15/18 | ~7 |
| blocks2 | 6/18 | 8/18 | 17/18 | ~8 |
| blocks3 | 9/18 | 12/18 | 16/18 | ~7–8 |
| bm25 | 14/18 | 15/18 | 15/18 | 0.2 |
| dp | 14/18 | 15/18 | 15/18 | 0.3–0.5 |
| tr | 6/18 | 13/18 | 15/18 | ~6 |
| rs | 7/18 | 11/18 | 14/18 | 0.1 |

All 14 files at 200 tokens each take ~2 800 tokens — they fit the 8k context with room for the plan.

- **bm25 does nearly all the work, and dp packs it the same** — the reason the three `/ctx window`
  algorithms looked alike: bm25 and dp are one signal, packed two ways.
- **tr finds what the query cannot name**: alone it is weak on the keyword lines, but it is the selector
  that brings the docstring lines with `replacement_orders` — the trap no task word points to; with it
  `votes` reaches 18/18 at 800.
- **Blocks lose at small budgets**: the gold lines are scattered (a section header here, a description
  there); a run of consecutive lines spends the budget on the lines between. At 800 two blocks are close
  to `votes` (17/18).
- **The list of files matters more than the cut**: of the 18 gold lines only 2 (in `default_config.cfg`)
  are in magura's top 10; the rest are in files magura did not rank (`aliasing/__init__.py`, `AL06.py` only
  among singles, `AL06.yml`, `docsv/configuration/index.md`). A cut cannot keep lines of a file not read.

## Side findings

- `### Action: /ls …` / `- ACTION: /grep …` — the model writes commands as headings and list items; the
  agent loop runs only `ACTION:` at the line start, so nothing ran. Either accept these forms in the
  planning agent, or (better) refuse a plan before anything was read (a gate: "read first").
- qwen2.5-coder copies the whole file into the plan (the hard plan quotes AL06.py in full).
- Step headings `## Step 1` (qwen3) — the plan iterator now takes them (1bcoder `_STEP_HEADING`).

## Next

- A bedding with the task's links: `/read` of `default_config.cfg` (the `[aliasing.length]` section),
  `aliasing/__init__.py`, `AL06.yml` — and the same two tasks again; then a bedding built by a recipe
  (`/ctx save` + `.script.txt`) instead of hand-picked reads.
- The "read first" gate for the planning agent.
- Scoring by a jev rubric over the 7 gold links instead of by hand.
