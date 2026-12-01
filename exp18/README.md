# exp18 — from specs to code in N steps, through general prompts

**Question.** Can a small local model (3–8B, Ollama, CPU/6 GB GPU) turn deepagent_spec specs into working files
if the work is broken into steps a person could check? Spec → decisions → steps → card per file → file
(→ its tests). The prompts name no language, framework or kind of system; the task alone does.

**Material.** `C:\Projects\Example` (a kitchen stock app, specs written by qwen2.5-coder:7b through
1bcoder's deepagent_md → deepagent_spec): one vertical slice, feature 1 "adding stock", specs 1.1.1–1.1.5,
of plan2 (73 specs) and of plan3 (66 specs, rebuilt with the contract). Hosts: panteon.local
(qwen2.5-coder:7b, gemma4:e4b, ministral-3:3b) and 192.168.0.229 (qwen2.5-coder:7b-instruct, same weights;
ministral-3:3b, granite4.2:3b). `num_ctx` 8192, temperature 0.2, seed 1, `think: false`.

**Status: first look — one run per variant.** Plan and open items: `PLAN.md`. Ukrainian glossary: `ukr.md`.

## Scripts

| file | what it does |
|---|---|
| `chain.py` | the chain. `direct` = the specs → every file in one call (baseline). `chain*` = `P_DECIDE` (names of files, stored data, cross-file signatures, once) → `P_STEPS` per spec (`FILE: … \| step`) → Python groups the steps by file → `P_CARD` per file (its steps + the decisions + the ontology's facts on its words; no code) → `P_FILE` from the card alone (→ `P_TEST` with `--tests`). `--words MODEL` writes the decisions/steps/cards, `--model` the files; a variant with `_no` gets no ontology facts; `--plan`, `--specs`. `--check`: the call check (below). A prompt + model already in the log is read back, not asked again. |
| `check.py` | measurement only (it knows the slice is a Python web app on SQLite; the prompts do not): files, `ast` parse, import of `app`/`main`, the Flask routes, a POST of one item (form and json) to every POST route, rows stored; pytest when a `test*` file exists. |
| `code_from_cards.py` | only the last step: the files written again from another run's cards by another model. |
| `pseudo_run.py` | part 2: 1bcoder's `/flow deepagent_pseudo` run from the clone (no deploy) on Example plan3 against an Ollama host; `--contract "instruction"` writes the specs' contract first (`deepagent_spec contract`). |
| `chain_run.py` | part 2: the whole new chain on Example (plan with QUESTIONS → clarify proposals → the specs' contract + specs → idea cards → code + tests `--fix 2`), one model; `--plan planN` goes on with a plan, `--from STEP` skips steps. |
| `build_run.py` | part 2: 1bcoder's `/flow deepagent_build` (the code + tests from the idea cards of a `pseudo_run` variant, pytest, `--fix N`). |

Every prompt and answer: `runs/<variant>/log/NN_*.md`; cards `runs/<variant>/card_<file>.md`; the steps per
file `steps.json`; the files `runs/<variant>/app/`; the call check's leftovers `broken.json`; run logs
`runs_<variant>.log`, measurements `runs_check*.log`.

**The call check (`--check`, the author's algorithm).** Cards are written one by one. After each, Python
reads the calls it names (`<file or class>.<member>(<arguments>)`) and compares them with what the other cards
define (name exists, argument count). All right → the card is kept. Otherwise the model gets the cards it
named and `WRONG CALL: CHECK IT AGAINST THE CARD OF THE CLASS. Write your card again with these calls fixed:`
(≤ 4 tries). At the end every reference is checked again and what stays broken goes to `broken.json`.

## Results

| variant | plan | words / code model | files | check.py | why |
|---|---|---|---|---|---|
| direct | plan2 | qwen2.5-coder:7b (one call, 361 s) | app.py, index.html, schema.sql, requirements.txt | imports; GET /, POST /stock/update; json 200, form 415; **0 rows** | the stock is a dict in memory; schema.sql written and never used |
| chain | plan2 | qwen2.5-coder:7b (591 s) | app.py, database.py, add_stock.html, styles.css | **ImportError**: `insert_stock` not in database.py | files written apart do not link |
| chain_no | plan2 | the same, no ontology facts (711 s) | the same four | imports; POST /stock/update → form 500, json 400; 0 rows | — |
| chain_granite | plan2 | granite4.2:3b / qwen-instruct | app.py, stock.db (text) | app.py: IndentationError; the run stopped on a `<file>` placeholder (a Windows file name) — since fixed, not rerun | granite thinks aloud even with `think: false` and spent the answer on it |
| chain_ministral | plan2 | ministral-3:3b / qwen2.5-coder:7b (1773 s) | app.py, config.py | `import Flask` → ModuleNotFoundError | — |
| chain_ministral_fixed | plan2 | the same, fixed by hand | app.py, config.py | **works** after 5 small fixes: `from flask import …`, `Flask(__name__)`, no `before_first_request` (gone in Flask ≥ 2.3) and `initialize_database()` called, `updateStockItem` → `insertStockItem`, `DATABASE_URL` in config.py; ~95 % of the model's lines kept | the closest to the author's criterion (a person finishes the rest) |
| chain_gemma_p3 | plan3 | gemma4:e4b / gemma4:e4b, `--tests` (1074 s) | app.py, index.html (327 chars), tests/templates/index_html_test.py | imports; GET /, POST /add_stock → 500 both; 0 rows; the test file not run (its name does not start with `test`) | the best card, follows the contract; the specs only add to an existing item, nothing creates one |
| chain_check_ministral_p3 | plan3 | ministral-3:3b / qwen-instruct, `--check` (346 s) | app.py, index.html, inventory.db (text) | `flask_wtf` → ModuleNotFoundError | the card chose flask_wtf (no spec asks for it) and the coder followed it; 0 wrong calls |
| ministral_code_p3 | plan3 | ministral-3:3b writes the files from the cards above | app.py, index.html, inventory.db | `flask_wtf` → ModuleNotFoundError | the same card mistake; and worse code: `db.connect(":memory:")` in each function (nothing kept between calls), calls the card does not define; 36 s for the three files vs qwen's 88 s |
| chain_check_gemma_p3 | plan3 | gemma4:e4b / gemma4:e4b, `--check` (711 s) | app.py (7 036 chars), index.html | parses; **no Flask app object** at module level (the app is `self.app` inside a class) | 0 wrong calls |

## What it shows (one run each — a first look, not a result)

1. **No variant gives a working app without a person.** The best: ministral's cards + qwen's code (plan2),
   5 small fixes, 95 % of the lines kept — that is the author's criterion (~80 % written, a person finishes).
2. **Files written apart do not link** (chain: a function imported that the other file never defined).
   The decisions step names things once, but the coder does not keep to them — the reason for the call check.
3. **Cards are written better by non-coder models** (ministral-3:3b, gemma4:e4b); coder models write code
   even when asked for words. Code is written better by the coder (qwen2.5-coder:7b): ministral's own code
   is worse, though ~2.5× faster.
4. **The coder follows the card faithfully, mistakes too**: `flask_wtf`, chosen by the card, appeared in both
   coders' files. A card is the single point of failure — what it says is what will be written.
5. **The call check was not tested yet.** The plan3 slice gives one code file (+ a template), so 0 wrong calls
   is vacuous. A slice with several code files that call each other is needed (PLAN.md, OPEN).
6. **The card prompt is code-biased**: the template's card came out empty ("None"; gemma's index.html file
   prompt was 89 tokens). A card for a non-code file (template, schema, config) needs its own wording.
7. **The ontology facts** (chain vs chain_no): no visible effect on one run — both fail, differently.
8. **The spec itself limits the result**: plan3's slice only adds to an existing item; no spec creates one, so
   even a correct app stores 0 rows in the smoke test.

## The same in 1bcoder

The card step is also a 1bcoder flow pair (written, not run on a live model yet):
`/flow deepagent_cards_code` and `/flow deepagent_card_test` — `.1bcoder/cards/<plan>/code/<NAME>.md` (a head +
`## spec_<id>.md` sections), `test/<NAME>.md`, `_map.md`, the spec's `CARDS:` / `TEST_CARDS:`; one call per
spec; prompts `_bcoder_data/deepagent_tdd/card_write.txt`, `card_tests.txt`. Concept:
`concepts/DEEPAGENT_TDD.md` §5a (contract + ontology), §5b (cards).

## Part 2 (2026-11-10/11): questions, the specs' contract, the idea cards, code + tests

Built in 1bcoder (unit-tested; run here from the clone, never deployed), the author's sequence:

1. **The plan with QUESTIONS** — `--question` on deepagent_md / tree / tree_md: each node ends with
   `QUESTIONS:` in the same reply. **`/flow deepagent_clarify <plan>`** proposes 2–3 answers per open question
   (one call per file; `propose` writes `agreement/<plan>/proposals.json` for alkonost) and writes `ANSWER:`
   right under the question in the plan file — no separate list (the author's "clarify").
2. **The specs' contract** — `deepagent_spec` first writes `agreement/<plan>/contract_spec.md` in ONE call
   (prompt `deepagent_tdd/contract_spec.txt`: technologies, libraries, layout + hello-world skeleton, data, tests
   + acceptance, principles, naming, errors, configuration, review, out of scope) from the task, the plan's
   contract / tree / answers / facts, `--instruction` (free text or a file) and `--project DIR`. Every spec reads
   both contracts and both ontologies (the specs' own: `ontology_spec.txt`), its leaf's answers (copied into the
   spec as `CLARIFIED:`), and has `HOW TO TEST:`. One call per document (the author: no short extra calls) —
   `_agreement`'s default mode is inline now. Script `_bcoder_data/scripts/deepagent_clarified_spec.txt`
   (`TASK`, `INSTRUCTION`; `last` = the newest plan). alkonost: Questions section (click a proposal = saved),
   instruction + project folder + the contract on the Spec tab.
3. **The idea cards — `/flow deepagent_pseudo <plan>`**: per spec two calls — (1) `TREE:` the files this spec
   adds or changes + `READ:` the files it must see (from the tree shown), (2) Python shows those files (whole, or
   an outline when too long) and the model writes what THIS spec adds, words mixed with code, to be understood,
   not compiled; Python puts it under `## spec <id>` in each file (variant 1; merging definitions by name broke
   text mixed with code). Which spec touched which file: `.1bcoder/pseudo/<plan>/_pseudo.json`. Examples in the
   prompts are abstract (`folder1/folder1.1/my_file1.1.1.py`; AGENTS.md rule). `--check` (the old "calls" check)
   off by default — the author does not trust it.
4. **Code + tests — `/flow deepagent_build <plan>`** (variant 2, no stub skeleton): per spec the code of its
   files from their idea cards (the spec + the specs' contract + the cards + the code so far — no plan contract /
   ontology), then its tests from ACCEPTANCE CRITERIA / HOW TO TEST against that code, then `--test-cmd`;
   `--fix N`: the failing output + code + tests back to the model, the code fixed, the tests kept. State
   `.1bcoder/build/<plan>/_build.json`.
5. **alkonost's Build tab** runs both (idea cards; code + tests with the test command and fix rounds) and shows
   the result by spec and every card / code / test file read-only, as the plan and the specs.

### Runs (Example plan3, specs 1.1.1–1.1.3, one run each; localhost = CPU only, panteon = GPU host)

| variant | step / model / host | time | what it shows |
|---|---|---|---|
| pseudo_qwen7b_p3 | idea cards, whole files rewritten / qwen2.5-coder:7b / localhost | 1059 s, 6 calls | 1.1.3 (the SQLite spec) gave the three files back word for word — the spec lost; the 2nd form duplicated |
| pseudo_merge_qwen7b_p3 | merge by name / qwen2.5-coder:7b | 1272 s | real Flask code from 1.1.1 on, not pseudocode; 1.1.3 copied again |
| pseudo_merge_ministral3b_p3 | merge by name / ministral-3:3b | 1221 s (2.9 tok/s vs 1.3, but 3× longer answers) | "pseudocode" = code with numbered steps; the layout drifted per spec (`inventories/` → `routes/`, `src/`), duplicates, a shopping-list file in the add-stock slice |
| pseudo_contract_ministral3b_p3 | + the specs' contract (written by ministral, 744 s) | 1393 s | **the layout held** (`app.py` + `templates/`, the contract's); code again; prose merged into the top of `app.py`; `app.py` too long to show at 1.1.3 |
| pseudo_sections_qwen3_1.7b_p3 | sections per spec / qwen3:1.7b | **287 s** | the best form (description, CONSTANTS, FUNCTIONS, CALLS — an idea, not code), the worst layout: everything in `library/` (the prompt's concrete library example copied), logic in `.html`, near-duplicate sections |
| pseudo_sections_qwen3_1.7b_p3_v2 | abstract example | 321 s | the placeholders copied (`What this file is for, in one line.`, `CONSTANT_1`, `function_1`), three layouts in three specs — the author: no echo catching ("як змогло так і назвало") |
| build_qwen7b_p3 | code + tests from pseudo_contract_ministral3b_p3's cards / qwen2.5-coder:7b / localhost | 2217 s | the first plan3 variant that imports with every route (check.py: 4 routes, POST 400, not 500; no `flask_wtf` — the contract's library list kept); tests sensible but all red: `no such table: INVENTORY` (the card's `CREATE TABLE` dropped), `flash` without `secret_key` |
| build_ornith9b_p3 | the same / ornith:9b / panteon | stopped (panteon off) after 3 calls, ~15 min each (log_part1/); resumed (1.1.1 `--redo`, `--fix 2`, `num_predict` 6000), ~10–13 min a call | **1.1.1: tests failed → 1 fix round of the code → 9 passed** — the first green spec of exp18; 1.1.2–1.1.3 running | code of 1.1.1–1.1.2: check.py 5 routes, **POST 200 on all four**, `CREATE TABLE IF NOT EXISTS INVENTORY` kept; its 1.1.1 tests cut at `num_predict` 3000 (now 6000) |
| build_fix_qwen3_1.7b_p3 | `--fix 2` / qwen3:1.7b / localhost, spec 1.1.1 | 1170 s, 4 calls | the tests named after the prompt's placeholder: `tests/test_my_file1.1.py` … `1.4.py` — a dot in a Python module name, pytest cannot even collect them (`error`); both fix rounds changed `app.py` (the tests are kept) and could not help. The `build_tests.txt` example's file name was invalid Python (`test_my_file1.1.py`) — the example's fault, not only the model's |
| build_qwen3_4b_229_p3 | the same cards, `--fix 2` / qwen3:4b / 229 (P106-100) | stopped by the author before the first answer | — |
| chain4_qwen3_4b_229 | the whole new chain (`chain_run.py`): plan4 = plan3's task + levels with `--question` → clarify `propose` (no answers given) → the specs' contract (`--instruction`: Python 3 + Flask + one SQLite file, pytest with the Flask test client) + every spec → idea cards → code + tests `--fix 2` / qwen3:4b / 229 | killed after 7 calls (9 min): this machine low on memory | the plan alone, and poor: no `QUESTIONS:` in any node, no ontology facts (`no fact lines` — inline mode ignored), `index.md` with placeholder headings (`## 1. Sub-part Title`) and the three features twice, technical level-1 nodes ("Core data model", "Database structure") — qwen3:4b too weak for the plan step |
| chain5_qwen3_8b_229 | the same chain, plan5 / qwen3:8b / 229 (6.5 GB: 16 % on the CPU — did not fit the P106; my mistake) | stopped by the author at step 5 (44 calls): plan 692 s · clarify 58 s · contract + 8 specs 961 s · cards 1406 s | QUESTIONS and facts in every node, but `index.md` has 2 sections (not 3), titled with the level's own words ("A User-Facing Feature Named by the User") — though its text names the three features (Add Stock, Use Stock, Generate Shopping List); 1.1.1's tests did not collect, 2 fix rounds of the code did not help → the root must be checked by a person (`--index-stop`, alkonost: index.md editable) |

**What part 2 shows (one run each):** the specs' contract is what holds the layout (part 1's drift and
duplicates stop with it); small models write code even when asked for an idea, and the smallest (1.7B) writes
the clearest idea but cannot keep a structure; a model rewriting a shown file copies it (the spec lost) — so
each spec writes only what it adds; code from the cards + the contract is the first plan3 code that imports
cleanly; red tests fail on one or two plain bugs a fix round is for. The spec gap stays (no spec creates an
item → 0 rows).
