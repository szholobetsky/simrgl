# exp18 — plan

**Goal.** A universal chain of prompts spec → decisions → steps → cards → files (→ tests) that lets a small
local model write most of a file. The author's criterion: a small model (qwen2.5:3b class), seeing only the
card, writes ~80 % of the file and a person finishes the rest. Compared across models; Python drives the
thread, the model makes the moves (external supervision).

Fixed for every run unless said otherwise: `C:\Projects\Example`, feature 1 "adding stock", specs
1.1.1–1.1.5; `num_ctx` 8192, temperature 0.2, seed 1, `num_batch` 256, `think: false`; prompts name no
language or framework; measurement by `check.py`. Results: `README.md`.

Status: **DONE** = run and measured (one run each); **OPEN** = planned, not run — to be taken up in a later
session.

---

## 1. Baseline — DONE

**1.1 direct** — DONE. The specs → all files in one call (qwen2.5-coder:7b, plan2). Result: imports, stores
nothing (a dict in memory).

## 2. The chain on plan2 — DONE

**2.1 chain** — DONE. decisions → steps → cards (+ ontology facts) → files, all qwen2.5-coder:7b. Result:
ImportError (files do not link).

**2.2 chain_no** — DONE. The same without the ontology facts. Result: imports, POST 500 / 400, 0 rows.

**2.3 words by a non-coder model, code by the coder** — DONE.
- chain_ministral (ministral-3:3b words, qwen code): `import Flask`; **5 hand fixes → works, 95 % of the lines
  kept** (chain_ministral_fixed).
- chain_granite (granite4.2:3b words): thinks aloud, IndentationError; the run broke on a `<file>`
  placeholder. Fixed in chain.py afterwards — see 6.4.

## 3. The chain on plan3 (specs rebuilt with the contract) — DONE

**3.1 chain_gemma_p3** — DONE. gemma4:e4b for everything, `--tests`. The best card; POST 500; the template's
card empty; no spec creates an item.

**3.2 the call check, `--check`** — DONE, but vacuous (one code file, nothing to check against):
- chain_check_ministral_p3 (ministral words, qwen-instruct code): 0 wrong calls; `flask_wtf` chosen by the card →
  ModuleNotFoundError.
- chain_check_gemma_p3 (gemma for everything): 0 wrong calls; no Flask app object at module level.

**3.3 the same cards, another coder** — DONE. ministral_code_p3 (`code_from_cards.py`): ministral writes
the files from chain_check_ministral_p3's cards. Same `flask_wtf`; worse code (`:memory:` in each function,
undefined calls); ~2.5× faster.

---

## 4. The call check on a slice where it can work — OPEN

The check (the author's algorithm, implemented in `chain.py --check`) needs several code files that call each
other. **4.1** Choose a plan3 slice of ~9 specs (one feature end to end: storage + logic + routes + view) so
that the decisions yield ≥ 3 code files. The author asked to wait before building it — agree the slice first.
**4.2** Run `--check` with ministral words + qwen code, and gemma for everything. Measure: wrong calls per
card at the first try, tries until right, broken references left at the end (`broken.json`), and whether the
files then link (check.py import).
**4.3** The same slice without `--check` — the effect of the check itself.

## 5. The card prompt — OPEN

**5.1 Cards for non-code files.** `P_CARD` is code-biased: a template's card came out "None". Write the
wording for any file (a template, a schema, a config, a page): what it holds, its parts and their names, what
reads it. Keep it general — no list of file kinds in Python. Agree the wording with the author first.
**5.2 Library choice.** A card may bring a dependency no spec asks for (`flask_wtf`) and every coder follows
it. Options to discuss (not decided): the decisions step names the libraries once; the card may use only
those. Propose, do not build without agreement.

## 6. Models — OPEN

**6.1 The criterion's own model.** qwen2.5:3b / qwen2.5-coder:3b writes the files from the best cards so far
(chain_ministral, chain_gemma_p3) — `code_from_cards.py`. Does it reach ~80 %?
**6.2 Words × code matrix** on the same slice: words ∈ {ministral-3:3b, gemma4:e4b, qwen2.5-coder:7b,
granite4.2:3b}, code ∈ {qwen2.5-coder:7b, qwen2.5-coder:3b, ministral-3:3b}; reuse the cards
(code_from_cards.py) so each code model sees the same cards.
**6.3 Repeats.** Every result so far is one run (seed 1). Run 3 seeds per cell of the best variants before
any conclusion (the ontology effect, 2.1 vs 2.2, cannot be judged from one run).
**6.4 granite rerun.** chain_granite after the placeholder fix.

## 7. The measure — OPEN

**7.1 "% kept".** The author's criterion as a number: the person's fixes until the smoke test passes, measured
as lines kept / changed / added (chain_ministral_fixed: ~95 % kept by eye). A diff-based script over
`app/` vs a `app_fixed/` copy.
**7.2 Tests.** check.py runs pytest only for files named `test*` — gemma's `index_html_test.py` was not run.
Also find `*_test.py`; then measure the `P_TEST` tests: run, red/green on the written code.
**7.3 The spec's gaps.** plan3's slice never creates an item, so a correct app stores 0 rows. Either add the
spec that creates one to the slice, or let the smoke test seed one row first. Decide with the author.

## 8. The same in 1bcoder — OPEN

**8.1** Live run of `/flow deepagent_cards_code` and `/flow deepagent_card_test` (written, unit-tested, not run
on a model) on Example plan3 — after deploying `_bcoder_data` with the author's consent.
**8.2** The call check inside the flow (it lives only in exp18's `chain.py` now), if 4 shows it helps.

## 11. Spec-first, no cards — OPEN (the author, 2026-11-10; supersedes §10's cards)

A person first checks the project's skeleton (an empty project that builds, starts and shows a hello
world), then does one spec after another; the technology (what lives where) is decided in the spec, and
real code is better than a pseudocode card — so the spec must be more detailed than a card. Built in
1bcoder (unit-tested, not run on a model): plan with `--question` (each node ends with QUESTIONS:, same
call) → `/flow deepagent_clarify` (proposed answers, `ANSWER:` written under each question in the plan
file) → `deepagent_spec` writes the contract of the specs in one call (`--instruction FILE`, `--project
DIR`) → every spec in one call reads both contracts, both ontologies and its leaf's answers, has `HOW TO
TEST:`. **11.1** Run it on Example (plan3 again with `--question`, or a new plan), qwen2.5-coder:7b /
ministral-3:3b; read the questions, the contract of the specs and the specs. **11.2** Skeleton (hello
world) then code spec by spec, the existing code in the prompt, the platform's own build / start / tests
as the check (`check.py` after each spec).

**11.3 — DONE (one run each, see README "Part 2").** Questions + clarify + the specs' contract built in
1bcoder (and alkonost); `/flow deepagent_pseudo` (idea cards: two passes, a `## spec <id>` section per spec)
run with qwen2.5-coder:7b, ministral-3:3b, qwen3:1.7b; `/flow deepagent_build` (variant 2: code from the cards,
then tests, pytest, `--fix N`) run with qwen2.5-coder:7b (localhost) and ornith:9b (panteon, stopped after 3
calls when panteon went off).
**11.4 — OPEN.** (a) `build_fix_qwen3_1.7b_p3` result (`--fix 2`, spec 1.1.1); (b) ornith:9b to finish 1.1.1
tests (`--redo`, `num_predict` 6000) and 1.1.2–1.1.3 when panteon is on; (c) the spec gap — a spec that creates
an item, or check.py seeding one; (d) `PSEUDO_FILES:` in the spec (proposed, not agreed); (e) translating the
idea / Python code to another language (the author: ornith:9b rewrote a Python Kivy app in Groovy that ran);
(f) the variant-1 "middle" (stubs only for the spec's logic, red check) — the author chose variant 2.
**11.5 — DONE (built, not run): three fixes after build_fix_qwen3_1.7b_p3.** The placeholders of the build
prompts are valid module names (`folder1/my_file_1.py`, `tests/test_file_1.py` — `test_my_file1.1.py` could
not be imported); `--fix`: an `error` (the tests could not even run) fixes the TESTS (`build_fix_tests.txt`),
a `failed` fixes the CODE; of an idea card only this spec's own section whole + the rest as an outline (spec
1.1.1 was shown all 6 cards: the first spec of the cards run had laid out the whole project). The author:
do not push for green with a poor model — the ideas come first, a person fixes the small slips.

## 10. The concept without a language — SUPERSEDED by §11 (kept for the reasoning)

**Why** (the author, 2026-11-10). Between a concept and a programming language there is a gap that only
the *experience of using* the language bridges (every language is Turing-complete; "UI here, logic there"
is a convention — Delphi forms + Oracle packages, Kivy + Lambda, a Prolog middle layer). A 1–4B model has
a thin and skewed reflection of that experience (exp18: "no code" in `P_CARD`, still `from database import
…`; `flask_wtf` chosen before anyone decided Flask). So the model must not know the language until the
adaptation step; first the concept is brought to the ideal. Adaptation (platform card, technological cards
of classes / packages / css, then code) comes later, not in this section.

**Agreed** (the author):
- no programming language, no code; **pseudocode only**;
- after the specs: **module folders** (`PAYMENT/`, `SALES/`, `REPORT/`, `CRM/` …); every spec adds to them its
  classes (one card file per class), and in them methods, constants **and tests** (the tests in the same
  card file);
- the common ontology and the contract as before (`.1bcoder/agreement/<plan>/`).

**Minimum and maximum** (the author, 2026-11-10). A small model that splits a task into "UI trimmings" and
logic by itself, one check into the UI and another into the database, the way a project's culture wants,
is the *ideal maximum*, not the minimum — even a big model ploughs in an old project with its own culture
(a Delphi + Firebird institute project written by 20 generations of students: little understanding, but the
traditions they could recognise carried over, patterns copied in excess). The **minimum**: consistent concept
cards (names, calls, tests checked by Python); the decisions read out of the specs with contradictions and
gaps for a person; at the adaptation a platform card from a person or a big model, the small model
translating one card at a time by imitating a neighbour of the same project, the placement of a check
following the project's precedent, a person fixing what lands in the wrong layer — the author's ~80 %.

**Proposed — to agree before building:**

10.1 *Modules, once.* From the task + every spec of the slice + the contract: the modules, each a name in
capitals and one line of what it is responsible for. A person reads it (gate). A spec may add a module
later only marked NEW.

10.2 *Per spec, in order.* The model gets: the spec, the module list, an index of the cards so far (per class
its WHAT line and its method lines, not whole cards — 8k context), the ontology's facts on the spec's
words, the contract. It writes only what this spec adds; Python appends it under `## spec_<id>` in
`<MODULE>/<Class>.md` (nothing earlier rewritten; a method the spec changes is written again whole,
marked CHANGES). A card file:

```
# SALES/Order
WHAT: an order of one client, its lines and its state
## spec_1.1.1
CONSTANTS:
- MAX_LINES = 50 — the most lines in one order
METHODS:
- add_line(order: an order, item: a stock item, qty: a whole number) -> the order with the new line
  1. if qty <= 0 -> fail "quantity must be positive"
  2. if the order has MAX_LINES lines -> fail "order is full"
  3. reserve qty of item: STOCK/Item.reserve(item, qty)
  4. add the line (item, qty), return the order
CALLS:
- add_line -> STOCK/Item.reserve(item, qty)
TESTS:
- add_line: an empty order, item "milk", qty 2 -> 1 line: milk x 2
- add_line: qty 0 -> fails "quantity must be positive"
```

10.3 *Ontology after each spec*, as before (`S :: P :: O`), the calls among them
(`SALES/Order.add_line :: calls :: STOCK/Item.reserve`).

10.4 *Checks, on words* (Python, no parser of any language): every CALLS line names a module/class/method
that a card defines, with as many inputs; a call to a method not written yet waits for the final check;
wrong → the author's call check (the named cards' method lines + WRONG CALL…, ≤ 4 tries). Every method has
≥ 1 test. Leakage: does the card hold code or name a technology — a closed question (jev or the model), no
list of languages in Python.

10.5 *Material and measure.* First Example plan3 1.1.1–1.1.5 (small, the earlier runs to compare), then a
slice that crosses modules (§4.1). Measured: leakage per card, wrong calls at the first try / left at the
end, methods without tests, earlier sections untouched; the ideal judged by the author reading the cards.
Models as before: ministral-3:3b, gemma4:e4b for words.

§4 (the call check) and §5.1 (cards for non-code files) move here: the check runs on the concept cards; a
template / css has no concept card — it is born at the adaptation.

## 9. Ideas, not planned yet — OPEN

**9.1 The reverse svitovyd map.** The cards as a map *before* the code: the map svitovyd would build from the
written files (defines, links), predicted from the cards; after writing, compare the real map with it — a
check of the files against the cards with no parser per language (the author's idea; also: an AST tree of
the cards). Discuss first.
**9.2 A helper that finds the card a call needs** (the author's idea before the call check): an agent / Python
that, for a call in card A, finds card B and puts it beside A. The call check (4) does this mechanically;
compare if both are built.
