# DeepAgent_TDD: from specs to a red skeleton, then to green code

**Component**: 1bcoder `/flow deepagent_tdd` and its neighbours (concept, 2026-11-06)
**Chain** (the author's vision, 2026-11-06):

```
deepagent_tree_md   research in depth (prose tree)
  → deepagent_spec  atomic specs (WHO / WHAT / DEPENDS ON / ACCEPTANCE CRITERIA / BOUNDARIES)
  → 1. structure    the project skeleton, made by a person when the platform needs one
  → 2. skeleton     deepagent_architect --skeleton: empty files / classes / interfaces in their places,
                    what each must do written as comments, no logic
  →    indexes      svitovyd map, boyan, gamayun, glossary — over the skeleton + specs (parallel)
  → 3. deepagent_tdd tests per spec, an agent in the leaves; files written back into the spec (TDD_TESTS)
  → 4. red check    every test fails, and for the right reason
  → 5. deepagent_coder  spec by spec: read, run its TDD_TESTS, implement until green;
                    may NOT touch a test — a wrong test → RED FLAG → the spec is corrected → [redo] the test
```

---

## 1. Problem

`deepagent_tree_md` and `deepagent_spec` give a disciplined plan in prose. `deepagent_test`
writes tests *after* code (`joined.py` of `deepagent_code`). Nothing writes tests *before*
code. A test written first is an executable definition of "done" that the coding model
cannot redefine — the lesson of `deepagent_spec` §2.3 again: never let a model judge
completeness of its own work; give it an external check.

## 2. Why after the specs, and not a new tree with a "test" axis

Re-running `deepagent_tree_md` with test-flavoured `plan:` labels would make a second prose
tree (hours, DEEPAGENT_SPEC.md §2.3) drifting from the first. The specs already are the
atomic units, and their ACCEPTANCE CRITERIA are test cases nearly verbatim. The axis of the
source tree only decides the **kind** of test:

| Source tree axis (meta `plan_labels`) | Spec is about | Test kind |
|---|---|---|
| C4 (container / component / code) | a class, method, route, table | unit |
| epic / story / e2e flow | a closed user flow | acceptance / integration |
| (either) a rule over the code: "no raw SQL in services", layering | an architecture constraint | architecture test (ArchUnit, import-linter, a grep rule) or **manual** |

The third row is real: AnimalAlert's `spec_1.1.1.1` ("Three-Tier Architecture … no raw SQL
in the service layer") is not a unit of behaviour. Every spec therefore gets a
`TESTABILITY: unit | integration | arch-rule | manual` line (asked once, Python-checked
against the allowed values) — `manual` specs get no test and are never handed to the coder
as "make it green".

## 3. Language: mandatory, per module, knowledge not hard-coded

`--lang` is required and free text (`python`, `kotlin-android`, `java-spring`, `swift-ios`…).
One project may hold several (AnimalAlert: Kotlin Android + Spring Boot + Postgres), so the
language lives **per module** in `tdd.yaml`:

```yaml
modules:
  android: {lang: kotlin-android, root: app/,     source: app/src/main/java, test: app/src/test/java,
            test_cmd: "gradlew :app:testDebugUnitTest --tests {test_class}", markers: [app/build.gradle.kts]}
  backend: {lang: java-spring,    root: backend/, source: …, test: …, test_cmd: "mvnw test -Dtest={test_class}", markers: [backend/pom.xml]}
```

Each spec is assigned to a module (from WHO / its layer; asked, then confirmed by the
person). Python holds no table of languages: what a language needs is asked of the model
through reminder prompts `_bcoder_data/prompts/tdd_*.txt` (editable; project `.1bcoder/`
over home over `_bcoder_data`), answered in a fixed format, **checked by Python on disk**.
Tomorrow's Swift needs no code change.

## 4. The steps

State of a run: `.1bcoder/tdd/<plan>/` — `tdd.yaml`, `created.txt` (every file a flow wrote
into the project, for `undo`), `red.md` / `green.md` (reports). Everything else lives **in
the spec itself** (§5), so alkonost shows it with no new store.

### 4.1 Structure — may we start at all?

One call per module, reminder `tdd_scaffold.txt`:

> Platform: {lang}. Task: {root task}. Folder listing: {2 levels}.
> Many project kinds cannot compile or run a test until a skeleton made by the platform's
> own generator or IDE exists (build file, manifest, source sets, wrapper). Do not assume —
> decide for THIS kind of project.
> NEEDS_STRUCTURE: yes | no
> MARKERS: <globs of files that exist only when the structure exists>
> TEST_LIBS: <the test libraries the build must declare>
> SOURCE_DIR / TEST_DIR / TEST_CMD (one test, `{test}` / `{test_class}`)
> HOW: <numbered steps for a person>

Python decides: `yes` and no marker on disk → **stop**, print HOW, nothing written; run
again when done. A second question asked apart ("name the build file of a standard {lang}
project") guards against a small model answering `no` for Android: a named build file that
is absent stops the run too. `--structure-ok` lets the person override. The build file must
also declare TEST_LIBS (a generated Spring project has JUnit; an Android one may lack MockK)
— checked by a plain text search in the build file, missing ones printed as HOW.

Examples belong in the reminder only as examples: Spring Boot / Quarkus / Android / Gradle
→ yes (start.spring.io, `quarkus create app`, the Android Studio wizard); a Python or JS
script project → no.

### 4.2 Skeleton — `/flow deepagent_skeleton <plan>` (written 2026-11-06)

First thought: `deepagent_architect --skeleton`. Built as its own flow instead
(`1bcoder/_bcoder_data/flows/deepagent_skeleton.py`, structure = 4.1 in the same flow),
because the architect's shape does not fit a spec: it designs ONE interface → abstract →
approach → class per ticket (a spec often needs a controller, a service, an entity and a
migration), renders through a hard-coded adapter table (py / java / ts / js / go — no
Kotlin, no Swift), and writes into `.1bcoder/code/`, not the project. What is reused: the
architect's read-only `research` agent (`--research`), deepagent_code's retry / skip / quit
convention and fence extraction. Per spec: one **plan** call (FILE / MODULE / ACTION /
KIND / DEFINES / USES / PURPOSE / METHODS blocks or NONE; Python checks the paths, one
retry with the errors named; a gate unless `--yes`), then one **write** call per file (the
model writes the whole file in the module's language — no adapters), then the checks.
Reminder texts: `_bcoder_data/deepagent_tdd/{structure,build_file,how,skeleton_plan,skeleton_file}.txt`.

What it writes:

- the file in the place the module's conventions put it (SOURCE_DIR, package from the spec);
- interfaces, abstract bases, data classes / DTOs / entities, migrations (a table is a file
  too: the schema is part of the skeleton, an integration test needs it);
- every method with its signature and a body that is the language's own "not implemented"
  idiom (the model picks it: `raise NotImplementedError`, `throw UnsupportedOperationException`,
  `TODO()`, `fatalError()`, `unimplemented!()`…) **carrying the fixed marker
  `TDD_STUB_NOT_IMPLEMENTED`**;
- above each method, comments: what it must do, inputs, outputs, errors, the spec id.

Instruction to the model, stated plainly: *do not write real logic; create the file where it
belongs and describe in comments what it must do.* Python checks: one marker per body,
the file compiles (module's compile step), retry ≤ 2.

The loop runs **per spec, in id order**; a spec id named in another's DEPENDS ON goes
first. deepagent_spec's DEPENDS ON is free text in practice (AnimalAlert: "Alert Entity
Model, User Entity Model" — never an id), so the real ordering signal is the registry:
each plan call sees "files made so far" (path, defines, which spec). Several specs touch
one file (`UserService`): the first creates it, a later one gets `ACTION: extend`, the
model returns the whole file, and Python accepts it only if **no old line changed or
disappeared** (difflib) — a backup is kept for undo. The files a spec created or extended
are written into the spec as `SKELETON_FILES` (§5), plus `.1bcoder/tdd/<plan>/created.txt`
(sha, path, spec, action) and `skeleton.json` (the registry). `undo <plan> [--spec ID]`
removes / restores only what is still byte for byte the flow's.

First live run (granite4.1:3b, CPU): `structure` for java-spring in an empty folder stopped
correctly on the first question (NEEDS_STRUCTURE yes, no pom.xml) — while the second,
"separate" question answered BUILD_REQUIRED: no for java-spring: the guard of 4.1 is weaker
than hoped on a 3B model, the first question did the work. granite also stopped its
answer after STUB with no HOW → `how.txt` is asked apart when HOW is missing.

Second live look (2026-11-06; AnimalAlert specs 2.2.1.1 / 2.2.1.2, a module declared
`python` on purpose):
- granite4.1:3b planned `.java` files for the python module (the specs name Spring Boot)
  and wrote Python text into `UserService.java` — nothing caught it → `EXTENSIONS:` is now
  asked in `structure`, and a planned file whose extension is not the module's is
  rejected (config / migration exempt).
- gemma3:4b-it-q4_K_M (panteon.local): `structure` answered NEEDS_STRUCTURE yes with the
  marker `run1.txt` (a file it saw in the listing), `STUB: TDD_STUB_NOT_IMPLEMENTED` (the
  bare marker, not a statement), `TEST_CMD: pytest run1.txt` → the person's gate on
  tdd.yaml is not a formality; a bare-marker STUB is now refused (`stub_ok`). With
  tdd.yaml corrected by hand, the skeleton plan was rejected for `.java` twice per spec
  (the retry with the error named did not move it) → both specs skipped, no files, and
  deepagent_tdd correctly found nothing to test. The checks held; the input was the
  problem: a spec written for Spring cannot become a Python skeleton by prompt — the
  module's language must match the specs' technology (§3: modules per language).

### 4.3 Indexes over the skeleton (parallel, no model needed for most)

- **svitovyd** map of the skeleton — the contract on disk: which names exist, in which file.
- **glossary** (`/flow glossary`) over the specs — the domain terms.
- **gamayun / boyan**: an empty project has no history, so their usual input (tracker +
  commits) is empty. But the plan *is* a history: each spec is a task, its SKELETON_FILES are
  the files it "changed". Ingesting specs as pseudo-tasks (mokosh: a tracker adapter that
  reads `.1bcoder/spec/`) gives gamayun co-change and boyan a vocabulary before the first
  real commit — "planned history". Open: measure whether that helps 4.4 / 4.6 at all.

### 4.4 deepagent_tdd — the tests

Walks the specs (TESTABILITY ≠ manual), like the architect: a fixed outer loop by Python,
an **agent in the terminal node** (one spec), allowed read-only tools — `/read`,
`/search_code`, `boyan detail`, the svitovyd map — to find the skeleton files and
signatures. It writes the test file(s) for the spec, one test case per acceptance criterion
at least, a `tree/spec id` comment in each. Then Python:

- **contract check**: every name the test references exists in the svitovyd map of the
  skeleton (a test calling an invented method is broken before it runs; in compiled
  languages one such test breaks the whole module's compilation);
- writes the files into the spec's `TDD_TESTS` (§5) and into `created.txt`.

Written 2026-11-06 as `/flow deepagent_tdd` (`1bcoder/_bcoder_data/flows/deepagent_tdd.py`,
reminders `deepagent_tdd/tests_plan.txt`, `tests_file.txt`; it reuses deepagent_skeleton's
helpers). Choice made while writing: the leaf has **no agent by default** — the files a
test is written against are already known (the spec's SKELETON_FILES, plus the registry
files they use, given whole), and an agent searching for them costs turns on a CPU;
`--agent` runs the read-only `research` agent for what is NOT known — the module's existing
tests, fixtures, conventions (a non-empty project). Per spec: a plan call (TESTABILITY +
TEST / MODULE / TARGETS / CASES; paths inside the module's test folder, a test file belongs
to one spec, every TARGET a word of the skeleton), a gate, one write call per file. Before a
run: the spec id in the file, every TARGET used, **the stub never expected** — the stub
statement's own exception (`NotImplementedError`, `UnsupportedOperationException`, a
capital `TODO(` call) and the marker are forbidden in a test, else `pytest.raises
(NotImplementedError)` would be a "test" that passes now and fails after the code is written.

### 4.5 Red check

Run each spec's tests (per test class, so one broken file does not hide the rest; the
module's TEST_CMD). Python classifies, language-agnostic:

| Runner result | Verdict | Action |
|---|---|---|
| fails, output contains `TDD_STUB_NOT_IMPLEMENTED` | **red OK** | keep |
| fails without the marker (import / compile / fixture error) | **broken** | fix the test, ≤ 2 retries, the error shown |
| passes | **vacuous** — tests nothing | rewrite once, else flag |
| fails on an assertion before any stub is reached | suspicious | flag for the person |

A tested-only-the-stub suite is the **red baseline**. Advice to the person: commit it
(agents never commit) — the green phase is diffed against it.

### 4.6 deepagent_coder — green

Per spec in DEPENDS ON order: read the spec + SKELETON_FILES' comments, run TDD_TESTS,
implement, run again, until green (≤ N turns). The rules are enforced by Python, not asked:

- **tests are read-only**: a hash of every TDD_TESTS file is taken before the turn; changed →
  the change is reverted and counted as a RED FLAG attempt;
- **the contract is read-only**: a signature the tests depend on may not change (svitovyd map
  before / after) — the same;
- **no regression**: every spec already green stays green (the full suite after each spec,
  or at least the specs sharing its files);
- **done** = its tests green and the marker gone from the bodies it owned.

A wrong test → the coder writes `RED FLAG: <test> — <why, with evidence: the spec line it
contradicts / the run output>` and stops that spec. The flag goes into the spec (§5); a
person (or a later system step) corrects the SPEC, then presses **[redo]** on the test.

Known cheat to watch: hard-coding the values the test expects. Mitigations later: a held-out
acceptance case per spec the coder never sees; mutation testing after green; property
tests where the spec states a rule ("score never decreases").

## 5. What the spec file gains

New sections go **before** `SOURCE:` — alkonost's `parse_spec` reads `SOURCE:` as the last
non-empty line and must keep doing so:

```
TESTABILITY: unit
MODULE: backend

SKELETON_FILES:
- backend/src/main/java/…/AlertService.java  [created]
- backend/src/main/java/…/AlertRepository.java  [extended: findNearby]

TDD_TESTS:
- backend/src/test/java/…/AlertServiceTest.java  [red OK]  [green]
  comment: the radius must be inclusive (spec says "within 500 m") — redo 2026-11-07
- backend/src/test/java/…/AlertSubmitIT.java  [RED FLAG]
  flag: expects 201, ACCEPTANCE CRITERIA say 200 — deepagent_coder, 2026-11-08

SOURCE: [src: item_1.1.1.md#1]
```

- `TDD_TESTS` lines are written by deepagent_tdd at the end of its run, statuses updated by
  the red check and the coder;
- `comment:` under a test is the person's — **[redo]** next to the test in alkonost's spec
  view re-runs deepagent_tdd for that one file with the spec + the comment (like the existing
  `/api/spec/redo` for a spec unit); the old test file is kept as `<name>.prev` until the
  new one is red OK (as written: the old version goes to `.1bcoder/tdd/<plan>/prev/<path>`,
  not beside the test — a runner would collect a copy in the test folder;
  `/flow deepagent_tdd redo <plan> <test> --comment "…"` is the button's backend, the
  alkonost button itself is not made yet);
- a redone test resets the spec's green status: the coder must run it again.

`deepagent_task`'s board (`tasks.md`) can show per spec: skeleton ✓ · tests red ✓ · green ✓ ·
🚩 — the TDD state *is* the backlog's progress.

## 5a. The agreement: a contract before, an ontology after (2026-11-07/08, the author)

**The problem, seen live** (Example plan1, 28 specs from qwen3.6:35b): every spec good on its
own, the set contradicting itself (table `items` vs `stock_items`, `<=` vs `<`, `/low-stock` vs
`/shopping-list`). No author, model or person, reads the whole plan. A glossary was rejected (the
author): it is for people and big, 60–80 % of the source. Keywords too: a model reinvents a
concept because it does not see its relations, not for want of a word.

**Two strategies, and only these** (`_bcoder_data/flows/_agreement.py`):

- **The contract: before the work.** A free text the model writes from the task (and the levels of
  the tree): a description, an example, principles, whatever helps a small model remember at
  every step what we are doing and how. No form and no check; a person reads or edits it (the same
  `[1] go on  [2] edit  [3] …` and the `/text` editor with Ctrl+D as an agent's `--preplan`; a script
  or `--yes` does not ask, the file can be edited), then every call of the loop reads it. One per
  stage, in `.1bcoder/agreement/<plan>/`: `contract.md`, `contract_skeleton.md`, `contract_tdd.md`; a
  later stage sees the earlier ones only to write its own. `--nocontract`, `--contract FILE`.
  **Whether prose works better than a list of principles is to be studied.**
- **The ontology: after each generation.** The model writes the facts of the text just written as
  `SUBJECT :: RELATION :: OBJECT` lines (one short extra call; `--agreement-mode inline`: at the end
  of the reply; granite-code:8b broke its article when told to do both at once). Python judges
  nothing: it keeps the lines in `ontology.txt` with the ids of the parts that stated them (a part
  written again replaces its own; the part's own file stays without them, a model would read them
  twice), and shows them before the next generation: whole while they fit `--agreement N` tokens
  (default 30 % of num_ctx), else the part's own subjects and their neighbours both ways, the most
  used, then names only. `--noagreement` off.

Wired into `deepagent_tree_md`, `deepagent_md`, `deepagent_tree`, `deepagent_spec`,
`deepagent_skeleton`, `deepagent_tdd`. In parallel (`--profile`) a level or a pool reads the state at
its start. `deepagent_task` / `deepagent_merge` make no model call. Not wired: `deepagent_planning`,
`deepagent_architect`, `deepagent_code`, `deepagent_test`.

**What was tried and removed (2026-11-08).** A fixed form for the contract (STORAGE, RESPONSES,
ENTITY, ACTION, RULE) with Python rejects and coverage between the stages, and reports over the
ontology (CONFLICT, SAME?, ALIAS, UNDEFINED, a `SAME_AS` relation): my additions, never agreed,
drawn from one Flask stock app. A site of 250 static pages has no STORAGE or RESPONSES to check; five
sensible contracts of other systems (CLI, Android, JSON API, a library, a Ukrainian text) all got false
complaints. The mechanism must be universal. What the form's runs did show, on that one task with
one model: with a contract written first, plan3's articles kept one set of routes, columns and
responses where plan2's did not. Measured on a form that is gone, so it is a reason to study the free
text, not a result about it.

**Measured** (plan2, qwen2.5-coder:7b, 17 articles + 70 specs): 4.3 new facts per article, 4.8 per spec,
reuse 28 % / 42 %, 410 lines, 3.9k tokens when shown whole.

**From the literature** (a review by another LLM, `info/AGREEMENT_TEXT_MECHANISM_IDEA.md`), not used
yet: viewpoints and their overlaps (Nuseibeh, Kramer, Finkelstein 1994; Spanoudakis, Finkelstein 1999);
a DSM of parts × subjects; Generate → Unify → Improve (EMSE 2026).

## 5b. Cards instead of stubs (2026-11-08, the author; written, not yet tried on a live model)

The skeleton as written is a simplified test for Python: the project itself is meant to be made by
the person first, and stub files drag in every language's tools. Cards say what will be built, in
plain words and pseudocode, before any file of the project exists: `/flow deepagent_cards_code`, then
`/flow deepagent_card_test`. A card (`.1bcoder/cards/<plan>/code/PAYMENT.md`, its tests in `test/PAYMENT.md`) holds a head and, under
`## spec_<id>.md`, what each spec adds; the spec lists its cards, the mapping is plain. A person can read
them, and they should be fewer than real tests. What is lost: no mechanical proof at this stage, that
can come at implementation where a runner exists. To find out: whether a small model's pseudocode says
anything, and whether it implements better from a card. `deepagent_skeleton` / `deepagent_tdd` stay
until cards have shown themselves.

**The card is mandatory and detailed (the author).** A small model never makes a file from a spec. So
the chain has no path around the card, and its detail is what the work stands on. The measure of a
card (the author): a small model (qwen2.5:3b) with no context, seeing only the card, writes about 80 %
of the file; a person finishes the rest. A retelling of the spec does not pass; signatures are the main
value. Implementing from the spec alone stays only as a control in a measurement.

## 6. What else may be missing (to decide)

1. **Order and parallelism**: DEPENDS ON gives a topological order; specs with no shared
   files could run in parallel (`--profile`) — but shared skeleton files need a lock.
2. **Integration tests need infrastructure** (Postgres): Testcontainers / an in-memory DB /
   fakes — a per-module choice in `tdd.yaml`, asked in 4.1. Without it integration specs stay
   red forever for the wrong reason.
3. **Test doubles at boundaries**: a unit test of `AlertService` needs the repository mocked;
   the skeleton's interfaces (4.2) are what makes mocking possible — another reason the
   skeleton comes from the architect, not the coder.
4. **Speed on CPU**: one Gradle / Maven run is 20–60 s; run a spec's tests in one batch, keep
   the daemon, the full suite only between specs.
5. **Determinism**: tests with no network, clock or random without a seed — a rule in the
   tdd reminder, and a flaky check (a red OK test run twice must fail twice the same way).
6. **A spec that changes after its tests exist** (a RED FLAG fix): which tests are stale —
   all of the spec's, marked `[stale]`, until [redo] or a person says "still valid".
7. **Non-empty projects**: the skeleton step must find existing names first (svitovyd map,
   REUSE) and the red check must ignore tests that already exist and pass.
8. **undo**: `/flow deepagent_tdd undo <plan> [--step skeleton|tests]` deletes only files in
   `created.txt` whose hash is still the one the flow wrote (a file a person edited stays).
9. **Measure** (an exp in the exp15 line): share of specs reaching red OK, then green, per
   model (granite4.1:3b, qwen2.5-coder 3B/7B, gpt-oss:20b) and language (python,
   java-spring, kotlin-android); RED FLAGs raised — true (the test really was wrong) vs false
   (the coder could not do it and blamed the test).
