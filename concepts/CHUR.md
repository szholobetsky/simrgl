# CHUR — the professional experience logger

> Concept, 2026-12-13. Nothing implemented yet. Name: Чур — the guardian of the home and of the
> memory of the ancestors. `chur` was free on PyPI on 2026-12-13 (`pip index versions chur`: no
> distribution).
>
> Rewritten the same day after the author's turn: the task cannot be gathered automatically — **a
> person creates it**, and creating it is the first step towards finishing it. chur = PEA on md
> files, universal as a todo list; **a schema of entities, integrations, reports, encryption make
> it an АРМ (automated workplace) — built per order, for one kind of work.** An earlier version
> (chur gathering everything by a key from 1bcoder, vyrii, alkonost, yasna) is kept below as the
> integration layer (§9), no longer the core.
>
> **Minimal version built the same day** (`C:\Projects\chur`, not published): no database at all — the
> files read again per request; `chur.config` + `template.md` + `projects/`; sections `## MAIN` (fields),
> `## PLAN`, `## LOG`; see AGENTS.md's tool table. The rest of this document (index.db, integrations) stays a
> concept.
>
> **Status (2026-12-13, evening): in the pantheon** — built minimal the same day (`C:\Projects\chur`, no
> database at all, stores by folder), liked in use, added to panteon. The note that follows is the morning's.
>
> **Status (2026-12-13, the author): parked — not in the pantheon for now.** The author showed PEA
> (the OpenOffice Base one) to ~50 developers: finding old tasks fast pleased everyone, motivated
> no one — a local Jira and each one's own habits were enough. Decided: a project = a folder with
> `project.md`; fields as `KEY: value` lines; **entities out of scope**; the database as small as
> possible — only for filtering and sorting (§6).

## 1. Where it comes from

The dissertation grew out of a database the author kept at every job: every task he was given,
how he did it (which modules changed), and what came with it — servers, service names,
instructions, contacts. Called the **Professional Experience Aggregator (PEA)**.

| PEA | Good | Failed |
|---|---|---|
| OpenOffice Base: 12 forms, 5 Python scripts, Basic macros; read Jira itself | searchable; the company's own keys (client + version: `CTV + 6.03.22`) | the schema was that one company's |
| a plain text file | cheapest to write | next to impossible to search |
| Oracle APEX in the cloud | open from anywhere, fast, good-looking | the cloud deleted the database — a year of work gone; keys there were git tags / releases |

chur: the text of the second, the search and the keys of the first, the reach of the third — in
files the person owns.

## 2. The task is a semantic unit of intention

A day is full of actions; analysed, they group into a few intentions — talking to management,
solving the current task, testing and closing the previous one. **The criterion that groups the
actions around a task is the unit of meaning, and it cannot be extracted automatically.** Naming
the task is the beginning of the movement to its end. So the person creates it — a researcher with
no Jira too: is this research, UX work, an article, a talk at a conference?

Then the work goes: **create the project → fill its fields → write a plan → go by the plan, writing
down what is found.** A plan written by an LLM (khors over the same md file) is welcome; the file
is the person's.

## 3. The layers

| Layer | What | Where |
|---|---|---|
| **core** | md files (the single source of truth) + an index in SQLite rebuilt from them + CLI | `chur` |
| **UI** | CRUD of projects, field values, full-text search with places; khors as the editor | a separate project (§8) |
| integrations | "→ chur" from vyrii / khors / alkonost / 1bcoder, yasna by key and folder, git branch → key | later (§9) |
| **АРМ** | a schema of entities for one role, a richer SQLite layer, Python integrations (Jira, mail, reports, queries, analytics), encryption of sensitive data | per order — the business offer (§10) |

The bare chur ends at the first two layers. Everything that would make it fit one role and not
another belongs to an АРМ.

## 4. The project file

A project = a folder; its head file `project.md` is created from the store's config with every
field present and empty:

```
# Prepare the talk for the conference X

DATE: 2026-12-13
DEADLINE: 2027-02-01
STATUS: active
ASSIGNEE: <name>
KEYWORDS: talk, small models, harness

CLIENT:
VERSION:
EPIC: dissertation

## Plan
- [ ] prepare the data
  - [x] export exp19 grades - grades.md, 10 models
- [ ] analyse the experiment reports
- [ ] slides

## Log
- 2026-12-13 the abstract accepted; 15 minutes + 5 questions

## Contacts
| name | role | where |
|---|---|---|
| <name> | programme chair | <mail> |
```

- **Mandatory (proposed by chur, the same for every store):** `name` (the `#` heading), `DATE`,
  `DEADLINE`, `STATUS`, `ASSIGNEE`, `KEYWORDS`. Shown as missing when empty, never blocking.
- **Custom, not mandatory:** listed in the store's config; written into a new project's file empty.
  `KEY: value` lines before the first `##` (as 1bcoder's `/note`, `note_store.py`).
- **Plan** — the checklist with two natures: what to do (nested, `[ ]` / `[x]`) and, after ` - `,
  what was found there. The same shape 1bcoder's `--done` agents write (a step + `DONE:` conclusion).
- **Any other `##` section** is free: a log, notes, an LLM answer or its summary.
- **Custom lists** = markdown tables or lists under a heading — plain text, searched as text.
  Entities (tables with ID, PROJECT_ID, … the same in every file) are **out of scope** (decided):
  they belong to an АРМ.
- Other `.md` files in the project's folder belong to the project and are searched too.
- **No encryption; open text** (decided). Secrets live in a password manager; the file holds where
  (`password: KeePass entry "…"`). A disclaimer in the UI and in `chur new`: *"chur does not encrypt
  anything; what you write is stored as open text. Keep secrets in a password manager."*

## 5. The store and its config

```
~/.chur/<store>/              ← the global store (-g); or <folder>/.chur/<store>/
  config.json                 ← custom fields, suggested statuses (proposal below)
  projects/
    2026-12-13_conference-x/
      project.md
      notes.md …
  index.db                    ← derived; never synced, never edited by hand
```

```json
{
  "custom_fields": ["CLIENT", "VERSION", "EPIC"],
  "statuses": ["new", "active", "waiting", "done", "dropped"]
}
```

`statuses` is a suggestion for the UI's list; any value written in a file is accepted and shows up
in the values view.

## 6. The index (SQLite)

**md files are the truth; `index.db` can be deleted at any time and rebuilt.**

Incremental scan (`chur index [path] [-g]`, and the UI before each answer or on a button):

1. walk the store; for each `.md`: `stat` → (mtime, size);
2. unchanged against the `file` table → nothing is touched;
3. changed or new → in one transaction delete the file's rows and insert them again;
4. a file gone from disk → its rows deleted.

A `stat` of a few thousand files takes milliseconds, so rescanning often is cheap.

**One table and its full-text index — nothing that grows into more tables** (2026-12-13):

```sql
project (path PRIMARY KEY, mtime, size,
         name, date, deadline, status, assignee,
         keywords TEXT,   -- JSON array, from "KEYWORDS: a, b, c"
         fields   TEXT,   -- JSON object of the custom fields
         body     TEXT)   -- the text of every .md of the project
project_fts USING fts5(name, body, content='project')
```

The distinct values come from the same table — no keyword table:

```sql
SELECT k.value, count(*) FROM project, json_each(project.keywords) k GROUP BY 1;   -- keywords
SELECT f.key, f.value, count(*) FROM project, json_each(project.fields) f GROUP BY 1, 2;  -- custom fields
SELECT status, count(*) FROM project GROUP BY 1;                                    -- mandatory ones
```

(checked on SQLite in Python 2026-12-13). A changed project = its one row replaced.

Full-text search: FTS5 finds the projects (`snippet()` shows a piece); the lines where the word
stands are found in the project's files by Python at answer time — no table of lines.

Even this is optional: for a few hundred projects a Python scan of the files at each request is
fast enough, and the db can wait until it is needed.

**SQLite, not DuckDB** (2026-12-13): FTS5 is built in and updates row by row (DuckDB's full-text
index must be rebuilt whole after a change); many small writes and point lookups are SQLite's
strength, columnar analytics DuckDB's; SQLite is in Python's standard library (phones, panteon) and
already used across the pantheon (boyan's tasks.db, vyrii's history.db, yasna). An АРМ that needs
heavy analytics can read the same file from DuckDB (`ATTACH … (TYPE sqlite)`).

## 7. CLI (the core)

`chur new "<name>" [--store S] [KEY=value …]` (creates the folder + `project.md` from the config,
prints the path) · `chur index [path] [-g]` · `chur find <words> [KEY=value …]` (places, as the UI)
· `chur list [--status S] [--missing]` · `chur values [FIELD]` (the `field_values` view) ·
`chur show <project>`.

## 8. The UI — a separate project

The core has no web code; the UI is its own package over the core's library (the name is open). It
shows:

- projects: create, open, edit (khors as the editor — the files are md), archive / delete;
- the head as a form: mandatory + custom fields, each with a list of the values already used
  (`field_values`), any value accepted;
- the plan with checkboxes (a tick changes the line in the file);
- full-text search with the places (§6);
- filters by any field; values per field;
- the disclaimer (§4).

Flask + waitress, netguard, 127.0.0.1, as every pantheon UI; also mountable as a Blueprint
(vyrii, alkonost — the "Chur page" decided earlier, as khors is mounted).

## 9. Integrations (later; the earlier version of this concept)

Kept from the first versions of the day, now an optional layer over the core:

- **"→ chur"** (decided): in vyrii under a chat message, in khors, alkonost, 1bcoder (`/chur
  <project> $`): the text goes into a project's file as a log entry with its source and date.
- **yasna**: the sessions of other agents for a project — by its key, or by folder (yasna's CWD
  filter, `searcher.find(query, scope=<path>)`); in the UI a search panel.
- **key from the git branch**, vyrii chats named with the key, 1bcoder `/proj` contexts, alkonost
  tasks — read and linked from the project's page.
- **sync**: Syncthing or git (a bare repo on panteon); `index.db` not synced. One file per project
  can clash when edited on two machines at once (Syncthing keeps both, one as a `.sync-conflict`
  file) — acceptable for one person; an entry-per-file layout only if it hurts.

## 10. The АРМ — what is built per order

For one role (a doctor's office, an agronomist, a support team, a researcher's lab): entities with
a real schema (patients ↔ visits, fields ↔ treatments), forms, integrations (the tracker, mail,
registries, eHealth), reports and queries, analytics, encryption of sensitive fields, the
pantheon's search tools (simargl, boyan, magura) over the role's history. chur's files can stay
underneath as the free text of the work. This is the offer on the site: "the core is chur; your
workplace is built for your work".

## 11. Where it may matter (the author's doubts, 2026-12-13)

PEA failed with developers because for them the record is extra work: the tracker already is their
record. It may hold where **the record is the job itself**:

- an account manager (CRM): every contact with a client must be written anyway;
- an executor of orders (доручення): status and report are the output;
- a researcher with no tracker: experiments, articles, talks — the author himself;
- as the project file of a local agent: `project.md` is plain text a small model can read as its
  context (the bedding, `CONTEXT_BEDDING.md`).

So chur is less a product to sell than **a component**: the project file + its index, reused inside
an АРМ. Open: does it enter the pantheon at all, or stay the author's own tool.

## 12. Steps

0. Only if it is taken up again: use it alone first (the author's research), a few months.
1. Core: the file format, `new`, the incremental index, `find`, `list`, `values`; tests.
2. UI: CRUD, the head form with values, the plan's checkboxes, search with places.
3. "→ chur" from vyrii and 1bcoder.
4. The other integrations (§9).
5. The first АРМ — for whoever orders one (or the author's own research as the first case).
