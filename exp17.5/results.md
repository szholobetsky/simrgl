# exp17.5 — the smallest vocabulary (all): names from the files and Jira that explain the tasks

Files reachable through the vocabulary: 1080 of 5972 (18%).

5972 files; learned on 4065 past tasks (<= 40 files), measured on 100 future tasks (exp16.5). Candidates: 4344 names (a name = a word + the files it points to; path / code / jira). A name explains a task by Dice (F1) of their file sets; a vocabulary by its best name.

## How large must the vocabulary be (greedy, on the past tasks)

| names | mean best Dice, past tasks | mean best Dice, future tasks |
|---|---|---|
| 10 | 0.242 | 0.202 |
| 25 | 0.326 | 0.271 |
| 50 | 0.392 | 0.359 |
| 100 | 0.461 | 0.424 |
| 150 | 0.500 | 0.482 |
| 200 | 0.525 | 0.537 |
| 300 | 0.556 | 0.575 |
| 400 | 0.576 | 0.606 |
| all 4344 candidates (no choice) | | 0.671 |

## Against the trees and folders (future tasks, the best single name / node)

| names | how many | mean best Dice | tasks with Dice ≥ 0.5 |
|---|---|---|---|
| **the vocabulary** | 400 | **0.606** | 69 |
| every folder | 353 | 0.114 | 3 |
| every node of the change tree (v2, exp17.1) | 538 | 0.201 | 3 |
| every node of the band tree (v3.1, exp17.2) | 762 | 0.266 | 17 |

Sources of the chosen names: jira 245, code 80, path 75

## The first 40 names (in the order chosen — each the largest gain)

| # | name | files | layer by size | nested depth | parent |
|---|---|---|---|---|---|
| 1 | jira:complete | 5 | fine | 2 | jira:grammars |
| 2 | jira:field | 2 | fine | 2 | jira:bugfixes |
| 3 | jira:enable | 18 | fine | 0 | — |
| 4 | code:loaddatasegment | 2 | fine | 1 | jira:inheritance |
| 5 | jira:basic | 2 | fine | 1 | jira:assignment |
| 6 | jira:read | 3 | fine | 1 | jira:enable |
| 7 | jira:allows | 2 | fine | 3 | jira:complete |
| 8 | jira:coveralls | 4 | fine | 0 | — |
| 9 | jira:extend | 2 | fine | 1 | jira:include |
| 10 | code:bracketedarguments | 4 | fine | 0 | — |
| 11 | code:metaclass | 2 | fine | 1 | jira:l009 |
| 12 | jira:jinjatracer | 4 | fine | 1 | jira:template |
| 13 | jira:a3 | 4 | fine | 0 | — |
| 14 | code:lambda | 7 | fine | 0 | — |
| 15 | jira:xml | 2 | fine | 1 | jira:period |
| 16 | jira:readme | 2 | fine | 0 | — |
| 17 | code:selection | 2 | fine | 1 | jira:templater |
| 18 | code:parameterized | 3 | fine | 0 | — |
| 19 | jira:sqlfluffignore | 2 | fine | 2 | jira:processes |
| 20 | jira:inheritance | 14 | fine | 0 | — |
| 21 | code:threads | 2 | fine | 2 | jira:dir |
| 22 | jira:datashare | 2 | fine | 0 | — |
| 23 | jira:st05 | 2 | fine | 1 | jira:l042 |
| 24 | jira:run | 2 | fine | 1 | jira:coveralls |
| 25 | jira:prefer | 4 | fine | 1 | jira:words |
| 26 | jira:functionality | 3 | fine | 1 | jira:operators |
| 27 | jira:l044 | 5 | fine | 0 | — |
| 28 | jira:prep | 9 | fine | 0 | — |
| 29 | jira:lt09 | 2 | fine | 1 | jira:targets |
| 30 | code:quiet | 2 | fine | 2 | jira:read |
| 31 | jira:perf | 17 | fine | 0 | — |
| 32 | jira:target_lag | 3 | fine | 0 | — |
| 33 | jira:page | 3 | fine | 0 | — |
| 34 | jira:dot | 2 | fine | 2 | jira:rf01 |
| 35 | jira:bugfixes | 5 | fine | 1 | jira:improvements |
| 36 | code:untaken | 2 | fine | 2 | jira:lt02 |
| 37 | code:maptypeschemasegment | 3 | fine | 0 | — |
| 38 | code:undrop | 2 | fine | 0 | — |
| 39 | jira:varying | 3 | fine | 1 | jira:pg |
| 40 | jira:l043 | 2 | fine | 1 | jira:simple |

## Layers

- nested: 285 roots; depth distribution 0: 285, 1: 99, 2: 15, 3: 1; children per parent — median 1, max 7
- flat by size: fine 386, middle 14; by source: jira 245, code 80, path 75

## AL06 (src/sqlfluff/rules/aliasing/AL06.py)

names of the vocabulary that hold it: none


total 15 s
