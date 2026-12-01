# exp17.5 — the smallest vocabulary (anchors): names from the files and Jira that explain the tasks

Files reachable through the vocabulary: 1864 of 5972 (31%).

5972 files; learned on 4065 past tasks (<= 40 files), measured on 100 future tasks (exp16.5). Candidates: 1520 names (a name = a word + the files it points to; path / code / jira). A name explains a task by Dice (F1) of their file sets; a vocabulary by its best name.

## How large must the vocabulary be (greedy, on the past tasks)

| names | mean best Dice, past tasks | mean best Dice, future tasks |
|---|---|---|
| 10 | 0.162 | 0.116 |
| 25 | 0.230 | 0.212 |
| 50 | 0.277 | 0.271 |
| 100 | 0.327 | 0.354 |
| 150 | 0.352 | 0.451 |
| 200 | 0.367 | 0.487 |
| 300 | 0.386 | 0.496 |
| 352 | 0.394 | 0.504 |
| all 1520 candidates (no choice) | | 0.528 |

## Against the trees and folders (future tasks, the best single name / node)

| names | how many | mean best Dice | tasks with Dice ≥ 0.5 |
|---|---|---|---|
| **the vocabulary** | 352 | **0.504** | 56 |
| every folder | 353 | 0.114 | 3 |
| every node of the change tree (v2, exp17.1) | 538 | 0.201 | 3 |
| every node of the band tree (v3.1, exp17.2) | 762 | 0.266 | 17 |

Sources of the chosen names: anchor 352

## The first 40 names (in the order chosen — each the largest gain)

| # | name | files | layer by size | nested depth | parent |
|---|---|---|---|---|---|
| 1 | anchor:createfunctionstatementsegment | 8 | fine | 2 | anchor:unordered |
| 2 | anchor:quiet | 2 | fine | 1 | anchor:commands |
| 3 | anchor:joinclausesegment | 2 | fine | 1 | anchor:sampling |
| 4 | anchor:checking | 5 | fine | 0 | — |
| 5 | anchor:extend | 2 | fine | 1 | anchor:possible |
| 6 | anchor:analyzer | 3 | fine | 0 | — |
| 7 | anchor:runaway | 2 | fine | 1 | anchor:unparsable |
| 8 | anchor:procedures | 3 | fine | 2 | anchor:unreserved |
| 9 | anchor:threads | 2 | fine | 1 | anchor:node |
| 10 | anchor:permission | 6 | fine | 2 | anchor:unordered |
| 11 | anchor:correlated | 5 | fine | 0 | — |
| 12 | anchor:tox | 3 | fine | 0 | — |
| 13 | anchor:correlation | 2 | fine | 0 | — |
| 14 | anchor:information | 3 | fine | 0 | — |
| 15 | anchor:collationreferencesegment | 2 | fine | 3 | anchor:createfunctionstatementsegment |
| 16 | anchor:mask | 3 | fine | 0 | — |
| 17 | anchor:untaken | 2 | fine | 1 | anchor:reindent |
| 18 | anchor:stable_version | 2 | fine | 0 | — |
| 19 | anchor:primitivetypesegment | 4 | fine | 1 | anchor:dialect |
| 20 | anchor:ctedefinitionsegment | 3 | fine | 2 | anchor:unordered |
| 21 | anchor:failed | 2 | fine | 1 | anchor:unparsable |
| 22 | anchor:workflows | 15 | fine | 1 | anchor:github |
| 23 | anchor:dialect | 114 | middle | 0 | — |
| 24 | anchor:withcompoundstatementsegment | 2 | fine | 3 | anchor:deletestatementsegment |
| 25 | anchor:warn | 7 | fine | 0 | — |
| 26 | anchor:based | 2 | fine | 1 | anchor:repr |
| 27 | anchor:installed | 2 | fine | 0 | — |
| 28 | anchor:rf03 | 2 | fine | 0 | — |
| 29 | anchor:contributing | 7 | fine | 2 | anchor:guides |
| 30 | anchor:preceding | 5 | fine | 0 | — |
| 31 | anchor:cv11 | 2 | fine | 0 | — |
| 32 | anchor:requirements | 2 | fine | 0 | — |
| 33 | anchor:characters | 3 | fine | 0 | — |
| 34 | anchor:al07 | 2 | fine | 0 | — |
| 35 | anchor:respace | 5 | fine | 0 | — |
| 36 | anchor:rf01 | 3 | fine | 0 | — |
| 37 | anchor:st03 | 3 | fine | 0 | — |
| 38 | anchor:st11 | 2 | fine | 0 | — |
| 39 | anchor:rf06 | 3 | fine | 0 | — |
| 40 | anchor:selection | 2 | fine | 0 | — |

## Layers

- nested: 308 roots; depth distribution 0: 308, 1: 32, 2: 9, 3: 3; children per parent — median 1, max 5
- flat by size: fine 322, middle 30; by source: anchor 352

## AL06 (src/sqlfluff/rules/aliasing/AL06.py)

names of the vocabulary that hold it: anchor:eval (85)

- chain: anchor:eval

total 9 s
