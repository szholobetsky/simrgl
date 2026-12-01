# exp20 — restoring the project's terms

python terms2.py sonar flink [--show 15]   -> exp20/terms2.md

A word w (identifier-split, stemmed, as everywhere in exp20) is a TERM of the project when, fixed
before computing anything:
  1. the code knows it: a part of an identifier the code defines (svitovyd's map of the cut, the
     same source as `svitovyd keywords index`) or a word of a tracked path;
  2. it is frequent in the tracker: at least MIN_TASKS past tasks use it;
  3. it encodes a place: there is a file or a folder f (any level) that at least MIN_SHARE of the
     past tasks using w changed, and at least MIN_LIFT times as often as past tasks in general
     change f (the lift; without it a hub such as sonar's core.properties, changed by every third
     UI task, made `button`, `help`, `title` "terms": v1, kept as terms2_v1.md).
Not boyan's vocabulary (that would test boyan on its own words).

For each task and each degraded query:
  T_i  the terms of O that are not in the degraded query (the base: what was removed or replaced)
  V_i  how many of them are among boyan's words for the degraded query (D-masks words at K + the
       3 names), the same for RM3 / random names with as many words
  R_i  = V_i / T_i; reported: the mean R_i over the tasks with T_i >= 1, and sum V / sum T.
boyan's words at K = 10 (as the product runs) and K = 20, 50 (D-masks asked for more guesses;
fastmasks.py, identical to boyan's own); RM3 and random get as many words as boyan at that K.


## sonar

407 terms (of 9520 words of past tasks). A sample, by number of past tasks:

`documentation` (401 tasks, 41% change `server/sonar-docs/`), `scanner` (387 tasks, 53% change `sonar-scanner-engine/`), `response` (302 tasks, 41% change `sonar-ws/`), `compute` (281 tasks, 37% change `server/sonar-server/src/main/java/org/sonar/server/computation/`), `endpoint` (270 tasks, 56% change `server/sonar-webserver-webapi/`), `batch` (269 tasks, 47% change `sonar-batch/src/`), `facet` (190 tasks, 41% change `server/sonar-web/src/main/js/apps/issues/`), `overview` (161 tasks, 53% change `server/sonar-web/src/main/js/apps/overview/`), `maven` (159 tasks, 36% change `sonar-batch/`), `doc` (151 tasks, 58% change `server/sonar-docs/`), `computation` (132 tasks, 38% change `server/sonar-server/src/main/java/org/sonar/server/computation/`), `release` (126 tasks, 47% change `build.gradle`), `sensor` (117 tasks, 48% change `sonar-scanner-engine/`), `tutorial` (117 tasks, 80% change `server/sonar-web/src/main/js/components/`), `menu` (97 tasks, 38% change `server/sonar-web/src/main/js/app/components/`), `audit` (30 tasks, 50% change `server/sonar-db-dao/`), `regulatory` (7 tasks, 71% change `server/sonar-web/src/main/js/app/components/nav/`), `dop` (5 tasks, 60% change `server/sonar-web/src/main/js/api/`), `rol` (47 tasks, 36% change `sonar-server/src/main/webapp/WEB-INF/app/views/`), `qualityprofile` (17 tasks, 35% change `server/sonar-server/src/main/java/org/sonar/server/qualityprofile/`), `cpd` (32 tasks, 53% change `plugins/`), `probability` (8 tasks, 38% change `server/sonar-db-dao/src/main/java/org/`), `anticipat` (5 tasks, 80% change `server/sonar-server-common/`), `eol` (9 tasks, 56% change `build.gradle`), `yarn` (9 tasks, 33% change `server/sonar-web/build.gradle`), `occurrence` (6 tasks, 33% change `server/sonar-web/src/main/js/app/theme.js`), `programmatic` (12 tasks, 67% change `sonar-core/src/main/resources/org/sonar/l10n/core.properties`), `yaml` (20 tasks, 35% change `build.gradle`), `qualitygat` (39 tasks, 54% change `sonar-ws/src/`), `converter` (8 tasks, 38% change `sonar-batch/src/main/java/org/sonar/`)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | mean R_i K=10: boyan / RM3 / random | mean R_i K=20: boyan / RM3 / random | mean R_i K=50: boyan / RM3 / random | sum V / sum T, boyan K=10 |
|---|---|---|---|---|---|---|
| O − terms (rule) | 116 | 1.97 | 0.152 / 0.088 / 0.009 | 0.194 / 0.113 / 0.013 | 0.257 / 0.170 / 0.035 | 32 / 228 = 0.140 |
| title only | 94 | 1.98 | 0.178 / 0.071 / 0.011 | 0.217 / 0.106 / 0.015 | 0.249 / 0.217 / 0.063 | 30 / 186 = 0.161 |
| qwen3.6, general words | 94 | 1.52 | 0.168 / 0.098 / 0.009 | 0.208 / 0.126 / 0.009 | 0.249 / 0.277 / 0.028 | 26 / 143 = 0.182 |
| granite 3b, simple words | 59 | 1.47 | 0.157 / 0.093 / 0.000 | 0.191 / 0.144 / 0.000 | 0.210 / 0.305 / 0.058 | 14 / 87 = 0.161 |
| ministral 3b, wrong synonyms | 114 | 1.99 | 0.053 / 0.065 / 0.006 | 0.083 / 0.090 / 0.028 | 0.127 / 0.159 / 0.064 | 15 / 227 = 0.066 |
| llama 8b, wrong synonyms | 104 | 1.78 | 0.104 / 0.108 / 0.000 | 0.145 / 0.154 / 0.014 | 0.217 / 0.255 / 0.025 | 15 / 185 = 0.081 |

### sonar: examples (random, seed 1): the lost terms → those boyan (K = 10) brought back

- SONAR-23125, O − terms (rule): lost framework, spr → back: —
- SONAR-23153, qwen3.6, general words: lost live → back: —
- SONAR-22716, ministral 3b, wrong synonyms: lost combine, graph → back: graph
- SONAR-22710, O − terms (rule): lost fallback, sidebar → back: sidebar
- SONAR-22788, title only: lost release, uri → back: —
- SONAR-23067, O − terms (rule): lost detection → back: —
- SONAR-22948, qwen3.6, general words: lost release → back: release
- SONAR-22717, ministral 3b, wrong synonyms: lost breakdown → back: —
- SONAR-22697, qwen3.6, general words: lost react, world → back: —
- SONAR-22874, qwen3.6, general words: lost live, projectmeasur → back: —
- SONAR-22315, granite 3b, simple words: lost audit, deque → back: —
- SONAR-23332, title only: lost prop → back: —

## flink

758 terms (of 13935 words of past tasks). A sample, by number of past tasks:

`python` (705 tasks, 70% change `flink-python/`), `end` (662 tasks, 33% change `flink-end-to-end-tests/`), `planner` (644 tasks, 44% change `flink-table/flink-table-planner-blink/`), `buffer` (605 tasks, 42% change `flink-runtime/src/main/java/org/apache/flink/runtime/io/`), `hive` (575 tasks, 73% change `flink-connectors/`), `yarn` (559 tasks, 51% change `flink-yarn/`), `backend` (493 tasks, 33% change `flink-runtime/src/main/java/org/apache/flink/runtime/state/`), `network` (468 tasks, 37% change `flink-runtime/src/main/java/org/apache/flink/runtime/io/`), `exec` (448 tasks, 35% change `flink-table/flink-table-planner-blink/src/`), `rest` (444 tasks, 41% change `flink-runtime/src/main/java/org/apache/flink/runtime/rest/`), `scheduler` (433 tasks, 36% change `flink-runtime/src/main/java/org/apache/flink/runtime/scheduler/`), `db` (426 tasks, 36% change `flink-state-backends/`), `web` (409 tasks, 47% change `flink-runtime-web/`), `catalog` (386 tasks, 38% change `flink-table/flink-table-api-java/src/`), `channel` (353 tasks, 43% change `flink-runtime/src/main/java/org/apache/flink/runtime/io/`), `discovery` (36 tasks, 61% change `flink-connectors/`), `deactivat` (6 tasks, 50% change `flink-tests/`), `kryo` (87 tasks, 36% change `flink-core/src/main/java/org/apache/flink/api/`), `pressur` (17 tasks, 41% change `flink-streaming-java/src/main/java/org/apache/flink/streaming/runtime/`), `pid` (42 tasks, 43% change `flink-end-to-end-tests/`), `valve` (8 tasks, 50% change `flink-streaming-java/src/main/`), `infra` (9 tasks, 33% change `tools/`), `bypas` (8 tasks, 38% change `flink-streaming-java/src/main/java/org/apache/flink/streaming/runtime/`), `preview` (5 tasks, 60% change `flink-tests/`), `fn` (11 tasks, 73% change `flink-python/`), `hop` (22 tasks, 50% change `flink-libraries/`), `representation` (56 tasks, 36% change `flink-libraries/`), `kinesalite` (8 tasks, 62% change `flink-connectors/`), `pyflink` (136 tasks, 77% change `flink-python/`), `angular` (11 tasks, 100% change `flink-runtime-web/`)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | mean R_i K=10: boyan / RM3 / random | mean R_i K=20: boyan / RM3 / random | mean R_i K=50: boyan / RM3 / random | sum V / sum T, boyan K=10 |
|---|---|---|---|---|---|---|
| O − terms (rule) | 112 | 2.17 | 0.080 / 0.105 / 0.003 | 0.115 / 0.152 / 0.005 | 0.162 / 0.213 / 0.007 | 19 / 243 = 0.078 |
| title only | 69 | 1.93 | 0.129 / 0.092 / 0.007 | 0.169 / 0.137 / 0.014 | 0.210 / 0.214 / 0.022 | 17 / 133 = 0.128 |
| qwen3.6, general words | 105 | 1.89 | 0.083 / 0.135 / 0.008 | 0.115 / 0.170 / 0.016 | 0.178 / 0.263 / 0.016 | 13 / 198 = 0.066 |
| granite 3b, simple words | 48 | 1.77 | 0.167 / 0.108 / 0.000 | 0.191 / 0.129 / 0.000 | 0.236 / 0.231 / 0.000 | 10 / 85 = 0.118 |
| ministral 3b, wrong synonyms | 113 | 2.12 | 0.024 / 0.064 / 0.006 | 0.024 / 0.099 / 0.006 | 0.049 / 0.158 / 0.031 | 4 / 239 = 0.017 |
| llama 8b, wrong synonyms | 111 | 1.91 | 0.093 / 0.093 / 0.005 | 0.135 / 0.117 / 0.014 | 0.172 / 0.193 / 0.042 | 16 / 212 = 0.075 |

### flink: examples (random, seed 1): the lost terms → those boyan (K = 10) brought back

- FLINK-36374, O − terms (rule): lost bundle, rocksdb, shortcut, statebackend → back: rocksdb
- FLINK-36217, granite 3b, simple words: lost powermock → back: —
- FLINK-36348, ministral 3b, wrong synonyms: lost consumption, credit, end, netty → back: —
- FLINK-36279, O − terms (rule): lost adaptive, rescal, rescale, scheduler → back: —
- FLINK-25920, title only: lost barrier, unalign → back: barrier
- FLINK-36348, O − terms (rule): lost channel, consumption, credit, netty, network, shuffle → back: network
- FLINK-36435, qwen3.6, general words: lost aws → back: —
- FLINK-36307, ministral 3b, wrong synonyms: lost py → back: —
- FLINK-36361, qwen3.6, general words: lost expr, rel → back: —
- FLINK-36325, qwen3.6, general words: lost rescale, st → back: —
- FLINK-36571, granite 3b, simple words: lost replicate → back: —
- FLINK-36198, qwen3.6, general words: lost hybrid, shuffle, tier → back: —

