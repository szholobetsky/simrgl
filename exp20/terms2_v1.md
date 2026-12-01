# exp20 — restoring the project's terms

python terms2.py sonar flink [--show 15]   -> exp20/terms2.md

A word w (identifier-split, stemmed, as everywhere in exp20) is a TERM of the project when, fixed
before computing anything:
  1. the code knows it: a part of an identifier the code defines (svitovyd's map of the cut, the
     same source as `svitovyd keywords index`) or a word of a tracked path;
  2. it is frequent in the tracker: at least MIN_TASKS past tasks use it;
  3. it encodes a file: among the past tasks that use it, one file was changed by at least
     MIN_SHARE of them.
Not boyan's vocabulary (that would test boyan on its own words).

For each task and each degraded query:
  T_i  the terms of O that are not in the degraded query (the base: what was removed or replaced)
  V_i  how many of them are among boyan's words for the degraded query (D-masks words at K + the
       3 names), the same for RM3 / random names with as many words
  R_i  = V_i / T_i; reported: the mean R_i over the tasks with T_i >= 1, and sum V / sum T.
boyan's words at K = 10 (as the product runs) and K = 20, 50 (D-masks asked for more guesses;
fastmasks.py, identical to boyan's own); RM3 and random get as many words as boyan at that K.


## sonar

238 terms (of 9520 words of past tasks). A sample, by number of past tasks:

`button` (284 tasks, 38% change `core.properties`), `help` (197 tasks, 35% change `core.properties`), `overview` (161 tasks, 36% change `core.properties`), `hub` (157 tasks, 34% change `core.properties`), `dev` (136 tasks, 35% change `core.properties`), `screen` (133 tasks, 38% change `core.properties`), `title` (131 tasks, 36% change `core.properties`), `label` (127 tasks, 55% change `core.properties`), `release` (126 tasks, 47% change `build.gradle`), `tooltip` (118 tasks, 58% change `core.properties`), `tutorial` (117 tasks, 53% change `core.properties`), `modal` (114 tasks, 39% change `core.properties`), `ops` (112 tasks, 38% change `core.properties`), `bitbucket` (105 tasks, 35% change `core.properties`), `word` (98 tasks, 35% change `core.properties`), `sidebar` (33 tasks, 36% change `core.properties`), `loopback` (7 tasks, 57% change `ProcessProperties.java`), `listitem` (5 tasks, 40% change `core.properties`), `xs` (5 tasks, 60% change `core.properties`), `localize` (5 tasks, 40% change `ForceAuthenticationTest.java`), `explicit` (54 tasks, 37% change `core.properties`), `dialog` (16 tasks, 44% change `core.properties`), `qualitygat` (39 tasks, 36% change `ws-qualitygates.proto`), `leader` (8 tasks, 50% change `ComputeEngineContainerImpl.java`), `instantiation` (5 tasks, 40% change `build.gradle`), `clipboard` (9 tasks, 33% change `core.properties`), `average` (8 tasks, 62% change `CoreMetrics.java`), `coefficient` (6 tasks, 33% change `IssueJsonParserTest.java`), `mybati` (11 tasks, 36% change `build.gradle`), `peek` (5 tasks, 40% change `InternalCeQueueImpl.java`)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | mean R_i K=10: boyan / RM3 / random | mean R_i K=20: boyan / RM3 / random | mean R_i K=50: boyan / RM3 / random | sum V / sum T, boyan K=10 |
|---|---|---|---|---|---|---|
| O − terms (rule) | 114 | 1.94 | 0.109 / 0.095 / 0.004 | 0.170 / 0.125 / 0.004 | 0.250 / 0.177 / 0.011 | 24 / 221 = 0.109 |
| title only | 89 | 1.78 | 0.125 / 0.065 / 0.006 | 0.167 / 0.104 / 0.008 | 0.198 / 0.199 / 0.014 | 23 / 158 = 0.146 |
| qwen3.6, general words | 81 | 1.54 | 0.190 / 0.124 / 0.016 | 0.203 / 0.151 / 0.029 | 0.254 / 0.313 / 0.064 | 28 / 125 = 0.224 |
| granite 3b, simple words | 59 | 1.17 | 0.161 / 0.110 / 0.008 | 0.178 / 0.153 / 0.008 | 0.263 / 0.347 / 0.065 | 10 / 69 = 0.145 |
| ministral 3b, wrong synonyms | 109 | 1.74 | 0.062 / 0.071 / 0.000 | 0.092 / 0.106 / 0.018 | 0.132 / 0.208 / 0.037 | 14 / 190 = 0.074 |
| llama 8b, wrong synonyms | 91 | 1.75 | 0.063 / 0.071 / 0.000 | 0.108 / 0.125 / 0.011 | 0.190 / 0.226 / 0.022 | 10 / 159 = 0.063 |

### sonar: examples (random, seed 1): the lost terms → those boyan (K = 10) brought back

- SONAR-23064, O − terms (rule): lost overall → back: —
- SONAR-22788, granite 3b, simple words: lost release → back: —
- SONAR-22948, ministral 3b, wrong synonyms: lost hub → back: —
- SONAR-19710, O − terms (rule): lost gradle → back: gradle
- SONAR-22797, title only: lost release → back: —
- SONAR-23034, O − terms (rule): lost interactive, software, tooltip → back: tooltip
- SONAR-23146, qwen3.6, general words: lost sync → back: —
- SONAR-22301, ministral 3b, wrong synonyms: lost aria, card, contrast, deque, overview → back: aria
- SONAR-22313, qwen3.6, general words: lost aria, deque → back: deque
- SONAR-22315, qwen3.6, general words: lost aria, deque → back: deque
- SONAR-23194, granite 3b, simple words: lost overall → back: —
- SONAR-22615, title only: lost modal → back: —

## flink

235 terms (of 13935 words of past tasks). A sample, by number of past tasks:

`plugin` (291 tasks, 34% change `pom.xml`), `gate` (98 tasks, 36% change `SingleInputGate.java`), `spark` (58 tasks, 34% change `sql_functions.yml`), `credit` (44 tasks, 34% change `RemoteInputChannel.java`), `materialization` (39 tasks, 33% change `ChangelogKeyedStateBackend.java`), `exclusion` (37 tasks, 38% change `pom.xml`), `japicmp` (32 tasks, 72% change `pom.xml`), `nfa` (30 tasks, 50% change `NFA.java`), `cython` (27 tasks, 33% change `setup.py`), `enforcer` (26 tasks, 42% change `pom.xml`), `datadog` (24 tasks, 58% change `DatadogHttpReporter.java`), `fabric` (24 tasks, 38% change `Fabric8FlinkKubeClient.java`), `coder` (23 tasks, 52% change `coders.py`), `conda` (22 tasks, 55% change `lint-python.sh`), `wheel` (21 tasks, 33% change `setup.py`), `keystore` (12 tasks, 50% change `SSLUtils.java`), `concatenat` (6 tasks, 50% change `CollectionFunctionsITCase.java`), `downloader` (5 tasks, 60% change `RocksDBStateDownloaderTest.java`), `updatable` (5 tasks, 40% change `UpdatableTopNFunction.java`), `microsecond` (5 tasks, 40% change `TimeUtils.java`), `shim` (15 tasks, 33% change `HiveInspectors.java`), `induc` (9 tasks, 33% change `SourceOperatorStreamTask.java`), `delimit` (12 tasks, 42% change `DelimitedInputFormat.java`), `broad` (6 tasks, 33% change `TableConfig.java`), `deadline` (5 tasks, 40% change `CommonTestUtils.java`), `abs` (6 tasks, 33% change `BuiltInMethods.scala`), `estimator` (6 tasks, 33% change `cocoa.md`), `fractional` (6 tasks, 50% change `CastFunctionITCase.java`), `retractable` (8 tasks, 50% change `RetractableTopNFunction.java`), `teardown` (5 tasks, 40% change `PrestoS3FileSystemITCase.java`)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | mean R_i K=10: boyan / RM3 / random | mean R_i K=20: boyan / RM3 / random | mean R_i K=50: boyan / RM3 / random | sum V / sum T, boyan K=10 |
|---|---|---|---|---|---|---|
| O − terms (rule) | 22 | 1.09 | 0.182 / 0.182 / 0.000 | 0.250 / 0.273 / 0.000 | 0.341 / 0.341 / 0.000 | 4 / 24 = 0.167 |
| title only | 14 | 1.00 | 0.071 / 0.143 / 0.000 | 0.143 / 0.143 / 0.000 | 0.143 / 0.143 / 0.000 | 1 / 14 = 0.071 |
| qwen3.6, general words | 19 | 1.16 | 0.105 / 0.053 / 0.000 | 0.105 / 0.158 / 0.000 | 0.105 / 0.263 / 0.000 | 2 / 22 = 0.091 |
| granite 3b, simple words | 11 | 1.00 | 0.273 / 0.182 / 0.000 | 0.273 / 0.273 / 0.000 | 0.273 / 0.273 / 0.000 | 3 / 11 = 0.273 |
| ministral 3b, wrong synonyms | 22 | 1.09 | 0.000 / 0.068 / 0.000 | 0.000 / 0.068 / 0.000 | 0.000 / 0.068 / 0.000 | 0 / 24 = 0.000 |
| llama 8b, wrong synonyms | 20 | 1.10 | 0.100 / 0.050 / 0.000 | 0.100 / 0.050 / 0.000 | 0.100 / 0.125 / 0.000 | 2 / 22 = 0.091 |

### flink: examples (random, seed 1): the lost terms → those boyan (K = 10) brought back

- FLINK-36591, O − terms (rule): lost wikipedia → back: —
- FLINK-36330, ministral 3b, wrong synonyms: lost expansion, windowstart → back: —
- FLINK-20092, llama 8b, wrong synonyms: lost plugin → back: —
- FLINK-36378, llama 8b, wrong synonyms: lost spark → back: —
- FLINK-36378, O − terms (rule): lost spark → back: —
- FLINK-36241, title only: lost concatenat → back: —
- FLINK-31380, O − terms (rule): lost enhanc → back: —
- FLINK-31380, granite 3b, simple words: lost enhanc → back: enhanc
- FLINK-36342, granite 3b, simple words: lost debloater → back: debloater
- FLINK-36245, granite 3b, simple words: lost preview → back: —
- FLINK-36591, ministral 3b, wrong synonyms: lost wikipedia → back: —
- FLINK-35709, qwen3.6, general words: lost cta → back: —

