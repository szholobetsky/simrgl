# exp20 — restoring the terms after a controlled substitution

python subst_eval.py sonar flink [--tag ministral3b]   -> exp20/subst_eval_<tag>.md

Degraded queries: S_syn / S_gen / S_desc (only the terms replaced: synonym, generic word, description;
subst.py) and, for reference, OT (the terms removed by rule, queries2.jsonl). The measure and the
translators are terms3 / terms4's, one budget in stems S = the stems of boyan's list:
  the ablation of boyan: DM (its D-masks words alone, up to S stems), NM (its 3 names alone — a
  smaller budget), V4 (the vote with DM's K words and NM as two lists, beside RM3 and E3);
  B, RM3, RND, E2 (each foreign word of the query vs each code word alone — here the foreign words
  are mostly the substitutes), E3 (the query vs each code word's context), V3 (votes of B / RM3 / E3,
  then each one's best in turns), V(B,RM3), V(B,E3), ORACLE (best of B / RM3 / E3 per task).
Also: the manipulation check (how many of O's terms the substitute text still holds), and the
precision by votes. Paired Wilcoxon against RM3.


## sonar

Substitutions: 200 tasks, 124 with terms; in 9 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### sonar, K = 10: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 116 | 1.97 | 0.152 (0.07) | 0.149 (0.065) | 0.047 (0.13) | 0.085 | 0.009 (0.001) | 0.038 (0.11) | 0.046 (0.069) | 0.134 (0.068) | 0.147 (0.036) | 0.127 (0.11) | 0.117 (0.25) | 0.240 |
| terms → synonym | 118 | 2.07 | 0.270 (0.096) | 0.253 (0.23) | 0.036 (5.8e-06) | 0.207 | 0.010 (3.9e-07) | 0.052 (0.00017) | 0.157 (0.23) | 0.350 (1.1e-05) | 0.367 (1.3e-06) | 0.320 (3.5e-05) | 0.298 (0.025) | 0.406 |
| terms → generic word | 118 | 2.12 | 0.277 (0.096) | 0.264 (0.24) | 0.046 (1.4e-05) | 0.217 | 0.010 (2.3e-07) | 0.063 (0.00056) | 0.136 (0.053) | 0.350 (3.4e-05) | 0.337 (0.00014) | 0.334 (3.2e-05) | 0.296 (0.061) | 0.399 |
| terms → description | 117 | 2.08 | 0.285 (0.18) | 0.287 (0.21) | 0.048 (5.5e-06) | 0.234 | 0.016 (5.5e-08) | 0.034 (1.4e-06) | 0.140 (0.025) | 0.327 (0.004) | 0.328 (0.0033) | 0.331 (0.0021) | 0.310 (0.058) | 0.430 |

#### sonar, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.011 (44 / 3998) | 0.054 (10 / 185) | 0.000 (0 / 4) |
| terms → synonym | 0.013 (52 / 3953) | 0.170 (37 / 218) | 0.235 (4 / 17) |
| terms → generic word | 0.015 (61 / 3946) | 0.142 (32 / 226) | 0.250 (4 / 16) |
| terms → description | 0.016 (62 / 3916) | 0.137 (31 / 226) | 0.357 (5 / 14) |
| all | 0.014 (219 / 15813) | 0.129 (110 / 855) | 0.255 (13 / 51) |

### sonar, K = 20: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 116 | 1.97 | 0.194 (0.056) | 0.174 (0.1) | 0.047 (0.026) | 0.113 | 0.013 (0.00086) | 0.038 (0.019) | 0.113 (0.99) | 0.190 (0.031) | 0.213 (0.0065) | 0.203 (0.012) | 0.191 (0.051) | 0.324 |
| terms → synonym | 118 | 2.07 | 0.303 (0.23) | 0.288 (0.44) | 0.036 (1.2e-07) | 0.258 | 0.013 (1.3e-08) | 0.060 (8.6e-06) | 0.215 (0.35) | 0.396 (2.5e-05) | 0.401 (9.6e-06) | 0.341 (0.001) | 0.358 (0.0086) | 0.468 |
| terms → generic word | 118 | 2.12 | 0.328 (0.061) | 0.314 (0.14) | 0.046 (8.8e-07) | 0.250 | 0.020 (8e-08) | 0.063 (5.8e-05) | 0.179 (0.13) | 0.392 (2.1e-05) | 0.409 (3.6e-06) | 0.368 (0.00013) | 0.337 (0.021) | 0.473 |
| terms → description | 117 | 2.08 | 0.346 (0.039) | 0.327 (0.12) | 0.048 (6.3e-07) | 0.259 | 0.023 (1.5e-08) | 0.051 (1.2e-06) | 0.206 (0.22) | 0.412 (4.5e-06) | 0.417 (1.7e-06) | 0.389 (8.1e-05) | 0.377 (0.0039) | 0.499 |

#### sonar, K = 20: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.007 (48 / 6844) | 0.042 (17 / 409) | 0.087 (2 / 23) |
| terms → synonym | 0.008 (56 / 6799) | 0.085 (40 / 472) | 0.217 (10 / 46) |
| terms → generic word | 0.010 (67 / 6835) | 0.086 (40 / 466) | 0.162 (6 / 37) |
| terms → description | 0.010 (67 / 6775) | 0.085 (40 / 472) | 0.237 (9 / 38) |
| all | 0.009 (238 / 27253) | 0.075 (137 / 1819) | 0.188 (27 / 144) |

### sonar, K = 50: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 116 | 1.97 | 0.257 (0.025) | 0.234 (0.083) | 0.047 (0.00055) | 0.161 | 0.035 (0.00073) | 0.051 (0.0036) | 0.156 (0.85) | 0.317 (2.3e-05) | 0.326 (8.5e-06) | 0.275 (0.00052) | 0.260 (0.025) | 0.397 |
| terms → synonym | 118 | 2.07 | 0.387 (0.22) | 0.363 (0.49) | 0.036 (4e-10) | 0.337 | 0.032 (2.2e-09) | 0.080 (3e-07) | 0.282 (0.24) | 0.482 (4.1e-05) | 0.489 (1.9e-05) | 0.419 (0.0076) | 0.435 (0.023) | 0.553 |
| terms → generic word | 118 | 2.12 | 0.413 (0.054) | 0.383 (0.25) | 0.046 (1.7e-09) | 0.330 | 0.040 (5.8e-09) | 0.083 (1.1e-06) | 0.267 (0.16) | 0.478 (3.6e-05) | 0.490 (1.1e-05) | 0.437 (0.00096) | 0.436 (0.016) | 0.562 |
| terms → description | 117 | 2.08 | 0.406 (0.34) | 0.387 (0.61) | 0.048 (3.2e-10) | 0.363 | 0.033 (8.2e-11) | 0.081 (2.5e-08) | 0.290 (0.092) | 0.510 (0.00017) | 0.522 (6.1e-05) | 0.467 (0.0024) | 0.472 (0.02) | 0.577 |

#### sonar, K = 50: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.004 (53 / 14873) | 0.024 (30 / 1262) | 0.040 (4 / 100) |
| terms → synonym | 0.004 (61 / 14893) | 0.037 (54 / 1459) | 0.144 (19 / 132) |
| terms → generic word | 0.004 (63 / 14961) | 0.040 (57 / 1426) | 0.133 (18 / 135) |
| terms → description | 0.004 (59 / 14935) | 0.044 (62 / 1408) | 0.136 (18 / 132) |
| all | 0.004 (236 / 59662) | 0.037 (203 / 5555) | 0.118 (59 / 499) |

### sonar: examples (random, seed 1; K = 10)

- SONAR-22939, terms → synonym: lost compute, scanner, sensor, spr, yaml; foreign words s6437, micronaut, illegalstateexception → B: scanner; RM3: —; E2: —; E3: —; V3: scanner
- SONAR-22873, terms → description: lost live; foreign words — → B: live; RM3: —; E2: —; E3: —; V3: live
- SONAR-22708, terms → synonym: lost banner, dismissable, doc; foreign words — → B: —; RM3: —; E2: doc; E3: dismissable; V3: —
- SONAR-22325, terms → generic word: lost aria, audit, deque, wildcard; foreign words a11y, assiociated → B: deque; RM3: aria; E2: —; E3: —; V3: —
- SONAR-22886, terms → synonym: lost detection, inter; foreign words mutual, procedural → B: —; RM3: detection; E2: —; E3: detection; V3: detection
- SONAR-22495, terms → description: lost preview; foreign words pynb, others → B: —; RM3: —; E2: —; E3: —; V3: —
- SONAR-23343, terms → generic word: lost regulatory; foreign words — → B: —; RM3: —; E2: regulatory; E3: regulatory; V3: regulatory
- SONAR-22296, terms → description: lost audit, deque, sidebar; foreign words a11y, firm, examination → B: —; RM3: —; E2: —; E3: —; V3: —
- SONAR-23149, terms → description: lost cpd; foreign words — → B: —; RM3: —; E2: —; E3: —; V3: —
- SONAR-22970, terms → generic word: lost eslint, hook, react, router, spr; foreign words rafz, sentry, storybook, joyride → B: —; RM3: react; E2: —; E3: —; V3: react
- SONAR-23207, terms → synonym: lost telemetry; foreign words — → B: telemetry; RM3: telemetry; E2: —; E3: —; V3: telemetry
- SONAR-22807, terms → synonym: lost synchroniz, synchronization; foreign words coordinating, needed, coordination → B: synchroniz, synchronization; RM3: synchroniz, synchronization; E2: synchronization; E3: —; V3: synchroniz, synchronization
- SONAR-22473, terms → description: lost documentation; foreign words gets → B: —; RM3: —; E2: —; E3: —; V3: —
- SONAR-22486, terms → synonym: lost membership, scim; foreign words affiliation → B: —; RM3: —; E2: —; E3: —; V3: —
- SONAR-23034, terms → generic word: lost interactive; foreign words — → B: interactive; RM3: interactive; E2: —; E3: —; V3: interactive

