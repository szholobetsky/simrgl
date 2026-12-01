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

### sonar, K = 50: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 116 | 1.97 | 0.234 (0.12) | 0.234 (0.12) | 0.047 (0.00043) | 0.167 | 0.035 (0.00055) | 0.051 (0.0027) | 0.156 (0.75) | 0.303 (0.0002) | 0.322 (4.3e-05) | 0.267 (0.0028) | 0.258 (0.038) | 0.383 |
| terms → synonym | 118 | 2.07 | 0.363 (0.42) | 0.363 (0.42) | 0.036 (5.8e-10) | 0.333 | 0.034 (2.6e-09) | 0.080 (5.2e-07) | 0.282 (0.27) | 0.470 (5.4e-05) | 0.478 (1.9e-05) | 0.416 (0.0064) | 0.432 (0.02) | 0.531 |
| terms → generic word | 118 | 2.12 | 0.383 (0.25) | 0.383 (0.25) | 0.046 (1.7e-09) | 0.330 | 0.037 (5.2e-09) | 0.083 (1.1e-06) | 0.267 (0.16) | 0.471 (7.4e-05) | 0.478 (2.6e-05) | 0.430 (0.0019) | 0.422 (0.033) | 0.542 |
| terms → description | 117 | 2.08 | 0.383 (0.73) | 0.383 (0.73) | 0.048 (2.8e-10) | 0.365 | 0.033 (7.8e-11) | 0.081 (2.5e-08) | 0.290 (0.083) | 0.507 (0.00027) | 0.519 (9.6e-05) | 0.461 (0.0051) | 0.472 (0.023) | 0.561 |

#### sonar, K = 50: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.003 (50 / 14593) | 0.023 (28 / 1240) | 0.044 (4 / 90) |
| terms → synonym | 0.004 (60 / 14502) | 0.036 (50 / 1407) | 0.148 (19 / 128) |
| terms → generic word | 0.004 (64 / 14549) | 0.038 (53 / 1384) | 0.135 (17 / 126) |
| terms → description | 0.004 (59 / 14458) | 0.042 (57 / 1354) | 0.148 (19 / 128) |
| all | 0.004 (233 / 58102) | 0.035 (188 / 5385) | 0.125 (59 / 472) |

### sonar: examples (random, seed 1; K = 10)


## flink

Substitutions: 200 tasks, 100 with terms; in 12 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### flink, K = 50: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.164 (0.14) | 0.164 (0.14) | 0.011 (1.7e-07) | 0.213 | 0.007 (7.9e-08) | 0.021 (3.7e-07) | 0.079 (0.00028) | 0.214 (0.87) | 0.208 (0.74) | 0.233 (0.43) | 0.157 (0.094) | 0.305 |
| terms → synonym | 86 | 1.88 | 0.282 (0.074) | 0.282 (0.074) | 0.009 (2.9e-09) | 0.370 | 0.023 (8e-09) | 0.063 (1e-06) | 0.197 (0.0035) | 0.443 (0.046) | 0.448 (0.02) | 0.418 (0.18) | 0.323 (0.43) | 0.513 |
| terms → generic word | 87 | 1.90 | 0.206 (0.015) | 0.206 (0.015) | 0.006 (7.3e-09) | 0.338 | 0.027 (3.4e-08) | 0.068 (4.5e-05) | 0.220 (0.043) | 0.408 (0.038) | 0.409 (0.037) | 0.364 (0.47) | 0.287 (0.34) | 0.488 |
| terms → description | 88 | 1.89 | 0.219 (0.012) | 0.219 (0.012) | 0.009 (5e-09) | 0.346 | 0.012 (5.7e-09) | 0.027 (1.3e-07) | 0.176 (0.0027) | 0.429 (0.0064) | 0.411 (0.045) | 0.386 (0.16) | 0.292 (0.31) | 0.479 |

#### flink, K = 50: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.003 (49 / 14466) | 0.024 (22 / 904) | 0.143 (6 / 42) |
| terms → synonym | 0.004 (47 / 11057) | 0.040 (33 / 827) | 0.127 (8 / 63) |
| terms → generic word | 0.004 (46 / 11214) | 0.037 (31 / 837) | 0.093 (5 / 54) |
| terms → description | 0.004 (47 / 11411) | 0.037 (30 / 821) | 0.082 (4 / 49) |
| all | 0.004 (189 / 48148) | 0.034 (116 / 3389) | 0.111 (23 / 208) |

### flink: examples (random, seed 1; K = 10)


## sqlfluff

Substitutions: 200 tasks, 199 with terms; in 58 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### sqlfluff, K = 50: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 185 | 3.19 | 0.157 (0.076) | 0.157 (0.076) | 0.010 (5.2e-09) | 0.112 | 0.010 (7.7e-09) | 0.051 (0.00054) | 0.126 (0.47) | 0.163 (0.0062) | 0.163 (0.011) | 0.152 (0.016) | 0.165 (0.03) | 0.258 |
| terms → synonym | 198 | 3.88 | 0.300 (0.59) | 0.300 (0.59) | 0.026 (1.6e-21) | 0.307 | 0.057 (4.7e-16) | 0.102 (5.2e-15) | 0.251 (0.0064) | 0.378 (0.0002) | 0.388 (1.9e-05) | 0.339 (0.028) | 0.347 (0.14) | 0.451 |
| terms → generic word | 199 | 3.96 | 0.263 (0.11) | 0.263 (0.11) | 0.025 (3.1e-21) | 0.303 | 0.050 (6.5e-17) | 0.073 (5.4e-16) | 0.152 (2.8e-09) | 0.318 (0.44) | 0.328 (0.15) | 0.326 (0.093) | 0.263 (0.057) | 0.419 |
| terms → description | 199 | 3.95 | 0.261 (0.057) | 0.261 (0.057) | 0.018 (2.3e-22) | 0.306 | 0.047 (5.8e-18) | 0.052 (2e-19) | 0.171 (1.1e-07) | 0.331 (0.18) | 0.341 (0.059) | 0.325 (0.12) | 0.282 (0.23) | 0.425 |

#### sqlfluff, K = 50: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.005 (122 / 22206) | 0.018 (43 / 2409) | 0.071 (15 / 212) |
| terms → synonym | 0.008 (182 / 24224) | 0.056 (133 / 2365) | 0.281 (62 / 221) |
| terms → generic word | 0.008 (202 / 24603) | 0.054 (124 / 2315) | 0.202 (36 / 178) |
| terms → description | 0.008 (205 / 24796) | 0.058 (129 / 2230) | 0.182 (31 / 170) |
| all | 0.007 (711 / 95829) | 0.046 (429 / 9319) | 0.184 (144 / 781) |

### sqlfluff: examples (random, seed 1; K = 10)


