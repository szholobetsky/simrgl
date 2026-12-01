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

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 116 | 1.97 | 0.234 (0.12) | 0.234 (0.12) | 0.047 (0.00043) | 0.167 | 0.035 (0.00055) | 0.051 (0.0027) | 0.156 (0.75) | 0.303 (0.0002) | 0.322 (4.3e-05) | 0.267 (0.0028) | 0.258 (0.038) | 0.383 | 0.163 (0.95) | 0.325 (2.8e-05) | 0.291 (0.0011) | 0.297 (0.0013) |
| terms → synonym | 118 | 2.07 | 0.363 (0.42) | 0.363 (0.42) | 0.036 (5.8e-10) | 0.333 | 0.034 (2.6e-09) | 0.080 (5.2e-07) | 0.282 (0.27) | 0.478 (3.3e-05) | 0.478 (1.9e-05) | 0.416 (0.0064) | 0.432 (0.02) | 0.531 | 0.151 (0.00054) | 0.500 (2.2e-06) | 0.462 (0.00034) | 0.473 (3.3e-05) |
| terms → generic word | 118 | 2.12 | 0.383 (0.25) | 0.383 (0.25) | 0.046 (1.7e-09) | 0.330 | 0.037 (5.2e-09) | 0.083 (1.1e-06) | 0.267 (0.16) | 0.471 (7.4e-05) | 0.478 (2.6e-05) | 0.430 (0.0019) | 0.422 (0.033) | 0.542 | 0.136 (0.00015) | 0.496 (7.3e-06) | 0.461 (0.00034) | 0.486 (5.6e-05) |
| terms → description | 117 | 2.08 | 0.383 (0.73) | 0.383 (0.73) | 0.048 (2.8e-10) | 0.365 | 0.033 (7.8e-11) | 0.081 (2.5e-08) | 0.290 (0.083) | 0.507 (0.00027) | 0.519 (9.6e-05) | 0.461 (0.0051) | 0.472 (0.023) | 0.561 | 0.143 (1.5e-05) | 0.530 (2e-05) | 0.489 (0.0013) | 0.500 (0.00042) |

#### sonar, K = 50: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.003 (50 / 14587) | 0.023 (28 / 1243) | 0.044 (4 / 90) |
| terms → synonym | 0.004 (60 / 14500) | 0.036 (50 / 1405) | 0.146 (19 / 130) |
| terms → generic word | 0.004 (64 / 14551) | 0.038 (53 / 1383) | 0.135 (17 / 126) |
| terms → description | 0.004 (59 / 14458) | 0.042 (57 / 1354) | 0.148 (19 / 128) |
| all | 0.004 (233 / 58096) | 0.035 (188 / 5385) | 0.124 (59 / 474) |

#### sonar, K = 50: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.003 (59 / 18648) | 0.020 (34 / 1673) | 0.038 (8 / 211) | 0.167 (1 / 6) |
| terms → synonym | 0.003 (60 / 18545) | 0.029 (55 / 1903) | 0.113 (26 / 231) | 0.105 (2 / 19) |
| terms → generic word | 0.003 (59 / 18704) | 0.033 (63 / 1883) | 0.108 (23 / 213) | 0.067 (1 / 15) |
| terms → description | 0.003 (64 / 18527) | 0.031 (57 / 1843) | 0.129 (28 / 217) | 0.154 (2 / 13) |
| all | 0.003 (242 / 74424) | 0.029 (209 / 7302) | 0.097 (85 / 872) | 0.113 (6 / 53) |

### sonar: examples (random, seed 1; K = 10)


## flink

Substitutions: 200 tasks, 100 with terms; in 12 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### flink, K = 50: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.164 (0.14) | 0.164 (0.14) | 0.011 (1.7e-07) | 0.213 | 0.007 (7.9e-08) | 0.021 (3.7e-07) | 0.079 (0.00028) | 0.214 (0.87) | 0.208 (0.74) | 0.233 (0.43) | 0.157 (0.094) | 0.305 | 0.077 (0.00042) | 0.212 (0.85) | 0.213 (0.81) | 0.198 (0.52) |
| terms → synonym | 86 | 1.88 | 0.282 (0.074) | 0.282 (0.074) | 0.009 (2.9e-09) | 0.370 | 0.023 (8e-09) | 0.063 (1e-06) | 0.197 (0.0035) | 0.443 (0.046) | 0.448 (0.02) | 0.418 (0.18) | 0.323 (0.43) | 0.513 | 0.082 (1.9e-07) | 0.439 (0.045) | 0.438 (0.049) | 0.428 (0.088) |
| terms → generic word | 87 | 1.90 | 0.206 (0.015) | 0.206 (0.015) | 0.006 (7.3e-09) | 0.338 | 0.027 (3.4e-08) | 0.068 (4.5e-05) | 0.220 (0.043) | 0.408 (0.038) | 0.409 (0.037) | 0.364 (0.47) | 0.287 (0.34) | 0.488 | 0.077 (8e-07) | 0.397 (0.055) | 0.403 (0.041) | 0.385 (0.13) |
| terms → description | 88 | 1.89 | 0.219 (0.012) | 0.219 (0.012) | 0.009 (5e-09) | 0.346 | 0.012 (5.7e-09) | 0.027 (1.3e-07) | 0.176 (0.0027) | 0.423 (0.013) | 0.411 (0.045) | 0.386 (0.16) | 0.292 (0.31) | 0.479 | 0.088 (2e-06) | 0.413 (0.037) | 0.425 (0.012) | 0.382 (0.23) |

#### flink, K = 50: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.003 (49 / 14457) | 0.024 (22 / 907) | 0.140 (6 / 43) |
| terms → synonym | 0.004 (47 / 11054) | 0.040 (33 / 827) | 0.125 (8 / 64) |
| terms → generic word | 0.004 (46 / 11214) | 0.037 (31 / 837) | 0.093 (5 / 54) |
| terms → description | 0.004 (47 / 11407) | 0.037 (30 / 820) | 0.078 (4 / 51) |
| all | 0.004 (189 / 48132) | 0.034 (116 / 3391) | 0.108 (23 / 212) |

#### flink, K = 50: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.003 (49 / 18459) | 0.017 (21 / 1202) | 0.135 (13 / 96) | 0.000 (0 / 2) |
| terms → synonym | 0.003 (38 / 14131) | 0.038 (40 / 1060) | 0.070 (7 / 100) | 0.429 (3 / 7) |
| terms → generic word | 0.003 (41 / 14357) | 0.035 (38 / 1080) | 0.054 (5 / 93) | 0.333 (1 / 3) |
| terms → description | 0.003 (40 / 14601) | 0.036 (38 / 1052) | 0.062 (6 / 96) | 0.000 (0 / 2) |
| all | 0.003 (168 / 61548) | 0.031 (137 / 4394) | 0.081 (31 / 385) | 0.286 (4 / 14) |

### flink: examples (random, seed 1; K = 10)


## sqlfluff

Substitutions: 200 tasks, 199 with terms; in 58 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### sqlfluff, K = 50: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 185 | 3.19 | 0.157 (0.076) | 0.157 (0.076) | 0.010 (5.2e-09) | 0.112 | 0.010 (7.7e-09) | 0.051 (0.00054) | 0.129 (0.44) | 0.163 (0.0062) | 0.164 (0.0091) | 0.152 (0.016) | 0.163 (0.035) | 0.261 | 0.047 (0.00012) | 0.164 (0.012) | 0.155 (0.015) | 0.145 (0.089) |
| terms → synonym | 198 | 3.88 | 0.300 (0.59) | 0.300 (0.59) | 0.026 (1.6e-21) | 0.307 | 0.057 (4.7e-16) | 0.102 (5.2e-15) | 0.250 (0.0054) | 0.377 (0.00019) | 0.387 (1.7e-05) | 0.339 (0.028) | 0.346 (0.15) | 0.451 | 0.094 (2.2e-13) | 0.384 (4.3e-05) | 0.373 (0.00039) | 0.362 (0.0032) |
| terms → generic word | 199 | 3.96 | 0.263 (0.11) | 0.263 (0.11) | 0.025 (3.1e-21) | 0.303 | 0.050 (6.5e-17) | 0.073 (5.4e-16) | 0.153 (5.3e-09) | 0.320 (0.4) | 0.328 (0.15) | 0.326 (0.093) | 0.264 (0.069) | 0.419 | 0.086 (1.4e-13) | 0.325 (0.32) | 0.308 (0.58) | 0.300 (0.89) |
| terms → description | 199 | 3.95 | 0.261 (0.057) | 0.261 (0.057) | 0.018 (2.3e-22) | 0.306 | 0.047 (5.8e-18) | 0.052 (2e-19) | 0.176 (2.9e-07) | 0.331 (0.18) | 0.341 (0.059) | 0.325 (0.12) | 0.280 (0.19) | 0.425 | 0.083 (9.6e-14) | 0.333 (0.15) | 0.313 (0.64) | 0.315 (0.68) |

#### sqlfluff, K = 50: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.005 (122 / 22188) | 0.018 (43 / 2418) | 0.071 (15 / 212) |
| terms → synonym | 0.007 (181 / 24199) | 0.057 (135 / 2376) | 0.275 (61 / 222) |
| terms → generic word | 0.008 (202 / 24611) | 0.054 (124 / 2305) | 0.198 (36 / 182) |
| terms → description | 0.008 (208 / 24787) | 0.058 (129 / 2233) | 0.181 (31 / 171) |
| all | 0.007 (713 / 95785) | 0.046 (431 / 9332) | 0.182 (143 / 787) |

#### sqlfluff, K = 50: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.004 (125 / 29329) | 0.016 (51 / 3221) | 0.057 (19 / 334) | 0.036 (1 / 28) |
| terms → synonym | 0.006 (201 / 31796) | 0.041 (133 / 3236) | 0.202 (76 / 376) | 0.211 (4 / 19) |
| terms → generic word | 0.007 (220 / 32344) | 0.041 (130 / 3163) | 0.150 (47 / 313) | 0.188 (3 / 16) |
| terms → description | 0.007 (231 / 32514) | 0.044 (136 / 3123) | 0.130 (38 / 292) | 0.200 (3 / 15) |
| all | 0.006 (777 / 125983) | 0.035 (450 / 12743) | 0.137 (180 / 1315) | 0.141 (11 / 78) |

### sqlfluff: examples (random, seed 1; K = 10)


