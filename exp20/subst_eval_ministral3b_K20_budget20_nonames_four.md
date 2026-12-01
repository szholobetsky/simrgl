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

### sonar, K = 20: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 116 | 1.97 | 0.165 (0.17) | 0.165 (0.17) | 0.047 (0.026) | 0.113 | 0.013 (0.00086) | 0.038 (0.019) | 0.104 (0.78) | 0.177 (0.056) | 0.217 (0.0026) | 0.183 (0.033) | 0.174 (0.11) | 0.299 | 0.129 (0.64) | 0.220 (0.0044) | 0.155 (0.15) | 0.175 (0.062) |
| terms → synonym | 118 | 2.07 | 0.279 (0.4) | 0.279 (0.4) | 0.036 (3.3e-07) | 0.246 | 0.013 (2.4e-08) | 0.056 (1.7e-05) | 0.189 (0.23) | 0.384 (2.5e-05) | 0.382 (4.1e-05) | 0.329 (0.0015) | 0.354 (0.0053) | 0.445 | 0.105 (0.0016) | 0.402 (1.9e-06) | 0.364 (0.00028) | 0.381 (4.7e-05) |
| terms → generic word | 118 | 2.12 | 0.309 (0.098) | 0.309 (0.098) | 0.046 (1.9e-06) | 0.239 | 0.011 (2.9e-08) | 0.063 (0.00012) | 0.162 (0.092) | 0.396 (2.5e-06) | 0.417 (1.6e-07) | 0.350 (8.2e-05) | 0.336 (0.014) | 0.442 | 0.103 (0.0027) | 0.423 (8.2e-08) | 0.377 (3.6e-05) | 0.393 (3.3e-06) |
| terms → description | 117 | 2.08 | 0.319 (0.096) | 0.319 (0.096) | 0.048 (1.1e-06) | 0.249 | 0.020 (1.6e-08) | 0.042 (1.3e-06) | 0.184 (0.14) | 0.387 (2.3e-05) | 0.416 (5.7e-07) | 0.382 (2.4e-05) | 0.365 (0.004) | 0.465 | 0.116 (0.0034) | 0.397 (6.3e-06) | 0.384 (4.2e-05) | 0.404 (1.6e-05) |

#### sonar, K = 20: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.007 (43 / 6180) | 0.039 (14 / 360) | 0.100 (2 / 20) |
| terms → synonym | 0.009 (55 / 6114) | 0.089 (38 / 429) | 0.194 (7 / 36) |
| terms → generic word | 0.010 (62 / 6149) | 0.091 (38 / 419) | 0.161 (5 / 31) |
| terms → description | 0.011 (68 / 6092) | 0.080 (33 / 410) | 0.222 (8 / 36) |
| all | 0.009 (228 / 24535) | 0.076 (123 / 1618) | 0.179 (22 / 123) |

#### sonar, K = 20: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.006 (49 / 8046) | 0.045 (23 / 515) | 0.045 (2 / 44) | 0.333 (1 / 3) |
| terms → synonym | 0.007 (58 / 8015) | 0.073 (43 / 590) | 0.183 (11 / 60) | 0.200 (1 / 5) |
| terms → generic word | 0.008 (61 / 8032) | 0.083 (48 / 581) | 0.148 (8 / 54) | 0.000 (0 / 3) |
| terms → description | 0.009 (71 / 7992) | 0.072 (41 / 567) | 0.193 (11 / 57) | 0.250 (1 / 4) |
| all | 0.007 (239 / 32085) | 0.069 (155 / 2253) | 0.149 (32 / 215) | 0.200 (3 / 15) |

### sonar: examples (random, seed 1; K = 10)


## flink

Substitutions: 200 tasks, 100 with terms; in 12 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### flink, K = 20: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.113 (0.24) | 0.113 (0.24) | 0.011 (1.1e-05) | 0.151 | 0.005 (4.3e-06) | 0.007 (6.4e-06) | 0.045 (0.00079) | 0.142 (0.71) | 0.137 (0.73) | 0.146 (0.87) | 0.093 (0.065) | 0.231 | 0.049 (0.0015) | 0.140 (0.82) | 0.132 (0.43) | 0.125 (0.35) |
| terms → synonym | 86 | 1.88 | 0.203 (0.049) | 0.203 (0.049) | 0.009 (5.3e-08) | 0.305 | 0.006 (6.9e-08) | 0.034 (3e-07) | 0.124 (0.00045) | 0.330 (0.45) | 0.347 (0.29) | 0.339 (0.33) | 0.249 (0.27) | 0.412 | 0.029 (4.3e-07) | 0.329 (0.54) | 0.335 (0.4) | 0.311 (0.78) |
| terms → generic word | 87 | 1.90 | 0.157 (0.016) | 0.157 (0.016) | 0.006 (4.8e-07) | 0.273 | 0.006 (3.7e-07) | 0.036 (3.9e-05) | 0.142 (0.012) | 0.281 (0.69) | 0.275 (0.82) | 0.291 (0.66) | 0.195 (0.12) | 0.407 | 0.022 (5.6e-07) | 0.274 (0.86) | 0.266 (0.82) | 0.240 (0.37) |
| terms → description | 88 | 1.89 | 0.185 (0.044) | 0.185 (0.044) | 0.009 (1.9e-07) | 0.288 | 0.001 (6.1e-08) | 0.004 (6.1e-08) | 0.128 (0.0033) | 0.317 (0.39) | 0.300 (0.7) | 0.314 (0.47) | 0.206 (0.14) | 0.413 | 0.043 (3.7e-06) | 0.306 (0.59) | 0.332 (0.2) | 0.291 (0.82) |

#### flink, K = 20: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.007 (43 / 6020) | 0.052 (13 / 252) | 0.250 (3 / 12) |
| terms → synonym | 0.009 (41 / 4569) | 0.097 (27 / 279) | 0.182 (2 / 11) |
| terms → generic word | 0.008 (39 / 4632) | 0.090 (25 / 279) | 0.100 (1 / 10) |
| terms → description | 0.010 (45 / 4727) | 0.076 (20 / 263) | 0.222 (2 / 9) |
| all | 0.008 (168 / 19948) | 0.079 (85 / 1073) | 0.190 (8 / 42) |

#### flink, K = 20: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.005 (41 / 7922) | 0.045 (16 / 357) | 0.261 (6 / 23) | — |
| terms → synonym | 0.007 (40 / 6120) | 0.088 (30 / 341) | 0.042 (1 / 24) | 1.000 (1 / 1) |
| terms → generic word | 0.006 (37 / 6195) | 0.085 (29 / 341) | 0.042 (1 / 24) | — |
| terms → description | 0.007 (42 / 6305) | 0.077 (25 / 323) | 0.077 (2 / 26) | — |
| all | 0.006 (160 / 26542) | 0.073 (100 / 1362) | 0.103 (10 / 97) | 1.000 (1 / 1) |

### flink: examples (random, seed 1; K = 10)


## sqlfluff

Substitutions: 200 tasks, 199 with terms; in 58 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### sqlfluff, K = 20: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 185 | 3.19 | 0.090 (0.16) | 0.090 (0.16) | 0.010 (9.8e-06) | 0.064 | 0.003 (5.1e-06) | 0.029 (0.012) | 0.066 (0.72) | 0.096 (0.031) | 0.094 (0.052) | 0.095 (0.031) | 0.091 (0.12) | 0.152 | 0.025 (0.0036) | 0.092 (0.085) | 0.095 (0.034) | 0.083 (0.25) |
| terms → synonym | 198 | 3.88 | 0.224 (0.87) | 0.224 (0.87) | 0.026 (2.8e-15) | 0.216 | 0.031 (1.3e-13) | 0.084 (1e-10) | 0.180 (0.083) | 0.291 (6e-05) | 0.306 (1e-06) | 0.250 (0.028) | 0.248 (0.19) | 0.350 | 0.060 (1.7e-10) | 0.292 (1.9e-05) | 0.275 (0.0015) | 0.272 (0.002) |
| terms → generic word | 199 | 3.96 | 0.174 (0.12) | 0.174 (0.12) | 0.025 (5.7e-15) | 0.196 | 0.030 (3e-13) | 0.046 (9.5e-12) | 0.082 (9.5e-08) | 0.229 (0.035) | 0.241 (0.0025) | 0.207 (0.52) | 0.164 (0.047) | 0.288 | 0.052 (8.7e-11) | 0.234 (0.017) | 0.218 (0.16) | 0.224 (0.07) |
| terms → description | 199 | 3.95 | 0.179 (0.62) | 0.179 (0.62) | 0.018 (4.6e-15) | 0.185 | 0.027 (1.3e-12) | 0.036 (1.2e-12) | 0.105 (0.0001) | 0.239 (0.00024) | 0.244 (0.00037) | 0.225 (0.0016) | 0.180 (0.55) | 0.290 | 0.045 (3e-10) | 0.236 (0.0027) | 0.229 (0.0028) | 0.228 (0.012) |

#### sqlfluff, K = 20: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.009 (83 / 9616) | 0.042 (28 / 673) | 0.111 (4 / 36) |
| terms → synonym | 0.016 (167 / 10318) | 0.147 (101 / 687) | 0.491 (27 / 55) |
| terms → generic word | 0.016 (167 / 10526) | 0.125 (81 / 649) | 0.323 (10 / 31) |
| terms → description | 0.015 (160 / 10489) | 0.117 (78 / 664) | 0.394 (13 / 33) |
| all | 0.014 (577 / 40949) | 0.108 (288 / 2673) | 0.348 (54 / 155) |

#### sqlfluff, K = 20: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.007 (84 / 12830) | 0.036 (31 / 860) | 0.094 (6 / 64) | 0.143 (1 / 7) |
| terms → synonym | 0.013 (178 / 13662) | 0.111 (102 / 921) | 0.388 (40 / 103) | 0.000 (0 / 1) |
| terms → generic word | 0.013 (188 / 13992) | 0.093 (78 / 836) | 0.280 (21 / 75) | 0.000 (0 / 2) |
| terms → description | 0.013 (175 / 13969) | 0.096 (83 / 864) | 0.295 (18 / 61) | 0.000 (0 / 4) |
| all | 0.011 (625 / 54453) | 0.084 (294 / 3481) | 0.281 (85 / 303) | 0.071 (1 / 14) |

### sqlfluff: examples (random, seed 1; K = 10)


