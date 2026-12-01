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

### sonar, K = 100: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 116 | 1.97 | 0.325 (0.088) | 0.307 (0.18) | 0.047 (1.6e-06) | 0.246 | 0.048 (5.1e-06) | 0.056 (8.6e-06) | 0.212 (0.4) | 0.370 (0.0016) | 0.384 (0.00065) | 0.333 (0.014) | 0.345 (0.036) | 0.493 |
| terms → synonym | 118 | 2.07 | 0.415 (0.83) | 0.396 (0.9) | 0.036 (1.1e-11) | 0.400 | 0.082 (1.1e-08) | 0.104 (2.7e-08) | 0.316 (0.097) | 0.542 (0.00033) | 0.549 (0.00021) | 0.499 (0.0033) | 0.507 (0.0073) | 0.598 |
| terms → generic word | 118 | 2.12 | 0.449 (0.22) | 0.421 (0.57) | 0.046 (3.2e-11) | 0.392 | 0.067 (9.6e-10) | 0.089 (1.2e-08) | 0.302 (0.041) | 0.561 (1.5e-05) | 0.567 (8.6e-06) | 0.508 (0.0015) | 0.517 (0.0042) | 0.590 |
| terms → description | 117 | 2.08 | 0.456 (0.61) | 0.445 (0.8) | 0.048 (6.1e-12) | 0.430 | 0.088 (4.3e-10) | 0.088 (9.6e-10) | 0.335 (0.036) | 0.565 (0.00079) | 0.572 (0.00039) | 0.535 (0.0041) | 0.511 (0.079) | 0.623 |

#### sonar, K = 100: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.002 (55 / 26834) | 0.014 (45 / 3121) | 0.031 (9 / 292) |
| terms → synonym | 0.002 (60 / 27825) | 0.017 (55 / 3218) | 0.087 (31 / 356) |
| terms → generic word | 0.002 (59 / 27883) | 0.021 (66 / 3194) | 0.072 (27 / 377) |
| terms → description | 0.002 (56 / 27716) | 0.021 (67 / 3246) | 0.086 (31 / 361) |
| all | 0.002 (230 / 110258) | 0.018 (233 / 12779) | 0.071 (98 / 1386) |

### sonar: examples (random, seed 1; K = 10)


## flink

Substitutions: 200 tasks, 100 with terms; in 12 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### flink, K = 100: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.200 (0.012) | 0.200 (0.012) | 0.011 (4.6e-09) | 0.288 | 0.031 (2.7e-08) | 0.041 (3.3e-07) | 0.115 (5.8e-05) | 0.265 (0.25) | 0.265 (0.25) | 0.279 (0.6) | 0.206 (0.028) | 0.372 |
| terms → synonym | 86 | 1.88 | 0.347 (0.066) | 0.347 (0.092) | 0.009 (5.5e-10) | 0.423 | 0.034 (2.1e-09) | 0.090 (1e-06) | 0.253 (0.0041) | 0.524 (0.0042) | 0.524 (0.0042) | 0.486 (0.095) | 0.407 (0.85) | 0.572 |
| terms → generic word | 87 | 1.90 | 0.280 (0.013) | 0.280 (0.013) | 0.006 (2.7e-10) | 0.422 | 0.035 (1.7e-09) | 0.114 (1.8e-05) | 0.257 (0.005) | 0.489 (0.071) | 0.495 (0.049) | 0.448 (0.38) | 0.369 (0.36) | 0.552 |
| terms → description | 88 | 1.89 | 0.302 (0.038) | 0.299 (0.034) | 0.009 (2.8e-10) | 0.425 | 0.048 (1e-08) | 0.035 (1.8e-08) | 0.216 (0.00035) | 0.487 (0.032) | 0.492 (0.02) | 0.437 (0.74) | 0.338 (0.095) | 0.567 |

#### flink, K = 100: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.002 (53 / 27458) | 0.015 (34 / 2293) | 0.087 (11 / 126) |
| terms → synonym | 0.002 (43 / 21564) | 0.019 (41 / 2149) | 0.097 (15 / 155) |
| terms → generic word | 0.002 (48 / 21966) | 0.016 (34 / 2132) | 0.090 (14 / 155) |
| terms → description | 0.002 (52 / 22227) | 0.020 (41 / 2043) | 0.036 (6 / 167) |
| all | 0.002 (196 / 93215) | 0.017 (150 / 8617) | 0.076 (46 / 603) |

### flink: examples (random, seed 1; K = 10)


## sqlfluff

Substitutions: 200 tasks, 199 with terms; in 58 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### sqlfluff, K = 100: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 185 | 3.19 | 0.227 (0.26) | 0.228 (0.27) | 0.010 (3.3e-14) | 0.203 | 0.041 (1.4e-10) | 0.086 (5.6e-07) | 0.221 (0.49) | 0.263 (0.003) | 0.261 (0.0037) | 0.254 (0.0024) | 0.276 (0.008) | 0.389 |
| terms → synonym | 198 | 3.88 | 0.373 (0.59) | 0.370 (0.46) | 0.026 (2.6e-24) | 0.390 | 0.092 (1e-16) | 0.144 (2.3e-15) | 0.357 (0.16) | 0.494 (8.5e-08) | 0.497 (9.9e-08) | 0.453 (0.0004) | 0.438 (0.059) | 0.559 |
| terms → generic word | 199 | 3.96 | 0.367 (0.72) | 0.361 (0.88) | 0.025 (1.3e-23) | 0.363 | 0.080 (5.6e-17) | 0.109 (2.5e-16) | 0.261 (0.00016) | 0.463 (8.4e-07) | 0.465 (3.9e-07) | 0.445 (1.9e-06) | 0.376 (0.62) | 0.529 |
| terms → description | 199 | 3.95 | 0.367 (0.85) | 0.363 (0.76) | 0.018 (1.7e-24) | 0.369 | 0.086 (1.6e-16) | 0.102 (5.8e-18) | 0.291 (0.0055) | 0.464 (1e-06) | 0.465 (1e-06) | 0.443 (5.4e-06) | 0.396 (0.29) | 0.535 |

#### sqlfluff, K = 100: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.003 (151 / 46320) | 0.011 (80 / 7400) | 0.028 (29 / 1034) |
| terms → synonym | 0.004 (192 / 52703) | 0.022 (159 / 7271) | 0.117 (108 / 926) |
| terms → generic word | 0.004 (223 / 53664) | 0.023 (172 / 7382) | 0.077 (68 / 888) |
| terms → description | 0.004 (239 / 53627) | 0.021 (153 / 7138) | 0.085 (77 / 901) |
| all | 0.004 (805 / 206314) | 0.019 (564 / 29191) | 0.075 (282 / 3749) |

### sqlfluff: examples (random, seed 1; K = 10)


