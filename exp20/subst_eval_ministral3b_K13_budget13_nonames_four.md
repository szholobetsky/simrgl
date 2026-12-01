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


## flink

Substitutions: 200 tasks, 100 with terms; in 12 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### flink, K = 13: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.076 (0.31) | 0.076 (0.31) | 0.011 (0.00033) | 0.105 | 0.003 (0.0001) | 0.007 (0.0002) | 0.033 (0.0094) | 0.103 (0.98) | 0.093 (0.84) | 0.117 (0.45) | 0.061 (0.1) | 0.164 | 0.036 (0.0088) | 0.096 (0.79) | 0.100 (0.76) | 0.084 (0.42) |
| terms → synonym | 86 | 1.88 | 0.182 (0.09) | 0.182 (0.09) | 0.009 (5.8e-07) | 0.266 | 0.006 (7.7e-07) | 0.016 (8e-07) | 0.109 (0.0025) | 0.281 (0.67) | 0.280 (0.57) | 0.279 (0.76) | 0.234 (0.54) | 0.391 | 0.027 (3.5e-06) | 0.243 (0.65) | 0.297 (0.43) | 0.261 (0.98) |
| terms → generic word | 87 | 1.90 | 0.134 (0.048) | 0.134 (0.048) | 0.006 (2.8e-06) | 0.234 | 0.000 (1.3e-06) | 0.013 (7.3e-06) | 0.104 (0.0053) | 0.223 (0.84) | 0.228 (0.97) | 0.218 (0.68) | 0.149 (0.12) | 0.367 | 0.011 (2.7e-06) | 0.194 (0.35) | 0.213 (0.63) | 0.171 (0.19) |
| terms → description | 88 | 1.89 | 0.173 (0.2) | 0.173 (0.2) | 0.009 (2.2e-06) | 0.239 | 0.000 (8.4e-07) | 0.001 (6.4e-07) | 0.116 (0.012) | 0.250 (0.75) | 0.249 (0.77) | 0.279 (0.3) | 0.177 (0.28) | 0.373 | 0.031 (2.8e-05) | 0.241 (0.94) | 0.269 (0.39) | 0.214 (0.65) |

#### flink, K = 13: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.008 (31 / 3998) | 0.081 (10 / 124) | 0.167 (1 / 6) |
| terms → synonym | 0.014 (41 / 3010) | 0.123 (20 / 163) | 0.167 (1 / 6) |
| terms → generic word | 0.014 (42 / 3061) | 0.096 (15 / 157) | 0.167 (1 / 6) |
| terms → description | 0.014 (42 / 3088) | 0.092 (15 / 163) | 0.333 (2 / 6) |
| all | 0.012 (156 / 13157) | 0.099 (60 / 607) | 0.208 (5 / 24) |

#### flink, K = 13: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.007 (35 / 5273) | 0.045 (8 / 179) | 0.333 (4 / 12) | — |
| terms → synonym | 0.010 (41 / 4023) | 0.104 (21 / 202) | 0.133 (2 / 15) | — |
| terms → generic word | 0.010 (43 / 4105) | 0.086 (16 / 187) | 0.067 (1 / 15) | — |
| terms → description | 0.010 (40 / 4145) | 0.098 (19 / 193) | 0.133 (2 / 15) | — |
| all | 0.009 (159 / 17546) | 0.084 (64 / 761) | 0.158 (9 / 57) | — |

### flink: examples (random, seed 1; K = 10)


