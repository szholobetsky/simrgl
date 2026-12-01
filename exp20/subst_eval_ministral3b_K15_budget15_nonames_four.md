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

### sonar, K = 15: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 116 | 1.97 | 0.156 (0.08) | 0.156 (0.08) | 0.047 (0.088) | 0.092 | 0.009 (0.00067) | 0.038 (0.053) | 0.066 (0.26) | 0.164 (0.019) | 0.170 (0.013) | 0.154 (0.025) | 0.149 (0.11) | 0.256 | 0.107 (0.63) | 0.176 (0.011) | 0.140 (0.098) | 0.170 (0.018) |
| terms → synonym | 118 | 2.07 | 0.254 (0.53) | 0.254 (0.53) | 0.036 (1.3e-06) | 0.229 | 0.010 (8.5e-08) | 0.052 (4.3e-05) | 0.176 (0.23) | 0.360 (3.5e-05) | 0.376 (2.8e-05) | 0.326 (0.00046) | 0.326 (0.011) | 0.414 | 0.102 (0.0035) | 0.372 (1.8e-05) | 0.356 (0.00016) | 0.368 (3.5e-05) |
| terms → generic word | 118 | 2.12 | 0.278 (0.21) | 0.278 (0.21) | 0.046 (7.3e-06) | 0.225 | 0.010 (1e-07) | 0.063 (0.00035) | 0.136 (0.04) | 0.371 (1.9e-06) | 0.385 (3.6e-06) | 0.337 (6e-05) | 0.320 (0.021) | 0.407 | 0.103 (0.0061) | 0.376 (6.7e-06) | 0.354 (4.2e-05) | 0.362 (1.7e-05) |
| terms → description | 117 | 2.08 | 0.294 (0.17) | 0.294 (0.17) | 0.048 (4.4e-06) | 0.236 | 0.016 (3.7e-08) | 0.034 (1e-06) | 0.160 (0.069) | 0.362 (0.00016) | 0.361 (3.5e-05) | 0.351 (0.00011) | 0.325 (0.032) | 0.444 | 0.100 (0.002) | 0.374 (5.9e-06) | 0.335 (0.0012) | 0.349 (0.00059) |

#### sonar, K = 15: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.009 (42 / 4728) | 0.048 (11 / 231) | 0.100 (1 / 10) |
| terms → synonym | 0.011 (51 / 4661) | 0.124 (36 / 290) | 0.261 (6 / 23) |
| terms → generic word | 0.013 (61 / 4691) | 0.108 (30 / 278) | 0.238 (5 / 21) |
| terms → description | 0.014 (64 / 4637) | 0.113 (32 / 284) | 0.250 (5 / 20) |
| all | 0.012 (218 / 18717) | 0.101 (109 / 1083) | 0.230 (17 / 74) |

#### sonar, K = 15: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.007 (44 / 6146) | 0.060 (21 / 349) | 0.077 (2 / 26) | 0.000 (0 / 1) |
| terms → synonym | 0.009 (55 / 6136) | 0.103 (40 / 388) | 0.222 (10 / 45) | 0.500 (1 / 2) |
| terms → generic word | 0.010 (62 / 6128) | 0.098 (39 / 396) | 0.229 (8 / 35) | 0.000 (0 / 2) |
| terms → description | 0.011 (68 / 6104) | 0.101 (39 / 388) | 0.200 (7 / 35) | 0.500 (1 / 2) |
| all | 0.009 (229 / 24514) | 0.091 (139 / 1521) | 0.191 (27 / 141) | 0.286 (2 / 7) |

### sonar: examples (random, seed 1; K = 10)


## flink

Substitutions: 200 tasks, 100 with terms; in 12 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### flink, K = 15: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.080 (0.25) | 0.080 (0.25) | 0.011 (0.00015) | 0.117 | 0.003 (4.7e-05) | 0.007 (8.6e-05) | 0.036 (0.0045) | 0.112 (0.89) | 0.107 (0.9) | 0.125 (0.55) | 0.076 (0.17) | 0.180 | 0.042 (0.0075) | 0.099 (0.6) | 0.115 (0.85) | 0.107 (0.72) |
| terms → synonym | 86 | 1.88 | 0.182 (0.046) | 0.182 (0.046) | 0.009 (1.2e-07) | 0.286 | 0.006 (1.7e-07) | 0.029 (3.4e-07) | 0.120 (0.0012) | 0.306 (0.6) | 0.304 (0.5) | 0.279 (0.91) | 0.234 (0.33) | 0.399 | 0.027 (8.1e-07) | 0.266 (0.76) | 0.302 (0.7) | 0.288 (0.85) |
| terms → generic word | 87 | 1.90 | 0.139 (0.027) | 0.139 (0.027) | 0.006 (1.7e-06) | 0.249 | 0.000 (8.2e-07) | 0.013 (4.6e-06) | 0.115 (0.0063) | 0.238 (0.89) | 0.234 (0.75) | 0.224 (0.48) | 0.157 (0.062) | 0.387 | 0.017 (2.2e-06) | 0.223 (0.53) | 0.225 (0.5) | 0.209 (0.33) |
| terms → description | 88 | 1.89 | 0.173 (0.066) | 0.173 (0.066) | 0.009 (5e-07) | 0.261 | 0.001 (1.4e-07) | 0.001 (1.4e-07) | 0.122 (0.0076) | 0.285 (0.48) | 0.257 (0.96) | 0.285 (0.49) | 0.192 (0.2) | 0.378 | 0.031 (7.7e-06) | 0.261 (0.89) | 0.292 (0.35) | 0.265 (0.86) |

#### flink, K = 15: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.007 (33 / 4583) | 0.070 (11 / 158) | 0.143 (1 / 7) |
| terms → synonym | 0.013 (44 / 3444) | 0.109 (22 / 201) | 0.125 (1 / 8) |
| terms → generic word | 0.012 (44 / 3521) | 0.086 (16 / 185) | 0.125 (1 / 8) |
| terms → description | 0.012 (41 / 3550) | 0.092 (18 / 196) | 0.333 (2 / 6) |
| all | 0.011 (162 / 15098) | 0.091 (67 / 740) | 0.172 (5 / 29) |

#### flink, K = 15: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.006 (35 / 6038) | 0.048 (11 / 230) | 0.308 (4 / 13) | — |
| terms → synonym | 0.010 (44 / 4615) | 0.093 (23 / 247) | 0.118 (2 / 17) | — |
| terms → generic word | 0.009 (44 / 4726) | 0.083 (18 / 218) | 0.053 (1 / 19) | — |
| terms → description | 0.008 (39 / 4762) | 0.094 (22 / 235) | 0.125 (2 / 16) | — |
| all | 0.008 (162 / 20141) | 0.080 (74 / 930) | 0.138 (9 / 65) | — |

### flink: examples (random, seed 1; K = 10)


## sqlfluff

Substitutions: 200 tasks, 199 with terms; in 58 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### sqlfluff, K = 15: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 185 | 3.19 | 0.074 (0.23) | 0.074 (0.23) | 0.010 (7.5e-05) | 0.053 | 0.003 (3.1e-05) | 0.028 (0.07) | 0.058 (0.41) | 0.081 (0.014) | 0.081 (0.03) | 0.077 (0.042) | 0.074 (0.17) | 0.125 | 0.022 (0.011) | 0.083 (0.018) | 0.070 (0.12) | 0.068 (0.29) |
| terms → synonym | 198 | 3.88 | 0.205 (0.83) | 0.205 (0.83) | 0.026 (2.3e-13) | 0.194 | 0.028 (6.5e-12) | 0.077 (4.1e-10) | 0.154 (0.068) | 0.275 (7.2e-06) | 0.271 (1.3e-05) | 0.240 (0.0036) | 0.231 (0.14) | 0.313 | 0.049 (1.6e-10) | 0.264 (0.00012) | 0.248 (0.00058) | 0.241 (0.0036) |
| terms → generic word | 199 | 3.96 | 0.144 (0.012) | 0.144 (0.012) | 0.025 (1.2e-13) | 0.179 | 0.024 (3.6e-13) | 0.041 (2.3e-11) | 0.071 (2.5e-07) | 0.203 (0.075) | 0.220 (0.0055) | 0.197 (0.21) | 0.151 (0.067) | 0.250 | 0.042 (4.6e-11) | 0.210 (0.05) | 0.201 (0.092) | 0.206 (0.065) |
| terms → description | 199 | 3.95 | 0.153 (0.26) | 0.153 (0.26) | 0.018 (1.5e-13) | 0.167 | 0.021 (5.1e-12) | 0.032 (9e-12) | 0.083 (9.4e-05) | 0.207 (0.0096) | 0.216 (0.0029) | 0.208 (0.0026) | 0.166 (0.66) | 0.266 | 0.036 (3.5e-10) | 0.214 (0.0019) | 0.206 (0.0035) | 0.197 (0.06) |

#### sqlfluff, K = 15: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.009 (65 / 7429) | 0.065 (27 / 414) | 0.125 (2 / 16) |
| terms → synonym | 0.019 (151 / 7849) | 0.186 (87 / 467) | 0.605 (23 / 38) |
| terms → generic word | 0.019 (154 / 8001) | 0.154 (68 / 442) | 0.368 (7 / 19) |
| terms → description | 0.019 (152 / 7964) | 0.137 (62 / 454) | 0.435 (10 / 23) |
| all | 0.017 (522 / 31243) | 0.137 (244 / 1777) | 0.438 (42 / 96) |

#### sqlfluff, K = 15: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.007 (69 / 9889) | 0.050 (27 / 541) | 0.114 (4 / 35) | 1.000 (1 / 1) |
| terms → synonym | 0.016 (163 / 10442) | 0.144 (87 / 604) | 0.479 (34 / 71) | 0.000 (0 / 1) |
| terms → generic word | 0.016 (171 / 10658) | 0.124 (69 / 556) | 0.275 (14 / 51) | 0.000 (0 / 1) |
| terms → description | 0.015 (163 / 10632) | 0.117 (67 / 575) | 0.318 (14 / 44) | 0.000 (0 / 3) |
| all | 0.014 (566 / 41621) | 0.110 (250 / 2276) | 0.328 (66 / 201) | 0.167 (1 / 6) |

### sqlfluff: examples (random, seed 1; K = 10)


