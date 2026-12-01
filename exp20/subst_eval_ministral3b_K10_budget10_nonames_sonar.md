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
| O − terms removed (rule) | 116 | 1.97 | 0.118 (0.071) | 0.118 (0.071) | 0.047 (0.39) | 0.064 | 0.009 (0.0054) | 0.034 (0.26) | 0.036 (0.068) | 0.110 (0.053) | 0.127 (0.0085) | 0.123 (0.014) | 0.113 (0.075) | 0.186 |
| terms → synonym | 118 | 2.07 | 0.246 (0.091) | 0.246 (0.091) | 0.036 (6e-05) | 0.176 | 0.010 (3.2e-06) | 0.052 (0.0012) | 0.139 (0.31) | 0.330 (6.9e-06) | 0.294 (0.00026) | 0.296 (0.00011) | 0.281 (0.0071) | 0.365 |
| terms → generic word | 118 | 2.12 | 0.243 (0.18) | 0.243 (0.18) | 0.046 (0.00012) | 0.190 | 0.010 (1.7e-06) | 0.059 (0.0019) | 0.132 (0.12) | 0.303 (0.00048) | 0.300 (0.00046) | 0.296 (0.00025) | 0.266 (0.066) | 0.366 |
| terms → description | 117 | 2.08 | 0.258 (0.44) | 0.258 (0.44) | 0.048 (1.1e-05) | 0.224 | 0.014 (1.1e-07) | 0.025 (5e-07) | 0.121 (0.012) | 0.295 (0.031) | 0.312 (0.003) | 0.296 (0.036) | 0.293 (0.088) | 0.399 |

#### sonar, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.011 (34 / 3205) | 0.053 (7 / 133) | 0.000 (0 / 3) |
| terms → synonym | 0.016 (49 / 3141) | 0.164 (29 / 177) | 0.267 (4 / 15) |
| terms → generic word | 0.018 (56 / 3147) | 0.141 (25 / 177) | 0.308 (4 / 13) |
| terms → description | 0.018 (57 / 3121) | 0.154 (27 / 175) | 0.308 (4 / 13) |
| all | 0.016 (196 / 12614) | 0.133 (88 / 662) | 0.273 (12 / 44) |

### sonar: examples (random, seed 1; K = 10)

- SONAR-22939, terms → synonym: lost compute, scanner, sensor, spr, yaml; foreign words s6437, micronaut, illegalstateexception → B: scanner; RM3: —; E2: —; E3: —; V3: scanner
- SONAR-22873, terms → description: lost live; foreign words — → B: live; RM3: —; E2: —; E3: —; V3: live
- SONAR-22708, terms → synonym: lost banner, dismissable, doc; foreign words — → B: —; RM3: —; E2: doc; E3: dismissable; V3: —
- SONAR-22325, terms → generic word: lost aria, audit, deque, wildcard; foreign words a11y, assiociated → B: deque; RM3: —; E2: —; E3: —; V3: —
- SONAR-22886, terms → synonym: lost detection, inter; foreign words mutual, procedural → B: —; RM3: detection; E2: —; E3: detection; V3: detection
- SONAR-22495, terms → description: lost preview; foreign words pynb, others → B: —; RM3: —; E2: —; E3: —; V3: —
- SONAR-23343, terms → generic word: lost regulatory; foreign words — → B: —; RM3: —; E2: regulatory; E3: regulatory; V3: —
- SONAR-22296, terms → description: lost audit, deque, sidebar; foreign words a11y, firm, examination → B: —; RM3: —; E2: —; E3: —; V3: —
- SONAR-23149, terms → description: lost cpd; foreign words — → B: —; RM3: —; E2: —; E3: —; V3: —
- SONAR-22970, terms → generic word: lost eslint, hook, react, router, spr; foreign words rafz, sentry, storybook, joyride → B: —; RM3: react; E2: —; E3: —; V3: —
- SONAR-23207, terms → synonym: lost telemetry; foreign words — → B: telemetry; RM3: —; E2: —; E3: —; V3: telemetry
- SONAR-22807, terms → synonym: lost synchroniz, synchronization; foreign words coordinating, needed, coordination → B: synchroniz, synchronization; RM3: synchroniz, synchronization; E2: synchronization; E3: —; V3: synchroniz, synchronization
- SONAR-22473, terms → description: lost documentation; foreign words gets → B: —; RM3: —; E2: —; E3: —; V3: —
- SONAR-22486, terms → synonym: lost membership, scim; foreign words affiliation → B: —; RM3: —; E2: —; E3: —; V3: —
- SONAR-23034, terms → generic word: lost interactive; foreign words — → B: interactive; RM3: interactive; E2: —; E3: —; V3: interactive

