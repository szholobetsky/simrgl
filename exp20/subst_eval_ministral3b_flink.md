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

### flink, K = 10: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.080 (0.4) | 0.077 (0.3) | 0.011 (0.00033) | 0.105 | 0.003 (0.0001) | 0.007 (0.0002) | 0.033 (0.0094) | 0.100 (0.9) | 0.095 (0.76) | 0.117 (0.45) | 0.062 (0.11) | 0.168 |
| terms → synonym | 86 | 1.88 | 0.187 (0.32) | 0.182 (0.27) | 0.009 (2e-06) | 0.236 | 0.006 (2.8e-06) | 0.016 (3e-06) | 0.109 (0.0096) | 0.293 (0.15) | 0.271 (0.33) | 0.279 (0.29) | 0.235 (0.96) | 0.374 |
| terms → generic word | 87 | 1.90 | 0.122 (0.035) | 0.127 (0.051) | 0.006 (4.2e-06) | 0.229 | 0.000 (1.9e-06) | 0.013 (1.1e-05) | 0.104 (0.0071) | 0.230 (0.82) | 0.196 (0.5) | 0.222 (0.88) | 0.149 (0.15) | 0.355 |
| terms → description | 88 | 1.89 | 0.170 (0.2) | 0.173 (0.2) | 0.009 (2.2e-06) | 0.239 | 0.001 (6.4e-07) | 0.001 (6.4e-07) | 0.116 (0.012) | 0.250 (0.75) | 0.220 (0.72) | 0.279 (0.3) | 0.173 (0.26) | 0.379 |

#### flink, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.008 (32 / 3909) | 0.088 (10 / 114) | 0.167 (1 / 6) |
| terms → synonym | 0.014 (41 / 3000) | 0.132 (19 / 144) | 0.200 (1 / 5) |
| terms → generic word | 0.014 (43 / 3056) | 0.099 (13 / 131) | 0.167 (1 / 6) |
| terms → description | 0.014 (43 / 3094) | 0.103 (15 / 145) | 0.333 (2 / 6) |
| all | 0.012 (159 / 13059) | 0.107 (57 / 534) | 0.217 (5 / 23) |

### flink, K = 20: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.115 (0.29) | 0.125 (0.43) | 0.011 (1e-05) | 0.152 | 0.005 (4e-06) | 0.016 (4e-05) | 0.045 (0.00063) | 0.155 (0.93) | 0.148 (0.97) | 0.157 (0.8) | 0.098 (0.087) | 0.233 |
| terms → synonym | 86 | 1.88 | 0.211 (0.053) | 0.214 (0.051) | 0.009 (3.7e-08) | 0.314 | 0.006 (4.7e-08) | 0.034 (1.8e-07) | 0.162 (0.0086) | 0.339 (0.45) | 0.342 (0.39) | 0.342 (0.44) | 0.256 (0.27) | 0.454 |
| terms → generic word | 87 | 1.90 | 0.162 (0.012) | 0.168 (0.013) | 0.006 (1.7e-07) | 0.284 | 0.006 (1.7e-07) | 0.036 (2e-05) | 0.159 (0.021) | 0.293 (0.69) | 0.291 (0.74) | 0.314 (0.43) | 0.206 (0.14) | 0.435 |
| terms → description | 88 | 1.89 | 0.193 (0.068) | 0.202 (0.091) | 0.009 (1.9e-07) | 0.288 | 0.001 (6.1e-08) | 0.004 (6.1e-08) | 0.137 (0.0057) | 0.328 (0.23) | 0.323 (0.3) | 0.317 (0.41) | 0.218 (0.19) | 0.424 |

#### flink, K = 20: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.007 (45 / 6739) | 0.044 (13 / 295) | 0.214 (3 / 14) |
| terms → synonym | 0.008 (43 / 5180) | 0.093 (29 / 311) | 0.214 (3 / 14) |
| terms → generic word | 0.008 (42 / 5242) | 0.087 (26 / 298) | 0.091 (1 / 11) |
| terms → description | 0.008 (45 / 5357) | 0.075 (22 / 293) | 0.167 (2 / 12) |
| all | 0.008 (175 / 22518) | 0.075 (90 / 1197) | 0.176 (9 / 51) |

### flink, K = 50: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.162 (0.13) | 0.166 (0.16) | 0.011 (1.7e-07) | 0.213 | 0.007 (7.9e-08) | 0.021 (3.7e-07) | 0.079 (0.00028) | 0.226 (0.62) | 0.222 (0.84) | 0.239 (0.26) | 0.157 (0.094) | 0.306 |
| terms → synonym | 86 | 1.88 | 0.291 (0.12) | 0.289 (0.11) | 0.009 (3.1e-09) | 0.366 | 0.023 (8.7e-09) | 0.063 (1.7e-06) | 0.213 (0.0087) | 0.449 (0.017) | 0.445 (0.022) | 0.428 (0.048) | 0.342 (0.74) | 0.517 |
| terms → generic word | 87 | 1.90 | 0.212 (0.016) | 0.212 (0.016) | 0.006 (5.1e-09) | 0.343 | 0.027 (2.5e-08) | 0.074 (4.5e-05) | 0.220 (0.042) | 0.408 (0.043) | 0.408 (0.047) | 0.364 (0.61) | 0.287 (0.33) | 0.496 |
| terms → description | 88 | 1.89 | 0.228 (0.0083) | 0.222 (0.0055) | 0.009 (3.3e-09) | 0.358 | 0.012 (3.7e-09) | 0.027 (8.1e-08) | 0.187 (0.0039) | 0.421 (0.029) | 0.422 (0.027) | 0.392 (0.15) | 0.288 (0.19) | 0.496 |

#### flink, K = 50: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.003 (49 / 14793) | 0.023 (22 / 939) | 0.146 (6 / 41) |
| terms → synonym | 0.004 (44 / 11581) | 0.040 (35 / 874) | 0.141 (9 / 64) |
| terms → generic word | 0.004 (49 / 11794) | 0.036 (31 / 868) | 0.091 (5 / 55) |
| terms → description | 0.004 (47 / 11988) | 0.037 (32 / 876) | 0.077 (4 / 52) |
| all | 0.004 (189 / 50156) | 0.034 (120 / 3557) | 0.113 (24 / 212) |

### flink: examples (random, seed 1; K = 10)

- FLINK-36424, terms → synonym: lost nm; foreign words webhook, classes → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36166, terms → synonym: lost planner; foreign words arraybuffer → B: —; RM3: planner; E2: —; E3: —; V3: —
- FLINK-36279, terms → generic word: lost rescal; foreign words hasdesiredresources, forkjoinpool, os_prio → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36379, terms → synonym: lost uc; foreign words notifycheckpointcompleted → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36555, terms → description: lost alpha, buffer, debloat; foreign words — → B: —; RM3: buffer; E2: —; E3: —; V3: buffer
- FLINK-36360, terms → description: lost dev, docker; foreign words rc1, notes, previewx → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36420, terms → description: lost avro; foreign words — → B: —; RM3: avro; E2: —; E3: —; V3: —
- FLINK-35999, terms → description: lost plugin; foreign words log4j, xbean → B: plugin; RM3: —; E2: —; E3: —; V3: plugin
- FLINK-36011, terms → generic word: lost adaptive, scheduler; foreign words statetransitionmanager → B: adaptive; RM3: —; E2: —; E3: —; V3: —
- FLINK-36308, terms → synonym: lost cep; foreign words — → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36511, terms → description: lost initiate; foreign words checkexit, haltonsystemexit, forceprocessexit → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-35708, terms → synonym: lost cta, syntax; foreign words schemadefinition, tableproperties, queryexpression, schema_definition, column_definition, watermark_definition, table_constraint → B: cta; RM3: —; E2: —; E3: cta; V3: cta
- FLINK-36064, terms → description: lost coordinator, rest; foreign words operatoruid, overseeing, string → B: —; RM3: coordinator, rest; E2: —; E3: —; V3: —
- FLINK-36287, terms → description: lost channel, committabl, uc; foreign words awaiting, conduit → B: —; RM3: committabl; E2: —; E3: committabl; V3: committabl
- FLINK-20092, terms → synonym: lost plugin; foreign words dskiptests → B: plugin; RM3: —; E2: —; E3: —; V3: plugin

