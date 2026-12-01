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

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | V3L50 | V(B,RM3)L50 | V3L100 | V(B,RM3)L100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 116 | 1.97 | 0.152 (0.07) | 0.149 (0.065) | 0.047 (0.13) | 0.085 | 0.009 (0.001) | 0.038 (0.11) | 0.046 (0.069) | 0.134 (0.068) | 0.147 (0.036) | 0.127 (0.11) | 0.117 (0.25) | 0.240 | 0.165 (0.0058) | 0.141 (0.058) | 0.153 (0.017) | 0.113 (0.26) |
| terms → synonym | 118 | 2.07 | 0.270 (0.096) | 0.253 (0.23) | 0.036 (5.8e-06) | 0.207 | 0.010 (3.9e-07) | 0.052 (0.00017) | 0.157 (0.23) | 0.350 (1.1e-05) | 0.367 (1.3e-06) | 0.320 (3.5e-05) | 0.298 (0.025) | 0.406 | 0.356 (7.8e-05) | 0.304 (0.00039) | 0.319 (0.0014) | 0.269 (0.031) |
| terms → generic word | 118 | 2.12 | 0.277 (0.096) | 0.264 (0.24) | 0.046 (1.4e-05) | 0.217 | 0.010 (2.3e-07) | 0.063 (0.00056) | 0.136 (0.053) | 0.350 (3.4e-05) | 0.337 (0.00014) | 0.334 (3.2e-05) | 0.296 (0.061) | 0.399 | 0.352 (1.5e-05) | 0.335 (3.6e-05) | 0.324 (0.00021) | 0.258 (0.057) |
| terms → description | 117 | 2.08 | 0.285 (0.18) | 0.287 (0.21) | 0.048 (5.5e-06) | 0.234 | 0.016 (5.5e-08) | 0.034 (1.4e-06) | 0.140 (0.025) | 0.327 (0.004) | 0.328 (0.0033) | 0.331 (0.0021) | 0.310 (0.058) | 0.430 | 0.361 (0.00042) | 0.327 (0.0015) | 0.358 (0.0001) | 0.287 (0.021) |

#### sonar, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.011 (44 / 3998) | 0.054 (10 / 185) | 0.000 (0 / 4) |
| terms → synonym | 0.013 (52 / 3951) | 0.169 (37 / 219) | 0.235 (4 / 17) |
| terms → generic word | 0.015 (61 / 3946) | 0.142 (32 / 226) | 0.250 (4 / 16) |
| terms → description | 0.016 (62 / 3916) | 0.137 (31 / 226) | 0.357 (5 / 14) |
| all | 0.014 (219 / 15811) | 0.129 (110 / 856) | 0.255 (13 / 51) |

#### sonar, K = 10: V3L50's answer by its votes in the K = 50 lists (hits / words)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.012 (3 / 245) | 0.025 (28 / 1116) | 0.040 (4 / 99) |
| terms → synonym | 0.030 (6 / 199) | 0.044 (51 / 1149) | 0.144 (19 / 132) |
| terms → generic word | 0.022 (4 / 186) | 0.046 (53 / 1161) | 0.133 (18 / 135) |
| terms → description | 0.016 (3 / 189) | 0.051 (59 / 1149) | 0.136 (18 / 132) |
| all | 0.020 (16 / 819) | 0.042 (191 / 4575) | 0.118 (59 / 498) |

#### sonar, K = 10: V3L100's answer by its votes in the K = 100 lists (hits / words)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | — | 0.021 (25 / 1169) | 0.031 (9 / 291) |
| terms → synonym | 0.000 (0 / 2) | 0.037 (41 / 1123) | 0.087 (31 / 355) |
| terms → generic word | 0.000 (0 / 2) | 0.042 (46 / 1103) | 0.072 (27 / 377) |
| terms → description | — | 0.044 (49 / 1113) | 0.087 (31 / 357) |
| all | 0.000 (0 / 4) | 0.036 (161 / 4508) | 0.071 (98 / 1380) |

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

## flink

Substitutions: 200 tasks, 100 with terms; in 12 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### flink, K = 10: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | V3L50 | V(B,RM3)L50 | V3L100 | V(B,RM3)L100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.080 (0.4) | 0.077 (0.3) | 0.011 (0.00033) | 0.105 | 0.003 (0.0001) | 0.007 (0.0002) | 0.033 (0.0094) | 0.100 (0.9) | 0.095 (0.76) | 0.117 (0.45) | 0.062 (0.11) | 0.168 | 0.145 (0.063) | 0.136 (0.13) | 0.158 (0.035) | 0.140 (0.15) |
| terms → synonym | 86 | 1.88 | 0.187 (0.32) | 0.182 (0.27) | 0.009 (2e-06) | 0.236 | 0.006 (2.8e-06) | 0.016 (3e-06) | 0.109 (0.0096) | 0.293 (0.15) | 0.271 (0.33) | 0.279 (0.29) | 0.235 (0.96) | 0.374 | 0.297 (0.12) | 0.284 (0.23) | 0.281 (0.21) | 0.235 (0.95) |
| terms → generic word | 87 | 1.90 | 0.122 (0.035) | 0.127 (0.051) | 0.006 (4.2e-06) | 0.229 | 0.000 (1.9e-06) | 0.013 (1.1e-05) | 0.104 (0.0071) | 0.230 (0.82) | 0.196 (0.5) | 0.222 (0.88) | 0.149 (0.15) | 0.355 | 0.225 (0.95) | 0.212 (0.74) | 0.234 (0.92) | 0.184 (0.32) |
| terms → description | 88 | 1.89 | 0.170 (0.2) | 0.173 (0.2) | 0.009 (2.2e-06) | 0.239 | 0.001 (6.4e-07) | 0.001 (6.4e-07) | 0.116 (0.012) | 0.250 (0.75) | 0.224 (0.75) | 0.279 (0.3) | 0.173 (0.26) | 0.379 | 0.270 (0.44) | 0.261 (0.51) | 0.246 (0.84) | 0.192 (0.37) |

#### flink, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.008 (32 / 3910) | 0.087 (10 / 115) | 0.200 (1 / 5) |
| terms → synonym | 0.014 (41 / 2998) | 0.131 (19 / 145) | 0.200 (1 / 5) |
| terms → generic word | 0.014 (43 / 3056) | 0.099 (13 / 131) | 0.167 (1 / 6) |
| terms → description | 0.014 (43 / 3094) | 0.103 (15 / 145) | 0.333 (2 / 6) |
| all | 0.012 (159 / 13058) | 0.106 (57 / 536) | 0.227 (5 / 22) |

#### flink, K = 10: V3L50's answer by its votes in the K = 50 lists (hits / words)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.011 (5 / 463) | 0.025 (22 / 880) | 0.143 (6 / 42) |
| terms → synonym | 0.020 (5 / 249) | 0.043 (34 / 787) | 0.138 (9 / 65) |
| terms → generic word | 0.008 (2 / 254) | 0.037 (30 / 804) | 0.093 (5 / 54) |
| terms → description | 0.021 (6 / 289) | 0.040 (32 / 793) | 0.077 (4 / 52) |
| all | 0.014 (18 / 1255) | 0.036 (118 / 3264) | 0.113 (24 / 213) |

#### flink, K = 10: V3L100's answer by its votes in the K = 100 lists (hits / words)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.000 (0 / 30) | 0.019 (23 / 1228) | 0.094 (12 / 127) |
| terms → synonym | 0.000 (0 / 9) | 0.032 (30 / 938) | 0.097 (15 / 154) |
| terms → generic word | 0.000 (0 / 10) | 0.025 (24 / 946) | 0.090 (14 / 156) |
| terms → description | 0.000 (0 / 4) | 0.033 (32 / 963) | 0.036 (6 / 167) |
| all | 0.000 (0 / 53) | 0.027 (109 / 4075) | 0.078 (47 / 604) |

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

## sqlfluff

Substitutions: 200 tasks, 199 with terms; in 58 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### sqlfluff, K = 10: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | V3L50 | V(B,RM3)L50 | V3L100 | V(B,RM3)L100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 185 | 3.19 | 0.067 (0.31) | 0.071 (0.14) | 0.010 (0.00017) | 0.049 | 0.002 (4.9e-05) | 0.023 (0.063) | 0.049 (0.62) | 0.073 (0.035) | 0.075 (0.036) | 0.074 (0.04) | 0.070 (0.14) | 0.114 | 0.082 (0.00042) | 0.076 (0.0033) | 0.095 (0.00018) | 0.084 (0.0031) |
| terms → synonym | 198 | 3.88 | 0.199 (0.8) | 0.200 (0.71) | 0.026 (7.8e-13) | 0.185 | 0.025 (1e-11) | 0.076 (4.3e-09) | 0.150 (0.066) | 0.249 (0.00072) | 0.253 (0.00048) | 0.231 (0.006) | 0.226 (0.13) | 0.307 | 0.271 (4.2e-06) | 0.244 (0.00055) | 0.276 (2.4e-06) | 0.225 (0.011) |
| terms → generic word | 199 | 3.96 | 0.149 (0.16) | 0.137 (0.021) | 0.025 (2.1e-12) | 0.166 | 0.026 (1.2e-11) | 0.040 (7.2e-10) | 0.068 (1.5e-06) | 0.201 (0.011) | 0.206 (0.0084) | 0.191 (0.048) | 0.147 (0.14) | 0.246 | 0.200 (0.045) | 0.216 (0.0013) | 0.207 (0.013) | 0.195 (0.062) |
| terms → description | 199 | 3.95 | 0.160 (0.77) | 0.157 (0.62) | 0.018 (7.3e-13) | 0.160 | 0.021 (1.6e-11) | 0.030 (2.4e-11) | 0.082 (0.00029) | 0.210 (0.0019) | 0.209 (0.0043) | 0.195 (0.0038) | 0.156 (0.51) | 0.271 | 0.231 (8.5e-05) | 0.215 (0.00011) | 0.231 (7.4e-05) | 0.188 (0.15) |

#### sqlfluff, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.009 (64 / 6805) | 0.073 (23 / 317) | 0.083 (1 / 12) |
| terms → synonym | 0.021 (163 / 7690) | 0.188 (77 / 410) | 0.588 (20 / 34) |
| terms → generic word | 0.020 (155 / 7776) | 0.175 (65 / 372) | 0.375 (6 / 16) |
| terms → description | 0.021 (161 / 7749) | 0.153 (59 / 385) | 0.381 (8 / 21) |
| all | 0.018 (543 / 30020) | 0.151 (224 / 1484) | 0.422 (35 / 83) |

#### sqlfluff, K = 10: V3L50's answer by its votes in the K = 50 lists (hits / words)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.023 (4 / 171) | 0.019 (38 / 2051) | 0.054 (15 / 279) |
| terms → synonym | 0.034 (7 / 208) | 0.055 (131 / 2364) | 0.212 (64 / 302) |
| terms → generic word | 0.007 (2 / 270) | 0.050 (117 / 2320) | 0.148 (40 / 270) |
| terms → description | 0.036 (10 / 278) | 0.055 (128 / 2333) | 0.134 (34 / 254) |
| all | 0.025 (23 / 927) | 0.046 (414 / 9068) | 0.138 (153 / 1105) |

#### sqlfluff, K = 10: V3L100's answer by its votes in the K = 100 lists (hits / words)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.000 (0 / 2) | 0.020 (30 / 1483) | 0.029 (29 / 1016) |
| terms → synonym | — | 0.051 (98 / 1939) | 0.112 (105 / 935) |
| terms → generic word | — | 0.049 (97 / 1967) | 0.075 (67 / 893) |
| terms → description | — | 0.049 (96 / 1975) | 0.087 (77 / 890) |
| all | 0.000 (0 / 2) | 0.044 (321 / 7364) | 0.074 (278 / 3734) |

### sqlfluff: examples (random, seed 1; K = 10)

- 8512, terms → synonym: lost databrick; foreign words omissions, lists → B: databrick; RM3: databrick; E2: —; E3: —; V3: databrick
- 8644, terms → description: lost changelog, dep, redirect, sourc, stderr, stripp, substitution; foreign words listing, noclobber → B: —; RM3: —; E2: —; E3: dep, redirect; V3: —
- 8338, terms → synonym: lost starter; foreign words fenced → B: —; RM3: —; E2: —; E3: —; V3: —
- 8337, terms → generic word: lost cli, guid, page, team; foreign words sentence, workforce → B: —; RM3: —; E2: —; E3: guid, page; V3: page
- 8475, terms → synonym: lost query, retain, rf, trino, wide; foreign words force_enable, exemption, passing, passed → B: rf; RM3: —; E2: —; E3: —; V3: —
- 8451, terms → description: lost history, spac, tsql, yamllint; foreign words lists, lt01, timeline → B: —; RM3: —; E2: —; E3: tsql; V3: —
- 8337, terms → description: lost cli, guid, page, team; foreign words sentence, digital, webpage → B: —; RM3: —; E2: page; E3: guid, page; V3: guid, page
- 8395, terms → description: lost gap, marker, respace, token, version; foreign words lt01, applyfixes, arithmetica, signindicator → B: —; RM3: —; E2: —; E3: gap, respace; V3: —
- 8656, terms → generic word: lost sparksql; foreign words passed, dialects_test → B: —; RM3: —; E2: —; E3: —; V3: —
- 8241, terms → generic word: lost dynamic, gap, snowflake, warehouse; foreign words adaptive, unavailable, omissions, refresh_mode, refreshmode_types, listed, uses, widened → B: —; RM3: snowflake; E2: —; E3: —; V3: snowflake
- 8419, terms → synonym: lost adjacent, buffer, iterat, reflow, respace; foreign words processspacing, lastwhitespace, returned → B: buffer; RM3: —; E2: —; E3: respace; V3: —
- 8429, terms → description: lost absolute, discovery, linter, sqlfluffignore, walk; foreign words iterfilesin_path, dirname, innerdirname → B: absolute, linter, sqlfluffignore; RM3: —; E2: —; E3: sqlfluffignore; V3: absolute, sqlfluffignore
- 8271, terms → synonym: lost print; foreign words removed_configs, lt05, uses, newpath, maxline_length, removedconfigs → B: —; RM3: —; E2: —; E3: —; V3: —
- 7722, terms → description: lost annotation, cv, init, integration, lazy, plugin, templater, version; foreign words sqlmesh, buildsourcemapping, findmodelblockend, coalescediffopcodes, slicefile, sets, templatesinworker, updateruntimecontext → B: templater; RM3: —; E2: —; E3: —; V3: —
- 8298, terms → description: lost clickhouse, dictionary, query; foreign words — → B: —; RM3: —; E2: —; E3: —; V3: —

