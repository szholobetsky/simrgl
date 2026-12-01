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

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 116 | 1.97 | 0.118 (0.071) | 0.118 (0.071) | 0.047 (0.39) | 0.064 | 0.009 (0.0054) | 0.034 (0.26) | 0.036 (0.068) | 0.110 (0.053) | 0.127 (0.0085) | 0.123 (0.014) | 0.113 (0.075) | 0.186 | 0.096 (0.28) | 0.138 (0.0035) | 0.108 (0.05) | 0.127 (0.015) |
| terms → synonym | 118 | 2.07 | 0.246 (0.091) | 0.246 (0.091) | 0.036 (6e-05) | 0.176 | 0.010 (3.2e-06) | 0.052 (0.0012) | 0.139 (0.31) | 0.330 (6.9e-06) | 0.294 (0.00026) | 0.296 (0.00011) | 0.281 (0.0071) | 0.365 | 0.094 (0.037) | 0.324 (2.2e-05) | 0.317 (2.9e-05) | 0.326 (7.4e-06) |
| terms → generic word | 118 | 2.12 | 0.243 (0.18) | 0.243 (0.18) | 0.046 (0.00012) | 0.190 | 0.010 (1.7e-06) | 0.059 (0.0019) | 0.132 (0.12) | 0.303 (0.00048) | 0.300 (0.00046) | 0.296 (0.00025) | 0.266 (0.066) | 0.366 | 0.095 (0.019) | 0.282 (0.0048) | 0.305 (0.00039) | 0.288 (0.0026) |
| terms → description | 117 | 2.08 | 0.258 (0.44) | 0.258 (0.44) | 0.048 (1.1e-05) | 0.224 | 0.014 (1.1e-07) | 0.025 (5e-07) | 0.121 (0.012) | 0.295 (0.031) | 0.312 (0.003) | 0.296 (0.036) | 0.293 (0.088) | 0.399 | 0.089 (0.0014) | 0.311 (0.0055) | 0.295 (0.041) | 0.291 (0.045) |

#### sonar, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.011 (34 / 3205) | 0.053 (7 / 133) | 0.000 (0 / 3) |
| terms → synonym | 0.016 (49 / 3141) | 0.164 (29 / 177) | 0.267 (4 / 15) |
| terms → generic word | 0.018 (56 / 3147) | 0.141 (25 / 177) | 0.308 (4 / 13) |
| terms → description | 0.018 (57 / 3121) | 0.154 (27 / 175) | 0.308 (4 / 13) |
| all | 0.016 (196 / 12614) | 0.133 (88 / 662) | 0.273 (12 / 44) |

#### sonar, K = 10: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.009 (38 / 4186) | 0.073 (15 / 205) | 0.125 (1 / 8) | 0.000 (0 / 1) |
| terms → synonym | 0.012 (50 / 4159) | 0.162 (37 / 229) | 0.214 (6 / 28) | 1.000 (1 / 1) |
| terms → generic word | 0.015 (61 / 4162) | 0.141 (33 / 234) | 0.286 (6 / 21) | 0.000 (0 / 1) |
| terms → description | 0.015 (61 / 4142) | 0.143 (32 / 223) | 0.333 (8 / 24) | 0.000 (0 / 1) |
| all | 0.013 (210 / 16649) | 0.131 (117 / 891) | 0.259 (21 / 81) | 0.250 (1 / 4) |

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

## flink

Substitutions: 200 tasks, 100 with terms; in 12 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### flink, K = 10: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 112 | 2.17 | 0.074 (0.4) | 0.074 (0.4) | 0.011 (0.0008) | 0.096 | 0.003 (0.00026) | 0.007 (0.00048) | 0.029 (0.013) | 0.086 (0.84) | 0.082 (0.76) | 0.106 (0.53) | 0.045 (0.074) | 0.148 | 0.024 (0.0033) | 0.088 (0.88) | 0.080 (0.53) | 0.081 (0.65) |
| terms → synonym | 86 | 1.88 | 0.178 (0.39) | 0.178 (0.39) | 0.009 (4.5e-06) | 0.221 | 0.006 (5.9e-06) | 0.016 (6.6e-06) | 0.106 (0.019) | 0.246 (0.49) | 0.257 (0.28) | 0.270 (0.21) | 0.212 (0.9) | 0.374 | 0.024 (3.2e-05) | 0.236 (0.61) | 0.243 (0.53) | 0.227 (0.8) |
| terms → generic word | 87 | 1.90 | 0.116 (0.039) | 0.116 (0.039) | 0.006 (8.4e-06) | 0.218 | 0.000 (4.2e-06) | 0.011 (2.9e-05) | 0.098 (0.0086) | 0.184 (0.42) | 0.194 (0.52) | 0.208 (0.82) | 0.146 (0.19) | 0.339 | 0.011 (8.6e-06) | 0.170 (0.19) | 0.192 (0.56) | 0.161 (0.23) |
| terms → description | 88 | 1.89 | 0.162 (0.31) | 0.162 (0.31) | 0.009 (7.8e-06) | 0.212 | 0.000 (2.9e-06) | 0.000 (2.9e-06) | 0.082 (0.0047) | 0.209 (0.95) | 0.209 (0.95) | 0.250 (0.33) | 0.164 (0.41) | 0.339 | 0.023 (4.5e-05) | 0.192 (0.63) | 0.202 (0.84) | 0.189 (0.61) |

#### flink, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.009 (27 / 3107) | 0.122 (10 / 82) | 0.333 (1 / 3) |
| terms → synonym | 0.017 (40 / 2343) | 0.153 (17 / 111) | 0.200 (1 / 5) |
| terms → generic word | 0.017 (40 / 2377) | 0.110 (12 / 109) | 0.200 (1 / 5) |
| terms → description | 0.017 (40 / 2414) | 0.121 (13 / 107) | 0.250 (1 / 4) |
| all | 0.014 (147 / 10241) | 0.127 (52 / 409) | 0.235 (4 / 17) |

#### flink, K = 10: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.007 (29 / 4102) | 0.068 (8 / 117) | 0.500 (4 / 8) | — |
| terms → synonym | 0.012 (39 / 3128) | 0.130 (18 / 138) | 0.167 (2 / 12) | — |
| terms → generic word | 0.013 (41 / 3184) | 0.096 (13 / 136) | 0.125 (1 / 8) | — |
| terms → description | 0.012 (38 / 3227) | 0.120 (16 / 133) | 0.111 (1 / 9) | — |
| all | 0.011 (147 / 13641) | 0.105 (55 / 524) | 0.216 (8 / 37) | — |

### flink: examples (random, seed 1; K = 10)

- FLINK-36424, terms → synonym: lost nm; foreign words webhook, classes → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36166, terms → synonym: lost planner; foreign words arraybuffer → B: —; RM3: planner; E2: —; E3: —; V3: —
- FLINK-36279, terms → generic word: lost rescal; foreign words hasdesiredresources, forkjoinpool, os_prio → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36379, terms → synonym: lost uc; foreign words notifycheckpointcompleted → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36555, terms → description: lost alpha, buffer, debloat; foreign words — → B: —; RM3: buffer; E2: —; E3: —; V3: buffer
- FLINK-36360, terms → description: lost dev, docker; foreign words rc1, notes, previewx → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36420, terms → description: lost avro; foreign words — → B: —; RM3: avro; E2: —; E3: —; V3: —
- FLINK-35999, terms → description: lost plugin; foreign words log4j, xbean → B: plugin; RM3: —; E2: —; E3: —; V3: plugin
- FLINK-36011, terms → generic word: lost adaptive, scheduler; foreign words statetransitionmanager → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36308, terms → synonym: lost cep; foreign words — → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-36511, terms → description: lost initiate; foreign words checkexit, haltonsystemexit, forceprocessexit → B: —; RM3: —; E2: —; E3: —; V3: —
- FLINK-35708, terms → synonym: lost cta, syntax; foreign words schemadefinition, tableproperties, queryexpression, schema_definition, column_definition, watermark_definition, table_constraint → B: cta; RM3: —; E2: —; E3: cta; V3: cta
- FLINK-36064, terms → description: lost coordinator, rest; foreign words operatoruid, overseeing, string → B: —; RM3: coordinator; E2: —; E3: —; V3: —
- FLINK-36287, terms → description: lost channel, committabl, uc; foreign words awaiting, conduit → B: —; RM3: —; E2: —; E3: committabl; V3: —
- FLINK-20092, terms → synonym: lost plugin; foreign words dskiptests → B: plugin; RM3: —; E2: —; E3: —; V3: plugin

## sqlfluff

Substitutions: 200 tasks, 199 with terms; in 58 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### sqlfluff, K = 10: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE | NMS | V4N | CAT3 | CAT4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 185 | 3.19 | 0.058 (0.18) | 0.058 (0.18) | 0.010 (0.00081) | 0.042 | 0.002 (0.00025) | 0.020 (0.14) | 0.044 (0.33) | 0.061 (0.073) | 0.058 (0.2) | 0.057 (0.053) | 0.056 (0.3) | 0.100 | 0.019 (0.056) | 0.063 (0.1) | 0.052 (0.31) | 0.059 (0.13) |
| terms → synonym | 198 | 3.88 | 0.171 (0.59) | 0.171 (0.59) | 0.026 (1.2e-10) | 0.155 | 0.024 (6.9e-10) | 0.065 (1.1e-07) | 0.134 (0.2) | 0.218 (0.0011) | 0.237 (1.9e-06) | 0.200 (0.0018) | 0.202 (0.085) | 0.277 | 0.044 (2.4e-08) | 0.223 (0.00046) | 0.210 (0.0036) | 0.200 (0.025) |
| terms → generic word | 199 | 3.96 | 0.122 (0.067) | 0.122 (0.067) | 0.025 (7.4e-11) | 0.141 | 0.020 (7.1e-12) | 0.039 (3.5e-08) | 0.055 (4.3e-06) | 0.166 (0.19) | 0.180 (0.0059) | 0.176 (0.0063) | 0.125 (0.15) | 0.218 | 0.032 (4.3e-10) | 0.169 (0.077) | 0.157 (0.38) | 0.161 (0.3) |
| terms → description | 199 | 3.95 | 0.140 (0.54) | 0.140 (0.54) | 0.018 (1.7e-11) | 0.139 | 0.014 (7.9e-12) | 0.027 (3.6e-10) | 0.066 (3.1e-05) | 0.179 (0.02) | 0.176 (0.021) | 0.167 (0.075) | 0.142 (0.71) | 0.232 | 0.032 (7.6e-09) | 0.170 (0.065) | 0.170 (0.046) | 0.168 (0.1) |

#### sqlfluff, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.012 (60 / 5074) | 0.081 (18 / 221) | 0.125 (1 / 8) |
| terms → synonym | 0.027 (144 / 5307) | 0.220 (62 / 282) | 0.773 (17 / 22) |
| terms → generic word | 0.024 (131 / 5418) | 0.197 (52 / 264) | 0.857 (6 / 7) |
| terms → description | 0.026 (140 / 5428) | 0.191 (48 / 251) | 0.667 (8 / 12) |
| all | 0.022 (475 / 21227) | 0.177 (180 / 1018) | 0.653 (32 / 49) |

#### sqlfluff, K = 10: precision by votes of the four sources RM3 / B / E3 / NMS (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes | 4 votes |
|---|---|---|---|---|
| O − terms removed (rule) | 0.010 (65 / 6741) | 0.055 (16 / 293) | 0.190 (4 / 21) | — |
| terms → synonym | 0.022 (154 / 7054) | 0.173 (64 / 370) | 0.610 (25 / 41) | — |
| terms → generic word | 0.021 (149 / 7215) | 0.148 (49 / 332) | 0.462 (12 / 26) | — |
| terms → description | 0.021 (155 / 7247) | 0.162 (51 / 315) | 0.440 (11 / 25) | 0.000 (0 / 1) |
| all | 0.019 (523 / 28257) | 0.137 (180 / 1310) | 0.460 (52 / 113) | 0.000 (0 / 1) |

### sqlfluff: examples (random, seed 1; K = 10)

- 8512, terms → synonym: lost databrick; foreign words omissions, lists → B: databrick; RM3: databrick; E2: —; E3: —; V3: databrick
- 8644, terms → description: lost changelog, dep, redirect, sourc, stderr, stripp, substitution; foreign words listing, noclobber → B: —; RM3: —; E2: —; E3: dep, redirect; V3: —
- 8338, terms → synonym: lost starter; foreign words fenced → B: —; RM3: —; E2: —; E3: —; V3: —
- 8337, terms → generic word: lost cli, guid, page, team; foreign words sentence, workforce → B: —; RM3: —; E2: —; E3: guid, page; V3: page
- 8475, terms → synonym: lost query, retain, rf, trino, wide; foreign words force_enable, exemption, passing, passed → B: —; RM3: —; E2: —; E3: —; V3: —
- 8451, terms → description: lost history, spac, tsql, yamllint; foreign words lists, lt01, timeline → B: —; RM3: —; E2: —; E3: —; V3: —
- 8337, terms → description: lost cli, guid, page, team; foreign words sentence, digital, webpage → B: —; RM3: —; E2: page; E3: guid, page; V3: page
- 8395, terms → description: lost gap, marker, respace, token, version; foreign words lt01, applyfixes, arithmetica, signindicator → B: —; RM3: —; E2: —; E3: respace; V3: —
- 8656, terms → generic word: lost sparksql; foreign words passed, dialects_test → B: —; RM3: —; E2: —; E3: —; V3: —
- 8241, terms → generic word: lost dynamic, gap, snowflake, warehouse; foreign words adaptive, unavailable, omissions, refresh_mode, refreshmode_types, listed, uses, widened → B: —; RM3: snowflake; E2: —; E3: —; V3: snowflake
- 8419, terms → synonym: lost adjacent, buffer, iterat, reflow, respace; foreign words processspacing, lastwhitespace, returned → B: —; RM3: —; E2: —; E3: —; V3: —
- 8429, terms → description: lost absolute, discovery, linter, sqlfluffignore, walk; foreign words iterfilesin_path, dirname, innerdirname → B: absolute, linter, sqlfluffignore; RM3: —; E2: —; E3: sqlfluffignore; V3: absolute, sqlfluffignore
- 8271, terms → synonym: lost print; foreign words removed_configs, lt05, uses, newpath, maxline_length, removedconfigs → B: —; RM3: —; E2: —; E3: —; V3: —
- 7722, terms → description: lost annotation, cv, init, integration, lazy, plugin, templater, version; foreign words sqlmesh, buildsourcemapping, findmodelblockend, coalescediffopcodes, slicefile, sets, templatesinworker, updateruntimecontext → B: templater; RM3: —; E2: —; E3: —; V3: —
- 8298, terms → description: lost clickhouse, dictionary, query; foreign words — → B: —; RM3: —; E2: —; E3: —; V3: —

