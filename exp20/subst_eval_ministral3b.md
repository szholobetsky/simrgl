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


## sqlfluff

Substitutions: 200 tasks, 199 with terms; in 58 of them the model left a problem after the retries (a replacement holding the term, a word missing) — those terms count as not lost.

### sqlfluff, K = 10: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 185 | 3.19 | 0.067 (0.31) | 0.071 (0.14) | 0.010 (0.00017) | 0.049 | 0.002 (4.9e-05) | 0.023 (0.063) | 0.049 (0.62) | 0.073 (0.035) | 0.075 (0.036) | 0.074 (0.04) | 0.070 (0.14) | 0.114 |
| terms → synonym | 198 | 3.88 | 0.199 (0.8) | 0.200 (0.71) | 0.026 (7.8e-13) | 0.185 | 0.025 (1e-11) | 0.076 (4.3e-09) | 0.151 (0.081) | 0.255 (0.0004) | 0.255 (0.00048) | 0.231 (0.006) | 0.226 (0.13) | 0.307 |
| terms → generic word | 199 | 3.96 | 0.149 (0.16) | 0.137 (0.021) | 0.025 (2.1e-12) | 0.166 | 0.026 (1.2e-11) | 0.040 (7.2e-10) | 0.069 (2e-06) | 0.202 (0.0091) | 0.205 (0.014) | 0.191 (0.048) | 0.147 (0.14) | 0.247 |
| terms → description | 199 | 3.95 | 0.160 (0.77) | 0.157 (0.62) | 0.018 (7.3e-13) | 0.160 | 0.021 (1.6e-11) | 0.030 (2.4e-11) | 0.081 (0.00026) | 0.209 (0.0025) | 0.207 (0.0033) | 0.195 (0.0038) | 0.157 (0.55) | 0.270 |

#### sqlfluff, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.009 (64 / 6802) | 0.072 (23 / 320) | 0.091 (1 / 11) |
| terms → synonym | 0.021 (161 / 7686) | 0.189 (78 / 412) | 0.588 (20 / 34) |
| terms → generic word | 0.020 (156 / 7776) | 0.173 (65 / 375) | 0.429 (6 / 14) |
| terms → description | 0.021 (162 / 7750) | 0.149 (58 / 389) | 0.444 (8 / 18) |
| all | 0.018 (543 / 30014) | 0.150 (224 / 1496) | 0.455 (35 / 77) |

### sqlfluff, K = 20: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 185 | 3.19 | 0.096 (0.22) | 0.095 (0.23) | 0.010 (1.8e-06) | 0.073 | 0.003 (4.1e-07) | 0.036 (0.0089) | 0.080 (0.65) | 0.099 (0.095) | 0.099 (0.13) | 0.102 (0.052) | 0.102 (0.15) | 0.173 |
| terms → synonym | 198 | 3.88 | 0.241 (0.81) | 0.234 (0.91) | 0.026 (1.5e-16) | 0.228 | 0.037 (1.1e-13) | 0.087 (1.6e-11) | 0.193 (0.1) | 0.311 (3.2e-05) | 0.318 (6.1e-06) | 0.265 (0.013) | 0.275 (0.03) | 0.371 |
| terms → generic word | 199 | 3.96 | 0.202 (0.35) | 0.200 (0.32) | 0.025 (1.4e-16) | 0.213 | 0.034 (4.1e-14) | 0.047 (3.6e-13) | 0.098 (1.1e-07) | 0.244 (0.1) | 0.254 (0.019) | 0.231 (0.34) | 0.181 (0.045) | 0.323 |
| terms → description | 199 | 3.95 | 0.196 (0.28) | 0.207 (0.48) | 0.018 (1.3e-16) | 0.219 | 0.029 (5.8e-14) | 0.040 (2.6e-14) | 0.123 (4.2e-05) | 0.257 (0.023) | 0.256 (0.034) | 0.243 (0.1) | 0.203 (0.46) | 0.338 |

#### sqlfluff, K = 20: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.008 (91 / 11443) | 0.035 (29 / 830) | 0.136 (6 / 44) |
| terms → synonym | 0.013 (166 / 13262) | 0.121 (114 / 946) | 0.385 (30 / 78) |
| terms → generic word | 0.013 (181 / 13562) | 0.105 (93 / 886) | 0.245 (13 / 53) |
| terms → description | 0.013 (174 / 13652) | 0.101 (91 / 898) | 0.291 (16 / 55) |
| all | 0.012 (612 / 51919) | 0.092 (327 / 3560) | 0.283 (65 / 230) |

### sqlfluff, K = 50: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | mean T_i (terms) | B | DM | NM | RM3 | RND | E2 | E3 | V3 | V4 | V(B,RM3) | V(B,E3) | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − terms removed (rule) | 185 | 3.19 | 0.168 (0.11) | 0.169 (0.1) | 0.010 (1.1e-09) | 0.128 | 0.010 (1.3e-09) | 0.063 (0.00087) | 0.146 (0.38) | 0.179 (0.0018) | 0.181 (0.0027) | 0.158 (0.029) | 0.173 (0.045) | 0.288 |
| terms → synonym | 198 | 3.88 | 0.316 (0.59) | 0.315 (0.56) | 0.026 (3.8e-22) | 0.324 | 0.058 (1.9e-16) | 0.121 (1.1e-13) | 0.268 (0.015) | 0.395 (8.3e-05) | 0.398 (7.1e-05) | 0.362 (0.013) | 0.368 (0.11) | 0.472 |
| terms → generic word | 199 | 3.96 | 0.294 (0.78) | 0.287 (0.59) | 0.025 (1.7e-21) | 0.308 | 0.056 (1.4e-16) | 0.083 (9.5e-16) | 0.173 (2.4e-07) | 0.347 (0.027) | 0.347 (0.028) | 0.341 (0.016) | 0.288 (0.33) | 0.445 |
| terms → description | 199 | 3.95 | 0.281 (0.15) | 0.282 (0.19) | 0.018 (7.1e-23) | 0.315 | 0.053 (4.3e-18) | 0.074 (4.9e-17) | 0.195 (1.3e-06) | 0.366 (0.0031) | 0.370 (0.0018) | 0.343 (0.042) | 0.298 (0.42) | 0.444 |

#### sqlfluff, K = 50: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.005 (128 / 25180) | 0.017 (50 / 2876) | 0.054 (15 / 277) |
| terms → synonym | 0.006 (188 / 28948) | 0.048 (144 / 2971) | 0.214 (65 / 304) |
| terms → generic word | 0.007 (221 / 29526) | 0.045 (132 / 2965) | 0.154 (41 / 267) |
| terms → description | 0.007 (209 / 29869) | 0.047 (137 / 2904) | 0.142 (36 / 253) |
| all | 0.007 (746 / 113523) | 0.040 (463 / 11716) | 0.143 (157 / 1101) |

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

