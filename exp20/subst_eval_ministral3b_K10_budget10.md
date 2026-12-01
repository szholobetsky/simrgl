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
| O − terms removed (rule) | 112 | 2.17 | 0.074 (0.4) | 0.074 (0.4) | 0.011 (0.0008) | 0.096 | 0.003 (0.00026) | 0.007 (0.00048) | 0.029 (0.013) | 0.086 (0.84) | 0.082 (0.76) | 0.106 (0.53) | 0.045 (0.074) | 0.148 |
| terms → synonym | 86 | 1.88 | 0.178 (0.39) | 0.178 (0.39) | 0.009 (4.5e-06) | 0.221 | 0.006 (5.9e-06) | 0.016 (6.6e-06) | 0.106 (0.019) | 0.246 (0.49) | 0.257 (0.28) | 0.270 (0.21) | 0.218 (0.99) | 0.374 |
| terms → generic word | 87 | 1.90 | 0.116 (0.039) | 0.116 (0.039) | 0.006 (8.4e-06) | 0.218 | 0.000 (4.2e-06) | 0.011 (2.9e-05) | 0.098 (0.0086) | 0.184 (0.42) | 0.194 (0.52) | 0.208 (0.82) | 0.146 (0.19) | 0.339 |
| terms → description | 88 | 1.89 | 0.162 (0.31) | 0.162 (0.31) | 0.009 (7.8e-06) | 0.212 | 0.000 (2.9e-06) | 0.000 (2.9e-06) | 0.082 (0.0047) | 0.209 (0.95) | 0.209 (0.95) | 0.250 (0.33) | 0.164 (0.41) | 0.339 |

#### flink, K = 10: precision by votes (hits / proposed stems)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms removed (rule) | 0.009 (27 / 3107) | 0.122 (10 / 82) | 0.333 (1 / 3) |
| terms → synonym | 0.017 (40 / 2343) | 0.153 (17 / 111) | 0.200 (1 / 5) |
| terms → generic word | 0.017 (40 / 2378) | 0.109 (12 / 110) | 0.250 (1 / 4) |
| terms → description | 0.017 (40 / 2414) | 0.121 (13 / 107) | 0.250 (1 / 4) |
| all | 0.014 (147 / 10242) | 0.127 (52 / 410) | 0.250 (4 / 16) |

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

