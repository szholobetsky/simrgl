# exp20 — a bridge from the world's words to the project's terms

python terms3.py sonar flink   -> exp20/terms3.md

A substituted word (linter -> checker) cannot be translated back from the project's own texts: the
project never says `checker`. A general embedding model (granite-embedding:30m, Ollama, local) knows
that checker ~ linter ~ verifier; the project knows which of those it uses. So:

  candidates  every word the code knows (parts of the identifiers the code defines, svitovyd map, and
              path words; >= 3 letters, not a stop word, not in the query) — NOT the term list the
              measure scores (variant (a), agreed: the method must not choose from the answer set)
  E1  the degraded query (whole) vs each candidate word embedded alone (exp17.12's GW)
  E2  each FOREIGN word of the query (one the project never uses: not in past tasks, not in the code;
      all the query's words when there is none) vs each candidate alone; a candidate's score = its
      best cosine over those words
  E3  the degraded query vs each candidate's CONTEXT: the word, the titles of up to 5 past tasks that
      use it, and up to 10 identifiers of the code that hold it

Compared on the same measure as terms2 (T_i lost terms, V_i brought back, R_i = V_i / T_i) with the
same word budget n_K = K D-masks words + 3 names (what boyan gives at K):
  B     boyan as is            RM3   pseudo-relevance feedback, n_K words      RND  random names
  E1..E3 alone, n_K words
  B+E1, B+E3  boyan's ceil(K/2) D-masks words + 3 names, the rest of n_K from E (no repeats)
Paired Wilcoxon of each against RM3 over the tasks with T_i >= 1.


## sonar

407 terms (scored), 14109 candidate words (the code's).

### sonar, K = 10: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | n_K words | B | RM3 | RND | E1 | E2 | E3 | B+E1 | B+E3 |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 116 | 13 | 0.152 (0.077) | 0.088 | 0.009 (0.00071) | 0.009 (0.00071) | 0.038 (0.062) | 0.054 (0.13) | 0.129 (0.21) | 0.151 (0.053) |
| title only | 94 | 13 | 0.178 (0.011) | 0.071 | 0.011 (0.021) | 0.014 (0.031) | 0.020 (0.043) | 0.061 (0.72) | 0.143 (0.053) | 0.168 (0.013) |
| qwen3.6, general words | 94 | 13 | 0.168 (0.047) | 0.098 | 0.009 (0.0043) | 0.009 (0.0043) | 0.073 (0.58) | 0.078 (0.67) | 0.163 (0.057) | 0.191 (0.015) |
| granite 3b, simple words | 59 | 13 | 0.157 (0.34) | 0.093 | 0.000 (0.02) | 0.025 (0.11) | 0.107 (0.83) | 0.175 (0.058) | 0.076 (0.63) | 0.167 (0.15) |
| ministral 3b, wrong synonyms | 114 | 13 | 0.053 (0.7) | 0.065 | 0.006 (0.0061) | 0.012 (0.017) | 0.013 (0.025) | 0.108 (0.15) | 0.054 (0.73) | 0.097 (0.24) |
| llama 8b, wrong synonyms | 104 | 13 | 0.104 (0.89) | 0.108 | 0.000 (0.00034) | 0.048 (0.12) | 0.062 (0.25) | 0.106 (0.96) | 0.104 (0.94) | 0.130 (0.6) |

### sonar, K = 20: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | n_K words | B | RM3 | RND | E1 | E2 | E3 | B+E1 | B+E3 |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 116 | 23 | 0.194 (0.056) | 0.113 | 0.013 (0.00086) | 0.013 (0.00086) | 0.038 (0.019) | 0.109 (0.89) | 0.152 (0.32) | 0.186 (0.062) |
| title only | 94 | 23 | 0.217 (0.011) | 0.106 | 0.015 (0.0031) | 0.014 (0.0033) | 0.023 (0.007) | 0.093 (0.64) | 0.189 (0.04) | 0.217 (0.0077) |
| qwen3.6, general words | 94 | 23 | 0.208 (0.042) | 0.126 | 0.009 (0.00088) | 0.025 (0.0074) | 0.103 (0.67) | 0.113 (0.84) | 0.176 (0.2) | 0.205 (0.067) |
| granite 3b, simple words | 59 | 23 | 0.191 (0.63) | 0.144 | 0.000 (0.0035) | 0.025 (0.023) | 0.124 (0.69) | 0.192 (0.42) | 0.174 (0.77) | 0.256 (0.074) |
| ministral 3b, wrong synonyms | 114 | 23 | 0.083 (0.9) | 0.090 | 0.028 (0.043) | 0.029 (0.035) | 0.022 (0.023) | 0.141 (0.099) | 0.064 (0.33) | 0.136 (0.11) |
| llama 8b, wrong synonyms | 104 | 23 | 0.145 (0.78) | 0.154 | 0.014 (0.0002) | 0.067 (0.055) | 0.066 (0.034) | 0.127 (0.44) | 0.148 (0.89) | 0.178 (0.64) |

### sonar, K = 50: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | n_K words | B | RM3 | RND | E1 | E2 | E3 | B+E1 | B+E3 |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 116 | 53 | 0.257 (0.047) | 0.170 | 0.035 (0.00045) | 0.019 (2.3e-05) | 0.051 (0.0022) | 0.164 (0.85) | 0.210 (0.36) | 0.286 (0.0097) |
| title only | 94 | 53 | 0.249 (0.58) | 0.217 | 0.063 (0.0012) | 0.020 (1.2e-05) | 0.023 (2e-05) | 0.202 (0.73) | 0.243 (0.6) | 0.317 (0.032) |
| qwen3.6, general words | 94 | 53 | 0.249 (0.41) | 0.277 | 0.028 (4e-06) | 0.063 (4.3e-05) | 0.119 (0.0028) | 0.183 (0.074) | 0.244 (0.36) | 0.288 (0.89) |
| granite 3b, simple words | 59 | 53 | 0.210 (0.096) | 0.305 | 0.058 (0.00017) | 0.031 (0.00014) | 0.141 (0.018) | 0.257 (0.4) | 0.213 (0.14) | 0.321 (0.81) |
| ministral 3b, wrong synonyms | 114 | 53 | 0.127 (0.31) | 0.159 | 0.064 (0.018) | 0.042 (0.00089) | 0.041 (0.0018) | 0.233 (0.044) | 0.128 (0.41) | 0.230 (0.03) |
| llama 8b, wrong synonyms | 104 | 53 | 0.217 (0.29) | 0.255 | 0.025 (1.7e-06) | 0.090 (0.0032) | 0.087 (0.0008) | 0.226 (0.46) | 0.259 (0.76) | 0.294 (0.48) |

### sonar: examples (random, seed 1; K = 10): lost terms → brought back

- SONAR-23125, O − terms (rule): lost framework, spr; foreign words s6680, s6776, s7044, s5147, s6549, s6547 → B: —; RM3: —; E2: —; E3: —
- SONAR-23153, qwen3.6, general words: lost live; foreign words — → B: —; RM3: —; E2: —; E3: —
- SONAR-22716, ministral 3b, wrong synonyms: lost combine, graph; foreign words funny, fun, school → B: graph; RM3: —; E2: —; E3: —
- SONAR-22710, O − terms (rule): lost fallback, sidebar; foreign words — → B: sidebar; RM3: —; E2: —; E3: —
- SONAR-22788, title only: lost release, uri; foreign words — → B: —; RM3: —; E2: —; E3: release
- SONAR-23067, O − terms (rule): lost detection; foreign words — → B: —; RM3: —; E2: —; E3: —
- SONAR-22948, qwen3.6, general words: lost release; foreign words — → B: release; RM3: —; E2: release; E3: —
- SONAR-22717, ministral 3b, wrong synonyms: lost breakdown; foreign words scoreboard → B: —; RM3: —; E2: —; E3: —
- SONAR-22697, qwen3.6, general words: lost react, world; foreign words lists → B: —; RM3: —; E2: —; E3: —
- SONAR-22874, qwen3.6, general words: lost live, projectmeasur; foreign words classes → B: —; RM3: —; E2: —; E3: —
- SONAR-22315, granite 3b, simple words: lost audit, deque; foreign words — → B: —; RM3: —; E2: —; E3: —
- SONAR-23332, title only: lost prop; foreign words — → B: —; RM3: —; E2: —; E3: prop

## flink

758 terms (scored), 34771 candidate words (the code's).

### flink, K = 10: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | n_K words | B | RM3 | RND | E1 | E2 | E3 | B+E1 | B+E3 |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 112 | 13 | 0.080 (0.4) | 0.105 | 0.003 (0.0001) | 0.011 (0.00058) | 0.007 (0.0002) | 0.033 (0.0094) | 0.046 (0.047) | 0.055 (0.086) |
| title only | 69 | 13 | 0.129 (0.25) | 0.092 | 0.007 (0.0089) | 0.043 (0.21) | 0.027 (0.053) | 0.056 (0.34) | 0.118 (0.23) | 0.116 (0.16) |
| qwen3.6, general words | 105 | 13 | 0.083 (0.15) | 0.135 | 0.008 (6.9e-05) | 0.006 (3.4e-05) | 0.033 (0.0023) | 0.096 (0.23) | 0.054 (0.0092) | 0.087 (0.099) |
| granite 3b, simple words | 48 | 13 | 0.167 (0.26) | 0.108 | 0.000 (0.011) | 0.062 (0.31) | 0.042 (0.1) | 0.090 (0.86) | 0.188 (0.11) | 0.188 (0.11) |
| ministral 3b, wrong synonyms | 113 | 13 | 0.024 (0.023) | 0.064 | 0.006 (0.0013) | 0.003 (0.00091) | 0.003 (0.00091) | 0.066 (0.82) | 0.015 (0.0038) | 0.036 (0.053) |
| llama 8b, wrong synonyms | 111 | 13 | 0.093 (0.82) | 0.093 | 0.005 (0.00065) | 0.000 (0.00017) | 0.008 (0.00043) | 0.062 (0.28) | 0.062 (0.37) | 0.079 (0.75) |

### flink, K = 20: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | n_K words | B | RM3 | RND | E1 | E2 | E3 | B+E1 | B+E3 |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 112 | 22 | 0.115 (0.29) | 0.152 | 0.005 (4e-06) | 0.011 (1.8e-05) | 0.016 (4e-05) | 0.047 (0.00067) | 0.086 (0.072) | 0.100 (0.12) |
| title only | 69 | 23 | 0.169 (0.38) | 0.137 | 0.014 (0.0024) | 0.043 (0.022) | 0.034 (0.0073) | 0.101 (0.34) | 0.156 (0.62) | 0.168 (0.36) |
| qwen3.6, general words | 105 | 23 | 0.115 (0.2) | 0.170 | 0.016 (1.5e-05) | 0.018 (2.4e-05) | 0.056 (0.002) | 0.122 (0.18) | 0.088 (0.031) | 0.140 (0.52) |
| granite 3b, simple words | 48 | 23 | 0.191 (0.2) | 0.129 | 0.000 (0.0067) | 0.073 (0.3) | 0.042 (0.062) | 0.111 (0.78) | 0.208 (0.14) | 0.215 (0.11) |
| ministral 3b, wrong synonyms | 113 | 23 | 0.024 (0.0013) | 0.099 | 0.006 (7.1e-05) | 0.012 (0.0004) | 0.012 (0.0004) | 0.078 (0.32) | 0.027 (0.0024) | 0.087 (0.44) |
| llama 8b, wrong synonyms | 111 | 23 | 0.135 (0.52) | 0.117 | 0.014 (0.00058) | 0.000 (5.1e-05) | 0.008 (7.2e-05) | 0.077 (0.23) | 0.093 (0.54) | 0.136 (0.49) |

### flink, K = 50: mean R_i (p of the paired Wilcoxon against RM3)

| degraded query | tasks with T_i ≥ 1 | n_K words | B | RM3 | RND | E1 | E2 | E3 | B+E1 | B+E3 |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 112 | 51 | 0.162 (0.13) | 0.213 | 0.007 (7.9e-08) | 0.015 (1.4e-06) | 0.021 (3.7e-07) | 0.079 (0.00028) | 0.145 (0.067) | 0.159 (0.11) |
| title only | 69 | 53 | 0.210 (0.9) | 0.214 | 0.022 (0.00016) | 0.047 (0.00042) | 0.041 (0.00018) | 0.118 (0.029) | 0.200 (0.79) | 0.246 (0.41) |
| qwen3.6, general words | 105 | 53 | 0.178 (0.096) | 0.263 | 0.016 (6.1e-08) | 0.053 (9.1e-06) | 0.083 (0.00028) | 0.189 (0.13) | 0.140 (0.0051) | 0.231 (0.49) |
| granite 3b, simple words | 48 | 53 | 0.236 (1) | 0.231 | 0.000 (0.00023) | 0.104 (0.083) | 0.052 (0.0042) | 0.201 (0.88) | 0.243 (0.75) | 0.271 (0.39) |
| ministral 3b, wrong synonyms | 113 | 53 | 0.049 (0.00011) | 0.158 | 0.031 (5e-05) | 0.014 (8.7e-06) | 0.016 (1.8e-05) | 0.094 (0.04) | 0.036 (5.4e-05) | 0.103 (0.048) |
| llama 8b, wrong synonyms | 111 | 53 | 0.172 (0.72) | 0.193 | 0.042 (0.00019) | 0.017 (4.7e-06) | 0.030 (2.3e-05) | 0.139 (0.11) | 0.140 (0.19) | 0.240 (0.14) |

### flink: examples (random, seed 1; K = 10): lost terms → brought back

- FLINK-36374, O − terms (rule): lost bundle, rocksdb, shortcut, statebackend; foreign words — → B: rocksdb; RM3: —; E2: —; E3: —
- FLINK-36217, granite 3b, simple words: lost powermock; foreign words — → B: —; RM3: powermock; E2: powermock; E3: powermock
- FLINK-36348, ministral 3b, wrong synonyms: lost consumption, credit, end, netty; foreign words rusty, cbcb9d, trying → B: —; RM3: netty; E2: —; E3: —
- FLINK-36279, O − terms (rule): lost adaptive, rescal, rescale, scheduler; foreign words — → B: —; RM3: scheduler; E2: —; E3: —
- FLINK-25920, title only: lost barrier, unalign; foreign words — → B: barrier; RM3: —; E2: —; E3: —
- FLINK-36348, O − terms (rule): lost channel, consumption, credit, netty, network, shuffle; foreign words — → B: network; RM3: network; E2: —; E3: —
- FLINK-36435, qwen3.6, general words: lost aws; foreign words — → B: —; RM3: —; E2: —; E3: —
- FLINK-36307, ministral 3b, wrong synonyms: lost py; foreign words flinky → B: —; RM3: —; E2: —; E3: —
- FLINK-36361, qwen3.6, general words: lost expr, rel; foreign words string → B: —; RM3: rel; E2: —; E3: —
- FLINK-36325, qwen3.6, general words: lost rescale, st; foreign words — → B: —; RM3: —; E2: —; E3: —
- FLINK-36571, granite 3b, simple words: lost replicate; foreign words — → B: —; RM3: —; E2: —; E3: —
- FLINK-36198, qwen3.6, general words: lost hybrid, shuffle, tier; foreign words — → B: —; RM3: —; E2: shuffle; E3: shuffle, tier

