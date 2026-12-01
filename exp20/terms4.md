# exp20 — do the translators' agreed words restore more terms?

python terms4.py sonar flink   -> exp20/terms4.md

Three translators of a degraded query, each a ranked list of words (as stems):
  B    boyan: D-masks words at K + its 3 names (as terms2 / terms3)
  RM3  pseudo-relevance feedback from BM25 over the past tasks
  E3   granite-embedding: the query vs each code word's context (the word, titles of up to 5 past
       tasks that use it, up to 10 identifiers holding it) — terms3's E3
One budget for all, in stems: S = the stems of boyan's list for that query (an identifier
`max_alias_length` is three stems). RM3 and E3 give their first S stems — so here RM3's numbers are
a little higher than in terms2 / terms3, where it got as many WORDS as boyan.

Votes: a stem's votes = in how many of the three lists (each S long) it stands.
  1. precision by votes: of the stems with v votes, the share that are lost terms of the task
  2. the fusion, as with files: stems with 3 votes first, then 2 (within a level by the mean rank in
     the lists that hold it), then the singles in turns (B's best, RM3's best, E3's best, B's second,
     …) until S stems
     V3 = B + RM3 + E3;  V(B,RM3), V(B,E3), V(RM3,E3) = the same with two lists
  ORACLE = per task the best of B, RM3, E3 (the ceiling of choosing one; no method can know it)
R_i = V_i / T_i as in terms2; paired Wilcoxon against RM3 and against B.


## sonar

### sonar, K = 10: mean R_i (p against RM3 / against B)

| degraded query | tasks | S stems (mean) | B | RM3 | E3 | ORACLE | V3 | V(B,RM3) | V(B,E3) | V(RM3,E3) |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 116 | 12.6 | 0.152 (0.07) | 0.085 | 0.046 (0.069 / 0.0027) | 0.240 | 0.134 (0.068 / 0.58) | 0.127 (0.11 / 0.41) | 0.117 (0.25 / 0.14) | 0.069 (0.42 / 0.022) |
| title only | 94 | 12.6 | 0.178 (0.011) | 0.071 | 0.061 (0.72 / 0.0023) | 0.257 | 0.154 (0.026 / 0.41) | 0.145 (0.045 / 0.055) | 0.179 (0.011 / 0.97) | 0.083 (0.46 / 0.012) |
| qwen3.6, general words | 94 | 12.5 | 0.168 (0.034) | 0.093 | 0.067 (0.52 / 0.018) | 0.240 | 0.177 (0.0051 / 0.65) | 0.175 (0.0015 / 0.67) | 0.177 (0.027 / 0.63) | 0.129 (0.064 / 0.5) |
| granite 3b, simple words | 59 | 12.6 | 0.157 (0.34) | 0.093 | 0.175 (0.058 / 0.69) | 0.281 | 0.192 (0.01 / 0.42) | 0.123 (0.59 / 0.33) | 0.188 (0.069 / 0.51) | 0.167 (0.039 / 0.81) |
| ministral 3b, wrong synonyms | 114 | 12.6 | 0.053 (0.7) | 0.065 | 0.108 (0.15 / 0.037) | 0.180 | 0.120 (0.006 / 0.0074) | 0.081 (0.041 / 0.12) | 0.095 (0.21 / 0.044) | 0.128 (0.0023 / 0.0068) |
| llama 8b, wrong synonyms | 104 | 12.4 | 0.104 (0.89) | 0.108 | 0.096 (0.75 / 0.86) | 0.245 | 0.117 (0.8 / 0.59) | 0.090 (0.48 / 0.57) | 0.112 (0.92 / 0.77) | 0.107 (1 / 0.87) |

#### sonar, K = 10: precision by votes — of the stems proposed by v of B / RM3 / E3, the share that are lost terms (hits / proposed)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms (rule) | 0.011 (44 / 3998) | 0.054 (10 / 185) | 0.000 (0 / 4) |
| title only | 0.012 (38 / 3191) | 0.040 (7 / 173) | 0.000 (0 / 8) |
| qwen3.6, general words | 0.008 (25 / 3198) | 0.061 (9 / 147) | 0.143 (1 / 7) |
| granite 3b, simple words | 0.008 (15 / 1962) | 0.063 (8 / 126) | 0.200 (1 / 5) |
| ministral 3b, wrong synonyms | 0.009 (35 / 4042) | 0.046 (6 / 130) | 1.000 (1 / 1) |
| llama 8b, wrong synonyms | 0.009 (32 / 3628) | 0.043 (5 / 115) | 1.000 (1 / 1) |
| all six | 0.009 (189 / 20019) | 0.051 (45 / 876) | 0.154 (4 / 26) |

### sonar, K = 20: mean R_i (p against RM3 / against B)

| degraded query | tasks | S stems (mean) | B | RM3 | E3 | ORACLE | V3 | V(B,RM3) | V(B,E3) | V(RM3,E3) |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 116 | 22.2 | 0.194 (0.056) | 0.113 | 0.113 (0.99 / 0.022) | 0.324 | 0.190 (0.031 / 0.93) | 0.203 (0.012 / 0.61) | 0.191 (0.051 / 0.57) | 0.103 (0.59 / 0.02) |
| title only | 94 | 22.4 | 0.217 (0.008) | 0.101 | 0.093 (0.77 / 0.0061) | 0.314 | 0.223 (0.00068 / 0.79) | 0.216 (0.0022 / 0.89) | 0.217 (0.008 / 0.89) | 0.117 (0.37 / 0.023) |
| qwen3.6, general words | 94 | 22.1 | 0.208 (0.039) | 0.123 | 0.097 (0.55 / 0.02) | 0.308 | 0.221 (0.0075 / 0.65) | 0.187 (0.033 / 0.37) | 0.196 (0.063 / 0.75) | 0.155 (0.25 / 0.22) |
| granite 3b, simple words | 59 | 22.1 | 0.191 (0.56) | 0.136 | 0.192 (0.34 / 0.93) | 0.349 | 0.222 (0.093 / 0.5) | 0.199 (0.25 / 0.74) | 0.239 (0.088 / 0.32) | 0.192 (0.25 / 0.93) |
| ministral 3b, wrong synonyms | 114 | 22.5 | 0.083 (0.9) | 0.090 | 0.141 (0.099 / 0.053) | 0.222 | 0.152 (0.0041 / 0.0072) | 0.097 (0.36 / 0.5) | 0.132 (0.12 / 0.028) | 0.159 (0.0073 / 0.013) |
| llama 8b, wrong synonyms | 104 | 22.1 | 0.145 (0.78) | 0.154 | 0.127 (0.44 / 0.61) | 0.318 | 0.184 (0.41 / 0.23) | 0.167 (0.63 / 0.4) | 0.164 (0.9 / 0.56) | 0.197 (0.22 / 0.24) |

#### sonar, K = 20: precision by votes — of the stems proposed by v of B / RM3 / E3, the share that are lost terms (hits / proposed)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms (rule) | 0.007 (48 / 6844) | 0.042 (17 / 409) | 0.087 (2 / 23) |
| title only | 0.008 (45 / 5470) | 0.021 (8 / 382) | 0.083 (2 / 24) |
| qwen3.6, general words | 0.006 (33 / 5509) | 0.035 (12 / 340) | 0.067 (1 / 15) |
| granite 3b, simple words | 0.006 (20 / 3347) | 0.036 (9 / 248) | 0.045 (1 / 22) |
| ministral 3b, wrong synonyms | 0.006 (42 / 6989) | 0.031 (10 / 326) | 0.154 (2 / 13) |
| llama 8b, wrong synonyms | 0.006 (40 / 6195) | 0.030 (10 / 333) | 0.091 (1 / 11) |
| all six | 0.007 (228 / 34354) | 0.032 (66 / 2038) | 0.083 (9 / 108) |

### sonar, K = 50: mean R_i (p against RM3 / against B)

| degraded query | tasks | S stems (mean) | B | RM3 | E3 | ORACLE | V3 | V(B,RM3) | V(B,E3) | V(RM3,E3) |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 116 | 51.0 | 0.257 (0.025) | 0.161 | 0.156 (0.85 / 0.015) | 0.397 | 0.317 (2.3e-05 / 0.053) | 0.275 (0.00052 / 0.47) | 0.260 (0.025 / 0.96) | 0.213 (0.087 / 0.29) |
| title only | 94 | 51.5 | 0.249 (0.58) | 0.217 | 0.202 (0.73 / 0.35) | 0.409 | 0.345 (0.00084 / 0.0052) | 0.285 (0.081 / 0.13) | 0.304 (0.065 / 0.046) | 0.204 (0.72 / 0.51) |
| qwen3.6, general words | 94 | 51.1 | 0.249 (0.41) | 0.277 | 0.183 (0.074 / 0.23) | 0.423 | 0.288 (0.77 / 0.2) | 0.258 (0.51 / 0.73) | 0.256 (0.53 / 0.82) | 0.231 (0.23 / 0.76) |
| granite 3b, simple words | 59 | 51.1 | 0.210 (0.096) | 0.305 | 0.257 (0.4 / 0.35) | 0.434 | 0.377 (0.076 / 0.0048) | 0.295 (0.81 / 0.061) | 0.321 (0.81 / 0.013) | 0.291 (0.79 / 0.16) |
| ministral 3b, wrong synonyms | 114 | 51.7 | 0.127 (0.31) | 0.159 | 0.233 (0.044 / 0.012) | 0.344 | 0.228 (0.011 / 0.0025) | 0.146 (0.69 / 0.34) | 0.209 (0.11 / 0.0032) | 0.220 (0.022 / 0.016) |
| llama 8b, wrong synonyms | 104 | 51.1 | 0.217 (0.29) | 0.255 | 0.226 (0.46 / 0.79) | 0.453 | 0.335 (0.057 / 0.00078) | 0.260 (0.83 / 0.068) | 0.294 (0.52 / 0.0099) | 0.271 (0.71 / 0.18) |

#### sonar, K = 50: precision by votes — of the stems proposed by v of B / RM3 / E3, the share that are lost terms (hits / proposed)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms (rule) | 0.004 (53 / 14871) | 0.024 (30 / 1263) | 0.040 (4 / 100) |
| title only | 0.003 (39 / 12049) | 0.024 (26 / 1102) | 0.056 (5 / 90) |
| qwen3.6, general words | 0.002 (29 / 12092) | 0.025 (26 / 1061) | 0.092 (6 / 65) |
| granite 3b, simple words | 0.002 (16 / 7344) | 0.021 (15 / 729) | 0.075 (6 / 80) |
| ministral 3b, wrong synonyms | 0.003 (48 / 15155) | 0.018 (21 / 1163) | 0.113 (8 / 71) |
| llama 8b, wrong synonyms | 0.004 (50 / 13631) | 0.020 (21 / 1067) | 0.119 (7 / 59) |
| all six | 0.003 (235 / 75142) | 0.022 (139 / 6385) | 0.077 (36 / 465) |

## flink

### flink, K = 10: mean R_i (p against RM3 / against B)

| degraded query | tasks | S stems (mean) | B | RM3 | E3 | ORACLE | V3 | V(B,RM3) | V(B,E3) | V(RM3,E3) |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 112 | 12.4 | 0.080 (0.4) | 0.105 | 0.033 (0.0094 / 0.031) | 0.168 | 0.100 (0.9 / 0.29) | 0.117 (0.45 / 0.093) | 0.062 (0.11 / 0.25) | 0.098 (0.63 / 0.58) |
| title only | 69 | 12.9 | 0.129 (0.25) | 0.092 | 0.056 (0.34 / 0.11) | 0.195 | 0.118 (0.2 / 0.68) | 0.143 (0.011 / 0.59) | 0.129 (0.26 / 0.81) | 0.124 (0.1 / 0.89) |
| qwen3.6, general words | 105 | 12.7 | 0.083 (0.15) | 0.135 | 0.096 (0.23 / 0.79) | 0.230 | 0.118 (0.49 / 0.14) | 0.127 (0.75 / 0.071) | 0.115 (0.53 / 0.0097) | 0.140 (0.98 / 0.079) |
| granite 3b, simple words | 48 | 13.0 | 0.167 (0.26) | 0.108 | 0.090 (0.86 / 0.18) | 0.251 | 0.212 (0.019 / 0.26) | 0.181 (0.13 / 0.59) | 0.208 (0.061 / 0.16) | 0.149 (0.11 / 0.76) |
| ministral 3b, wrong synonyms | 113 | 12.8 | 0.024 (0.023) | 0.064 | 0.066 (0.82 / 0.09) | 0.128 | 0.049 (0.3 / 0.033) | 0.047 (0.17 / 0.049) | 0.049 (0.24 / 0.065) | 0.067 (0.83 / 0.013) |
| llama 8b, wrong synonyms | 111 | 12.7 | 0.093 (0.76) | 0.090 | 0.062 (0.33 / 0.26) | 0.199 | 0.131 (0.049 / 0.17) | 0.125 (0.098 / 0.18) | 0.092 (0.88 / 0.57) | 0.100 (0.49 / 0.87) |

#### flink, K = 10: precision by votes — of the stems proposed by v of B / RM3 / E3, the share that are lost terms (hits / proposed)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms (rule) | 0.008 (32 / 3913) | 0.089 (10 / 112) | 0.167 (1 / 6) |
| title only | 0.009 (22 / 2431) | 0.052 (6 / 115) | 0.250 (1 / 4) |
| qwen3.6, general words | 0.010 (36 / 3752) | 0.076 (9 / 119) | 0.200 (1 / 5) |
| granite 3b, simple words | 0.006 (10 / 1695) | 0.069 (6 / 87) | 0.500 (1 / 2) |
| ministral 3b, wrong synonyms | 0.006 (23 / 4177) | 0.073 (6 / 82) | — |
| llama 8b, wrong synonyms | 0.008 (31 / 4017) | 0.065 (7 / 108) | 0.000 (0 / 3) |
| all six | 0.008 (154 / 19985) | 0.071 (44 / 623) | 0.200 (4 / 20) |

### flink, K = 20: mean R_i (p against RM3 / against B)

| degraded query | tasks | S stems (mean) | B | RM3 | E3 | ORACLE | V3 | V(B,RM3) | V(B,E3) | V(RM3,E3) |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 112 | 21.9 | 0.115 (0.29) | 0.152 | 0.045 (0.00063 / 0.0045) | 0.233 | 0.155 (0.93 / 0.09) | 0.157 (0.8 / 0.074) | 0.098 (0.087 / 0.34) | 0.136 (0.48 / 0.53) |
| title only | 69 | 22.8 | 0.169 (0.38) | 0.137 | 0.087 (0.22 / 0.11) | 0.254 | 0.186 (0.058 / 0.65) | 0.184 (0.11 / 0.48) | 0.163 (0.5 / 1) | 0.145 (0.72 / 0.54) |
| qwen3.6, general words | 105 | 22.3 | 0.115 (0.2) | 0.170 | 0.122 (0.18 / 0.96) | 0.302 | 0.188 (0.58 / 0.0099) | 0.177 (0.81 / 0.019) | 0.155 (0.8 / 0.032) | 0.180 (0.65 / 0.056) |
| granite 3b, simple words | 48 | 22.9 | 0.191 (0.28) | 0.140 | 0.111 (0.59 / 0.22) | 0.282 | 0.240 (0.044 / 0.1) | 0.198 (0.22 / 0.32) | 0.215 (0.16 / 0.49) | 0.167 (0.36 / 0.67) |
| ministral 3b, wrong synonyms | 113 | 22.5 | 0.024 (0.00081) | 0.108 | 0.076 (0.15 / 0.037) | 0.168 | 0.094 (0.42 / 0.00079) | 0.078 (0.11 / 0.00059) | 0.087 (0.26 / 0.0014) | 0.115 (0.96 / 0.00042) |
| llama 8b, wrong synonyms | 111 | 22.6 | 0.135 (0.52) | 0.117 | 0.077 (0.23 / 0.12) | 0.264 | 0.160 (0.087 / 0.46) | 0.152 (0.15 / 0.53) | 0.145 (0.38 / 0.79) | 0.139 (0.31 / 0.95) |

#### flink, K = 20: precision by votes — of the stems proposed by v of B / RM3 / E3, the share that are lost terms (hits / proposed)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms (rule) | 0.007 (45 / 6742) | 0.044 (13 / 295) | 0.231 (3 / 13) |
| title only | 0.005 (22 / 4169) | 0.039 (10 / 254) | 0.286 (4 / 14) |
| qwen3.6, general words | 0.007 (47 / 6482) | 0.052 (13 / 251) | 0.125 (2 / 16) |
| granite 3b, simple words | 0.004 (11 / 2909) | 0.038 (7 / 182) | 0.222 (2 / 9) |
| ministral 3b, wrong synonyms | 0.004 (32 / 7158) | 0.037 (8 / 219) | 0.000 (0 / 5) |
| llama 8b, wrong synonyms | 0.006 (41 / 6961) | 0.036 (10 / 274) | 0.000 (0 / 7) |
| all six | 0.006 (198 / 34421) | 0.041 (61 / 1475) | 0.172 (11 / 64) |

### flink, K = 50: mean R_i (p against RM3 / against B)

| degraded query | tasks | S stems (mean) | B | RM3 | E3 | ORACLE | V3 | V(B,RM3) | V(B,E3) | V(RM3,E3) |
|---|---|---|---|---|---|---|---|---|---|---|
| O − terms (rule) | 112 | 50.0 | 0.162 (0.13) | 0.213 | 0.079 (0.00028 / 0.0096) | 0.306 | 0.226 (0.62 / 0.012) | 0.239 (0.26 / 0.0015) | 0.157 (0.094 / 0.76) | 0.197 (0.35 / 0.31) |
| title only | 69 | 52.4 | 0.210 (0.9) | 0.214 | 0.118 (0.029 / 0.055) | 0.319 | 0.249 (0.28 / 0.2) | 0.237 (0.41 / 0.31) | 0.213 (1 / 0.96) | 0.207 (0.93 / 0.9) |
| qwen3.6, general words | 105 | 50.7 | 0.178 (0.096) | 0.263 | 0.189 (0.13 / 0.75) | 0.417 | 0.316 (0.098 / 0.0013) | 0.255 (0.8 / 0.046) | 0.240 (0.68 / 0.041) | 0.306 (0.14 / 0.013) |
| granite 3b, simple words | 48 | 51.7 | 0.236 (1) | 0.231 | 0.212 (1 / 0.75) | 0.401 | 0.296 (0.23 / 0.19) | 0.265 (0.5 / 0.4) | 0.278 (0.44 / 0.4) | 0.275 (0.38 / 0.45) |
| ministral 3b, wrong synonyms | 113 | 51.3 | 0.049 (0.00011) | 0.158 | 0.094 (0.04 / 0.068) | 0.225 | 0.137 (0.32 / 0.00019) | 0.129 (0.067 / 0.00043) | 0.103 (0.048 / 0.011) | 0.168 (0.6 / 0.00015) |
| llama 8b, wrong synonyms | 111 | 52.7 | 0.172 (0.63) | 0.196 | 0.139 (0.095 / 0.42) | 0.346 | 0.272 (0.0056 / 0.0039) | 0.234 (0.17 / 0.031) | 0.236 (0.23 / 0.026) | 0.206 (0.57 / 0.47) |

#### flink, K = 50: precision by votes — of the stems proposed by v of B / RM3 / E3, the share that are lost terms (hits / proposed)

| degraded query | 1 vote | 2 votes | 3 votes |
|---|---|---|---|
| O − terms (rule) | 0.003 (49 / 14784) | 0.023 (22 / 942) | 0.143 (6 / 42) |
| title only | 0.003 (24 / 9293) | 0.019 (14 / 725) | 0.188 (6 / 32) |
| qwen3.6, general words | 0.004 (55 / 14113) | 0.029 (25 / 859) | 0.119 (5 / 42) |
| granite 3b, simple words | 0.003 (21 / 6286) | 0.019 (10 / 529) | 0.118 (4 / 34) |
| ministral 3b, wrong synonyms | 0.003 (49 / 15606) | 0.011 (9 / 852) | 0.037 (1 / 27) |
| llama 8b, wrong synonyms | 0.003 (47 / 15660) | 0.026 (23 / 873) | 0.023 (1 / 43) |
| all six | 0.003 (245 / 75742) | 0.022 (103 / 4780) | 0.105 (23 / 220) |

