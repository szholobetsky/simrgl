# exp20 — sonar: routed fusion (boyan's words to the code search only)

python routed.py sonar|flink [--w 0.3,0.5]  -> exp20/<p>/results_routed.md

Parts: history BM25 (base), FP-bge-large (base), CODE (base, or + an added list at W).
  R0  = RRF(history, FP, CODE base)                     the three, no translator
  RB  = RRF(history, FP, CODE + boyan's words)          words routed to the code only
  RL  = RRF(history, FP, CODE base, boyan's files)      boyan as one more list (magura's fifth)
  RBL = RRF(history, FP, CODE + boyan's words, boyan's files)   both (exp17.8's "both", routed)
  RR3 / RRN = RB with RM3's / random words instead of boyan's (controls)


## file level, AP

| base | R0 | RL | RB W=0.2 | RBL W=0.2 | RR3 W=0.2 | RRN W=0.2 | RB W=0.3 | RBL W=0.3 | RR3 W=0.3 | RRN W=0.3 | RB W=0.5 | RBL W=0.5 | RR3 W=0.5 | RRN W=0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O | 0.303 | 0.306 | 0.291 | 0.295 | 0.303 | 0.297 | 0.298 | 0.294 | 0.300 | 0.299 | 0.306 | 0.297 | 0.312 | 0.301 |
| OT | 0.253 | 0.254 | 0.253 | 0.248 | 0.259 | 0.242 | 0.251 | 0.248 | 0.269 | 0.245 | 0.241 | 0.250 | 0.279 | 0.262 |
| TI | 0.287 | 0.291 | 0.284 | 0.287 | 0.296 | 0.288 | 0.284 | 0.287 | 0.293 | 0.288 | 0.295 | 0.282 | 0.302 | 0.299 |
| G_granite3b | 0.288 | 0.289 | 0.294 | 0.291 | 0.287 | 0.291 | 0.296 | 0.289 | 0.292 | 0.294 | 0.302 | 0.288 | 0.298 | 0.300 |
| G_qwen36 | 0.256 | 0.250 | 0.251 | 0.245 | 0.261 | 0.248 | 0.250 | 0.249 | 0.261 | 0.248 | 0.249 | 0.242 | 0.270 | 0.249 |
| G_syn_llama8b | 0.215 | 0.178 | 0.223 | 0.180 | 0.213 | 0.215 | 0.227 | 0.186 | 0.217 | 0.215 | 0.227 | 0.184 | 0.220 | 0.219 |
| G_syn_ministral3b | 0.196 | 0.172 | 0.195 | 0.158 | 0.192 | 0.192 | 0.194 | 0.154 | 0.193 | 0.192 | 0.189 | 0.155 | 0.193 | 0.190 |

### file: paired (b − a; Wilcoxon p; better / worse)

| base | comparison | result |
|---|---|---|
| O | RL − R0 | +0.002 p 0.026 (49/96) |
| O | RB W=0.2 − R0 | -0.012 p 0.07 (47/75) |
| O | RBL W=0.2 − R0 | -0.008 p 0.012 (52/100) |
| O | RBL W=0.2 − RL | -0.011 p 0.62 (59/67) |
| O | RB W=0.3 − R0 | -0.005 p 0.46 (57/74) |
| O | RBL W=0.3 − R0 | -0.009 p 0.023 (57/97) |
| O | RBL W=0.3 − RL | -0.011 p 0.79 (58/69) |
| O | RB W=0.5 − R0 | +0.003 p 0.78 (67/71) |
| O | RBL W=0.5 − R0 | -0.007 p 0.029 (62/95) |
| O | RBL W=0.5 − RL | -0.009 p 1 (65/75) |
| O | RB W=0.2 − RR3 W=0.2 | -0.012 p 0.98 (68/60) |
| O | RB W=0.2 − RRN W=0.2 | -0.006 p 0.84 (62/61) |
| O | RB W=0.3 − RR3 W=0.3 | -0.002 p 0.33 (77/59) |
| O | RB W=0.3 − RRN W=0.3 | -0.001 p 0.72 (69/62) |
| O | RB W=0.5 − RR3 W=0.5 | -0.007 p 0.5 (78/63) |
| O | RB W=0.5 − RRN W=0.5 | +0.004 p 0.44 (73/67) |
| OT | RL − R0 | +0.001 p 1.8e-05 (30/108) |
| OT | RB W=0.2 − R0 | +0.000 p 0.58 (60/54) |
| OT | RBL W=0.2 − R0 | -0.006 p 0.0069 (48/90) |
| OT | RBL W=0.2 − RL | -0.006 p 0.11 (66/49) |
| OT | RB W=0.3 − R0 | -0.002 p 0.58 (59/58) |
| OT | RBL W=0.3 − R0 | -0.005 p 0.031 (56/84) |
| OT | RBL W=0.3 − RL | -0.006 p 0.11 (65/55) |
| OT | RB W=0.5 − R0 | -0.012 p 0.74 (61/67) |
| OT | RBL W=0.5 − R0 | -0.003 p 0.11 (58/83) |
| OT | RBL W=0.5 − RL | -0.004 p 0.15 (68/56) |
| OT | RB W=0.2 − RR3 W=0.2 | -0.006 p 0.59 (69/51) |
| OT | RB W=0.2 − RRN W=0.2 | +0.011 p 0.2 (64/53) |
| OT | RB W=0.3 − RR3 W=0.3 | -0.018 p 0.51 (70/56) |
| OT | RB W=0.3 − RRN W=0.3 | +0.006 p 0.17 (65/60) |
| OT | RB W=0.5 − RR3 W=0.5 | -0.038 p 0.42 (71/65) |
| OT | RB W=0.5 − RRN W=0.5 | -0.020 p 0.56 (72/63) |
| TI | RL − R0 | +0.004 p 0.052 (43/95) |
| TI | RB W=0.2 − R0 | -0.003 p 0.89 (62/69) |
| TI | RBL W=0.2 − R0 | -0.000 p 0.045 (50/94) |
| TI | RBL W=0.2 − RL | -0.004 p 0.57 (59/69) |
| TI | RB W=0.3 − R0 | -0.003 p 0.86 (67/70) |
| TI | RBL W=0.3 − R0 | -0.000 p 0.06 (53/96) |
| TI | RBL W=0.3 − RL | -0.004 p 0.63 (64/68) |
| TI | RB W=0.5 − R0 | +0.008 p 0.52 (75/68) |
| TI | RBL W=0.5 − R0 | -0.005 p 0.076 (58/92) |
| TI | RBL W=0.5 − RL | -0.009 p 0.64 (69/68) |
| TI | RB W=0.2 − RR3 W=0.2 | -0.012 p 0.28 (59/69) |
| TI | RB W=0.2 − RRN W=0.2 | -0.003 p 0.25 (59/73) |
| TI | RB W=0.3 − RR3 W=0.3 | -0.009 p 0.42 (64/72) |
| TI | RB W=0.3 − RRN W=0.3 | -0.005 p 0.23 (64/71) |
| TI | RB W=0.5 − RR3 W=0.5 | -0.007 p 0.97 (70/68) |
| TI | RB W=0.5 − RRN W=0.5 | -0.005 p 0.37 (68/71) |
| G_granite3b | RL − R0 | +0.001 p 0.023 (47/100) |
| G_granite3b | RB W=0.2 − R0 | +0.006 p 0.32 (66/55) |
| G_granite3b | RBL W=0.2 − R0 | +0.003 p 0.073 (54/96) |
| G_granite3b | RBL W=0.2 − RL | +0.002 p 0.35 (67/51) |
| G_granite3b | RB W=0.3 − R0 | +0.008 p 0.31 (74/59) |
| G_granite3b | RBL W=0.3 − R0 | +0.001 p 0.043 (55/98) |
| G_granite3b | RBL W=0.3 − RL | -0.001 p 0.78 (62/65) |
| G_granite3b | RB W=0.5 − R0 | +0.014 p 0.78 (63/70) |
| G_granite3b | RBL W=0.5 − R0 | +0.000 p 0.075 (58/96) |
| G_granite3b | RBL W=0.5 − RL | -0.001 p 0.62 (59/74) |
| G_granite3b | RB W=0.2 − RR3 W=0.2 | +0.007 p 0.067 (69/56) |
| G_granite3b | RB W=0.2 − RRN W=0.2 | +0.003 p 0.29 (63/54) |
| G_granite3b | RB W=0.3 − RR3 W=0.3 | +0.003 p 0.2 (72/61) |
| G_granite3b | RB W=0.3 − RRN W=0.3 | +0.001 p 0.95 (60/68) |
| G_granite3b | RB W=0.5 − RR3 W=0.5 | +0.004 p 0.42 (70/68) |
| G_granite3b | RB W=0.5 − RRN W=0.5 | +0.002 p 0.53 (62/77) |
| G_qwen36 | RL − R0 | -0.006 p 0.00055 (42/107) |
| G_qwen36 | RB W=0.2 − R0 | -0.005 p 0.38 (56/62) |
| G_qwen36 | RBL W=0.2 − R0 | -0.011 p 0.00071 (46/105) |
| G_qwen36 | RBL W=0.2 − RL | -0.005 p 0.053 (50/69) |
| G_qwen36 | RB W=0.3 − R0 | -0.006 p 0.57 (61/67) |
| G_qwen36 | RBL W=0.3 − R0 | -0.007 p 0.0047 (49/103) |
| G_qwen36 | RBL W=0.3 − RL | -0.001 p 0.096 (56/74) |
| G_qwen36 | RB W=0.5 − R0 | -0.007 p 0.38 (64/72) |
| G_qwen36 | RBL W=0.5 − R0 | -0.014 p 0.0018 (50/105) |
| G_qwen36 | RBL W=0.5 − RL | -0.008 p 0.0075 (48/85) |
| G_qwen36 | RB W=0.2 − RR3 W=0.2 | -0.010 p 0.35 (59/59) |
| G_qwen36 | RB W=0.2 − RRN W=0.2 | +0.004 p 0.21 (53/70) |
| G_qwen36 | RB W=0.3 − RR3 W=0.3 | -0.011 p 0.077 (56/77) |
| G_qwen36 | RB W=0.3 − RRN W=0.3 | +0.001 p 0.41 (57/73) |
| G_qwen36 | RB W=0.5 − RR3 W=0.5 | -0.021 p 0.044 (64/78) |
| G_qwen36 | RB W=0.5 − RRN W=0.5 | -0.000 p 0.35 (64/74) |
| G_syn_llama8b | RL − R0 | -0.038 p 1.5e-07 (30/115) |
| G_syn_llama8b | RB W=0.2 − R0 | +0.007 p 0.97 (52/58) |
| G_syn_llama8b | RBL W=0.2 − R0 | -0.035 p 3.1e-06 (36/112) |
| G_syn_llama8b | RBL W=0.2 − RL | +0.003 p 0.21 (50/66) |
| G_syn_llama8b | RB W=0.3 − R0 | +0.012 p 0.65 (57/58) |
| G_syn_llama8b | RBL W=0.3 − R0 | -0.029 p 5.8e-06 (36/111) |
| G_syn_llama8b | RBL W=0.3 − RL | +0.009 p 0.15 (51/70) |
| G_syn_llama8b | RB W=0.5 − R0 | +0.012 p 0.74 (60/65) |
| G_syn_llama8b | RBL W=0.5 − R0 | -0.031 p 1.1e-06 (37/109) |
| G_syn_llama8b | RBL W=0.5 − RL | +0.007 p 0.19 (54/74) |
| G_syn_llama8b | RB W=0.2 − RR3 W=0.2 | +0.009 p 0.13 (55/62) |
| G_syn_llama8b | RB W=0.2 − RRN W=0.2 | +0.007 p 0.51 (52/53) |
| G_syn_llama8b | RB W=0.3 − RR3 W=0.3 | +0.010 p 0.89 (59/61) |
| G_syn_llama8b | RB W=0.3 − RRN W=0.3 | +0.012 p 0.91 (54/59) |
| G_syn_llama8b | RB W=0.5 − RR3 W=0.5 | +0.007 p 0.31 (62/70) |
| G_syn_llama8b | RB W=0.5 − RRN W=0.5 | +0.008 p 0.76 (58/70) |
| G_syn_ministral3b | RL − R0 | -0.024 p 3.1e-08 (21/104) |
| G_syn_ministral3b | RB W=0.2 − R0 | -0.001 p 0.47 (51/49) |
| G_syn_ministral3b | RBL W=0.2 − R0 | -0.037 p 2.2e-08 (25/108) |
| G_syn_ministral3b | RBL W=0.2 − RL | -0.014 p 0.017 (39/64) |
| G_syn_ministral3b | RB W=0.3 − R0 | -0.002 p 0.58 (50/53) |
| G_syn_ministral3b | RBL W=0.3 − R0 | -0.041 p 7.3e-08 (26/107) |
| G_syn_ministral3b | RBL W=0.3 − RL | -0.018 p 0.02 (40/66) |
| G_syn_ministral3b | RB W=0.5 − R0 | -0.007 p 0.54 (55/54) |
| G_syn_ministral3b | RBL W=0.5 − R0 | -0.041 p 2.2e-06 (35/101) |
| G_syn_ministral3b | RBL W=0.5 − RL | -0.017 p 0.062 (47/67) |
| G_syn_ministral3b | RB W=0.2 − RR3 W=0.2 | +0.003 p 0.51 (57/48) |
| G_syn_ministral3b | RB W=0.2 − RRN W=0.2 | +0.003 p 0.35 (49/47) |
| G_syn_ministral3b | RB W=0.3 − RR3 W=0.3 | +0.001 p 0.78 (62/55) |
| G_syn_ministral3b | RB W=0.3 − RRN W=0.3 | +0.002 p 0.23 (57/47) |
| G_syn_ministral3b | RB W=0.5 − RR3 W=0.5 | -0.004 p 0.36 (65/62) |
| G_syn_ministral3b | RB W=0.5 − RRN W=0.5 | -0.002 p 0.92 (51/58) |

## module level, AP

| base | R0 | RL | RB W=0.2 | RBL W=0.2 | RR3 W=0.2 | RRN W=0.2 | RB W=0.3 | RBL W=0.3 | RR3 W=0.3 | RRN W=0.3 | RB W=0.5 | RBL W=0.5 | RR3 W=0.5 | RRN W=0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O | 0.843 | 0.864 | 0.830 | 0.856 | 0.842 | 0.835 | 0.835 | 0.853 | 0.837 | 0.838 | 0.842 | 0.856 | 0.843 | 0.837 |
| OT | 0.803 | 0.826 | 0.805 | 0.806 | 0.792 | 0.773 | 0.804 | 0.811 | 0.800 | 0.779 | 0.795 | 0.816 | 0.803 | 0.792 |
| TI | 0.854 | 0.866 | 0.847 | 0.864 | 0.848 | 0.850 | 0.846 | 0.863 | 0.838 | 0.842 | 0.846 | 0.863 | 0.831 | 0.841 |
| G_granite3b | 0.833 | 0.851 | 0.833 | 0.854 | 0.827 | 0.828 | 0.840 | 0.852 | 0.826 | 0.823 | 0.838 | 0.849 | 0.831 | 0.827 |
| G_qwen36 | 0.809 | 0.828 | 0.806 | 0.826 | 0.811 | 0.797 | 0.805 | 0.828 | 0.810 | 0.793 | 0.804 | 0.827 | 0.818 | 0.794 |
| G_syn_llama8b | 0.751 | 0.714 | 0.759 | 0.717 | 0.753 | 0.743 | 0.762 | 0.730 | 0.755 | 0.741 | 0.757 | 0.730 | 0.756 | 0.747 |
| G_syn_ministral3b | 0.690 | 0.712 | 0.682 | 0.701 | 0.671 | 0.674 | 0.683 | 0.700 | 0.672 | 0.674 | 0.676 | 0.698 | 0.674 | 0.677 |

### module: paired (b − a; Wilcoxon p; better / worse)

| base | comparison | result |
|---|---|---|
| O | RL − R0 | +0.021 p 0.13 (19/17) |
| O | RB W=0.2 − R0 | -0.013 p 0.029 (4/13) |
| O | RBL W=0.2 − R0 | +0.013 p 0.47 (22/24) |
| O | RBL W=0.2 − RL | -0.009 p 0.27 (6/10) |
| O | RB W=0.3 − R0 | -0.008 p 0.25 (9/16) |
| O | RBL W=0.3 − R0 | +0.010 p 0.57 (23/26) |
| O | RBL W=0.3 − RL | -0.011 p 0.14 (6/14) |
| O | RB W=0.5 − R0 | -0.001 p 0.86 (14/18) |
| O | RBL W=0.5 − R0 | +0.013 p 0.44 (24/25) |
| O | RBL W=0.5 − RL | -0.008 p 0.3 (9/15) |
| O | RB W=0.2 − RR3 W=0.2 | -0.013 p 0.075 (9/16) |
| O | RB W=0.2 − RRN W=0.2 | -0.005 p 0.5 (8/12) |
| O | RB W=0.3 − RR3 W=0.3 | -0.002 p 0.75 (14/15) |
| O | RB W=0.3 − RRN W=0.3 | -0.003 p 0.56 (10/14) |
| O | RB W=0.5 − RR3 W=0.5 | -0.001 p 0.81 (16/18) |
| O | RB W=0.5 − RRN W=0.5 | +0.005 p 0.89 (12/16) |
| OT | RL − R0 | +0.024 p 0.17 (28/22) |
| OT | RB W=0.2 − R0 | +0.003 p 0.77 (14/12) |
| OT | RBL W=0.2 − R0 | +0.003 p 0.88 (24/25) |
| OT | RBL W=0.2 − RL | -0.020 p 0.017 (7/16) |
| OT | RB W=0.3 − R0 | +0.001 p 0.79 (18/15) |
| OT | RBL W=0.3 − R0 | +0.008 p 0.65 (27/25) |
| OT | RBL W=0.3 − RL | -0.015 p 0.11 (9/17) |
| OT | RB W=0.5 − R0 | -0.007 p 0.56 (20/25) |
| OT | RBL W=0.5 − R0 | +0.014 p 0.43 (30/28) |
| OT | RBL W=0.5 − RL | -0.010 p 0.27 (15/24) |
| OT | RB W=0.2 − RR3 W=0.2 | +0.013 p 0.18 (20/10) |
| OT | RB W=0.2 − RRN W=0.2 | +0.032 p 0.0051 (26/13) |
| OT | RB W=0.3 − RR3 W=0.3 | +0.004 p 0.58 (24/17) |
| OT | RB W=0.3 − RRN W=0.3 | +0.025 p 0.051 (29/16) |
| OT | RB W=0.5 − RR3 W=0.5 | -0.007 p 0.74 (27/25) |
| OT | RB W=0.5 − RRN W=0.5 | +0.004 p 0.85 (30/26) |
| TI | RL − R0 | +0.012 p 0.41 (16/16) |
| TI | RB W=0.2 − R0 | -0.008 p 0.23 (10/18) |
| TI | RBL W=0.2 − R0 | +0.010 p 0.62 (19/22) |
| TI | RBL W=0.2 − RL | -0.002 p 0.39 (7/12) |
| TI | RB W=0.3 − R0 | -0.008 p 0.21 (12/22) |
| TI | RBL W=0.3 − R0 | +0.008 p 0.8 (19/25) |
| TI | RBL W=0.3 − RL | -0.004 p 0.18 (8/15) |
| TI | RB W=0.5 − R0 | -0.009 p 0.32 (14/27) |
| TI | RBL W=0.5 − R0 | +0.009 p 0.73 (21/24) |
| TI | RBL W=0.5 − RL | -0.003 p 0.45 (11/18) |
| TI | RB W=0.2 − RR3 W=0.2 | -0.001 p 0.58 (14/17) |
| TI | RB W=0.2 − RRN W=0.2 | -0.003 p 0.48 (10/15) |
| TI | RB W=0.3 − RR3 W=0.3 | +0.008 p 0.64 (20/19) |
| TI | RB W=0.3 − RRN W=0.3 | +0.004 p 0.96 (16/20) |
| TI | RB W=0.5 − RR3 W=0.5 | +0.015 p 0.28 (21/23) |
| TI | RB W=0.5 − RRN W=0.5 | +0.005 p 0.85 (22/23) |
| G_granite3b | RL − R0 | +0.018 p 0.18 (23/20) |
| G_granite3b | RB W=0.2 − R0 | -0.000 p 0.67 (12/7) |
| G_granite3b | RBL W=0.2 − R0 | +0.020 p 0.17 (27/24) |
| G_granite3b | RBL W=0.2 − RL | +0.003 p 0.81 (8/8) |
| G_granite3b | RB W=0.3 − R0 | +0.007 p 0.3 (16/10) |
| G_granite3b | RBL W=0.3 − R0 | +0.019 p 0.22 (29/25) |
| G_granite3b | RBL W=0.3 − RL | +0.001 p 0.93 (10/10) |
| G_granite3b | RB W=0.5 − R0 | +0.005 p 0.5 (19/13) |
| G_granite3b | RBL W=0.5 − R0 | +0.016 p 0.27 (29/26) |
| G_granite3b | RBL W=0.5 − RL | -0.002 p 0.7 (13/13) |
| G_granite3b | RB W=0.2 − RR3 W=0.2 | +0.006 p 0.13 (16/9) |
| G_granite3b | RB W=0.2 − RRN W=0.2 | +0.005 p 0.39 (15/10) |
| G_granite3b | RB W=0.3 − RR3 W=0.3 | +0.014 p 0.054 (21/10) |
| G_granite3b | RB W=0.3 − RRN W=0.3 | +0.016 p 0.068 (21/11) |
| G_granite3b | RB W=0.5 − RR3 W=0.5 | +0.008 p 0.31 (20/12) |
| G_granite3b | RB W=0.5 − RRN W=0.5 | +0.011 p 0.18 (20/12) |
| G_qwen36 | RL − R0 | +0.019 p 0.19 (23/22) |
| G_qwen36 | RB W=0.2 − R0 | -0.003 p 0.73 (9/13) |
| G_qwen36 | RBL W=0.2 − R0 | +0.017 p 0.3 (24/25) |
| G_qwen36 | RBL W=0.2 − RL | -0.002 p 0.59 (4/7) |
| G_qwen36 | RB W=0.3 − R0 | -0.004 p 0.57 (9/15) |
| G_qwen36 | RBL W=0.3 − R0 | +0.019 p 0.25 (25/26) |
| G_qwen36 | RBL W=0.3 − RL | +0.000 p 0.71 (6/10) |
| G_qwen36 | RB W=0.5 − R0 | -0.005 p 0.44 (9/17) |
| G_qwen36 | RBL W=0.5 − R0 | +0.018 p 0.31 (26/29) |
| G_qwen36 | RBL W=0.5 − RL | -0.001 p 0.48 (6/13) |
| G_qwen36 | RB W=0.2 − RR3 W=0.2 | -0.004 p 0.52 (9/13) |
| G_qwen36 | RB W=0.2 − RRN W=0.2 | +0.009 p 0.35 (10/11) |
| G_qwen36 | RB W=0.3 − RR3 W=0.3 | -0.005 p 0.37 (9/15) |
| G_qwen36 | RB W=0.3 − RRN W=0.3 | +0.012 p 0.21 (12/10) |
| G_qwen36 | RB W=0.5 − RR3 W=0.5 | -0.013 p 0.12 (12/23) |
| G_qwen36 | RB W=0.5 − RRN W=0.5 | +0.010 p 0.41 (14/16) |
| G_syn_llama8b | RL − R0 | -0.037 p 0.017 (16/37) |
| G_syn_llama8b | RB W=0.2 − R0 | +0.007 p 0.34 (6/6) |
| G_syn_llama8b | RBL W=0.2 − R0 | -0.034 p 0.037 (20/40) |
| G_syn_llama8b | RBL W=0.2 − RL | +0.003 p 0.66 (5/7) |
| G_syn_llama8b | RB W=0.3 − R0 | +0.010 p 0.3 (11/10) |
| G_syn_llama8b | RBL W=0.3 − R0 | -0.022 p 0.18 (22/40) |
| G_syn_llama8b | RBL W=0.3 − RL | +0.016 p 0.087 (10/7) |
| G_syn_llama8b | RB W=0.5 − R0 | +0.006 p 0.79 (11/15) |
| G_syn_llama8b | RBL W=0.5 − R0 | -0.022 p 0.17 (22/43) |
| G_syn_llama8b | RBL W=0.5 − RL | +0.015 p 0.23 (12/12) |
| G_syn_llama8b | RB W=0.2 − RR3 W=0.2 | +0.006 p 0.43 (10/8) |
| G_syn_llama8b | RB W=0.2 − RRN W=0.2 | +0.015 p 0.021 (14/4) |
| G_syn_llama8b | RB W=0.3 − RR3 W=0.3 | +0.006 p 0.44 (13/12) |
| G_syn_llama8b | RB W=0.3 − RRN W=0.3 | +0.021 p 0.02 (17/6) |
| G_syn_llama8b | RB W=0.5 − RR3 W=0.5 | +0.001 p 0.72 (15/20) |
| G_syn_llama8b | RB W=0.5 − RRN W=0.5 | +0.010 p 0.55 (16/17) |
| G_syn_ministral3b | RL − R0 | +0.022 p 0.12 (25/18) |
| G_syn_ministral3b | RB W=0.2 − R0 | -0.008 p 0.24 (7/13) |
| G_syn_ministral3b | RBL W=0.2 − R0 | +0.011 p 0.49 (28/30) |
| G_syn_ministral3b | RBL W=0.2 − RL | -0.011 p 0.072 (5/13) |
| G_syn_ministral3b | RB W=0.3 − R0 | -0.007 p 0.45 (10/15) |
| G_syn_ministral3b | RBL W=0.3 − R0 | +0.011 p 0.53 (30/28) |
| G_syn_ministral3b | RBL W=0.3 − RL | -0.011 p 0.13 (8/13) |
| G_syn_ministral3b | RB W=0.5 − R0 | -0.014 p 0.18 (14/18) |
| G_syn_ministral3b | RBL W=0.5 − R0 | +0.008 p 0.66 (34/30) |
| G_syn_ministral3b | RBL W=0.5 − RL | -0.014 p 0.12 (11/16) |
| G_syn_ministral3b | RB W=0.2 − RR3 W=0.2 | +0.011 p 0.13 (18/12) |
| G_syn_ministral3b | RB W=0.2 − RRN W=0.2 | +0.008 p 0.24 (10/7) |
| G_syn_ministral3b | RB W=0.3 − RR3 W=0.3 | +0.011 p 0.13 (23/16) |
| G_syn_ministral3b | RB W=0.3 − RRN W=0.3 | +0.009 p 0.27 (12/10) |
| G_syn_ministral3b | RB W=0.5 − RR3 W=0.5 | +0.002 p 0.53 (26/21) |
| G_syn_ministral3b | RB W=0.5 − RRN W=0.5 | -0.001 p 0.97 (14/12) |

