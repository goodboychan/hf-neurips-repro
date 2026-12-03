## Parity / wiring spot checks against runs_long.csv
bp_s0          step  200: reward repo 0.17327846 vm 0.17327846 | mse repo 0.17297734 vm 0.17297734
bp_s0          step  400: reward repo 0.25753323 vm 0.25753323 | mse repo 0.25463405 vm 0.25463405
bp_s0          step  600: reward repo 0.38683786 vm 0.38683786 | mse repo 0.26157066 vm 0.26157066
bp_s0          step  800: reward repo 0.35583246 vm 0.35583249 | mse repo 0.29870498 vm 0.29870492
bp_s0          step 1000: reward repo 0.50281046 vm 0.50281049 | mse repo 0.39655179 vm 0.39655179
   nearest committed seed over steps 200-1000: 0 (max diff 3.05e-08); next: seed 37 (5.60e-02)
bp_s23         step  200: reward repo 0.28370840 vm 0.28370840 | mse repo 0.22483610 vm 0.22483613
bp_s23         step  400: reward repo 0.30640924 vm 0.30640924 | mse repo 0.24607763 vm 0.24607763
bp_s23         step  600: reward repo 0.34864636 vm 0.34864636 | mse repo 0.24902704 vm 0.24902704
bp_s23         step  800: reward repo 0.44671277 vm 0.44671277 | mse repo 0.30026981 vm 0.30026984
bp_s23         step 1000: reward repo 0.47566061 vm 0.47566061 | mse repo 0.37423471 vm 0.37423474
   nearest committed seed over steps 200-1000: 23 (max diff 0.00e+00); next: seed 19 (7.28e-02)
sg2_3e-5_s23   step  200: reward repo 0.22101276 vm 0.22101276 | mse repo 0.01233853 vm 0.01233853
sg2_3e-5_s23   step  400: reward repo 0.34851028 vm 0.34851028 | mse repo 0.01413407 vm 0.01413407
sg2_3e-5_s23   step  600: reward repo 0.46437115 vm 0.46437115 | mse repo 0.02647550 vm 0.02647550
sg2_3e-5_s23   step  800: reward repo 0.59539288 vm 0.59539288 | mse repo 0.02165760 vm 0.02165760
sg2_3e-5_s23   step 1000: reward repo 0.60712891 vm 0.60712891 | mse repo 0.02529704 vm 0.02529704
   nearest committed seed over steps 200-1000: 23 (max diff 0.00e+00); next: seed 24 (2.80e-02)
sg2_3e-5_s37   step  200: reward repo 0.20334796 vm 0.20334795 | mse repo 0.01331108 vm 0.01331108
sg2_3e-5_s37   step  400: reward repo 0.42261304 vm 0.42261304 | mse repo 0.01436185 vm 0.01436185
sg2_3e-5_s37   step  600: reward repo 0.44892929 vm 0.44892929 | mse repo 0.01492169 vm 0.01492169
sg2_3e-5_s37   step  800: reward repo 0.52693549 vm 0.52693542 | mse repo 0.01725033 vm 0.01725033
sg2_3e-5_s37   step 1000: reward repo 0.54768280 vm 0.54768280 | mse repo 0.01762071 vm 0.01762071
   nearest committed seed over steps 200-1000: 37 (max diff 6.10e-08); next: seed 1 (4.99e-02)
largest abs diff: reward 6.1e-08, mse 5.96e-08

## sg_same with --same-batch-sg-steps 1 (one SG step on the full batch, the main-experiment setting)

[selection score, mean step-1000 reward over seeds 0-9 present (10): 0.4901]

### SG lr 3e-5, seeds 0-9, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] (n=10); backprop and 2-step rows are the committed ones for the same seeds
| step | backprop | sg_same 2-step (committed) | sg_same 1-step (VM) | gap 1-step - bp, 95% t | paper gap |
|---|---|---|---|---|---|
| 200 | 0.190 ± 0.012 | 0.213 ± 0.013 | 0.220 ± 0.019 | +0.030 [-0.022, +0.081] | +0.037 |
| 400 | 0.294 ± 0.013 | 0.330 ± 0.014 | 0.319 ± 0.025 | +0.025 [-0.049, +0.099] | +0.109 |
| 600 | 0.400 ± 0.015 | 0.426 ± 0.014 | 0.414 ± 0.037 | +0.015 [-0.086, +0.115] | +0.111 |
| 800 | 0.482 ± 0.018 | 0.481 ± 0.023 | 0.447 ± 0.042 | -0.035 [-0.156, +0.087] | +0.094 |
| 1000 | 0.546 ± 0.016 | 0.538 ± 0.019 | 0.490 ± 0.041 | -0.056 [-0.165, +0.053] | +0.081 |

[selection score, mean step-1000 reward over seeds 0-9 present (10): 0.5677]

### SG lr 1e-4, seeds 0-9, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] (n=10); backprop and 2-step rows are the committed ones for the same seeds
| step | backprop | sg_same 2-step (committed) | sg_same 1-step (VM) | gap 1-step - bp, 95% t | paper gap |
|---|---|---|---|---|---|
| 200 | 0.190 ± 0.012 | 0.139 ± 0.003 | 0.150 ± 0.005 | -0.040 [-0.071, -0.008] | +0.037 |
| 400 | 0.294 ± 0.013 | 0.232 ± 0.007 | 0.276 ± 0.011 | -0.018 [-0.049, +0.014] | +0.109 |
| 600 | 0.400 ± 0.015 | 0.334 ± 0.011 | 0.390 ± 0.011 | -0.009 [-0.047, +0.028] | +0.111 |
| 800 | 0.482 ± 0.018 | 0.437 ± 0.012 | 0.491 ± 0.014 | +0.009 [-0.036, +0.055] | +0.094 |
| 1000 | 0.546 ± 0.016 | 0.530 ± 0.011 | 0.568 ± 0.013 | +0.021 [-0.021, +0.064] | +0.081 |

### SG lr 1e-4, held-out seeds >= 10, seeds [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29] (n=20); backprop and 2-step rows are the committed ones for the same seeds
| step | backprop | sg_same 2-step (committed) | sg_same 1-step (VM) | gap 1-step - bp, 95% t | paper gap |
|---|---|---|---|---|---|
| 200 | 0.188 ± 0.009 | 0.136 ± 0.003 | 0.150 ± 0.004 | -0.038 [-0.062, -0.014] | +0.037 |
| 400 | 0.311 ± 0.013 | 0.247 ± 0.008 | 0.297 ± 0.011 | -0.014 [-0.050, +0.022] | +0.109 |
| 600 | 0.419 ± 0.013 | 0.368 ± 0.009 | 0.405 ± 0.011 | -0.014 [-0.049, +0.021] | +0.111 |
| 800 | 0.489 ± 0.014 | 0.466 ± 0.007 | 0.495 ± 0.008 | +0.006 [-0.030, +0.042] | +0.094 |
| 1000 | 0.531 ± 0.016 | 0.529 ± 0.008 | 0.558 ± 0.009 | +0.028 [-0.010, +0.065] | +0.081 |

[selection score, mean step-1000 reward over seeds 0-9 present (6): 0.3237]

### SG lr 3e-4, seeds 0-9, seeds [0, 1, 2, 3, 4, 5] (n=6); backprop and 2-step rows are the committed ones for the same seeds
| step | backprop | sg_same 2-step (committed) | sg_same 1-step (VM) | gap 1-step - bp, 95% t | paper gap |
|---|---|---|---|---|---|
| 200 | 0.195 ± 0.014 | 0.109 ± 0.001 | 0.108 ± 0.001 | -0.087 [-0.122, -0.052] | +0.037 |
| 400 | 0.291 ± 0.016 | 0.125 ± 0.002 | 0.125 ± 0.003 | -0.166 [-0.206, -0.126] | +0.109 |
| 600 | 0.394 ± 0.023 | 0.158 ± 0.008 | 0.162 ± 0.011 | -0.232 [-0.297, -0.167] | +0.111 |
| 800 | 0.457 ± 0.024 | 0.202 ± 0.013 | 0.215 ± 0.016 | -0.242 [-0.293, -0.190] | +0.094 |
| 1000 | 0.526 ± 0.019 | 0.275 ± 0.009 | 0.324 ± 0.014 | -0.202 [-0.261, -0.143] | +0.081 |
