# Quick check: backprop vs sg_same (SG lr 3e-5), seeds 0, 1, 2, 3, 4, 5, 6, 7, 8, 9

| step | n | backprop | sg_same | gap | 95% t-interval | bootstrap 95% | paper gap |
|---|---|---|---|---|---|---|---|
| 200 | 10 | 0.190 ± 0.012 | 0.213 ± 0.013 | +0.023 | [-0.023, +0.069] | [-0.012, +0.063] | +0.037 |
| 400 | 10 | 0.294 ± 0.013 | 0.330 ± 0.014 | +0.036 | [-0.013, +0.085] | [-0.006, +0.075] | +0.109 |
| 600 | 10 | 0.400 ± 0.015 | 0.426 ± 0.014 | +0.026 | [-0.018, +0.070] | [-0.007, +0.065] | +0.111 |
| 800 | 10 | 0.482 ± 0.018 | 0.481 ± 0.023 | -0.000 | [-0.070, +0.069] | [-0.057, +0.057] | +0.094 |
| 1000 | 10 | 0.546 ± 0.016 | 0.538 ± 0.019 | -0.009 | [-0.071, +0.054] | [-0.063, +0.041] | +0.081 |

Claim's falsification rule (sgprop higher than backprop by more than the combined SEMs at steps 400-1000):
- step 400: gap +0.036, combined SEM 0.027 -> higher (paper: +0.109, combined SEM 0.018)
- step 600: gap +0.026, combined SEM 0.029 -> NOT higher (paper: +0.111, combined SEM 0.016)
- step 800: gap -0.000, combined SEM 0.041 -> NOT higher (paper: +0.094, combined SEM 0.025)
- step 1000: gap -0.009, combined SEM 0.035 -> NOT higher (paper: +0.081, combined SEM 0.047)

**Claim's rule (higher at every step 400-1000): does not hold** (higher at 1 of 4 steps). The paper's gap is above the upper 95% bound at 4 of 4 steps.
