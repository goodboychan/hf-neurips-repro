## Phase A — policy-entropy-coef 0.0 (train.py default), seeds 0-2

### Panel a: clean evaluation reward (mean ± SEM over 3 seeds)

| method | step 200 | step 400 | step 600 | step 800 | step 1000 |
|---|---|---|---|---|---|
| backprop entropy 0.0 — ours | 0.142±0.021 | 0.240±0.085 | 0.271±0.119 | 0.287±0.109 | 0.289±0.114 |
| backprop — paper Table 4 | 0.186 | 0.252 | 0.363 | 0.438 | 0.521 |
| sg_same (lr=1e-5) entropy 0.0 — ours | 0.149±0.025 | 0.178±0.038 | 0.205±0.053 | 0.255±0.080 | 0.298±0.097 |
| sgprop (lr=1e-5) — paper Table 4 | 0.223 | 0.361 | 0.474 | 0.532 | 0.602 |
| sg_same (lr=3e-5) entropy 0.0 — ours | 0.217±0.026 | 0.332±0.015 | 0.274±0.033 | 0.383±0.049 | 0.424±0.042 |
| sgprop (lr=3e-5) — paper Table 4 | 0.223 | 0.361 | 0.474 | 0.532 | 0.602 |
| sg_same (lr=5e-3) entropy 0.0 — ours | 0.104±0.001 | 0.108±0.001 | 0.113±0.001 | 0.117±0.001 | 0.123±0.002 |
| sgprop (lr=5e-3) — paper Table 4 | 0.223 | 0.361 | 0.474 | 0.532 | 0.602 |

### Panel b: gradient MSE ×10⁻³ (mean ± SEM over 3 seeds)

| method | step 200 | step 400 | step 600 | step 800 | step 1000 |
|---|---|---|---|---|---|
| backprop entropy 0.0 — ours | 91.0±52.9 | 149.2±84.5 | 150.0±96.5 | 173.9±87.0 | 210.6±110.8 |
| backprop — paper Table 4 | 196.00 | 222.00 | 290.00 | 335.00 | 380.00 |
| sg_same (lr=1e-5) entropy 0.0 — ours | 1.9±1.0 | 3.1±1.5 | 3.3±1.7 | 5.0±2.7 | 3.6±1.8 |
| sgprop (lr=1e-5) — paper Table 4 | 11.50 | 13.60 | 17.20 | 17.40 | 21.00 |
| sg_same (lr=3e-5) entropy 0.0 — ours | 11.9±1.6 | 16.3±2.9 | 13.5±3.6 | 18.4±4.5 | 15.9±2.7 |
| sgprop (lr=3e-5) — paper Table 4 | 11.50 | 13.60 | 17.20 | 17.40 | 21.00 |
| sg_same (lr=5e-3) entropy 0.0 — ours | 749270.7±59411.4 | 4047737.9±393079.1 | 1663726.7±245729.6 | 3804563.0±377650.0 | 2546601.1±10313.9 |
| sgprop (lr=5e-3) — paper Table 4 | 11.50 | 13.60 | 17.20 | 17.40 | 21.00 |

## Phase B — policy-entropy-coef 0.01 (sweep settings), pooled seeds 0-5

Seeds 0-2 come from the completed 20261201-062920 sweep (read-only); seeds 3-5 from phase B runs.


### backprop — 6 seeds (0-5), entropy 0.01

| step | reward | MSE ×10⁻³ |
|---|---|---|
| 200 | 0.184±0.014 | 160.5±18.5 |
| 400 | 0.312±0.037 | 247.8±18.8 |
| 600 | 0.404±0.040 | 337.1±18.9 |
| 800 | 0.500±0.031 | 372.0±29.5 |
| 1000 | 0.571±0.025 | 339.9±28.0 |

### sg_same (lr=1e-5) — 6 seeds (0-5), entropy 0.01

| step | reward | MSE ×10⁻³ |
|---|---|---|
| 200 | 0.216±0.022 | 5.3±0.4 |
| 400 | 0.302±0.033 | 6.5±0.6 |
| 600 | 0.370±0.035 | 8.0±0.4 |
| 800 | 0.470±0.036 | 7.2±0.5 |
| 1000 | 0.522±0.028 | 7.7±0.3 |

### sg_same (lr=3e-5) — 6 seeds (0-5), entropy 0.01

| step | reward | MSE ×10⁻³ |
|---|---|---|
| 200 | 0.206±0.009 | 18.6±5.7 |
| 400 | 0.347±0.018 | 15.3±1.8 |
| 600 | 0.415±0.021 | 15.9±1.4 |
| 800 | 0.475±0.027 | 18.4±1.5 |
| 1000 | 0.523±0.031 | 18.3±0.8 |

### Pooled gap check: sg_same − backprop (6 seeds, entropy 0.01)

- lr 1e-5 step 200: gap +0.0319 (combined SEM 0.0362) -> NOT higher
- lr 1e-5 step 400: gap -0.0106 (combined SEM 0.0694) -> lower
- lr 1e-5 step 600: gap -0.0342 (combined SEM 0.0751) -> lower
- lr 1e-5 step 800: gap -0.0303 (combined SEM 0.0677) -> lower
- lr 1e-5 step 1000: gap -0.0496 (combined SEM 0.0534) -> lower
- lr 3e-5 step 200: gap +0.0226 (combined SEM 0.0234) -> NOT higher
- lr 3e-5 step 400: gap +0.0351 (combined SEM 0.0545) -> NOT higher
- lr 3e-5 step 600: gap +0.0106 (combined SEM 0.0612) -> NOT higher
- lr 3e-5 step 800: gap -0.0260 (combined SEM 0.0586) -> lower
- lr 3e-5 step 1000: gap -0.0484 (combined SEM 0.0556) -> lower