# MNIST gradient-estimation ablation

- Sweep: `seeds_cpu2`
- Uncertainty: SEM across seeds
- Plotted method LRs are selected by maximum mean final evaluation reward
- Overall metrics exclude the action layer
- Incomplete settings excluded: none

## Learning-rate selection

| Method | Reward-best LR | Squared-L2-best LR | Final reward | Final squared L2 error |
| --- | --- | --- | --- | --- |
| Backprop | none | none | 0.5465 | 0.3593 |
| SG same batch | 3e-5 | 1e-5 | 0.5465 | 0.01834 |

## Final overall results at reward-selected LRs

| Method | SG LR | Reward | Policy entropy | Squared L2 error | Cosine | Sign agreement |
| --- | --- | --- | --- | --- | --- | --- |
| Backprop | none | 0.5465 ± 0.01 | 0.6814 ± 0.019 | 0.3593 ± 0.012 | 0.01485 ± 0.0029 | 0.5039 ± 0.00099 |
| SG same batch | 3e-5 | 0.5465 ± 0.0095 | 0.6055 ± 0.02 | 0.01834 ± 0.00052 | 0.006722 ± 0.0072 | 0.5023 ± 0.0019 |

## Final per-layer results at reward-selected LRs

| Method | Scope | Squared L2 error | Cosine | Sign agreement |
| --- | --- | --- | --- | --- |
| Backprop | layer_0 | 0.3085 ± 0.01 | 0.01497 ± 0.0028 | 0.5068 ± 0.0013 |
| Backprop | layer_1 | 0.02118 ± 0.0007 | 0.01588 ± 0.0033 | 0.5032 ± 0.00077 |
| Backprop | layer_2 | 0.01229 ± 0.0004 | 0.01451 ± 0.0033 | 0.5032 ± 0.00089 |
| Backprop | layer_3 | 0.009101 ± 0.0003 | 0.01347 ± 0.0035 | 0.5032 ± 0.001 |
| Backprop | layer_4 | 0.008188 ± 0.00028 | 0.01268 ± 0.0036 | 0.5031 ± 0.0011 |
| Backprop | action | 0.1521 ± 0.0051 | 0.01063 ± 0.0046 | 0.5017 ± 0.00063 |
| SG same batch | layer_0 | 0.008108 ± 0.0003 | 0.00707 ± 0.01 | 0.5013 ± 0.0051 |
| SG same batch | layer_1 | 0.0007103 ± 2.5e-05 | 0.01217 ± 0.0096 | 0.5028 ± 0.0022 |
| SG same batch | layer_2 | 0.001503 ± 4.9e-05 | 0.003112 ± 0.0081 | 0.5011 ± 0.0022 |
| SG same batch | layer_3 | 0.003248 ± 0.00011 | 0.01568 ± 0.0069 | 0.5045 ± 0.0019 |
| SG same batch | layer_4 | 0.004767 ± 0.00017 | 0.004501 ± 0.0059 | 0.5016 ± 0.0017 |
| SG same batch | action | 0.1977 ± 0.0084 | 0.00631 ± 0.0039 | 0.5016 ± 0.00081 |
