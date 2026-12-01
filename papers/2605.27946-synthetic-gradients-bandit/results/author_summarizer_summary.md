# MNIST gradient-estimation ablation

- Sweep: `sweep_062920`
- Uncertainty: SEM across seeds
- Plotted method LRs are selected by maximum mean final evaluation reward
- Overall metrics exclude the action layer
- Incomplete settings excluded: none

## Learning-rate selection

| Method | Reward-best LR | Squared-L2-best LR | Final reward | Final squared L2 error |
| --- | --- | --- | --- | --- |
| Backprop | none | none | 0.6028 | 0.3506 |
| SG fresh ×10 | 1e-5 | 1e-5 | 0.8381 | 0.005424 |
| SG fresh ×5 | 1e-5 | 1e-5 | 0.8142 | 0.005822 |
| SG same batch | 1e-5 | 1e-5 | 0.5111 | 0.00821 |

## Final overall results at reward-selected LRs

| Method | SG LR | Reward | Policy entropy | Squared L2 error | Cosine | Sign agreement |
| --- | --- | --- | --- | --- | --- | --- |
| Backprop | none | 0.6028 ± 0.012 | 0.5825 ± 0.027 | 0.3506 ± 0.047 | 0.008401 ± 0.0051 | 0.502 ± 0.0012 |
| SG fresh ×10 | 1e-5 | 0.8381 ± 0.0083 | 0.2888 ± 0.017 | 0.005424 ± 0.00046 | 0.08389 ± 0.047 | 0.5197 ± 0.01 |
| SG fresh ×5 | 1e-5 | 0.8142 ± 0.0049 | 0.3241 ± 0.012 | 0.005822 ± 0.00025 | -0.007915 ± 0.044 | 0.4988 ± 0.009 |
| SG same batch | 1e-5 | 0.5111 ± 0.056 | 0.5957 ± 0.031 | 0.00821 ± 0.00025 | 0.07632 ± 0.0078 | 0.5229 ± 0.001 |

## Final per-layer results at reward-selected LRs

| Method | Scope | Squared L2 error | Cosine | Sign agreement |
| --- | --- | --- | --- | --- |
| Backprop | layer_0 | 0.2993 ± 0.04 | 0.008538 ± 0.0055 | 0.5043 ± 0.0034 |
| Backprop | layer_1 | 0.02082 ± 0.0026 | 0.008994 ± 0.0043 | 0.5016 ± 0.00073 |
| Backprop | layer_2 | 0.01242 ± 0.0016 | 0.007379 ± 0.0031 | 0.5015 ± 0.00081 |
| Backprop | layer_3 | 0.00941 ± 0.0012 | 0.005905 ± 0.0029 | 0.5014 ± 0.00096 |
| Backprop | layer_4 | 0.008666 ± 0.0012 | 0.005249 ± 0.0028 | 0.5013 ± 0.0012 |
| Backprop | action | 0.1877 ± 0.031 | 0.003042 ± 0.0047 | 0.5001 ± 0.0019 |
| SG fresh ×10 | layer_0 | 0.00163 ± 0.00039 | 0.1043 ± 0.059 | 0.5396 ± 0.025 |
| SG fresh ×10 | layer_1 | 0.0001694 ± 2.7e-05 | 0.09058 ± 0.047 | 0.5225 ± 0.011 |
| SG fresh ×10 | layer_2 | 0.0003482 ± 4.7e-05 | 0.07302 ± 0.042 | 0.5198 ± 0.012 |
| SG fresh ×10 | layer_3 | 0.0008986 ± 5.6e-05 | 0.03043 ± 0.036 | 0.5073 ± 0.011 |
| SG fresh ×10 | layer_4 | 0.002377 ± 0.00023 | 0.03482 ± 0.019 | 0.5091 ± 0.0062 |
| SG fresh ×10 | action | 0.203 ± 0.024 | 0.005211 ± 0.0087 | 0.5043 ± 0.00095 |
| SG fresh ×5 | layer_0 | 0.001668 ± 0.0002 | -0.01494 ± 0.063 | 0.4909 ± 0.027 |
| SG fresh ×5 | layer_1 | 0.0001814 ± 9.4e-06 | 0.003668 ± 0.032 | 0.5017 ± 0.007 |
| SG fresh ×5 | layer_2 | 0.000433 ± 2e-05 | 0.003912 ± 0.023 | 0.5015 ± 0.0058 |
| SG fresh ×5 | layer_3 | 0.001035 ± 5.4e-05 | -0.01472 ± 0.011 | 0.4945 ± 0.0036 |
| SG fresh ×5 | layer_4 | 0.002505 ± 0.00042 | 0.0211 ± 0.021 | 0.5054 ± 0.0069 |
| SG fresh ×5 | action | 0.1829 ± 0.036 | 0.0002874 ± 0.0076 | 0.5025 ± 0.0014 |
| SG same batch | layer_0 | 0.001646 ± 6.7e-05 | 0.1013 ± 0.014 | 0.5418 ± 0.0077 |
| SG same batch | layer_1 | 0.0002215 ± 2.6e-06 | 0.09131 ± 0.012 | 0.5222 ± 0.0039 |
| SG same batch | layer_2 | 0.0005985 ± 8.7e-05 | 0.0652 ± 0.0023 | 0.5168 ± 0.00096 |
| SG same batch | layer_3 | 0.001789 ± 0.00019 | 0.04169 ± 0.013 | 0.5119 ± 0.0031 |
| SG same batch | layer_4 | 0.003955 ± 9.3e-05 | 0.0791 ± 0.0066 | 0.5218 ± 0.0013 |
| SG same batch | action | 0.3165 ± 0.018 | 0.005249 ± 0.0096 | 0.5012 ± 0.0022 |
