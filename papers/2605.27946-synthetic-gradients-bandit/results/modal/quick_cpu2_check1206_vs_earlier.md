# Runs of `quick_cpu2_check1206` against the same runs of earlier sweeps

Largest absolute difference in eval_reward and largest relative difference in mean_squared_l2_error over all rows of evaluations.csv (every step, estimator and scope).

| run | earlier sweep | identical file | max abs reward diff | max rel MSE diff |
|---|---|---|---|---|
| backprop/seed_0/sg_lr_none | quick_cpu2 | False | 6.1e-08 | 2.3e-07 |
| backprop/seed_0/sg_lr_none | quick_cpu2_modal170 | False | 0.0e+00 | 3.4e-07 |
| backprop/seed_0/sg_lr_none | seeds_cpu2 | False | 3.1e-08 | 3.4e-07 |
| sg_same/seed_0/sg_lr_3e-5 | quick_cpu2 | False | 6.1e-08 | 3.4e-07 |
| sg_same/seed_0/sg_lr_3e-5 | quick_cpu2_modal170 | False | 3.1e-08 | 3.1e-07 |
| sg_same/seed_0/sg_lr_3e-5 | seeds_cpu2 | False | 3.1e-08 | 5.4e-07 |
| backprop/seed_1/sg_lr_none | quick_cpu2 | False | 3.1e-08 | 2.0e-07 |
| backprop/seed_1/sg_lr_none | quick_cpu2_modal170 | False | 3.1e-08 | 2.0e-07 |
| backprop/seed_1/sg_lr_none | seeds_cpu2 | False | 6.1e-08 | 2.5e-07 |
| sg_same/seed_1/sg_lr_3e-5 | quick_cpu2 | False | 6.1e-08 | 3.0e-07 |
| sg_same/seed_1/sg_lr_3e-5 | quick_cpu2_modal170 | False | 3.1e-08 | 2.2e-07 |
| sg_same/seed_1/sg_lr_3e-5 | seeds_cpu2 | False | 0.0e+00 | 2.1e-07 |
| backprop/seed_2/sg_lr_none | quick_cpu2 | False | 0.0e+00 | 1.3e-07 |
| backprop/seed_2/sg_lr_none | quick_cpu2_modal170 | False | 6.1e-08 | 2.8e-07 |
| backprop/seed_2/sg_lr_none | seeds_cpu2 | False | 1.5e-08 | 2.2e-07 |
| sg_same/seed_2/sg_lr_3e-5 | quick_cpu2 | False | 6.1e-08 | 1.5e-07 |
| sg_same/seed_2/sg_lr_3e-5 | quick_cpu2_modal170 | False | 6.1e-08 | 3.4e-07 |
| sg_same/seed_2/sg_lr_3e-5 | seeds_cpu2 | False | 6.1e-08 | 3.0e-07 |
| backprop/seed_3/sg_lr_none | quick_cpu2 | False | 6.1e-08 | 3.3e-07 |
| backprop/seed_3/sg_lr_none | quick_cpu2_modal170 | False | 6.1e-08 | 2.1e-07 |
| backprop/seed_3/sg_lr_none | seeds_cpu2 | False | 6.1e-08 | 2.4e-07 |
| sg_same/seed_3/sg_lr_3e-5 | quick_cpu2 | False | 1.2e-07 | 4.0e-07 |
| sg_same/seed_3/sg_lr_3e-5 | quick_cpu2_modal170 | False | 1.2e-07 | 2.7e-07 |
| sg_same/seed_3/sg_lr_3e-5 | seeds_cpu2 | False | 6.1e-08 | 3.4e-07 |
| backprop/seed_4/sg_lr_none | quick_cpu2 | False | 6.1e-08 | 2.1e-07 |
| backprop/seed_4/sg_lr_none | quick_cpu2_modal170 | False | 0.0e+00 | 1.4e-07 |
| backprop/seed_4/sg_lr_none | seeds_cpu2 | False | 6.1e-08 | 2.5e-07 |
| sg_same/seed_4/sg_lr_3e-5 | quick_cpu2 | False | 6.1e-08 | 2.8e-07 |
| sg_same/seed_4/sg_lr_3e-5 | quick_cpu2_modal170 | False | 3.1e-08 | 3.7e-07 |
| sg_same/seed_4/sg_lr_3e-5 | seeds_cpu2 | False | 0.0e+00 | 2.8e-07 |
| backprop/seed_5/sg_lr_none | quick_cpu2 | False | 6.1e-08 | 2.0e-07 |
| backprop/seed_5/sg_lr_none | quick_cpu2_modal170 | False | 6.1e-08 | 2.8e-07 |
| backprop/seed_5/sg_lr_none | seeds_cpu2 | False | 0.0e+00 | 2.8e-07 |
| sg_same/seed_5/sg_lr_3e-5 | quick_cpu2 | False | 0.0e+00 | 4.9e-07 |
| sg_same/seed_5/sg_lr_3e-5 | quick_cpu2_modal170 | False | 6.1e-08 | 6.8e-07 |
| sg_same/seed_5/sg_lr_3e-5 | seeds_cpu2 | False | 3.1e-08 | 3.2e-07 |
| backprop/seed_6/sg_lr_none | quick_cpu2 | False | 6.1e-08 | 2.3e-07 |
| backprop/seed_6/sg_lr_none | quick_cpu2_modal170 | False | 6.1e-08 | 1.5e-07 |
| backprop/seed_6/sg_lr_none | seeds_cpu2 | False | 3.1e-08 | 2.4e-07 |
| sg_same/seed_6/sg_lr_3e-5 | quick_cpu2 | False | 6.1e-08 | 3.4e-07 |
| sg_same/seed_6/sg_lr_3e-5 | quick_cpu2_modal170 | False | 6.1e-08 | 2.9e-07 |
| sg_same/seed_6/sg_lr_3e-5 | seeds_cpu2 | False | 0.0e+00 | 1.9e-07 |
| backprop/seed_7/sg_lr_none | quick_cpu2 | False | 3.1e-08 | 3.1e-07 |
| backprop/seed_7/sg_lr_none | quick_cpu2_modal170 | False | 6.1e-08 | 3.3e-07 |
| backprop/seed_7/sg_lr_none | seeds_cpu2 | False | 6.1e-08 | 2.2e-07 |
| sg_same/seed_7/sg_lr_3e-5 | quick_cpu2 | False | 0.0e+00 | 4.9e-07 |
| sg_same/seed_7/sg_lr_3e-5 | quick_cpu2_modal170 | False | 3.1e-08 | 2.2e-07 |
| sg_same/seed_7/sg_lr_3e-5 | seeds_cpu2 | False | 1.5e-08 | 3.2e-07 |
| backprop/seed_8/sg_lr_none | quick_cpu2 | False | 6.1e-08 | 2.8e-07 |
| backprop/seed_8/sg_lr_none | quick_cpu2_modal170 | False | 0.0e+00 | 2.4e-07 |
| backprop/seed_8/sg_lr_none | seeds_cpu2 | False | 6.1e-08 | 1.9e-07 |
| sg_same/seed_8/sg_lr_3e-5 | quick_cpu2 | False | 6.1e-08 | 4.9e-07 |
| sg_same/seed_8/sg_lr_3e-5 | quick_cpu2_modal170 | False | 3.1e-08 | 5.6e-07 |
| sg_same/seed_8/sg_lr_3e-5 | seeds_cpu2 | False | 6.1e-08 | 6.7e-07 |
| backprop/seed_9/sg_lr_none | quick_cpu2 | False | 6.1e-08 | 3.1e-07 |
| backprop/seed_9/sg_lr_none | quick_cpu2_modal170 | False | 6.1e-08 | 5.1e-07 |
| backprop/seed_9/sg_lr_none | seeds_cpu2 | False | 6.1e-08 | 2.4e-07 |
| sg_same/seed_9/sg_lr_3e-5 | quick_cpu2 | False | 6.1e-08 | 3.6e-07 |
| sg_same/seed_9/sg_lr_3e-5 | quick_cpu2_modal170 | False | 0.0e+00 | 3.6e-07 |
| sg_same/seed_9/sg_lr_3e-5 | seeds_cpu2 | False | 3.1e-08 | 3.8e-07 |

Summary:

- against `quick_cpu2`: 20 runs compared, 0 byte-identical files, largest reward difference 1.2e-07, largest relative MSE difference 4.9e-07
- against `quick_cpu2_modal170`: 20 runs compared, 0 byte-identical files, largest reward difference 1.2e-07, largest relative MSE difference 6.8e-07
- against `seeds_cpu2`: 20 runs compared, 0 byte-identical files, largest reward difference 6.1e-08, largest relative MSE difference 6.7e-07
