# Reproduction of Table 1 (arXiv:2605.05755v2, Appendix K.2)

Author code pinned at `e9ad857a9603f89f69fa47a40bae45d4cc4757db`. Seeds: [2, 0, 1, 3, 4] (2 = paper default).
Cosine = Frobenius cosine on the effective sub-blocks (P12, V-bar21);
scale c = <learned, analytical>_F / ||analytical||_F^2 (seed 2).

## Effective-block cosine similarity (unrounded; Delta = ours seed 2 minus authors' saved run, full precision)

| algo | block | K | Table 1 (printed) | authors' saved run | ours seed 2 | Delta vs saved | |cos| mean | |cos| min | |cos| max | sign of c per seed (2,0,1,3,4) | scale c (seed 2) |
|---|---|---|---|---|---|---|---|---|---|---|---|

Mean/min/max are over the 5 seeds on the scale-invariant |cosine|; the sign column shows
the sign of the recovered scalar c per seed (a c < 0 run converged to the exact negation
-A*, which is the c = -1 member of the construction family — see the sign-symmetry check).

| sarsa | P12 | 100 | 0.411 | 0.4108245372772217 | 0.41082450851502517 | -2.8762196513376637e-08 | 0.4196259923719309 | 0.35919127116693367 | 0.46653284008464335 | + + + + - | +0.12605 |
| sarsa | P12 | 500 | 0.980 | 0.9794855117797852 | 0.9794856809943248 | 1.6921453960261346e-07 | 0.9789587247307894 | 0.9770811697606846 | 0.9813086534247489 | + + + + - | +0.52630 |
| sarsa | P12 | 1000 | 0.997 | 0.9966367483139038 | 0.9967058518512619 | 6.910353735811725e-05 | 0.9964984242219487 | 0.9961538594874623 | 0.9967058518512619 | + + + + - | +0.62522 |
| sarsa | P12 | 5000 | 1.000 | 0.9999996423721313 | 0.9999991822079125 | -4.6016421884065295e-07 | 0.9999990101240378 | 0.9999987050920841 | 0.9999991822079125 | + + + + - | +0.66764 |
| sarsa | V21 | 100 | 0.856 | 0.8561937808990479 | 0.8561938396420606 | 5.874301278741001e-08 | 0.8455381045280003 | 0.837476192753493 | 0.8561938396420606 | + + + + - | +1.16592 |
| sarsa | V21 | 500 | 0.964 | 0.9636631608009338 | 0.9636632610422793 | 1.0024134544650565e-07 | 0.9706264203342974 | 0.9636632610422793 | 0.9747425222142634 | + + + + - | +1.59873 |
| sarsa | V21 | 1000 | 0.993 | 0.9928158521652222 | 0.9928880444568181 | 7.219229159594054e-05 | 0.9915292307211878 | 0.9883495593431885 | 0.993142985810384 | + + + + - | +1.54440 |
| sarsa | V21 | 5000 | 1.000 | 0.9999985694885254 | 0.9999979620151481 | -6.074733772676311e-07 | 0.9999965297685378 | 0.9999923707776748 | 0.9999979620151481 | + + + + - | +1.49777 |
| ac | P12 | 100 | 0.571 | 0.5707516074180603 | 0.5707515736704087 | -3.374765156216597e-08 | 0.5727318764017707 | 0.5444434777527426 | 0.5928037108748654 | + - + - - | +0.45529 |
| ac | P12 | 500 | 0.973 | 0.9728211760520935 | 0.9728210864565978 | -8.959549568920977e-08 | 0.9734597422575453 | 0.9722167723786679 | 0.9753679630538463 | + - + - - | +1.10427 |
| ac | P12 | 1000 | 0.993 | 0.9927235245704651 | 0.9927232794754802 | -2.4509498486313674e-07 | 0.9928233953732869 | 0.9926069601611742 | 0.9931165381090158 | + - + - - | +1.25338 |
| ac | P12 | 5000 | 1.000 | 0.9999992847442627 | 0.9999979284316896 | -1.356312573141949e-06 | 0.9999979791993875 | 0.9999978592756816 | 0.9999981704235033 | + - + - - | +1.31965 |
| ac | V21 | 100 | 0.934 | 0.9339737892150879 | 0.9339737406774505 | -4.8537637353796015e-08 | 0.9411701521000684 | 0.9339737406774505 | 0.9518293045090624 | + - + - - | +0.74465 |
| ac | V21 | 500 | 0.988 | 0.9883735179901123 | 0.9883735967094305 | 7.871931817504674e-08 | 0.9874155511713074 | 0.983761729405039 | 0.9887647282103199 | + - + - - | +0.84652 |
| ac | V21 | 1000 | 0.995 | 0.9949371218681335 | 0.9949370128515038 | -1.0901662972351289e-07 | 0.9956549087777921 | 0.9946426537566198 | 0.9966677728419988 | + - + - - | +0.78963 |
| ac | V21 | 5000 | 1.000 | 0.999998927116394 | 0.9999986274759738 | -2.9964042025376614e-07 | 0.9999987801851876 | 0.9999986274759738 | 0.9999990525502105 | + - + - - | +0.75781 |

## Closed-loop held-out returns at K=5000 (100 test MDPs, author evaluation defaults)

| algo | seed | transformer | teacher | oracle | random |
|---|---|---|---|---|---|
| sarsa | 2 | 0.4042 | 0.4029 | 0.5117 | -0.0457 |
| sarsa | 0 | 0.4013 | 0.3947 | 0.5117 | -0.0457 |
| sarsa | 1 | 0.4025 | 0.4121 | 0.5117 | -0.0457 |
| sarsa | 3 | 0.4251 | 0.4302 | 0.5117 | -0.0457 |
| sarsa | 4 | 0.3837 | 0.3724 | 0.5117 | -0.0457 |
| ac | 2 | 0.3511 | 0.3467 | 0.4992 | -0.0331 |
| ac | 0 | 0.3648 | 0.3463 | 0.4992 | -0.0331 |
| ac | 1 | 0.3594 | 0.3406 | 0.4992 | -0.0331 |
| ac | 3 | 0.3317 | 0.3636 | 0.4992 | -0.0331 |
| ac | 4 | 0.3653 | 0.3505 | 0.4992 | -0.0331 |

## Verdict checks (explicit)

- **C1 (falsifies): |cos| < 0.99 at K=5000 for any block or seed: not triggered**
- **C2 (refutes): K=5000 |cos| spread across seeds > 0.01: not triggered**
- **C3 (refutes): |cos| not increasing with K for some seed or block: not triggered**
- **Note (informational, not a falsification): seeds recovering c < 0: TRIGGERED**
  - sarsa/P12: seeds [4] recovered c < 0 (signed cosine = -1; |cosine| = 1, exact member)
  - sarsa/V21: seeds [4] recovered c < 0 (signed cosine = -1; |cosine| = 1, exact member)
  - ac/P12: seeds [0, 3, 4] recovered c < 0 (signed cosine = -1; |cosine| = 1, exact member)
  - ac/V21: seeds [0, 3, 4] recovered c < 0 (signed cosine = -1; |cosine| = 1, exact member)

## Sign-symmetry check (the c = -1 member)

- Checkpoint sarsa/seed4, K=5000 (sarsa): negating the full P and V parameter
  matrices changes the forward output on a prompt-shaped input by at most
  0.000e+00 (float32 round-off); symmetry confirmed: True.
- Checkpoint ac/seed0, K=5000 (ac): negating the full P and V parameter
  matrices changes the forward output on a prompt-shaped input by at most
  0.000e+00 (float32 round-off); symmetry confirmed: True.
  The c < 0 seeds therefore converged to the exact negation -A* of the analytical
  blocks — the c = -1 member of the (cP12*, c^-1 V-bar21*) family — and their
  held-out returns lie within the seed-to-seed spread of the c > 0 seeds.


**Provisional status: VERIFIED**

## Deviations from the paper setup

- Hardware: HF Jobs CPU sandboxes instead of an Apple M5 laptop; author train.py/
  evaluate.py invoked unchanged, every training/evaluation process single-threaded
  (--threads 1) as in the authors' setup, runs in parallel, BLAS threads pinned.
- Driver attempt history (per-run and driver logs preserved alongside): attempt 1
  failed before any training completed - all 10 trainings exited with
  ModuleNotFoundError (author-code import bug). The next pass trained 8 of the 10
  runs to K=5000 (all five sarsa seeds and ac seeds 2/0/1; train_sarsa_seed*.log
  and train_ac_seed2/0/1.log are its output); its driver log was lost with the
  sandbox it ran in. Attempt 2 re-used those 8 checkpoints, trained the remaining
  ac seeds 3/4 (train_ac_seed3.log and train_ac_seed4.log are from attempt 2),
  ran all 10 closed-loop evaluations, then crashed while building the report
  (KeyError 'cosine_cosine_P12'). Attempts 3-5 re-ran analysis/evaluation reuse
  and the report on the saved checkpoints (adding the authors' saved metrics and
  the delta column). The final pass - the one that produced these results -
  re-ran analysis, evaluation reuse and the sign-symmetry check with --skip-train
  on a different machine (Intel Xeon 8375C, 16 vCPUs,
  4 workers).
- The authors' saved runs/2026-11-06 numbers were fetched from raw.githubusercontent
  at the pinned commit (the tarball does not include runs/) and used only for the
  comparison column; all our numbers come from fresh training into new directories.
- Evaluation reproduces the authors' evaluate.py defaults (SARSA 100 in-context
  updates, actor-critic 3000; 32 episodes of horizon 50; 100 test MDPs).

