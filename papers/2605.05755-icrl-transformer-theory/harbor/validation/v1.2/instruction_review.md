# Task 1.2: independent review of the instruction

On 2026-12-04, before any trial, a separate Claude Code subagent reviewed the draft `instruction.md`.
It received only the instruction, the authors' code (the local copy of `/app/code`) and the paper
(arXiv 2605.05755v2, read through alphaXiv). It did not see the design, the solution, the verifier or
the reference. It worked read-only and ran no training; it ran three short checks on the authors'
saved checkpoints (metrics, float32 vs float64, a sign flip of P and V).

Its report listed 10 points. Each was resolved in `instruction.md` before the first trial:

| # | point (reviewer's words, shortened) | resolution |
|---|---|---|
| 1 | "The 4 cosines at K = 5000 are not scored, because every seed gives 1 - O(1e-6) there" is false for about half the seeds: the training stream does not depend on the model, the loss is invariant and the gradients are negated under (P, V) -> (-P, -V), and the initialization is symmetric, so about half the seeds converge to the negated construction. An agent that sees -0.999999 might "fix" the sign. | **Fixed**: "because there \|cos\| = 1 - O(1e-6) for every seed, so they do not separate runs". Confirmed: in the arm64 runs of the 8 candidate seeds, 6 have at least one algorithm converging to the negated construction (`seed_selection.md`). Task 1.1's instruction has the same sentence; there it sits next to an explicit note that negated constructions occur, and 1.1 is left unchanged. |
| 2 | "for an input H with n columns" with "windows have n = 20 transitions" suggests 20 columns or dividing by 21; the prompts have n + 1 columns and the code divides by n. | **Fixed**: "for a prompt H with n + 1 columns (n transitions and a final query column)". |
| 3 | The printed SARSA cos(P12) at K = 500 is 0.980, but the authors' saved run gives 0.97949; an agent checking seed 2 may chase it. | **Fixed**: a note under the table gives the saved run's value. |
| 4 | The summary differs from the code in details (49 updates per MDP, decay after MDPs 1, 11, 21, ..., Xavier on the full matrix with the inert first row of V21 left random, no 1/2 in the SARSA loss, zero actor in the first AC window, epsilon-mixed probabilities in the score row, one extra `torch.rand` per SARSA task). | **Fixed**: "Where this summary and the authors' code differ in detail, the code defines the experiment: the reference runs are runs of the authors' code." |
| 5 | "one self-contained Python file" could be read as forbidding imports from `/app/code`. | **Fixed**: "It may use the authors' code in `/app/code` (import its modules or run its scripts) and the installed packages, but no other file you create." |
| 6 | Precision of the metrics is not stated; float32 and float64 differ by at most 5.2e-7 at the scored K (300 random perturbations of the saved checkpoints), about 2x below the tolerance. | **No change.** Both precisions pass (the `float32` baseline measures it on the hidden seeds; see `discrimination_v1.2.md`). |
| 7 | Writable places: `/dev/shm` (needed by `multiprocessing`) and HOME are not described; an agent cannot test as the same user. | **Fixed**: "can write only in its RUNDIR, in `/tmp` and in `/dev/shm`; HOME is set to a directory it cannot write to", and the user's uid (23571) is given. Checked in the verifier container (Harbor dry run, below). |
| 8 | "8 CPUs" does not say quota or pinned cores; torch's default thread count could oversubscribe. | **Fixed**: "8 CPUs (a CPU quota, as in this container)". The image's `OMP_NUM_THREADS=1` makes torch default to one thread in both containers (checked below). |
| 9 | "invalid file" is undefined (extra keys, a string seed, NaN). | **Fixed**: numbers are read at the keys shown; other keys, `"seed"` included, are not scored; a missing, non-number or non-finite value fails; a file that is missing or not a JSON object fails all 28. |
| 10 | The copied file's permissions are not stated; a 0600 root file would be unreadable for the unprivileged user. | **Fixed**: "`/app/reproduce.py` is made readable for that user" (the verifier sets mode 0644). |

Points the reviewer checked and found consistent with the paper and the code: the block partition
(P12 = P[:r, r:], V̄21 = V[r+1:, :r]), both constructions, the effective-block claim (the other blocks
are exactly zero in all saved checkpoints), the scale symmetry and the signed cosine of K.2, the
printed Table 1, the training setup of Section 4.1 against `default_config`, the meaning of the seed
(any N in [0, 2^31) is valid), checkpoints at K not depending on the total number of tasks, the
scale-factor definition, and the output format and harness description.
