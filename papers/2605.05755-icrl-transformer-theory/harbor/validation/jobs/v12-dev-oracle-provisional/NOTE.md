# v12-dev-oracle-provisional (first Harbor dry run of task 1.2, failed)

2026-12-04, local Docker (linux/arm64), oracle agent, with a provisional `tests/reference.json` (arm64 values of
the first two candidate seeds, before the seed selection). The agent phase ran (the seed-3 self-check matched the
1.1 reference within 7.0e-8 / 2.4e-6), then the verifier failed: `bash: line 1: /tests/test.sh: No such file or
directory`, and Harbor raised `RewardFileNotFoundError`. Cause: when `tests/` has a Dockerfile, Harbor 0.27.0
builds the verifier image from `tests/` and does not upload the tests; the 1.2 verifier image did not copy them.
Fixed before the next run (design_v1.2.md, *Changes*, item 1). The job folder was deleted when the dry run was
restarted; only Harbor's console output (`console.log`) is kept. The second dry run is `v12-dev-oracle-provisional2`.
