# Working rules for agents in this repo

This repo is public, and agent session traces from it are published as part of the
hackathon submission. Treat every file, log, commit message and session message as public.

- Never write hostnames, IP addresses, usernames, home-directory paths, tokens, credit
  balances or anything about unrelated projects into files, logs or commit messages.
  Scrub logs before committing them.
- One folder per paper: `papers/<arxiv-id>-<slug>/`. Keep its README current: plan,
  deviations, results table and verdict.
- Each paper needs one end-to-end run script, a pinned environment and full logs
  (failed runs included).
- Pin author code to the commit listed in the paper README.
- Any reduction in scale (steps, seeds, data, tasks) goes under *Deviations*.
- Before spending Modal credits: do a local timing run, write the cost estimate in the
  paper README, and ask the user.
- The local machine is aarch64 with CUDA 13; Modal and the judges use x86. Keep scripts
  portable (no aarch64-only wheels or paths).
- Large files go to the Hugging Face Hub, not git.
- The Modal CLI is installed locally as a uv tool (`modal`) and already authenticated.
  `modal run` imports the app file in that tool's environment, so Modal app files should
  import only `modal` and the standard library at top level; everything else goes in
  the image and is imported inside the functions.

## Local GPU memory (read before any local GPU run)

The local GPU shares one ~120 GiB memory pool with the CPU and with other work on the
machine. A run that exhausts it makes the kernel OOM killer kill unrelated processes,
including agent sessions in other terminals; this has already happened once.

- CUDA allocations do not appear in process RSS and are **not** limited by cgroup caps
  (`systemd-run -p MemoryMax=...` was tested: a 6 GiB CUDA allocation passes a 3 GiB cap).
- `torch.cuda.set_per_process_memory_fraction` **does** cap them (tested: it raises
  `torch.OutOfMemoryError` in the process). Run local GPU jobs through
  `tools/gpu_cap.py --gb <N>` (start with N <= 40) so author code stays unmodified.
- Launch long jobs in their own unit, not in the agent's terminal, so a kill stays inside
  that unit: `systemd-run --user --unit=<paper>-<name> --same-dir --collect ...`.
- Check `free -g` before and during a run; stop the run if available memory drops below
  20 GiB. Keep DataLoader workers and parallel environment processes modest.
- Configurations sized for 80 GB data-center GPUs belong on Modal, not on the local GPU.

## Starting a paper (Claude Code papers)

1. Read `README.md` (Next) and the paper's README: claim, falsification rule, pinned
   author commit, plan.
2. Clone the author code at the pinned commit into `papers/<id>-<slug>/external/`
   (gitignored) and read it before planning; look for saved results that would be
   re-read instead of retrained.
3. Set up a pinned environment for the paper (`env/`), then do one short timing run
   locally and write the measured time and a cost estimate into the paper README.
4. Ask the user before long local runs and before any Modal spending.
5. Keep the paper README current (plan checkboxes, deviations, results, verdict) and
   commit as you go.
