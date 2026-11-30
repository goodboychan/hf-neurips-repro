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
