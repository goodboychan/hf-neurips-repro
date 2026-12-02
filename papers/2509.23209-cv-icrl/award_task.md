# Task: CV-ICRL award entries (open checkpoints, explainer Space)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, this folder's `README.md` (results,
token-state checks, verdict and limits) and this file before doing anything. Write every message, file and
commit in English: the session trace is published as it is.

The reproduction is finished: verified for our own seed-0 checkpoint. This task builds two award entries on
it, in this order:

- **A. Open artifact**: the first public CV-ICRL checkpoints, as a model repo. The authors release none.
- **B. Best explainer**: "a visualization or interactive Space that explains the paper to a general
  audience".

## Rules

- Do not change results, the decision rule or the verdict. Every number on a page or card must come from
  the committed result files (`results/seed0/summary.json`, `results/eval/seed0/`).
- CPU only: another job uses the local GPU and needs CPU cores, so keep this work to about 4 threads
  (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `torch.set_num_threads`). Follow the memory rules in `CLAUDE.md`.
- Ask the user before creating a model repo or a Space, before uploading, and before pushing to GitHub.
  Commit as you go (this folder only).
- Do not publish this session's trace and do not build tools to export or rewrite it.

## A. Open checkpoints (model repo)

Suggested name `chans/cvicrl-minigrid-seed0`; ask the user.

1. **Files.** Put in the two epoch-15 checkpoints, the same files with the same SHA-256 as in the dataset
   `chans/cvicrl-minigrid-table11-repro`, together with `SHA256SUMS`.
2. **Model card.** Cover these points:
   - what the checkpoints are: ours, trained with the authors' release trainer on their released histories;
     not the authors' weights;
   - the training data and settings;
   - the Table 11 results per arm next to the paper's values, also as `model-index` metadata;
   - how to load and evaluate them with the authors' evaluator at the pinned commit (exact commands);
   - the uint8 loader, an option that lets retraining use less RAM;
   - limits: one training seed, and the written token goes above the training range;
   - links to the paper (arXiv 2509.23209), the submission Space, the dataset and the GitHub folder.
3. **License.** The training data (`bluixe/CV-ICRL`) is CC-BY-4.0. The author code repository has no license
   file.
   - Release the weights under CC-BY-4.0, with attribution to the paper and the dataset.
   - Do not copy author code into the model repo; link to the pinned commit instead.
   - Our own scripts can be linked from GitHub.
4. **Test the card.**
   - Run the loading snippet and a short evaluation on CPU from the local copies (for example 2 streams,
     200 steps) in a fresh temporary folder, following the card word for word.
   - Write the CPU time into the card.
5. **Publish and link.** Ask, then create and upload. Link the repo from the dataset card, the submission
   Space and `README.md` (Artifacts).

## B. Explainer Space

Make it a separate Space, so that the submission Space stays as it is judged. Suggested name
`chans/cvicrl-explainer`; ask the user. The audience has no background in reinforcement learning.

1. **Story.** A suggestion; adapt it as needed.
   1. An agent in a small grid world has to find the goal in a maze it has never seen. It learns while it
      plays, from its own history in its context: in-context RL, with no weight updates.
   2. The CV-ICRL idea: besides what it sees, does and gets, the model reads a "context value" token, its own
      running estimate of how well it can do, written back as the running maximum of its critic's prediction.
   3. The experiment (Table 11): what happens if we tamper with that token, setting it to zero or freezing
      it at the first guess? This part is interactive. The reader picks a task, an arm (normal, zero, frozen,
      frozen_final) and a stream, and sees the token and the episode returns over 8,000 steps, next to the
      mean over the 20 streams.
   4. The result: returns collapse (about 0.94 to 0.08 or 0.29). Show our numbers next to the paper's.
   5. What we found on top: holding a high token from step 0 (frozen_final) works as well as normal
      write-back. What matters is the token's level, and the token ends above every value in the training
      data.
   6. Honest limits: this is our checkpoint, not the authors', and there is one training seed.
2. **Data.** Build the page data with a script in `scripts/`, from the committed per-stream JSON and the
   trace `.npz` files (`local/eval/seed0/`, also in the Hub dataset). Downsample, for example to every 10th
   step, and keep the page data under about 2 MB. A script check confirms that every number shown on the
   page equals `summary.json`.
3. **Optional, only if cheap on CPU.** Short rendered episodes, such as frames or a GIF, of one stream under
   normal and zero. Time it first and skip it if it would take more than about 30 minutes.
4. **Build.**
   - A static Space (`sdk: static`) in plain HTML and JS.
   - At most one charting library, from a CDN at a pinned version; no other external calls and no tracking.
   - It must work at phone width and in light and dark mode.
   - Use the dataviz skill for the charts.
   - Check it locally (`python -m http.server`) before asking to publish.
5. **Publish and link.** Ask, then create and upload with `HfApi().upload_folder`. Link the explainer from the
   submission Space and `README.md`.
