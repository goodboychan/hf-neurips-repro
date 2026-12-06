# Task: a visitor-controlled input in the 2605.05755 workflow app, and links between our Spaces and artifacts

For a new Claude Code session started in this repo. Write every message, file and commit in English: the session
trace is published as it is. Before doing anything, read:
- `CLAUDE.md` and `README.md`;
- the workflow app in `papers/2605.05755-icrl-transformer-theory/workflow_app/`: `README.md`, `app.py`, `core.py`,
  `build_workflow.py`, `workflow.json`, `check_construction.py`, `test_app.py` and `stage_space.sh`;
- how it was built: `tasks/gr_workflow_task.md` and `tasks/workflow_construction_task.md`.

## Why

**The workflow app.** For *Best workflow app*, the org card says the judges look "mostly at the creativity and design
of the pipeline". Ours follows the rules fully: `gr.Workflow`, pinned requirements, and a "why" section the user
wrote. But visitors can only pick preset values (algorithm, seed, K, test MDP). In the strongest competing entries
(6 Dec), visitors bring their own input: an uploaded CSV in one, an uploaded image in another.

**The links.** Our Spaces, datasets and models do not link to each other in their Hub metadata, so the artifact
pages show no "Spaces using this".

## Part 1: one input the visitor controls, in the workflow app

1. **The input.** Add one input the visitor controls. It must be cheap on the free CPU Space and teach something
   about the construction.
   - **Proposed:** a perturbation slider ε for the constructed transformer. Add noise of relative size ε to P\* and
     V\* (fixed seed) and show how the update error against the classical update grows with ε. At ε = 0 the error
     is the current one, about 1e-7 of the step.
   - **Alternatives** are fine if they are better, for example a small MDP the visitor defines (states, actions,
     rewards) run through the same nodes. Choose one and say why in the README.
2. **The graph.**
   - Make it a `gr.Workflow` node, or nodes, in the existing graph.
   - Both the canvas and the app view must work.
   - The run time must stay within the Space's limits. Measure it on the Space after the upload.
3. **Tests.** Extend `test_app.py`:
   - ε = 0 gives the current numbers bit for bit;
   - the error grows with ε;
   - the node's output is the same on every run for a given seed.
4. **README.**
   - Update the pipeline table.
   - Add three lines, "what you'll see", right under the title.
   - Add a short GIF of a run on the canvas, made with headless Chromium, next to or instead of the PNG screenshot.
   - **Do not edit "Why I built this workflow".** The user wrote it, and it stays word for word.

## Part 2: metadata links (card fields only)

1. **Space cards.** For each of our Spaces, add `models:` and `datasets:` for the artifacts it uses. Edit the place
   the card is generated: each paper's `scripts/stage_space.sh`, or the card file (`hub/README.md`,
   `explainer/space_card.md`, the workflow app's `README.md`). Check each id against the paper README's artifact
   section.

   | Space | `models:` | `datasets:` |
   |---|---|---|
   | 2605.05755 and the workflow app | | `chans/transformer-icrl-table1-repro` |
   | 2508.18741 | | `chans/neurips26-repro-2508-18741` |
   | 2509.23209 and `cvicrl-explainer` | `chans/cvicrl-minigrid-seed0` | `chans/cvicrl-minigrid-table11-repro` |
   | 2605.25267 | | `chans/qbarrier-safedarkroom-repro` |
   | 2603.20103 | | `chans/fb-fourrooms-spectral-repro` |

   - The RL demo Space already has these fields.
   - Skip 2605.27946: another session handles it.
2. **The cvicrl model card** (`papers/2509.23209-cv-icrl/hub/model_card.md`, staged by `scripts/stage_hub.sh`).
   - Add a quick start of about five lines near the top: download, load, and the expected score of the short
     evaluation. Point it to the full *Load the checkpoint* section.
   - Take the numbers from the card's own placeholders and the committed results.

## Rules

- **No experiments** beyond the app's own test runs. No Modal, no GPU.
- **Files:**
  - Work only in the workflow app folder and the card sources listed in Part 2. Do not work in
    `papers/2605.27946-*`.
  - Re-read each file right before editing it: another session may commit at the same time.
  - The coordinator edits the top `README.md`.
  - Stage only your own paths (`git add <paths>`, never `git add -A`).
- **Ask the user before:**
  - every upload, listing the Spaces and repos and the files that change;
  - pushing to GitHub, listing every commit a push would send, as its own step, right before pushing.
- **Page conventions:**
  - `<base target="_blank">`;
  - the `<!-- repro-nav -->` footer and the card fields;
  - no sideways scrolling at 390 px;
  - Gradio on Spaces needs `!important` on custom CSS (SSR).
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Report

- **The new input:** what it does, with screenshots at 390 and 1366 px and of the canvas;
- the test output, and the run time on the Space;
- **The GIF.**
- **The metadata changes:** per Space and model card. Check on the live artifact pages that they now list the
  Spaces.
- **Ids:** the commits and the Space and Hub commit ids;
- anything left out, with the reason.
