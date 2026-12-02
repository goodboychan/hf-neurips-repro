"""Pictures for the explainer: the start of each task, and short clips of one rollout under normal and zero.

The rollout is a separate, illustrative CPU run (one stream, environment seed 0, torch seed 0) with the
evaluator's own pieces (History, ScalarWritebackState, the same model call and categorical sampling as
eval_cv_minigrid.py). It is NOT one of the 20 evaluated streams: those ran in a batch of 20 on the GPU with
a shared random generator, so their sampled actions cannot be replayed one stream at a time. No number on the
page comes from this rollout. The clip shows the first episode that starts at or after step --from-step
(rule fixed here, so the episode is not hand-picked).
Run from the author checkout (external/CV-ICRL) with it on PYTHONPATH:
  python ../../scripts/render_episodes.py --checkpoint CK --env ENV --condition normal --out-gif X.gif
  python ../../scripts/render_episodes.py --env ENV --start-png X.png       (first frame only, no model)
"""
import argparse
import json
import time

import gymnasium as gym
import minigrid  # noqa: F401  (environment registration)
import numpy as np
import torch
from minigrid.wrappers import ImgObsWrapper
from PIL import Image

from e1_minigrid_diagnostics import ScalarWritebackState
from eval_cv_minigrid import History, preprocess
from nets.net import MinigridMultiheadTransformer


def frame(env, tile):
    return Image.fromarray(env.unwrapped.get_frame(highlight=True, tile_size=tile))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--condition", choices=["normal", "zero"], default="normal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-seed", type=int, default=0)
    ap.add_argument("--from-step", type=int, default=1000)
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--tile", type=int, default=24)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-gif")
    ap.add_argument("--start-png")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    env = ImgObsWrapper(gym.make(a.env))
    obs, _ = env.reset(seed=a.seed)
    if a.start_png:
        frame(env, a.tile).save(a.start_png, optimize=True)
        if not a.out_gif:
            return
    t0 = time.time()
    np.random.seed(a.torch_seed); torch.manual_seed(a.torch_seed)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    model = MinigridMultiheadTransformer(ck["model_config"])
    model.load_state_dict(ck["model_state_dict"], strict=True); model.eval()
    hist = History(ck["model_config"]["horizon"], preprocess(obs))
    wb = ScalarWritebackState(a.condition, 100000)
    frames, recording, done_recording, ep_start, ep_ret, rec_start = [], False, False, 0, None, None
    step = 0
    while not done_recording:
        if not recording and step >= a.from_step and step == ep_start:
            recording, rec_start = True, step
        if recording:
            frames.append(frame(env, a.tile))
        arr = hist.as_arrays(step, "cv")
        batch = {k: torch.from_numpy(arr[k][None]) for k in ("context_states", "context_actions", "context_rewards")}
        with torch.no_grad():
            logits, values = model(batch)
            action = int(torch.multinomial(torch.softmax(logits[:, -1], -1), 1).item())
        obs, reward, term, trunc, _ = env.step(action)
        _, token = wb.update(float(values[0, -1, 0].item()), step)
        if term or trunc:
            if recording:
                frames.append(frame(env, a.tile))
                ep_ret, done_recording = float(reward), True
            obs, _ = env.reset()
            ep_start = step + 1
        hist.add(preprocess(obs), action, token, step)
        step += 1
        if recording and len(frames) >= a.max_frames:
            done_recording = True
    # hold the last frame for a second before the loop restarts
    frames += [frames[-1]] * a.fps
    frames[0].save(a.out_gif, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0,
                   optimize=True)
    print(json.dumps({"env": a.env, "condition": a.condition, "steps_run": step, "episode_start": rec_start, "frames": len(frames), "episode_return": ep_ret,
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
