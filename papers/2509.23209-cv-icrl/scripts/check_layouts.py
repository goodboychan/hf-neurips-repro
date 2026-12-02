"""How the evaluator's environments lay out the maze: one layout per stream, kept across episodes.

The vendored MiniGrid (external/CV-ICRL/Minigrid, minigrid_env.py: fix_seed) reuses the seed of the first
reset(seed=...) at every later reset, so each stream replays one layout in every episode. This builds the
environments exactly as eval_cv_minigrid.py does (factory reset(seed), DummyVecEnv, envs.seed(0), envs.reset()),
plays random actions until every stream has ended five episodes, and reports per task whether each stream kept its
layout and how many distinct layouts the 20 seeds give.
Run from external/CV-ICRL with it on PYTHONPATH: python ../../scripts/check_layouts.py
"""
import json

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3.common.vec_env import DummyVecEnv


def key(e):
    u = e.unwrapped
    return u.grid.encode().tobytes() + bytes(u.agent_pos) + bytes([u.agent_dir])


out = {}
for env_id in ("MiniGrid-SimpleCrossingS9N3-v0", "MiniGrid-BlockedUnlockPickup-v0"):
    def make(seed):
        def f():
            e = ImgObsWrapper(gym.make(env_id)); e.reset(seed=seed); return e
        return f
    envs = DummyVecEnv([make(s) for s in range(20)]); envs.seed(0); envs.reset()
    seen = [[key(e)] for e in envs.envs]
    rng = np.random.default_rng(0)
    while min(len(s) for s in seen) < 6:
        _, _, done, _ = envs.step(rng.integers(0, 7, 20))
        for i in np.flatnonzero(done):
            seen[i].append(key(envs.envs[i]))
    firsts = [s[0] for s in seen]
    ids = {k: n for n, k in enumerate(dict.fromkeys(firsts))}
    out[env_id] = {"every_stream_keeps_its_layout": all(len(set(s)) == 1 for s in seen),
                   "resets_checked_per_stream_min": min(len(s) for s in seen) - 1,
                   "distinct_layouts_among_seeds_0_19": len(ids), "layout_id_by_seed": [ids[k] for k in firsts]}
    envs.close()
print(json.dumps(out, indent=1))
