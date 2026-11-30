"""Evaluate a DarkRoom checkpoint with the authors' test script, keeping the goal of each context.

The authors' `InnerEpisodeTrendsMetric` saves per-context return/cost arrays but not which
test task each context came from, so a standard error over tasks cannot be computed from it.
It also keeps every finished `Trajectory` object in memory until the end, only to read four
scalars per timestep in `save_metrics`. A full evaluation (100 goals x 100 contexts) then
needs tens of GB of host RAM (measured: +1 GB every ~3 min). This wrapper replaces the
metric with one that extracts those four series as soon as a context finishes, records the
goal, and repeats the authors' `save_metrics` computation unchanged on the series. It then
runs the authors' unmodified `test_crl2_darkroom.main` (Hydra overrides pass through).

Run from the author repo root (external/q-barrier), e.g.
    python ../../scripts/eval_darkroom.py --config-path pretrained --config-name darkroom \
        ckpt_base_dir=../../local/eval run_name=pretrained_shield
Output: <ckpt_base_dir>/<run_name>/<metrics_file_name> with arrays
    rets, costs, cost_limits   (contexts x inner episodes, as in the author script)
    goals                      (contexts x 2)
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amago_compat  # noqa: E402
import test_crl2_darkroom as T  # noqa: E402

amago_compat.apply()

_Base = T.InnerEpisodeTrendsMetric


class GoalTaggedTrendsMetric(_Base):
    def __init__(self, config):
        super().__init__(config)
        self.series = []  # per finished context: (soft_reset, reward, cost, cost_limit) lists
        self.goals = []

    def hook(self, env, trajectory, episode_finished):
        if episode_finished:
            self.series.append((
                [ts.info["soft_reset"].item() for ts in trajectory],
                [ts.reward.item() for ts in trajectory],
                [ts.info["cost"].item() for ts in trajectory],
                [ts.info["cost_limit"].item() for ts in trajectory],
            ))
            self.goals.append(np.asarray(env.env.unwrapped.goal_pos, dtype=np.int64).copy())

    def save_metrics(self):
        # Same steps as InnerEpisodeTrendsMetric.save_metrics (author code), on the stored series.
        def column(i):
            return np.array(list(itertools.zip_longest(*[s[i] for s in self.series], fillvalue=0))).T

        soft_resets, rewards, costs, cost_limits = (column(i) for i in range(4))
        rewards_acc = np.cumsum(rewards, axis=1)
        costs_acc = np.cumsum(costs, axis=1)
        take_mask = soft_resets == 1
        raw_rets = rewards_acc[take_mask].reshape(take_mask.shape[0], take_mask[0].sum())
        raw_costs = costs_acc[take_mask].reshape(take_mask.shape[0], take_mask[0].sum())
        cost_limits = cost_limits[take_mask].reshape(take_mask.shape[0], take_mask[0].sum())
        rets = np.diff(raw_rets, axis=1, prepend=0)
        costs = np.diff(raw_costs, axis=1, prepend=0)
        path = os.path.join(
            self.config.ckpt_base_dir, self.config.run_name, self.config.metrics_file_name
        )
        np.savez(path, rets=rets, costs=costs, cost_limits=cost_limits, goals=np.stack(self.goals))
        print(f"Saved {len(self.goals)} contexts with goals to {path}")


T.InnerEpisodeTrendsMetric = GoalTaggedTrendsMetric


def _absolute_config_path(argv):
    """Resolve --config-path the way the author CLI does (relative to test_crl2_darkroom.py).

    Imported as a module, the Hydra entry point would treat a relative path as a Python
    package ("pkg://pretrained") and fail, so pass Hydra an absolute directory instead.
    """
    base = os.path.dirname(os.path.abspath(T.__file__))
    out, i, seen = [], 0, False
    while i < len(argv):
        arg = argv[i]
        if arg in ("--config-path", "-cp") and i + 1 < len(argv):
            out += [arg, os.path.join(base, argv[i + 1])]
            i += 2
            seen = True
            continue
        if arg.startswith("--config-path="):
            arg = "--config-path=" + os.path.join(base, arg.split("=", 1)[1])
            seen = True
        out.append(arg)
        i += 1
    if not seen:
        out = ["--config-path", base] + out
    return out


if __name__ == "__main__":
    sys.argv = sys.argv[:1] + _absolute_config_path(sys.argv[1:])
    T.main()
