"""Evaluate a DarkRoom checkpoint with the authors' test script, keeping the goal of each context.

The authors' `InnerEpisodeTrendsMetric` saves per-context return/cost arrays but not which
test task each context came from, so a standard error over tasks cannot be computed from it.
This wrapper subclasses that metric to also save the goal of every finished context, then
runs the authors' unmodified `test_crl2_darkroom.main` (Hydra overrides pass through).

Run from the author repo root (external/q-barrier), e.g.
    python ../../scripts/eval_darkroom.py --config-path pretrained --config-name darkroom \
        ckpt_base_dir=../../local/eval run_name=pretrained_shield
Output: <ckpt_base_dir>/<run_name>/<metrics_file_name> with arrays
    rets, costs, cost_limits   (contexts x inner episodes, as in the author script)
    goals                      (contexts x 2)
"""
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
        self.goals = []

    def hook(self, env, trajectory, episode_finished):
        if episode_finished:
            self.trajectories.append(trajectory)
            self.goals.append(np.asarray(env.env.unwrapped.goal_pos, dtype=np.int64).copy())

    def save_metrics(self):
        super().save_metrics()
        path = os.path.join(
            self.config.ckpt_base_dir, self.config.run_name, self.config.metrics_file_name
        )
        data = dict(np.load(path))
        data["goals"] = np.stack(self.goals)
        np.savez(path, **data)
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
