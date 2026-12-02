"""Run the authors' train_cv_minigrid.py with MiniGrid observations kept as uint8 in RAM.

The author loader (dataset.MinigridDataset) converts the whole observation array of a task file
to float32 when it loads: about 40 GB resident and about 60 GB at peak per task. This wrapper
replaces only that class, inside the train_cv_minigrid module, with a subclass that keeps the
observations as a uint8 tensor (about 10 GB) and converts each sample to float32 in __getitem__.
uint8 -> float32 is exact, so every batch the model sees has the same values; actions and rewards
are converted once, exactly as dataset.convert_to_tensor does. No RNG is used here, so the shuffle
order, the model initialisation and the training loop are those of the author trainer.
scripts/compare_loaders.py checks this on a short run (logs/parity/).

Usage (from external/CV-ICRL, with it on PYTHONPATH):
    python ../../scripts/train_uint8.py <train_cv_minigrid.py arguments>
"""
import pickle
import sys

import numpy as np
import torch

import train_cv_minigrid
from dataset import MinigridDataset


class Uint8MinigridDataset(MinigridDataset):
    """dataset.MinigridDataset for the code path train_cv_minigrid uses, with uint8 states."""

    def __init__(self, path, config, mode="ad", include=(), reward_mode=None, use_reward=True):
        if isinstance(path, list) or mode != "ad" or include or reward_mode is not None or not use_reward:
            raise NotImplementedError("only the train_cv_minigrid code path is supported")
        assert config["store_gpu"] is False
        self.shuffle = config["shuffle"]
        self.horizon = config["horizon"]
        self.store_gpu = False
        self.config = config
        self.reward_mode = None
        self.include = []
        self.mode = mode
        with open(path, "rb") as f:
            traj = pickle.load(f)
        states, actions, rewards = traj["observations"], traj["actions"], traj["rewards"]
        del traj
        if states.dtype != np.uint8:
            raise TypeError(f"expected uint8 observations, got {states.dtype}")
        if len(rewards.shape) < 3:
            rewards = rewards[:, :, None]
        if len(actions.shape) < 3:
            actions = actions[:, :, None]
        self.dataset = {
            "context_states": torch.from_numpy(np.ascontiguousarray(states)),
            # identical to dataset.convert_to_tensor(x, store_gpu=False)
            "context_actions": torch.tensor(np.asarray(actions)).float(),
            "context_rewards": torch.tensor(np.asarray(rewards)).float(),
        }

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["context_states"] = item["context_states"].float()
        return item


if __name__ == "__main__":
    train_cv_minigrid.MinigridDataset = Uint8MinigridDataset
    train_cv_minigrid.main(sys.argv[1:])
