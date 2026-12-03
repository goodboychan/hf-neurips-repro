"""2509.23209 (CV-ICRL): training of the seed-0 checkpoint and the evaluation streams.

Sources (committed, papers/2509.23209-cv-icrl/):
- results/train/seed0/<env>/metrics.json: per-epoch loss per token (train, and the in-sample
  validation stand-in), epochs 1-15; settings from run_manifest.json in the same folder.
- results/eval/seed0/<env>/<arm file>.json: the release evaluator's output, 20 streams (environment
  seeds 0-19) of 8,000 steps each; "per_stream"[i]["episode_returns"] are the returns of the completed
  episodes of stream i, in order. Arm files: normal.json, zero.json, frozen.json (Table 11, torch seed 0),
  normal_ts1.json / normal_ts2.json (normal arm, torch seeds 1 and 2) and frozen_final.json (our
  exploratory control, not in the paper).

Runs:
- train/<task>: steps = epoch (1-15); metrics train/loss_per_token, train/val_loss_per_token.
- eval/<task>/<arm>/ts<torch seed>/stream<ii>: step = index of the completed episode in the stream
  (0-based); metric eval/episode_return. Per-stream AER is the mean of these values.
"""

import json

from common import RunSpec, Sources

PAPER = "2509.23209"
PROJECT = "2509_23209-cvicrl"
P = "papers/2509.23209-cv-icrl"
TASKS = {"MiniGrid-SimpleCrossingS9N3-v0": "SimpleCrossingS9N3",
         "MiniGrid-BlockedUnlockPickup-v0": "BlockedUnlockPickup"}
ARM_FILES = {  # file stem -> (arm label, in Table 11)
    "normal": ("normal", True), "zero": ("zero", True), "frozen": ("frozen", True),
    "normal_ts1": ("normal", False), "normal_ts2": ("normal", False),
    "frozen_final": ("frozen_final", False),
}


def build_runs() -> list[RunSpec]:
    runs = []
    for env, task in TASKS.items():
        src = Sources()
        metrics = json.load(open(src.use(f"{P}/results/train/seed0/{env}/metrics.json")))
        args = json.load(open(src.use(f"{P}/results/train/seed0/{env}/run_manifest.json")))["args"]
        assert args["env"] == env and len(metrics) == args["num_epochs"]
        run = RunSpec(name=f"train/{task}", group="train",
                      config={"kind": "train", "task": task, "seed": args["seed"],
                              "epochs": args["num_epochs"], "batch_size": args["batch_size"],
                              "lr": args["lr"], "paper": PAPER, **src.config()})
        for row in metrics:
            run.add(row["epoch"], "train/loss_per_token", row["train_loss_per_token"])
            run.add(row["epoch"], "train/val_loss_per_token", row["val_loss_per_token"])
        runs.append(run)

    for env, task in TASKS.items():
        for stem, (arm, in_table11) in ARM_FILES.items():
            src = Sources()
            data = json.load(open(src.use(f"{P}/results/eval/seed0/{env}/{stem}.json")))
            a = data["args"]
            assert a["eval_env"] == env and a["num_envs"] == len(data["per_stream"]) == 20
            ts = int(a["torch_seed"])
            for s in data["per_stream"]:
                i = int(s["stream_index"])
                run = RunSpec(name=f"eval/{task}/{arm}/ts{ts}/stream{i:02d}", group=f"eval/{task}/{arm}/ts{ts}",
                              config={"kind": "eval", "task": task, "arm": arm, "torch_seed": ts,
                                      "stream": i, "env_seed": int(s["seed"]), "in_table11": in_table11,
                                      "checkpoint": f"epoch 15, sha256 {data['checkpoint_sha256'][:12]}",
                                      "paper": PAPER, **src.config()})
                assert len(s["episode_returns"]) == s["episodes"]
                for j, ret in enumerate(s["episode_returns"]):
                    run.add(j, "eval/episode_return", ret)
                runs.append(run)
    return runs


if __name__ == "__main__":
    from build import main
    main([PAPER])
