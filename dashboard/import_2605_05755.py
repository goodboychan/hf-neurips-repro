"""2605.05755 (transformer ICRL): the ten training runs, SARSA and actor-critic, seeds 0-4.

Sources (committed, papers/2605.05755-icrl-transformer-theory/):
- logs/train_<algo>_seed<s>.log: training loss printed every 100 updates
  ("<algo> K=<k>/5000 loss=<x>", K = 1, 101, ..., 4901, 5000; 4 significant digits as printed)
- results/ours.json, key "<algo>/seed<s>": cosine of the learned effective blocks P12 and V21 with the
  closed-form construction at K = 100, 500, 1000, 5000 (double precision, "cosine_P12"/"cosine_V21"),
  and the held-out returns of the K = 5000 checkpoint on 100 test MDPs ("heldout").

Run name: <algo>/seed<s> (algo: sarsa, ac). Step = K, the number of training updates.
Metrics: train/loss; cosine/P12, cosine/V21 (signed, as in ours.json: 4 runs converge to the negated
construction, cos = -1, which the README shows to be the same model); heldout/transformer_return,
heldout/teacher_return, heldout/oracle_return, heldout/random_return (at K = 5000).
"""

import json
import re

from common import RunSpec, Sources

PAPER = "2605.05755"
PROJECT = "2605_05755-icrl"
P = "papers/2605.05755-icrl-transformer-theory"
ALGOS = {"sarsa": "SARSA", "ac": "actor-critic"}
HELDOUT = {"tf_returns": "heldout/transformer_return", "teacher_returns": "heldout/teacher_return",
           "oracle_returns": "heldout/oracle_return", "random_returns": "heldout/random_return"}
LOSS = re.compile(r"^(\w+) K=(\d+)/(\d+) loss=(\S+)$")


def build_runs() -> list[RunSpec]:
    runs = []
    for algo in ALGOS:
        for seed in range(5):
            src = Sources()
            ours = json.load(open(src.use(f"{P}/results/ours.json")))[f"{algo}/seed{seed}"]
            log = src.use(f"{P}/logs/train_{algo}_seed{seed}.log")
            run = RunSpec(name=f"{algo}/seed{seed}", group=ALGOS[algo],
                          config={"algorithm": ALGOS[algo], "seed": seed, "paper": PAPER, **src.config()})
            n_loss = 0
            for line in open(log):
                m = LOSS.match(line.strip())
                if m:
                    assert m.group(1) == algo and m.group(3) == "5000", line
                    run.add(int(m.group(2)), "train/loss", float(m.group(4)))
                    n_loss += 1
            assert n_loss == 51, (log, n_loss)
            for k in ("100", "500", "1000", "5000"):
                run.add(int(k), "cosine/P12", ours[k]["cosine_P12"])
                run.add(int(k), "cosine/V21", ours[k]["cosine_V21"])
            for key, metric in HELDOUT.items():
                run.add(5000, metric, ours["heldout"][key])
            runs.append(run)
    return runs


if __name__ == "__main__":
    from build import main
    main([PAPER])
