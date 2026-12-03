"""2605.25267 (Q-Barrier): validation return during the two seed-42 trainings on Modal.

Sources (committed, papers/2605.25267-q-barrier-safe-icrl/):
- logs/train_scared_seed42_modal.log, logs/train_shield_seed42_modal.log. The first line holds the
  training command ("### start <time> .../train_darkroom.py use_shield=<bool> seed=<s> epochs=<n> ...").
  AMAGO validates at the start of every 10th epoch on 10 validation goals and prints
  "Average Return : <x>" (mean raw return per 1,500-step context). The README section "Validation return
  during training (from the training logs)" extracts the same 13 values with grep; this importer keeps
  them at full printed precision. Cost is not printed during training, so it is not in the dashboard.

Run name: <method>/seed42. Step = epoch at whose start the validation ran (10, 20, ..., 130; the weights
after 9, 19, ..., 129 training epochs), as in the README table. Metric: val/average_return.
"""

import re

from common import RunSpec, Sources

PAPER = "2605.25267"
PROJECT = "2605_25267-qbarrier"
P = "papers/2605.25267-q-barrier-safe-icrl"
LOGS = {"SCARED": f"{P}/logs/train_scared_seed42_modal.log",
        "SCARED+Q-Barrier": f"{P}/logs/train_shield_seed42_modal.log"}
HEADER = re.compile(r"^### start (\S+) \S+ use_shield=(true|false) seed=(\d+) epochs=(\d+) ")
VALUE = re.compile(rb"Average Return : ([0-9.]+)")


def build_runs() -> list[RunSpec]:
    runs = []
    for method, rel in LOGS.items():
        src = Sources()
        path = src.use(rel)
        head = open(path, errors="replace").readline()
        _, shield, seed, epochs = HEADER.match(head).groups()
        assert (shield == "true") == (method == "SCARED+Q-Barrier"), (method, shield)
        values = VALUE.findall(path.read_bytes())
        assert len(values) == int(epochs) // 10, (rel, len(values))
        run = RunSpec(name=f"{method}/seed{seed}", group=method,
                      config={"method": method, "use_shield": shield == "true", "seed": int(seed),
                              "epochs_trained": int(epochs), "paper": PAPER, **src.config()})
        for i, v in enumerate(values):
            run.add(10 * (i + 1), "val/average_return", float(v))
        runs.append(run)
    return runs


if __name__ == "__main__":
    from build import main
    main([PAPER])
