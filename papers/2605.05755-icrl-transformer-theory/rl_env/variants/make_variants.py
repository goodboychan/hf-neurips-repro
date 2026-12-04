"""Variants of the construction task and their training / held-out split (design.md, section 2).

    python3 rl_env/variants/make_variants.py            # writes rl_env/variants/variants.jsonl

Deterministic: random.Random(SEED) draws variants one after another; each is classified by two rules fixed in the
design before any model was run, and kept until the training set has 1,024 variants and the held-out set 256:

  - its block order (ignoring aux) is held-out if int(sha256(algorithm + ":" + ",".join(order)), 16) % 4 == 0, and
    the paper's own two orders are always held-out;
  - its dimensions are held-out if SARSA d % 5 == 1, or actor-critic (d + m) % 5 == 0;
  - training: neither held-out; held-out: both held-out; one of each: dropped.

Then the paper's own two settings are added to the held-out set (ids paper-sarsa, paper-ac). The first 64 training
variants are the calibration set of step 3 (field "calibration"). Every variant gets a hidden seed for the
verifier's prompts. Output: one JSON object per line with id, split, calibration, seed and spec (the file the
agent's program receives; it holds no seed).
"""

import hashlib
import json
import random
from pathlib import Path

SEED = 20261205
N_TRAIN, N_HELDOUT, N_CALIBRATION = 1024, 256, 64
CORE = {"sarsa": ("x", "xn", "r", "one", "w"), "actor-critic": ("x", "xn", "r", "g", "one", "lam", "w")}
PAPER_ORDER = CORE   # the paper's own layout is the order above (Section 3 of the paper; protocol.TrajectoryPrompt)
ALPHAS = (0.05, 0.1, 0.2, 0.25, 0.4, 0.5)
BETAS = (0.1, 0.3, 0.5, 0.8, 1.0)
GAMMAS = (0.5, 0.9, 0.95, 0.99)
NS = (5, 10, 20, 40)
OUT = Path(__file__).resolve().parent / "variants.jsonl"


def order_heldout(algorithm, order):
    core = [b for b in order if b != "aux"]
    if tuple(core) == PAPER_ORDER[algorithm]:
        return True
    digest = hashlib.sha256((algorithm + ":" + ",".join(core)).encode()).hexdigest()
    return int(digest, 16) % 4 == 0


def dims_heldout(algorithm, d, m):
    return d % 5 == 1 if algorithm == "sarsa" else (d + m) % 5 == 0


def make_spec(algorithm, d, m, n, order, aux, alpha, beta, gamma, next_features, normalization):
    sizes = {"x": d, "xn": d, "r": 1, "g": m, "one": 1, "lam": m, "w": d, "aux": aux}
    blocks, cursor = [], 0
    for name in order:
        blocks.append({"name": name, "start": cursor, "stop": cursor + sizes[name]})
        cursor += sizes[name]
    spec = {"algorithm": algorithm, "d": d, "m": m, "n": n, "D": cursor, "alpha": alpha}
    if algorithm == "actor-critic":
        spec["beta"] = beta
    spec.update(gamma=gamma, next_features=next_features, normalization=normalization, blocks=blocks)
    return spec


def draw(rng):
    algorithm = rng.choice(("sarsa", "actor-critic"))
    if algorithm == "sarsa":
        d, m = rng.randint(2, 40), 0
    else:
        d, m = rng.randint(2, 16), rng.randint(2, 40)
    order = list(CORE[algorithm])
    rng.shuffle(order)
    aux = 0
    if rng.random() < 0.5:
        aux = rng.randint(1, 3)
        order.insert(rng.randint(0, len(order)), "aux")
    alpha = rng.choice(ALPHAS)
    beta = rng.choice(BETAS) if algorithm == "actor-critic" else None
    next_features = rng.choice(("discounted", "raw"))
    gamma = rng.choice(GAMMAS)
    normalization = "sum" if rng.random() < 0.3 else "mean"
    n = rng.choice(NS)
    return algorithm, d, m, order, make_spec(algorithm, d, m, n, order, aux, alpha, beta, gamma, next_features,
                                             normalization)


def main():
    rng = random.Random(SEED)
    train, heldout, seen = [], [], set()
    draws = dropped = 0
    while len(train) < N_TRAIN or len(heldout) < N_HELDOUT:
        algorithm, d, m, order, spec = draw(rng)
        seed = rng.randrange(10**9, 2**63)
        draws += 1
        key = json.dumps(spec, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        o, dm = order_heldout(algorithm, order), dims_heldout(algorithm, d, m)
        if o and dm:
            if len(heldout) < N_HELDOUT:
                heldout.append((spec, seed))
        elif not o and not dm:
            if len(train) < N_TRAIN:
                train.append((spec, seed))
        else:
            dropped += 1
    paper = [("paper-sarsa", make_spec("sarsa", 36, 0, 20, list(PAPER_ORDER["sarsa"]), 0, 0.2, None, 0.5,
                                       "discounted", "mean")),
             ("paper-ac", make_spec("actor-critic", 9, 36, 20, list(PAPER_ORDER["actor-critic"]), 0, 0.2, 0.8, 0.5,
                                    "discounted", "mean"))]
    rows = []
    for i, (spec, seed) in enumerate(train):
        rows.append({"id": f"t{i + 1:04d}", "split": "train", "calibration": i < N_CALIBRATION, "seed": seed,
                     "spec": spec})
    for i, (spec, seed) in enumerate(heldout):
        rows.append({"id": f"h{i + 1:03d}", "split": "heldout", "calibration": False, "seed": seed, "spec": spec})
    for vid, spec in paper:
        rows.append({"id": vid, "split": "heldout", "calibration": False, "seed": rng.randrange(10**9, 2**63),
                     "spec": spec})
    with OUT.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{draws} draws: {len(train)} training, {len(heldout)} held-out (+2 paper), {dropped} dropped "
          f"(one rule held-out, the other not); wrote {OUT.name}")


if __name__ == "__main__":
    main()
