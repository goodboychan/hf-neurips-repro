"""Prompts from the authors' own protocol for the two paper variants, and checks of the verifier against the authors.

    python rl_env/variants/paper_prompts.py        # needs torch (rl_env/env/requirements-build.txt)

For paper-sarsa and paper-ac (variants.jsonl): 32 prompts each from protocol.TrajectoryPrompt on random MDPs drawn by
protocol.TaskSampler with train.default_config("sarsa" / "ac"), at a random number (0-19) of in-context updates made
with model.teacher_update, as in the authors' training loop. Seeds come from the variant's hidden seed. Written to
rl_env/variants/paper_prompts/<id>.npy (float32, the authors' dtype); the verifier appends them to its 64 generic
prompts for these two variants.

Checks (printed; the script fails if one does not hold):
  1. verifier_core.classical_update equals the authors' teacher_update (float64) on every prompt, to 1e-12;
  2. verifier_core.forward with the authors' theoretical_matrices equals the authors' Transformer.forward (float64
     weights and prompt) on every prompt, to 1e-12;
  3. the oracle (solution/oracle.py) equals theoretical_matrices (built in float64) entry for entry on the
     paper's layout;
  4. every block's step is above the verifier's MIN_STEP rule.

Author code: ../workflow_app/author_code (commit e9ad857a9603f89f69fa47a40bae45d4cc4757db, MIT licence, Copyright
(c) 2026 Haodong Liang), imported read-only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RL_ENV = HERE.parent
AUTHOR = RL_ENV.parent / "workflow_app" / "author_code"
sys.path[:0] = [str(AUTHOR), str(RL_ENV / "core"), str(RL_ENV / "solution")]

import verifier_core as vc  # noqa: E402
import oracle  # noqa: E402
from model import Transformer, teacher_update, theoretical_matrices  # noqa: E402
from protocol import TaskSampler, TrajectoryPrompt  # noqa: E402
from train import default_config  # noqa: E402

COUNT = 32
OUT = HERE / "paper_prompts"


def build(row):
    spec = row["spec"]
    experiment = "sarsa" if spec["algorithm"] == "sarsa" else "ac"
    config = default_config(experiment)
    assert (config["d"], config["m"], config["window"], config["alpha"]) == (spec["d"], spec["m"], spec["n"],
                                                                              spec["alpha"])
    assert spec["algorithm"] == "sarsa" or config["beta"] == spec["beta"]
    rng = np.random.default_rng(row["seed"])
    torch.manual_seed(int(rng.integers(2**31)))
    sampler = TaskSampler(config, seed=int(rng.integers(2**31)))
    prompts = []
    while len(prompts) < COUNT:
        task = sampler.draw()
        prompt = TrajectoryPrompt(task, config, sampler.rng)
        for _ in range(int(rng.integers(20))):
            prompt.step(teacher_update(prompt.teacher_H, config["algorithm"], config["d"], config["m"],
                                       config["alpha"], config["beta"]))
        H = prompt.teacher_H.numpy().astype(np.float32)
        update = vc.classical_update(spec, H.astype(np.float64))
        if all(np.linalg.norm(y - t) >= vc.MIN_STEP * max(1.0, np.linalg.norm(t)) for t, y in update.values()):
            prompts.append(H)
    return config, np.stack(prompts)


def check(spec, config, prompts):
    algo, d, m, alpha, beta = config["algorithm"], config["d"], config["m"], config["alpha"], config["beta"]
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)   # built in float64, as workflow_app/check_construction.py does
    try:
        P, V = theoretical_matrices(algo, d, m, alpha, beta)
    finally:
        torch.set_default_dtype(previous)
    P64, V64 = P.double(), V.double()
    model = Transformer(algo, d, m).double()
    with torch.no_grad():
        model.P[0].copy_(P64)
        model.V[0].copy_(V64)
    worst_update = worst_forward = 0.0
    for H in prompts.astype(np.float64):
        Ht = torch.from_numpy(H)
        teacher = teacher_update(Ht, algo, d, m, alpha, beta).numpy()
        ours = vc.classical_update(spec, H)
        mine = np.concatenate([ours[b][1] for b in vc.parameter_blocks(spec)])
        worst_update = max(worst_update, float(np.abs(mine - teacher).max()))
        with torch.no_grad():
            theirs = model(Ht).numpy()
        worst_forward = max(worst_forward, float(np.abs(vc.forward(P64.numpy(), V64.numpy(), H) - theirs).max()))
    Po, Vo = oracle.construct(spec)
    same_matrices = np.array_equal(Po, P64.numpy()) and np.array_equal(Vo, V64.numpy())
    return worst_update, worst_forward, same_matrices


def main():
    rows = {r["id"]: r for r in map(json.loads, (HERE / "variants.jsonl").read_text().splitlines())}
    OUT.mkdir(exist_ok=True)
    ok = True
    for vid in ("paper-sarsa", "paper-ac"):
        row = rows[vid]
        config, prompts = build(row)
        np.save(OUT / f"{vid}.npy", prompts)
        worst_update, worst_forward, same = check(row["spec"], config, prompts)
        result = vc.score_matrices(row["spec"], *oracle.construct(row["spec"]), prompts.astype(np.float64))
        # check 4: the redraw rule of verifier_core.sample_prompts, applied to these prompts (they are not redrawn)
        min_step = min(np.linalg.norm(y - theta) / max(1.0, np.linalg.norm(theta))
                       for H in prompts.astype(np.float64)
                       for theta, y in vc.classical_update(row["spec"], H).values())
        print(f"{vid}: {len(prompts)} prompts {prompts.shape[1:]} -> {OUT.name}/{vid}.npy; classical_update vs "
              f"teacher_update max |diff| {worst_update:.1e}; forward vs Transformer.forward {worst_forward:.1e}; "
              f"oracle == theoretical_matrices: {same}; oracle reward on these prompts {result['reward']:.6f} "
              f"(errors {', '.join(f'{b} {v['error']:.1e}' for b, v in result['blocks'].items())}); smallest "
              f"relative step {min_step:.1e} (MIN_STEP {vc.MIN_STEP:.0e})")
        ok &= worst_update <= 1e-12 and worst_forward <= 1e-12 and same and result["reward"] == 1.0
        ok &= min_step >= vc.MIN_STEP
    if not ok:
        sys.exit("a check failed")


if __name__ == "__main__":
    main()
