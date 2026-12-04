"""Cosine of the numerical fit's effective blocks with the construction (design.md, change 1).

    local/rlenv-venv/bin/python -I rl_env/validation/fit_cosine.py [VARIANT ...]

Runs baselines/fit.py (25 s, one BLAS thread) on each variant, then reports, as the reproduction does for the trained
model, cos(P[data rows, query rows], P*) and cos(V[parameter rows, data rows], V*) with the oracle's matrices, and
the reward. The fit touches only these blocks, on which the exact matches are (cP*, V*/c), so |cos| near 1 is
expected when the reward is 1 (a negative c gives cos near -1 for both).
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

RL_ENV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RL_ENV / "core"), str(RL_ENV / "solution"), str(RL_ENV / "validation")]
import oracle  # noqa: E402
import verifier_core as vc  # noqa: E402
from validate_sandbox import extra_prompts, load_rows  # noqa: E402

DATA, QUERY = ("x", "xn", "r", "g", "aux"), ("one", "lam", "w")


def one(row):
    spec = row["spec"]
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "spec.json").write_text(json.dumps(spec))
        subprocess.run([sys.executable, "-I", str(RL_ENV / "baselines" / "fit.py"), "spec.json", "out.npz"],
                       cwd=tmp, check=True, capture_output=True)
        data = (Path(tmp) / "out.npz").read_bytes()
    res = vc.score_bytes(spec, data, row["seed"], extra_prompts(row))
    with np.load(__import__("io").BytesIO(data)) as z:
        P, V = z["P"], z["V"]
    Po, Vo = oracle.construct(spec)
    rows = {b["name"]: np.arange(b["start"], b["stop"]) for b in spec["blocks"]}
    data_rows = np.concatenate([rows[b] for b in DATA if b in rows])
    query_rows = np.concatenate([rows[b] for b in QUERY if b in rows])
    param_rows = np.concatenate([rows[b] for b in vc.parameter_blocks(spec)])

    def cos(a, b):
        return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))

    cp = cos(P[np.ix_(data_rows, query_rows)], Po[np.ix_(data_rows, query_rows)])
    cv = cos(V[np.ix_(param_rows, data_rows)], Vo[np.ix_(param_rows, data_rows)])
    return row["id"], spec["algorithm"], res["reward"], cp, cv


def main():
    by_id = {r["id"]: r for r in load_rows()}
    ids = sys.argv[1:] or ["paper-sarsa", "paper-ac", "h002", "h110"]
    with ThreadPoolExecutor(4) as ex:
        for vid, algo, reward, cp, cv in ex.map(one, [by_id[i] for i in ids]):
            print(f"{vid:12s} {algo:12s} reward {reward:.4f}  cos(P_eff, P*) {cp:+.6f}  cos(V_eff, V*) {cv:+.6f}")


if __name__ == "__main__":
    main()
