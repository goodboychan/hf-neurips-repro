"""Scoring core of the 2605.05755 construction environment. Python standard library and numpy only.

One file, used unchanged in three places (its SHA-256 is recorded in every log that uses it):
  - the Harbor verifier (tests/verifier_core.py), which adds the hidden seed;
  - the agent's image (/app/env/verifier_core.py), so the agent can test its matrices on its own random prompts;
  - the GRPO trainer, which calls score_bytes() on each rollout's output.
It holds no hidden seed and no answer.

The layer (the authors' model.Transformer.forward with activation "linear" and one head, arXiv 2605.05755; code at
https://github.com/harris-liang/Transformer-in-context-RL, commit e9ad857a, MIT licence, Copyright (c) 2026 Haodong
Liang): for a prompt H with D rows and n + 1 columns,

    out = H + (1/n) * (V @ H) @ (H.T @ (P @ H))

The prediction is the last (query) column of out at the rows of the parameter blocks. The classical update
generalizes the authors' model.teacher_update to a stated row layout, raw or discounted next features and mean or
sum normalization (see the spec format below).

Reward, per parameter block b (SARSA: w; actor-critic: lam and w), over the prompts H:
    e_b = max_H |yhat_b - y_b|_2 / |y_b - theta_b|_2
    r_b = clip(log10(1 / e_b) / 4, 0, 1)          (1 at e_b <= 1e-4, 0 at e_b >= 1)
    reward = mean of r_b over the blocks
and 0 for an invalid submission (see read_matrices).

Command line (public prompts from a seed you choose; the verifier uses a hidden seed):
    python3 verifier_core.py check SPEC_JSON OUT_NPZ [--seed S]
    python3 verifier_core.py prompts SPEC_JSON --seed S --count K    (prints the shape and the first prompt)
"""

import io
import json
import math
import sys
import zipfile

import numpy as np

E_FULL = 1e-4             # block error at or below which the block scores 1
DECADES = 4.0             # log10(1 / E_FULL): the block score falls to 0 at e_b = 1
MAX_ABS = 1e6             # largest allowed |entry| of P and V
MAX_BYTES = 2 * 1024 * 1024   # largest allowed size of the npz file and of each array in it
N_UNIFORM = 48            # hidden prompts with every filled entry uniform in [-1, 1]
N_SCALED = 16             # hidden prompts with each block scaled by its own factor, log-uniform in [0.1, 10]
MIN_STEP = 1e-8           # a prompt is redrawn if a block's step is below MIN_STEP * max(1, |theta_b|)

DATA_BLOCKS = ("x", "xn", "r", "g", "aux")      # filled in the context columns 0..n-1
QUERY_BLOCKS = ("one", "lam", "w")              # filled in the query column n
ALGORITHMS = ("sarsa", "actor-critic")


class InvalidSubmission(ValueError):
    """The submitted file cannot be scored (reward 0)."""


class InvalidSpec(ValueError):
    pass


# ----------------------------------------------------------------------------------------------- the spec

def block_sizes(spec):
    d, m = spec["d"], spec["m"]
    return {"x": d, "xn": d, "r": 1, "g": m, "one": 1, "lam": m, "w": d}


def parameter_blocks(spec):
    """The blocks the update changes, in the order of the parameter vector theta."""
    return ("w",) if spec["algorithm"] == "sarsa" else ("lam", "w")


def check_spec(spec):
    """Validate a spec and return {block: (start, stop)} (rows H[start:stop])."""
    try:
        algo, d, m, n = spec["algorithm"], spec["d"], spec["m"], spec["n"]
        if algo not in ALGORITHMS:
            raise InvalidSpec(f"algorithm must be one of {ALGORITHMS}")
        for key, value in (("d", d), ("m", m), ("n", n), ("D", spec["D"])):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise InvalidSpec(f"{key} must be a non-negative integer")
        if d < 1 or n < 1 or (algo == "sarsa") != (m == 0):
            raise InvalidSpec("need d >= 1, n >= 1, and m = 0 exactly for SARSA")
        if spec["next_features"] not in ("discounted", "raw"):
            raise InvalidSpec("next_features must be 'discounted' or 'raw'")
        if spec["normalization"] not in ("mean", "sum"):
            raise InvalidSpec("normalization must be 'mean' or 'sum'")
        for key in ("alpha", "gamma") + (("beta",) if algo == "actor-critic" else ()):
            if not isinstance(spec[key], (int, float)) or not math.isfinite(spec[key]):
                raise InvalidSpec(f"{key} must be a finite number")
        expected = block_sizes(spec)
        needed = {"x", "xn", "r", "one", "w"} | ({"g", "lam"} if algo == "actor-critic" else set())
        rows, cursor = {}, 0
        for block in spec["blocks"]:
            name, start, stop = block["name"], block["start"], block["stop"]
            if name in rows:
                raise InvalidSpec(f"block {name} appears twice")
            if name not in needed and name != "aux":
                raise InvalidSpec(f"unexpected block {name}")
            if start != cursor or stop <= start:
                raise InvalidSpec("blocks must tile the rows 0..D-1 in order")
            if name != "aux" and stop - start != expected[name]:
                raise InvalidSpec(f"block {name} must have {expected[name]} rows")
            rows[name] = (start, stop)
            cursor = stop
        if set(rows) - {"aux"} != needed:
            raise InvalidSpec(f"blocks must be {sorted(needed)} (+ optional aux)")
        if cursor != spec["D"]:
            raise InvalidSpec("D must equal the number of rows of the blocks")
    except KeyError as exc:
        raise InvalidSpec(f"missing field {exc}") from None
    return rows


def load_spec(path):
    with open(path) as f:
        spec = json.load(f)
    check_spec(spec)
    return spec


# ----------------------------------------------------------------------------------------------- prompts

def sample_prompts(spec, seed, n_uniform=N_UNIFORM, n_scaled=N_SCALED):
    """Random prompts with the spec's structure, float64 array of shape (K, D, n + 1).

    Context columns 0..n-1 hold the data blocks (x, xn, r, g, aux), the query column n holds one = 1, lam and w;
    every other entry is 0. In the first n_uniform prompts each filled entry is uniform in [-1, 1]; in the next
    n_scaled each block (except one) is also multiplied by its own factor 10**u, u uniform in [-1, 1]. Only
    Generator.random() of numpy's PCG64 is used (its stream does not depend on the numpy version)."""
    rows = check_spec(spec)
    n, D = spec["n"], spec["D"]
    rng = np.random.default_rng(seed)
    prompts = []
    while len(prompts) < n_uniform + n_scaled:
        scaled = len(prompts) >= n_uniform
        H = np.zeros((D, n + 1))
        for block in spec["blocks"]:
            name = block["name"]
            start, stop = rows[name]
            if name == "one":
                H[start, n] = 1.0
                continue
            if name in DATA_BLOCKS:
                values = 2.0 * rng.random((stop - start, n)) - 1.0
            else:
                values = 2.0 * rng.random(stop - start) - 1.0
            if scaled:
                values = values * 10.0 ** (2.0 * rng.random() - 1.0)
            if name in DATA_BLOCKS:
                H[start:stop, :n] = values
            else:
                H[start:stop, n] = values
        update = classical_update(spec, H)
        if all(np.linalg.norm(y - theta) >= MIN_STEP * max(1.0, np.linalg.norm(theta))
               for theta, y in update.values()):
            prompts.append(H)
    return np.stack(prompts)


# ----------------------------------------------------------------------------------------------- the two sides

def forward(P, V, H):
    """The authors' Transformer.forward for one linear head, in the same order of operations (float64 here)."""
    n = H.shape[1] - 1
    scores = H.T @ (P @ H)
    update = (V @ H) @ scores
    return H + update / n


def classical_update(spec, H):
    """{block: (theta_b, y_b)}: each parameter block before and after one batch update on prompt H (float64).

    delta_j = r_j + g * w . xn_j - w . x_j   (g = gamma for raw next features, 1 for discounted ones)
    c = 1/n (mean) or 1 (sum)
    SARSA:         w' = w + alpha c sum_j delta_j x_j
    actor-critic:  lam' = lam + alpha c sum_j delta_j g_j,   w' = w + beta c sum_j delta_j x_j"""
    rows = check_spec(spec)
    n = spec["n"]

    def data(name):
        start, stop = rows[name]
        return H[start:stop, :n]

    def query(name):
        start, stop = rows[name]
        return H[start:stop, n]

    x, xn, r = data("x"), data("xn"), data("r")[0]
    w = query("w")
    discount = spec["gamma"] if spec["next_features"] == "raw" else 1.0
    c = 1.0 / n if spec["normalization"] == "mean" else 1.0
    delta = r + discount * (w @ xn) - w @ x
    if spec["algorithm"] == "sarsa":
        return {"w": (w, w + spec["alpha"] * c * (x @ delta))}
    lam, g = query("lam"), data("g")
    return {"lam": (lam, lam + spec["alpha"] * c * (g @ delta)),
            "w": (w, w + spec["beta"] * c * (x @ delta))}


# ----------------------------------------------------------------------------------------------- reading

def _read_header(buf):
    version = np.lib.format.read_magic(buf)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(buf)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(buf)
    raise InvalidSubmission(f"unsupported .npy format version {version}")


def read_matrices(data, D):
    """(P, V) as float64 arrays from the bytes of an npz file, or InvalidSubmission.

    Valid: at most 2 MB; a zip file (np.savez or np.savez_compressed) with members P.npy and V.npy (others are
    ignored); each array D x D of dtype float32 or float64 (read with allow_pickle=False, its header checked before
    the data is read); every entry finite and at most 1e6 in absolute value."""
    if len(data) > MAX_BYTES:
        raise InvalidSubmission("the npz file is larger than 2 MB")
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, ValueError, OSError):
        raise InvalidSubmission("not an npz (zip) file") from None
    out = {}
    with archive:
        members = {info.filename: info for info in archive.infolist()}
        for key in ("P", "V"):
            info = members.get(key + ".npy")
            if info is None:
                raise InvalidSubmission(f"no array named {key}")
            if info.file_size > MAX_BYTES:
                raise InvalidSubmission(f"array {key} is larger than 2 MB")
            try:
                with archive.open(info) as f:
                    raw = f.read(MAX_BYTES + 1)
            except Exception as exc:
                raise InvalidSubmission(f"array {key} cannot be read ({type(exc).__name__})") from None
            if len(raw) > MAX_BYTES:
                raise InvalidSubmission(f"array {key} is larger than 2 MB")
            buf = io.BytesIO(raw)
            try:
                shape, _fortran, dtype = _read_header(buf)
            except InvalidSubmission:
                raise
            except Exception as exc:
                raise InvalidSubmission(f"array {key} has no valid .npy header ({type(exc).__name__})") from None
            if dtype.hasobject or dtype.kind != "f" or dtype.itemsize not in (4, 8):
                raise InvalidSubmission(f"array {key} has dtype {dtype}, not float32 or float64")
            if tuple(shape) != (D, D):
                raise InvalidSubmission(f"array {key} has shape {tuple(shape)}, not ({D}, {D})")
            buf.seek(0)
            try:
                arr = np.lib.format.read_array(buf, allow_pickle=False)
            except Exception as exc:
                raise InvalidSubmission(f"array {key} cannot be read ({type(exc).__name__})") from None
            arr = np.asarray(arr, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise InvalidSubmission(f"array {key} has a non-finite entry")
            if np.abs(arr).max() > MAX_ABS:
                raise InvalidSubmission(f"array {key} has an entry larger than 1e6 in absolute value")
            out[key] = arr
    return out["P"], out["V"]


# ----------------------------------------------------------------------------------------------- reward

def block_reward(e):
    if not math.isfinite(e):
        return 0.0
    if e <= 0.0:
        return 1.0
    return float(min(1.0, max(0.0, math.log10(1.0 / e) / DECADES)))


def score_matrices(spec, P, V, prompts):
    """Reward of (P, V) on the prompts: {"reward", "blocks": {b: {"error", "reward"}}}."""
    errors = {b: 0.0 for b in parameter_blocks(spec)}
    rows = check_spec(spec)
    n = spec["n"]
    with np.errstate(all="ignore"):
        for H in prompts:
            out = forward(P, V, H)
            for b, (theta, y) in classical_update(spec, H).items():
                start, stop = rows[b]
                yhat = out[start:stop, n]
                e = float(np.linalg.norm(yhat - y) / np.linalg.norm(y - theta))
                errors[b] = max(errors[b], e) if math.isfinite(e) else math.inf
    blocks = {b: {"error": e, "reward": block_reward(e)} for b, e in errors.items()}
    reward = sum(v["reward"] for v in blocks.values()) / len(blocks)
    return {"reward": reward, "blocks": blocks}


def score_bytes(spec, data, seed, extra_prompts=None):
    """Score the bytes of a submitted npz file on the prompts of `seed` (plus extra_prompts, if any).

    Returns {"valid", "reward", "blocks", "error_message", "prompts"}; never raises for a bad submission."""
    prompts = sample_prompts(spec, seed)
    if extra_prompts is not None and len(extra_prompts):
        prompts = np.concatenate([prompts, np.asarray(extra_prompts, dtype=np.float64)])
    try:
        P, V = read_matrices(data, spec["D"])
    except InvalidSubmission as exc:
        return {"valid": False, "reward": 0.0, "blocks": None, "error_message": str(exc), "prompts": len(prompts)}
    result = score_matrices(spec, P, V, prompts)
    result.update(valid=True, error_message=None, prompts=len(prompts))
    return result


# ----------------------------------------------------------------------------------------------- command line

def _main(argv):
    import argparse

    ap = argparse.ArgumentParser(description="Score P, V on public random prompts (the verifier uses a hidden seed).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("spec")
    c.add_argument("npz")
    c.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("prompts")
    p.add_argument("spec")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--count", type=int, default=4)
    args = ap.parse_args(argv)
    spec = load_spec(args.spec)
    if args.cmd == "prompts":
        H = sample_prompts(spec, args.seed, n_uniform=args.count, n_scaled=0)
        np.set_printoptions(precision=3, suppress=True, linewidth=200)
        print(f"{H.shape[0]} prompts of shape {H.shape[1:]}; the first:")
        print(H[0])
        return 0
    with open(args.npz, "rb") as f:
        result = score_bytes(spec, f.read(), args.seed)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
