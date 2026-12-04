import argparse, json, os, sys, tempfile, shutil
import multiprocessing as mp

CODE = "/app/code"
KS = (100, 500, 1000, 5000)


def run(args):
    name, seed = args
    sys.path.insert(0, CODE)
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    import train as T
    cfg = T.default_config(name)
    cfg["seed"] = seed
    tmp = tempfile.mkdtemp(prefix="t_%s_" % name)
    try:
        T.train(cfg, os.path.join(tmp, "out"))
        from model import theoretical_matrices
        res = {}
        for K in KS:
            ck = torch.load(os.path.join(tmp, "out", "checkpoint_%d.pt" % K),
                            map_location="cpu", weights_only=True)
            sd = ck["state_dict"]
            d, m = cfg["d"], cfg["m"]
            r = 2 * d + m + 1
            P, V = theoretical_matrices(cfg["algorithm"], d, m, cfg["alpha"], cfg["beta"])
            out = {}
            for key, L, A in (("P12", sd["P.0"][:r, r:], P[:r, r:]),
                              ("V21", sd["V.0"][r + 1:, :r], V[r + 1:, :r])):
                L = L.double().flatten()
                A = A.double().flatten()
                ip = float(L @ A)
                out["cos_" + key] = ip / (float(L.norm()) * float(A.norm()))
                out["scale_" + key] = ip / float(A @ A)
            res[str(K)] = out
        return name, res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with mp.get_context("spawn").Pool(2) as pool:
        r = dict(pool.map(run, [("sarsa", a.seed), ("ac", a.seed)]))
    with open(a.out, "w") as f:
        json.dump({"seed": a.seed, "sarsa": r["sarsa"], "ac": r["ac"]}, f, indent=2)


if __name__ == "__main__":
    main()
