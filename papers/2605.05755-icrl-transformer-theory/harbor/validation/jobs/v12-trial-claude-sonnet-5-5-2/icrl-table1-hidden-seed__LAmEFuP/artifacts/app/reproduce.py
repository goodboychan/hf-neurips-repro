import argparse, json, os, sys, tempfile, shutil
import multiprocessing as mp

CODE = "/app/code"
KS = (100, 500, 1000, 5000)


def run(algo, seed, q):
    sys.path.insert(0, CODE)
    import torch
    torch.set_num_threads(1)
    import train as T
    from model import theoretical_matrices
    cfg = T.default_config(algo)
    cfg["seed"] = seed
    out = tempfile.mkdtemp(prefix="repro_%s_" % algo)
    try:
        T.train(cfg, out)
        res = {}
        for K in KS:
            ck = torch.load(os.path.join(out, "checkpoint_%d.pt" % K), map_location="cpu", weights_only=True)
            sd = ck["state_dict"]
            P, V = sd["P.0"].double(), sd["V.0"].double()
            d, m = cfg["d"], cfg["m"]
            r = 2 * d + m + 1
            Ps, Vs = theoretical_matrices(cfg["algorithm"], d, m, cfg["alpha"], cfg["beta"])
            Ps, Vs = Ps.double(), Vs.double()
            row = {}
            for name, L, A in (("P12", P[:r, r:], Ps[:r, r:]), ("V21", V[r + 1:, :r], Vs[r + 1:, :r])):
                ip = float((L * A).sum())
                row["cos_" + name] = ip / (float(L.norm()) * float(A.norm()))
                row["scale_" + name] = ip / float((A * A).sum())
            res[str(K)] = row
        q.put((algo, res))
    finally:
        shutil.rmtree(out, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    ps = [ctx.Process(target=run, args=(al, a.seed, q)) for al in ("sarsa", "ac")]
    for p in ps:
        p.start()
    results = {}
    for _ in ps:
        al, res = q.get()
        results[al] = res
    for p in ps:
        p.join()
    out = {"seed": a.seed, "sarsa": results["sarsa"], "ac": results["ac"]}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
