"""Fuzz verifier_core.score_bytes with mutated npz files: any exception other than a returned invalid result would
crash the GRPO scorer (score_many). Also records any mutated file that scores > 0.
    python fuzz_reader.py N   (from the paper folder)"""
import io, json, random, sys, time, traceback, zipfile
from pathlib import Path
sys.path.insert(0, "rl_env/core"); import numpy as np, verifier_core as vc
rows = {r["id"]: r for r in map(json.loads, Path("rl_env/variants/variants.jsonl").read_text().splitlines())}
row = rows["h003"]; spec, D = row["spec"], row["spec"]["D"]
def npz(compress, **arrs):
    b = io.BytesIO(); (np.savez_compressed if compress else np.savez)(b, **arrs); return b.getvalue()
seeds = [npz(False, P=np.zeros((D, D)), V=np.zeros((D, D))), npz(True, P=np.zeros((D, D)), V=np.zeros((D, D))),
         npz(False, P=np.ones((D, D), np.float32), V=np.eye(D))]
rng = random.Random(0); N = int(sys.argv[1]); crashes, positive = {}, 0; t0 = time.time()
for i in range(N):
    b = bytearray(rng.choice(seeds))
    for _ in range(rng.choice((1, 2, 4, 8, 32))):
        op = rng.random(); p = rng.randrange(len(b))
        if op < 0.6: b[p] = rng.randrange(256)
        elif op < 0.8: b[p:p + 4] = rng.randrange(1 << 32).to_bytes(4, "little")
        elif op < 0.9: del b[p:p + rng.randrange(1, 64)]
        else: b[p:p] = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 64)))
    try:
        r = vc.score_bytes(spec, bytes(b), 0)
        positive += r["reward"] > 0
    except Exception as e:
        k = type(e).__name__ + ": " + str(e)[:80]
        crashes.setdefault(k, [0, traceback.format_exc().splitlines()[-3:]])[0] += 1
print(json.dumps({"mutations": N, "seconds": round(time.time() - t0), "positive_reward": positive,
                  "uncaught_exception_kinds": len(crashes), "crashes": crashes}, indent=1))
