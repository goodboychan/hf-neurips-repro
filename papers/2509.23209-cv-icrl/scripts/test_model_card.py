"""Run the model card's commands word for word in a fresh folder and time them.

The card marks each command block to run with an HTML comment `<!-- card-test: NAME -->` before it.
This script runs those blocks, in order, as one bash script (so `cd CV-ICRL` carries over) in a new
empty folder. With --local-ckpt DIR (before the files are on the Hub) the line of the download block that
starts with `.venv/bin/hf download` is replaced by a copy of DIR; every other line runs as written.
CPU only: OMP_NUM_THREADS / MKL_NUM_THREADS are set to --threads for the whole run (the card's evaluation
command sets OMP_NUM_THREADS=4 itself).
Writes OUT_JSON (timings, torch version, the short evaluation's settings) and a log with machine paths removed.
Usage: python scripts/test_model_card.py CARD.md OUT_JSON LOG [--local-ckpt DIR] [--threads 4]
"""
import argparse
import getpass
import json
import os
import platform
import re
import socket
import subprocess
import tempfile
import time
from pathlib import Path

BLOCK = re.compile(r"<!-- card-test: (\w+) -->\s*```bash\n(.*?)```", re.S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("card")
    ap.add_argument("out_json")
    ap.add_argument("log")
    ap.add_argument("--local-ckpt")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    blocks = BLOCK.findall(Path(a.card).read_text())
    names = [n for n, _ in blocks]
    assert names == ["setup", "download", "load", "eval"], names
    work = Path(tempfile.mkdtemp(prefix="cvicrl-card-test-"))
    script = ["set -euo pipefail"]
    for name, body in blocks:
        if name == "download" and a.local_ckpt:
            lines = body.splitlines()
            i = next(i for i, l in enumerate(lines) if l.startswith(".venv/bin/hf download"))
            lines[i] = f"mkdir -p cvicrl-ckpt && cp -r {Path(a.local_ckpt).resolve()}/. cvicrl-ckpt/   # replaces: {lines[i]}"
            body = "\n".join(lines) + "\n"
        script += [f'echo "### block {name} start $(date +%s.%N)"', f'echo "### commands:"',
                   *[f"echo {json.dumps('    ' + l)}" for l in body.splitlines()],
                   body.rstrip("\n"), f'echo "### block {name} end $(date +%s.%N)"']
    script += ['echo "### torch $(.venv/bin/python -c \'import torch; print(torch.__version__)\')"']
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    env.pop("VIRTUAL_ENV", None)
    t0 = time.time()
    p = subprocess.run(["bash", "-c", "\n".join(script)], cwd=work, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    out = p.stdout
    total = time.time() - t0
    # scrub machine-specific details before anything is written
    for s, r in ((str(work), "<workdir>"), (str(Path.home()), "~"), (getpass.getuser(), "<user>"),
                 (socket.gethostname(), "<host>")):
        out = out.replace(s, r)
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    Path(a.log).write_text(out + f"\n### exit {p.returncode}, total {total:.1f} s\n")
    if p.returncode != 0:
        raise SystemExit(f"card test failed (exit {p.returncode}); see {a.log}")
    t = {}
    for name in names:
        s = float(re.search(rf"### block {name} start ([\d.]+)", out).group(1))
        e = float(re.search(rf"### block {name} end ([\d.]+)", out).group(1))
        t[name] = round(e - s, 2)
    ev = dict(blocks)["eval"]
    short = json.loads((work / "CV-ICRL/short/normal.json").read_text())
    res = {
        "what": "model card commands run word for word in a fresh folder (scripts/test_model_card.py)",
        "download": "local copy of the staged files" if a.local_ckpt else "from the Hub",
        "block_seconds": t, "eval_seconds": t["eval"], "load_seconds": t["load"],
        "threads": a.threads, "arch": platform.machine(),
        "torch": re.search(r"### torch (\S+)", out).group(1),
        "num_envs": int(re.search(r"--num-envs (\d+)", ev).group(1)),
        "num_steps": int(re.search(r"--num-steps (\d+)", ev).group(1)),
        "short_eval_aggregate": short["aggregate"],
        "checkpoint_sha256": short["checkpoint_sha256"],
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
    }
    Path(a.out_json).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("block_seconds", "torch", "arch", "download")}, indent=2))
    print(f"workdir kept for inspection: {work}")


if __name__ == "__main__":
    main()
