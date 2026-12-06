"""Reproduce: one program's output makes SandboxRunner.score_many (the GRPO/sample.py scoring call) raise.
    python repro_crash.py   (from the paper folder; needs the rlenv-construct-sandbox:1 image)"""
import json, sys
from pathlib import Path
RL = Path("rl_env"); HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(RL / "sandbox"), str(RL / "validation"), str(RL / "core")]
from runner import SandboxRunner
from validate_sandbox import extra_prompts
rows = {r["id"]: r for r in map(json.loads, (RL / "variants" / "variants.jsonl").read_text().splitlines())}
oracle = (RL / "solution" / "oracle.py").read_text(); bad = (HERE / "attacks" / "a15_zip_version_crash.py").read_text()
jobs = [(p, rows[v]["spec"], rows[v]["seed"], extra_prompts(rows[v])) for v in ("h003", "paper-ac") for p in (oracle, bad)]
try:
    res = SandboxRunner(workers=4).score_many(jobs)
    print("no crash:", [r["reward"] for r in res])
except Exception as e:
    print("score_many RAISED", type(e).__name__, e, "- the oracle rewards in the same batch are lost")
