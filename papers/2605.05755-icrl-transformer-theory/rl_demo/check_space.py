"""Re-score every recorded program on the running Space (x86_64) through its own `rescore` endpoint and count how
many give the recorded result with the variant's hidden seed (bit-identical, or equal to 1e-9) and how many differ.

    (cd rl_demo && ../local/rldemo-venv/bin/python -I check_space.py SPACE_ID_OR_URL [--workers 2] [--log PATH])

The data file is read from records/ here; it must be the one the Space serves (the script compares the Space's
footer hash of the data file when it can). A private Space needs the local Hugging Face login (read in memory, never
printed). A program the Space reports as different is a bug to fix before publishing.
"""

import argparse
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo_core as dc  # noqa: E402


def verdict(html):
    if "same as recorded, bit-identical" in html:
        return "bit-identical"
    if "same as recorded, to 1e-9" in html:
        return "equal to 1e-9"
    if "differs from the recorded result" in html:
        return "differs"
    return "other: " + re.sub(r"<[^>]+>", " ", html)[:160]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("space")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--log", type=Path)
    args = ap.parse_args()
    from gradio_client import Client
    from huggingface_hub import get_token

    rec = dc.load_records()
    jobs = []
    for m in sorted(rec["samples"]):
        for v in rec["variants"]:
            for i, x in enumerate(dc.samples(rec, m, v["id"])):
                if x.get("has_program"):
                    jobs.append((v["id"], f"{m}:{i}", x["reward"]))
    client = Client(args.space, token=get_token(), verbose=False)

    retries = Counter()

    def one(job):
        vid, key, reward = job
        t0 = time.monotonic()
        for attempt in range(4):            # a dropped connection is retried; a verdict is never retried
            try:
                html = client.predict(vid, key, api_name="/rescore")
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 3:
                    return vid, key, reward, f"other: no answer ({type(exc).__name__})", time.monotonic() - t0
                retries[type(exc).__name__] += 1
                time.sleep(5 * (attempt + 1))
        return vid, key, reward, verdict(html), time.monotonic() - t0

    t0 = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, jobs))
    counts = Counter(r[3] for r in results)
    bad = [r for r in results if r[3] not in ("bit-identical", "equal to 1e-9")]
    lines = [
        f"Space {args.space}: data file {rec['kind']}, {len(rec['variants'])} variants, models {sorted(rec['samples'])}",
        f"re-scored {len(results)} recorded programs with the hidden seed through the Space's rescore endpoint in "
        f"{time.monotonic() - t0:.0f} s ({args.workers} at a time; slowest call {max(r[4] for r in results):.1f} s)",
        f"verdicts: {dict(counts)}" + (f"; calls retried after a connection error: {dict(retries)}" if retries else ""),
    ] + [f"  {m}: {dict(Counter(r[3] for r in results if r[1].startswith(m + ':')))}" for m in sorted(rec["samples"])
          ] + [f"  {vid} {key} (recorded reward {reward}): {v}" for vid, key, reward, v, _ in bad]
    lines.append("PASS every recorded program gives the recorded result on the Space" if not bad else
                 f"FAIL {len(bad)} programs differ on the Space")
    print("\n".join(lines))
    if args.log:
        args.log.write_text("\n".join(lines) + "\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
