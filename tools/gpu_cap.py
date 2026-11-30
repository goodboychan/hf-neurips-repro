"""Run a Python script with a hard cap on this process's CUDA memory.

Usage: python tools/gpu_cap.py --gb 40 path/to/script.py [script args...]

The local GPU shares one memory pool with the CPU. CUDA allocations there do not show
up in process RSS and are not limited by cgroup caps (systemd-run -p MemoryMax), so a
run that grows too large exhausts the whole machine and the kernel OOM killer picks
unrelated processes. torch.cuda.set_per_process_memory_fraction does stop it: the
script gets torch.OutOfMemoryError instead. The cap covers this process only, not
subprocesses that create their own CUDA context.
"""

import argparse
import runpy
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gb", type=float, required=True, help="CUDA memory cap in GiB")
    parser.add_argument("script")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opts = parser.parse_args()

    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = min(1.0, opts.gb * 1024**3 / total)
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        print(f"[gpu_cap] CUDA memory capped at {opts.gb:g} GiB "
              f"({fraction:.3f} of {total / 1024**3:.1f} GiB)", file=sys.stderr, flush=True)

    sys.argv = [opts.script] + opts.args
    runpy.run_path(opts.script, run_name="__main__")


if __name__ == "__main__":
    main()
