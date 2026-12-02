"""Sample machine and per-run resource use while training runs are active (stdlib only).

Writes one TSV row per sample: time, number of runs, GPU utilization (%), available RAM (GiB),
per run (pid): CPU use in cores since the last sample, RSS (GiB) and GPU memory (MiB), and the
number and GPU memory of other processes on the GPU (other jobs sharing it).
Stops once runs have appeared and all of them have ended, or after --max-seconds.

Usage: python3 scripts/monitor.py --out logs/timing/n4/monitor.tsv [--interval 5] [--pattern 'main.py mode=train']
"""

import argparse
import os
import subprocess
import time
from pathlib import Path

CLK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def run_pids(pattern):
    pids = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if pattern in cmd and "gpu_cap.py" in cmd:
            pids.append(int(d.name))
    return sorted(pids)


def cpu_ticks(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[11]) + int(fields[12])  # utime + stime
    except OSError:
        return None


def rss_gib(pid):
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * PAGE / 2**30
    except OSError:
        return float("nan")


def mem_available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2**20
    return float("nan")


def gpu_stats():
    util = float("nan")
    per_pid = {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        util = sum(float(x) for x in out) / max(len(out), 1)
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        for line in out:
            pid, mem = (x.strip() for x in line.split(","))
            per_pid[int(pid)] = float(mem) if mem.replace(".", "").isdigit() else float("nan")
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return util, per_pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--pattern", default="main.py mode=train")
    ap.add_argument("--max-seconds", type=float, default=6 * 3600)
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    seen = False
    last = {}
    t_start = time.time()
    with open(args.out, "w") as f:
        f.write("time\tn_runs\tgpu_util\tmem_avail_gib\truns(pid:cpu_cores:rss_gib:gpu_mib)"
                "\tother_gpu_procs\tother_gpu_mib\n")
        while time.time() - t_start < args.max_seconds:
            now = time.time()
            pids = run_pids(args.pattern)
            util, gpu_mem = gpu_stats()
            cells = []
            for pid in pids:
                ticks = cpu_ticks(pid)
                cores = float("nan")
                if ticks is not None and pid in last:
                    t0, k0 = last[pid]
                    cores = (ticks - k0) / CLK / max(now - t0, 1e-6)
                if ticks is not None:
                    last[pid] = (now, ticks)
                cells.append(f"{pid}:{cores:.2f}:{rss_gib(pid):.2f}:{gpu_mem.get(pid, float('nan')):.0f}")
            others = {p: m for p, m in gpu_mem.items() if p not in pids}  # other jobs sharing the GPU
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{len(pids)}\t{util:.0f}\t{mem_available_gib():.1f}\t"
                    + " ".join(cells) + f"\t{len(others)}\t{sum(others.values()):.0f}\n")
            f.flush()
            seen = seen or bool(pids)
            if seen and not pids:
                break
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
