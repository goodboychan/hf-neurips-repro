"""Extract phase timings from an author training log (tqdm progress bars).

For each progress bar (collection "Env Interaction", "<run> Epoch N Train", validation) it prints
the number of steps, the elapsed time at the end, and for training bars the seconds per update
in step windows, so that compile time (first ~20 updates) can be excluded.

Usage: python scripts/progress_times.py LOG [--windows 50-200,200-400]
"""
import argparse
import re

BAR = re.compile(r"^(?P<name>[^|]*?):\s+\d+%\|[^|]*\|\s*(?P<n>\d+)/(?P<total>\d+)\s+\[(?P<el>[\d:]+)<")


def seconds(stamp):
    parts = [int(p) for p in stamp.split(":")]
    total = 0
    for p in parts:
        total = total * 60 + p
    return total


def bars(path):
    """Yield (name, [(n, elapsed_s), ...]) per bar, in log order."""
    text = open(path, "rb").read().decode("utf-8", "replace")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text).replace("\r", "\n")
    current, points = None, []
    for line in text.split("\n"):
        m = BAR.match(line.strip())
        if not m:
            continue
        name, n, total = m["name"].strip(), int(m["n"]), int(m["total"])
        key = (name, total)
        if key != current or (points and n < points[-1][0]):
            if current is not None:
                yield current, points
            current, points = key, []
        points.append((n, seconds(m["el"])))
    if current is not None:
        yield current, points


def rate(points, lo, hi):
    """Seconds per step between the first points at or after step lo and hi."""
    a = next(((n, t) for n, t in points if n >= lo), None)
    b = next(((n, t) for n, t in points if n >= hi), None)
    if a is None or b is None or b[0] == a[0]:
        return None
    return (b[1] - a[1]) / (b[0] - a[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--windows", default="50-200,200-400")
    a = p.parse_args()
    windows = [tuple(int(x) for x in w.split("-")) for w in a.windows.split(",")]
    for (name, total), points in bars(a.log):
        n, el = points[-1]
        line = f"{name[:40]:40s} {n:6d}/{total:<6d} elapsed {el:5d}s"
        if "Train" in name:
            for lo, hi in windows:
                r = rate(points, lo, hi)
                if r is not None:
                    line += f"  s/step[{lo}-{hi}]={r:.3f}"
        print(line)


if __name__ == "__main__":
    main()
