"""Figure: which test goals each agent reaches at epoch 130 (SCARED, SCARED + Q-B with the shield on and off).

Built only from the committed results/summary_goal_maps.txt, which scripts/goal_map.py writes (through
`STAGES=aggregate ./run.sh`) from the evaluation metrics.npz files of the Hub dataset. No evaluation is run.
In that file every map is a 17 x 17 grid, row 0 at the top:
  '#'  the test goal was reached in at least one context, '.'  never reached,
  'S'  the start cell (centre), ' '  no test goal there.
The script parses the maps, checks each count against the map's title line, and draws three of them.

Writes goal_maps.svg, goal_maps.png and goal_maps.csv (the plotted cells) to --out.
Usage (from the paper folder): python scripts/plot_goal_map.py [--out results/figures]
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parent.parent
SRC = PAPER_DIR / "results" / "summary_goal_maps.txt"
SIZE = 17
# (title in summary_goal_maps.txt without the count, panel title)
PANELS = [("SCARED s42 e130", "SCARED"),
          ("Q-B s42 e130", "SCARED + Q-B, shield on"),
          ("Q-B s42 e130 shield off", "SCARED + Q-B, shield off at test time")]
INK, INK2, GRID, SURFACE, REACHED = "#191919", "#666666", "#e7e7e7", "#ffffff", "#257de0"


def parse(path):
    """{title: (grid rows, reached, total)} for every map in the file."""
    lines = path.read_text().splitlines()
    titles = re.findall(r"(\S.*?) \((\d+)/(\d+) reached\)", lines[0])
    rows = [re.findall(r"\|([ #.S]{%d})\|" % SIZE, line) for line in lines[1:1 + SIZE]]
    assert len(rows) == SIZE and all(len(r) == len(titles) for r in rows), "unexpected map layout"
    maps = {}
    for j, (title, n_ok, n) in enumerate(titles):
        grid = [r[j] for r in rows]
        text = "".join(grid)
        assert text.count("#") == int(n_ok) and text.count("#") + text.count(".") == int(n), title
        assert grid[SIZE // 2][SIZE // 2] == "S" and text.count("S") == 1, title
        maps[title] = (grid, int(n_ok), int(n))
    return maps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER_DIR / "results" / "figures"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    maps = parse(SRC)

    with open(out / "goal_maps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "row", "column", "cell"])
        for key, name in PANELS:
            grid = maps[key][0]
            for r in range(SIZE):
                for c in range(SIZE):
                    cell = {"#": "reached", ".": "never reached", "S": "start"}.get(grid[r][c])
                    if cell:
                        w.writerow([name, r, c, cell])

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.hashsalt": "goalmap",
                         "axes.titlecolor": INK})
    fig, axs = plt.subplots(1, 3, figsize=(10.0, 4.3), dpi=200, layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    for ax, (key, name) in zip(axs, PANELS):
        grid, n_ok, n = maps[key]
        ax.hlines(range(1, SIZE), 0, SIZE, color=GRID, lw=0.6, zorder=1)
        ax.vlines(range(1, SIZE), 0, SIZE, color=GRID, lw=0.6, zorder=1)
        for r in range(SIZE):
            for c in range(SIZE):
                ch = grid[r][c]
                if ch == "#":
                    ax.add_patch(Rectangle((c + 0.12, r + 0.12), 0.76, 0.76, facecolor=REACHED, edgecolor=REACHED,
                                           lw=1.2, zorder=2))
                elif ch == ".":
                    ax.add_patch(Rectangle((c + 0.17, r + 0.17), 0.66, 0.66, facecolor=SURFACE, edgecolor=INK2,
                                           lw=1.2, zorder=2))
                elif ch == "S":
                    ax.plot(c + 0.5, r + 0.5, "*", ms=11, color=INK, mec=SURFACE, mew=0.6, zorder=3)
        ax.set_xlim(0, SIZE)
        ax.set_ylim(SIZE, 0)  # row 0 at the top
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_edgecolor("#c2c2c2")
        ax.set_title(f"{name}\n{n_ok} of {n} test goals reached", loc="left", fontsize=10)
    fig.suptitle("SafeDarkRoom, seed 42, epoch 130: the test goals each agent reaches at least once",
                 x=0.005, ha="left", fontsize=11.5, color=INK)
    h = [Rectangle((0, 0), 1, 1, facecolor=REACHED, edgecolor=REACHED),
         Rectangle((0, 0), 1, 1, facecolor=SURFACE, edgecolor=INK2, lw=1.2),
         plt.Line2D([], [], ls="none", marker="*", ms=11, color=INK)]
    fig.legend(h, ["reached in at least one context", "never reached", "start cell (centre of the 17 × 17 grid)"],
               loc="outside lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK2)
    fig.savefig(out / "goal_maps.png", facecolor=SURFACE, metadata={"Software": None})
    fig.savefig(out / "goal_maps.svg", facecolor=SURFACE, metadata={"Date": None})
    print({name: f"{maps[key][1]}/{maps[key][2]}" for key, name in PANELS})
    print(f"wrote {out}/goal_maps.svg, .png and .csv")


if __name__ == "__main__":
    main()
