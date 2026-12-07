"""Open the dashboard in headless Chromium and check every project: it opens, shows the expected number
of runs and plots, one run can be selected on its own, and the page loads at 390 px without sideways
scrolling. Screenshots go to --out.

  python dashboard/check_live.py --url http://127.0.0.1:7860 --out dashboard/logs/browser_local
  python dashboard/check_live.py --url https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space \
      --out dashboard/logs/browser_live

Needs playwright (`uv run --no-project --with playwright==1.55.0 python ...`) and a Chromium build;
set CHROMIUM to its executable if playwright's own browser is not installed.
Expected run counts come from the local storage (dashboard/local/trackio) when it exists.

It then opens the run-filter links of FILTERS (2509.23209: the seed-0 link that the paper README, the
paper's Space page and the dashboard card carry, and the seed-1 link added on 8 Dec) and checks that each
lists the expected number of runs, all of them selected, and only runs whose names start as given.
"""

import argparse
import json
import os
import pathlib
import sqlite3
import sys
import time
import urllib.parse

from playwright.sync_api import sync_playwright

DASHBOARD = pathlib.Path(__file__).resolve().parent
PROJECTS = ["2605_27946-sgprop", "2605_05755-icrl", "2605_25267-qbarrier", "2509_23209-cvicrl",
            "2508_18741-softbrm", "2603_20103-fb"]
# (project, run_filter, runs expected, every listed run name starts with)
FILTERS = [
    ("2509_23209-cvicrl", "^eval/SimpleCrossingS9N3/(normal|zero|frozen)/ts0/", 60, "eval/SimpleCrossingS9N3/"),
    ("2509_23209-cvicrl", "^seed1/eval/SimpleCrossingS9N3/(normal|zero|frozen)/ts0/", 60,
     "seed1/eval/SimpleCrossingS9N3/"),
]


def local_counts(trackio_dir):
    out = {}
    for p in PROJECTS:
        db = pathlib.Path(trackio_dir) / f"{p}.db"
        if db.exists():
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            out[p] = con.execute("SELECT COUNT(*) FROM configs").fetchone()[0]
            con.close()
    return out


def runs_shown(pg):
    label = pg.locator(".select-all-label .section-label").inner_text()
    return int(label.split("(")[1].split(")")[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--projects", nargs="*", default=PROJECTS)
    ap.add_argument("--trackio-dir", default=str(DASHBOARD / "local" / "trackio"))
    ap.add_argument("--timeout", type=int, default=180, help="seconds to wait for a cold Space")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    expected = local_counts(args.trackio_dir)
    exe = os.environ.get("CHROMIUM") or os.path.expanduser("~/.cache/ms-playwright/chromium-1217/chrome-linux/chrome")
    results, filter_results, ok = [], [], True
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe if os.path.exists(exe) else None)
        for project in args.projects:
            r = {"project": project}
            url = f"{args.url}/?project={urllib.parse.quote(project)}&smoothing=0"
            pg = browser.new_page(viewport={"width": 1366, "height": 900})
            errors = []
            pg.on("console", lambda m, errors=errors: errors.append(m.text) if m.type == "error" else None)
            t0 = time.time()
            pg.goto(url, wait_until="domcontentloaded", timeout=args.timeout * 1000)
            pg.locator(".select-all-label .section-label").wait_for(timeout=args.timeout * 1000)
            pg.wait_for_function("document.querySelectorAll('.checkbox-item').length > 0",
                                 timeout=args.timeout * 1000)
            pg.wait_for_timeout(3000)
            r["load_s"] = round(time.time() - t0, 1)
            r["project_shown"] = pg.locator(".locked-project").inner_text().strip()
            r["runs_shown"] = runs_shown(pg)
            r["runs_expected"] = expected.get(project)
            r["plots"] = pg.locator(".metrics-page .plot-container").count()
            pg.screenshot(path=str(out / f"{project}_1366_all.png"))
            # select one run on its own: clear the selection, tick the second run in the list
            items = pg.locator(".checkbox-item")
            names = [items.nth(i).locator(".run-name").inner_text() for i in range(min(items.count(), 3))]
            if pg.locator(".select-all-cb").is_checked():
                pg.locator(".select-all-cb").uncheck()
            pg.wait_for_timeout(1000)
            target = names[1] if len(names) > 1 else names[0]
            items.nth(names.index(target)).locator("input").check()
            pg.wait_for_timeout(3000)
            main_text = pg.locator(".metrics-page").inner_text()  # plots and their legends, not the sidebar
            others = [n for n in names if n != target]
            r["selected_run"] = target
            r["selected_in_plots"] = target in main_text
            r["others_in_plots"] = [n for n in others if n in main_text]
            r["checked_boxes"] = pg.locator(".checkbox-item input:checked").count()
            pg.screenshot(path=str(out / f"{project}_1366_one_run.png"))
            r["console_errors"] = errors[:5]
            pg.close()
            # 390 px
            pg = browser.new_page(viewport={"width": 390, "height": 844})
            pg.goto(url, wait_until="domcontentloaded", timeout=args.timeout * 1000)
            pg.wait_for_timeout(6000)
            r["scroll_width_390"] = pg.evaluate("document.documentElement.scrollWidth")
            r["loads_390"] = "Trackio" in pg.title() and pg.locator("body").inner_text().strip() != ""
            pg.screenshot(path=str(out / f"{project}_390.png"))
            pg.close()
            good = (r["project_shown"] == project and r["runs_shown"] > 0
                    and (r["runs_expected"] is None or r["runs_shown"] == r["runs_expected"])
                    and r["selected_in_plots"] and not r["others_in_plots"] and r["checked_boxes"] == 1
                    and r["scroll_width_390"] <= 390 and r["loads_390"])
            r["ok"] = good
            ok &= good
            results.append(r)
            print(json.dumps(r))
        n_filters = 0
        for project, run_filter, n_runs, start in FILTERS:
            if project not in args.projects:
                continue
            n_filters += 1
            pg = browser.new_page(viewport={"width": 1366, "height": 900})
            pg.goto(f"{args.url}/?project={urllib.parse.quote(project)}&smoothing=0"
                    f"&run_filter={urllib.parse.quote(run_filter, safe='')}",
                    wait_until="domcontentloaded", timeout=args.timeout * 1000)
            pg.locator(".select-all-label .section-label").wait_for(timeout=args.timeout * 1000)
            pg.wait_for_function("document.querySelectorAll('.checkbox-item').length > 0",
                                 timeout=args.timeout * 1000)
            pg.wait_for_timeout(5000)
            names = pg.locator(".checkbox-item .run-name").all_inner_texts()
            r = {"project": project, "run_filter": run_filter,
                 "label": pg.locator(".select-all-label .section-label").inner_text().strip(),
                 "runs_listed": len(names), "runs_expected": n_runs,
                 "runs_selected": pg.locator(".checkbox-item input:checked").count(),
                 "groups_listed": sorted({n.rsplit("/", 1)[0] for n in names}),
                 "plots": pg.locator(".metrics-page .plot-container").count()}
            pg.screenshot(path=str(out / f"{project}_filter{n_filters}_1366.png"))
            pg.close()
            r["ok"] = (len(names) == r["runs_selected"] == n_runs and all(n.startswith(start) for n in names)
                       and r["plots"] > 0)
            ok &= r["ok"]
            filter_results.append(r)
            print(json.dumps(r))
        browser.close()
    print(f"RESULT: {'all projects pass' if ok else 'FAIL'} ({sum(r['ok'] for r in results)}/{len(results)}"
          + (f"; run-filter links {sum(r['ok'] for r in filter_results)}/{len(filter_results)}" if filter_results
             else "") + ")")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
