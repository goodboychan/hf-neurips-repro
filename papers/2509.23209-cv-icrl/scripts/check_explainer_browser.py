"""Check the built explainer in a headless browser, locally or on the live Space.

At 1366 x 768 and 390 x 844, for the one-screen page (index.html):
  - height: document.documentElement.scrollHeight <= 1.15 x the viewport height (desktop) and <= 2 x (phone),
    measured in every state of the controls (task x way of writing the note x zoom);
  - no sideways scroll (scrollWidth <= viewport width) in every state;
  - the controls change what is shown, with the values of note_<task>.json: the average-score tiles, the run
    stepper, the zoom, the shared move readout (pointer), a click on a dot of card 3, the theme button;
  - the guide: before any click no step is pressed and its first line shows; each step button (clicked from another
    task) sets SimpleCrossing, its way of writing, the typical run of note_sc.json and all moves, is the only step
    pressed, shows only its own sentence, rings the card that answers it, and the numbers in its sentence are the
    ones the score tiles show; the page height is measured in each step; a run change keeps the step, a change of
    the way of writing ends it;
  - no console errors, no failed requests, no request to another host;
  - walkthrough.html is linked once and renders its charts without console errors.
The JSON files the page loads are compared with the local build (SITE_DIR), so a live check also shows that the
served data are the checked ones.
Needs playwright (pip install playwright==1.55.0; a Chromium from `playwright install chromium` or --chrome PATH).
Usage: python scripts/check_explainer_browser.py SITE_DIR [--url URL] [--chrome PATH] [--shots DIR]
"""
import argparse
import functools
import http.server
import json
import re
import threading
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

VIEWPORTS = {"desktop": (1366, 768, 1.15), "phone": (390, 844, 2.0)}
TASKS = ["sc", "bup"]
ARMS = ["normal", "zero", "frozen", "frozen_final"]
GUIDE = {1: ("zero", "c-result"), 2: ("frozen_final", "c-result"), 3: ("frozen", "c-level")}  # step: (way, card)
FIRST_LINE = "Each click sets the controls below."
DECIMAL = re.compile(r"\d+\.\d+")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve(site):
    handler = functools.partial(Quiet, directory=str(site))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def metrics(page):
    return page.evaluate("""() => ({scrollHeight: document.documentElement.scrollHeight,
        scrollWidth: document.documentElement.scrollWidth, innerHeight: window.innerHeight,
        innerWidth: window.innerWidth})""")


def tiles(page):
    return page.eval_on_selector_all("#tiles .tile .value", "els => els.map(e => e.textContent)")


def wait_tiles(page, want, timeout=10000):
    """Wait until the tiles show WANT (the page loads a task's data on first use), then return them."""
    js = "(w) => [...document.querySelectorAll('#tiles .tile .value')].map(e => e.textContent).join('|') === w"
    try:
        page.wait_for_function(js, arg="|".join(want), timeout=timeout)
    except Exception:
        pass
    return tiles(page)


def guide_state(page):
    """The control state, the guide's pressed steps, its visible sentence, the ringed cards and the tile captions."""
    return page.evaluate("""() => {
        const on = (id) => document.querySelector(`#${id} button[aria-pressed="true"]`).dataset.v;
        return {task: on('seg-task'), arm: on('seg-arm'), zoom: on('seg-zoom'),
            run: document.getElementById('run-out').textContent,
            pressed: [...document.querySelectorAll('#guide button[data-step]')]
                .filter(b => b.getAttribute('aria-pressed') === 'true').map(b => Number(b.dataset.step)),
            say: [...document.querySelectorAll('#g-say span[data-say]')].filter(s => s.offsetParent !== null)
                .map(s => [Number(s.dataset.say), s.textContent]),
            lit: [...document.querySelectorAll('.card.lit')].map(c => c.id),
            subs: [...document.querySelectorAll('#tiles .tile .sub')].map(e => e.textContent)};
    }""")


def check_guide(page, data, name, shots):
    """Click each step (the page is on another task first); return the page height in each step."""
    D, heights = data["sc"], {}
    t = D["typical_run"]
    for n, (arm, card) in GUIDE.items():
        page.click(f'#guide button[data-step="{n}"]')
        A = D["arms"][arm]
        want = [A["mean"], A["paper"][0] if A["paper"] else "–", A["runs"][t]["aer"]]
        got = wait_tiles(page, want)
        assert got == want, (name, n, got, want)
        st = guide_state(page)
        assert (st["task"], st["arm"], st["zoom"], st["run"]) == ("sc", arm, "all", f"run {t + 1} of 20"), (name, n, st)
        assert st["pressed"] == [n] and st["lit"] == [card], (name, n, st)
        assert len(st["say"]) == 1 and st["say"][0][0] == n, (name, n, st)
        shown = DECIMAL.findall(st["say"][0][1])
        if n == 1:   # "Score falls from <normal> to <zero> (paper: <paper zero>)": the tiles show the same values
            assert shown == [D["arms"]["normal"]["mean"], got[0], got[1]], (name, n, shown, got)
            assert st["subs"][0] == f"normal: {shown[0]}", (name, n, st["subs"])
        elif n == 2:  # "Never updated, yet <held high>: back at normal."
            assert shown == [got[0]], (name, n, shown, got)
        else:
            assert shown == [], (name, n, shown)
        heights[n] = metrics(page)
        if shots:
            page.screenshot(path=str(Path(shots) / f"onescreen_{name}_guide{n}.png"))
    # the reader keeps the controls: a run change keeps the step, a change of the way of writing ends it
    page.click("#next")
    st = guide_state(page)
    assert st["pressed"] == [3] and st["run"] == f"run {min(t + 2, 20)} of 20", (name, st)
    page.click('#seg-arm button[data-v="normal"]')
    st = guide_state(page)
    assert st["pressed"] == [] and st["say"] == [[0, FIRST_LINE]] and st["lit"] == [], (name, st)
    page.evaluate("() => { const r = document.getElementById('run'); r.value = 1; r.dispatchEvent(new Event('input')); }")
    assert page.text_content("#run-out") == "run 1 of 20"
    return heights


def check_viewport(browser, base, site, name, shots):
    w, h, max_ratio = VIEWPORTS[name]
    ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=1)
    page = ctx.new_page()
    errors, failed, hosts = [], [], set()
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("requestfailed", lambda r: failed.append(r.url))
    page.on("response", lambda r: failed.append(f"{r.status} {urlparse(r.url).path}") if r.status >= 400 else None)
    page.on("request", lambda r: hosts.add(urlparse(r.url).netloc))
    page.goto(base + "index.html", wait_until="networkidle")
    page.wait_for_selector("#p-note svg path.note")
    first = metrics(page)
    st = guide_state(page)
    assert st["pressed"] == [] and st["say"] == [[0, FIRST_LINE]] and st["lit"] == [], (name, st)
    if shots:
        page.screenshot(path=str(Path(shots) / f"onescreen_{name}.png"), full_page=True)
    data = {t: json.loads((Path(site) / f"note_{t}.json").read_text()) for t in TASKS}
    served = {t: page.evaluate(f"fetch('note_{t}.json').then(r => r.json())") for t in TASKS}
    assert served == data, "served note_<task>.json differ from the local build"
    worst_h, worst_w, states = first["scrollHeight"], first["scrollWidth"], 0
    for task in TASKS:
        page.click(f'#seg-task button[data-v="{task}"]')
        for arm in ARMS:
            page.click(f'#seg-arm button[data-v="{arm}"]')
            A = data[task]["arms"][arm]
            want = [A["mean"], A["paper"][0] if A["paper"] else "–", A["runs"][0]["aer"]]
            got = wait_tiles(page, want)
            assert got == want, (name, task, arm, got, want)
            for zoom in ("first", "all"):
                page.click(f'#seg-zoom button[data-v="{zoom}"]')
                m = metrics(page)
                worst_h, worst_w, states = max(worst_h, m["scrollHeight"]), max(worst_w, m["scrollWidth"]), states + 1
            n_dots = page.eval_on_selector_all("#p-score circle.ep", "e => e.length")
            assert n_dots == A["runs"][0]["eps"], (task, arm, n_dots)
    # the guide (the loop above ends on BlockedUnlockPickup, so step 1 also switches the task)
    guide = check_guide(page, data, name, shots)
    for m in guide.values():
        worst_h, worst_w, states = max(worst_h, m["scrollHeight"]), max(worst_w, m["scrollWidth"]), states + 1
    # run stepper
    page.click('#seg-task button[data-v="sc"]')
    page.click('#seg-arm button[data-v="frozen"]')
    page.click("#next")
    page.click("#next")
    assert page.text_content("#run-out") == "run 3 of 20"
    F = data["sc"]["arms"]["frozen"]
    assert wait_tiles(page, [F["mean"], F["paper"][0], F["runs"][2]["aer"]])[2] == F["runs"][2]["aer"]
    page.click("#prev")
    assert wait_tiles(page, [F["mean"], F["paper"][0], F["runs"][1]["aer"]])[2] == F["runs"][1]["aer"]
    # zoom: the first 1,000 moves
    page.click('#seg-zoom button[data-v="first"]')
    ticks = page.eval_on_selector_all("#p-note text.tick", "e => e.map(t => t.textContent)")
    assert "1,000" in ticks and "8,000" not in ticks, ticks
    page.click('#seg-zoom button[data-v="all"]')
    # the shared move readout
    page.locator("#p-note svg").scroll_into_view_if_needed()
    box = page.locator("#p-note svg").bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    r1, r2 = page.text_content("#r-note"), page.text_content("#r-score")
    assert r1.startswith("Move ") and "note" in r1 and "guesses" in r1, r1
    assert r2.startswith("episode ended at move") or r2 == "no episode has ended yet", r2
    vis = page.eval_on_selector_all("line.cross", "e => e.map(l => l.getAttribute('visibility'))")
    assert vis == ["visible", "visible"], vis
    # keyboard
    page.focus("#p-note svg")
    page.keyboard.press("Home")
    assert page.text_content("#r-note").startswith("Move 0:")
    page.keyboard.press("ArrowRight")
    assert page.text_content("#r-note").startswith("Move 10:")
    # a click on a dot of card 3 opens that run: the highest-scoring held-high run of BlockedUnlockPickup
    page.click('#seg-task button[data-v="bup"]')
    page.click('#seg-arm button[data-v="zero"]')
    runs = data["bup"]["arms"]["frozen_final"]["runs"]
    i = max(range(20), key=lambda j: (float(runs[j]["aer"]), -j))
    dot = page.locator(f'#p-level circle.pt[data-arm="frozen_final"][data-run="{i}"]')
    dot.scroll_into_view_if_needed()
    b = dot.bounding_box()
    page.mouse.click(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
    assert page.get_attribute('#seg-arm button[data-v="frozen_final"]', "aria-pressed") == "true"
    assert page.text_content("#run-out") == f"run {i + 1} of 20"
    FF = data["bup"]["arms"]["frozen_final"]
    assert wait_tiles(page, [FF["mean"], "–", runs[i]["aer"]])[2] == runs[i]["aer"]
    if shots:
        page.screenshot(path=str(Path(shots) / f"onescreen_{name}_bup_held.png"), full_page=True)
    # theme
    page.click("#theme")
    assert page.evaluate("document.documentElement.dataset.theme") == "light"
    page.click("#theme")
    assert page.evaluate("document.documentElement.dataset.theme") == "dark"
    if shots:
        page.screenshot(path=str(Path(shots) / f"onescreen_{name}_dark.png"), full_page=True)
    # the walkthrough: linked once, renders
    links = page.eval_on_selector_all('a[href="walkthrough.html"]', "e => e.length")
    assert links == 1, links
    page.goto(base + "walkthrough.html", wait_until="networkidle")
    page.wait_for_selector("#c-token .plot svg")
    wm = metrics(page)
    own = urlparse(base).netloc
    out = {"viewport": f"{w}x{h}", "first_load": first, "states_measured": states,
           "guide_steps": {n: {"scrollHeight": m["scrollHeight"], "scrollWidth": m["scrollWidth"]}
                           for n, m in guide.items()},
           "max_scrollHeight": worst_h, "height_ratio": round(worst_h / h, 3), "max_ratio": max_ratio,
           "max_scrollWidth": worst_w, "sideways_scroll": worst_w > w,
           "walkthrough_scrollHeight": wm["scrollHeight"], "walkthrough_sideways_scroll": wm["scrollWidth"] > w,
           "console_errors": errors, "failed_requests": failed, "other_hosts": sorted(hosts - {own})}
    ctx.close()
    assert out["height_ratio"] <= max_ratio, out
    assert not out["sideways_scroll"] and not out["walkthrough_sideways_scroll"], out
    assert not errors and not failed, out
    # a live Space page loads one script from the Hub itself (window.huggingface); nothing else may come from elsewhere
    assert all(hst.endswith("huggingface.co") or hst.endswith("hf.space") for hst in out["other_hosts"]), out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site", help="the local build (local/hub/explainer); its JSON files are the reference")
    ap.add_argument("--url", help="check this base URL (the live Space) instead of serving SITE")
    ap.add_argument("--chrome", help="path of a Chromium binary (default: Playwright's own)")
    ap.add_argument("--shots", help="folder for screenshots")
    a = ap.parse_args()
    srv = None
    if a.url:
        base = a.url.rstrip("/") + "/"
    else:
        srv, base = serve(a.site)
    if a.shots:
        Path(a.shots).mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=a.chrome) if a.chrome else p.chromium.launch()
        res = {name: check_viewport(browser, base, a.site, name, a.shots) for name in VIEWPORTS}
        browser.close()
    if srv:
        srv.shutdown()
    print(json.dumps({"target": "live Space" if a.url else "local build", **res}, indent=1))
    print("explainer browser check passed")


if __name__ == "__main__":
    main()
