"""Browser check of the demo page at 390 px and 1366 px (headless Chromium through Playwright).

    uv run --no-project --with playwright==1.55.0 python rl_demo/check_pages.py URL OUT_DIR [--chromium PATH]

For each width: no sideways scroll (document scrollWidth equals the viewport width) on the first view, on every
walkthrough slide, with both accordions open and after a re-score; the walkthrough's controls (next, the slide
buttons, pause) and its "Skip to the demo" link; that the try-it part is in the page without waiting for the slides;
that a re-score of a recorded program says it gives the recorded result. With prefers-reduced-motion the walkthrough
starts paused and does not advance; without it, it advances after one slide's time, holds while the mouse is over the
slides and goes on after it leaves, and stops on keyboard focus inside it and when a slide's details are opened (the
next slide closes them). On the first view: text below 4.5:1 contrast (the white labels on the layout blocks are
listed but not counted as a problem; the Hub's own header is left out), text below 12 px, the headings (one h1), the variant summary and the accordion
labels inside their boxes, and the walkthrough's title below the Hub's fixed header (a stand-in of the header's size
and place when the page is not on the Space's own host). Console errors are listed. Writes OUT_DIR/check_pages.json
and screenshots.
"""

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
CHROMIUM = os.path.expanduser("~/.cache/ms-playwright/chromium-1217/chrome-linux/chrome")


def pick_variant():
    """A variant whose first base sample holds a program with a reward above 0 (for the re-score check)."""
    with gzip.open(HERE / "records" / "recorded.json.gz", "rt") as f:
        rec = json.load(f)
    for v in rec["variants"]:
        x = rec["samples"]["base"][v["id"]][0]
        if x["has_program"] and x["reward"] > 0:
            return v["id"]
    return rec["variants"][0]["id"]


READING = r"""() => {
  const lum = (c) => { const m = c.match(/[\d.]+/g).slice(0, 3).map((v) => { v /= 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]; };
  const bg = (el) => { for (let e = el; e; e = e.parentElement) { const c = getComputedStyle(e).backgroundColor;
    const a = c.match(/[\d.]+/g); if (a && (a.length < 4 || +a[3] > 0.5)) return c; } return 'rgb(255, 255, 255)'; };
  const shown = (el) => { const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && +s.opacity > 0.05; };
  const low = [], small = [], seen = new Set();
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (w.nextNode()) {
    const el = w.currentNode.parentElement, text = w.currentNode.textContent.trim();
    if (!text || !el || seen.has(el) || el.closest('svg, #huggingface-space-header') || !shown(el)) continue;
    seen.add(el);
    const s = getComputedStyle(el), size = parseFloat(s.fontSize), b = bg(el);
    const x = lum(s.color), y = lum(b), ratio = (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05);
    const large = size >= 24 || (+s.fontWeight >= 700 && size >= 18.66);
    if (ratio < (large ? 3 : 4.5)) low.push([text.slice(0, 30), +ratio.toFixed(2), size, !!el.closest('.wt-seg')]);
    if (size < 12) small.push([text.slice(0, 30), size]);
  }
  const over = (sel) => [...document.querySelectorAll(sel)].filter((e) => e.scrollWidth > e.clientWidth + 1).length;
  return {contrast_below: low, text_below_12px: small,
          headings: [...document.querySelectorAll('h1, h2, h3, h4, h5, h6')].filter(shown).map((h) => h.tagName),
          spec_overflowing: over('.rl-spec'), accordion_labels_overflowing: over('#try .label-wrap')};
}"""

HUB_HEADER = """() => { let h = document.getElementById('huggingface-space-header'), made = false;
  if (!h) { h = document.createElement('div'); h.id = 'huggingface-space-header'; made = true;
    h.style.cssText = 'position:fixed;top:12px;right:12px;height:42px;width:min(674px, calc(100vw - 12px));z-index:20';
    document.body.appendChild(h); }
  return made; }"""


def overflow(page):
    return page.evaluate("() => [document.documentElement.scrollWidth, window.innerWidth]")


def wait_walkthrough(page, out_png):
    """Wait for the walkthrough's first slide; on a timeout save a screenshot and what the page holds, then re-raise."""
    try:
        page.wait_for_selector(".wt .wt-slide.on", timeout=60000)
    except Exception:
        page.screenshot(path=str(out_png), full_page=True)
        state = page.evaluate("""() => { const s = document.querySelector('.wt-slide.on');
          const r = s && s.getBoundingClientRect();
          return {wt: !!document.querySelector('.wt'), on: document.querySelectorAll('.wt-slide.on').length,
                  rect: r && [r.width, r.height], visibility: s && getComputedStyle(s).visibility,
                  body: document.body.innerText.slice(0, 300)}; }""")
        print("walkthrough not visible:", state, flush=True)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out", type=Path)
    ap.add_argument("--chromium", default=CHROMIUM)
    ap.add_argument("--hf-auth", action="store_true",
                    help="send the local Hugging Face login as a bearer header (a private Space's *.hf.space URL)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    vid = pick_variant()
    report = {"url": args.url, "variant_for_rescore": vid, "widths": {}, "problems": []}

    def problem(msg):
        report["problems"].append(msg)
        print("PROBLEM:", msg, flush=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chromium)
        if args.hf_auth:                     # the token stays in memory, is never printed or written, and goes
            from urllib.parse import urlsplit  # only to the Space's own host (not to fonts or CDNs)

            from huggingface_hub import get_token
            host, bearer = urlsplit(args.url).hostname, f"Bearer {get_token()}"

            def add_auth(route):
                if urlsplit(route.request.url).hostname == host:
                    route.continue_(headers={**route.request.headers, "authorization": bearer})
                else:
                    route.continue_()
        for width, height in ((390, 844), (1366, 768)):
            ctx = browser.new_context(viewport={"width": width, "height": height}, reduced_motion="reduce")
            if args.hf_auth:
                ctx.route("**/*", add_auth)
            page = ctx.new_page()
            errors = []
            page.on("console", lambda m: errors.append(f"{m.text} [{m.location.get('url', '')[:100]}]")
                    if m.type == "error" else None)
            page.on("pageerror", lambda exc: errors.append(f"{exc} [{(exc.stack or '').splitlines()[1:2]}]"))
            page.on("response", lambda resp: errors.append(f"HTTP {resp.status} {resp.url[:120]}")
                    if resp.status >= 400 else None)
            t0 = time.time()
            page.goto(args.url, wait_until="networkidle")
            wait_walkthrough(page, args.out / f"w{width}_timeout.png")
            page.wait_for_selector(".rl-models table", timeout=60000)
            r = {"load_s": round(time.time() - t0, 1)}
            r["first_view"] = overflow(page)
            r["try_in_page"] = page.evaluate("() => !!document.getElementById('try')")
            r["playing_with_reduced_motion"] = page.evaluate("() => document.querySelector('.wt').classList.contains('playing')")
            page.wait_for_timeout(800)                 # page.js darkens the code colours 200 ms after the page changes
            r["reading"] = rd = page.evaluate(READING)
            if [x for x in rd["contrast_below"] if not x[3]]:
                problem(f"{width}px: text below 4.5:1: {[x for x in rd['contrast_below'] if not x[3]][:5]}")
            if rd["text_below_12px"]:
                problem(f"{width}px: text below 12 px: {rd['text_below_12px'][:5]}")
            if rd["headings"].count("H1") != 1:
                problem(f"{width}px: headings {rd['headings']}")
            if rd["spec_overflowing"] or rd["accordion_labels_overflowing"]:
                problem(f"{width}px: variant summary or accordion label wider than its box")
            made = page.evaluate(HUB_HEADER)
            page.wait_for_timeout(200)
            r["hub_header_stand_in"] = made
            r["hub_header_bottom_title_top"] = page.evaluate(
                "() => [Math.round(document.getElementById('huggingface-space-header').getBoundingClientRect().bottom),"
                " Math.round(document.querySelector('.wt-head').getBoundingClientRect().top)]")
            if made:
                page.evaluate("() => document.getElementById('huggingface-space-header').remove()")
            if r["hub_header_bottom_title_top"][1] < r["hub_header_bottom_title_top"][0]:
                problem(f"{width}px: the Hub header covers the walkthrough's title {r['hub_header_bottom_title_top']}")
            page.screenshot(path=str(args.out / f"w{width}_top.png"))
            slides = page.locator(".wt-dot").count()
            r["slides"] = slides
            r["slide_widths"] = []
            for k in range(slides):
                page.locator(".wt-dot").nth(k).click()
                page.wait_for_timeout(150)
                on = page.evaluate("() => [...document.querySelectorAll('.wt-slide')].findIndex(s => s.classList.contains('on'))")
                inner = page.evaluate("() => { const s = document.querySelector('.wt-slide.on');"
                                      " return [s.scrollWidth, s.clientWidth]; }")
                r["slide_widths"].append([k, on] + overflow(page) + inner)
                if on != k:
                    problem(f"{width}px: slide button {k} shows slide {on}")
                if inner[0] > inner[1] + 1:
                    problem(f"{width}px: slide {k} content is wider than the slide ({inner})")
                wraps = page.evaluate("() => [...document.querySelectorAll('.wt-slide.on .wt-tabwrap')]"
                                      ".map(w => [w.scrollWidth, w.clientWidth])")
                if any(a > b + 1 for a, b in wraps):
                    problem(f"{width}px: a table on slide {k} scrolls sideways ({wraps})")
                page.locator(".wt").screenshot(path=str(args.out / f"w{width}_slide{k + 1}.png"))
            page.locator("[data-next]").click()
            r["next_from_last"] = page.evaluate("() => document.querySelector('.wt-count').textContent")
            page.locator(".wt-skip").click()
            page.wait_for_timeout(300)
            r["skip_link_try_top"] = page.evaluate("() => Math.round(document.getElementById('try').getBoundingClientRect().top)")
            if not (-5 <= r["skip_link_try_top"] <= height // 2):
                problem(f"{width}px: 'Skip to the demo' left #try at {r['skip_link_try_top']} px")
            # select the variant for the re-score
            box = page.locator("#try input[role='listbox'], #try input").nth(4)
            box.click()
            box.fill(vid)
            page.keyboard.press("Enter")
            page.wait_for_function(f"() => document.querySelector('.rl-spec') && "
                                   f"document.querySelector('#try').innerText.includes('{vid}')", timeout=20000)
            page.wait_for_timeout(800)
            for label in ("Instruction, exactly as the model saw it", "Full reply"):
                page.get_by_text(label, exact=False).first.click()
            page.wait_for_timeout(500)
            r["accordions_open"] = overflow(page)
            page.get_by_role("button", name="Re-score this program").click()
            page.wait_for_selector(".rl-check", timeout=90000)
            page.wait_for_timeout(300)
            r["rescore_text"] = page.locator(".rl-check .rl-verdict").inner_text()
            r["after_rescore"] = overflow(page)
            if "gives the recorded result" not in r["rescore_text"]:
                problem(f"{width}px: re-score says: {r['rescore_text']}")
            page.locator(".rl-check").scroll_into_view_if_needed()
            page.screenshot(path=str(args.out / f"w{width}_rescore.png"))
            page.screenshot(path=str(args.out / f"w{width}_full.png"), full_page=True)
            # Live mode: the switch shows its panel (labelled, and with its button off while Live is not on)
            page.get_by_label("Live", exact=True).check()
            live_btn = page.get_by_role("button", name="Generate one completion")
            live_btn.wait_for(state="visible", timeout=20000)
            r["live_panel"] = overflow(page)
            r["live_text"] = page.locator(".rl-note.live").first.inner_text()
            r["live_button_enabled"] = live_btn.is_enabled()
            if "not an evaluation result" not in r["live_text"]:
                problem(f"{width}px: the Live panel lacks its label")
            live_btn.scroll_into_view_if_needed()
            page.screenshot(path=str(args.out / f"w{width}_live.png"))
            page.get_by_label("Recorded", exact=True).check()
            try:
                page.get_by_role("button", name="Re-score this program").wait_for(state="visible", timeout=20000)
            except Exception:  # noqa: BLE001  playwright's TimeoutError
                problem(f"{width}px: Recorded mode does not come back after Live")
            for key in ("first_view", "accordions_open", "after_rescore", "live_panel"):
                sw, vw = r[key]
                if sw > vw:
                    problem(f"{width}px: sideways scroll at {key} ({sw} > {vw})")
            for row in r["slide_widths"]:
                if row[2] > row[3]:
                    problem(f"{width}px: sideways scroll on slide {row[0] + 1} ({row[2]} > {row[3]})")
            if r["playing_with_reduced_motion"]:
                problem(f"{width}px: the walkthrough plays under prefers-reduced-motion")
            r["console_errors"] = errors
            report["widths"][str(width)] = r
            ctx.close()
        # autoplay without reduced motion: slide 2 after one slide's time; then pause stops it
        ctx = browser.new_context(viewport={"width": 1366, "height": 768}, reduced_motion="no-preference")
        if args.hf_auth:
            ctx.route("**/*", add_auth)
        page = ctx.new_page()
        page.goto(args.url, wait_until="networkidle")
        wait_walkthrough(page, args.out / "autoplay_timeout.png")
        page.wait_for_timeout(9600)
        report["autoplay_count_after_9.6s"] = page.evaluate("() => document.querySelector('.wt-count').textContent")
        page.locator("[data-play]").click()
        page.wait_for_timeout(9600)
        report["after_pause_9.6s"] = page.evaluate("() => document.querySelector('.wt-count').textContent")
        if not report["autoplay_count_after_9.6s"].startswith("2 "):
            problem(f"autoplay: {report['autoplay_count_after_9.6s']} after 9.6 s")
        if report["after_pause_9.6s"] != report["autoplay_count_after_9.6s"]:
            problem("pause did not stop the walkthrough")
        # the mouse over the slides holds the timer; keyboard focus inside, or opening a slide's details, stops it
        count = lambda: page.evaluate("() => document.querySelector('.wt-count').textContent")  # noqa: E731
        playing = lambda: page.evaluate("() => document.querySelector('.wt').classList.contains('playing')")  # noqa: E731
        page.locator("[data-play]").click()                 # plays again; the mouse is on the controls, not the slides
        box = page.locator(".wt-stage").bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        c0 = count()
        page.wait_for_timeout(9600)
        report["under_mouse_9.6s"] = [c0, count()]
        page.mouse.move(2, 760)
        page.wait_for_timeout(9600)
        report["after_mouse_left_9.6s"] = count()
        if report["under_mouse_9.6s"][1] != c0:
            problem("the walkthrough advanced under the mouse")
        if report["after_mouse_left_9.6s"] == c0:
            problem("the walkthrough did not go on after the mouse left")
        page.evaluate("() => document.querySelector('.wt-skip').focus()")
        page.keyboard.press("Shift+Tab")                    # keyboard focus onto the walkthrough itself
        report["playing_after_keyboard_focus"] = playing()
        if report["playing_after_keyboard_focus"]:
            problem("keyboard focus inside the walkthrough did not stop it")
        summary = page.locator(".wt-slide details summary")
        if summary.count():
            k = page.evaluate("() => [...document.querySelectorAll('.wt-slide')].findIndex(s => s.querySelector('details'))")
            page.locator(".wt-dot").nth(k).click()
            page.locator("[data-play]").click()
            page.mouse.move(2, 760)
            page.locator(".wt-slide.on details summary").click()
            page.wait_for_timeout(300)
            report["playing_after_details_opened"] = playing()
            page.locator("[data-next]").click()
            page.wait_for_timeout(200)
            report["details_open_after_next"] = page.evaluate(
                "() => [...document.querySelectorAll('.wt-slide details')].some(d => d.open)")
            if report["playing_after_details_opened"] or report["details_open_after_next"]:
                problem("opening a slide's details did not stop the walkthrough, or the next slide left it open")
        ctx.close()
        browser.close()
    (args.out / "check_pages.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "widths"}, indent=1))
    for w, r in report["widths"].items():
        print(w, {k: v for k, v in r.items() if k not in ("slide_widths", "rescore_text", "live_text", "reading")})
        print(w, "reading:", {k: (v if k != "contrast_below" else [x[:3] for x in v]) for k, v in r["reading"].items()})
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
