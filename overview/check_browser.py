#!/usr/bin/env python3
"""Headless-browser check of the overview page, locally or live.

    uv run --no-project --with playwright==1.55.0 python overview/check_browser.py [URL] [--shots DIR]

Without URL it opens overview/index.html from disk. At 1366 x 768 and 390 x 844, in the light and the dark
colour scheme, it measures the page height in screens and sideways scroll (scrollWidth against the viewport),
counts the paper rows, verdict badges and links, and records console errors. With --shots it saves a
full-page screenshot of each view. Set CHROMIUM to a Chromium binary if Playwright's own is not installed.
Exit code 1 if a view scrolls sideways, has a console error or misses a row.
"""
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

args = [a for a in sys.argv[1:] if not a.startswith("--")]
shots = sys.argv[sys.argv.index("--shots") + 1] if "--shots" in sys.argv else None
if shots and shots in args:
    args.remove(shots)
url = args[0] if args else (Path(__file__).resolve().parent / "index.html").as_uri()
VIEWS = [("1366x768", 1366, 768), ("390x844", 390, 844)]

bad = 0
with sync_playwright() as p:
    kw = {"executable_path": os.environ["CHROMIUM"]} if os.environ.get("CHROMIUM") else {}
    browser = p.chromium.launch(**kw)
    print(f"page: {'overview/index.html (local file)' if url.startswith('file:') else url}")
    for scheme in ("light", "dark"):
        for name, w, h in VIEWS:
            ctx = browser.new_context(viewport={"width": w, "height": h}, color_scheme=scheme)
            page = ctx.new_page()
            errors = []
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url, wait_until="load")
            m = page.evaluate("""() => ({
                sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth,
                sh: document.documentElement.scrollHeight,
                rows: document.querySelectorAll('section.paper').length,
                badges: [...document.querySelectorAll('section.paper .badge')].map(b => b.textContent.trim()),
                links: document.querySelectorAll('a[href]').length,
                base: document.querySelector('base') && document.querySelector('base').target,
                nav: document.documentElement.innerHTML.includes('<!-- repro-nav -->'),
                bg: getComputedStyle(document.body).backgroundColor,
                widest: [...document.querySelectorAll('body *')].reduce((a, e) => {
                    const r = e.getBoundingClientRect(); return r.right > a.r ? {r: r.right, t: e.tagName + '.' + e.className} : a;
                }, {r: 0, t: ''}),
            })""")
            ok = m["sw"] <= m["cw"] and not errors and m["rows"] == 5 and m["base"] == "_blank" and m["nav"]
            bad += not ok
            print(f"{'PASS' if ok else 'FAIL'} {scheme:5} {name}: height {m['sh']} px = {m['sh'] / h:.2f} screens; "
                  f"scrollWidth {m['sw']} / viewport {m['cw']} (widest element right edge {m['widest']['r']:.0f}, "
                  f"{m['widest']['t']}); rows {m['rows']}; links {m['links']}; base target {m['base']}; "
                  f"repro-nav {m['nav']}; background {m['bg']}; console errors {len(errors)}")
            if scheme == "light" and name == "1366x768":
                print("     badges: " + " | ".join(m["badges"]))
            for e in errors:
                print("     console:", e[:200])
            if shots:
                Path(shots).mkdir(parents=True, exist_ok=True)
                page.screenshot(path=f"{shots}/overview_{scheme}_{name}.png", full_page=True)
            ctx.close()
    browser.close()
print(f"{'PASS' if not bad else 'FAIL'}: {4 - bad} of 4 views")
sys.exit(1 if bad else 0)
