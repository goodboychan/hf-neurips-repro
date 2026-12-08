#!/usr/bin/env python3
"""Headless-browser check of the paper pages and the overview, locally or live.

    uv run --no-project --with playwright==1.55.0 python scripts/ui_browser_check.py NAME=TARGET [NAME=TARGET ...]
        [--shots DIR] [--full]

TARGET is a staged Space folder (served from 127.0.0.1, as the static Space serves it: index.html with
results/ and fonts/ beside it) or an https:// URL of the live page. Set CHROMIUM to a Chromium binary if
Playwright's own is not installed.

For each page, in the light and the dark colour scheme, at 1366 x 768 and 390 x 844, it records:
- sideways scroll: document scrollWidth against the viewport width;
- console errors, page errors and failed requests (any response of 400 or more; the local server has no
  favicon.ico, so that one request is not counted);
- whether the self-hosted text face (Repro Serif) loaded, when the page declares it;
- text contrast: every visible element with its own text (SVG text included) against the background it
  sits on, by the WCAG 2.1 formula; AA needs 4.5:1, or 3:1 for large text (24 px, or 18.66 px bold);
- the measure: the median number of characters per line of the running-text paragraphs;
- the smallest text: every visible text run's font size as drawn (SVG text scaled by its SVG's drawn width),
  with the runs under 12 px;
- link targets outside sentences (link grid, provenance list, table of contents, link strip, footer links): their height, with those under 24 px (WCAG 2.2, 2.5.8);
- images (figures and the badge): <img> without width and height attributes, and images that fail to load after scrolling through
  the page (lazy-loaded figures load on the way);
- base target and the repro-nav footer.
With --shots it saves the first screen of each view (and with --full the whole page) as PNG.
Exit code 1 if a view scrolls sideways, has an error or a failed request, misses the face it declares, has
text below AA or under 12 px, a link target outside sentences under 24 px, or a figure without its size or
not loaded.
"""
import functools
import http.server
import os
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

VIEWS = [("1366", 1366, 768), ("390", 390, 844)]

MEASURE_JS = r"""() => {
  const parse = c => { const m = c.match(/rgba?\(([^)]+)\)/); if (!m) return null;
    const v = m[1].split(/[ ,\/]+/).filter(Boolean).map(Number); return [v[0], v[1], v[2], v.length > 3 ? v[3] : 1]; };
  const over = (top, bot) => { const a = top[3]; return [0,1,2].map(i => top[i]*a + bot[i]*(1-a)).concat([1]); };
  const lin = x => { x /= 255; return x <= 0.03928 ? x/12.92 : Math.pow((x+0.055)/1.055, 2.4); };
  const L = c => 0.2126*lin(c[0]) + 0.7152*lin(c[1]) + 0.0722*lin(c[2]);
  const ratio = (a, b) => { const x = L(a), y = L(b); return (Math.max(x,y)+0.05)/(Math.min(x,y)+0.05); };
  const bgOf = el => { const stack = []; for (let e = el; e && e.nodeType === 1; e = e.parentElement) {
      const c = parse(getComputedStyle(e).backgroundColor); if (c && c[3] > 0) { stack.push(c); if (c[3] === 1) break; } }
    let bg = [255,255,255,1]; const root = parse(getComputedStyle(document.documentElement).backgroundColor);
    if (!stack.length || stack[stack.length-1][3] < 1) bg = root && root[3] === 1 ? root : (matchMedia('(prefers-color-scheme: dark)').matches ? [18,23,30,1] : bg);
    for (let i = stack.length - 1; i >= 0; i--) bg = over(stack[i], bg); return bg; };
  const fails = []; let n = 0, min = 99, minAt = '';
  for (const el of document.querySelectorAll('body *')) {
    if (['SCRIPT','STYLE','svg'].includes(el.tagName)) continue;
    const own = [...el.childNodes].some(t => t.nodeType === 3 && t.textContent.trim());
    if (!own) continue;
    const r = el.getBoundingClientRect(); const cs = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || cs.visibility === 'hidden' || cs.display === 'none') continue;
    if (el.closest('details:not([open])') && !el.closest('summary')) continue;
    const svgText = el instanceof SVGElement;
    let fg = parse(svgText ? cs.fill : cs.color); if (!fg) continue;
    const bg = bgOf(svgText ? el.closest('svg').parentElement : el); fg = over(fg, bg);
    const size = parseFloat(cs.fontSize), bold = parseInt(cs.fontWeight) >= 700;
    const large = size >= 24 || (size >= 18.66 && bold);
    const k = ratio(fg, bg); n++;
    const at = el.tagName.toLowerCase() + (el.className && typeof el.className === 'string' ? '.' + el.className.split(' ')[0] : '')
               + ' "' + el.textContent.trim().slice(0, 40) + '"';
    if (k < min) { min = k; minAt = at; }
    if (k < (large ? 3 : 4.5)) fails.push(at + ' ' + k.toFixed(2));
  }
  let minPx = 99, minPxAt = ''; const small = [];
  for (const el of document.querySelectorAll('body *')) {
    if (['SCRIPT','STYLE'].includes(el.tagName)) continue;
    if (![...el.childNodes].some(t => t.nodeType === 3 && t.textContent.trim())) continue;
    const r = el.getBoundingClientRect(); const cs = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || cs.display === 'none') continue;
    if (el.closest('details:not([open])') && !el.closest('summary')) continue;
    let px = parseFloat(cs.fontSize);
    if (el instanceof SVGElement) { const svg = el.closest('svg'); const vb = svg.viewBox.baseVal;
      if (vb && vb.width) px *= svg.getBoundingClientRect().width / vb.width; }
    const at = el.tagName.toLowerCase() + ' "' + el.textContent.trim().slice(0, 30) + '"';
    if (px < minPx) { minPx = px; minPxAt = at; }
    if (px < 11.95) small.push(at + ' ' + px.toFixed(1) + 'px');
  }
  const targets = [...document.querySelectorAll('.links a, dl.prov a, nav.toc a, p.artifacts a, p.foot a, footer a')]
    .filter(a => a.getBoundingClientRect().height > 0);
  const shortT = targets.filter(a => a.getBoundingClientRect().height < 23.95)
    .map(a => '"' + a.textContent.trim().slice(0, 24) + '" ' + a.getBoundingClientRect().height.toFixed(1) + 'px');
  const imgs = [...document.querySelectorAll('img')];
  const noSize = imgs.filter(i => !i.getAttribute('width') || !i.getAttribute('height')).map(i => i.getAttribute('src'));
  const broken = imgs.filter(i => !(i.complete && i.naturalWidth > 0)).map(i => i.getAttribute('src'));
  const lines = [];
  for (const p of document.querySelectorAll('body > p, body > ul > li, body > ol > li, body > div > p, section > p')) {
    if (p.closest('table,.summary,.answer,.paper,footer') || p.classList.contains('artifacts') || p.classList.contains('kind')) continue;
    const cs = getComputedStyle(p); const lh = parseFloat(cs.lineHeight); const h = p.getBoundingClientRect().height;
    const nl = Math.round(h / lh); const chars = p.textContent.replace(/\s+/g, ' ').trim().length;
    if (nl >= 3) lines.push(chars / nl);
  }
  lines.sort((a, b) => a - b);
  const face = [...document.fonts].filter(f => f.family.replace(/"/g, '') === 'Repro Serif');
  return {sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth,
          sh: document.documentElement.scrollHeight, n, min, minAt, fails,
          measure: lines.length ? lines[Math.floor(lines.length / 2)] : 0, nPara: lines.length,
          minPx, minPxAt, small, nTargets: targets.length, shortT, minTarget: Math.min(...targets.map(a => a.getBoundingClientRect().height), 99),
          nImg: imgs.length, noSize, broken,
          faceDeclared: face.length, faceLoaded: face.filter(f => f.status === 'loaded').length,
          bodyFont: getComputedStyle(document.body).fontFamily.split(',')[0],
          bg: getComputedStyle(document.body).backgroundColor,
          base: document.querySelector('base') && document.querySelector('base').target,
          nav: document.documentElement.innerHTML.includes('<!-- repro-nav -->')};
}"""


def serve(folder):
    handler = functools.partial(type("Quiet", (http.server.SimpleHTTPRequestHandler,),
                                     {"log_message": lambda *a: None}), directory=str(folder))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/index.html"


def main():
    args = sys.argv[1:]
    shots = args[args.index("--shots") + 1] if "--shots" in args else None
    full = "--full" in args
    targets = [a for a in args if "=" in a and not a.startswith("--")]
    bad = total = 0
    servers = []
    with sync_playwright() as pw:
        kw = {"executable_path": os.environ["CHROMIUM"]} if os.environ.get("CHROMIUM") else {}
        browser = pw.chromium.launch(**kw)
        for t in targets:
            name, target = t.split("=", 1)
            if target.startswith("http"):
                url = target
            else:
                httpd, url = serve(Path(target).resolve())
                servers.append(httpd)
            print(f"== {name}: {target if target.startswith('http') else 'staged folder ' + Path(target).name + ' (local server)'}")
            for scheme in ("light", "dark"):
                for vname, w, h in VIEWS:
                    ctx = browser.new_context(viewport={"width": w, "height": h}, color_scheme=scheme)
                    page = ctx.new_page()
                    errors = []
                    page.on("console", lambda m: errors.append("console: " + m.text)
                            if m.type == "error" and "favicon.ico" not in (m.location or {}).get("url", "") else None)
                    page.on("pageerror", lambda e: errors.append("pageerror: " + str(e)))
                    page.on("response", lambda r: errors.append(f"HTTP {r.status}: {r.url}")
                            if r.status >= 400 and not r.url.endswith("/favicon.ico") else None)
                    page.goto(url, wait_until="networkidle")
                    page.evaluate("document.fonts.ready.then(() => true)")
                    page.evaluate("""async () => { for (let y = 0; y < document.documentElement.scrollHeight; y += 600) {
                        window.scrollTo(0, y); await new Promise(r => setTimeout(r, 60)); }
                        window.scrollTo(0, document.documentElement.scrollHeight);
                        await Promise.race([Promise.all([...document.images].map(i => i.complete ? 0 :
                            new Promise(r => { i.addEventListener('load', r); i.addEventListener('error', r); }))),
                            new Promise(r => setTimeout(r, 10000))]);
                        window.scrollTo(0, 0); }""")
                    page.wait_for_load_state("networkidle")
                    m = page.evaluate(MEASURE_JS)
                    face_ok = m["faceDeclared"] == 0 or m["faceLoaded"] >= 1
                    ok = (m["sw"] <= m["cw"] and not errors and face_ok and not m["fails"] and not m["small"]
                          and not m["shortT"] and not m["noSize"] and not m["broken"])
                    bad += not ok
                    total += 1
                    print(f"{'PASS' if ok else 'FAIL'} {scheme:5} {vname:>4}: scrollWidth {m['sw']} / {m['cw']}; height "
                          f"{m['sh'] / h:.2f} screens; errors {len(errors)}; face {m['bodyFont']} "
                          f"({m['faceLoaded']} of {m['faceDeclared']} faces loaded); contrast min {m['min']:.2f} over "
                          f"{m['n']} text elements ({m['minAt']}), {len(m['fails'])} below AA; measure "
                          f"{m['measure']:.0f} characters per line (median of {m['nPara']} paragraphs); "
                          f"smallest text {m['minPx']:.1f} px ({m['minPxAt']}), {len(m['small'])} runs under 12 px; link targets "
                          f"outside sentences {m['nTargets']}, smallest {m['minTarget']:.1f} px, {len(m['shortT'])} under 24 px; "
                          f"figures {m['nImg']}, {len(m['noSize'])} without size, {len(m['broken'])} not loaded; "
                          f"background {m['bg']}; base {m['base']}; repro-nav {m['nav']}")
                    for e in errors[:8]:
                        print("     " + e[:220])
                    for f in m["fails"][:8]:
                        print("     below AA: " + f)
                    for f in m["small"][:6]:
                        print("     under 12 px: " + f)
                    for f in m["shortT"][:6]:
                        print("     target under 24 px: " + f)
                    for f in m["noSize"] + m["broken"]:
                        print("     figure without size or not loaded: " + f)
                    if shots:
                        Path(shots).mkdir(parents=True, exist_ok=True)
                        page.screenshot(path=f"{shots}/{name}_{scheme}_{vname}.png")
                        if full:
                            page.screenshot(path=f"{shots}/{name}_{scheme}_{vname}_full.png", full_page=True)
                    ctx.close()
        browser.close()
    for s in servers:
        s.shutdown()
    print(f"{'PASS' if not bad else 'FAIL'}: {total - bad} of {total} views")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
