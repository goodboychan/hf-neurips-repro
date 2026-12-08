#!/usr/bin/env python3
"""Write the shared-ui block and the answer block into the paper pages (papers/*/hub/index.html).

    python3 scripts/ui_sync_pages.py [PAPER_ID ...]     # default: all six pages; --check: change nothing, exit 1 if a
                                                         # page differs from what this script would write

Standard library only. Run overview/build_overview.py first: everything comes from there.
1. The text from "/* shared-ui" to "/* end shared-ui */" in the page's <style> becomes SHARED_UI of
   overview/build_overview.py, the block the overview renders too, so the seven pages carry one block.
2. The text between "<!-- answer:" and "<!-- end answer -->" becomes build_overview.answer_html() for the paper
   in overview/data.json: its verdict badge, the overview's first headline line (paper against ours) and the
   same mark. 2508.18741 (the reserve, not on the overview) gets the badge only, its verdict read from the
   status line of its README.
3. Each <dd data-src="overview/data.json#agent"> or "#compute" gets that field of the paper in data.json.
4. Every <h2> and <h3> without an id gets one, made from its text (ids already there stay), so that a section
   can be linked to.
5. Every <img src="results/..."> gets width and height attributes, the intrinsic size of the file (SVG: its
   width and height in pt times 4/3; PNG: its pixel size), and loading="lazy": on every page the figures start
   below the first screen. The figure files are not touched. The "Built with ML Intern" badge at the foot of two
   pages gets its size too (BADGES).
A page without the answer markers is left alone (pages are converted one at a time).
"""
import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "overview"))
import build_overview as B  # noqa: E402

PAGES = {
    "2605.05755": "papers/2605.05755-icrl-transformer-theory",
    "2605.25267": "papers/2605.25267-q-barrier-safe-icrl",
    "2509.23209": "papers/2509.23209-cv-icrl",
    "2603.20103": "papers/2603.20103-fb-spectral-alignment",
    "2605.27946": "papers/2605.27946-synthetic-gradients-bandit",
    "2508.18741": "papers/2508.18741-soft-brm-statistical-complexity",
}
BADGES = {"https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg": (205, 36)}  # its <svg> size, 8 Dec
OPEN, CLOSE = "<!-- answer: from overview/data.json, written by scripts/ui_sync_pages.py -->", "<!-- end answer -->"


def reserve_answer(folder):
    """2508.18741: the badge only, as a plain line (no frame: there is no headline to frame). Its verdict is the bold
    word of the README status line."""
    status = re.search(r"^- Status: \*\*(?:done — )?(\w+)\*\*", (ROOT / folder / "README.md").read_text(encoding="utf-8"),
                       re.M).group(1)
    p = dict(verdict=status, qualifier="", verdict_text=status)
    return "\n".join([f'<div class="answer bare {status}" data-ui="answer">', f'<p class="verdict-line">{B.badge(p)}</p>',
                      '</div>'])


def heading_ids(text):
    used = set(re.findall(r'\bid="([^"]+)"', text))

    def add(m):
        tag, attrs, inner = m.groups()
        if re.search(r"\bid=", attrs):
            return m.group(0)
        words = re.sub(r"[^a-z0-9]+", " ", B.html.unescape(re.sub(r"<[^>]+>", " ", inner)).lower()).split()
        slug = "-".join(words[:6]) or tag
        sid, k = slug, 2
        while sid in used:
            sid, k = f"{slug}-{k}", k + 1
        used.add(sid)
        return f'<{tag} id="{sid}"{attrs}>{inner}</{tag}>'
    return re.sub(r"<(h[23])((?:\s[^>]*)?)>(.*?)</\1>", add, text, flags=re.S)


def intrinsic(path):
    if path.suffix == ".png":
        w, h = struct.unpack(">II", path.read_bytes()[16:24])
        return w, h
    head = re.search(r"<svg\b[^>]*>", path.read_text(encoding="utf-8")).group(0)
    size = []
    for k in ("width", "height"):
        v, unit = re.search(rf'\b{k}="([\d.]+)(pt|px)?"', head).groups()
        size.append(round(float(v) * (4 / 3 if unit == "pt" else 1)))
    return tuple(size)


def figure_sizes(text, folder):
    def fix(m):
        tag = m.group(0)
        src = re.search(r'src="([^"]+)"', tag).group(1)
        w, h = BADGES[src] if src in BADGES else intrinsic(ROOT / folder / src)
        tag = re.sub(r'\s(width|height|loading)="[^"]*"', "", tag)
        return tag.replace(f'src="{src}"', f'src="{src}" width="{w}" height="{h}" loading="lazy"', 1)
    badges = "|".join(re.escape(b) for b in BADGES)
    return re.sub(rf'<img\b[^>]*\bsrc="(?:results/[^"]+|{badges})"[^>]*>', fix, text)


def expected(pid, text, papers):
    folder = PAGES[pid]
    if OPEN not in text:
        return text
    a, b = text.index("/* shared-ui"), text.index("/* end shared-ui */") + len("/* end shared-ui */")
    text = text[:a] + B.SHARED_UI + text[b:]
    p = papers.get(pid)
    block = B.answer_html(p) if p else reserve_answer(folder)
    a, b = text.index(OPEN) + len(OPEN), text.index(CLOSE)
    text = text[:a] + "\n" + block + "\n" + text[b:]
    if p:
        for field in ("agent", "compute"):
            text = re.sub(rf'(<dd data-src="overview/data\.json#{field}">)[^<]*(</dd>)',
                          lambda m: m.group(1) + B.html.escape(p[field]) + m.group(2), text)
    return figure_sizes(heading_ids(text), folder)


def main():
    check = "--check" in sys.argv
    ids = [a for a in sys.argv[1:] if not a.startswith("--")] or list(PAGES)
    papers = {p["id"]: p for p in json.loads((ROOT / "overview/data.json").read_text(encoding="utf-8"))["papers"]}
    bad = 0
    for pid in ids:
        path = ROOT / PAGES[pid] / "hub/index.html"
        old = path.read_text(encoding="utf-8")
        new = expected(pid, old, papers)
        state = "unchanged" if new == old else "differs" if check else "written"
        if new != old:
            bad += 1
            if not check:
                path.write_text(new, encoding="utf-8")
        print(f"{pid}: {state} ({'answer block' if OPEN in new else 'no answer markers yet'})")
    sys.exit(1 if check and bad else 0)


if __name__ == "__main__":
    main()
