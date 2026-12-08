#!/usr/bin/env python3
"""Check that the look-and-feel pass changed no text: the six paper pages and the overview, before and after.

    python3 scripts/ui_text_check.py [--base COMMIT] [PAGE_ID ...]     (default: base e4100d9, all seven pages)

Standard library only. "Before" is the page at the base commit (the last commit before the pass), "after" the
page in the working tree. The visible text of each is the text of <body> without <script>, <style> and the
inline <svg> marks (figures, whose numbers are in their aria-label and in the text next to them), split into
words. Only these differences are allowed, each checked on its own; everything else must be the same words in
the same order:
- answer (paper pages, data-ui="answer"): added. It must be what scripts/ui_sync_pages.py writes from
  overview/data.json: the verdict badge and the overview's first headline line, word for word.
- title (paper pages): the <h1> "Reproduction of the X claim — Paper title" becomes the <h1> "Paper title" and
  a line "Reproduction of the X claim" (data-ui="title"): the same words, in a new order, without the joining
  dash, colon, comma or quotation marks.
- prov (paper pages, data-ui="prov"): the provenance paragraph becomes a definition list. Its values (<dd>) must
  be the old paragraph's words in the same order, without the middle dots and the words that became labels
  ("author code", "agent:", "compute:", "claim:"), and with each 40-character commit hash shortened to 7 (the
  full hash stays in the link and in a title attribute). The labels (<dt>) must be among Paper, Author code,
  Data, Agent, Compute and Claim. A value marked data-src="overview/data.json#agent" (or #compute) is new and
  must equal that field of data.json.
- links (overview, data-ui="links"): the link run of each row becomes the link grid. Same targets, same
  numbers in the labels; the labels themselves may change.
Also checked: every number of the old text appears as often in the new text (outside the answer block and the
data.json values of the provenance list, with commit hashes set aside); no link target is lost; <title>, <base target="_blank"> and the repro-nav footer are
unchanged; each converted paper page is exactly what ui_sync_pages.py writes; the shared-ui block is the same
in every page that has the new one. Prints one line per check and PASS/FAIL; exit code 1 on any failure.
"""
import collections
import difflib
import hashlib
import html.parser
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "overview"))
import ui_sync_pages as S  # noqa: E402
import build_overview as B  # noqa: E402

BASE = "e4100d9"
PAGES = {pid: f"{folder}/hub/index.html" for pid, folder in S.PAGES.items()}
PAGES["overview"] = "overview/index.html"
BLOCK = {"p", "div", "li", "ul", "ol", "dl", "dt", "dd", "h1", "h2", "h3", "h4", "tr", "td", "th", "table", "thead",
         "tbody", "br", "section", "figure", "figcaption", "summary", "details", "nav", "footer", "pre", "blockquote"}
SKIP = {"script", "style", "svg", "head"}
VOID = {"br", "img", "meta", "link", "base", "hr", "input", "source", "wbr"}
LABELS = {"Paper", "Author code", "Data", "Agent", "Compute", "Claim"}
LABEL_WORDS = [["author", "code"], ["agent:"], ["compute:"], ["claim:"]]
HASH40 = re.compile(r"\b[0-9a-f]{40}\b")
HEXHASH = re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,40}\b")
NUMBER = re.compile(r"[−-]?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?")

results = []


def check(ok, what):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + what)


class Page(html.parser.HTMLParser):
    """Visible text as (region, word) pairs, links as (region, href), and a few marked spots.

    A region is the data-ui value of the innermost marked element. In an old page (before) there are no
    data-ui marks; the h1 is the title region, the first unclassed <p> after it and before the first <h2> or
    <div> the provenance region (paper pages), and each <p class="links"> a links region (overview)."""

    def __init__(self, before, paper):
        super().__init__(convert_charrefs=True)
        self.before, self.paper = before, paper
        self.stack, self.skip = [], 0
        self.chunks, self.hrefs, self.titles = [], [], []
        self.dt = False
        self.dd_src = None
        self.dts, self.dd_values = [], {}
        self.seen_h2_or_div = False
        self.prov_done = False

    def region(self):
        for tag, reg in reversed(self.stack):
            if reg:
                return reg
        return None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in SKIP:
            self.skip += 1
        reg = a.get("data-ui")
        if self.before:
            if tag == "h1":
                reg = "title"
            elif tag in ("h2", "div") and self.paper:
                self.seen_h2_or_div = True
            elif (tag == "p" and self.paper and not a.get("class") and not self.seen_h2_or_div and not self.prov_done
                  and any(t == "h1" for t, _ in self.stack) is False and self.after_h1):
                reg, self.prov_done = "prov", True
            elif tag == "p" and a.get("class") == "links":
                reg = "links"
        elif tag == "h1":
            reg = "title"
        if tag == "h1":
            self.after_h1 = True
        if tag in BLOCK:
            self.chunks.append((self.region(), " "))
        if tag == "a" and "href" in a:
            self.hrefs.append((self.region(), a["href"]))
        if "title" in a and tag != "title":
            self.titles.append(a["title"])
        if tag == "dt":
            self.dt = True
        if tag == "dd":
            self.dd_src = a.get("data-src")
            self.dd_text = []
        if tag not in VOID:
            self.stack.append((tag, reg))

    after_h1 = False

    def handle_endtag(self, tag):
        if tag in SKIP:
            self.skip -= 1
        if tag == "dt":
            self.dt = False
        if tag == "dd" and self.dd_src:
            self.dd_values[self.dd_src] = " ".join("".join(self.dd_text).split())
            self.dd_src = None
        while self.stack:
            t, _ = self.stack.pop()
            if t == tag:
                break
        if tag in BLOCK:
            self.chunks.append((self.region(), " "))

    def handle_data(self, data):
        if self.skip:
            return
        reg = self.region()
        if self.dt:
            self.dts.append(data.strip())
            reg = "prov-label"
        elif self.dd_src:
            self.dd_text.append(data)
            reg = "prov-new"
        self.chunks.append((reg, data))

    def words(self, keep=lambda r: True):
        """Words of the chunks whose region passes keep(), in document order (region boundaries split words)."""
        out, cur, last = [], [], object()
        for reg, text in self.chunks:
            if not keep(reg):
                reg, text = "(skipped)", " "  # a word ends where a skipped part begins
            if reg != last:
                out += "".join(cur).split()
                cur, last = [], reg
            cur.append(text)
        out += "".join(cur).split()
        return out


def parse(text, before, paper):
    p = Page(before, paper)
    p.feed(text)
    p.close()
    return p


def strip_join(words):
    """Title words without the joining punctuation of the old one-line title."""
    out = []
    for w in words:
        w = w.strip("“”,:")
        if w and w not in ("—", "–", "-"):
            out.append(w)
    return out


def drop_labels(words):
    out, i = [], 0
    while i < len(words):
        for lab in LABEL_WORDS:
            if [w.lower() for w in words[i:i + len(lab)]] == lab:
                i += len(lab)
                break
        else:
            out.append(words[i])
            i += 1
    return out


def numbers(words):
    text = HEXHASH.sub(" ", " ".join(words))
    return collections.Counter(m.group(0).replace("−", "-").rstrip(",") for m in NUMBER.finditer(text))


def diff(a, b, n=6):
    lines = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op != "equal":
            lines.append(f"{op}: before {' '.join(a[i1:i2])[:160]!r} / after {' '.join(b[j1:j2])[:160]!r}")
    return lines[:n]


def main():
    args = sys.argv[1:]
    base = args[args.index("--base") + 1] if "--base" in args else BASE
    ids = [a for a in args if a in PAGES] or list(PAGES)
    data = json.loads((ROOT / "overview/data.json").read_text(encoding="utf-8"))
    papers = {p["id"]: p for p in data["papers"]}
    print(f"base {base} ({subprocess.run(['git', 'log', '-1', '--format=%h %s', base], cwd=ROOT, capture_output=True, text=True).stdout.strip()[:90]})")
    blocks = {}
    for pid in ids:
        rel = PAGES[pid]
        old = subprocess.run(["git", "show", f"{base}:{rel}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        new = (ROOT / rel).read_text(encoding="utf-8")
        paper = pid != "overview"
        b, a = parse(old, True, paper), parse(new, False, paper)
        converted = 'data-ui="answer"' in new if paper else 'data-ui="links"' in new
        print(f"== {pid}: {rel} ({'converted' if converted else 'not converted yet'})")
        m = re.search(r"/\* shared-ui.*?/\* end shared-ui \*/", new, re.S)
        blocks[pid] = hashlib.sha256(m.group(0).encode()).hexdigest()[:12] if m else None

        # 1. the text outside the marked regions: the same words in the same order
        main_b = b.words(lambda r: r is None)
        main_a = a.words(lambda r: r is None)
        d = diff(main_b, main_a)
        check(not d, f"{pid}: text outside the marked regions identical ({len(main_b)} words before, {len(main_a)} after)"
              + ("".join("\n     " + x for x in d)))
        if not converted:
            continue

        if paper:
            # 2. answer block: exactly what ui_sync_pages.py writes from data.json
            check(S.expected(pid, new, papers) == new,
                  f"{pid}: page is exactly what ui_sync_pages.py writes (shared-ui block, answer block, data.json values)")
            ans = a.words(lambda r: r == "answer")
            p = papers.get(pid)
            want = (B.badge(p) if p else S.reserve_answer(S.PAGES[pid]))
            want_words = re.sub(r"<[^>]+>", " ", want).split() + (B.html.unescape(B.html.escape(p["headline"][0])).split() if p else [])
            want_words = [B.html.unescape(w) for w in want_words]
            check(ans == want_words, f"{pid}: answer block = badge '{' '.join(want_words[:4])}…' and "
                  + ("the overview's first headline line (data.json)" if p else "no headline (not on the overview)")
                  + f", {len(ans)} words")
            # 3. title: same words, new order
            tb, ta = strip_join(b.words(lambda r: r == "title")), strip_join(a.words(lambda r: r == "title"))
            check(sorted(tb) == sorted(ta), f"{pid}: title: the same {len(tb)} words in a new order ('{' '.join(ta)[:90]}')"
                  + ("" if sorted(tb) == sorted(ta) else f"; before only {sorted((collections.Counter(tb) - collections.Counter(ta)).elements())}, after only {sorted((collections.Counter(ta) - collections.Counter(tb)).elements())}"))
            # 4. provenance: the old words in order, minus labels and middle dots, hashes shortened
            full = [h for h in a.titles if HASH40.fullmatch(h)]
            pb = [w for w in drop_labels(b.words(lambda r: r == "prov")) if w != "·"]
            pb = [HASH40.sub(lambda m: m.group(0)[:7] if m.group(0) in full else m.group(0), w).rstrip(",") for w in pb]
            pa = [w.rstrip(",") for w in a.words(lambda r: r == "prov") if w != "·"]
            d = diff(pb, pa)
            check(not d, f"{pid}: provenance values are the old paragraph's {len(pb)} words in order "
                  f"({len(full)} hash(es) shortened to 7 characters)" + "".join("\n     " + x for x in d))
            check(set(a.dts) <= LABELS, f"{pid}: provenance labels {a.dts}")
            for src, val in a.dd_values.items():
                field = src.split("#")[1]
                check(p and val == p[field], f"{pid}: provenance '{field}' = data.json: '{val}'")
            hrefs_full = [h for _, h in a.hrefs if any(h.endswith(("/commit/" + f, "/tree/" + f)) for f in full)]
            check(len(hrefs_full) == len(full), f"{pid}: each shortened hash links to its full commit or Hub revision "
                  f"({len(hrefs_full)})")
        else:
            # overview: link runs became link grids
            def per_row(pg):
                rows, cur = [], None
                for reg, h in pg.hrefs:
                    if reg == "links":
                        if cur is None:
                            cur = []
                            rows.append(cur)
                        cur.append(h)
                    else:
                        cur = None
                return rows
            rb, ra = per_row(b), per_row(a)
            check(len(rb) == len(ra) == 5 and all(sorted(x) == sorted(y) for x, y in zip(rb, ra)),
                  f"overview: each of the {len(rb)} rows keeps its {', '.join(str(len(x)) for x in rb)} link targets")
            nb, na = numbers(b.words(lambda r: r == "links")), numbers(a.words(lambda r: r == "links"))
            check(nb == na, f"overview: numbers in the link labels unchanged: {dict(nb)}")
            lb, la = " ".join(b.words(lambda r: r == "links")), " ".join(a.words(lambda r: r == "links"))
            print(f"     link labels before: {len(b.words(lambda r: r == 'links'))} words; after: "
                  f"{len(a.words(lambda r: r == 'links'))} words (Paper Space → Logbook, Results dataset → Data, "
                  f"Agent trace → Trace; no middle dots)" if lb != la else "     link labels unchanged")

        # 5. numbers: every old number as often as before (outside the added answer block)
        nb, na = numbers(b.words()), numbers(a.words(lambda r: r not in ("answer", "prov-new")))
        lost, gained = nb - na, na - nb
        check(not lost and not gained, f"{pid}: every number of the old text appears as often ({sum(nb.values())} "
              f"numbers, {len(nb)} distinct)" + (f"; fewer: {dict(lost)}" if lost else "") + (f"; more: {dict(gained)}" if gained else ""))
        # 6. links kept; title, base and footer unchanged
        hb, ha = {h for _, h in b.hrefs}, {h for _, h in a.hrefs}
        check(hb <= ha, f"{pid}: no link target lost ({len(hb)} before, {len(ha)} after"
              + (f"; added: {sorted(ha - hb)}" if ha - hb else "") + ")" + (f"; lost: {sorted(hb - ha)}" if hb - ha else ""))
        t = lambda s: re.search(r"<title>(.*?)</title>", s).group(1)  # noqa: E731
        foot = lambda s: s[s.index("<!-- repro-nav -->"):s.index("</footer>")]  # noqa: E731
        check(t(old) == t(new) and '<base target="_blank">' in new and foot(old) == foot(new),
              f"{pid}: <title>, <base target=\"_blank\"> and the repro-nav footer unchanged")

    new_blocks = {pid: h for pid, h in blocks.items() if h and "Repro Serif" in
                  (ROOT / PAGES[pid]).read_text(encoding="utf-8").split("/* end shared-ui */")[0]}
    check(len(set(new_blocks.values())) <= 1,
          f"shared-ui block identical in the {len(new_blocks)} pages that have the new one ({', '.join(new_blocks)}; sha256 "
          f"{next(iter(new_blocks.values()), '-')})" + (f"; old block still in: {', '.join(set(blocks) - set(new_blocks))}"
                                                          if set(blocks) - set(new_blocks) else ""))
    n_fail = results.count(False)
    print(f"{'PASS' if not n_fail else 'FAIL'}: {results.count(True)} of {len(results)} checks pass")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
