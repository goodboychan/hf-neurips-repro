#!/usr/bin/env python3
"""Build the two self-hosted font files of the pages (fonts/), a renamed subset of Source Serif 4.

    uv run --no-project --with fonttools==4.55.0 --with brotli==1.1.0 python scripts/make_fonts.py DOWNLOAD_DIR

DOWNLOAD_DIR must hold the two variable TTFs and LICENSE.md of adobe-fonts/source-serif at commit SRC_COMMIT
(release branch, version 4.005); the script prints the URLs if a file is missing and stops if a SHA-256 differs.

What it does, per file:
- Roman: keeps the weight axis from 400 to 700 and pins the optical size at 16 (text size); Italic: one
  instance, weight 400, optical size 16. Bold italic is rare on the pages and is left to the browser.
- Keeps only the characters the pages use (Latin-1, Greek, the punctuation, sub/superscripts and math signs
  listed in UNICODES) and the features kern, liga, tnum, lnum, pnum, onum, sups, subs, ccmp, mark, mkmk, locl.
- Renames the family to "Repro Serif": Source Serif is licensed under the SIL OFL 1.1 with the Reserved Font
  Name "Source", and a subset is a Modified Version, which may not carry that name. The copyright notice
  and trademark notices (name IDs 0, 7) and the licence fields (13, 14) are kept, and no naming record carries
  "Source"; fonts/OFL.txt is Adobe's LICENSE.md unchanged.
Writes fonts/ReproSerif-Roman.woff2 and fonts/ReproSerif-Italic.woff2 and prints their sizes.
"""
import hashlib
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

SRC_COMMIT = "80d3f8894c09c937bebfa9011247d2e1c79fd6f4"
BASE = f"https://github.com/adobe-fonts/source-serif/raw/{SRC_COMMIT}/"
FILES = {
    "VAR/SourceSerif4Variable-Roman.ttf": "14d360ee1b76655da9276628b229e11671bc1f5d1083636144db6677d452cf55",
    "VAR/SourceSerif4Variable-Italic.ttf": "6a059a64838978d54e8fab71ed86b0d82e948c0e12b2664d0c15166326dcff82",
    "LICENSE.md": "c21d7293d87b6d7ab1d0229a2f55b77f33a7613a6a4e66f6693d68d7d8d09464",
}
UNICODES = ("0020-007E 00A0-00FF 0131 0152-0153 02C6 02DA 02DC 0300-0304 0391-03A9 03B1-03C9 2010-2027 2030 "
            "2039-203A 2070-209F 2190-2193 2208 2212 2215 221A 221E 2248 2260 2264-2265 2016 27E8-27E9")
FEATURES = ["kern", "liga", "tnum", "lnum", "pnum", "onum", "sups", "subs", "ccmp", "mark", "mkmk", "locl"]
FAMILY = "Repro Serif"
NAMING_IDS = {1, 2, 3, 4, 6, 16, 17, 18, 20, 21, 22, 25}  # the font's names; 0 and 7 are notices and stay
OUT = Path(__file__).resolve().parent.parent / "fonts"


def unicodes():
    out = []
    for part in UNICODES.split():
        lo, _, hi = part.partition("-")
        out += range(int(lo, 16), int(hi or lo, 16) + 1)
    return out


def build(src, limits, style, out):
    font = instancer.instantiateVariableFont(TTFont(src), limits)
    opts = subset.Options()
    opts.flavor = "woff2"
    opts.layout_features = FEATURES
    opts.name_IDs = ["*"]
    opts.hinting = False
    opts.desubroutinize = True
    sub = subset.Subsetter(opts)
    sub.populate(unicodes=unicodes())
    sub.subset(font)
    name = font["name"]
    ps = f"ReproSerif-{style}"
    for nid, value in {1: FAMILY, 2: "Italic" if style == "Italic" else "Regular", 3: f"{ps};{SRC_COMMIT[:7]}",
                       4: f"{FAMILY} {style}" if style == "Italic" else FAMILY, 6: ps,
                       25: ps.replace("-", "")}.items():
        if nid != 25 or name.getName(25, 3, 1, 0x409):
            name.setName(value, nid, 3, 1, 0x409)
    name.names = [r for r in name.names if r.platformID == 3]
    for r in name.names:  # names of the variable instances (IDs from 256), e.g. SourceSerif4Variable-SmTextRegular
        if r.nameID >= 256:
            r.string = r.toUnicode().replace("SourceSerif4Variable", "ReproSerif").replace("Source Serif 4", FAMILY)
    for r in name.names:
        if (r.nameID in NAMING_IDS or r.nameID >= 256) and "Source" in r.toUnicode():
            sys.exit(f"name ID {r.nameID} still carries the reserved name: {r.toUnicode()}")
    if "STAT" in font:  # its axis-value names point at name IDs the subset dropped
        del font["STAT"]
    font.flavor = "woff2"
    font.save(out)
    print(f"{out.relative_to(OUT.parent)}: {out.stat().st_size:,} bytes, {len(font.getGlyphOrder())} glyphs")


def main():
    dl = Path(sys.argv[1])
    for rel, sha in FILES.items():
        p = dl / Path(rel).name
        if not p.is_file():
            sys.exit(f"missing {p}: download {BASE}{rel}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != sha:
            sys.exit(f"{p}: SHA-256 {got}, expected {sha}")
    OUT.mkdir(exist_ok=True)
    build(dl / "SourceSerif4Variable-Roman.ttf", {"wght": (400, 700), "opsz": 16}, "Roman", OUT / "ReproSerif-Roman.woff2")
    build(dl / "SourceSerif4Variable-Italic.ttf", {"wght": 400, "opsz": 16}, "Italic", OUT / "ReproSerif-Italic.woff2")
    (OUT / "OFL.txt").write_bytes((dl / "LICENSE.md").read_bytes())
    print("fonts/OFL.txt: Adobe's LICENSE.md, unchanged")


if __name__ == "__main__":
    main()
