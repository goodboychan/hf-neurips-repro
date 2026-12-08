# Repro Serif: the text face of the paper pages and the overview

`ReproSerif-Roman.woff2` (weights 400–700, 61.5 KB) and `ReproSerif-Italic.woff2` (weight 400, 28.9 KB) are a
subset of **Source Serif 4** (version 4.005, Adobe, designed by Frank Grießhammer), taken from
[adobe-fonts/source-serif](https://github.com/adobe-fonts/source-serif) at commit
`80d3f8894c09c937bebfa9011247d2e1c79fd6f4` (the variable TTFs in `VAR/`, SHA-256 checked) and built by
[`scripts/make_fonts.py`](../scripts/make_fonts.py):

```
uv run --no-project --with fonttools==4.55.0 --with brotli==1.1.0 python scripts/make_fonts.py DOWNLOAD_DIR
```

The subset keeps the characters the pages use (Latin-1, Greek, punctuation, sub- and superscripts, ±, −, ×, ≤,
≥, √, ≈), pins the optical size at 16 and drops hinting.

**Licence.** Source Serif is licensed under the SIL Open Font License 1.1, with the Reserved Font Name "Source"
([`OFL.txt`](OFL.txt), Adobe's `LICENSE.md` unchanged). A subset is a Modified Version under that licence and
may not carry the reserved name, so the family is renamed "Repro Serif" in the font files and in the pages' CSS.
The copyright and trademark notices and the licence fields stay in the files. These files, like the original,
may be used, shared and modified under the OFL; they may not be sold by themselves.

The staging scripts copy this folder's three files into each Space as `fonts/`. The pages fall back to Georgia,
Cambria or the system serif if the files are missing.
