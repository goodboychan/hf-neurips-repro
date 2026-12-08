# Design plan: look-and-feel pass over the paper pages and the overview (8 Dec)

Task: [`tasks/ui_aesthetic_task.md`](../tasks/ui_aesthetic_task.md) with its two amendment sections. Text is
unchanged; only the look changes. Tools: `scripts/ui_sync_pages.py` (writes the shared block and the answer
block), `scripts/ui_text_check.py` (text before and after), `scripts/ui_browser_check.py` (390 and 1366 px, light
and dark), `scripts/make_fonts.py` (the font subset).

## Brief

- Subject: logbooks of five RL paper reproductions (and a reserve), plus one overview.
- Audience: hackathon judges, ML researchers, community voters; many arrive sceptical.
- Primary job: within one screen, show what the paper claimed, what we found and where the evidence is.

## Tokens

| Name | Light | Dark | Role |
|---|---|---|---|
| Ink | `#1a202c` | `#e2e8f0` | text, headings |
| Paper | `#ffffff` | `#12171e` | page background |
| Graphite | `#4a5568` | `#a3b1c2` | secondary text: provenance, captions, the "Reproduction of" line, muted links |
| Wash | `#f4f6f9` | `#1a212b` | table heads, code |
| Rule | `#dde3ea` | `#2d3748` | hairlines, table borders, the quote's left rule |
| Link | `#2b6cb0` | `#7ab8f5` | links, focus ring |

Accents, and the only colour on the page besides links:
- verdict: verified `#276749` / `#68d391`, falsified `#c53030` / `#fc8181`, inconclusive `#975a16` / `#f6ad55`;
- the mark: paper `#f47230` (diamond or bar), ours `#257de0` (dot with interval, or bar), the colours of the
  2605.27946 gap figure (`scripts/plot_gap.py`).

All text pairs pass WCAG AA in both modes (measured: lowest 5.0:1 light, 6.6:1 dark on the pilot pages).

## Type

- **Repro Serif** (a renamed subset of Source Serif 4, SIL OFL 1.1, self-hosted in `fonts/`, 90 KB in two woff2
  files) for prose and headings. Why this face: it is a text face drawn for long reading on screens, with the
  sturdy, moderate-contrast texture of a typeset paper rather than a display serif. Its lining tabular
  figures and its ±, −, ×, ≤, ≥ and Greek letters cover the numbers these pages are made of, so a line like
  "−0.047 ± 0.050" sets in one face with digits that line up.
- System UI sans for data and navigation: tables, the provenance list, the badge, the link grid, the mark's
  labels. System mono for code.
- Scale: body 17 px (16 px under 760 px), line height 1.6; h1 1.75 em, h2 1.3 em, h3 1.08 em, weight 600.
  Nothing under 12 px (code, superscripts and the mark's labels included). Tabular lining figures everywhere.
  Titles are balanced (`text-wrap: balance`), with hyphenated compounds kept on one line; paragraphs use
  `text-wrap: pretty`.
- Measure: running text and boxes 40 rem (about 73 characters a line); tables and figures keep the page width.

## Layout

Paper page, first screen:

```
Paper title (h1, serif)
Reproduction of the Table 4 claim            ← plain line, graphite, sans
┃ ■ Falsified (reward part)                  ← verdict colour: left rule, square, word
┃ Headline line, paper against ours …        [ mark: paper ◆/▬ against ours ●/▬, honest axis ]
Also for this paper: … (link strip, sans, small)
Paper        arXiv:… · Section 6 …           ← provenance as a definition list, sans, small
Author code  pinned at fb5c6e6 on github…      (7-character hash, full hash in link and title)
Agent        …
Compute      …
──────────────────────────────────────────────
the page as before (plain-words summary, verdict card, sections)
```

Overview, one row per paper (at 1100 px and wider; below that the mark follows the headline line):

```
Question (h3, serif)       ┃ ■ Verified                      [ mark ]
Paper title · arXiv id     ┃ Headline line …
agent · compute            ┃ second line (graphite)
                           ┃ Logbook  Data  Trace   apps, extra traces, code (muted)
```

Left-aligned throughout; the Logbook, Data and Trace links sit in the same columns in every row.

## Principles

1. **One signature element: the paper-against-ours mark.** The same small SVG, drawn by one function
   (`build_overview.mark_svg`) from `overview/data.json`, sits beside the headline line on the overview and on
   the paper page. Every axis includes zero and every drawn value, with round ends; a zero line wherever zero is
   on the axis; a point for a value without an interval, a bar for a range. Paper and ours differ in shape as
   well as colour. The numbers stay in the text and in the SVG's `aria-label`.
2. **Only the verdict gets colour.** The answer block, the verdict boxes and the verdict counts carry the
   verdict colour, always next to the verdict word, in one style: a 4 px rule on the left, no tint, no radius.
   Where there is no headline (2508.18741, not on the overview) the badge stands alone as a line, without the rule. The quote and the plain-words summary are typographic
   blocks (a hairline rule, no tint).
3. **Quiet around it.** No tiles, pills, cards, shadows, gradients or motion. Hairlines and one text face.
4. **Quality floor.** Visible keyboard focus, `prefers-reduced-motion` honoured (nothing moves anyway), AA
   contrast in both modes, nothing under 12 px, link targets outside sentences at least 24 px tall, figures with
   their intrinsic size (no layout shift) and lazy loading, ids on every h2 and h3 (and on the overview's rows),
   no sideways scroll at 390 px.

## Checked against the skill's generic defaults

| Default the skill warns about | Here |
|---|---|
| Cream background, high-contrast display serif, terracotta accent | White / near-black; a text serif, not a display serif; no warm accent: colour belongs to the verdict and to the paper/ours pair |
| Near-black with one acid accent | Dark mode is a cool slate (`#12171e`), and its accents are the three verdict colours and the two data colours |
| Broadsheet hairlines, zero radius, dense columns | One reading column at 73 characters; the overview has two columns because each row is question then answer |
| SaaS card kit, identical rounded cards, soft shadows | No cards: the verdict boxes, the summary and the quote lost their tinted, rounded boxes |
| Eyebrow labels in caps, `A · B · C` meta strings, mono data labels, `→` links | No caps or eyebrows; the provenance middle-dot string became a definition list and the overview link runs a grid. The middle dots that remain are in the existing text (the link strip, the footer), which this pass does not change |
| Big number with small label as hero | Dropped (amendment): the counts are a quiet line, and the five marks are what the overview opens with |

What changed after this review: the first pilot drew the mark between the two headline lines; it made the
overview rows tall (3.1 screens) and the mark small. The mark now has its own column, aligned across rows.

After a second review of all seven pages (frontend-design and ui-ux-pro-max, 8 Dec): the verdict boxes lost
their tint so that the answer block and the verdict box share one style; the reserve page's badge lost its empty
frame; titles are balanced; the footer links and the ML Intern badge meet the target and image-size rules.

## The mark, per paper

| Paper | Mark | Axis |
|---|---|---|
| 2605.05755 | none: paper 1.000 against ours at least 0.9999924; on any axis that starts at 0 the two coincide, and a zoomed axis would inflate a 7.6e-6 difference | — |
| 2605.25267 | two panels: return gain (paper point, ours ± 1 SE) and cost change (same) | −0.1 to 0.3 and −4 to 0, zero lines |
| 2509.23209 | ranges of the four drops: paper, our seed 0, our seed 1 | 0 to 1, zero line |
| 2603.20103 | success rate at k = 10 and k = 1: paper points (about), ours with 95% intervals | 0 to 1 |
| 2605.27946 | reward advantage at steps 400–1000: paper range; ours range, with a thin line to the highest 95% upper bound | 0 to 0.15, zero line |
| 2508.18741 | none (not on the overview; badge only) | — |
