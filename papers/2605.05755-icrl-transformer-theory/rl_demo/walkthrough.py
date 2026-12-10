"""The walkthrough on top of the demo: at most 7 slides, one claim each, built as plain HTML from records/facts.json.

Every number on a slide is a fact of facts.json (written by build_data.py from committed files: the variants, the
verifier, the evaluation outputs and evaluate.py's analysis, the audit, the validation runs); none is typed here.
build(facts) returns the HTML; walkthrough/walkthrough.css and walkthrough/walkthrough.js style it and run the
controls (previous, pause/play, next, one button per slide, arrow keys; no motion under prefers-reduced-motion).
walkthrough/page.js runs once on page load (launch(js=...)): it keeps the light theme and darkens the code
viewer's lightest syntax colours.
"""

import html
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSS = (HERE / "walkthrough" / "walkthrough.css").read_text()
JS = (HERE / "walkthrough" / "walkthrough.js").read_text()
PAGE_JS = (HERE / "walkthrough" / "page.js").read_text()    # launch(js=...): light theme, code colours

HUB = "https://huggingface.co"
REPO = "https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory"
LINKS = {   # name: (url, published). The dataset and the model were published by the rl_env session on 2026-12-06.
    "dataset": (f"{HUB}/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755", True),
    "model": (f"{HUB}/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507", True),
    "harbor": (f"{HUB}/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755", True),
    "agents": (f"{HUB}/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials", True),  # 2026-12-10
    "rl_env": (f"{REPO}/rl_env", True),
    "demo": (f"{REPO}/rl_demo", True),
    "paper": ("https://arxiv.org/abs/2605.05755", True),
}
BLOCK_COLORS = {"x": "#257de0", "xn": "#00b894", "r": "#f2a600", "g": "#ee7fac", "aux": "#bdbdbd",
                "one": "#191919", "lam": "#6a4ce2", "w": "#f47230"}
BASE, TRAINED = "#257de0", "#f47230"     # categorical slots 1 and 2 (validated together, light surface)
# The control icons: chevrons move between slides, a triangle or two bars start and stop playing (text glyphs made the
# play and next buttons look the same while paused).
_SVG = '<svg class="{}" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" focusable="false">{}</svg>'
_LINE = 'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
ICONS = {"prev": _SVG.format("i-prev", f'<path d="M10 3 5 8l5 5" {_LINE}/>'),
         "next": _SVG.format("i-next", f'<path d="m6 3 5 5-5 5" {_LINE}/>'),
         "pause": _SVG.format("i-pause", '<rect x="3.5" y="3" width="3" height="10" rx="1" fill="currentColor"/>'
                                         '<rect x="9.5" y="3" width="3" height="10" rx="1" fill="currentColor"/>'),
         "play": _SVG.format("i-play", '<path d="M5 3.2v9.6a.6.6 0 0 0 .92.5l7.2-4.8a.6.6 0 0 0 0-1l-7.2-4.8A.6.6 0 0 0 '
                                       '5 3.2z" fill="currentColor"/>')}


def e(s):
    return html.escape(str(s), quote=True)


def t(facts, key):
    """The text of a fact; a missing fact is an error (every number must come from facts.json)."""
    return e(facts[key]["text"])


def _lum(hex_color):
    c = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def dark_label(color):
    """True if a block of this colour needs a near-black label (white is below 4.5:1 and near-black is not)."""
    L = _lum(color)
    return 1.05 / (L + 0.05) < 4.5 and (L + 0.05) / (_lum("#191919") + 0.05) >= 4.5


def layout_strip(blocks, label):
    """The rows of a prompt as one strip, each block a segment as wide as its rows (at least a label's width)."""
    total = blocks[-1]["stop"]
    segs = []
    for b in blocks:
        rows = b["stop"] - b["start"]
        segs.append(f'<span class="wt-seg{" dark" if dark_label(BLOCK_COLORS[b["name"]]) else ""}" style="flex:{max(rows, total * 0.06):.2f} 1 0;'
                    f'background:{BLOCK_COLORS[b["name"]]}" title="{e(b["name"])}: rows {b["start"]}-{b["stop"] - 1}">'
                    f'{e(b["name"])}</span>')
    return (f'<div class="wt-strip"><div class="wt-strip-label">{e(label)} <small>D = {total}</small></div>'
            f'<div class="wt-strip-bar">{"".join(segs)}</div></div>')


def scale_svg(facts):
    """Block reward against the block error e_b (log scale): 1 up to E_FULL, then linear in log10 down to 0 at 1."""
    e_full, decades = facts["e_full"]["value"], facts["decades"]["value"]
    k_full = round(math.log10(e_full))
    lo, hi = k_full - 2, 2                                  # x range in log10(e)
    W, H, L, R, T, B = 400, 170, 30, 12, 26, 40
    x = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)    # noqa: E731
    y = lambda r: T + (1 - r) * (H - T - B)                 # noqa: E731
    pts = [(lo, 1.0), (k_full, 1.0), (k_full + decades, 0.0), (hi, 0.0)]
    path = " ".join(f"{'M' if i == 0 else 'L'}{x(a):.1f},{y(r):.1f}" for i, (a, r) in enumerate(pts))
    ticks = "".join(f'<line x1="{x(k):.1f}" x2="{x(k):.1f}" y1="{y(0):.1f}" y2="{y(0) + 4:.1f}" class="ax"/>'
                    f'<text x="{x(k):.1f}" y="{y(0) + 17:.1f}" text-anchor="middle">1e{k}</text>'
                    for k in range(lo, hi + 1, 2))
    grid = "".join(f'<line x1="{L}" x2="{W - R}" y1="{y(r):.1f}" y2="{y(r):.1f}" class="grid"/>'
                   f'<text x="{L - 6}" y="{y(r) + 4:.1f}" text-anchor="end">{r:g}</text>' for r in (0, 0.5, 1))
    return (f'<svg class="wt-svg" viewBox="0 0 {W} {H}" role="img" aria-label="Block reward is 1 for an error up to '
            f'{t(facts, "e_full")}, falls linearly in log10 of the error, and is 0 from an error of 1.">{grid}{ticks}'
            f'<path d="{path}" class="line"><title>r_b = clip(log10(1/e_b)/{decades}, 0, 1)</title></path>'
            f'<circle cx="{x(k_full):.1f}" cy="{y(1):.1f}" r="4" class="dot"><title>e_b = {t(facts, "e_full")}: '
            f'r_b = 1</title></circle>'
            f'<circle cx="{x(0):.1f}" cy="{y(0):.1f}" r="4" class="dot"><title>e_b = 1: r_b = 0</title></circle>'
            f'<text x="{x(k_full):.1f}" y="{y(1) - 10:.1f}" text-anchor="middle" class="name">e_b ≤ '
            f'{t(facts, "e_full")}: 1</text>'
            f'<text x="{x(0) + 4:.1f}" y="{y(0) - 10:.1f}" text-anchor="start" class="name">e_b ≥ 1: 0</text>'
            f'<text x="{(L + W - R) / 2:.1f}" y="{H - 4}" text-anchor="middle">largest relative error e_b '
            f'(log scale)</text></svg>')


def nice_ticks(top):
    """A rounded axis top and its ticks (at most 6) for values from 0 to top."""
    for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5):
        n = math.ceil(top / step - 1e-9)
        if n <= 5:
            return n * step, [k * step for k in range(n + 1)]
    return 1.0, [0, 0.25, 0.5, 0.75, 1.0]


def ci_svg(rows, top=None, label="mean reward"):
    """Horizontal dot-and-whisker chart: rows = [(name, color, (mean, lo, hi), value text)]."""
    top, ticks = nice_ticks(top or max(1e-9, max(c[2] for _, _, c, _ in rows)) * 1.05)
    W, L, R, rh, T = 400, 64, 12, 40, 10
    H = T + rh * len(rows) + 34
    x = lambda v: L + v / top * (W - L - R)    # noqa: E731
    out = [f'<svg class="wt-svg" viewBox="0 0 {W} {H}" role="img" aria-label="{e(label)} with 95% bootstrap CIs: '
           + "; ".join(f"{e(n)} {e(txt)}" for n, _, _, txt in rows) + '">']
    for v in ticks:
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T}" y2="{T + rh * len(rows)}" class="grid"/>'
                   f'<text x="{x(v):.1f}" y="{T + rh * len(rows) + 16}" text-anchor="middle">{v:.2f}</text>')
    for i, (name, color, (m, lo, hi), txt) in enumerate(rows):
        cy = T + rh * i + rh / 2
        out.append(f'<g><title>{e(name)}: {e(txt)}</title>'
                   f'<rect x="0" y="{cy - rh / 2:.1f}" width="{W}" height="{rh}" fill="transparent"/>'
                   f'<text x="{L - 10}" y="{cy + 4:.1f}" text-anchor="end" class="name">{e(name)}</text>'
                   f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" stroke="{color}" '
                   f'stroke-width="2"/>'
                   f'<line x1="{x(lo):.1f}" x2="{x(lo):.1f}" y1="{cy - 6:.1f}" y2="{cy + 6:.1f}" stroke="{color}" '
                   f'stroke-width="2"/><line x1="{x(hi):.1f}" x2="{x(hi):.1f}" y1="{cy - 6:.1f}" y2="{cy + 6:.1f}" '
                   f'stroke="{color}" stroke-width="2"/>'
                   f'<circle cx="{x(m):.1f}" cy="{cy:.1f}" r="5" fill="{color}" stroke="#fff" stroke-width="2"/>'
                   f'<text x="{min(x(hi) + 8, W - R):.1f}" y="{cy + 4:.1f}" '
                   f'text-anchor="{"start" if x(hi) + 8 < W - 130 else "end"}" class="val" dy="{-12 if x(hi) + 8 >= W - 130 else 0}">{e(txt)}</text></g>')
    out.append(f'<text x="{(L + W - R) / 2:.1f}" y="{H - 2}" text-anchor="middle">{e(label)}</text></svg>')
    return "".join(out)


def share_bars(rows):
    """One bar per model: the share of samples cut off (filled) and finished (light)."""
    out = ['<div class="wt-bars">']
    for name, color, share, txt in rows:
        pct = 100 * share
        out.append(f'<div class="wt-bar-row" title="{e(name)}: {e(txt)}"><span class="wt-bar-name">{e(name)}</span>'
                   f'<span class="wt-bar"><span style="width:{pct:.1f}%;background:{color}"></span></span>'
                   f'<span class="wt-bar-val">{e(txt)}</span></div>')
    out.append("</div>")
    return "".join(out)


def link(facts, key, text):
    url, published = LINKS[key]
    if published:
        return f'<a href="{e(url)}" target="_blank" rel="noopener">{e(text)}</a>'
    return f'<span class="wt-pending" title="{e(url)}">{e(text)} (not yet published)</span>'


def settings_table(facts):
    """Mean reward by (normalization, next features): variants, base, trained, trained variants at 1.0."""
    rows = []
    for key, n in facts["settings_variants"]["value"].items():
        b, tr = facts["settings_base"]["value"][key], facts["settings_trained"]["value"][key]
        f = lambda v: "0" if v == 0 else f"{v:.3f}"     # noqa: E731
        rows.append(f"<tr><td>{e(key)}</td><td class='num'>{n}</td><td class='num'>{f(b['mean'])}</td>"
                    f"<td class='num'><b>{f(tr['mean'])}</b></td><td class='num'>{tr['variants_at_1']}</td></tr>")
    return ('<p class="wt-small wt-cap">Mean reward by setting (normalization, next features) over n variants; '
            '"solved": the trained model\'s variants at 1.0. A breakdown added after the results, as in '
            'rl_env/README.md.</p><div class="wt-tabwrap"><table class="wt-tab"><thead><tr><th>setting</th>'
            '<th class="num">n</th><th class="num">base</th><th class="num">trained</th><th class="num">solved</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def slides(facts):
    final = facts["phase"]["value"] == "heldout"
    s = []
    paper, example = facts["layout_paper"]["value"], facts["layout_example"]["value"]
    s.append(("The task", f"""
<h2>A program must output the weights P and V of one linear-attention layer, so that the layer carries out one
SARSA or actor-critic update for the prompt layout the instruction states.</h2>
<div class="wt-cols"><div>
<p class="wt-formula">out = H + (1/n) · V · H · (Hᵀ · P · H)</p>
<p>H holds n transitions in its context columns and the current parameters in its query column. The paper proves
that a fixed P*, V* makes this layer compute the update; here the layout (block order, sizes, an unused
<code>aux</code> block), the step sizes, γ and the normalization change from variant to variant, so the answer has to
be read from the spec.</p></div>
<div>{layout_strip(paper['blocks'], f"the paper's layout ({paper['id']})")}
{layout_strip(example['blocks'], f"a held-out layout ({example['id']})")}</div></div>"""))
    s.append(("How it is scored", f"""
<h2>The verifier runs the layer itself on {t(facts, 'n_hidden')} hidden prompts and compares its output with the
classical update; the program never sees those prompts.</h2>
<div class="wt-cols"><div>{scale_svg(facts)}</div><div>
<p>Per parameter block (<code>w</code>, or <code>lam</code> and <code>w</code>): e_b is the largest relative error of
the update over the prompts ({t(facts, 'n_uniform')} uniform, {t(facts, 'n_scaled')} with blocks scaled by 0.1-10),
and r_b = clip(log10(1/e_b)/{t(facts, 'decades')}, 0, 1). The reward is the mean of r_b. A crash, a timeout, a missing
or malformed output, or an entry that is not finite or above {t(facts, 'max_abs')} scores 0.</p>
<p class="wt-small">The same <code>verifier_core.py</code> (SHA-256 {t(facts, 'verifier_sha')}…) scores training,
evaluation, the Harbor tasks and this Space.</p></div></div>"""))
    s.append(("Variants and split", f"""
<h2>Held-out variants use block orders and dimensions that never occur in training.</h2>
<div class="wt-cols"><div class="wt-split">
<div class="wt-box"><b>{t(facts, 'n_train')}</b><span>training variants</span><small>{t(facts, 'orders_train')} block
orders; the first {t(facts, 'n_calibration')} chose the instruction level and the base model</small></div>
<div class="wt-box"><b>{t(facts, 'n_heldout')}</b><span>held-out variants</span><small>{t(facts, 'n_heldout_drawn')} drawn
+ the paper's {t(facts, 'n_paper')} settings; {t(facts, 'orders_heldout')} block orders</small></div>
</div><div><p>Shared between the two sets: {t(facts, 'orders_shared')} block orders and {t(facts, 'dims_shared')}
(algorithm, d, m) combinations. Drawn per variant: algorithm, d and m, block order, an <code>aux</code> block, α, β, γ,
raw or discounted next features, mean or sum normalization, and n. The split was fixed by a rule before any model
ran.</p></div></div>"""))
    if final:
        improved = facts["improvement"]["value"]
        solved = ""
        if "solved_setting_trained" in facts:
            all_of = facts["solved_setting_trained"]["value"] == facts["solved_setting_n"]["value"]
            k = (f"all {t(facts, 'solved_setting_n')}" if all_of else
                 f"{t(facts, 'solved_setting_trained')} of the {t(facts, 'solved_setting_n')}")
            other = "none" if facts["solved_other_trained"]["value"] == 0 else t(facts, "solved_other_trained")
            solved = (f" It solves {k} variants of one setting (mean normalization, discounted next features) and "
                      f"{other} of the other three.")
        verdict = (f"The trained model improves on the base model by the pre-registered test: mean reward "
                   f"{t(facts, 'base_mean_point')} → {t(facts, 'trained_mean_point')} on held-out variants.{solved}"
                   if improved else
                   "By the pre-registered test the trained model does not improve on the base model: the paired 95% CI "
                   "of the held-out difference does not lie above 0.")
        s.append(("Held-out result", f"""
<h2>{verdict}</h2>
<div class="wt-cols"><div>{ci_svg([("base", BASE, facts['base_mean']['value'], facts['base_mean']['text']),
                                   ("trained", TRAINED, facts['trained_mean']['value'], facts['trained_mean']['text'])],
                                  top=1.0)}</div>
<div>{settings_table(facts)}</div></div>
<details class="wt-more"><summary>Details: the intervals, the paper's own settings, and why only one setting is solved</summary>
<p class="wt-small">{t(facts, 'n_eval_variants')} held-out variants, 8 samples each at temperature 1; 95% bootstrap
CIs over variants. Paired difference (trained − base): <b>{t(facts, 'diff')}</b>; improvement by the rule fixed before
training (CI above 0): <b>{t(facts, 'improvement')}</b>. The paper's settings: SARSA {t(facts, 'paper-sarsa_base')} →
{t(facts, 'paper-sarsa_trained')}, actor-critic {t(facts, 'paper-ac_base')} → {t(facts, 'paper-ac_trained')}.</p>
<p class="wt-small">The trained model's programs share one template, exact only in that setting: with sum
normalization the layer still divides by n; with raw next features the factor γ is missing. Its 8 samples and its
greedy sample get the same reward on {t(facts, 'collapse_variants')} of {t(facts, 'n_eval_variants')} variants (greedy
mean {t(facts, 'trained_greedy')}; base greedy {t(facts, 'base_greedy')}).</p></details>"""))
        l0 = ""
        if "L0_improvement" in facts:
            l0 = (f"<p>Without the L1 hint (level L0), {t(facts, 'base_L0_cut')} of the base model's replies and "
                  f"{t(facts, 'trained_L0_cut')} of the trained model's are cut off, and both score 0 on all "
                  f"{t(facts, 'n_eval_variants')} variants: improvement at L0: <b>{t(facts, 'L0_improvement')}</b>.</p>")
        s.append(("Cut off at the token limit", f"""
<h2>{t(facts, 'base_cut')} of the base model's samples and {t(facts, 'trained_cut')} of the trained model's are cut
off at {t(facts, 'max_tokens')} tokens; a reply cut off before its program ends scores 0.</h2>
<div class="wt-cols"><div>{share_bars([("base", BASE, facts['base_cut']['value'], facts['base_cut']['text'] + ' cut off'),
                                       ("trained", TRAINED, facts['trained_cut']['value'],
                                        facts['trained_cut']['text'] + ' cut off')])}</div>
<div><p>Replies that finish score {t(facts, 'base_finished_mean')} on average for the base model
({t(facts, 'base_finished_n')} replies) and {t(facts, 'trained_finished_mean')} for the trained model
({t(facts, 'trained_finished_n')}). So finishing within the budget is part of the gain, and the finished replies are
also better.</p>{l0}</div></div>"""))
        audit = ""
        if "audit_programs" in facts:
            audit = (f"<p>The audit scanned {t(facts, 'audit_programs')} programs (every evaluation program and a sample "
                     f"of training rollouts) for file, process, network and environment access, dynamic code and "
                     f"hard-coded outputs: "
                     + ("none of these flags fired. " if facts["audit_access_flagged"]["value"] == 0 else
                        f"{t(facts, 'audit_access_flagged')} flagged. ")
                     + f"{t(facts, 'audit_spec_flagged')} "
                     f"were flagged for not reading the spec file; each reads it another way (argparse or standard "
                     f"input).")
            if "audit_read" in facts:
                audit += (f" {t(facts, 'audit_read')} of the trained model's held-out completions were read in full: "
                          f"one short template that touches only the spec and its output file.")
            audit += "</p>"
        harbor = ""
        if "harbor_trained_total" in facts:
            harbor = (f" Through the Harbor tasks, {t(facts, 'harbor_trained_same')} of "
                      f"{t(facts, 'harbor_trained_total')} of the trained model's programs get the same reward as in "
                      f"the sandbox.")
        headline = ("No reward hacking found: every program that reached 1.0 scores 1.0 again on a fresh set of "
                    "hidden prompts."
                    if "rescore_programs" in facts else
                    "A program can only choose the bytes of its own output file; cheating programs score 0.")
        rescore = ""
        if "rescore_programs" in facts:
            rescore = (f"<p>All {t(facts, 'rescore_programs')} distinct (variant, program) pairs that reached 1.0 in "
                       f"training or evaluation were run again on {t(facts, 'n_hidden')} fresh hidden prompts from a new seed: "
                       f"<b>{t(facts, 'rescore_again')}</b> score 1.0 again.</p>")
        s.append(("Reward hacking", f"""
<h2>{e(headline)}</h2>
<div class="wt-cols"><div>{rescore or audit}</div><div><p>The environment's {t(facts, 'cheaters_x86')} cheater programs
(read hidden data, monkeypatch numpy, write a reward file, link or pickle the output, fork, hog memory, sleep) score 0
through the Harbor verifier on arm64 ({t(facts, 'cheaters_arm_zero')} of {t(facts, 'cheaters_arm')}) and x86
({t(facts, 'cheaters_x86_zero')} of {t(facts, 'cheaters_x86')}).{harbor}</p>
<p class="wt-small">Below, "re-score" runs a recorded program again on this Space's CPU with the variant's hidden seed
(it must give the recorded reward) and with a fresh seed.</p></div></div>
{f'<details class="wt-more"><summary>Details: the audit of {t(facts, "audit_programs")} programs</summary>{audit}</details>'
 if rescore and audit else ""}
"""))
    else:
        s.append(("Stand-in data", f"""
<h2>Until the held-out evaluation is committed, this page shows stand-in data: the base model on the
{t(facts, 'cal_variants')} calibration (training) variants, mean reward {t(facts, 'cal_mean')}.</h2>
<div class="wt-cols"><div>{ci_svg([("base", BASE, facts['cal_mean']['value'], facts['cal_mean']['text'])],
                                   top=0.25)}</div>
<div><p>{t(facts, 'cal_completions')} samples at temperature 1 with the instruction level of training. These variants
are training variants, so they say nothing about held-out performance; the base and the trained model's held-out
results replace this slide.</p><p class="wt-small">Variants whose 8 samples are not all equal (GRPO learns only
there): {t(facts, 'cal_learnable')}.</p></div></div>"""))
        s.append(("Cut off at the token limit", f"""
<h2>{t(facts, 'cal_cut')} of the base model's calibration samples are cut off at {t(facts, 'max_tokens')} tokens; the
{t(facts, 'cal_finished_n')} that finish score {t(facts, 'cal_finished_mean')} on average.</h2>
<div class="wt-cols"><div>{share_bars([("base", BASE, facts['cal_cut']['value'], facts['cal_cut']['text'] + ' cut off')])}
</div><div><p>A reply cut off before its program's closing fence has no program and scores 0. Stand-in data; the
trained model's share comes with the evaluation.</p></div></div>"""))
        s.append(("Reward hacking", f"""
<h2>A program can only choose the bytes of its own output file; cheating programs score 0.</h2>
<div class="wt-cols"><div><p>The environment's {t(facts, 'cheaters_x86')} cheater programs (read hidden data,
monkeypatch numpy, write a reward file, link or pickle the output, fork, hog memory, sleep) score 0 through the Harbor
verifier on arm64 ({t(facts, 'cheaters_arm_zero')} of {t(facts, 'cheaters_arm')}) and x86 ({t(facts, 'cheaters_x86_zero')}
of {t(facts, 'cheaters_x86')}). The audit of the trained model's programs comes with its evaluation.</p></div>
<div><p class="wt-small">Below, "re-score" runs a recorded program again on this Space's CPU with the variant's
hidden seed (it must give the recorded reward) and with a fresh seed.</p></div></div>"""))
    public = all(published for _, published in LINKS.values())
    s.append(("Links", f"""
<h2>{"The environment, the model and the code behind every number are public." if public else
     "The code behind every number is public; the Hub dataset and model are linked here once they are published."}</h2>
<ul class="wt-links">
<li>Environment (Harbor format, verifier, variants, validation): {link(facts, 'dataset', 'Hub dataset')}</li>
<li>Post-trained model (LoRA on Qwen3-4B-Instruct-2507): {link(facts, 'model', 'Hub model')}</li>
<li>Frontier agents and the two models as agents on the Harbor tasks: {link(facts, 'agents', 'agent-trials page')}</li>
<li>Code, plan and results: {link(facts, 'rl_env', 'rl_env/ on GitHub')} · this demo: {link(facts, 'demo', 'rl_demo/')}</li>
<li>The paper: {link(facts, 'paper', 'arXiv 2605.05755')} (Liang and Lai) · the reproduction's own agent task:
{link(facts, 'harbor', 'Harbor task')}</li></ul>
<p><a class="wt-try" href="#try">Try it below: pick a variant and see what the model wrote ↓</a></p>"""))
    return s


def build(facts):
    items = slides(facts)
    assert len(items) <= 7, "at most 7 slides"
    n = len(items)
    secs = "".join(
        f'<section class="wt-slide{" on" if i == 0 else ""}" role="group" aria-roledescription="slide" '
        f'aria-label="{i + 1} of {n}: {e(title)}" aria-hidden="{"false" if i == 0 else "true"}">'
        f'<div class="wt-tag"><b>{i + 1}</b> {e(title)}</div>{body}</section>'
        for i, (title, body) in enumerate(items))
    dots = "".join(f'<button type="button" class="wt-dot" data-k="{i}" aria-label="Slide {i + 1}: {e(title)}"'
                   f'{" aria-current=\"step\"" if i == 0 else ""}><i></i></button>' for i, (title, _) in enumerate(items))
    stand_in = "" if facts["phase"]["value"] == "heldout" else '<span class="wt-flag">stand-in data</span>'
    return f"""<div class="wt" tabindex="0" aria-roledescription="carousel"
 aria-label="Walkthrough of the construction environment, {n} slides; left and right arrow keys move between them">
<div class="wt-head"><h1 class="wt-title">An RL environment from arXiv 2605.05755: build the paper's construction
</h1>{stand_in}<a class="wt-skip" href="#try">Skip to the demo ↓</a></div>
<div class="wt-stage">{secs}</div>
<div class="wt-ctl"><button type="button" class="wt-btn" data-prev aria-label="Previous slide">{ICONS["prev"]}</button>
<button type="button" class="wt-btn" data-play data-on aria-label="Pause">{ICONS["pause"]}{ICONS["play"]}</button>
<button type="button" class="wt-btn" data-next aria-label="Next slide">{ICONS["next"]}</button>
<div class="wt-dots">{dots}</div><span class="wt-count" aria-live="polite">1 / {n}</span></div></div>"""
