"""Seed explorer for the 2605.27946 falsification (Gradio).

Pick 3 seeds (or more) of the 40-seed sweep and an SG learning rate: the app shows the rows a paper with those seeds
would print, the claim's own check step by step, and where that 3-seed subset sits among all 9,880. It reads the
committed per-run rows and applies the committed analysis functions (core.py); it runs no training.

Run locally (from the paper folder): pip install -r explorer/requirements.txt && python explorer/app.py
"""
import platform
from importlib.metadata import distributions, version

import gradio as gr
import numpy as np
import plotly.graph_objects as go

import core as C

REPO = "https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit"
SPACE_PAGE = "https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946"
THIS_SPACE = "https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-falsify-explorer-2605.27946"
DEFAULT = {"key": "plr1e-3", "seeds": [0, 1, 2], "mode": C.PICK, "step": 600}

# dataviz reference palette (light): slot 1 blue for your seeds, slot 2 orange for the paper, gray for the
# subset distribution; the same roles as the README figure (scripts/plot_gap.py).
OURS, PAPER, SUBSET = "#257de0", "#f47230", "#d6d6d6"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Panel 4 (always-zero estimator): colour = run set (backprop runs violet, sg_same runs green; slots 7 and 6 of the
# same palette, checked as a pair with the dataviz validator: CVD dE 29.9, contrast >= 3:1), line style = estimator.
BP_RUNS, SG_RUNS = "#6a4ce2", "#008a17"

CSS = """
.gradio-container{max-width:1100px !important}
.xp{font-size:.92rem;line-height:1.5;color:#1a202c}
.xp p{margin:.45em 0;max-width:80ch}
.xp .wrap{overflow-x:auto;margin:.4em 0 .8em}
.xp table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.88rem;width:auto;min-width:100%}
.xp th,.xp td{border:1px solid #e2e8f0;padding:3px 8px;text-align:right;white-space:nowrap}
.xp th{background:#edf2f7;white-space:normal;vertical-align:bottom;min-width:4.5em}
.xp td.l,.xp th.l{text-align:left}
.xp tr.paper td{background:#fbfbfb;color:#4a5568}
.xp tr.dim td{color:#8a94a6}
.xp .yes,.xp .no{color:#1a202c;font-weight:600}
.xp td.l{white-space:normal;min-width:9em}
.xp .verdict{border-radius:8px;padding:8px 14px;margin:.6em 0}
.xp .verdict.holds{background:#f0fff4;border:1px solid #9ae6b4}
.xp .verdict.fails{background:#fff5f5;border:1px solid #feb2b2}
.xp .tiles{display:flex;flex-wrap:wrap;gap:10px;margin:.4em 0 .8em}
.xp .tile{border:1px solid #e2e8f0;border-radius:8px;padding:8px 12px;min-width:150px;flex:1 1 150px}
.xp .tile b{display:block;font-size:1.35rem;font-variant-numeric:tabular-nums;color:#191919}
.xp .tile span{color:#4a5568;font-size:.85rem}
.xp .note{color:#4a5568;font-size:.86rem}
.links a{white-space:nowrap}
"""

# Keep the light theme (white surface, as the paper pages; the chart colours are the light-mode steps).
FORCE_LIGHT = """() => {
  const strip = () => { if (document.body.classList.contains('dark')) document.body.classList.remove('dark'); };
  strip();
  new MutationObserver(strip).observe(document.body, {attributes: true, attributeFilter: ['class']});
}"""


# ---------------------------------------------------------------------------------------------------------------
# formatting

def f3(x):
    return f"{x:.3f}"


def sgn(x):
    return f"{x:+.3f}"


def pct(x):
    return f"{100 * x:.1f}%" if x == 0 or x >= 0.001 else f"{100 * x:.2f}%"


def yesno(b, yes="yes", no="no"):
    return f'<span class="yes">✓ {yes}</span>' if b else f'<span class="no">✗ {no}</span>'


def lr_label(mode, lr=None):
    return f"SG lr {lr}, picked on these seeds" if mode == C.PICK else f"SG lr {mode}"


def table(head, rows, left_cols=1, row_classes=None):
    th = "".join(f'<th class="{"l" if i < left_cols else ""}">{h}</th>' for i, h in enumerate(head))
    body = []
    for k, r in enumerate(rows):
        cls = f' class="{row_classes[k]}"' if row_classes and row_classes[k] else ""
        body.append(f"<tr{cls}>" + "".join(f'<td class="{"l" if i < left_cols else ""}">{c}</td>'
                                            for i, c in enumerate(r)) + "</tr>")
    return f'<div class="wrap"><table><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def fig_base(height=330):
    fig = go.Figure()
    fig.update_layout(height=height, margin=dict(l=56, r=16, t=36, b=8), paper_bgcolor="#ffffff",
                      plot_bgcolor="#ffffff", font=dict(family="-apple-system, Segoe UI, Roboto, Helvetica, Arial, "
                                                                 "sans-serif", size=12, color=INK2),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
                      hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=AXIS))
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="", title_font=dict(size=12))
    fig.update_yaxes(gridcolor=GRID, zeroline=True, zerolinecolor=AXIS, zerolinewidth=1, ticks="",
                     title_font=dict(size=12))
    return fig


# ---------------------------------------------------------------------------------------------------------------
# panel 1: your seeds

def panel_yours(y, mode):
    rows = y["rows"]
    steps = [r["step"] for r in rows]
    lr_txt = lr_label(mode, y["lr"])
    print_rows = [
        [f"backprop, your seeds"] + [f'{f3(r["backprop"])} ± {f3(r["backprop_sem"])}' for r in rows],
        [f"sgprop ({lr_txt}), your seeds"] + [f'{f3(r["sgprop"])} ± {f3(r["sgprop_sem"])}' for r in rows],
        ["backprop, paper (Table 4)"] + [f'{f3(r["paper_backprop"])} ± {r["paper_backprop_sem"]:g}' for r in rows],
        ["sgprop, paper (Table 4)"] + [f'{f3(r["paper_sgprop"])} ± {r["paper_sgprop_sem"]:g}' for r in rows],
    ]
    t1 = table(["Clean reward, mean ± SEM"] + [f"Step {s}" for s in steps], print_rows,
               row_classes=[None, None, "paper", "paper"])
    check_rows, classes = [], []
    for r in rows:
        in_rule = r["test_step"]
        check_rows.append([str(r["step"]) + ("" if in_rule else " (not in the rule)"), sgn(r["gap"]), f3(r["comb"]),
                           yesno(r["higher"]) if in_rule else "", sgn(r["paper_gap"]), f3(r["paper_comb"]),
                           yesno(r["reach"]) if in_rule else "",
                           f'[{sgn(r["t_lo"])}, {sgn(r["t_hi"])}]'])
        classes.append(None if in_rule else "dim")
    t2 = table(["Step", "Gap, your seeds", "Combined SEM", "Ahead by more than the combined SEM",
                "Paper's gap", "Paper's combined SEM", "Gap at least the paper's", "95% t-interval"],
               check_rows, row_classes=classes)
    n = len(y["seeds"])
    verdict = (f'<div class="verdict {"holds" if y["check"] else "fails"}"><b>The claim\'s own check</b> '
               f'(sgprop ahead of backprop by more than the combined SEMs at every step 400-1000): '
               f'{"<b>holds</b>" if y["check"] else "<b>does not hold</b>"} for seeds '
               f'{", ".join(map(str, y["seeds"]))} ({y["n_higher"]} of 4 steps). '
               f'Gap at least the paper\'s at every step 400-1000: {"<b>yes</b>" if y["reach"] else "<b>no</b>"} '
               f'({y["n_reach"]} of 4 steps).</div>')
    pick = ""
    if y["scores"]:
        pick = ("<p class='note'>SG lr picked on these seeds by the authors' sweep summarizer rule (best mean sgprop "
                "reward at step 1000): " + ", ".join(
                    (f"<b>{lr} {v:.3f}</b>" if lr == y["lr"] else f"{lr} {v:.3f}") for lr, v in y["scores"].items())
                + ".</p>")
    notes = ("<p class='note'>Gap: sgprop minus backprop on the same seeds. Combined SEM: SEM of sgprop plus SEM of "
             "backprop, as the claim's falsification rule and <code>analysis_seeds.py</code> use it. The 95% "
             f"t-interval has {n - 1} degree{'s' if n != 2 else ''} of freedom with {n} seeds.</p>")
    html = f'<div class="xp">{verdict}{pick}<p><b>What a paper with these seeds would print</b></p>{t1}' \
           f'<p><b>The claim\'s check, step by step</b></p>{t2}{notes}</div>'

    fig = fig_base()
    xs = np.arange(len(steps))
    fig.add_trace(go.Scatter(
        x=xs - 0.12, y=[r["paper_gap"] for r in rows], mode="markers", name="Paper (Table 4): gap ± combined SEM",
        marker=dict(symbol="diamond", size=11, color=PAPER, line=dict(color="#ffffff", width=2)),
        error_y=dict(type="data", array=[r["paper_comb"] for r in rows], color=PAPER, thickness=2, width=0),
        customdata=[[r["step"], r["paper_comb"]] for r in rows],
        hovertemplate="Paper, step %{customdata[0]}<br>gap %{y:+.3f}, combined SEM %{customdata[1]:.3f}"
                      "<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=xs + 0.12, y=[r["gap"] for r in rows], mode="markers",
        name=f"Your seeds ({', '.join(map(str, y['seeds']))}): gap ± combined SEM",
        marker=dict(symbol="circle", size=11, color=OURS, line=dict(color="#ffffff", width=2)),
        error_y=dict(type="data", array=[r["comb"] for r in rows], color=OURS, thickness=2, width=0),
        customdata=[[r["step"], r["comb"], "yes" if r["higher"] else "no", r["t_lo"], r["t_hi"]] for r in rows],
        hovertemplate="Your seeds, step %{customdata[0]}<br>gap %{y:+.3f}, combined SEM %{customdata[1]:.3f}"
                      "<br>ahead by more than the combined SEM: %{customdata[2]}"
                      "<br>95% t-interval [%{customdata[3]:+.3f}, %{customdata[4]:+.3f}]<extra></extra>"))
    fig.update_xaxes(tickvals=xs, ticktext=[str(s) for s in steps], title_text="Training step",
                     range=[-0.5, len(steps) - 0.5])
    ends = [r[k] + sgn_ * r[e] for r in rows for k, e in (("gap", "comb"), ("paper_gap", "paper_comb"))
            for sgn_ in (-1, 1)] + [0.0]
    pad = 0.08 * (max(ends) - min(ends))
    fig.update_yaxes(title_text="Reward gap, sgprop − backprop", range=[min(ends) - pad, max(ends) + pad])
    return html, fig


# ---------------------------------------------------------------------------------------------------------------
# panel 2: among all subsets

def panel_subsets(key, mode, step, seeds, y):
    s = C.among_subsets(key, mode, step)
    row = C.subset_row(key, mode, seeds) if len(seeds) == 3 else None
    lr_txt = "the SG lr picked on each subset" if mode == C.PICK else f"SG lr {mode}"
    tiles = [
        (f'{s["n_check"]:,} of {s["n"]:,}', f'pass the claim\'s check ({pct(s["share_check"])})'),
        (f'{s["n_reach"]:,} of {s["n"]:,}', f'reach the paper\'s gap at every step 400-1000 '
                                            f'({pct(s["share_reach"])})'),
    ]
    if row is not None:
        j = C.STEPS.index(step)
        tiles.append((f'{100 * row["below"][j]:.0f}th', f'percentile of your subset\'s gap at step {step} '
                                                         f'({sgn(row["gap"][j])})'))
    html = ['<div class="xp"><div class="tiles">'] + [f'<div class="tile"><b>{a}</b><span>{b}</span></div>'
                                                        for a, b in tiles] + ["</div>"]
    html.append(f"<p>All {s['n']:,} subsets of 3 of the 40 seeds, same seeds for both methods, at {lr_txt}. "
                "At one step alone the paper's gap lies inside the spread; the joint statistic is what the "
                "claim needs.</p>")
    if s["lr_counts"]:
        html.append("<p class='note'>SG lr picked per subset: " + ", ".join(
            f"{lr}: {n:,}" for lr, n in s["lr_counts"].items() if n) + " subsets.</p>")
    if row is None:
        html.append(f"<p class='note'>Your selection has {len(seeds)} seed{'s' if len(seeds) != 1 else ''}; "
                    "this panel covers 3-seed subsets, so it is not marked. Pick exactly 3 seeds to place it.</p>")
    per = []
    for i, p in enumerate(s["per_step"]):
        mine = [sgn(row["gap"][i]), f'{100 * row["below"][i]:.1f}%'] if row is not None else ["", ""]
        per.append([str(p["step"]) + ("" if p["step"] in C.TEST_STEPS else " (not in the rule)"),
                    sgn(p["paper_gap"]), pct(p["share_ge_paper"]), sgn(p["median"]), sgn(p["max"])] + mine)
    html.append(table(["Step", "Paper's gap", "Subsets with gap ≥ paper's", "Median subset gap",
                       "Largest subset gap", "Your subset's gap", "Subsets below yours"], per,
                      row_classes=[None if p["step"] in C.TEST_STEPS else "dim" for p in s["per_step"]]))
    html.append("</div>")

    g = s["gaps"]
    fig = fig_base(height=320)
    lo, hi = float(min(g.min(), C.A.PAPER_GAP[step], 0)), float(max(g.max(), C.A.PAPER_GAP[step]))
    fig.add_trace(go.Histogram(x=g, xbins=dict(start=np.floor(lo * 100) / 100, end=np.ceil(hi * 100) / 100 + 0.01,
                                               size=0.01),
                               marker=dict(color=SUBSET), name=f"All {s['n']:,} 3-seed subsets",
                               hovertemplate="gap %{x}<br>%{y:,} subsets<extra></extra>"))
    ymax = np.histogram(g, bins=np.arange(np.floor(lo * 100) / 100, np.ceil(hi * 100) / 100 + 0.02, 0.01))[0].max()
    marks = [(C.A.PAPER_GAP[step], PAPER, "Paper", "diamond")]
    if row is not None:
        marks.append((row["gap"][C.STEPS.index(step)], OURS, "Your seeds", "circle"))
    for x, color, name, sym in marks:
        fig.add_trace(go.Scatter(x=[x, x], y=[0, ymax * 1.08], mode="lines", line=dict(color=color, width=2),
                                 name=f"{name}: {sgn(x)}", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[x], y=[ymax * 1.08], mode="markers", showlegend=False,
                                 marker=dict(symbol=sym, size=10, color=color, line=dict(color="#ffffff", width=2)),
                                 hovertemplate=f"{name}: gap {sgn(x)} at step {step}<extra></extra>"))
    fig.update_layout(bargap=0.08)
    fig.update_xaxes(title_text=f"Reward gap at step {step}, sgprop − backprop", zeroline=True,
                     zerolinecolor=AXIS)
    fig.update_yaxes(title_text="Subsets", rangemode="tozero")
    return "".join(html), fig


# ---------------------------------------------------------------------------------------------------------------
# panel 3: the held-out test

def panel_held_out(key):
    h = C.held_out(key)
    t = h["table"].set_index("step")
    steps = list(t.index)
    rows = [["backprop"] + [f'{f3(t.loc[s, "backprop"])} ± {f3(t.loc[s, "backprop_sem"])}' for s in steps],
            [f"sgprop (SG lr {h['sel']})"] + [f'{f3(t.loc[s, "sg_same"])} ± {f3(t.loc[s, "sg_same_sem"])}'
                                              for s in steps],
            ["gap (paired by seed)"] + [sgn(t.loc[s, "gap"]) for s in steps],
            ["95% t-interval"] + [f'[{sgn(t.loc[s, "t_lo"])}, {sgn(t.loc[s, "t_hi"])}]' for s in steps],
            ["bootstrap 95%"] + [f'[{sgn(t.loc[s, "boot_lo"])}, {sgn(t.loc[s, "boot_hi"])}]' for s in steps],
            ["paper's gap"] + [sgn(t.loc[s, "paper_gap"]) for s in steps],
            ["paper's gap above the upper bound"] + [yesno(t.loc[s, "paper_gap"] > t.loc[s, "t_hi"])
                                                     if s in C.TEST_STEPS else "" for s in steps]]
    n = int(t["n"].iloc[0])
    anchor = C.DATASETS[key]["readme_anchor"]
    sel = ", ".join((f"<b>{lr} {v:.3f}</b>" if lr == h["sel"] else f"{lr} {v:.3f}") for lr, v in h["scores"].items())
    rule = {("plr1e-3", "excluded"): " This is the first outcome of the analysis plan.",
            ("plr3e-3", "excluded"): " This is outcome 3 of the lead's design."}.get((key, h["code"]), "")
    html = (f'<div class="xp"><p>Fixed before the runs: the SG lr is chosen on seeds 0-9 (mean sgprop reward at step '
            f'1000: {sel}), then the gap is estimated on the {n} held-out seeds 10-39, paired by seed. This panel '
            f'changes only with the runs switch above.</p>'
            f'{table(["Held-out seeds 10-39"] + [f"Step {s}" for s in steps], rows)}'
            f'<div class="verdict fails"><b>Result</b> ({h["code"]}): {h["text"]}.{rule}</div>'
            f'<p class="note">Source: <code>primary_test.csv</code>, recomputed here from the per-run rows and '
            f'checked against the committed file by <code>test_explorer.py</code>. Details: '
            f'<a href="{REPO}/README.md#{anchor}" target="_blank">README, '
            f'{"Run B: 40 seeds on CPU (Primary test)" if key == "plr1e-3" else "Open lead: sg_same at policy lr 3e-3"}'
            f'</a>.</p></div>')
    return html


# ---------------------------------------------------------------------------------------------------------------
# panel 4: the always-zero estimator

ZERO_MEANING = ("An estimator that always outputs zero has MSE ‖t‖², the squared size of the target t (the exact "
                "clean gradient), and it is lower than both methods: the MSE mainly measures how large the per-image "
                "estimates are, so sgprop's lower MSE does not show more accurate gradients.")


def panel_zero(key, seeds, y):
    """Backprop's and sgprop's gradient MSE for the chosen seeds next to the always-zero estimator (run B only)."""
    if key != "plr1e-3":
        return ('<div class="xp"><p class="note">This view covers the runs at the Table 4 settings (run B): the '
                'per-run file of the zero-estimator analysis has those runs only. Switch <b>Runs</b> to the first '
                'option to see it.</p></div>', gr.update(visible=False))
    if y is None:
        return ('<div class="xp"><p class="note">Pick at least 2 seeds.</p></div>', gr.update(visible=False))
    v = C.zero_view(seeds, y["lr"])
    n, steps = len(v["seeds"]), v["steps"]
    bp, sg = v["backprop"], v["sgprop"]
    fpm = C.M.fpm
    rows = [["backprop's MSE (backprop runs)"] + [fpm(s["mse"], s["mse_sem"]) for s in bp],
            ["always zero, ‖t‖² (backprop runs)"] + [fpm(s["zero"], s["zero_sem"]) for s in bp],
            [f"sgprop's MSE (sg_same runs, SG lr {v['lr']})"] + [fpm(s["mse"], s["mse_sem"]) for s in sg],
            ["always zero, ‖t‖² (sg_same runs)"] + [fpm(s["zero"], s["zero_sem"]) for s in sg],
            ["backprop's MSE / always zero"] + [f'{s["mse_over_zero"]:.0f}×' for s in bp],
            ["sgprop's MSE / always zero"] + [f'{s["mse_over_zero"]:.0f}×' for s in sg]]
    t = table(["×10⁻³, mean ± SEM over your seeds"] + [f"Step {s}" for s in steps], rows)
    seeds_txt = ", ".join(map(str, v["seeds"]))
    counts = (f"For seeds {seeds_txt} (sgprop at SG lr {v['lr']}), the always-zero estimator is below backprop's MSE "
              f"in <b>{v['backprop_above_zero_every_step']} of {n}</b> runs and below sgprop's in "
              f"<b>{v['sgprop_above_zero_every_step']} of {n}</b> runs, at every step 200-1000. At step 1000, "
              f"backprop's MSE is {bp[-1]['mse'] / sg[-1]['mse']:.1f} times sgprop's (paper: about 18), and sgprop's "
              f"is {sg[-1]['mse_over_zero']:.0f} times the always-zero estimator's.")
    html = (f'<div class="xp"><div class="verdict fails"><b>What this means.</b> {ZERO_MEANING}</div>'
            f'<p>{counts}</p>{t}'
            f'<p class="note">The paper\'s MSE (the authors\' <code>evaluate_estimators</code>): each estimator gives '
            f'one gradient per validation image (256 images, one sampled action and one noisy reward each), and the '
            f'MSE is the mean of ‖g<sub>i</sub> − t‖² over the images, so an estimator that always outputs zero has '
            f'MSE ‖t‖² exactly; every run logs ‖t‖. Values from the committed per-run file '
            f'<a href="{REPO}/results/mse_baseline/seeds_cpu2_overall.csv" target="_blank">'
            f'results/mse_baseline/seeds_cpu2_overall.csv</a>, summarized with <code>describe()</code> of '
            f'<a href="{REPO}/scripts/mse_baseline.py" target="_blank">mse_baseline.py</a>; checked against the '
            f'committed summary by <code>test_explorer.py</code>. Direction (cosine, sign agreement) and the other '
            f'tables: <a href="{REPO}/README.md#what-the-mse-number-measures" target="_blank">README, What the MSE '
            f'number measures</a>.</p></div>')

    fig = fig_base(height=360)
    fig.update_layout(margin=dict(l=56, r=70, t=36, b=8))
    for runs, color, label in ((bp, BP_RUNS, "backprop"), (sg, SG_RUNS, "sgprop")):
        run_set = "backprop runs" if label == "backprop" else f"sg_same runs, SG lr {v['lr']}"
        for field, dash, sym, name in (("mse", "solid", "circle", f"{label}'s MSE ({run_set})"),
                                       ("zero", "dot", "diamond", f"always zero ({run_set})")):
            fig.add_trace(go.Scatter(
                x=steps, y=[s[field] for s in runs], mode="lines+markers", name=name,
                line=dict(color=color, width=2, dash=dash),
                marker=dict(symbol=sym, size=9, color=color, line=dict(color="#ffffff", width=2)),
                customdata=[[s[field + "_sem"]] for s in runs],
                hovertemplate=f"{name}<br>step %{{x}}: %{{y:.4g}} ± %{{customdata[0]:.2g}} ×10⁻³<extra></extra>"))
    for runs, color, label in ((bp, BP_RUNS, "backprop"), (sg, SG_RUNS, "sgprop")):
        fig.add_annotation(x=steps[-1], y=np.log10(runs[-1]["mse"]), text=label, showarrow=False, xanchor="left",
                           xshift=8, font=dict(size=11, color=INK))
    zmid = np.sqrt(bp[-1]["zero"] * sg[-1]["zero"])
    fig.add_annotation(x=steps[-1], y=np.log10(zmid), text="always<br>zero", showarrow=False, xanchor="left",
                       xshift=8, font=dict(size=11, color=INK), align="left")
    fig.update_xaxes(tickvals=steps, title_text="Training step")
    fig.update_yaxes(type="log", title_text="Gradient MSE (×10⁻³), log scale", zeroline=False)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)))
    return html, gr.update(value=fig, visible=True)


# ---------------------------------------------------------------------------------------------------------------
# events

def note_for(key, mode, seeds):
    if len(seeds) != 3:
        return ""
    out = []
    for by, what in (("gap", "closest to the paper's gap"), ("rows", "closest to Table 4's rows")):
        best, info = C.closest(key, mode, by)
        if best == sorted(seeds):
            if by == "gap":
                out.append(f"These are the 3 seeds that come {what} under this SG lr setting: at their worst step "
                           f"400-1000 the gap is {abs(info['margin']):.3f} "
                           f"{'above' if info['margin'] >= 0 else 'below'} the paper's.")
            else:
                out.append(f"These are the 3 seeds {what} (both rows, steps 200-1000) under this SG lr setting: "
                           f"RMS difference {info['rms']:.3f} over the ten means.")
    return " ".join(out)


def refresh(key, seeds, mode, step):
    seeds = sorted({int(s) for s in (seeds or [])})
    step = int(step)
    if len(seeds) < 2:
        msg = '<div class="xp"><p><b>Pick at least 2 seeds</b> (3, as in the paper, to place them among all ' \
              'subsets).</p></div>'
        h2, f2 = panel_subsets(key, mode, step, seeds, None)
        return (msg, fig_base(), h2, f2, panel_held_out(key), "") + panel_zero(key, seeds, None)
    y = C.your_seeds(key, seeds, mode)
    h1, f1 = panel_yours(y, mode)
    h2, f2 = panel_subsets(key, mode, step, seeds, y)
    note = note_for(key, mode, seeds)
    return (h1, f1, h2, f2, panel_held_out(key),
            (f"<div class='xp'><p class='note'>{note}</p></div>" if note else "")) + panel_zero(key, seeds, y)


def closest_seeds(key, mode, by):
    return C.closest(key, mode, by)[0]


def random_seeds():
    return sorted(int(s) for s in np.random.default_rng().choice(40, size=3, replace=False))


def versions():
    pk = ["gradio", "numpy", "pandas", "scipy", "plotly"]
    return f"Python {platform.python_version()}, " + ", ".join(f"{p} {version(p)}" for p in pk)


def installed():
    names = sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions()}, key=str.lower)
    return f"Python {platform.python_version()} ({platform.machine()}), {len(names)} distributions:\n" + "\n".join(names)


def build():
    for k in C.DATASETS:       # precompute both subset tables once, at start-up
        C.load(k)
    init = refresh(DEFAULT["key"], DEFAULT["seeds"], DEFAULT["mode"], DEFAULT["step"])
    d = C.load(DEFAULT["key"])
    with gr.Blocks(title="Seed explorer: arXiv 2605.27946, Table 4") as demo:
        gr.HTML(
            '<div class="xp"><h1 style="font-size:1.5rem;margin:.2em 0">Seed explorer: what 3 seeds of the released '
            'code give (arXiv 2605.27946, Table 4)</h1>'
            "<p>The paper reports that sgprop beats backprop in clean reward on the MNIST bandit by 0.08-0.11 at "
            "steps 400-1000, from 3 seeds. We ran the authors' code at the same settings with 40 seeds. Pick 3 seeds "
            "(or more) and an SG learning rate to see what a paper with those seeds would have reported, whether the "
            "claim's own check passes, and where that subset sits among all 9,880 subsets of 3 seeds. A fourth view "
            "puts the paper's gradient-MSE number for those seeds next to an estimator that always outputs zero. The "
            "app reads the committed per-run results and runs no training.</p>"
            f'<p class="links note"><a href="{SPACE_PAGE}" target="_blank">Reproduction page</a> · '
            f'<a href="{REPO}/README.md" target="_blank">README</a> · '
            f'<a href="{REPO}/results/modal/seeds_cpu2/analysis/runs_long.csv" target="_blank">per-run rows</a> · '
            f'<a href="{REPO}/scripts/analysis_seeds.py" target="_blank">analysis_seeds.py</a> · '
            f'<a href="{THIS_SPACE}/blob/main/logs/test_explorer.log" target="_blank">test log</a></p></div>')
        key = gr.Radio([(v["label"], k) for k, v in C.DATASETS.items()], value=DEFAULT["key"], label="Runs",
                       info="40 seeds each, Modal CPU. The open lead is the policy lr in train.py's defaults; the "
                            "claim fixes the same lr for both methods.")
        with gr.Row():
            seeds = gr.Dropdown(choices=d.seeds, value=DEFAULT["seeds"], multiselect=True, label="Seeds",
                                info="0-39; 3 as in the paper, more allowed", scale=3, min_width=300)
            mode = gr.Radio([("Pick on these seeds", C.PICK)] + [(lr, lr) for lr in d.lrs], value=DEFAULT["mode"],
                            label="SG learning rate",
                            info="Pick: best mean sgprop reward at step 1000 on the chosen seeds, as the authors' "
                                 "sweep summarizer", scale=4, min_width=300)
        with gr.Row():
            b012 = gr.Button("Seeds 0, 1, 2", size="sm")
            brand = gr.Button("Random 3 seeds", size="sm")
            bgap = gr.Button("Closest to the paper's gap", size="sm")
            brows = gr.Button("Closest to Table 4's rows", size="sm")
        note = gr.HTML(init[5])
        gr.Markdown("## 1. Your seeds")
        y_html = gr.HTML(init[0])
        gr.HTML('<div class="xp"><p class="note">Gap by step, your seeds and the paper, each ± its combined SEM: '
                'the claim\'s check passes at a step when the bar\'s lower end is above 0.</p></div>')
        y_plot = gr.Plot(init[1], show_label=False)
        gr.Markdown("## 2. Among all 3-seed subsets")
        step = gr.Radio(C.STEPS, value=DEFAULT["step"], label="Step for the distribution")
        s_html = gr.HTML(init[2])
        gr.HTML('<div class="xp"><p class="note">Gap of every 3-seed subset at the chosen step (bins of 0.01), '
                'with the paper\'s gap and your subset\'s.</p></div>')
        s_plot = gr.Plot(init[3], show_label=False)
        gr.Markdown("## 3. The held-out test (pre-registered)")
        h_html = gr.HTML(init[4])
        gr.Markdown("## 4. What the MSE number measures: an estimator that always outputs zero")
        z_html = gr.HTML(init[6])
        z_plot = gr.Plot(init[7].get("value"), visible=init[7].get("visible", True), show_label=False)
        gr.HTML(
            '<div class="xp"><p class="note">Where the numbers come from: the per-run rows committed in '
            f'<a href="{REPO}/results/modal/seeds_cpu2/analysis/runs_long.csv" target="_blank">'
            'results/modal/seeds_cpu2/analysis/runs_long.csv</a> (backprop and sgprop at five SG lrs, seeds 0-39, '
            'the authors\' code at fb5c6e6 on Modal CPU) and, for the open lead, '
            f'<a href="{REPO}/results/modal/seeds_cpu2_plr3e-3/analysis/runs_long.csv" target="_blank">'
            'results/modal/seeds_cpu2_plr3e-3/analysis/runs_long.csv</a>. Every statistic is computed at start-up '
            f'with the functions of <a href="{REPO}/scripts/analysis_seeds.py" target="_blank">analysis_seeds.py</a>, '
            "the analysis committed before the runs. The paper's numbers are Table 4 (Appendix K.1). "
            f"The app runs no training. {versions()}.</p></div>")
        with gr.Accordion("Installed packages (this running app)", open=False):
            gr.Textbox(installed(), lines=12, max_lines=12, show_label=False, interactive=False)

        inputs = [key, seeds, mode, step]
        outputs = [y_html, y_plot, s_html, s_plot, h_html, note, z_html, z_plot]
        for comp in inputs:
            comp.change(refresh, inputs, outputs, show_progress="hidden")
        b012.click(lambda: [0, 1, 2], None, seeds)
        brand.click(random_seeds, None, seeds)
        bgap.click(lambda k, m: closest_seeds(k, m, "gap"), [key, mode], seeds)
        brows.click(lambda k, m: closest_seeds(k, m, "rows"), [key, mode], seeds)
    return demo


demo = build()

if __name__ == "__main__":
    demo.launch(css=CSS, js=FORCE_LIGHT, theme=gr.themes.Default(primary_hue="gray", neutral_hue="gray"))
