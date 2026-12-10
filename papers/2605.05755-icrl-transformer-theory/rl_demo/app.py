"""Demo Space for the 2605.05755 construction environment: a short walkthrough, then the recorded samples of the
base and the GRPO-trained model on each variant, with the verifier's verdict, and a re-score on this Space's CPU.

Recorded mode (the default; CPU, no GPU quota): the completions come from records/recorded.json.gz, built by
build_data.py from the committed evaluation outputs and checked there against rl_env/train/evaluate.py. "Re-score"
runs the selected recorded program again (run_program.py, the GRPO sandbox's limits without Docker) and scores it
with verifier_core.py, once with the variant's hidden seed (it must give the recorded reward) and once with a fresh
seed. Every handler takes identifiers (variant id, model and sample index), never program text: the only programs
this Space runs are the recorded ones.
"""

import html
import json
import threading
import time

import gradio as gr

import demo_core as dc
import live
import walkthrough

REC = dc.load_records()
FACTS = dc.load_facts()
STAND_IN = REC["kind"] == "stand-in"
MODELS = [m for m in ("base", "trained") if m in REC["samples"]]
MODEL_NAMES = {"base": "Base model", "trained": "Trained model (GRPO, LoRA)"}
MODEL_COLORS = {"base": walkthrough.BASE, "trained": walkthrough.TRAINED}
CHECK = dc.self_check()
print("rl_demo self-check:", json.dumps(CHECK), flush=True)      # the Space's run log
RESCORE_LOCK = threading.Semaphore(2)     # at most two programs at once on the CPU Space
LIVE_ON, LIVE_WHY = live.configured()
if LIVE_ON and dc.ISOLATION != "separate user":
    LIVE_ON, LIVE_WHY = False, ("Live mode is off: this server cannot run new code as a separate user, so it runs "
                                "only the recorded programs.")
if LIVE_ON and live.ON_ZERO_GPU:
    live.load()                           # at start-up, as ZeroGPU asks
e = html.escape


# ------------------------------------------------------------------------------------------------ formatting

def fmt_reward(r):
    cls = "rl-r1" if r == 1.0 else ("rl-r0" if r == 0.0 else "")
    text = "1.000" if r == 1.0 else ("0" if r == 0.0 else f"{r:.3f}")
    return f'<span class="rl-r {cls}">{text}</span>'


def fmt_err(v):
    if v is None:
        return "–"
    if v != v or v == float("inf"):
        return "inf"
    return f"{v:.1e}"


def blocks_of(spec):
    return [b for b in dc.verifier_core.parameter_blocks(spec)]


def outcome_tag(x):
    """Short tag for a recorded row: why it scored what it did."""
    if x["finish"] == "length" and not x["has_program"]:
        return '<span class="rl-tag cut" title="cut off at the token limit before the program\'s closing fence">cut off</span>'
    if not x["has_program"]:
        return '<span class="rl-tag bad">no program</span>'
    if not x["valid"]:
        msg = x["error_message"] or ""
        short = "exit " + msg.rsplit(" ", 1)[-1] if msg.startswith("the program exited") else msg
        if short == "no out.npz" and x.get("exit") not in (0, None):
            short = f"exit {x['exit']}, no output"
        return f'<span class="rl-tag bad" title="{e(msg)}">{e(short[:28])}</span>'
    tag = '<span class="rl-tag ok">valid</span>'
    if x["finish"] == "length":
        tag += ' <span class="rl-tag cut" title="the reply was cut off after a complete program">cut off</span>'
    return tag


def sample_name(x):
    return "greedy" if x["greedy"] else f"sample {x['sample']}"


def spec_html(v):
    s = v["spec"]
    algo = "SARSA" if s["algorithm"] == "sarsa" else "actor-critic"
    order = " · ".join(f"{b['name']}\u00a0({b['stop'] - b['start']})" for b in s["blocks"])  # breaks only at the dots
    parts = [("algorithm", algo), ("d", s["d"])] + ([("m", s["m"])] if s["m"] else []) + [
        ("n", s["n"]), ("α", s["alpha"])] + ([("β", s["beta"])] if "beta" in s else []) + [
        ("γ", s["gamma"]), ("next features", s["next_features"]), ("normalization", s["normalization"]), ("D", s["D"])]
    means = " · ".join(f"{MODEL_NAMES[m].split(' (')[0].lower().replace(' ', '&nbsp;')}:&nbsp;"
                       f"<b>{dc.variant_mean(REC, m, v['id']):.3f}</b>" for m in MODELS)
    split = ("the paper's own setting, held out" if v["id"].startswith("paper-") else
             "held-out variant" if v["split"] == "heldout" else "training variant (calibration set)")
    return (f'<div class="rl-spec">' + "".join(f"<span>{k} <b>{e(str(val))}</b></span>" for k, val in parts)
            + f'</div><div class="rl-spec"><span class="rl-wrap">rows: {e(order)}</span></div>'
            f'<div class="rl-spec"><span>{e(split)}</span><span class="rl-wrap">mean reward of the 8 samples: {means}'
            f'</span></div>')


def tables_html(vid, selected=None):
    v = REC["by_id"][vid]
    pblocks = blocks_of(v["spec"])
    out = ['<div class="rl-models">']
    for m in MODELS:
        xs = dc.samples(REC, m, vid)
        head = ("<tr><th>#</th><th class='num'>reward</th>"
                + "".join(f"<th class='num'>e_{'λ' if b == 'lam' else 'w'}</th>" for b in pblocks)
                + "<th class='num'>tokens</th><th>outcome</th></tr>")
        rows = []
        for i, x in enumerate(xs):
            sel = " sel" if selected == f"{m}:{i}" else ""
            cls = f' class="{"greedy" if x["greedy"] else ""}{sel}"'
            errs = "".join(f"<td class='num'>{fmt_err((x['blocks'] or {}).get(b))}</td>" for b in pblocks)
            rows.append(f"<tr{cls}><td>{'greedy' if x['greedy'] else x['sample']}</td>"
                        f"<td class='num'>{fmt_reward(x['reward'])}</td>{errs}"
                        f"<td class='num'>{x['tokens']}</td><td>{outcome_tag(x)}</td></tr>")
        mean = dc.variant_mean(REC, m, vid)
        greedy = next((x for x in xs if x["greedy"]), None)
        sub = (f"mean of the 8 samples {mean:.3f}" + (f"; greedy {greedy['reward']:.3f}" if greedy else
                                                       "; no greedy sample in this protocol"))
        out.append(f'<div class="rl-model"><h3><i style="background:{MODEL_COLORS[m]}"></i>{e(MODEL_NAMES[m])}</h3>'
                   f'<p class="rl-sub">{e(sub)}. e_b: largest relative error of block b over the hidden prompts.</p>'
                   f'<div class="rl-tablewrap"><table class="rl-t"><thead>{head}</thead><tbody>{"".join(rows)}'
                   f'</tbody></table></div></div>')
    if "trained" not in MODELS:
        out.append('<div class="rl-model"><h3><i style="background:#f47230"></i>Trained model (GRPO, LoRA)</h3>'
                   '<p class="rl-sub">Not in the stand-in data: the trained model is evaluated on the held-out '
                   'variants after training.</p></div>')
    out.append("</div>")
    return "".join(out)


def sample_choices(vid):
    out = []
    for m in MODELS:
        for i, x in enumerate(dc.samples(REC, m, vid)):
            label = f"{m} · {sample_name(x)} · reward {x['reward']:.3f}"
            if not x["has_program"]:
                label += " · no program" + (" (cut off)" if x["finish"] == "length" else "")
            out.append((label, f"{m}:{i}"))
    return out


def parse_sample(vid, key):
    """(model, index, row) of a sample key such as 'base:3'; raises gr.Error for anything else."""
    if vid not in REC["by_id"]:
        raise gr.Error("Unknown variant.")
    try:
        m, i = str(key).split(":")
        i = int(i)
        x = dc.samples(REC, m, vid)[i]
    except (ValueError, IndexError, KeyError):
        raise gr.Error("Unknown sample.") from None
    return m, i, x


# ------------------------------------------------------------------------------------------------ handlers

def variant_choices(algo, norm, nxt, aux):
    ids = dc.filter_variants(REC, algorithm=algo, normalization=norm, next_features=nxt, aux=aux)
    return [(dc.variant_label(REC["by_id"][v]), v) for v in ids]


def on_filter(algo, norm, nxt, aux, current):
    choices = variant_choices(algo, norm, nxt, aux)
    ids = [v for _, v in choices]
    value = current if current in ids else (ids[0] if ids else None)
    label = f"Variant ({len(ids)} of {len(REC['variants'])} match the filters)"
    return gr.update(choices=choices, value=value, label=label)


def on_variant(vid):
    if vid not in REC["by_id"]:
        return "<p>No variant matches these filters.</p>", "", "", gr.update(choices=[], value=None), "", "", "", ""
    v = REC["by_id"][vid]
    first = f"{MODELS[0]}:0"
    prog, reply, gate_html = on_sample_view(vid, first)
    return (spec_html(v), dc.model_input(REC, v), tables_html(vid, first),
            gr.update(choices=sample_choices(vid), value=first), prog, reply, gate_html, "")


def on_sample_view(vid, key):
    m, i, x = parse_sample(vid, key)
    prog = dc.extract_program(x["completion"])
    if prog is None:
        shown = ("# No closed ```python block in this reply" + (", which was cut off at the token limit"
                                                                if x["finish"] == "length" else "")
                 + ": nothing runs and the reward is 0.\n# The reply is shown in full below.")
        gate_html = ""
    else:
        shown = prog
        reasons = dc.gate(prog)
        gate_html = ('<p class="rl-sub">Live-mode gate: this program would be run.</p>' if not reasons else
                     '<p class="rl-sub">Live-mode gate: this program would be refused ('
                     + e("; ".join(reasons[:3])) + "). Recorded programs are re-scored either way.</p>")
    return shown, x["completion"], gate_html


def on_sample(vid, key):
    prog, reply, gate_html = on_sample_view(vid, key)
    return tables_html(vid, key), prog, reply, gate_html, ""


def result_row(label, seed_text, res, pblocks, verdict=""):
    run = res.get("run") or {}
    errs = dc.block_errors(res)
    cells = "".join(f"<td class='num'>{fmt_err(errs.get(b))}</td>" for b in pblocks)
    exit_ = run.get("exit", "–") if run else "–"
    secs = f"{run['seconds']:.2f} s" if run.get("seconds") is not None else "–"
    msg = "" if res.get("valid") else e(res.get("error_message") or "")
    return (f"<tr><td>{e(label)}</td><td>{seed_text}</td><td class='num'>{fmt_reward(res['reward'])}</td>{cells}"
            f"<td class='num'>{e(str(exit_))}</td><td class='num'>{secs}</td><td>{msg}{verdict}</td></tr>")


def on_rescore(vid, key):
    m, i, x = parse_sample(vid, key)
    v = REC["by_id"][vid]
    prog = dc.extract_program(x["completion"])
    pblocks = blocks_of(v["spec"])
    head = ("<tr><th>run</th><th>prompts</th><th class='num'>reward</th>"
            + "".join(f"<th class='num'>e_{'λ' if b == 'lam' else 'w'}</th>" for b in pblocks)
            + "<th class='num'>exit</th><th class='num'>time</th><th>note</th></tr>")
    recorded = dict(valid=x["valid"], reward=x["reward"], error_message=x["error_message"], blocks=x["blocks"],
                    run={"exit": x["exit"], "seconds": None})
    if prog is None:
        return (f'<div class="rl-check"><p class="rl-verdict">Nothing to run: the reply has no closed Python block'
                f'{" (cut off at the token limit)" if x["finish"] == "length" else ""}, so its reward is 0, as '
                f'recorded.</p></div>')
    extra = dc.extra_prompts(vid)
    fresh = dc.fresh_seed()
    t0 = time.monotonic()
    with RESCORE_LOCK:
        hidden = dc.score(prog, v["spec"], v["seed"], extra)
        again = None if hidden.get("not_run") else dc.score(prog, v["spec"], fresh, extra)
    wall = time.monotonic() - t0
    if hidden.get("not_run"):
        return (f'<div class="rl-check"><p class="rl-verdict">Not re-scored here: {e(hidden["error_message"])}. '
                f'Its recorded reward ({x["reward"]:.3f}) comes from the GRPO sandbox.</p></div>')
    same, exact = dc.same_result(recorded, hidden)
    if same:
        verdict = ('<span class="rl-tag ok">same as recorded' + (", bit-identical" if exact else ", to 1e-9")
                   + "</span>")
    else:
        verdict = '<span class="rl-tag bad">differs from the recorded result</span>'
    n_prompts = dc.verifier_core.N_UNIFORM + dc.verifier_core.N_SCALED
    extra_txt = f" + {len(extra)} paper-protocol" if extra is not None else ""
    rows = [result_row("recorded (training machine, GRPO sandbox)", "variant's hidden seed", recorded, pblocks),
            result_row("this Space's CPU", "variant's hidden seed", hidden, pblocks, " " + verdict),
            result_row("this Space's CPU", f"fresh seed {fresh}", again, pblocks)]
    log = (hidden.get("run") or {}).get("log_tail") or ""
    log_html = (f'<details><summary>Program output on this Space (last {len(log)} characters)</summary>'
                f'<div class="rl-log">{e(log)}</div></details>' if log.strip() else "")
    status = ("The re-score with the hidden seed gives the recorded result." if same else
              "The re-score with the hidden seed does not give the recorded result: please report this.")
    return (f'<div class="rl-check"><p class="rl-verdict">{e(status)}</p>'
            f'<div class="rl-tablewrap"><table class="rl-t"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'
            f'</div><p class="rl-sub">Each run: {n_prompts} hidden prompts{extra_txt}, scored by verifier_core.py '
            f'(SHA-256 {e(CHECK["verifier_core_sha256"][:16])}…) in this server\'s process; the program ran in a '
            f'subprocess with the sandbox\'s limits ({wall:.1f} s for both runs).</p>{log_html}</div>')


LIVE_LABEL = ('<div class="rl-note live"><p><b>Live completion: not an evaluation result.</b> It is one new sample, '
              'generated now; it is not part of any number on this page, and the recorded samples above are the '
              'evaluation.</p></div>')


def on_live(vid, which):
    """Generate one completion on ZeroGPU, then gate it and score it on CPU (hidden seed and a fresh seed)."""
    if vid not in REC["by_id"]:
        raise gr.Error("Unknown variant.")
    if which not in ("base", "trained"):
        raise gr.Error("Unknown model.")
    v = REC["by_id"][vid]
    seed = dc.fresh_seed() % (2 ** 31)
    out = live.generate(dc.model_input(REC, v), which, seed)
    if "error" in out:
        return f'{LIVE_LABEL}<p class="rl-sub">Not available: {e(out["error"])}</p>', "", ""
    cut = out["finish"] == "length"
    head = (f'{LIVE_LABEL}<p class="rl-sub">{e(MODEL_NAMES[which])}, sampling seed {seed}: {out["tokens"]} tokens'
            f'{" (cut off at the token limit)" if cut else ""}; the GPU part took {out["gpu_seconds"]:.1f} s of this '
            f'visitor\'s ZeroGPU quota (at most {live.GPU_DURATION} s is reserved); {out["wall_seconds"]:.1f} s in all '
            f'with the wait.</p>')
    prog = dc.extract_program(out["text"])
    if prog is None:
        body = ('<p class="rl-verdict">No closed Python block in the reply'
                + (" (cut off at the token limit)" if cut else "") + ': nothing runs, reward 0.</p>')
        return head + body, "# no program in this reply", out["text"]
    reasons = dc.gate(prog)
    if reasons:
        body = ('<p class="rl-verdict">Not run by the demo: the Live gate refused this program ('
                + e("; ".join(reasons[:4])) + '). It is not scored.</p>')
        return head + body, prog, out["text"]
    extra = dc.extra_prompts(vid)
    fresh = dc.fresh_seed()
    with RESCORE_LOCK:
        hidden = dc.score(prog, v["spec"], v["seed"], extra)
        again = dc.score(prog, v["spec"], fresh, extra)
    pblocks = blocks_of(v["spec"])
    thead = ("<tr><th>run</th><th>prompts</th><th class='num'>reward</th>"
             + "".join(f"<th class='num'>e_{'λ' if b == 'lam' else 'w'}</th>" for b in pblocks)
             + "<th class='num'>exit</th><th class='num'>time</th><th>note</th></tr>")
    rows = [result_row("this Space's CPU", "variant's hidden seed", hidden, pblocks),
            result_row("this Space's CPU", f"fresh seed {fresh}", again, pblocks)]
    body = (f'<div class="rl-check"><div class="rl-tablewrap"><table class="rl-t"><thead>{thead}</thead><tbody>'
            f'{"".join(rows)}</tbody></table></div></div>')
    return head + body, prog, out["text"]


# ------------------------------------------------------------------------------------------------ page

def header_html():
    if STAND_IN:
        note = (f'<div class="rl-note stand-in"><p><b>Stand-in data.</b> These are the base model\'s samples on the '
                f'{len(REC["variants"])} calibration variants, which are <i>training</i> variants (8 samples at '
                f'temperature 1, level L1, as in training; no greedy sample was recorded). The held-out evaluation of '
                f'the base and the trained model replaces them when it is committed.</p></div>')
    else:
        improved = FACTS["improvement"]["value"]
        note = (f'<div class="rl-note info"><p><b>Pre-registered outcome:</b> '
                + ("improvement" if improved else "no improvement")
                + f" by the rule fixed before training (paired 95% CI of trained − base mean reward above 0): "
                f'{e(FACTS["diff"]["text"])}. Base {e(FACTS["base_mean"]["text"])}, trained '
                f'{e(FACTS["trained_mean"]["text"])}, over {e(FACTS["n_eval_variants"]["text"])} held-out variants.'
                + (f' The trained model reaches 1.0 on {e(FACTS["solved_setting_trained"]["text"])} of the '
                   f'{e(FACTS["solved_setting_n"]["text"])} variants with mean normalization and discounted next '
                   f'features and on {e(FACTS["solved_other_trained"]["text"])} of the others (use the filters to '
                   f'compare).' if "solved_setting_trained" in FACTS else "")
                + '</p></div>')
    if STAND_IN:
        how = ("Pick a variant. The base model's 8 samples at temperature 1 are listed with the reward, the block "
               "errors and whether the reply was cut off at the token limit.")
    else:
        how = ("Pick a variant (the paper's two settings first, then held-out order). Each model's 8 samples at "
               "temperature 1 and its greedy sample are listed with the reward, the block errors and whether the "
               "reply was cut off at the token limit.")
    return (f'<h2 class="rl-h2">Try it: what the models wrote, and what the verifier made of it</h2>{note}'
            f'<p class="rl-sub">{how} Select one to read its program and re-score it on this Space\'s CPU. '
            + ("Live mode generates one new completion on ZeroGPU and scores it the same way; it is not an "
               "evaluation result." if LIVE_ON else
               "Live mode (one new completion on ZeroGPU) is not available here: " + LIVE_WHY.split(": ", 1)[-1])
            + '</p>')


FOOTER = (
    '<p class="rl-footer">Base model: <a href="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/'
    f'{REC["base_model"]["revision"]}" target="_blank" rel="noopener">Qwen/Qwen3-4B-Instruct-2507</a> at revision '
    f'{REC["base_model"]["revision"][:12]} (Apache-2.0). The layer and the classical update follow the authors\' code '
    '(<a href="https://github.com/harris-liang/Transformer-in-context-RL/tree/e9ad857a9603f89f69fa47a40bae45d4cc4757db" '
    'target="_blank" rel="noopener">Transformer-in-context-RL</a>, commit e9ad857, MIT licence, Copyright (c) 2026 '
    'Haodong Liang); the construction in the level-L1 instruction is the paper\'s (arXiv 2605.05755). '
    f'verifier_core.py SHA-256 {e(CHECK["verifier_core_sha256"])}; render.py {e(CHECK["render_sha256"][:16])}…; '
    f'data: {e(REC["kind"])}, {", ".join(f"{m} {e(s["file"])} ({s["sha256"][:12]})" for m, s in REC["sources"].items())}. '
    f'Programs run with {e(dc.PROGRAM_PYTHON_NOTE)}.'
    ' Code: <a href="https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/'
    '2605.05755-icrl-transformer-theory/rl_demo" target="_blank" rel="noopener">rl_demo/</a> (MIT).</p>')


with gr.Blocks(title="Construction environment demo · arXiv 2605.05755") as demo:
    gr.HTML(walkthrough.build(FACTS), js_on_load=walkthrough.JS, apply_default_css=False, padding=False,
            elem_id="rl-walk")
    with gr.Column(elem_id="try", elem_classes=["rl-demo"]):
        gr.HTML(header_html(), apply_default_css=False, padding=False)
        with gr.Row():
            f_algo = gr.Dropdown(["all", "sarsa", "actor-critic"], value="all", label="Algorithm", min_width=140)
            f_norm = gr.Dropdown(["all", "mean", "sum"], value="all", label="Normalization", min_width=140)
            f_next = gr.Dropdown(["all", "discounted", "raw"], value="all", label="Next features", min_width=140)
            f_aux = gr.Dropdown(["all", "no aux", "with aux"], value="all", label="aux block", min_width=140)
        first_choices = variant_choices("all", "all", "all", "all")
        variant = gr.Dropdown(first_choices, value=first_choices[0][1],
                              label=f"Variant ({len(first_choices)} of {len(REC['variants'])} match the filters)")
        spec = gr.HTML(apply_default_css=False, padding=False)
        with gr.Accordion("Instruction, exactly as the model saw it (the chat template around the user message)",
                          open=False):
            instr = gr.Textbox(lines=16, max_lines=16, interactive=False, show_label=False, autoscroll=False,
                               elem_id="rl-instr", buttons=["copy"])
        mode = gr.Radio(["Recorded", "Live"], value="Recorded", label="Mode",
                        info="Recorded: the evaluation's samples (CPU). Live: one new completion on ZeroGPU, "
                             "not an evaluation result." + ("" if LIVE_ON else " " + LIVE_WHY))
        with gr.Column(visible=False) as live_panel:
            live_model = gr.Radio([("base model", "base"), ("trained model", "trained")], value="trained",
                                  label="Model for the new completion")
            live_btn = gr.Button("Generate one completion (ZeroGPU), then score it on CPU", variant="primary",
                                 interactive=LIVE_ON)
            live_out = gr.HTML(LIVE_LABEL + ("" if LIVE_ON else f'<p class="rl-sub">{e(LIVE_WHY)}</p>'),
                               apply_default_css=False, padding=False)
            live_prog = gr.Code(language="python", interactive=False, label="Program (last fenced Python block)",
                                lines=8, max_lines=28, wrap_lines=True)
            with gr.Accordion("Full reply", open=False):
                live_reply = gr.Textbox(lines=10, max_lines=24, interactive=False, show_label=False,
                                        autoscroll=False)
        with gr.Column(visible=True) as rec_panel:
            tables = gr.HTML(apply_default_css=False, padding=False)
            sample = gr.Dropdown([], label="Sample to read and re-score", allow_custom_value=True)  # parse_sample checks it
            prog = gr.Code(language="python", interactive=False, label="Program: the reply's last fenced Python "
                           "block, as the sandbox ran it", lines=12, max_lines=28, wrap_lines=True, elem_id="rl-prog")
            gate_note = gr.HTML(apply_default_css=False, padding=False)
            with gr.Accordion("Full reply", open=False):
                reply = gr.Textbox(lines=12, max_lines=24, interactive=False, show_label=False, autoscroll=False)
            rescore_btn = gr.Button("Re-score this program on this Space's CPU (hidden seed and a fresh seed)",
                                    variant="primary")
            rescore_out = gr.HTML(apply_default_css=False, padding=False)
    gr.HTML(FOOTER, apply_default_css=False, padding=False)

    filters = [f_algo, f_norm, f_next, f_aux]
    view = [spec, instr, tables, sample, prog, reply, gate_note, rescore_out]
    for f in filters:
        f.change(on_filter, filters + [variant], variant, api_visibility="private")
    variant.change(on_variant, variant, view, api_visibility="private")
    sample.input(on_sample, [variant, sample], [tables, prog, reply, gate_note, rescore_out],
                 api_visibility="private")
    rescore_btn.click(on_rescore, [variant, sample], rescore_out, concurrency_limit=2, api_name="rescore")
    mode.change(lambda m: (gr.update(visible=m == "Live"), gr.update(visible=m != "Live")), mode,
                [live_panel, rec_panel], api_visibility="private")
    live_btn.click(on_live, [variant, live_model], [live_out, live_prog, live_reply], concurrency_limit=1,
                   api_name="live")
    demo.load(on_variant, variant, view, api_visibility="private")

if __name__ == "__main__":
    theme = gr.themes.Default(primary_hue="blue").set(       # primary buttons: white on blue-600 is 5.2:1
        button_primary_background_fill="*primary_600", button_primary_background_fill_hover="*primary_700")
    demo.launch(css=walkthrough.CSS, js=walkthrough.PAGE_JS, theme=theme, footer_links=["api"])
