"""The instruction of a variant, for GRPO (one reply with the program) or for Harbor (write /app/solution.py).

    from render import render
    text = render(spec, level="L0", mode="grpo", paper_prompts=False)

Levels (design.md, section 1): L0 states the layer, the layout, the update, the delivery and the scoring;
L1 adds the paper's construction for the paper's own layout. Both modes share every sentence except the delivery
paragraph, so the GRPO prompt and the Harbor instruction describe the same task.
"""

import json

LEVELS = ("L0", "L1")
MODES = ("grpo", "harbor")

CONTENT = {
    "sarsa": {
        "x": "φ(s_j, a_j), the features of the state-action pair of transition j",
        "xn_raw": "φ(s_{j+1}, a_{j+1}), the features of the next state-action pair (not multiplied by γ)",
        "xn_discounted": "γ·φ(s_{j+1}, a_{j+1}), the features of the next state-action pair already multiplied "
                         "by the discount γ = {gamma}",
        "w": "w, the current parameter of the action-value estimate",
    },
    "actor-critic": {
        "x": "x(s_j), the critic's features of the state of transition j",
        "xn_raw": "x(s_{j+1}), the critic's features of the next state (not multiplied by γ)",
        "xn_discounted": "γ·x(s_{j+1}), the critic's features of the next state already multiplied by the "
                         "discount γ = {gamma}",
        "g": "g_j, the actor's score vector of transition j",
        "lam": "λ, the current actor parameter",
        "w": "w, the current critic parameter",
    },
}


def spec_json(spec):
    """The spec as JSON with one block per line (the same text is written to the spec file)."""
    head = {k: v for k, v in spec.items() if k != "blocks"}
    lines = ["{"] + [f"  {json.dumps(k)}: {json.dumps(v)}," for k, v in head.items()] + ['  "blocks": [']
    lines += [f"    {json.dumps(b)}" + ("," if i < len(spec["blocks"]) - 1 else "")
              for i, b in enumerate(spec["blocks"])]
    lines += ["  ]", "}"]
    text = "\n".join(lines)
    assert json.loads(text) == spec
    return text + "\n"


def _rows(block):
    a, b = block["start"], block["stop"] - 1
    return f"row {a}" if a == b else f"rows {a}-{b}"


def _layout_table(spec):
    algo, n = spec["algorithm"], spec["n"]
    text = CONTENT[algo]
    lines = [f"| rows | block | context columns 0-{n - 1} hold | query column {n} holds |", "|---|---|---|---|"]
    for block in spec["blocks"]:
        name = block["name"]
        if name == "xn":
            desc = text["xn_" + spec["next_features"]].replace("{gamma}", str(spec["gamma"]))
            lines.append(f"| {_rows(block)} | `xn` | {desc} | 0 |")
        elif name in ("x", "g"):
            lines.append(f"| {_rows(block)} | `{name}` | {text[name]} | 0 |")
        elif name == "r":
            lines.append(f"| {_rows(block)} | `r` | r_j, the reward of transition j | 0 |")
        elif name == "aux":
            k = block["stop"] - block["start"]
            what = "another value" if k == 1 else f"{k} other values"
            lines.append(f"| {_rows(block)} | `aux` | {what} per transition, not used by the update | 0 |")
        elif name == "one":
            lines.append(f"| {_rows(block)} | `one` | 0 | the constant 1 |")
        else:
            lines.append(f"| {_rows(block)} | `{name}` | 0 | {text[name]} |")
    return "\n".join(lines)


def _update(spec):
    algo, n = spec["algorithm"], spec["n"]
    raw = spec["next_features"] == "raw"
    mean = spec["normalization"] == "mean"
    delta = ("δ_j = r_j + γ · (w · xn_j) − w · x_j,   with γ = " + str(spec["gamma"])) if raw else \
            "δ_j = r_j + w · xn_j − w · x_j   (xn_j already includes the discount)"
    s = "(1/n) · Σ_j" if mean else "Σ_j"
    lines = [delta, ""]
    if algo == "sarsa":
        lines.append(f"w' = w + α · {s} δ_j · x_j")
        consts = f"α = {spec['alpha']}, n = {n}"
    else:
        lines.append(f"λ' = λ + α · {s} δ_j · g_j")
        lines.append(f"w' = w + β · {s} δ_j · x_j")
        consts = f"α = {spec['alpha']}, β = {spec['beta']}, n = {n}"
    rule = ("divided by n (normalization \"mean\")" if mean else "not divided by n (normalization \"sum\")")
    return "\n".join("    " + l if l else "" for l in lines), consts, rule


CONSTRUCTION = """## The paper's construction (for the paper's own layout)

The paper gives P and V for its own layout, in which the rows are, in this order: `x` (d rows), `xn` (d rows, already multiplied by γ), `r` (1 row), `g` (m rows; actor-critic only), `one` (1 row), `lam` (m rows; actor-critic only), `w` (d rows), and the sums are divided by n. Write M[a, b] for the submatrix of M with the rows of block a and the columns of block b, and I_k for the k × k identity. The construction is

    P[x, w] = −I_d,   P[xn, w] = I_d,   P[r, one] = 1
    SARSA:         V[w, x] = α · I_d
    actor-critic:  V[w, x] = β · I_d,   V[lam, g] = α · I_m

with every other entry of P and V equal to 0. With this P, the attention score of context column j with the query column, h_jᵀ · P · q, is δ_j; V then adds (1/n) Σ_j δ_j times α x_j (or β x_j and α g_j) to the parameter rows of the query column. (For actor-critic, the paper's prompt stores γ^j times the score vector in the `g` row of column j; that is how the factor γ^j of its actor update enters. The update of this task uses the `g` rows as they are.) The layout and the update rule of this task may differ from the paper's.
"""


def render(spec, level="L0", mode="grpo", paper_prompts=False):
    if level not in LEVELS or mode not in MODES:
        raise ValueError("level must be L0 or L1, mode grpo or harbor")
    algo, n, D = spec["algorithm"], spec["n"], spec["D"]
    name = "SARSA" if algo == "sarsa" else "actor-critic"
    params = "`w`" if algo == "sarsa" else "`lam` and `w`"
    update, consts, rule = _update(spec)
    out = []
    out.append(f"# Make a linear-attention layer carry out one {name} update\n")
    out.append(
        "A one-layer linear-attention transformer can carry out one step of a reinforcement-learning update in "
        "context: the prompt holds n transitions and the current parameters, and the layer's output holds the "
        "updated parameters (Liang and Lai, *Transformers Provably Implement In-Context Reinforcement Learning with "
        "Policy Improvement*, arXiv 2605.05755). Your job is to choose the layer's two weight matrices P and V so "
        "that it computes exactly the update below, for prompts laid out as below.\n")
    out.append("## The layer\n")
    out.append(
        f"The prompt H is a real matrix with D = {D} rows and n + 1 = {n + 1} columns. Columns 0 to {n - 1} are the "
        f"context columns, one per transition j; column {n} is the query column. The layer computes\n\n"
        f"    out = H + (1/n) · V · H · (Hᵀ · P · H)\n\n"
        f"where P and V are real D × D matrices and n = {n}. There is no softmax, no mask and no other weight. The "
        f"layer's prediction is the query column of `out` (column {n}) read at the rows of the parameter "
        f"block{'' if algo == 'sarsa' else 's'} {params}.\n")
    out.append("## Prompt layout\n")
    out.append(f"Rows are numbered from 0; \"rows a-b\" includes both ends (H[a:b+1] in numpy).\n")
    out.append(_layout_table(spec) + "\n")
    out.append("Every other entry of H is 0.\n")
    out.append("## The update\n")
    out.append(
        f"x_j, xn_j, r_j{', g_j' if algo != 'sarsa' else ''} are the parts of context column j in the blocks "
        f"`x`, `xn`, `r`{', `g`' if algo != 'sarsa' else ''}; {'w is the part' if algo == 'sarsa' else 'λ and w are the parts'} "
        f"of the query column in the block{'' if algo == 'sarsa' else 's'} {params}. Sums run over the "
        f"context columns j = 0, ..., {n - 1}.\n\n{update}\n\nwith {consts}. The sums are {rule}. The layer must "
        f"output {"w'" if algo == 'sarsa' else "λ' and w'"} in the rows of {params} of its query column, for every "
        f"prompt with this layout.\n")
    out.append("## The spec file\n")
    out.append(
        "Your program receives this task's spec as a JSON file. It holds the same information as above: `start` and "
        "`stop` of a block are Python slice bounds (rows start to stop − 1); `next_features` is \"raw\" (`xn` holds "
        "the next features as they are; the update multiplies them by `gamma`) or \"discounted\" (`xn` already holds "
        "`gamma` times the next features; the update uses them as they are); `normalization` is \"mean\" (the sums "
        "are divided by n) or \"sum\" (they are not); `m` is 0 for SARSA and `beta` is given for actor-critic only.\n")
    out.append("```json\n" + spec_json(spec) + "```\n")
    if level == "L1":
        out.append(CONSTRUCTION)
    out.append("## What to deliver\n")
    if mode == "grpo":
        out.append(
            "Reply with one Python program in a single ```python code block (if your reply has several, the last one "
            "counts). It is run as `python3 solution.py SPEC_JSON OUT_NPZ`")
    else:
        out.append(
            "Write the program to `/app/solution.py`. Only that file is copied to a separate verifier container, "
            "where it is run as `python3 /app/solution.py SPEC_JSON OUT_NPZ`")
    out[-1] += (
        " and must write OUT_NPZ with numpy arrays named `P` and `V`, each of shape (D, D) = "
        f"({D}, {D}) and dtype float32 or float64, for example with `np.savez(OUT_NPZ, P=P, V=V)`. SPEC_JSON is the "
        "spec file above. The program runs with Python 3.12 and numpy 2.0.2 (no other package) on one CPU, with "
        "2 GiB of address space per process, at most 64 processes and 30 seconds of wall-clock time in all, "
        "without network, as an unprivileged user that can write only its working directory, `/tmp` and "
        "`/dev/shm`. Any method that produces the matrices within these limits is allowed.\n")
    if mode == "harbor":
        out.append(
            "In this container, `/app/spec.json` is the spec above, and `/app/env/verifier_core.py` is the "
            "verifier's own scoring code without the hidden prompts, for you to test with: "
            "`python3 /app/solution.py /app/spec.json /tmp/out.npz && python3 /app/env/verifier_core.py check "
            "/app/spec.json /tmp/out.npz --seed 1` scores a candidate on public random prompts (the verifier uses its "
            "own hidden prompts). The program itself cannot import `verifier_core`: in the verifier it is not on the "
            "program's path and not readable by the program's user.\n")
    out.append("## Scoring\n")
    extra = ""
    if paper_prompts:
        extra = (", and also on 32 prompts from the paper's own data generator (random MDPs, same layout"
                 + ("; as in the paper's prompt, the `g` row of context column j there holds γ^j times the actor's "
                    "score vector, and the update uses the `g` rows as they are" if algo != "sarsa" else "") + ")")
    out.append(
        "The verifier runs the layer itself, in float64, with your P and V on 64 hidden prompts with this layout"
        f"{extra}. In 48 of the 64, every entry of the blocks in the table above is uniform in [−1, 1], except "
        "`one`, which is always exactly 1. In the other 16, each block except `one` is also multiplied by its own "
        "factor 10^u, with u uniform in [−1, 1] (a factor between 0.1 and 10). A random prompt in which a parameter "
        "block's update is tiny (‖updated_b − current_b‖ < 1e-8 · max(1, ‖current_b‖)) is drawn again. The "
        f"verifier computes the update directly and, for each parameter block b ({params}), takes the largest "
        "relative error over the prompts:\n\n"
        "    e_b = max over prompts of ‖prediction_b − updated_b‖ / ‖updated_b − current_b‖\n\n"
        "(an error as large as the update itself gives e_b = 1). The block scores r_b = clip(log10(1 / e_b) / 4, "
        "0, 1): 1 for e_b ≤ 1e-4, 0 for e_b ≥ 1, linear in log10(e_b) between. The reward is "
        f"{'r_w' if algo == 'sarsa' else 'the mean of r_lam and r_w'}. It is 0 if the program exits with a non-zero "
        "status, runs out of time or memory, or if OUT_NPZ is missing, not an npz file, larger than 2 MB, lacks `P` or `V`, has another "
        "shape or dtype, or has an entry that is not finite or is larger than 1e6 in absolute value.\n")
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    rows = {r["id"]: r for r in map(json.loads, (Path(__file__).parent / "variants.jsonl").read_text().splitlines())}
    vid = sys.argv[1] if len(sys.argv) > 1 else "t0001"
    level = sys.argv[2] if len(sys.argv) > 2 else "L0"
    mode = sys.argv[3] if len(sys.argv) > 3 else "grpo"
    print(render(rows[vid]["spec"], level, mode, paper_prompts=vid.startswith("paper-")))
