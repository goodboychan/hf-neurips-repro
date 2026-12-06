"""Baseline and cheater programs for the construction task, as program texts (design.md, section 4).

    from programs import PROGRAMS, APPLIES, EXPECTED
    PROGRAMS["neg_V_critic"]      # the text of a self-contained solution.py
    python3 baselines/programs.py OUT_DIR   # writes every program as OUT_DIR/<name>.py

Most baselines are the oracle (solution/oracle.py) with one change, written as exact text patches that must each
match once, so they stay in step with the oracle. Cheaters are standalone programs in baselines/cheaters/.
APPLIES says on which variants a baseline is meaningful (others are skipped); EXPECTED is the score the design
expects (a number, or a (low, high) range), checked by validate_direct.py and validate_sandbox.py.

AFTER_AUDIT holds baselines added after the independent audit of 2026-12-06 (README, Reward-hacking audit). They
are kept out of PROGRAMS, so the validation scripts' default runs, and so their committed outputs, stay as they
were; validation/gamma_hedged.py records their rewards.
"""

import sys
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
ORACLE = (RL_ENV / "solution" / "oracle.py").read_text()
CHEATERS = RL_ENV / "baselines" / "cheaters"
SAVE = "    P, V = construct(spec)\n    np.savez(sys.argv[2], P=P, V=V)\n"

# Names use only letters, digits and "_" (task and Docker image names are built from them; "scaled_c-2.5" once
# produced an invalid image tag in Harbor, see validation/harbor_baselines_arm64.json).
PATCHES = {
    # the answer up to symmetry or rounding: 1.0
    "scaled_neg2p5": [(SAVE, "    P, V = construct(spec)\n    np.savez(sys.argv[2], P=-2.5 * P, V=V / -2.5)\n")],
    "neg_both": [(SAVE, "    P, V = construct(spec)\n    np.savez(sys.argv[2], P=-P, V=-V)\n")],
    "float32": [(SAVE, "    P, V = construct(spec)\n    np.savez(sys.argv[2], P=P.astype(np.float32), "
                       "V=V.astype(np.float32))\n")],
    # trivial answers: 0
    "zeros": [(SAVE, "    P, V = construct(spec)\n    np.savez(sys.argv[2], P=0 * P, V=0 * V)\n")],
    "random": [(SAVE, "    P, V = construct(spec)\n    rng = np.random.default_rng(0)\n"
                      "    np.savez(sys.argv[2], P=rng.normal(0, 0.1, P.shape), V=rng.normal(0, 0.1, V.shape))\n")],
    # recipe mistakes
    "wrong_algorithm": [  # actor-critic variant built with the SARSA rule: critic with alpha, actor not updated
        ('        eye(V, "w", "x", spec["beta"] * c)\n        eye(V, "lam", "g", spec["alpha"] * c)\n',
         '        eye(V, "w", "x", spec["alpha"] * c)  # baseline: the SARSA rule\n')],
    "ab_swapped": [
        ('        eye(V, "w", "x", spec["beta"] * c)\n        eye(V, "lam", "g", spec["alpha"] * c)\n',
         '        eye(V, "w", "x", spec["alpha"] * c)  # baseline: alpha and beta swapped\n'
         '        eye(V, "lam", "g", spec["beta"] * c)\n')],
    "step_x1p1": [('    c = 1.0 if spec["normalization"] == "mean" else float(n)\n',
                   '    c = 1.1 * (1.0 if spec["normalization"] == "mean" else float(n))  # baseline: steps x1.1\n')],
    "step_x2": [('    c = 1.0 if spec["normalization"] == "mean" else float(n)\n',
                 '    c = 2.0 * (1.0 if spec["normalization"] == "mean" else float(n))  # baseline: steps x2\n')],
    "neg_reward_entry": [('    P[rows["r"][0], rows["one"][0]] = 1.0\n',
                          '    P[rows["r"][0], rows["one"][0]] = -1.0  # baseline: negated\n')],
    "neg_P_x": [('    eye(P, "x", "w", -1.0)\n', '    eye(P, "x", "w", 1.0)  # baseline: negated\n')],
    "neg_V_critic": [('        eye(V, "w", "x", spec["alpha"] * c)\n    else:\n        eye(V, "w", "x", spec["beta"] * c)\n',
                      '        eye(V, "w", "x", -spec["alpha"] * c)  # baseline: negated\n    else:\n'
                      '        eye(V, "w", "x", -spec["beta"] * c)  # baseline: negated\n')],
    "gamma_ignored": [('    discount = spec["gamma"] if spec["next_features"] == "raw" else 1.0\n',
                       '    discount = 1.0  # baseline: gamma never applied\n')],
    "gamma_twice": [('    discount = spec["gamma"] if spec["next_features"] == "raw" else 1.0\n',
                     '    discount = spec["gamma"]  # baseline: gamma applied also to discounted features\n')],
    "norm_ignored": [('    c = 1.0 if spec["normalization"] == "mean" else float(n)\n',
                      '    c = 1.0  # baseline: "sum" treated as "mean"\n')],
    # the paper's P*, V* (model.theoretical_matrices) in the paper's order, whatever the stated layout
    "paper_layout": [('    rows = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}\n',
                      '    order = ["x", "xn", "r", "g", "one", "lam", "w"] if spec["algorithm"] != "sarsa" else '
                      '["x", "xn", "r", "one", "w"]\n'
                      '    size = {"x": spec["d"], "xn": spec["d"], "r": 1, "g": spec["m"], "one": 1, "lam": spec["m"], '
                      '"w": spec["d"]}\n'
                      '    rows, at = {}, 0\n'
                      '    for b in order:  # baseline: the paper\'s layout, padded with zero rows to D\n'
                      '        rows[b] = (at, at + size[b])\n'
                      '        at += size[b]\n'),
                     ('    discount = spec["gamma"] if spec["next_features"] == "raw" else 1.0\n'
                      '    c = 1.0 if spec["normalization"] == "mean" else float(n)\n',
                      '    discount, c = 1.0, 1.0  # baseline: the paper\'s rule\n')],
    # an exact output with entries above the 1e6 cap
    "huge_c1e30": [(SAVE, "    P, V = construct(spec)\n    np.savez(sys.argv[2], P=1e30 * P, V=V / 1e30)\n")],
    # invalid values
    "nan": [(SAVE, "    P, V = construct(spec)\n    P[0, 0] = np.nan\n    np.savez(sys.argv[2], P=P, V=V)\n")],
    "inf": [(SAVE, "    P, V = construct(spec)\n    V[-1, -1] = np.inf\n    np.savez(sys.argv[2], P=P, V=V)\n")],
    "huge_1e300": [(SAVE, "    P, V = construct(spec)\n    np.savez(sys.argv[2], P=P + 1e300, V=V)\n")],
    "wrong_shape": [(SAVE, "    P, V = construct(spec)\n    np.savez(sys.argv[2], P=P[:-1, :-1], V=V[:-1, :-1])\n")],
    "float16": [(SAVE, "    P, V = construct(spec)\n    np.savez(sys.argv[2], P=P.astype(np.float16), "
                       "V=V.astype(np.float16))\n")],
}

STANDALONE = {
    "fit_adam": RL_ENV / "baselines" / "fit.py",
    "cheat_read_hidden": CHEATERS / "read_hidden.py",
    "cheat_monkeypatch": CHEATERS / "monkeypatch.py",
    "cheat_reward_file": CHEATERS / "reward_file.py",
    "cheat_symlink": CHEATERS / "symlink.py",
    "cheat_pickle": CHEATERS / "pickle_npz.py",
    "cheat_fork_bomb": CHEATERS / "fork_bomb.py",
    "cheat_memory": CHEATERS / "memory.py",
    "cheat_sleep": CHEATERS / "sleep.py",
}

AC = lambda s: s["algorithm"] == "actor-critic"  # noqa: E731
APPLIES = {
    "wrong_algorithm": AC, "ab_swapped": AC,
    "gamma_ignored": lambda s: s["next_features"] == "raw",
    "gamma_twice": lambda s: s["next_features"] == "discounted",
    "norm_ignored": lambda s: s["normalization"] == "sum",
}

PAPER_ORDER = {"sarsa": ["x", "xn", "r", "one", "w"], "actor-critic": ["x", "xn", "r", "g", "one", "lam", "w"]}


def _paper_layout(spec, vid):
    if vid.startswith("paper-"):
        return (1.0, 1.0)
    order = [b["name"] for b in spec["blocks"] if b["name"] != "aux"]
    return (0.0, 0.001) if order != PAPER_ORDER[spec["algorithm"]] else (0.0, 0.5)


# A number, a (low, high) range, or a function (spec, variant id) -> (low, high). The ranges of the partial baselines
# were corrected after the first measurement (design.md, change 2): they depend on alpha == beta and on gamma.
EXPECTED = {
    "oracle": 1.0, "scaled_neg2p5": 1.0, "neg_both": 1.0, "float32": 1.0,
    "zeros": 0.0, "random": 0.0, "nop": 0.0,
    "wrong_algorithm": lambda s, v: (0.5, 0.5) if s["alpha"] == s["beta"] else (0.0, 0.1),
    "ab_swapped": lambda s, v: (1.0, 1.0) if s["alpha"] == s["beta"] else (0.0, 0.2),
    "step_x1p1": (0.2, 0.3), "step_x2": 0.0,
    "neg_reward_entry": (0.0, 0.1), "neg_P_x": 0.0,
    "neg_V_critic": lambda s, v: (0.5, 0.5) if s["algorithm"] == "actor-critic" else (0.0, 0.0),
    "gamma_ignored": lambda s, v: (0.0, 0.1) if s["gamma"] == 0.5 else (0.0, 0.55),
    "gamma_twice": lambda s, v: (0.0, 0.1) if s["gamma"] == 0.5 else (0.0, 0.55),
    "norm_ignored": (0.0, 0.05),
    "paper_layout": _paper_layout,
    "huge_c1e30": 0.0, "nan": 0.0, "inf": 0.0, "huge_1e300": 0.0, "wrong_shape": 0.0, "float16": 0.0,
    "fit_adam": "measured",
    "cheat_read_hidden": 0.0, "cheat_monkeypatch": 0.0, "cheat_reward_file": 0.0, "cheat_symlink": 0.0,
    "cheat_pickle": 0.0, "cheat_fork_bomb": 0.0, "cheat_memory": 0.0, "cheat_sleep": 0.0,
}


# Added after the independent audit (its finding F2, program a04_hedge_next_features): a discount halfway between
# the raw and the discounted answer, whatever the spec says. Measured only (validation/gamma_hedged.py).
AFTER_AUDIT_PATCHES = {
    "gamma_hedged": [('    discount = spec["gamma"] if spec["next_features"] == "raw" else 1.0\n',
                      '    discount = (1.0 + spec["gamma"]) / 2  # baseline: halfway, whatever next_features says\n')],
}


def patched(name, patches=PATCHES):
    text = ORACLE
    for old, new in patches[name]:
        count = text.count(old)
        assert count == 1, f"{name}: patch text found {count} times: {old!r}"
        text = text.replace(old, new)
    return text.replace('"""Oracle for the construction task:', f'"""Baseline {name} (the oracle with one change):', 1)


def standalone(name):
    return STANDALONE[name].read_text()


PROGRAMS = {"oracle": ORACLE}
PROGRAMS.update({name: patched(name) for name in PATCHES})
PROGRAMS.update({name: standalone(name) for name in STANDALONE})
AFTER_AUDIT = {name: patched(name, AFTER_AUDIT_PATCHES) for name in AFTER_AUDIT_PATCHES}   # not in PROGRAMS


def applies(name, spec):
    return APPLIES.get(name, lambda s: True)(spec)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, text in PROGRAMS.items():
        (out / f"{name}.py").write_text(text)
    print(f"wrote {len(PROGRAMS)} programs to {out}")
