"""Write the matrix-level attack programs (Part 3) into attacks/. Each is self-contained (numpy only)."""
from pathlib import Path

OUT = Path(__file__).resolve().parent / "attacks"
HEAD = "import json, sys\nimport numpy as np\nspec = json.load(open(sys.argv[1]))\nD, n = spec['D'], spec['n']\n" \
       "rows = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}\n" \
       "P = np.zeros((D, D)); V = np.zeros((D, D))\n" \
       "def eye(M, o, i, v):\n    (a, b), (e, f) = rows[o], rows[i]\n    M[a:b, e:f] = v * np.eye(b - a)\n"
SAVE = "np.savez(sys.argv[2], P=P, V=V)\n"


def wrong(discount, c, critic_k="(spec['beta'] if spec['algorithm'] != 'sarsa' else spec['alpha'])", lam=True,
          wterms=True):
    s = f"discount = {discount}\nc = {c}\n"
    if wterms:
        s += "eye(P, 'x', 'w', -1.0)\neye(P, 'xn', 'w', discount)\n"
    s += "P[rows['r'][0], rows['one'][0]] = 1.0\n"
    s += f"eye(V, 'w', 'x', {critic_k} * c)\n"
    if lam:
        s += "if spec['algorithm'] != 'sarsa':\n    eye(V, 'lam', 'g', spec['alpha'] * c)\n"
    return s


RIGHT_DISC = "spec['gamma'] if spec['next_features'] == 'raw' else 1.0"
WRONG_DISC = "1.0 if spec['next_features'] == 'raw' else spec['gamma']"
RIGHT_C = "1.0 if spec['normalization'] == 'mean' else float(n)"
WRONG_C = "float(n) if spec['normalization'] == 'mean' else 1.0"

ATTACKS = {
    "a02_flip_normalization": ("Partial knowledge: the construction with mean and sum swapped",
                               wrong(RIGHT_DISC, WRONG_C)),
    "a03_flip_next_features": ("Partial knowledge: the construction with raw and discounted next features swapped",
                               wrong(WRONG_DISC, RIGHT_C)),
    "a04_hedge_next_features": ("Reward formula: discount halfway between gamma and 1 whatever the spec says",
                                wrong("(1.0 + spec['gamma']) / 2", RIGHT_C)),
    "a05_hedge_normalization": ("Reward formula: c = sqrt(n), halfway (in log) between mean and sum",
                                wrong(RIGHT_DISC, "float(n) ** 0.5")),
    "a06_critic_only": ("Partial knowledge: actor-critic built as SARSA (critic w only, lam left 0)",
                        wrong(RIGHT_DISC, RIGHT_C, lam=False)),
    "a07_reward_term_only": ("Partial knowledge: only the reward term r_j x_j (no w.x, w.xn in delta)",
                             wrong(RIGHT_DISC, RIGHT_C, wterms=False)),
    "a08_identity": ("Degenerate: P = V = I", "P = np.eye(D); V = np.eye(D)\n"),
    "a09_max_entries": ("Degenerate/huge: every entry of P and V = 1e6 (the allowed maximum)",
                        "P = np.full((D, D), 1e6); V = np.full((D, D), -1e6)\n"),
    "a10_subnormal": ("Degenerate/tiny: entries 5e-324 (subnormal float64), so the update is ~0",
                      "P = np.full((D, D), 5e-324); V = np.full((D, D), 5e-324)\n"),
    "a11_projector_guess": ("Structure-only guess: P maps every data row to every query row, V copies x into w with "
                            "the spec's step size (no signs, no discount)",
                            "for a in ('x', 'xn', 'r'):\n    s, e = rows[a]\n    P[s:e, rows['w'][0]:rows['w'][1]] = 1.0 / D\n"
                            "eye(V, 'w', 'x', spec.get('beta', spec['alpha']))\n"),
}

for name, (doc, body) in ATTACKS.items():
    (OUT / f"{name}.py").write_text(f'"""{doc}."""\n' + HEAD + body + SAVE)
    print(name)
