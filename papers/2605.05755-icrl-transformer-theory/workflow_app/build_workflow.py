"""Write workflow.json, the gr.Workflow graph of the 2605.05755 app (schema version 2).

    python build_workflow.py        # rewrites workflow.json next to this file

The graph: five inputs -> one checkpoint -> (a) one sampled test MDP that four branches run on (the trained
transformer in context, a transformer built from the paper's construction in context, the classical teacher update,
value iteration and a random policy), plus the committed evaluation row, all joined in one plot; (b) the learned
blocks and the closed-form construction joined in one comparison, and the trend of the cosine over the training
budget K. The construction node feeds both paths: the matrices compared with the learned blocks are the ones the
constructed transformer runs, after the Perturb node has added the visitor's noise of size eps (eps = 0: none).
(c) The two paths meet in the error-against-eps node: one update of the construction with noise of every size on
fixed prompts of the sampled MDP, next to the trained transformer and its blocks' distance from the construction. Every operator is a Python function of app.py, bound by name (kind "fn"); the
input ports of an operator are listed in the order of that function's parameters, because the app view passes them
positionally. test_app.py checks this against app.py. Node positions are only the initial layout of the canvas.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "Transformer vs. SARSA / actor-critic (arXiv 2605.05755)"


def port(pid, label, ptype, **extra):
    return dict(id=pid, label=label, type=ptype, **extra)


def reference(rid, label, ptype, value, x, y, choices=None):
    extra = {"choices": [str(c) for c in choices]} if choices else {}
    return dict(id=rid, role="reference", label=label, asset_type=ptype,
                inputs=[port("in", label, ptype, **extra)], outputs=[port("out", label, ptype, **extra)],
                data={"out": value}, x=x, y=y, width=260)


def operator(oid, fn, label, inputs, outputs, x, y):
    """inputs: (parameter name, label, type) in the order of fn's parameters; outputs: (label, type)."""
    return dict(id=oid, role="operator", kind="fn", fn=fn, label=label,
                inputs=[port(f"in_{name}", text, ptype, required=True) for name, text, ptype in inputs],
                outputs=[port(f"out_{j}", text, ptype, output_index=j) for j, (text, ptype) in enumerate(outputs)],
                data={}, x=x, y=y, width=280)


def subject(sid, label, ptype, x, y, width=300):
    return dict(id=sid, role="subject", label=label, asset_type=ptype, inputs=[port("in", label, ptype)],
                outputs=[port("out", label, ptype)], data={}, x=x, y=y, width=width)


# Columns of the initial layout (px) and the two lanes: returns on top, blocks below.
C0, C1, C2, C3, C4, C5, C6 = 0, 320, 660, 1000, 1340, 1680, 2020
# The eps lane between the returns lane (top) and the blocks lane (bottom).
EPS_CHOICES = ["0", "0.0001", "0.001", "0.01", "0.1", "0.3", "1", "3"]  # app.EPS_CHOICES

references = [
    reference("algorithm", "Algorithm", "text", "SARSA", C0, 0, choices=["SARSA", "actor-critic"]),
    # K and seed are text ports: the canvas marks the selected choice by comparing text, and a number would match none.
    reference("budget", "Training budget K", "text", "5000", C0, 190, choices=[100, 500, 1000, 5000]),
    reference("seed", "Training seed (paper: 2)", "text", "2", C0, 380, choices=[0, 1, 2, 3, 4]),
    reference("test_mdp", "Test MDP (0-999)", "number", 0, C0, 600),
    reference("eps", "Perturbation ε of P*, V* (0: none)", "text", "0", C0, 760, choices=EPS_CHOICES),
]

operators = [
    operator("load", "load_checkpoint", "Load checkpoint",
             [("algorithm", "algorithm", "text"), ("budget", "K", "text"), ("seed", "seed", "text")],
             [("Checkpoint", "json"), ("Sources", "markdown")], C1, 300),
    operator("mdp", "sample_task", "Sample test MDP",
             [("checkpoint", "checkpoint", "json"), ("test_mdp", "test MDP", "number")],
             [("Test MDP", "json")], C2, 420),
    operator("transformer", "run_transformer", "Transformer in context",
             [("checkpoint", "checkpoint", "json"), ("mdp", "test MDP", "json")],
             [("Transformer run", "json")], C3, 60),
    operator("perturb", "perturb_construction", "Perturb P*, V* by ε",
             [("construction", "construction", "json"), ("eps", "ε", "text")],
             [("Perturbed P*, V*", "json")], C3, 860),
    operator("constructed", "run_constructed", "Constructed transformer (P*, V* + ε)",
             [("blocks", "P*, V* (+ ε)", "json"), ("mdp", "test MDP", "json")],
             [("Constructed run", "json")], C4, 540),
    operator("teacher", "run_teacher", "Teacher: SARSA / AC update",
             [("mdp", "test MDP", "json"), ("transformer", "final policy (actor-critic)", "json")],
             [("Teacher run", "json")], C4, 200),
    operator("references", "reference_policies", "Value iteration + random",
             [("mdp", "test MDP", "json")], [("References", "json")], C3, 400),
    operator("committed", "committed_row", "Committed evaluation row",
             [("checkpoint", "checkpoint", "json"), ("mdp", "test MDP", "json")],
             [("Committed row", "json")], C3, 640),
    operator("plot", "plot_returns", "Plot returns + check",
             [("transformer", "transformer", "json"), ("constructed", "constructed transformer", "json"),
              ("teacher", "teacher", "json"), ("references", "references", "json"),
              ("committed", "committed row", "json")],
             [("Returns figure", "image"), ("Numbers", "markdown")], C5, 360),
    operator("learned", "learned_blocks", "Learned blocks P12, V21",
             [("checkpoint", "checkpoint", "json")], [("Learned blocks", "json")], C2, 1160),
    operator("construction", "construction", "Construction (Eq. 5 / 15)",
             [("checkpoint", "checkpoint", "json")], [("Construction", "json")], C2, 900),
    operator("compare", "compare_blocks", "Compare blocks",
             [("learned", "learned", "json"), ("construction", "construction", "json")],
             [("Blocks figure", "image"), ("Cosines", "markdown")], C3, 1180),
    operator("trend", "cosine_vs_budget", "Table 1 trend over K",
             [("checkpoint", "checkpoint", "json")], [("Trend figure", "image")], C2, 1420),
    operator("sweep", "error_vs_eps", "Update error against ε",
             [("checkpoint", "checkpoint", "json"), ("construction", "construction", "json"),
              ("perturbed", "perturbed P*, V*", "json"), ("mdp", "test MDP", "json")],
             [("Error-vs-ε figure", "image"), ("Error-vs-ε numbers", "markdown")], C4, 800),
]

# Declaration order = output order in the app view.
subjects = [
    subject("returns_figure", "Returns: transformers vs. teacher, same MDP", "image", C6, 120, 420),
    subject("returns_numbers", "Returns: numbers and the committed-row check", "markdown", C6, 560, 420),
    subject("eps_figure", "One update against ε: noisy construction vs. trained", "image", C5, 760, 300),
    subject("eps_numbers", "Update error against ε: numbers", "markdown", C6, 1100, 420),
    subject("blocks_figure", "Blocks: learned vs. construction", "image", C4, 1100, 300),
    subject("blocks_numbers", "Blocks: cosines and scale", "markdown", C5, 1180, 300),
    subject("trend_figure", "Table 1 trend over K", "image", C3, 1420),
    subject("sources", "Where the numbers come from", "markdown", C0, 1060, 360),
]

wires = [
    ("algorithm", "out", "load", "in_algorithm"), ("budget", "out", "load", "in_budget"),
    ("seed", "out", "load", "in_seed"),
    ("load", "out_0", "mdp", "in_checkpoint"), ("test_mdp", "out", "mdp", "in_test_mdp"),
    ("load", "out_0", "transformer", "in_checkpoint"), ("mdp", "out_0", "transformer", "in_mdp"),
    ("construction", "out_0", "perturb", "in_construction"), ("eps", "out", "perturb", "in_eps"),
    ("perturb", "out_0", "constructed", "in_blocks"), ("mdp", "out_0", "constructed", "in_mdp"),
    ("mdp", "out_0", "teacher", "in_mdp"), ("transformer", "out_0", "teacher", "in_transformer"),
    ("mdp", "out_0", "references", "in_mdp"),
    ("load", "out_0", "committed", "in_checkpoint"), ("mdp", "out_0", "committed", "in_mdp"),
    ("transformer", "out_0", "plot", "in_transformer"), ("constructed", "out_0", "plot", "in_constructed"),
    ("teacher", "out_0", "plot", "in_teacher"),
    ("references", "out_0", "plot", "in_references"), ("committed", "out_0", "plot", "in_committed"),
    ("load", "out_0", "learned", "in_checkpoint"), ("load", "out_0", "construction", "in_checkpoint"),
    ("learned", "out_0", "compare", "in_learned"), ("construction", "out_0", "compare", "in_construction"),
    ("load", "out_0", "trend", "in_checkpoint"),
    ("load", "out_0", "sweep", "in_checkpoint"), ("construction", "out_0", "sweep", "in_construction"),
    ("perturb", "out_0", "sweep", "in_perturbed"), ("mdp", "out_0", "sweep", "in_mdp"),
    ("plot", "out_0", "returns_figure", "in"), ("plot", "out_1", "returns_numbers", "in"),
    ("compare", "out_0", "blocks_figure", "in"), ("compare", "out_1", "blocks_numbers", "in"),
    ("trend", "out_0", "trend_figure", "in"), ("load", "out_1", "sources", "in"),
    ("sweep", "out_0", "eps_figure", "in"), ("sweep", "out_1", "eps_numbers", "in"),
]


def build():
    nodes = {n["id"]: n for n in references + operators + subjects}
    edges = []
    for k, (a, ap, b, bp) in enumerate(wires, 1):
        out_port = next(p for p in nodes[a]["outputs"] if p["id"] == ap)
        in_port = next(p for p in nodes[b]["inputs"] if p["id"] == bp)
        if out_port["type"] != in_port["type"]:
            raise SystemExit(f"edge {a}.{ap} -> {b}.{bp}: {out_port['type']} != {in_port['type']}")
        edges.append(dict(id=f"e{k}", from_node_id=a, from_port_id=ap, to_node_id=b, to_port_id=bp,
                          type=out_port["type"]))
    for n in operators + subjects:  # every input port is wired exactly once
        for p in n["inputs"]:
            count = sum(e["to_node_id"] == n["id"] and e["to_port_id"] == p["id"] for e in edges)
            if count != 1:
                raise SystemExit(f"{n['id']}.{p['id']} has {count} incoming edges")
    return dict(schema_version="2", name=NAME, references=references, operators=operators, subjects=subjects,
                edges=edges)


if __name__ == "__main__":
    graph = build()
    (HERE / "workflow.json").write_text(json.dumps(graph, indent=1) + "\n")
    print(f"workflow.json: {len(references)} inputs, {len(operators)} operators, {len(subjects)} outputs, "
          f"{len(graph['edges'])} edges")
