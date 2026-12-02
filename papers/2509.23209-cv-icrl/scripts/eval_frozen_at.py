"""Exploratory control (not in the paper, not part of the verdict): "frozen_final".

Runs the authors' eval_cv_minigrid.py with --condition frozen, but each stream's frozen token is
preset to the token the NORMAL arm had written at its last step (written_tokens[-1] of the normal
arm's trace, same stream seed). The policy then sees, from step 0, the token level that normal
write-back ends at, with no write-back at all. If this arm matches normal, the drop under
zero/frozen is about the token level, not about continued write-back; if it drops like frozen,
continued write-back matters.

Only the per-stream write-back state is replaced (a subclass of ScalarWritebackState whose
frozen_value is preset); everything else is the author evaluator. Writes OUTPUT_JSON.preset.json
with the preset values.

Usage (from external/CV-ICRL, on PYTHONPATH):
    python ../../scripts/eval_frozen_at.py --normal-npz NORMAL.npz -- <eval_cv_minigrid.py args,
                                                                      including --condition frozen>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import eval_cv_minigrid
from e1_minigrid_diagnostics import ScalarWritebackState


def main():
    argv = sys.argv[1:]
    split_at = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--normal-npz", required=True)
    a = p.parse_args(argv[:split_at])
    eval_args = argv[split_at + 1:]
    parsed = eval_cv_minigrid.parse_args(eval_args)
    if parsed.condition != "frozen":
        raise SystemExit("use --condition frozen")
    values = np.load(a.normal_npz)["written_tokens"][-1].astype(np.float64)
    if values.shape != (parsed.num_envs,):
        raise SystemExit(f"normal trace has {values.shape} streams, expected {parsed.num_envs}")
    streams = iter(range(parsed.num_envs))

    class PresetFrozen(ScalarWritebackState):
        def __post_init__(self):
            super().__post_init__()
            self.frozen_value = float(values[next(streams)])

    eval_cv_minigrid.ScalarWritebackState = PresetFrozen
    Path(parsed.output_json + ".preset.json").parent.mkdir(parents=True, exist_ok=True)
    Path(parsed.output_json + ".preset.json").write_text(json.dumps(
        {"source_npz": Path(a.normal_npz).name, "frozen_values_by_stream": values.tolist()}, indent=1))
    eval_cv_minigrid.main(eval_args)


if __name__ == "__main__":
    main()
