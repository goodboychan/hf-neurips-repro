"""Run the author training script `crl2_darkroom.py` with scripts/amago_compat.py applied.

Run from the author repo root (external/q-barrier); all arguments are Hydra overrides for
the author script, e.g.  python ../../scripts/train_darkroom.py use_shield=true seed=42
"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amago_compat  # noqa: E402

amago_compat.apply()
script = os.path.join(os.getcwd(), "crl2_darkroom.py")
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
