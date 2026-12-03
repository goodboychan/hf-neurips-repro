#!/bin/sh
# End-to-end reproduction of Appendix E (Tables 5-6) of arXiv 2508.18741 (NeurIPS 2026),
# from the authors' code at the pinned commit. Pure NumPy, CPU only.
# ~35 min on 8 vCPU for both seed sets plus ~15 min for the T = 80,000 check (HF CPU sandbox;
# a fresh 8-vCPU x86 VM took 62 min in all); ~1.5 h on 2 cores without the check. Scale --procs to
# your core count.
# Run it inside a virtual environment: it calls `python` and `pip`, which a fresh Ubuntu 24.04 does not
# provide (no `python` command; the system pip refuses with PEP 668), e.g.
#   python3 -m venv .venv && . .venv/bin/activate && sh run_reproduction.sh
set -e

COMMIT=9694ceb6a0213187a74880d7ace3773975bb3f95
HERE=$(cd "$(dirname "$0")" && pwd)
pip install -r "$HERE/env/requirements.txt"   # pinned: numpy==2.5.5, matplotlib==3.11.2

rm -rf soft-brm-stability
git clone https://github.com/jajajang/soft-brm-stability.git
cd soft-brm-stability && git checkout "$COMMIT" && cd ..

export OMP_NUM_THREADS=1

for SEED in 0 1; do
    DIR="seed$SEED"
    mkdir -p "$DIR"
    python soft-brm-stability/brm_stability.py --widths 8 16 32 --data iid \
        --seed "$SEED" --out "$DIR/results_iid.jsonl" --procs 8
    python soft-brm-stability/brm_stability.py --widths 16 --data trajectory \
        --seed "$SEED" --out "$DIR/results_traj.jsonl" --procs 7
    ( cd "$DIR" && python "../soft-brm-stability/analyze.py" results_iid.jsonl results_traj.jsonl )
    echo "=== seed $SEED done: $DIR/summary.json, $DIR/results_*.jsonl ==="
done

# Confirmation run: seed 1, i.i.d., H = 16 and 32, n = 3200 and 6400, at twice the iteration budget.
# Same per-config seeds as seed1/, so the first 40,000 iterations are identical; it shows that the
# n = 6400 excess over the exact empirical minimizer at T = 40,000 is residual optimization error.
mkdir -p T80k
python soft-brm-stability/brm_stability.py --widths 16 32 --ns 3200 6400 --seed 1 --T 80000 --data iid \
    --out T80k/results_T80000.jsonl --procs 4 > T80k/run.log 2>&1
echo "=== T = 80,000 check done: T80k/results_T80000.jsonl ==="

echo "Seed 0 reproduces the authors' raw result files to about 1e-12 (largest absolute difference: 1.5e-12 on an x86 VM);"
echo "compare with results_iid.jsonl / results_traj.jsonl in the author repo."
