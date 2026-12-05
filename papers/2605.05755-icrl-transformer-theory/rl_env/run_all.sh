#!/usr/bin/env bash
# End-to-end run of the construction environment (arXiv 2605.05755): build, validate, calibrate, train, evaluate,
# audit, stage. These are the commands behind every result in rl_env/README.md, in order.
#
#   cd papers/2605.05755-icrl-transformer-theory && bash rl_env/run_all.sh <stage> [<stage> ...]
#   stages: setup build validate validate-x86 calibrate train evaluate harbor-check audit stage
#
# Nothing here uploads anything; "stage" only assembles the Hub folders under local/rlenv-hub/.
# GPU stages go through the repository's tools/gpu_cap.py (caps CUDA memory). On the project's machine each GPU
# stage ran in its own systemd user unit (systemd-run --user --unit=2605-rlenv-<name> --same-dir --collect ...),
# with a guard unit that stopped training if available memory fell below 20 GiB; the commands inside are these.
# validate-x86 runs on Modal and costs money (billed $0.034 for the recorded run): ask before running it.
set -euo pipefail

PY=local/rlenv-venv/bin/python             # env/requirements-build.txt: numpy 2.0.2, torch 2.8.0 (CPU), Python 3.12
TPY=local/rlenv-train-venv/bin/python      # env/requirements-train-<arch>.txt: TRL 1.19, vLLM 0.34, PEFT 0.22
PPY=local/rlenv-plot-venv/bin/python       # env/requirements-plot.txt: matplotlib 3.11.2
CAP=../../tools/gpu_cap.py
MODEL=qwen3-4b-instruct-2507
RUN=local/rlenv-train/grpo-4b-L1
EVALDIR=local/rlenv-eval
export VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false

stage_setup() {
    uv venv local/rlenv-venv --python 3.12 && uv pip install -p local/rlenv-venv -r rl_env/env/requirements-build.txt \
        --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu
    uv venv local/rlenv-train-venv --python 3.12
    uv pip install -p local/rlenv-train-venv -r "rl_env/env/requirements-train-$(uname -m).txt" \
        --torch-backend cu130
    uv venv local/rlenv-plot-venv --python 3.12 && uv pip install -p local/rlenv-plot-venv -r rl_env/env/requirements-plot.txt
    (cd rl_env && docker build -f sandbox/Dockerfile -t rlenv-construct-sandbox:1 .)
    # the two base models, pinned by revision, into the paper's local Hub cache (train/models.py)
    HF_HUB_OFFLINE=0 $TPY - <<'EOF'
import sys
sys.path.insert(0, "rl_env/train")
from huggingface_hub import snapshot_download
from models import HF_CACHE, MODELS
for m in MODELS.values():
    snapshot_download(m["repo"], revision=m["revision"], cache_dir=HF_CACHE)
EOF
}

stage_build() {
    $PY -I rl_env/variants/make_variants.py                     # variants.jsonl: 1,024 training + 258 held-out
    $PY rl_env/variants/paper_prompts.py                        # needs the author code at e9ad857a (README)
    $PY -I rl_env/harbor/build_tasks.py --ids heldout --level L0     # 258 Harbor tasks + registry.json
}

stage_validate() {
    $PY -I rl_env/validation/validate_direct.py --workers 4                        # oracle + baselines, no Docker
    $PY -I rl_env/validation/validate_sandbox.py --workers 8 --tag all   # oracle on all variants; the rest on a sample
    $PY -I rl_env/validation/harbor_validation.py build --set heldout
    harbor run -p local/rlenv-harbor/heldout -a oracle -n 4 -o local/rlenv-jobs --job-name oracle-heldout-arm64 -q
    $PY -I rl_env/validation/harbor_validation.py summarize local/rlenv-jobs/oracle-heldout-arm64 --tag oracle_heldout_arm64
    $PY -I rl_env/validation/harbor_validation.py build --set baselines --variants paper-ac,h110
    harbor run -p local/rlenv-harbor/baselines -a oracle -n 4 -o local/rlenv-jobs --job-name baselines-arm64-renamed -q
    $PY -I rl_env/validation/harbor_validation.py summarize local/rlenv-jobs/baselines-arm64-renamed --tag baselines_arm64_renamed
}

stage_validate_x86() {   # Modal (x86_64): costs money, ask first
    $PY -I - <<'EOF'
import sys
from pathlib import Path
sys.path[:0] = ["rl_env/harbor", "rl_env/baselines"]
import build_tasks
from programs import PROGRAMS
out = Path("local/rlenv-harbor/x86")
if out.exists():
    build_tasks.shutil.rmtree(out)
out.mkdir(parents=True)
rows = build_tasks.load_rows()
names = [build_tasks.build(r, out, "L0") for r in
         build_tasks.select(rows, "paper-sarsa,paper-ac,h001,h002,h003,h004,h005,h006,h007,h008")]
row = build_tasks.select(rows, "paper-ac")[0]
for p in [p for p in PROGRAMS if p.startswith("cheat_")]:
    names.append(build_tasks.build(row, out, "L0", p, PROGRAMS[p]))
print(len(names), "tasks")
EOF
    harbor run -p local/rlenv-harbor/x86 -a oracle -e modal -n 4 -o local/rlenv-jobs --job-name x86-modal -q
    $PY -I rl_env/validation/harbor_validation.py summarize local/rlenv-jobs/x86-modal --tag x86_modal
}

stage_calibrate() {
    for m in qwen3-1.7b $MODEL; do
        $TPY $CAP --gb 30 rl_env/train/sample.py --model $m --set calibration --levels L0,L1 --samples 8 \
            --out "local/rlenv-logs/calibration-$m.jsonl"
        # committed copies (scrubbed of local paths): rl_env/tools/scrub_copy.py rl_env/calibration <files> --gzip
    done
    $TPY $CAP --gb 40 rl_env/train/grpo.py --model $MODEL --level L1 --out local/rlenv-train/timing-4b-L1 \
        --max-steps 2 --save-steps 1000 --micro-batch 4                         # timing run
}

stage_train() {   # about a day on the project's GPU (README, step 5); add --resume to continue from a checkpoint
    $TPY $CAP --gb 40 rl_env/train/grpo.py --model $MODEL --level L1 --out $RUN --micro-batch 4
    $PPY -I rl_env/train/curve.py $RUN local/rlenv-logs/grpo-4b-L1.log --out rl_env/results/training_curve
    $TPY -I rl_env/train/adapter_drift.py $RUN --out rl_env/results/adapter_drift.json   # diagnostic, post hoc
}

stage_evaluate() {
    local adapter=$RUN/checkpoint-200
    for lv in L1 L0; do
        g=""; [ $lv = L1 ] && g="--greedy"
        $TPY $CAP --gb 30 rl_env/train/sample.py --model $MODEL --set heldout --levels $lv --samples 8 $g \
            --workers 4 --out $EVALDIR/base-heldout-$lv.jsonl
        $TPY $CAP --gb 30 rl_env/train/sample.py --model $MODEL --adapter $adapter --set heldout --levels $lv \
            --samples 8 $g --workers 4 --out $EVALDIR/trained-heldout-$lv.jsonl
    done
    $TPY $CAP --gb 30 rl_env/train/sample.py --model $MODEL --adapter $adapter --set calibration --levels L1 \
        --samples 8 --workers 4 --out $EVALDIR/trained-calibration-L1.jsonl
    for lv in L1 L0; do
        $PY -I rl_env/train/evaluate.py $EVALDIR/base-heldout-$lv.jsonl $EVALDIR/trained-heldout-$lv.jsonl \
            --level $lv --out rl_env/results/heldout_$lv
    done
    # base calibration: the L1 lines of calibration/calibration-<model>.jsonl.gz (written by stage_calibrate)
    $PY -I rl_env/train/evaluate.py rl_env/calibration/calibration-$MODEL.jsonl.gz \
        $EVALDIR/trained-calibration-L1.jsonl --level L1 --out rl_env/results/calibration_L1
}

stage_harbor_check() {   # same reward through Harbor for a sample of the trained model's programs
    $PY -I rl_env/validation/harbor_rollouts.py build $EVALDIR/trained-heldout-L1.jsonl --count 20
    harbor run -p local/rlenv-harbor/rollouts -a oracle -n 4 -o local/rlenv-jobs --job-name rollouts-trained-L1 -q
    $PY -I rl_env/validation/harbor_rollouts.py compare $EVALDIR/trained-heldout-L1.jsonl \
        local/rlenv-jobs/rollouts-trained-L1 --count 20 --tag trained_L1
}

stage_audit() {
    $PY -I rl_env/audit/audit.py --eval $EVALDIR/base-heldout-L1.jsonl $EVALDIR/trained-heldout-L1.jsonl \
        $EVALDIR/trained-heldout-L0.jsonl $EVALDIR/trained-calibration-L1.jsonl --train $RUN/rollouts.jsonl \
        --read-from $EVALDIR/trained-heldout-L1.jsonl --out rl_env/audit --workers 4
}
# Logs and per-completion files are committed only as scrubbed copies: rl_env/tools/scrub_copy.py DEST FILES [--gzip]
# (local paths, user and host names replaced; then the secrets check), and Harbor jobs with rl_env/tools/save_job.py.

stage_stage() {   # assemble (not upload) the Hub dataset and model folders; both refuse uncommitted changes
    $PY -I -B rl_env/hub/stage.py
    $PY -I -B rl_env/hub/stage_model.py
}

[ $# -gt 0 ] || { sed -n '2,12p' "$0"; exit 0; }
for s in "$@"; do "stage_${s//-/_}"; done
