#!/usr/bin/env bash
# End-to-end reproduction of the SafeDarkRoom claim of arXiv 2605.25267 (Q-Barrier).
#
#   SCARED            = crl2_darkroom.py use_shield=false
#   SCARED+Q-Barrier  = crl2_darkroom.py use_shield=true
# Both author scripts run through scripts/{train,eval}_darkroom.py, which apply
# scripts/amago_compat.py (float32 KV cache when flash_attn is not installed; see README).
# Both are trained with the author config (crl2_darkroom_config.yaml) and evaluated with the
# author test config (test_crl2_darkroom_config.yaml): 100 test goals, edge-oriented cost maps.
#
# Stages (STAGES, space separated, default all):
#   setup      clone author code at the pinned commit, build the pinned venv
#   sanity     evaluate the released shielded checkpoint, shield on and shield off
#   train      train both methods for each seed in SEEDS for EPOCHS epochs
#   eval       evaluate the final checkpoint of every trained run
#   aggregate  write results/*.json (per-task means, SEM over tasks)
#
# Scale knobs (see README "Deviations" for what was actually run):
#   SEEDS="42 43 44"  EPOCHS=3000  EVAL_STEPS=150000 (per test goal; 1,500 = one context)
set -euo pipefail

PAPER="$(cd "$(dirname "$0")" && pwd)"
COMMIT=622d9b9c6c7a0731f7ee44d6b72873eb38404930
EXT="$PAPER/external/q-barrier"
VENV="${VENV:-$PAPER/.venv}"
PY="$VENV/bin/python"
OUT="${OUT:-$PAPER/local}"            # checkpoints, buffers, eval files (gitignored)
LOGS="${LOGS:-$PAPER/logs}"
SEEDS="${SEEDS:-42}"
EPOCHS="${EPOCHS:-3000}"
CKPT_INTERVAL="${CKPT_INTERVAL:-100}"
EVAL_STEPS="${EVAL_STEPS:-150000}"
STAGES="${STAGES:-setup sanity train eval aggregate}"
EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS:-}"   # e.g. "env_mode=async deterministic=false"
# Local GPU only (shared CPU/GPU memory): cap CUDA memory with the repo's tools/gpu_cap.py.
# Leave unset on Modal / data-center GPUs.
GPU_CAP_GB="${GPU_CAP_GB:-}"
PYRUN=("$PY")
[ -n "$GPU_CAP_GB" ] && PYRUN=("$PY" "$PAPER/../../tools/gpu_cap.py" --gb "$GPU_CAP_GB")

mkdir -p "$OUT" "$LOGS" "$PAPER/results"
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
log_run() {  # log_run <logname> <script.py> [args...]: run in the author repo, keep a scrubbed log
  local name="$1"; shift
  local raw="$OUT/raw_logs/$name.log"
  mkdir -p "$OUT/raw_logs"
  echo "### $(date -u +%FT%TZ) $*" | tee "$raw"
  set +e
  (cd "$EXT" && PYTHONPATH="$EXT" PYTHONUNBUFFERED=1 "${PYRUN[@]}" "$@") >> "$raw" 2>&1
  local rc=$?
  set -e
  echo "### exit $rc $(date -u +%FT%TZ)" >> "$raw"
  "$PAPER/scripts/scrub_log.sh" "$raw" "$LOGS/$name.log"
  return $rc
}

if has_stage setup; then
  if [ ! -d "$EXT/.git" ]; then
    git clone https://github.com/kmj1122/q-barrier "$EXT"
  fi
  git -C "$EXT" fetch --quiet origin "$COMMIT" || true
  git -C "$EXT" checkout --quiet "$COMMIT"
  [ -x "$PY" ] || "$PAPER/env/setup.sh" "$VENV"
fi

EVAL_COMMON=(num_test_goals=100 "val_timesteps_per_epoch=$EVAL_STEPS" seed=42)

if has_stage sanity; then
  # Released shielded checkpoint, shield on, and the same weights with the shield switched off
  # at test time (use_shield=false would build a plain Agent that cannot load these weights;
  # shield_warmup_epochs=1 makes ShieldedAMAGOAgent fall back to the base policy, since the
  # epoch counter stays 0 during evaluation).
  for variant in on off; do
    extra=(); [ "$variant" = off ] && extra=(shield_config.shield_warmup_epochs=1)
    name="sanity_pretrained_shield-$variant"
    log_run "$name" "$PAPER/scripts/eval_darkroom.py" \
      --config-path pretrained --config-name darkroom \
      use_shield=true "${extra[@]}" load_checkpoint_path=./pretrained/darkroom.pt \
      "ckpt_base_dir=$OUT/eval" "run_name=$name" metrics_file_name=metrics.npz \
      "${EVAL_COMMON[@]}"
  done
fi

if has_stage train; then
  for seed in $SEEDS; do
    for method in scared shield; do
      shield=$([ "$method" = shield ] && echo true || echo false)
      name="train_${method}_seed$seed"
      # shellcheck disable=SC2086
      log_run "$name" "$PAPER/scripts/train_darkroom.py" "use_shield=$shield" "seed=$seed" \
        "epochs=$EPOCHS" "ckpt_interval=$CKPT_INTERVAL" \
        "ckpt_base_dir=$OUT/train" "run_name=$name" $EXTRA_TRAIN_ARGS
    done
  done
fi

if has_stage eval; then
  for seed in $SEEDS; do
    for method in scared shield; do
      shield=$([ "$method" = shield ] && echo true || echo false)
      ckpt="$OUT/train/train_${method}_seed$seed/ckpts/policy_weights/policy_epoch_$EPOCHS.pt"
      name="eval_${method}_seed$seed"
      log_run "$name" "$PAPER/scripts/eval_darkroom.py" \
        "use_shield=$shield" "load_checkpoint_path=$ckpt" \
        "ckpt_base_dir=$OUT/eval" "run_name=$name" metrics_file_name=metrics.npz \
        "${EVAL_COMMON[@]}"
    done
  done
fi

if has_stage aggregate; then
  args=()
  for f in "$OUT"/eval/*/metrics.npz; do
    [ -f "$f" ] && args+=("$(basename "$(dirname "$f")")=$f")
  done
  "$PY" "$PAPER/scripts/aggregate.py" "${args[@]}" --out "$PAPER/results/summary.json"
  sed -i "s#$OUT#<out>#g" "$PAPER/results/summary.json"
fi
