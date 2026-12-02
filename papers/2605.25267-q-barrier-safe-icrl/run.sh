#!/usr/bin/env bash
# End-to-end reproduction of the SafeDarkRoom claim of arXiv 2605.25267 (Q-Barrier).
#
#   SCARED            = crl2_darkroom.py use_shield=false
#   SCARED+Q-Barrier  = crl2_darkroom.py use_shield=true
# Both author scripts run through scripts/{train,eval}_darkroom.py, which apply
# scripts/amago_compat.py (float32 KV cache when flash_attn is not installed) and, for
# evaluation, a memory-light copy of the author metric (same output; see README).
# Both are trained with the author config (crl2_darkroom_config.yaml) and evaluated with the
# author test config (test_crl2_darkroom_config.yaml): 100 test goals, edge-oriented cost maps.
#
# Stages (STAGES, space separated, default all):
#   setup      clone author code at the pinned commit, build the pinned venv
#   sanity     evaluate the released shielded checkpoint, shield on and shield off
#   train      train both methods for each seed in SEEDS for EPOCHS epochs
#              (TRAIN_ON=modal: modal_app.py, both methods in one H100 container, run
#               directories on the Modal Volume; TRAIN_ON=local: author schedule locally)
#   fetch      (TRAIN_ON=modal) download the training logs and, for local evaluation, the policy
#              checkpoints in EVAL_EPOCHS from the Volume
#   eval       evaluate the checkpoints in EVAL_EPOCHS of every trained run
#   shieldoff  diagnostic: the same Q-Barrier checkpoints with the shield switched off at test time
#              (separates test-time action filtering from what training with the shield changed)
#   aggregate  results/summary.json (per-task and pooled means, scripts/aggregate.py),
#              results/summary_paired.json (Q-Barrier minus SCARED per task, scripts/paired_diff.py),
#              results/summary_goal_maps.txt (goals each agent reaches, scripts/goal_map.py)
#
# Scale used for the reported results (see README "Deviations"): SEEDS=42, EPOCHS=130 (from M2),
# EVAL_EPOCHS="100 $EPOCHS", EVAL_STEPS=150000 (per test goal; 1,500 = one context).
#
# Evaluation (sanity, eval, shieldoff) runs locally by default. EVAL_ON=modal runs every
# evaluation in its own Modal container instead (modal_app.py::evaluate_entry, one T4 each, all
# checkpoints of a stage in parallel, read from the Volume); metrics.npz and logs come back to
# $OUT/eval. With TRAIN_ON=modal and EVAL_ON=modal nothing needs a local GPU, and the local
# environment is only used by the aggregate stage (numpy; falls back to python3 without a venv):
#   TRAIN_ON=modal EVAL_ON=modal SEEDS=42 EPOCHS=130 EVAL_EPOCHS="100 130" ./run.sh
# The judge path, without this script: modal run modal_app.py::quick (README, "Re-running").
#
# On the shared-memory local machine set GPU_CAP_GB (e.g. 10): every local GPU job then runs
# through scripts/local_launch.sh in its own systemd unit with a CUDA cap, a host-RAM cap
# (HOST_CAP_GB, default 16) and a memory watchdog, and this script waits for it.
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
EVAL_EPOCHS="${EVAL_EPOCHS:-$EPOCHS}"
EVAL_STEPS="${EVAL_STEPS:-150000}"
STAGES="${STAGES:-setup sanity train fetch eval shieldoff aggregate}"
TRAIN_ON="${TRAIN_ON:-modal}"
EVAL_ON="${EVAL_ON:-local}"
VOLUME=qbarrier-2605-25267-runs
GPU_CAP_GB="${GPU_CAP_GB:-}"
HOST_CAP_GB="${HOST_CAP_GB:-16}"

mkdir -p "$OUT" "$LOGS" "$PAPER/results"
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
log_run() {  # log_run <logname> <script.py> [args...]: run in the author repo, keep a scrubbed log
  local name="$1"; shift
  local raw="$OUT/raw_logs/$name.log" rc
  mkdir -p "$OUT/raw_logs"
  if [ -n "$GPU_CAP_GB" ]; then
    GPU_GB="$GPU_CAP_GB" HOST_GB="$HOST_CAP_GB" "$PAPER/scripts/local_launch.sh" "$name" "$raw" "$@"
    while systemctl --user is-active --quiet "qbarrier-$name"; do sleep 30; done
    rc=$(grep -ao "### exit [0-9]*" "$raw" | awk '{print $3}' | tail -1)
    rc="${rc:-1}"
  else
    echo "### start $(date -u +%FT%TZ) $*" > "$raw"
    set +e
    (cd "$EXT" && PYTHONPATH="$EXT" PYTHONUNBUFFERED=1 "$PY" "$@") >> "$raw" 2>&1
    rc=$?
    set -e
    echo "### exit $rc $(date -u +%FT%TZ)" >> "$raw"
  fi
  "$PAPER/scripts/scrub_log.sh" "$raw" "$LOGS/$name.log"
  return "$rc"
}
modal_eval() {  # modal_eval "<name>=<spec>"...: evaluate on Modal in parallel, keep scrubbed logs
  local specs=() item
  for item in "$@"; do specs+=("${item#*=}"); done
  mkdir -p "$OUT/raw_logs" "$OUT/eval"
  (cd "$PAPER" && modal run modal_app.py::evaluate_entry --specs "$(IFS=,; echo "${specs[*]}")" \
    --steps "$EVAL_STEPS" --out-dir "$OUT/eval") 2>&1 | tee -a "$OUT/raw_logs/modal_eval_driver.log"
  for item in "$@"; do
    local name="${item%%=*}"
    "$PAPER/scripts/scrub_log.sh" "$OUT/eval/$name.log" "$LOGS/${name}_modal.log"
    cp "$OUT/eval/$name.mem.csv" "$LOGS/${name}_modal.mem.csv"
  done
}

if has_stage setup; then
  if [ ! -d "$EXT/.git" ]; then
    git clone https://github.com/kmj1122/q-barrier "$EXT"
  fi
  git -C "$EXT" fetch --quiet origin "$COMMIT" || true
  git -C "$EXT" checkout --quiet "$COMMIT"
  if [ "$TRAIN_ON" = local ] || [ "$EVAL_ON" = local ]; then
    [ -x "$PY" ] || "$PAPER/env/setup.sh" "$VENV"
  fi
fi

EVAL_COMMON=(num_test_goals=100 "val_timesteps_per_epoch=$EVAL_STEPS" seed=42 metrics_file_name=metrics.npz)

if has_stage sanity; then
  # Released shielded checkpoint, shield on, and the same weights with the shield switched off
  # at test time (use_shield=false would build a plain Agent that cannot load these weights;
  # shield_warmup_epochs=1 makes ShieldedAMAGOAgent fall back to the base policy, since the
  # epoch counter stays 0 during evaluation).
  if [ "$EVAL_ON" = modal ]; then
    modal_eval sanity_pretrained_shield-on=released:on sanity_pretrained_shield-off=released:off
  else
    for variant in on off; do
      extra=(); [ "$variant" = off ] && extra=(shield_config.shield_warmup_epochs=1)
      name="sanity_pretrained_shield-$variant"
      log_run "$name" "$PAPER/scripts/eval_darkroom.py" \
        --config-path pretrained --config-name darkroom \
        use_shield=true "${extra[@]}" load_checkpoint_path=./pretrained/darkroom.pt \
        "ckpt_base_dir=$OUT/eval" "run_name=$name" "${EVAL_COMMON[@]}"
    done
  fi
fi

if has_stage train; then
  for seed in $SEEDS; do
    if [ "$TRAIN_ON" = modal ]; then
      # Rerunning the same command resumes from the last training-state checkpoint.
      (cd "$PAPER" && modal run modal_app.py::train_entry --epochs "$EPOCHS" --seed "$seed") \
        2>&1 | tee "$OUT/raw_logs/modal_train_seed$seed.log"
    else
      for method in scared shield; do
        shield=$([ "$method" = shield ] && echo true || echo false)
        name="train_${method}_seed$seed"
        log_run "$name" "$PAPER/scripts/train_darkroom.py" "use_shield=$shield" "seed=$seed" \
          "epochs=$EPOCHS" "ckpt_base_dir=$OUT/train" "run_name=$name"
      done
    fi
  done
fi

if has_stage fetch && [ "$TRAIN_ON" = modal ]; then
  for seed in $SEEDS; do
    for method in scared shield; do
      run="train_${method}_seed$seed"
      dst="$OUT/train/$run/ckpts/policy_weights"
      mkdir -p "$dst"
      if [ "$EVAL_ON" = local ]; then
        for ep in $EVAL_EPOCHS; do
          modal volume get --force "$VOLUME" "$run/ckpts/policy_weights/policy_epoch_$ep.pt" "$dst/"
        done
      fi
      modal volume get --force "$VOLUME" "$run/train.log" "$OUT/raw_logs/${run}_modal.log"
      modal volume get --force "$VOLUME" "$run/mem.csv" "$LOGS/${run}_modal.mem.csv"
      "$PAPER/scripts/scrub_log.sh" "$OUT/raw_logs/${run}_modal.log" "$LOGS/${run}_modal.log"
    done
  done
fi

if has_stage eval; then
  # Same preset as the released-checkpoint check (pretrained/darkroom.yaml). It agrees with the
  # default test_crl2_darkroom_config.yaml in every setting that affects DarkRoom evaluation.
  jobs=()
  for seed in $SEEDS; do
    for method in scared shield; do
      shield=$([ "$method" = shield ] && echo true || echo false)
      for ep in $EVAL_EPOCHS; do
        rel="train_${method}_seed$seed/ckpts/policy_weights/policy_epoch_$ep.pt"
        name="eval_${method}_seed${seed}_epoch$ep"
        if [ "$EVAL_ON" = modal ]; then
          jobs+=("$name=$rel:$([ "$method" = shield ] && echo on || echo none)")
          continue
        fi
        log_run "$name" "$PAPER/scripts/eval_darkroom.py" \
          --config-path pretrained --config-name darkroom \
          "use_shield=$shield" "load_checkpoint_path=$OUT/train/$rel" \
          "ckpt_base_dir=$OUT/eval" "run_name=$name" "${EVAL_COMMON[@]}"
      done
    done
  done
  if [ ${#jobs[@]} -gt 0 ]; then modal_eval "${jobs[@]}"; fi
fi

if has_stage shieldoff; then
  # Same switch as for the released checkpoint in the sanity stage: shield_warmup_epochs=1 makes
  # ShieldedAMAGOAgent act with its base policy, because the epoch counter is 0 during evaluation.
  jobs=()
  for seed in $SEEDS; do
    for ep in $EVAL_EPOCHS; do
      rel="train_shield_seed$seed/ckpts/policy_weights/policy_epoch_$ep.pt"
      name="eval_shield_seed${seed}_epoch${ep}_testshieldoff"
      if [ "$EVAL_ON" = modal ]; then
        jobs+=("$name=$rel:off")
        continue
      fi
      log_run "$name" "$PAPER/scripts/eval_darkroom.py" \
        --config-path pretrained --config-name darkroom \
        use_shield=true shield_config.shield_warmup_epochs=1 "load_checkpoint_path=$OUT/train/$rel" \
        "ckpt_base_dir=$OUT/eval" "run_name=$name" "${EVAL_COMMON[@]}"
    done
  done
  if [ ${#jobs[@]} -gt 0 ]; then modal_eval "${jobs[@]}"; fi
fi

if has_stage aggregate; then
  AGG_PY="$PY"; [ -x "$AGG_PY" ] || AGG_PY=python3   # the aggregation scripts need only numpy
  args=()
  for f in "$OUT"/eval/*/metrics.npz; do
    [ -f "$f" ] && args+=("$(basename "$(dirname "$f")")=$f")
  done
  "$AGG_PY" "$PAPER/scripts/aggregate.py" "${args[@]}" --scale 10 --out "$PAPER/results/summary.json"
  sed -i "s#$OUT#<out>#g" "$PAPER/results/summary.json"
  # Paired differences (SCARED + Q-Barrier minus SCARED) on the same 100 test tasks, and goal maps.
  pairs=(); maps=()
  for seed in $SEEDS; do
    for ep in $EVAL_EPOCHS; do
      a="$OUT/eval/eval_scared_seed${seed}_epoch$ep/metrics.npz"
      b="$OUT/eval/eval_shield_seed${seed}_epoch$ep/metrics.npz"
      if [ -f "$a" ] && [ -f "$b" ]; then
        pairs+=("seed${seed}_epoch$ep=$a:$b")
        maps+=("SCARED s$seed e$ep=$a" "Q-B s$seed e$ep=$b")
      fi
      # Test-time shield effect on the same Q-Barrier weights (shield on minus shield off).
      c="$OUT/eval/eval_shield_seed${seed}_epoch${ep}_testshieldoff/metrics.npz"
      if [ -f "$b" ] && [ -f "$c" ]; then
        pairs+=("seed${seed}_epoch${ep}_shield_on_minus_off=$c:$b")
        maps+=("Q-B s$seed e$ep shield off=$c")
      fi
    done
  done
  if [ ${#pairs[@]} -gt 0 ]; then
    "$AGG_PY" "$PAPER/scripts/paired_diff.py" "${pairs[@]}" --scale 10 --out "$PAPER/results/summary_paired.json"
    "$AGG_PY" "$PAPER/scripts/goal_map.py" "${maps[@]}" > "$PAPER/results/summary_goal_maps.txt"
  fi
fi
