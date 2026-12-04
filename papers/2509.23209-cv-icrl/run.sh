#!/usr/bin/env bash
# End-to-end reproduction of Table 11 of arXiv 2509.23209 (CV-ICRL): value-token interventions
# (normal / zero / frozen write-back) on MiniGrid SimpleCrossingS9N3 and BlockedUnlockPickup.
#
# Stages (STAGES, space separated; default: setup data train eval aggregate):
#   setup      clone the author code at the pinned commit into external/, build the pinned venv
#   data       download the two released training files at the pinned dataset commit, check their
#              SHA-256 against the authors' manifest, cut the validation stand-in (last 1,000 rows)
#   parity     optional: 30 training batches with the author loader and with scripts/train_uint8.py,
#              compared bit for bit (needs ~60 GB RAM for the author loader)
#   fetch      optional, instead of data + train: download our epoch-15 checkpoints (training seed 0)
#              from the model repo chans/cvicrl-minigrid-seed0 at a pinned revision into the place the
#              eval stage reads ($OUT/train/seed0/<task>/epoch_15.pt) and check their SHA-256; copy the
#              training token range that the data stage measured (logs/download/val_split_<task>.log,
#              the JSON make_val_split.py wrote) to $DATA for aggregate. No 22 GB download, no training.
#   train      train_cv_minigrid.py --method cv with the author settings for each task and seed
#   eval       the three arms of scripts/run_minigrid_feedback.sh (same flags, one arm per process)
#              on epoch EVAL_EPOCH, normal repeated with --torch-seed 1 and 2, and the exploratory
#              frozen_final arm (scripts/eval_frozen_at.py)
#   aggregate  results/seed<S>/summary.{json,md} with the decision rule (scripts/aggregate.py) and
#              figures token_traces.{svg,png}, aer_by_arm.{svg,png} (scripts/plot_results.py)
#
# Settings used for the reported results: SEEDS=0 EPOCHS=15 EVAL_EPOCH=15 NUM_STEPS=8000 (defaults).
# LOADER=uint8 (default) keeps observations as uint8 in RAM (~12 GB per task instead of ~58 GB);
# it gives bit-identical batches (results/loader_parity.json). LOADER=author uses the author loader.
# LOCAL_GUARD=1 runs every GPU job through scripts/local_launch.sh (systemd unit, CUDA cap, RAM cap,
# memory watchdog) for the shared-memory local machine; judges on an x86 CUDA box leave it at 0.
# Smoke test (after the data stage): STAGES="train eval aggregate" MAX_BATCHES=20 EPOCHS=1 EVAL_EPOCH=1 \
#   NUM_STEPS=200 DATA=local/datasets OUT=/tmp/cvicrl-smoke RESULTS=/tmp/cvicrl-smoke/results \
#   LOGS=logs/smoke ./run.sh
# Evaluation of our published checkpoints only (about 1.4 h on one T4, no training data; README, Re-running):
#   STAGES="setup fetch eval aggregate" OUT=/tmp/cvicrl-x86 RESULTS=/tmp/cvicrl-x86/results \
#   LOGS=/tmp/cvicrl-x86/logs ./run.sh
set -euo pipefail

PAPER="$(cd "$(dirname "$0")" && pwd)"
COMMIT=8b3b44e85ef652678691dba3c4c0a5912b8f1207
DATA_REVISION=fefa021a1692670c991f3d63b80412ef2057babc
MODEL_REPO=chans/cvicrl-minigrid-seed0          # our epoch-15 checkpoints (stage fetch)
MODEL_REVISION=508db865efac8fdf8c88ee15962c61e22784f738
declare -A CKPT_SHA256=(                         # README, Results; same files as in the Hub dataset
  [MiniGrid-SimpleCrossingS9N3-v0]=130bb86455ad5f4bbd03f9595e715e4c560593b890a485db934359459f8195c7
  [MiniGrid-BlockedUnlockPickup-v0]=39926706d35dfa22d7a646ec600a24e7c0e63d70c135d3e8a5c344524de27271
)
EXT="$PAPER/external/CV-ICRL"
VENV="${VENV:-$PAPER/.venv}"
PY="$VENV/bin/python"
OUT="${OUT:-$PAPER/local}"                 # data, checkpoints, eval traces (gitignored)
DATA="${DATA:-$OUT/datasets}"
RESULTS="${RESULTS:-$PAPER/results}"
LOGS="${LOGS:-$PAPER/logs}"              # scrubbed copies of $OUT/raw_logs
TASKS="${TASKS:-MiniGrid-SimpleCrossingS9N3-v0 MiniGrid-BlockedUnlockPickup-v0}"
SEEDS="${SEEDS:-0}"
EPOCHS="${EPOCHS:-15}"
EVAL_EPOCH="${EVAL_EPOCH:-15}"
NUM_STEPS="${NUM_STEPS:-8000}"
MAX_BATCHES="${MAX_BATCHES:-}"
LOADER="${LOADER:-uint8}"
LOCAL_GUARD="${LOCAL_GUARD:-0}"
STAGES="${STAGES:-setup data train eval aggregate}"
MODEL_ARGS=(--H 400 --embd 256 --layer 4 --head 4)
export WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1

log() { echo "[run.sh $(date -u +%FT%TZ)] $*"; }
# copy text files into the repo with machine paths removed (results JSON hold absolute paths)
publish() { local dest="${@: -1}"; mkdir -p "$dest"; for f in "${@:1:$#-1}"; do
  "$PAPER/scripts/scrub_log.sh" "$f" "$dest/$(basename "$f")"; done; }
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

# run_py NAME LOG SCRIPT ARGS...: run SCRIPT (path relative to the author repo root) with the venv,
# from the author repo root, output to LOG. With LOCAL_GUARD=1 it goes through local_launch.sh
# and this waits for the unit to finish.
run_py() {
  local name="$1" logf="$2"; shift 2
  mkdir -p "$(dirname "$logf")"
  if [ "$LOCAL_GUARD" = 1 ]; then
    rm -f "$logf"
    "$PAPER/scripts/local_launch.sh" "$name" "$logf" "$@"
    until grep -q "^### exit" "$logf" 2>/dev/null; do
      if ! systemctl --user is-active --quiet "cvicrl-$name" && ! grep -q "^### exit" "$logf" 2>/dev/null; then
        sleep 2; grep -q "^### exit" "$logf" 2>/dev/null || { log "unit cvicrl-$name stopped without exit line"; return 1; }
      fi
      sleep 10
    done
    grep -q "^### exit 0 " "$logf" || { log "$name failed, see $logf"; return 1; }
  else
    (cd "$EXT" && PYTHONPATH="$EXT" PYTHONUNBUFFERED=1 "$PY" "$@") > "$logf" 2>&1 \
      || { log "$name failed, see $logf"; return 1; }
  fi
}

if has_stage setup; then
  if [ ! -d "$EXT/.git" ]; then
    git clone -q https://github.com/Bluixe/CV-ICRL.git "$EXT"
  fi
  git -C "$EXT" checkout -q "$COMMIT"
  [ "$(git -C "$EXT" rev-parse HEAD)" = "$COMMIT" ]
  [ -x "$PY" ] || "$PAPER/env/setup.sh" "$VENV"
  log "setup done: author code at $COMMIT, venv $VENV"
fi

if has_stage data; then
  tools="$OUT/data-tools"
  mkdir -p "$tools" "$DATA"
  "$PY" -I -c "
import sys
from huggingface_hub import hf_hub_download
for f in ('download_data.py', 'manifest.json'):
    hf_hub_download('bluixe/CV-ICRL', f, repo_type='dataset', revision=sys.argv[1], local_dir=sys.argv[2])
" "$DATA_REVISION" "$tools"
  task_args=(); for t in $TASKS; do task_args+=(--task "$t"); done
  "$PY" -I "$tools/download_data.py" --revision "$DATA_REVISION" --family minigrid "${task_args[@]}" \
    --manifest "$tools/manifest.json" --output-dir "$DATA"
  for t in $TASKS; do
    f="$DATA/MiniGrid/$t/train_traj-relabel.pkl"
    want=$("$PY" -I -c "
import json, sys
m = json.load(open(sys.argv[1]))
print(next(x['sha256'] for x in m['files'] if x['task'] == sys.argv[2]))" "$tools/manifest.json" "$t")
    got=$(sha256sum "$f" | cut -d' ' -f1)
    [ "$want" = "$got" ] || { log "SHA-256 mismatch for $t: $got != $want"; exit 1; }
    log "$t: SHA-256 $got matches the authors' manifest"
    [ -f "$DATA/MiniGrid/$t/val_last1000.pkl" ] || \
      "$PY" -I "$PAPER/scripts/make_val_split.py" "$f" "$DATA/MiniGrid/$t/val_last1000.pkl" --rows 1000 >/dev/null
  done
fi

if has_stage fetch; then
  if [ "$SEEDS" != 0 ] || [ "$EVAL_EPOCH" != 15 ]; then
    log "fetch: $MODEL_REPO holds training seed 0, epoch 15 only (SEEDS=$SEEDS EVAL_EPOCH=$EVAL_EPOCH)"; exit 1
  fi
  flog="$OUT/raw_logs/fetch/fetch.log"; mkdir -p "$(dirname "$flog")"
  "$PY" -I -c "
import sys
from huggingface_hub import hf_hub_download
repo, rev, dest = sys.argv[1:4]
for t in sys.argv[4:]:
    print(hf_hub_download(repo, t + '/epoch_15.pt', revision=rev, local_dir=dest))
" "$MODEL_REPO" "$MODEL_REVISION" "$OUT/model-repo" $TASKS >> "$flog" 2>&1
  for t in $TASKS; do
    src="$OUT/model-repo/$t/epoch_15.pt"; dst="$OUT/train/seed0/$t/epoch_15.pt"; want="${CKPT_SHA256[$t]}"
    got=$(sha256sum "$src" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { log "SHA-256 mismatch for the $t checkpoint: $got != $want" | tee -a "$flog"; exit 1; }
    if [ -f "$dst" ]; then  # e.g. our own training run: it must be the same file
      [ "$(sha256sum "$dst" | cut -d' ' -f1)" = "$want" ] || { log "$dst exists with another SHA-256"; exit 1; }
    else
      mkdir -p "$(dirname "$dst")"; cp "$src" "$dst"
    fi
    log "$t: checkpoint from $MODEL_REPO@${MODEL_REVISION:0:7}, SHA-256 $got matches" | tee -a "$flog"
    tr="$DATA/MiniGrid/$t/val_last1000.pkl.json"
    if [ ! -f "$tr" ]; then
      mkdir -p "$(dirname "$tr")"; cp "$PAPER/logs/download/val_split_$t.log" "$tr"
      log "$t: training token range from logs/download/val_split_$t.log" | tee -a "$flog"
    fi
  done
fi

train_script() {
  if [ "$LOADER" = author ]; then echo train_cv_minigrid.py; else echo "$PAPER/scripts/train_uint8.py"; fi
}

if has_stage parity; then
  t=MiniGrid-SimpleCrossingS9N3-v0; d="$DATA/MiniGrid/$t"
  for loader in author uint8; do
    rm -rf "$OUT/parity/$loader" "$OUT/parity/${loader}_record.json"; mkdir -p "$OUT/parity"
    HOST_GB=$([ $loader = author ] && echo 70 || echo 24) GPU_GB=16 run_py "parity-$loader" "$OUT/raw_logs/parity/$loader.log" \
      "$PAPER/scripts/record_train.py" --loader "$loader" --record "$OUT/parity/${loader}_record.json" -- \
      --env "$t" --method cv --train-data "$d/train_traj-relabel.pkl" --val-data "$d/val_last1000.pkl" \
      --output-dir "$OUT/parity/$loader" "${MODEL_ARGS[@]}" --num-epochs 1 --batch-size 32 --lr 0.001 \
      --seed 0 --max-batches 30
  done
  "$PY" "$PAPER/scripts/compare_parity.py" "$OUT/parity/author" "$OUT/parity/author_record.json" \
    "$OUT/parity/uint8" "$OUT/parity/uint8_record.json" --out "$RESULTS/loader_parity.json"
fi

if has_stage train; then
  for seed in $SEEDS; do
    for t in $TASKS; do
      d="$DATA/MiniGrid/$t"; o="$OUT/train/seed$seed/$t"
      if [ -f "$o/epoch_$EPOCHS.pt" ]; then log "train $t seed $seed: done already"; continue; fi
      rm -rf "$o"; mkdir -p "$(dirname "$o")"
      extra=(); [ -n "$MAX_BATCHES" ] && extra=(--max-batches "$MAX_BATCHES")
      log "train $t seed $seed ($LOADER loader)"
      HOST_GB=$([ "$LOADER" = author ] && echo 70 || echo 24) GPU_GB=16 \
        run_py "train-s$seed-${t//MiniGrid-/}" "$OUT/raw_logs/train/seed${seed}_$t.log" "$(train_script)" \
        --env "$t" --method cv --train-data "$d/train_traj-relabel.pkl" --val-data "$d/val_last1000.pkl" \
        --output-dir "$o" "${MODEL_ARGS[@]}" --num-epochs "$EPOCHS" --batch-size 32 --lr 0.001 \
        --seed "$seed" "${extra[@]}"
      publish "$o/metrics.json" "$o/run_manifest.json" "$RESULTS/train/seed$seed/$t"
    done
  done
fi

# eval_arm SEED TASK ARM CONDITION TORCH_SEED [wrapper args...]
eval_arm() {
  local seed="$1" t="$2" arm="$3" cond="$4" ts="$5"; shift 5
  local ck="$OUT/train/seed$seed/$t/epoch_$EVAL_EPOCH.pt" e="$OUT/eval/seed$seed/$t"
  if [ -f "$e/$arm.json" ]; then log "eval $t seed $seed $arm: done already"; return; fi
  rm -f "$e/$arm.npz"; mkdir -p "$e"
  # flags as in scripts/run_minigrid_feedback.sh at the pinned commit, plus --torch-seed
  local args=(--checkpoint "$ck" --eval-env "$t" --condition "$cond" --output-json "$e/$arm.json"
              --trace-npz "$e/$arm.npz" --num-envs 20 --num-steps "$NUM_STEPS" --seed-start 0
              "${MODEL_ARGS[@]}" --torch-seed "$ts")
  log "eval $t seed $seed $arm (condition $cond, torch seed $ts)"
  if [ "$#" -gt 0 ]; then
    GPU_GB=8 HOST_GB=16 run_py "eval-s$seed-${t//MiniGrid-/}-$arm" "$OUT/raw_logs/eval/seed${seed}_${t}_$arm.log" \
      "$@" -- "${args[@]}"
  else
    GPU_GB=8 HOST_GB=16 run_py "eval-s$seed-${t//MiniGrid-/}-$arm" "$OUT/raw_logs/eval/seed${seed}_${t}_$arm.log" \
      eval_cv_minigrid.py "${args[@]}"
  fi
}

if has_stage eval; then
  for seed in $SEEDS; do
    for t in $TASKS; do
      for arm in normal zero frozen; do eval_arm "$seed" "$t" "$arm" "$arm" 0; done
      eval_arm "$seed" "$t" normal_ts1 normal 1
      eval_arm "$seed" "$t" normal_ts2 normal 2
      eval_arm "$seed" "$t" frozen_final frozen 0 \
        "$PAPER/scripts/eval_frozen_at.py" --normal-npz "$OUT/eval/seed$seed/$t/normal.npz"
      publish "$OUT/eval/seed$seed/$t/"*.json "$RESULTS/eval/seed$seed/$t"
    done
  done
fi

if has_stage aggregate; then
  for seed in $SEEDS; do
    "$PY" "$PAPER/scripts/aggregate.py" "$OUT/eval/seed$seed" "$RESULTS/seed$seed" --data-root "$DATA"
    "$PY" "$PAPER/scripts/plot_results.py" "$OUT/eval/seed$seed" "$RESULTS/seed$seed/summary.json" "$RESULTS/seed$seed"
  done
fi
# scrubbed copies of every raw log (failed runs included) and memory trace into logs/
if [ -d "$OUT/raw_logs" ]; then
  (cd "$OUT/raw_logs" && find . -type f) | while read -r f; do
    mkdir -p "$LOGS/$(dirname "$f")"
    "$PAPER/scripts/scrub_log.sh" "$OUT/raw_logs/$f" "$LOGS/$f"
  done
fi
log "done: $STAGES"
