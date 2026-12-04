#!/usr/bin/env bash
# Reproduction of Figure 4 (a-c) of arXiv 2603.20103 (spectral alignment in FB representations):
# continuous Four-Rooms (OGBench pointmaze-rooms, state observations, RBF encoder), FB with action
# repeat k, 5 seeds per setting, 1M steps per run, trained with the authors' launcher
# scripts/run_experiments.sh and evaluated with their `main.py mode=evaluate` (50 episodes).
#
# Usage (from any directory):
#   ./run.sh setup                       clone the author code at the pinned commit, install the env
#   ./run.sh runs GROUP...               print the run list of group A, B, C or all
#   ./run.sh train RUN...                start each RUN in the background (one unit each) and return
#   ./run.sh queue [-j N] [--gpus L] RUN...
#                                        start RUNs at most N at a time and wait for all of them
#   ./run.sh status                      list finished, running and failed runs
#   ./run.sh evaluate [-j N] [--gpus L]  evaluate every finished run: model_top_1.zip and last_<step>.zip
#   ./run.sh analyze                     tables, falsification rule and figure (results/); also copies each
#                                        run's evaluation files (npz, config) to results/eval_files/
#   ./run.sh reanalyze [OUT]             the same tables and figures from results/eval_files/ alone (no GPU, no
#                                        checkpoints, about 1 s; default OUT is results/)
#   ./run.sh all [-j N] [--gpus L]       setup, groups A, B, C, evaluate, analyze
#   ./run.sh mps-start | mps-stop        start / stop a private NVIDIA MPS server for MPS=1 runs
#
# RUN is K:GAMMA:ZDIM:SEED[@GPU], e.g. 10:0.95:100:3@2 = k 10, gamma 0.95, d 100, seed 3 on GPU 2.
# Without @GPU, `queue` assigns the GPUs of --gpus (default 0) round-robin.
#
# Examples
#   ./run.sh queue -j 8 $(./run.sh runs A)                      # local GPU, 8 runs side by side
#   ./run.sh queue -j 35 --gpus 0,1,2,3,4,5,6,7 $(./run.sh runs all)   # 8-GPU node
#
# Environment variables
#   LAUNCH        systemd (default when `systemd-run --user` works) or bg (setsid background jobs)
#   GPU_CAP_GB    CUDA memory cap per process through tools/gpu_cap.py (default 6)
#   TRAIN_STEPS   training steps per run (default 1000000, as in the paper)
#   MODELS_DIR    checkpoint folder inside the author repo (default models, as the authors use)
#   LOG_DIR       training logs (default logs/train in this folder)
#   EVAL_LOG_DIR  evaluation logs (default logs/eval)
#   UNIT_PREFIX   systemd unit / job name prefix (default fb2603)
#   TORCH_CUDA    setup: cu126 installs torch 2.14.1+cu126 (automatic when the NVIDIA driver is < 580)
#   OMP_NUM_THREADS / MKL_NUM_THREADS   per run (default 2; a run is GPU-launch-bound and uses ~1 core)
#   MIN_AVAIL_GB  queue: do not start a run below this much available RAM (default 30)
#   STOP_AVAIL_GB queue: below this, stop the newest run (default 20; CLAUDE.md rule)
#   START_GAP     queue: seconds between two starts (default 3)
#   MPS           1 = runs are clients of the private MPS server of `./run.sh mps-start` (default 0).
#                 Without MPS, runs sharing a GPU are time-sliced between CUDA contexts, and these
#                 launch-bound runs lose most of their speed; MPS lets their kernels share the GPU.
#   MPS_DIR       pipe and log folder of that server (default $XDG_RUNTIME_DIR/fb2603-mps-<uid>); only
#                 processes that set CUDA_MPS_PIPE_DIRECTORY to it connect, other GPU jobs are unaffected
set -euo pipefail

PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$PAPER/../.." && pwd)"
AUTHOR="$PAPER/external/spectral_alignment"
AUTHOR_URL="https://github.com/erfi/spectral_alignment.git"
AUTHOR_COMMIT="79454f73f02bb0f16bb21a563cc0e93ec8170462"
VENV_PY="$AUTHOR/.venv/bin/python"
CAP_TOOL="$REPO_ROOT/tools/gpu_cap.py"

GPU_CAP_GB="${GPU_CAP_GB:-6}"
TRAIN_STEPS="${TRAIN_STEPS:-1000000}"
MODELS_DIR="${MODELS_DIR:-models}"
LOG_DIR="${LOG_DIR:-$PAPER/logs/train}"
EVAL_LOG_DIR="${EVAL_LOG_DIR:-$PAPER/logs/eval}"
UNIT_PREFIX="${UNIT_PREFIX:-fb2603}"
MIN_AVAIL_GB="${MIN_AVAIL_GB:-30}"
STOP_AVAIL_GB="${STOP_AVAIL_GB:-20}"
if [ -z "${LAUNCH:-}" ]; then
    if systemd-run --user --quiet --collect --wait true >/dev/null 2>&1; then LAUNCH=systemd; else LAUNCH=bg; fi
fi
JOBS_DIR="$PAPER/logs/.jobs"   # bg mode: one pid file per running job
MPS="${MPS:-0}"
MPS_DIR="${MPS_DIR:-${XDG_RUNTIME_DIR:-/tmp}/fb2603-mps-$(id -u)}"  # short: MPS sockets live here (path limit ~108 chars)
mps_running() {  # retried: with many clients starting at once a single query can fail although the server is up
    local i
    for i in 1 2 3 4 5; do
        echo get_server_list | CUDA_MPS_PIPE_DIRECTORY="$MPS_DIR/pipe" timeout 10 nvidia-cuda-mps-control >/dev/null 2>&1 && return 0
        sleep $((i * 2))
    done
    return 1
}
mps_env() {  # export the client settings when MPS=1, and refuse to run without a server
    [ "$MPS" = 1 ] || return 0
    mps_running || { echo "MPS=1 but no MPS server in $MPS_DIR (./run.sh mps-start)" >&2; exit 3; }
    export CUDA_MPS_PIPE_DIRECTORY="$MPS_DIR/pipe" CUDA_MPS_LOG_DIRECTORY="$MPS_DIR/log"
}

log() { printf '%(%Y-%m-%dT%H:%M:%S)T [run.sh] %s\n' -1 "$*" >&2; }
# Timestamp every line; drop ANSI colours, and keep machine paths and the hostname out of the (public) logs.
stamp() {
    sed -u -E -e 's/\x1b\[[0-9;]*m//g' -e "s#${REPO_ROOT}#<repo>#g" -e "s#${HOME}#~#g" -e "s#$(hostname)#<host>#g" \
        | while IFS= read -r line; do printf '%(%Y-%m-%dT%H:%M:%S)T %s\n' -1 "$line"; done
}
# coloredlogs (used by the author code) prints hostname and pid by default
export COLOREDLOGS_LOG_FORMAT='%(asctime)s %(name)s %(levelname)s %(message)s'
avail_gb() { awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo; }

# ---------------------------------------------------------------- setup
cmd_setup() {
    if [ ! -d "$AUTHOR/.git" ]; then
        mkdir -p "$PAPER/external"
        git clone --quiet "$AUTHOR_URL" "$AUTHOR"
    fi
    git -C "$AUTHOR" fetch --quiet origin "$AUTHOR_COMMIT" 2>/dev/null || true
    git -C "$AUTHOR" checkout --quiet "$AUTHOR_COMMIT"
    git -C "$AUTHOR" submodule update --init --recursive --quiet
    log "author code at $(git -C "$AUTHOR" rev-parse HEAD), ogbench at $(git -C "$AUTHOR/third_party/ogbench" rev-parse HEAD)"
    # The lock resolves torch 2.14.1 for Python 3.10 (2.15.0 for 3.11); --frozen installs it as locked.
    (cd "$AUTHOR" && uv sync --frozen --python 3.10)
    # The locked torch is the CUDA 13.0 build, which needs an NVIDIA driver >= 580. On older drivers
    # (CUDA 12.x) install the same torch version built for CUDA 12.6 (TORCH_CUDA=cu126 forces it).
    local driver; driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | cut -d. -f1)"
    if [ "${TORCH_CUDA:-}" = cu126 ] || { [ -n "$driver" ] && [ "$driver" -lt 580 ]; }; then
        log "driver ${driver:-?} < 580 or TORCH_CUDA=cu126: installing torch 2.14.1+cu126 over the locked cu130 build"
        uv pip install --python "$VENV_PY" --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1+cu126"
    fi
    "$VENV_PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; print("torch", torch.__version__, "on", torch.cuda.get_device_name(0))'
    # record what this machine runs (no hostnames or home paths)
    local gpu tag
    gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)"
    tag="$(uname -m)_$(echo "${gpu:-nogpu}" | tr -c 'A-Za-z0-9\n' '-' | tr -s '-' | sed 's/-$//')"
    mkdir -p "$PAPER/logs/env"
    {
        echo "arch: $(uname -m); cpus: $(nproc); RAM: $(awk '/MemTotal/ {printf "%.0f GiB", $2/1048576}' /proc/meminfo)"
        echo "GPUs:"; nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/  /'
        echo "author commit: $(git -C "$AUTHOR" rev-parse HEAD); ogbench: $(git -C "$AUTHOR/third_party/ogbench" rev-parse HEAD)"
        "$VENV_PY" -c 'import sys, torch; print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)'
        echo "--- uv pip freeze"
        uv pip freeze --python "$VENV_PY" | sed -E 's#file://[^ ]*/external/spectral_alignment#file://<repo>/external/spectral_alignment#'
    } > "$PAPER/logs/env/$tag.txt"
    log "environment recorded in logs/env/$tag.txt"
}

# ---------------------------------------------------------------- MPS
cmd_mps-start() {
    mkdir -p "$MPS_DIR/pipe" "$MPS_DIR/log"
    if mps_running; then log "MPS server already running ($MPS_DIR)"; return; fi
    if [ "$LAUNCH" = systemd ]; then
        systemd-run --user --quiet --collect --unit="$UNIT_PREFIX-mps" \
            --setenv=CUDA_MPS_PIPE_DIRECTORY="$MPS_DIR/pipe" --setenv=CUDA_MPS_LOG_DIRECTORY="$MPS_DIR/log" \
            nvidia-cuda-mps-control -f
    else
        CUDA_MPS_PIPE_DIRECTORY="$MPS_DIR/pipe" CUDA_MPS_LOG_DIRECTORY="$MPS_DIR/log" nvidia-cuda-mps-control -d
    fi
    local i; for i in $(seq 20); do mps_running && break; sleep 0.5; done
    mps_running && log "MPS server started ($MPS_DIR)" || { log "MPS server did not start"; exit 3; }
}
cmd_mps-stop() {
    echo quit | CUDA_MPS_PIPE_DIRECTORY="$MPS_DIR/pipe" nvidia-cuda-mps-control 2>/dev/null || true
    [ "$LAUNCH" = systemd ] && systemctl --user stop "$UNIT_PREFIX-mps.service" 2>/dev/null || true
    log "MPS server stopped"
}

# ---------------------------------------------------------------- run lists
cmd_runs() {
    local g s
    for g in "$@"; do
        case "$g" in
            A) for s in 0 1 2 3 4; do echo "1:0.95:100:$s"; echo "10:0.95:100:$s"; done ;;
            B) for s in 0 1 2 3 4; do echo "1:0.95:25:$s"; echo "1:0.95:400:$s"; done ;;
            C) for s in 0 1 2 3 4; do echo "1:0.9:100:$s"; echo "1:0.99:100:$s"; echo "1:0.999:100:$s"; done ;;
            all) cmd_runs A B C ;;
            *) echo "unknown group $g (A, B, C or all)" >&2; exit 2 ;;
        esac
    done
}

parse_run() {  # RUN -> K G D S GPU
    local spec="$1" gpu=""
    [[ "$spec" == *@* ]] && { gpu="${spec#*@}"; spec="${spec%@*}"; }
    IFS=: read -r K G D S <<<"$spec"
    [[ -n "$K" && -n "$G" && -n "$D" && -n "$S" ]] || { echo "bad RUN '$1' (K:GAMMA:ZDIM:SEED[@GPU])" >&2; exit 2; }
    GPU_IDX="${gpu:-0}"
}
exp_name() { echo "rbf__act-rep-$1__gamma-$2__zdim-$3"; }          # the launcher's run name
unit_name() { echo "$UNIT_PREFIX-k$1-g$2-d$3-s$4"; }

# ---------------------------------------------------------------- one training run (foreground)
cmd__run_one() {  # K G D S GPU ; runs inside its unit / background job
    local K="$1" G="$2" D="$3" S="$4" GPU_IDX="$5"
    local exp; exp="$(exp_name "$K" "$G" "$D")"
    local seed_dir="$AUTHOR/$MODELS_DIR/FBRL/RoomsEnv/$exp/seed_$S"
    local logf="$LOG_DIR/${exp}__seed-$S.log"
    mkdir -p "$LOG_DIR"
    local before; before="$(ls "$seed_dir" 2>/dev/null || true)"
    mps_env
    set +e
    {
        echo "RUN k=$K gamma=$G d=$D seed=$S gpu=$GPU_IDX train_steps=$TRAIN_STEPS models_dir=$MODELS_DIR cap=${GPU_CAP_GB}GiB arch=$(uname -m) launch=$LAUNCH mps=$MPS"
        cd "$AUTHOR" && \
        PATH="$PAPER/bin:$PATH" FB_VENV_PYTHON="$VENV_PY" FB_GPU_CAP_TOOL="$CAP_TOOL" FB_GPU_CAP_GB="$GPU_CAP_GB" \
        FB_EXTRA_ARGS="saved_models_dir=$MODELS_DIR hydra.run.dir=outputs/$exp/seed_$S/$(date +%y%m%d_%H%M%S)_$$" \
        WANDB_MODE=disabled PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="$GPU_IDX" \
        OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" \
        ENVIRONMENT=rooms ACT_REPEAT="$K" GAMMA="$G" ZDIM="$D" SEED="$S" GPU=0 TRAIN_STEPS="$TRAIN_STEPS" \
            bash scripts/run_experiments.sh
        # the launcher pipes python through tee, so its exit code hides crashes: judge by the files
        local after new status
        after="$(ls "$seed_dir" 2>/dev/null || true)"
        new="$(comm -13 <(echo "$before" | sort) <(echo "$after" | sort) | tail -n 1)"
        status=failed
        if [ -n "$new" ]; then
            if [ $((TRAIN_STEPS % 10000)) -eq 0 ]; then
                [ -f "$seed_dir/$new/last_$TRAIN_STEPS.zip" ] && status=ok
            else  # short timing runs end between validations: no final checkpoint to check
                grep -q Traceback "$logf" || status=ok
            fi
        fi
        echo "RUN_DIR=$MODELS_DIR/FBRL/RoomsEnv/$exp/seed_$S/$new STATUS=$status"
    } 2>&1 | stamp >> "$logf"
    grep -q "STATUS=ok" <(tail -n 1 "$logf")
}

# ---------------------------------------------------------------- launching
launch_one() {  # K G D S GPU
    local unit; unit="$(unit_name "$1" "$2" "$3" "$4")"
    if [ "$LAUNCH" = systemd ]; then
        systemd-run --user --quiet --collect --unit="$unit" --working-directory="$PAPER" \
            --setenv=LAUNCH=systemd --setenv=GPU_CAP_GB="$GPU_CAP_GB" --setenv=TRAIN_STEPS="$TRAIN_STEPS" \
            --setenv=MODELS_DIR="$MODELS_DIR" --setenv=LOG_DIR="$LOG_DIR" --setenv=UNIT_PREFIX="$UNIT_PREFIX" \
            --setenv=MPS="$MPS" --setenv=MPS_DIR="$MPS_DIR" \
            /bin/bash "$PAPER/run.sh" _run_one "$@"
    else
        mkdir -p "$JOBS_DIR"
        LAUNCH=bg setsid nohup /bin/bash "$PAPER/run.sh" _run_one "$@" >/dev/null 2>&1 &
        echo $! > "$JOBS_DIR/$unit.pid"
    fi
    log "started $unit (k=$1 gamma=$2 d=$3 seed=$4 gpu=$5, $LAUNCH)"
}

active_jobs() {  # names of our running jobs
    if [ "$LAUNCH" = systemd ]; then
        systemctl --user list-units --type=service --state=active --plain --no-legend "$UNIT_PREFIX-k*" \
            | awk '{print $1}' | sed 's/\.service$//'
    else
        local f
        for f in "$JOBS_DIR"/"$UNIT_PREFIX"-k*.pid; do
            [ -e "$f" ] || continue
            if kill -0 "$(cat "$f")" 2>/dev/null; then basename "$f" .pid; else rm -f "$f"; fi
        done
    fi
}

stop_job() {
    if [ "$LAUNCH" = systemd ]; then systemctl --user stop "$1.service"
    else kill -- -"$(cat "$JOBS_DIR/$1.pid")" 2>/dev/null || true; fi
}

cmd_train() {
    local r
    for r in "$@"; do parse_run "$r"; launch_one "$K" "$G" "$D" "$S" "$GPU_IDX"; sleep 2; done
}

cmd_queue() {
    local jobs=1 gpus=0
    while [[ "${1:-}" == -* ]]; do
        case "$1" in
            -j) jobs="$2"; shift 2 ;;
            --gpus) gpus="$2"; shift 2 ;;
            *) echo "unknown option $1" >&2; exit 2 ;;
        esac
    done
    IFS=, read -r -a gpu_list <<<"$gpus"
    mps_env
    local runs=("$@") i=0 started=() n
    log "queue: ${#runs[@]} runs, at most $jobs at a time, GPUs ${gpus}, launch=$LAUNCH, train_steps=$TRAIN_STEPS"
    while :; do
        mapfile -t active < <(active_jobs)
        n="$(avail_gb)"
        if [ "$n" -lt "$STOP_AVAIL_GB" ] && [ "${#active[@]}" -gt 0 ]; then
            # newest of our runs that is still active
            local victim="" u
            for u in "${started[@]}"; do [[ " ${active[*]} " == *" $u "* ]] && victim="$u"; done
            [ -n "$victim" ] && { log "only ${n} GiB available (< $STOP_AVAIL_GB): stopping $victim"; stop_job "$victim"; }
            sleep 30; continue
        fi
        if [ "$i" -lt "${#runs[@]}" ] && [ "${#active[@]}" -lt "$jobs" ]; then
            if [ "$n" -lt "$MIN_AVAIL_GB" ]; then
                log "only ${n} GiB available (< $MIN_AVAIL_GB): waiting before the next start"; sleep 60; continue
            fi
            parse_run "${runs[$i]}"
            [[ "${runs[$i]}" == *@* ]] || GPU_IDX="${gpu_list[$((i % ${#gpu_list[@]}))]}"
            local unit; unit="$(unit_name "$K" "$G" "$D" "$S")"
            if [[ " ${active[*]} " == *" $unit "* ]]; then log "$unit already running, skipped"
            else launch_one "$K" "$G" "$D" "$S" "$GPU_IDX"; started+=("$unit"); fi
            i=$((i + 1)); sleep "${START_GAP:-3}"; continue
        fi
        [ "$i" -ge "${#runs[@]}" ] && [ "${#active[@]}" -eq 0 ] && break
        sleep 30
    done
    log "queue finished"
    cmd_status
}

cmd_status() {
    local f
    for f in "$LOG_DIR"/*.log; do
        [ -e "$f" ] || continue
        local last; last="$(tail -n 1 "$f")"
        case "$last" in
            *STATUS=ok*) echo "done    $(basename "$f" .log)" ;;
            *STATUS=failed*) echo "FAILED  $(basename "$f" .log)" ;;
            *) echo "running $(basename "$f" .log)  ($(grep -o 'Validating at step [0-9]*' "$f" | tail -n 1))" ;;
        esac
    done
}

# ---------------------------------------------------------------- evaluation
finished_run_dirs() {  # run dirs (relative to the author repo) with a final checkpoint, one per log
    grep -h "STATUS=ok" "$LOG_DIR"/*.log 2>/dev/null | sed -E 's/.*RUN_DIR=([^ ]*) STATUS=ok.*/\1/'
}

cmd__eval_one() {  # RUN_DIR CKPT GPU
    local run_dir="$1" ckpt="$2" gpu="$3"
    local name; name="$(echo "$run_dir" | awk -F/ '{print $(NF-2) "__" $(NF-1)}')"
    local logf="$EVAL_LOG_DIR/${name}__${ckpt%.zip}.log"
    mkdir -p "$EVAL_LOG_DIR"
    mps_env
    {
        echo "EVAL $run_dir/$ckpt gpu=$gpu"
        cd "$AUTHOR" && \
        FB_GPU_CAP_GB="$GPU_CAP_GB" CUDA_VISIBLE_DEVICES="$gpu" WANDB_MODE=disabled PYTHONUNBUFFERED=1 \
            "$VENV_PY" "$CAP_TOOL" --gb "$GPU_CAP_GB" main.py mode=evaluate \
            load_model_path="$run_dir/$ckpt" "hydra.run.dir=outputs/eval/$name/${ckpt%.zip}"
        echo "EXIT=$?"
    } 2>&1 | stamp > "$logf"
}

cmd_evaluate() {
    local jobs=4 gpus=0
    while [[ "${1:-}" == -* ]]; do
        case "$1" in
            -j) jobs="$2"; shift 2 ;;
            --gpus) gpus="$2"; shift 2 ;;
            *) echo "unknown option $1" >&2; exit 2 ;;
        esac
    done
    IFS=, read -r -a gpu_list <<<"$gpus"
    local todo=() d ckpt i=0
    while read -r d; do
        [ -n "$d" ] || continue
        for ckpt in model_top_1.zip "last_$TRAIN_STEPS.zip"; do
            [ -f "$AUTHOR/$d/test_evaluations__${ckpt%.zip}.npz" ] || todo+=("$d $ckpt")
        done
    done < <(finished_run_dirs)
    log "evaluate: ${#todo[@]} evaluations, $jobs at a time"
    for job in "${todo[@]}"; do
        while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do sleep 2; done
        # shellcheck disable=SC2086
        cmd__eval_one $job "${gpu_list[$((i % ${#gpu_list[@]}))]}" &
        i=$((i + 1))
    done
    wait
    log "evaluate finished"
}

cmd_analyze() {
    "$VENV_PY" "$PAPER/scripts/analyze.py" --author-dir "$AUTHOR" --log-dir "$LOG_DIR" --out "$PAPER/results"
    # keep the small evaluation files in git (results/eval_files/<run dir>/): enough to redo every number
    local d f
    while read -r d; do
        [ -n "$d" ] || continue
        mkdir -p "$PAPER/results/eval_files/$d"
        for f in "$AUTHOR/$d"/*.npz "$AUTHOR/$d/config.yaml"; do [ -e "$f" ] && cp "$f" "$PAPER/results/eval_files/$d/"; done
    done < <(finished_run_dirs)
}

cmd_reanalyze() {  # from the committed evaluation files only; works without the author repo and its env
    local out="${1:-$PAPER/results}" py=("$VENV_PY")
    [ -x "$VENV_PY" ] || py=(uv run --no-project --python 3.10 --with numpy==2.2.6 --with matplotlib==3.10.9 python)
    "${py[@]}" "$PAPER/scripts/analyze.py" --author-dir "$PAPER/results/eval_files" --log-dir "$LOG_DIR" --out "$out"
}

cmd_all() {
    cmd_setup
    cmd_queue "$@" $(cmd_runs A B C)
    local eargs=() a
    for a in "$@"; do eargs+=("$a"); done
    cmd_evaluate "${eargs[@]}"
    cmd_analyze
}

sub="${1:-}"; shift || true
case "$sub" in
    setup|runs|train|queue|status|evaluate|analyze|reanalyze|all|mps-start|mps-stop|_run_one|_eval_one) "cmd_${sub}" "$@" ;;
    *) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
