# Verifier image for the 2605.05755 Table 1 hidden-seed task (1.2). The verifier runs the agent's
# /app/reproduce.py, so this image repeats environment/Dockerfile step by step (same base digest,
# packages, author code, environment variables; Docker shares the layers) and adds one unprivileged
# user, `runner`, to run it. tests/ (with the hidden seeds and reference values) is copied to /tests,
# as Harbor expects when tests/ has a Dockerfile; only root can read it (test.sh repeats the
# lock-down before the agent's program runs). The agent's container never sees this image.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# CPU-only torch from the PyTorch CPU index (x86_64 and aarch64 wheels), the rest from PyPI.
# Versions are those of the reproduction (env/requirements.txt) and of the authors' requirements.txt.
# constraints.txt pins the transitive dependencies too.
COPY constraints.txt /tmp/constraints.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu -c /tmp/constraints.txt torch==2.8.0+cpu \
 && pip install -c /tmp/constraints.txt numpy==2.0.2 scipy==1.13.1 matplotlib==3.9.4 \
 && rm /tmp/constraints.txt

# The authors' code, unchanged, at the commit pinned by the reproduction.
# tmux and asciinema (added in version 1.1): Harbor's terminus-2 agent drives a tmux session in this
# container and records it with asciinema. With no network during agent setup it cannot install
# them, so in version 1.0 it failed before its first step. Neither is used by the task itself.
ARG AUTHOR_REPO=https://github.com/harris-liang/Transformer-in-context-RL.git
ARG AUTHOR_COMMIT=e9ad857a9603f89f69fa47a40bae45d4cc4757db
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates tmux asciinema \
 && rm -rf /var/lib/apt/lists/* \
 && git clone --quiet "$AUTHOR_REPO" /app/code \
 && git -C /app/code checkout --quiet --detach "$AUTHOR_COMMIT" \
 && test "$(git -C /app/code rev-parse HEAD)" = "$AUTHOR_COMMIT"

# Single-threaded BLAS/OpenMP, as in the reproduction's run_all.py. In a container, numpy's OpenBLAS
# otherwise starts one thread per host core (not per allowed CPU); two trainings side by side then
# run about 8x slower. train.py already sets torch to one thread (--threads 1).
ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

WORKDIR /app

# The unprivileged user that runs the agent's program. Its home is owned by root and not writable:
# the program may write only in its run directory, /tmp and /dev/shm (as the instruction says).
RUN useradd --uid 23571 --user-group --home-dir /home/runner --no-create-home --shell /usr/sbin/nologin runner \
 && mkdir -p /home/runner && chown root:root /home/runner && chmod 755 /home/runner

COPY . /tests/
RUN chown -R root:root /tests && chmod -R go-rwx /tests && chmod 700 /tests/test.sh
