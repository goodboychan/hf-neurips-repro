# Verifier image of the 2605.05755 construction task (variant {VARIANT}). The verifier runs the agent's
# /app/solution.py, so this image repeats environment/Dockerfile's steps (same base digest, packages, environment
# variables; Docker shares the layers) and adds the unprivileged user `runner` that runs it. tests/ (with the hidden
# seed in task.json) is copied to /tests, as Harbor expects when tests/ has a Dockerfile; only root can read it
# (test.sh repeats the lock-down before the program runs). The agent's container never sees this image.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN pip install numpy==2.0.2
RUN apt-get update \
 && apt-get install -y --no-install-recommends tmux asciinema \
 && rm -rf /var/lib/apt/lists/*
ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1
WORKDIR /app

# The unprivileged user that runs the agent's program. Its home is owned by root and not writable: the program
# may write only in its run directory, /tmp and /dev/shm.
RUN useradd --uid 23571 --user-group --home-dir /home/runner --no-create-home --shell /usr/sbin/nologin runner \
 && mkdir -p /home/runner && chown root:root /home/runner && chmod 755 /home/runner

COPY . /tests/
RUN chown -R root:root /tests && chmod -R go-rwx /tests && chmod 700 /tests/test.sh
