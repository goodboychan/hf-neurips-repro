# Agent image of the 2605.05755 construction task (variant {VARIANT}). Builds on linux/amd64 and linux/arm64.
# Python 3.12.16 (Debian trixie), pinned by the multi-arch index digest, as in the 2605.05755 Harbor tasks 1.1/1.2;
# numpy 2.0.2; tmux and asciinema for Harbor's terminus-2 agent. /app/spec.json is this variant's spec and
# /app/env/verifier_core.py the verifier's scoring code without the hidden prompts, for the agent to test with
# (the graded program cannot import it in the verifier). The authors' code is not in this image:
# model.theoretical_matrices is the answer for the paper's layout.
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

COPY verifier_core.py /app/env/verifier_core.py
COPY spec.json /app/spec.json
WORKDIR /app
