# GRPO sandbox image for the 2605.05755 construction environment: what a rollout's program runs in during training.
# The same base (multi-arch digest), Python and numpy as the Harbor task's images
# (harbor/template/environment/Dockerfile), plus sandbox_main.py. No hidden data: the trainer scores the output.
# Not verifier_core.py: the graded program cannot import it (design.md, change 1).
# Build from rl_env/:  docker build -f sandbox/Dockerfile -t rlenv-construct-sandbox:1 .
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN pip install numpy==2.0.2

# One thread for numpy's BLAS, as in the Harbor images.
ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

COPY sandbox/sandbox_main.py /opt/rlenv/sandbox_main.py
RUN chmod 755 /opt/rlenv && chmod 644 /opt/rlenv/sandbox_main.py \
 && useradd --uid 23571 --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin runner

USER 23571:23571
WORKDIR /tmp
CMD ["python3", "-I", "/opt/rlenv/sandbox_main.py"]
