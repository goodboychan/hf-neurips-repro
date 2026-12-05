# An image laid out like a Gradio Space, for running the cheater test of test_app.py where the cheaters cannot touch
# the host: Python 3.12 and the pinned packages installed by root (read-only for the app's user), the staged Space in
# /home/user/app owned by uid 1000, which runs the app. Base: the multi-arch digest of the GRPO sandbox and the
# Harbor task images (rl_env/sandbox/Dockerfile). Built and run by run.sh; not part of the Space.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY space/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd -m -u 1000 user
COPY fixtures/ /opt/fixtures/
COPY --chown=1000:1000 space/ /home/user/app/
USER user
ENV HOME=/home/user
WORKDIR /home/user/app
CMD ["sh", "-c", "python -I test_app.py && python -I test_app.py --cheaters /opt/fixtures"]
