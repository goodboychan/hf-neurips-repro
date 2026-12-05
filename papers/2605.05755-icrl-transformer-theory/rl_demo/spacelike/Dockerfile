# An image laid out like a Gradio Space (as its build log shows): Python 3.12 and the pinned packages installed by
# root, the app in /app owned by root, /home/user/app a link to it. run.sh runs it twice, as root (programs then run
# as a separate unprivileged uid) and as uid 1000 (programs run as the app's user; only those the gate allows), as
# the Space's runtime user is not documented. Base: the multi-arch digest of the GRPO sandbox and the Harbor task
# images (rl_env/sandbox/Dockerfile); the Space itself builds on the full python:3.12 image. Not part of the Space.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY space/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd -m -u 1000 user
COPY fixtures/ /opt/fixtures/
COPY space/ /app/
RUN ln -s /app/ /home/user/app
WORKDIR /app
CMD ["sh", "-c", "python -I test_app.py && python -I test_app.py --cheaters /opt/fixtures"]
