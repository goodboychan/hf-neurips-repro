# Verifier image: the checker uses the Python standard library only. The reference values live
# here, not in the agent's image.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

COPY . /tests/
RUN chmod 755 /tests/test.sh

WORKDIR /app
