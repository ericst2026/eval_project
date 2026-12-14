# evalkit code-execution sandbox: runs model-generated programs, nothing else.
# Build (offline):  python main.py sandbox build
#   = docker build -t evalkit-sandbox:1 --build-context wheels=<project>/wheels/manylinux_x86_64
#                  --build-arg NUMPY_VERSION=<pin in requirements/base.txt> src/evalkit/sandbox/container
# Needs only the base image python:3.12-slim locally; numpy comes from the bundle's Linux wheel.
# Ship it to offline machines with scripts/docker/save-images.* (docker save).
#
# Isolation comes mostly from the `docker run` flags evalkit uses
# (no network, read-only root, no capabilities, unprivileged user, CPU/memory/
# process limits); see src/evalkit/sandbox/docker_sandbox.py.
FROM python:3.12-slim

# numpy: the HumanEval+ / MBPP+ test code compares floats with it. Without it those programs fail
# with ModuleNotFoundError and pass@1 drops silently. Installed offline from the named build
# context `wheels` (bind-mounted for this step only).
ARG NUMPY_VERSION
RUN --mount=type=bind,from=wheels,target=/wheels \
    test -n "$NUMPY_VERSION" \
    && python -m pip install --no-index --no-cache-dir --disable-pip-version-check \
        --find-links /wheels "numpy==${NUMPY_VERSION}"

COPY runner.py /sandbox/runner.py

# 65534 = "nobody": the programs never run as root.
USER 65534:65534
WORKDIR /tmp
ENTRYPOINT ["python", "-I", "/sandbox/runner.py"]
