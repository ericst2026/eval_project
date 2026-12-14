# evalkit in a container (Linux, Python 3.12). Guide: doc/user-guide/docker.html
#
#   docker build -t evalkit:0.1.0 .
#   docker compose run --rm evalkit run --model mock --suite examples --start-mock --limit 3
#
# Fully offline: Python packages come from the bundle's Linux wheels (wheels/manylinux_x86_64 +
# wheels/common), never from the internet. The only other input is the base image, which must
# already be on the machine (docker load it from a `docker save` on an offline machine).
#
# Not in the image: data/ (6+ GB) and outputs/. Both are mounted at run time (compose.yaml), so
# the same image serves any dataset set, and results land on the host.
# Not installed: torch (only lm-eval's in-process `hf` backend needs it; see the guide).

# No "# syntax=" line on purpose: it would make Docker download a frontend image (not offline).
ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp

WORKDIR /app

# 1. Dependencies, offline. The wheels are bind-mounted for this step only, so they do not end
#    up in the image (needs BuildKit, the default builder since Docker 23). Only the two folders
#    this step reads are mounted: a change elsewhere in wheels/ (e.g. wheels/torch/) does not
#    invalidate this slow layer.
COPY requirements/ requirements/
RUN --mount=type=bind,source=wheels/manylinux_x86_64,target=/wheels/manylinux_x86_64 \
    --mount=type=bind,source=wheels/common,target=/wheels/common \
    python -m pip install --no-index --find-links /wheels/manylinux_x86_64 --find-links /wheels/common \
        -r requirements/base.txt

# 2. lm-eval and evalkit, installed editable like on a normal installation: evalkit finds its
#    project folder (configs/, tasks/, data/, outputs/) from the location of its source files.
COPY lm-evaluation-harness/ lm-evaluation-harness/
COPY pyproject.toml main.py ./
COPY src/ src/
RUN python -m pip install --no-index --no-build-isolation --no-deps -e lm-evaluation-harness -e .

# 3. Configuration, tasks, tests and the documentation (configs/ and tasks/ can be overridden
#    by bind mounts, see compose.yaml).
COPY configs/ configs/
COPY tasks/ tasks/
COPY tests/ tests/
COPY doc/ doc/

# 4. Unprivileged user. data/ is mounted read-only; outputs/ must be writable by the user that
#    runs the container (compose.yaml sets it from EVALKIT_UID / EVALKIT_GID).
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin evalkit \
    && mkdir -p data outputs \
    && chown evalkit:evalkit outputs \
    && chmod 1777 outputs
USER evalkit

ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
