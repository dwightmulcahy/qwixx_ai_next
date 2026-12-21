# Use the same glibc-based Wolfi Python distribution for build and runtime.
# The minimal runtime excludes Debian's vulnerable util-linux, systemd, ncurses,
# and apt tooling instead of suppressing their Trivy findings.
FROM cgr.dev/chainguard/python:latest-dev@sha256:db6cb493d69285a0f262ada9c15f64374b82ccd9506752384dd5a74c8b704abe AS builder
USER root
WORKDIR /build
COPY pyproject.toml README.md ./
RUN python -m venv /opt/venv && \
    /opt/venv/bin/python -m pip install --no-cache-dir --upgrade 'pip>=26.2' 'setuptools>=84.2.1' && \
    python -c "import tomllib; print('\\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" > /tmp/deps.txt && \
    /opt/venv/bin/python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.14.1' && \
    /opt/venv/bin/python -m pip install --no-cache-dir -r /tmp/deps.txt
COPY qwixx_ai/ ./qwixx_ai/
RUN /opt/venv/bin/python -m pip install --no-cache-dir --no-deps . && \
    /opt/venv/bin/python -m pip check && \
    /opt/venv/bin/python -m pip uninstall -y pip setuptools wheel

# Dependabot proposes new multi-platform pins. CI must scan the resulting
# images for HIGH/CRITICAL findings on both architectures, including unfixed CVEs.
FROM cgr.dev/chainguard/python:latest@sha256:7eb1dd3d8c89dddc1d6076cd6e200ee8b25dcbc2e4090ba02845f70f0bb39c5a AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PATH=/opt/venv/bin:$PATH
ARG QWIXX_GIT_VERSION=dev
ARG QWIXX_GIT_SHA=unknown
ARG QWIXX_BUILD_DATE=unknown
ENV QWIXX_GIT_VERSION=${QWIXX_GIT_VERSION} \
    QWIXX_GIT_SHA=${QWIXX_GIT_SHA} \
    QWIXX_BUILD_DATE=${QWIXX_BUILD_DATE}
USER root
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=10001:10001 qwixx_ai/ ./qwixx_ai/
# No shell/pip/package manager in the runtime image. Validate native modules,
# SQLite, TLS and CPU tensor operations in the *actual* final image.
RUN ["python", "-c", "import os, importlib.util, sqlite3, ssl, torch, numpy; assert torch.version.cuda is None; assert torch.tensor([1,2]).sum().item()==3; assert sqlite3.connect(':memory:').execute('select 1').fetchone()==(1,); ssl.create_default_context(); assert importlib.util.find_spec('pip') is None; os.makedirs('/app/runs', exist_ok=True); os.chown('/app/runs', 10001, 10001)"]
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=8s --start-period=30s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=5)"]
# Chainguard's default entrypoint is python; clear it so Docker/Compose can
# execute the same command as before, including existing --entrypoint overrides.
ENTRYPOINT []
CMD ["python", "-m", "qwixx_ai.distributed", "--host", "0.0.0.0", "--port", "8765"]
