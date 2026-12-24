# syntax=docker/dockerfile:1
FROM mambaorg/micromamba:2.5-debian12-slim@sha256:96370c56a35f5151d9f70885f673e17c44f76c8872e5d29c7808c60519fd2e93 AS runtime
ENV PATH=/opt/conda/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/.cache \
    ADAPT_DECOMP_DEVICE=cpu \
    OMP_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=8

# Environment: slow, changes rarely
COPY environment.runtime.yaml /tmp/env.yaml
RUN micromamba install -y -n base -f /tmp/env.yaml && micromamba clean --all --yes

# Package: fast, changes often
COPY dist/*.whl /tmp/dist/
RUN pip install --no-deps --no-cache-dir /tmp/dist/*.whl

# Recorded in every saved result; last, as they change with every build
ARG COMMIT=""
ARG IMAGE=""
ENV ADAPT_DECOMP_COMMIT=$COMMIT \
    ADAPT_DECOMP_IMAGE=$IMAGE

WORKDIR /work
ENTRYPOINT ["adapt-decomp"]
CMD ["--help"]

# Tests: never published
FROM runtime AS test
RUN micromamba install -y -n base -c conda-forge pytest=9.0.3 && micromamba clean --all --yes
COPY tests/ /opt/adapt_decomp/tests/
WORKDIR /opt/adapt_decomp
ENTRYPOINT ["python", "-m", "pytest"]
CMD ["-m", "not slow and not repro", "-k", "not pack_data", "--ignore=tests/benchmarks"]
